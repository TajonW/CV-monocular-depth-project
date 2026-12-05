"""Independently verify the NYU fixed-scale CSVs and, with local assets, the raw scores."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import random
import re
from statistics import mean, median
from time import perf_counter


METRICS = ("absrel", "rmse", "delta1")
SIDES = ("baseline", "calibrated")
TOL = 1e-12


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=TOL)


def distribution(values):
    counts = Counter((value > 0) - (value < 0) for value in values)
    return dict(mean=mean(values), median=median(values), wins=counts[-1], losses=counts[1], ties=counts[0])


def choose_interval(scene_sums, config):
    rng = random.Random(config["seed"])
    totals = []
    indices = list(range(len(scene_sums)))
    for _ in range(config["draws"]):
        sample = rng.choices(indices, k=len(indices))
        totals.append(sum(scene_sums[i][0] for i in sample) / sum(scene_sums[i][1] for i in sample))
    totals.sort()
    endpoints = []
    for fraction in (0.025, 0.975):
        index = (len(totals) - 1) * fraction
        low, high = math.floor(index), math.ceil(index)
        endpoints.append(totals[low] + (totals[high] - totals[low]) * (index - low))
    return endpoints


def check_csv(run, prepared, legacy_csv, report):
    config = load_json(prepared / "frozen_config.json")
    preflight = load_json(prepared / "preflight.json")
    expected_scales = {"baseline": 1.0, "calibrated": 0.94}
    require(config["scales"] == expected_scales and config["expected_images"] == 654
            and config["crop"] == [45, 471, 41, 601] and config["prediction_clip_m"] == [0.001, 10.0]
            and config["scale_before_clipping"], "Unexpected formal scoring protocol")
    require(preflight["status"] == "passed", "Preflight did not pass")
    for name in ("frozen_config.json", "test_ids.csv", "prediction_manifest.csv"):
        require(sha256(prepared / name) == preflight[f"{Path(name).stem}_sha256"], f"Frozen artifact changed: {name}")
    require(sha256(legacy_csv) == config["assets"]["legacy_metrics"]["sha256"], "Legacy CSV hash mismatch")
    ids = rows(prepared / "test_ids.csv")
    cache = rows(prepared / "prediction_manifest.csv")
    metrics = rows(run / "per_image_metrics.csv")
    legacy = rows(legacy_csv)
    summary = load_json(run / "summary.json")
    require(summary["images"] == 654 and summary["scales"] == expected_scales,
            "Formal summary has unexpected sample size or scales")
    require(len(ids) == len(cache) == len(metrics) == len(legacy) == 654, "Missing paired test rows")
    require(len({r["matlab_id"] for r in ids}) == len({r["prediction_file"] for r in ids}) == 654, "Duplicate test IDs or cache paths")
    report["frozen_input_artifacts"] = "passed"

    max_old = {k: 0.0 for k in METRICS}
    old_columns = ("absrel", "rmse_m", "delta1")
    columns = [f"{side}_{metric}" for side in SIDES for metric in METRICS]
    values = defaultdict(list)
    grouped = defaultdict(list)
    valid = 0
    for order, (i, c, m, l) in enumerate(zip(ids, cache, metrics, legacy, strict=True)):
        image_id = int(i["matlab_id"])
        require(1 <= image_id <= 1449 and int(i["index_zero_based"]) == image_id - 1
                and int(i["test_order"]) == int(l["split_position"]) == order
                and int(l["index_python"]) == image_id - 1 and int(l["index_matlab"]) == image_id
                and c["matlab_id"] == i["matlab_id"] and all(m[k] == v for k, v in i.items()),
                f"CSV pairing/order differs at {image_id}")
        file = f"predictions/nyu_{image_id - 1:04d}.npy"
        require(i["prediction_file"] == c["prediction_file"] == l["prediction_file"] == file
                and re.fullmatch("[0-9a-f]{64}", c["sha256"]) is not None and int(c["bytes"]) > 0
                and float(c["min_m"]) == float(l["prediction_min_m"])
                and float(c["max_m"]) == float(l["prediction_max_m"]),
                f"Unexpected cache entry at {image_id}")
        pixels = int(m["baseline_valid_pixels"])
        require(0 < pixels <= 426 * 560 and pixels == int(m["calibrated_valid_pixels"]) == int(l["valid_pixels"]),
                f"Mask count differs at {image_id}")
        valid += pixels
        for metric, old_key in zip(METRICS, old_columns, strict=True):
            max_old[metric] = max(max_old[metric], abs(float(m[f"baseline_{metric}"]) - float(l[old_key])))
        delta = float(m["calibrated_absrel"]) - float(m["baseline_absrel"])
        require(close(delta, m["absrel_delta"]), f"Incorrect paired difference at {image_id}")
        for col in columns:
            values[col].append(float(m[col]))
        values["absrel_delta"].append(delta)
        grouped[m["scene"]].append((image_id, delta, m))
    require(valid == summary["valid_pixels"], "Valid pixel total differs")
    report["csv_test_id_pairing_and_valid_counts"] = dict(status="passed", images=654, valid_pixels=valid)
    for key, legacy_key in zip(METRICS, old_columns, strict=True):
        require(max_old[key] <= config["legacy_metric_tolerance"]
                and close(max_old[key], summary["legacy_baseline_max_absolute_per_image_difference"][key])
                and close(mean(float(r[legacy_key]) for r in legacy), config["legacy_mean_metrics"][legacy_key]),
                f"Legacy baseline mismatch for {key}")
    report["legacy_cpu_baseline_from_csv"] = dict(status="passed", max_per_image_absolute_difference=max_old)
    recomputed = {side: {metric: mean(values[f"{side}_{metric}"]) for metric in METRICS} for side in SIDES}
    effects = distribution(values["absrel_delta"])
    for side in SIDES:
        require(all(close(recomputed[side][k], summary[side][k]) for k in METRICS), f"Reported averages differ for {side}")
    require(all(close(value, summary["absrel_delta"][key]) for key, value in effects.items()),
            "Mean, median or paired counts differ")
    report["csv_summary_recomputed"] = dict(status="passed", **recomputed, absrel_delta=effects)

    scenes = rows(run / "per_scene_metrics.csv")
    require(len(scenes) == len(grouped) == config["scene_mapping"]["test_scene_groups"] == summary["scene"]["count"]
            and [r["scene"] for r in scenes] == sorted(grouped), "Scene table coverage differs")
    scene_sums = []
    for s in scenes:
        members = grouped[s["scene"]]
        deltas = [delta for _, delta, _ in members]
        require(int(s["images"]) == len(members) and list(map(int, s["matlab_ids"].split())) == [i for i, _, _ in members],
                f"Scene members differ at {s['scene']}")
        for col in columns:
            require(close(mean(float(r[col]) for _, _, r in members), s[col]), f"Scene metric differs: {s['scene']} {col}")
        require(close(sum(deltas), s["absrel_delta_sum"])
                and all(close(v, s[f"absrel_delta_{k}"]) for k, v in distribution(deltas).items()),
                f"Scene changes differ: {s['scene']}")
        scene_sums.append((sum(deltas), len(members)))
    scene_changes = [total / count for total, count in scene_sums]
    scene_distribution = distribution(scene_changes)
    require(all(close(v, summary["scene"]["scene_equal_absrel_delta"][k]) for k, v in scene_distribution.items()),
            "Scene-equal paired summary differs")
    verified_interval = choose_interval(scene_sums, config["bootstrap"])
    require(all(close(a, b) for a, b in zip(verified_interval, summary["scene"]["paired_scene_bootstrap_95"], strict=True)),
            "Paired cluster bootstrap discrepancy")
    gains = sorted(-value for value in scene_changes if value < 0)
    require(close(sum(gains[-5:]) / sum(gains) if gains else 0, summary["scene"]["top_five_share_of_gross_scene_improvement"]),
            "Incorrect concentration measure")
    report["csv_scenes_and_cluster_interval_recomputed"] = dict(status="passed", scenes=len(grouped),
        paired_scene_bootstrap_95=verified_interval, scene_equal_absrel_delta=scene_distribution)

    saved_cases = load_json(run / "case_selection.json")
    require(saved_cases["rule"] == config["case_selection"], "Case rule changed")
    for name, sign in (("improvement", -1), ("regression", 1)):
        candidates = sorted((float(r["absrel_delta"]), int(r["matlab_id"])) for r in metrics
                            if sign * float(r["absrel_delta"]) > 0)
        if candidates:
            delta, image_id = candidates[len(candidates) // 2]
            chosen = saved_cases["cases"][name]
            require(image_id == int(chosen["matlab_id"]) and close(delta, chosen["absrel_delta"]),
                    f"{name} case does not follow the frozen rule")
    report["case_selection_from_csv"] = "passed"
    return config, ids, cache, metrics, legacy


def check_raw(old, inputs, report):
    import h5py
    import numpy as np
    from scipy.io import loadmat

    config, ids, cache, metrics, legacy = inputs
    for key in ("dataset", "splits", "legacy_metrics", "legacy_run", "legacy_acceptance"):
        asset = config["assets"][key]
        path = old / asset["relative_path"]
        require(path.stat().st_size == asset["bytes"] and sha256(path) == asset["sha256"], f"Local {key} asset mismatch")
    source = Path(__file__).resolve().parents[1]
    for name, expected in config["scoring_source_sha256"].items():
        require(sha256(source / name) == expected, f"Source hash differs for {name}")
    official = loadmat(old / config["assets"]["splits"]["relative_path"], variable_names=["testNdxs"])
    official_ids = list(map(int, official["testNdxs"].ravel()))
    require(official_ids == [int(r["matlab_id"]) for r in ids] and len(set(official_ids)) == 654,
            "Formal test IDs differ from the official splits.mat")
    base = old / config["old_prediction_run"]
    require({p.name for p in (base / "predictions").iterdir() if p.is_file()}
            == {Path(r["prediction_file"]).name for r in ids}, "Local prediction set has missing or extra files")
    report["actual_official_split_and_local_asset_hashes"] = "passed"

    deviations = {side: {k: 0.0 for k in METRICS} for side in SIDES}
    old_error = {k: 0.0 for k in METRICS}
    count = 0
    endpoints = [0, 0]
    with h5py.File(old / config["assets"]["dataset"]["relative_path"], mode="r") as data:
        require(data["depths"].shape == (1449, 640, 480) and data["depths"].dtype == np.float32,
                "Unexpected HDF5 filled GT layout")

        def text(field, matlab_id):
            return "".join(chr(int(code)) for code in data[data[field][0, matlab_id - 1]][()].flat)

        for image_id, manifest, record, table, old_row in zip(official_ids, ids, cache, metrics, legacy, strict=True):
            blob = (base / manifest["prediction_file"]).read_bytes()
            require(len(blob) == int(record["bytes"]) and hashlib.sha256(blob).hexdigest() == record["sha256"],
                    f"Raw prediction hash differs at {image_id}")
            raw = np.load(io.BytesIO(blob), allow_pickle=False)
            require(raw.shape == (480, 640) and raw.dtype == np.float32 and np.all(np.isfinite(raw))
                    and np.min(raw) > 0 and float(np.min(raw)) == float(record["min_m"])
                    and float(np.max(raw)) == float(record["max_m"]), f"Invalid source map at {image_id}")
            rgb_folder = PurePosixPath(text("rawRgbFilenames", image_id)).parent.name
            require(text("scenes", image_id) == manifest["scene_label"]
                    and text("sceneTypes", image_id) == manifest["scene_type"]
                    and rgb_folder == PurePosixPath(text("rawDepthFilenames", image_id)).parent.name
                    and rgb_folder == manifest["raw_capture_folder"]
                    and re.sub(r"(?<=[0-9])[a-z]$", "", rgb_folder) == manifest["raw_capture_family"],
                    f"Scene metadata mismatch for {image_id}")
            gt = np.asarray(data["depths"][image_id - 1][41:601, 45:471], dtype=np.float64).T
            finite = np.isfinite(gt)
            endpoints[0] += int(np.count_nonzero(gt == 0.001))
            endpoints[1] += int(np.count_nonzero(gt == 10.0))
            keep = finite & (gt > 0.001) & (gt < 10.0)
            count += int(keep.sum())
            observed = gt[keep]
            prediction = raw[45:471, 41:601][keep].astype(np.float64)
            for side, scale in (("baseline", 1.0), ("calibrated", 0.94)):
                unbounded = prediction * scale
                estimated = np.maximum(0.001, np.minimum(10.0, unbounded))
                residual = estimated - observed
                ratio = estimated / observed
                independently = (np.mean(np.abs(residual) / observed),
                                 np.sqrt(np.dot(residual, residual) / len(observed)),
                                 np.count_nonzero((ratio > 0.8) & (ratio < 1.25)) / len(observed))
                counts = (len(observed), int((unbounded < 0.001).sum()), int((unbounded > 10.0).sum()))
                require(all(value == int(table[f"{side}_{key}"]) for key, value in
                            zip(("valid_pixels", "pred_clipped_low", "pred_clipped_high"), counts, strict=True)),
                        f"Raw mask or clipping count differs at {image_id} {side}")
                for k, v, legacy_key in zip(METRICS, independently, ("absrel", "rmse_m", "delta1"), strict=True):
                    error = abs(float(v) - float(table[f"{side}_{k}"]))
                    deviations[side][k] = max(deviations[side][k], error)
                    require(error <= TOL, f"Independent raw scoring differs for ID {image_id} {side} {k}: {error}")
                    if side == "baseline":
                        error_old = abs(float(v) - float(old_row[legacy_key]))
                        old_error[k] = max(old_error[k], error_old)
                        require(error_old <= TOL, f"Raw baseline differs from legacy at {image_id} {k}")
    report["raw_prediction_and_filled_gt_recomputed"] = dict(status="passed", images_per_condition=len(ids),
        conditions=list(SIDES), tolerance=TOL, valid_pixels_per_condition=count, gt_boundary_endpoints=endpoints,
        max_absolute_error_vs_formal_csv=deviations, max_absolute_error_vs_old_cpu_csv=old_error,
        all_raw_sha256_match_preflight=True, all_scene_metadata_matches_hdf5=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--old-clone", type=Path)
    parser.add_argument("--legacy-csv", type=Path)
    parser.add_argument("--csv-only", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    prepared = (args.prepared or run).resolve()
    old = args.old_clone.resolve() if args.old_clone else None
    if old is None and (args.legacy_csv is None or not args.csv_only):
        parser.error("Specify --old-clone for raw verification, or --csv-only with --legacy-csv.")
    legacy_csv = args.legacy_csv or (old / load_json(prepared / "frozen_config.json")["assets"]["legacy_metrics"]["relative_path"])
    if not args.csv_only and (run / "verification.json").exists():
        parser.error("Run already has a verification receipt.")
    report = {"status": "running", "checks": {}}
    start = perf_counter()
    try:
        inputs = check_csv(run, prepared, legacy_csv, report["checks"])
        if not args.csv_only:
            check_raw(old, inputs, report["checks"])
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["seconds"] = perf_counter() - start
        if not args.csv_only:
            (run / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            now = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
            with (run / "run.log").open("a", encoding="utf-8") as log:
                log.write(f"{now} Independent verification {report['status']} in {report['seconds']:.2f}s. "
                          f"Checks: {', '.join(report['checks'])}. {report.get('error', '')}\n")
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()


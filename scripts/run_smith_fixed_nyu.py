"""Freeze inputs and score the existing 654 NYU CPU maps with two fixed scales."""

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import io
import logging
import os
from pathlib import Path
import platform
import random
from statistics import mean, median
import subprocess
from time import perf_counter

import h5py
import numpy as np
import scipy

from src.improvement import run_smith_scale_calibration as pilot
from src.improvement.run_smith_scene_holdout import choose_samples, scene_groups
from src.metric.data import NYU, load_splits
from src.metric.metrics import CROP, MAX_DEPTH, MIN_DEPTH, evaluate_image


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/smith_scale_calibration"
DEFAULT_OUTPUT = RUNS / "nyu_test654_fixed094_v1"
OLD_RUN = Path("outputs/nyu/unidepth_v2_vits14_test654")
DATASET = Path("data/nyu/nyu_depth_v2_labeled.mat")
SPLITS = Path("data/nyu/splits.mat")
MODEL = Path("checkpoints/nyu/unidepth-v2-vits14")
BRANCH = "part3/smith-followup"
SCALES = {"baseline": 1.0, "calibrated": 0.94}
METRICS = ("absrel", "rmse", "delta1")
OLD_METRICS = {"absrel": "absrel", "rmse": "rmse_m", "delta1": "delta1"}
BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 3205, 10000
TOLERANCE = 1e-12
LOG = logging.getLogger("smith-formal")


def log_to(output):
    logger = logging.getLogger("smith-formal")
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    handler = logging.FileHandler(output / "run.log", encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    formatter.converter = lambda ts: datetime.fromtimestamp(ts, timezone(timedelta(hours=8))).timetuple()
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(where, *args):
    return subprocess.check_output(["git", "-c", f"safe.directory={where.as_posix()}",
                                    "-C", str(where), *args],
                                   env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
                                   text=True, encoding="utf-8").strip()


def software():
    return {"python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "h5py": h5py.__version__, "hdf5": h5py.version.hdf5_version,
            "scipy": scipy.__version__}


def lock_development(old, dataset):
    first = RUNS / "nyu_dev_60x60_v1"
    second = RUNS / "nyu_dev_sceneholdout_v1"
    first_plan, _, first_ids = pilot.protocol(old)
    holdout_plan, excluded, draw, development = choose_samples(old, dataset)
    first_summary = pilot.read_json(first / "summary.json")
    second_summary = pilot.read_json(second / "summary.json")
    frozen = pilot.read_json(first / "frozen_scale.json")
    if (first_summary["scale"] != frozen or frozen["scale"] != SCALES["calibrated"]
            or frozen["tune_images"] != 60 or len(first_ids["tune"]) != 60
            or len(first_ids["validation"]) != 60
            or first_summary["validation"]["images"] != len(first_ids["validation"])
            or first_plan["baseline_scale"] != SCALES["baseline"]):
        raise ValueError("The 60/60 development records do not support the frozen scale")
    grid = pilot.read_rows(first / "tune_grid.csv")
    best = min(grid, key=lambda r: (float(r["mean_absrel"]), abs(float(r["scale"]) - 1), float(r["scale"])))
    if (sum(r["selected"] == "True" for r in grid) != 1 or best["selected"] != "True"
            or float(best["scale"]) != frozen["scale"]):
        raise ValueError("Frozen multiplier disagrees with the development grid")
    if (pilot.read_json(second / "plan.json") != holdout_plan
            or pilot.read_json(second / "excluded_scenes.json") != excluded
            or pilot.read_json(second / "sample_ids.json") != [r["matlab_id"] for r in draw]
            or any(row != {**{k: str(v) for k, v in expected.items()}, "images_in_sample_scene": "1"}
                   for row, expected in zip(pilot.read_rows(second / "sample.csv"), draw, strict=True))
            or second_summary["frozen_scale"] != frozen["scale"]
            or second_summary["validation"]["images"] != len(draw)
            or second_summary["by_scene"]["scenes"] != len(draw)):
        raise ValueError("The scene holdout records do not match the fixed design")
    files = {
        first.name: ("plan.json", "frozen_scale.json", "summary.json", "tune_ids.json", "validation_ids.json",
                     "scenes.json", "tune_grid.csv", "validation_metrics.csv"),
        second.name: ("plan.json", "summary.json", "excluded_scenes.json", "sample_ids.json", "sample.csv",
                      "per_image_metrics.csv", "per_scene_metrics.csv"),
    }
    hashes = {f"{run}/{name}": sha256(RUNS / run / name) for run, names in files.items() for name in names}
    first_sample = set(first_ids["tune"]) | set(first_ids["validation"])
    return hashes, first_sample | {r["matlab_id"] for r in draw}, development


def locked_inputs(old):
    old_dir = old / OLD_RUN
    old_run = pilot.read_json(old_dir / "run.json")
    accepted = pilot.read_json(old_dir / "acceptance.json")
    expected = {"completed": True, "split": "test", "count": 654, "formal_test": True, "device": "CPU",
                "precision": "float32", "cpu_threads": 4, "image_size_hw": [480, 640],
                "raw_output": "float32 480 x 640 before crop and value clipping",
                "model": "lpiccinelli/unidepth-v2-vits14",
                "model_revision": "038c238f06c87b6c2f5b3749fd51fbf442b1f218"}
    if any(old_run.get(k) != v for k, v in expected.items()) or not accepted.get("passed"):
        raise ValueError("Unexpected CPU test cache provenance or acceptance state")
    if accepted.get("mean_metrics") != old_run["mean_metrics"]:
        raise ValueError("Legacy acceptance and run means differ")
    manifest = pilot.read_json(ROOT / "results/tables/metric/nyu_test654_manifest.json")
    relative = {"dataset": DATASET, "splits": SPLITS, "model_config": MODEL / "config.json",
                "weights": MODEL / "model.safetensors", "legacy_metrics": OLD_RUN / "per_image.csv",
                "legacy_run": OLD_RUN / "run.json", "legacy_acceptance": OLD_RUN / "acceptance.json"}
    assets = {k: dict(relative_path=p.as_posix(), bytes=(old / p).stat().st_size, sha256=sha256(old / p))
              for k, p in relative.items()}
    for key, legacy_key in (("splits", "splits_sha256"), ("model_config", "config_sha256"),
                            ("weights", "weight_sha256")):
        if assets[key]["sha256"] != old_run[legacy_key]:
            raise ValueError(f"Legacy {key} hash mismatch")
    for key, field in (("dataset", "dataset_sha256"), ("splits", "splits_sha256"),
                       ("model_config", "model_config_sha256"), ("weights", "weights_sha256")):
        if assets[key]["sha256"] != manifest[field]:
            raise ValueError(f"Pinned {key} hash mismatch")
    return old_run, assets


def official_manifest(old, config, dataset, previous_ids, development):
    train, test = load_splits(old / SPLITS)
    if {int(i) + 1 for i in train} != development:
        raise ValueError("Development records disagree with official trainNdxs")
    records, _ = scene_groups(dataset.file, range(1, 1450))
    base = old / OLD_RUN
    reference = pilot.read_rows(base / "per_image.csv")
    if len(reference) != len(test):
        raise ValueError("Legacy CSV row count differs from official tests")
    names = {f"nyu_{i:04d}.npy" for i in test}
    actual = {p.name for p in (base / "predictions").iterdir() if p.is_file()}
    if actual != names:
        raise ValueError(f"Legacy prediction directory differs from official IDs: missing {sorted(names-actual)}, extra {sorted(actual-names)}")
    rows = []
    for order, (index, ref) in enumerate(zip(test, reference, strict=True)):
        i = int(index)
        relative = f"predictions/nyu_{i:04d}.npy"
        if (int(ref["split_position"]), int(ref["index_python"]), int(ref["index_matlab"]),
            ref["prediction_file"]) != (order, i, i + 1, relative):
            raise ValueError(f"Legacy ID or path mismatch at official test position {order}")
        rows.append(dict(test_order=order, index_zero_based=i, prediction_file=relative, **records[i + 1]))
    test_scenes = {row["scene"] for row in rows}
    config["scene_mapping"] = dict(
        method="Concrete NYU HDF5 scenes joined to raw capture families across the labeled dataset",
        aliases="RGB and depth folders must agree. Alphabetic suffixes of a numbered capture family are grouped.",
        test_scene_groups=len(test_scenes),
        shared_with_official_development_groups=sorted(test_scenes & {records[i]["scene"] for i in development}),
        shared_with_either_calibration_development_experiment=sorted(
            test_scenes & {records[i]["scene"] for i in previous_ids}),
    )
    return rows, reference


def checked_map(path, ref):
    data = path.read_bytes()
    depth = pilot.check_prediction(np.load(io.BytesIO(data), allow_pickle=False))
    minimum, maximum = float(depth.min()), float(depth.max())
    if (minimum, maximum) != (float(ref["prediction_min_m"]), float(ref["prediction_max_m"])):
        raise ValueError(f"Legacy prediction extrema mismatch: {path}")
    return depth, hashlib.sha256(data).hexdigest(), len(data), minimum, maximum


def freeze(old, output):
    start = perf_counter()
    repo_branch = git(ROOT, "branch", "--show-current")
    if repo_branch != BRANCH:
        raise ValueError(f"Expected {BRANCH}, found {repo_branch}")
    repo_state = git(ROOT, "status", "--short", "--branch", "--untracked-files=all")
    LOG.info("Review checkout: %s", repo_state.replace("\n", " | "))
    LOG.info("Old checkout: %s", git(old, "status", "--short", "--branch", "--untracked-files=all").replace("\n", " | "))
    LOG.info("Preflight command recovery: changed a PowerShell rg filename wildcard to rg -g; no data read by failed command.")
    old_run, assets = locked_inputs(old)
    LOG.info("Verified input file SHA-256 against legacy CPU records and pinned shared assets.")
    dataset = NYU(old / DATASET)
    try:
        hashes, previous_ids, development = lock_development(old, dataset)
        config = dict(
            run_name=output.name, output=str(output), review_branch=repo_branch,
            review_head=git(ROOT, "rev-parse", "HEAD"), old_clone_head=git(old, "rev-parse", "HEAD"),
            unidepth_head=git(old / "external/UniDepth", "rev-parse", "HEAD"), software=software(),
            development_evidence_sha256=hashes, scales=SCALES, expected_images=654, crop=list(CROP),
            truth="NYU filled depths, transposed from 640x480", valid_gt="finite and strictly between 0.001 and 10 m",
            prediction="Read the same 480x640 pre-clip CPU FP32 metric map for both conditions",
            prediction_clip_m=[MIN_DEPTH, MAX_DEPTH], scale_before_clipping=True,
            aggregation="equal weighting of image-level metrics",
            legacy_metric_tolerance=TOLERANCE,
            legacy_mean_metrics=old_run["mean_metrics"], inference_provenance={k: old_run[k] for k in (
                "model", "model_revision", "upstream_commit", "device", "precision", "cpu_threads",
                "inference_input", "raw_output", "versions")},
            assets=assets, old_prediction_run=OLD_RUN.as_posix(),
            case_selection="Sort strictly improving and strictly regressing groups separately by signed AbsRel change then MATLAB ID; select the upper middle row in each group.",
            bootstrap=dict(seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS, generator="Python random.Random",
                           resampling_unit="paired capture scene", coverage=0.95,
                           statistic="image-weighted mean paired AbsRel change using all images of sampled scenes"),
        )
        if config["unidepth_head"] != old_run["upstream_commit"]:
            raise ValueError("Local UniDepth revision differs from cached runtime")
        ids, reference = official_manifest(old, config, dataset, previous_ids, development)
    finally:
        dataset.close()
    config["scoring_source_sha256"] = {p: sha256(ROOT / p) for p in (
        "scripts/run_smith_fixed_nyu.py", "scripts/verify_smith_fixed_nyu.py", "src/metric/data.py",
        "src/metric/metrics.py", "src/improvement/run_smith_scale_calibration.py",
        "src/improvement/run_smith_scene_holdout.py")}
    pilot.write_json(output / "frozen_config.json", config)
    pilot.write_rows(output / "test_ids.csv", ids)
    LOG.info("Frozen scales, scoring rules, case and bootstrap rules, scene mapping and official test IDs.")

    base = old / OLD_RUN
    legacy_hash_path = base / "prediction_sha256.json"
    legacy_hashes = None
    if legacy_hash_path.is_file():
        legacy_hashes = {Path(k.replace("\\", "/")).name: val
                         for k, val in pilot.read_json(legacy_hash_path).items()}
        if legacy_hashes.keys() != {Path(row["prediction_file"]).name for row in ids}:
            raise ValueError("Legacy per-prediction SHA-256 manifest coverage differs from official tests")
    inventory = []
    for row, ref in zip(ids, reference, strict=True):
        path = base / row["prediction_file"]
        _, digest, nbytes, minimum, maximum = checked_map(path, ref)
        if legacy_hashes is not None and legacy_hashes[path.name] != digest:
            raise ValueError(f"Legacy SHA-256 mismatch: {path}")
        inventory.append(dict(matlab_id=row["matlab_id"], prediction_file=row["prediction_file"],
                              sha256=digest, bytes=nbytes, min_m=minimum, max_m=maximum))
    pilot.write_rows(output / "prediction_manifest.csv", inventory)
    pilot.write_json(output / "preflight.json", dict(status="passed", images=len(ids),
        prediction_shape=[480, 640], prediction_dtype="float32", every_prediction_finite_and_positive=True,
        every_prediction_matches_legacy_extrema=True, existing_prediction_hash_manifest_available=legacy_hashes is not None,
        existing_prediction_hashes_checked=len(ids) if legacy_hashes is not None else 0,
        observed_prediction_sha256_recorded=len(inventory), frozen_config_sha256=sha256(output / "frozen_config.json"),
        test_ids_sha256=sha256(output / "test_ids.csv"),
        prediction_manifest_sha256=sha256(output / "prediction_manifest.csv"),
        seconds=perf_counter() - start))
    LOG.info("Preflight passed for %s original CPU maps. Prior per-map hash manifest available: %s.", len(inventory),
             legacy_hashes is not None)


def paired(rows, key):
    changes = [row[key] for row in rows]
    return dict(mean=mean(changes), median=median(changes), wins=sum(x < 0 for x in changes),
                losses=sum(x > 0 for x in changes), ties=sum(x == 0 for x in changes))


def aggregates(rows):
    return {method: {metric: mean(row[f"{method}_{metric}"] for row in rows) for metric in METRICS}
            for method in SCALES}


def scene_statistics(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["scene"]].append(row)
    result = []
    for scene, members in sorted(groups.items()):
        sides = aggregates(members)
        result.append(dict(scene=scene, images=len(members), matlab_ids=" ".join(str(r["matlab_id"]) for r in members),
                           **{f"{side}_{k}": value for side in SCALES for k, value in sides[side].items()},
                           absrel_delta_sum=sum(r["absrel_delta"] for r in members),
                           **{f"absrel_delta_{k}": value for k, value in paired(members, "absrel_delta").items()}))
    rng = random.Random(BOOTSTRAP_SEED)
    sampled_means = []
    for _ in range(BOOTSTRAP_DRAWS):
        draw = rng.choices(result, k=len(result))
        sampled_means.append(sum(r["absrel_delta_sum"] for r in draw) / sum(r["images"] for r in draw))
    interval = np.quantile(sampled_means, [0.025, 0.975]).tolist()
    winners = sorted(-r["absrel_delta_mean"] for r in result if r["absrel_delta_mean"] < 0)
    return result, dict(count=len(result), scene_equal_absrel_delta=paired(result, "absrel_delta_mean"),
                        paired_scene_bootstrap_95=interval,
                        top_five_share_of_gross_scene_improvement=sum(winners[-5:]) / sum(winners) if winners else 0.0)


def score(old, output, prepared):
    start = perf_counter()
    config = pilot.read_json(prepared / "frozen_config.json")
    preflight = pilot.read_json(prepared / "preflight.json")
    if (preflight["status"] != "passed" or config["scales"] != SCALES or config["crop"] != list(CROP)
            or config["prediction_clip_m"] != [MIN_DEPTH, MAX_DEPTH]):
        raise ValueError("Input run does not contain the fixed verified configuration")
    for file in ("frozen_config", "test_ids", "prediction_manifest"):
        suffix = ".json" if file == "frozen_config" else ".csv"
        if sha256(prepared / f"{file}{suffix}") != preflight[f"{file}_sha256"]:
            raise ValueError(f"Frozen input artifact changed: {file}")
    for name, expected in config["scoring_source_sha256"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Scoring code changed after preflight: {name}")
    for key in ("dataset", "splits", "legacy_metrics", "legacy_run", "legacy_acceptance"):
        asset = config["assets"][key]
        if sha256(old / asset["relative_path"]) != asset["sha256"]:
            raise ValueError(f"Frozen local asset changed: {key}")
    ids = pilot.read_rows(prepared / "test_ids.csv")
    inventory = pilot.read_rows(prepared / "prediction_manifest.csv")
    refs = pilot.read_rows(old / OLD_RUN / "per_image.csv")
    if len(ids) != config["expected_images"]:
        raise ValueError("Wrong number of official test rows")
    rows = []
    differences = {k: 0.0 for k in METRICS}
    endpoint_counts = dict(lower=0, upper=0)
    with h5py.File(old / DATASET, "r") as data:
        for entry, record, ref in zip(ids, inventory, refs, strict=True):
            image_id = int(entry["matlab_id"])
            file = entry["prediction_file"]
            if (image_id != int(record["matlab_id"]) or image_id != int(ref["index_matlab"])
                    or file != ref["prediction_file"] or file != record["prediction_file"]):
                raise ValueError(f"Prediction identity changed for {image_id}")
            raw, digest, nbytes, _, _ = checked_map(old / OLD_RUN / file, ref)
            if (digest, nbytes) != (record["sha256"], int(record["bytes"])):
                raise ValueError(f"Prediction bytes changed after preflight for {image_id}")
            gt = data["depths"][image_id - 1].T
            y0, y1, x0, x1 = CROP
            cropped = gt[y0:y1, x0:x1].astype(np.float64)
            endpoint_counts["lower"] += int(np.count_nonzero(cropped == MIN_DEPTH))
            endpoint_counts["upper"] += int(np.count_nonzero(cropped == MAX_DEPTH))
            raw = raw.astype(np.float64)
            metrics = {name: evaluate_image(raw * scale, gt) for name, scale in SCALES.items()}
            for key, col in OLD_METRICS.items():
                diff = abs(metrics["baseline"][key] - float(ref[col]))
                differences[key] = max(diff, differences[key])
            if any(value > TOLERANCE for value in differences.values()) or (
                metrics["baseline"]["valid_pixels"] != metrics["calibrated"]["valid_pixels"]
                or metrics["baseline"]["valid_pixels"] != int(ref["valid_pixels"])
            ):
                raise ValueError(f"Legacy baseline mismatch for ID {image_id}: max metric differences {differences}")
            row = {**entry, **{f"{side}_{k}": value for side in SCALES for k, value in metrics[side].items()}}
            row["absrel_delta"] = metrics["calibrated"]["absrel"] - metrics["baseline"]["absrel"]
            rows.append(row)

    scenes, scene_summary = scene_statistics(rows)
    cases = {}
    for key, sign in (("improvement", -1), ("regression", 1)):
        examples = sorted((r for r in rows if sign * r["absrel_delta"] > 0),
                          key=lambda r: (r["absrel_delta"], int(r["matlab_id"])))
        if examples:
            cases[key] = examples[len(examples) // 2]
    pilot.write_rows(output / "per_image_metrics.csv", rows)
    pilot.write_rows(output / "per_scene_metrics.csv", scenes)
    pilot.write_json(output / "case_selection.json", dict(rule=config["case_selection"], cases=cases))
    pilot.write_json(output / "summary.json", dict(
        images=len(rows), valid_pixels=sum(r["baseline_valid_pixels"] for r in rows), scales=SCALES,
        **aggregates(rows), absrel_delta=paired(rows, "absrel_delta"),
        legacy_baseline_max_absolute_per_image_difference=differences, gt_endpoint_pixels_in_crop=endpoint_counts,
        scene=scene_summary, model_inferences=0, seconds=perf_counter() - start))
    LOG.info("Scored %s paired tests from immutable input maps. Legacy baseline max deviations %s; GT endpoints %s.",
             len(rows), differences, endpoint_counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    parser.add_argument("--old-clone", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prepared", type=Path, help="Use the prepared artifact directory for a separate reproduction")
    args = parser.parse_args()
    old, output = args.old_clone.resolve(), args.output.resolve()
    prepared = (args.prepared or output).resolve()
    if output.is_relative_to(old):
        parser.error("Output must be outside the legacy asset checkout")
    if args.stage == "freeze" or prepared != output:
        output.mkdir(parents=True, exist_ok=False)
    elif (output / "summary.json").exists():
        parser.error("This output already contains a formal summary")
    log_to(output)
    LOG.info("Starting %s with %s", args.stage, software())
    try:
        if args.stage == "freeze":
            freeze(old, output)
        else:
            score(old, output, prepared)
    except Exception:
        LOG.exception("Stage %s failed", args.stage)
        raise
    LOG.info("Stage %s complete", args.stage)
    print(f"{args.stage} complete: {output}", flush=True)


if __name__ == "__main__":
    main()


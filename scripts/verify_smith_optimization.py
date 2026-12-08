"""Recompute NYU optimization checks from CSV, optionally verify scores from development maps."""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np


METRICS = ("absrel", "rmse", "delta1")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def equal(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)


def check_split(out, config):
    split = {int(r["matlab_id"]): r for r in table(out / "split.csv")}
    cv = {i for i, r in split.items() if r["role"] == "cv"}
    final = {i for i, r in split.items() if r["role"] == "final"}
    cv_scenes = {split[i]["scene"] for i in cv}
    final_scenes = {split[i]["scene"] for i in final}
    excluded = {r["scene"]: set(r["used_development_ids"]) for r in read(out / "excluded_prior_scenes.json")}
    check(len(split) == 795 and len(cv) == 240 and len(final) == 30 and len(final_scenes) == len(final)
          and not (cv_scenes & final_scenes) and set(excluded) == cv_scenes
          and set.union(*excluded.values()) == cv, "Invalid split or exclusion coverage")
    check(all(bool(r["prior_cohort"]) == (i in cv) for i, r in split.items()), "Unexpected prior cohort coverage")
    for field in ("scene_label", "raw_capture_family"):
        check(not ({split[i][field] for i in cv} & {split[i][field] for i in final}),
              f"Historical and final {field} overlap")
    check(all(r["role"] in ("final", "reserved_final_scene") for r in split.values() if r["scene"] in final_scenes),
          "Image from reserved final scene present in CV")
    folds = defaultdict(set)
    for i in cv:
        folds[split[i]["scene"]].add(split[i]["fold"])
    check(all(len(f) == 1 for f in folds.values()), "Capture group crosses CV folds")
    check([sum(split[i]["fold"] == str(f) for i in cv) for f in range(config["folds"])]
          == config["counts"]["cv_fold_images"], "Fold sizes disagree")
    return split, cv, final


def independent_distribution(values, grouped, seed, draws):
    positive = [x for x in values if x > 0]
    sums, sizes = zip(*[(sum(g), len(g)) for _, g in sorted(grouped.items())])
    idx = np.random.default_rng(seed).integers(len(sizes), size=(draws, len(sizes)))
    rates = np.array(sums)[idx].sum(axis=1) / np.array(sizes)[idx].sum(axis=1)
    return dict(mean=mean(values), median=median(values), wins=sum(v < 0 for v in values),
                losses=len(positive), ties=sum(v == 0 for v in values),
                loss_mean=mean(positive) if positive else 0, loss_max=max(positive, default=0),
                loss_p95=float(np.quantile(positive, .95)) if positive else 0,
                scene_wins=sum(sum(g) < 0 for g in grouped.values()),
                scene_losses=sum(sum(g) > 0 for g in grouped.values()),
                scene_interval_95=np.quantile(rates, [.025, .975]).tolist())


def verify_scores(out, stage, ids, split, config, methods):
    actual = defaultdict(dict)
    scene_rows = {(r["method"], r["scene"]): r for r in table(out / f"{stage}_per_scene.csv")}
    report = read(out / f"{stage}_summary.json")["methods"]
    for row in table(out / f"{stage}_per_image.csv"):
        i = int(row["matlab_id"])
        m = row["method"]
        check(i in ids and i not in actual[m] and row["scene"] == split[i]["scene"]
              and row["fold"] == split[i]["fold"], f"Pairing error {stage} {i} {m}")
        actual[m][i] = row
    check(set(actual) == set(report) == set(methods) and all(set(g) == ids for g in actual.values()),
          f"Incomplete {stage} comparison")
    for m, by_id in actual.items():
        group = defaultdict(list)
        for i, row in by_id.items():
            check(int(row["valid_pixels"]) == int(actual["raw"][i]["valid_pixels"]) > 0,
                  f"Mask changed for {stage} {i}")
            group[row["scene"]].append(i)
        check(len(group) == report[m]["scenes"] and len(by_id) == report[m]["images"], "Scene counts differ")
        for k in METRICS:
            equal(mean(float(r[k]) for r in by_id.values()), report[m][k])
        for label, ref in (("fixed", "fixed094"), ("raw", "raw")):
            deltas = {i: float(row["absrel"]) - float(actual[ref][i]["absrel"]) for i, row in by_id.items()}
            equal(list(deltas.values()), [float(r[f"absrel_delta_vs_{label}"]) for r in by_id.values()])
            by_scene = {scene: [deltas[i] for i in members] for scene, members in group.items()}
            for scene, members in group.items():
                rec = scene_rows[m, scene]
                check(int(rec["images"]) == len(members) and list(map(int, rec["matlab_ids"].split())) == members,
                      f"Per-scene membership mismatch {scene}")
                equal(mean(by_scene[scene]), float(rec[f"delta_vs_{label}"]))
                equal([mean(float(by_id[i][k]) for i in members) for k in METRICS], [float(rec[k]) for k in METRICS])
            stats = independent_distribution(list(deltas.values()), by_scene,
                                             config["bootstrap"]["seed"], config["bootstrap"]["draws"])
            for k, v in stats.items():
                equal(v, report[m]["comparisons"][label][k])
            if label == "fixed":
                for f in set(r["fold"] for r in by_id.values()):
                    equal(mean(v for i, v in deltas.items() if by_id[i]["fold"] == f), report[m]["fold_deltas_vs_fixed"][f])
    check(len(scene_rows) == sum(r["scenes"] for r in report.values()), "Extra scene rows")
    return actual


def check_decisions(out, config):
    frozen = read(out / "frozen_final_model.json")
    cv = read(out / "cv_summary.json")
    policy = config["selection"]

    def evaluate(methods, method, folds):
        new, ref = methods[method], methods["fixed094"]
        a, b = new["comparisons"]["fixed"], new["comparisons"]["raw"]
        checks = dict(absrel=a["mean"] <= -policy["min_absrel_gain_vs_fixed"],
            cluster_interval=a["scene_interval_95"][1] < 0,
            rmse=new["rmse"] - ref["rmse"] <= policy["max_rmse_increase_m"],
            delta1=ref["delta1"] - new["delta1"] <= policy["max_delta1_drop"],
            worst_vs_fixed=a["loss_max"] <= policy["max_additional_absrel_worst_vs_fixed"],
            p95_vs_raw=b["loss_p95"] - ref["comparisons"]["raw"]["loss_p95"] <= policy["max_raw_loss_p95_increase"],
            fewer_losses_vs_raw=b["losses"] < ref["comparisons"]["raw"]["losses"])
        if folds:
            checks["folds"] = sum(v < 0 for v in new["fold_deltas_vs_fixed"].values()) >= policy["min_winning_folds"]
        return checks

    verified = {m: evaluate(cv["methods"], m, True) for m in config["candidate_order"]}
    check(verified == cv["selection_guards"], "CV selection checks changed")
    eligible = [m for m, flags in verified.items() if all(flags.values())]
    selected = None
    if eligible:
        best = min(cv["methods"][m]["absrel"] for m in eligible)
        selected = next(m for m in eligible if cv["methods"][m]["absrel"] <= best + policy["simplicity_tolerance"])
    check(eligible == frozen["eligible"] and selected == frozen["selected"], "Selected model fails frozen rules")
    final = read(out / "final_summary.json")
    flags = evaluate(final["methods"], selected, False) if selected else {}
    recommended = selected if selected and all(flags.values()) else "fixed094"
    check(flags == final["selection_guards"] and recommended == final["recommended"], "Final gate mismatch")
    return selected, recommended


def check_raw(out, old, split, cv, final, config):
    import h5py
    from scipy.io import loadmat

    ds = old / "data/nyu/nyu_depth_v2_labeled.mat"
    dev = loadmat(old / "data/nyu/splits.mat", variable_names=["trainNdxs"])["trainNdxs"]
    check(set(map(int, dev.ravel())) == set(split), "Split includes something other than official development IDs")
    manifest = {int(r["matlab_id"]): r for r in table(out / "development_prediction_manifest.csv")}
    folded = read(out / "cv_summary.json")["fold_models"]
    selected = read(out / "frozen_final_model.json")
    largest_error = 0.0
    checks = 0
    with h5py.File(ds, "r") as f:
        for stage, methods in (("cv", cv), ("final", final)):
            for i in methods["raw"]:
                cached = manifest[i]
                path = Path(cached["path"])
                check(path.name == f"nyu_{i-1:04d}.npy" and "test654" not in str(path).lower(), "Unexpected prediction source")
                blob = path.read_bytes()
                check(hashlib.sha256(blob).hexdigest() == cached["sha256"], f"Cache changed {i}")
                raw = np.load(io.BytesIO(blob), allow_pickle=False)
                check(raw.shape == (480, 640) and raw.dtype == np.float32 and np.isfinite(raw).all()
                      and raw.min() > 0, f"Invalid raw map {i}")
                gt = f["depths"][i-1][41:601, 45:471].T.astype("f8")
                mask = np.isfinite(gt) & (gt > .001) & (gt < 10)
                x, gt = raw[45:471, 41:601][mask].astype("f8"), gt[mask]
                for m, group in methods.items():
                    row = group[i]
                    if m in ("raw", "fixed094"):
                        expected = (1 if m == "raw" else .94, 0)
                    else:
                        model = folded[row["fold"]][m] if stage == "cv" else selected["fit"]
                        if m == "ridge":
                            low, mid, high = np.percentile(raw, [10, 50, 90])
                            z = (np.array([np.log(mid), (high-low)/mid]) - model["center"]) / model["sd"]
                            absolute = .94 + sum(a*b for a, b in zip([1, *z], model["coefficients"]))
                            expected = (np.clip(absolute, *config["ridge"]["scale_range"]), 0)
                        else:
                            expected = model["a"], model["b"]
                    equal(expected, [float(row["scale"]), float(row["offset_m"])])
                    p = np.maximum(.001, np.minimum(10, x * expected[0] + expected[1]))
                    error, ratio = p - gt, p / gt
                    values = [np.mean(np.abs(error) / gt), np.sqrt(np.mean(error * error)),
                              np.count_nonzero((ratio > .8) & (ratio < 1.25)) / len(gt)]
                    saved = [float(row[k]) for k in METRICS]
                    equal(values, saved)
                    check(len(gt) == int(row["valid_pixels"]), f"Raw count mismatch {i} {m}")
                    largest_error = max(largest_error, max(abs(a-b) for a,b in zip(values, saved)))
                    checks += 1
    return dict(stage_image_method_rows=checks, distinct_maps=len(manifest), max_metric_discrepancy=largest_error)


def verify(out, old=None):
    start = perf_counter()
    config = read(out / "frozen_config.json")
    split, cv_ids, final_ids = check_split(out, config)
    selected, recommended = check_decisions(out, config)
    cv = verify_scores(out, "cv", cv_ids, split, config, ("raw", "fixed094", *config["candidate_order"]))
    final = verify_scores(out, "final", final_ids, split, config,
                          ("raw", "fixed094", selected) if selected else ("raw", "fixed094"))
    comparison = {(r["stage"], r["method"]): r for r in table(out / "candidate_comparison.csv")}
    check(set(comparison) == {(stage, m) for stage, data in (("cv", cv), ("final", final)) for m in data},
          "Candidate comparison coverage mismatch")
    for (stage, m), row in comparison.items():
        result = read(out / f"{stage}_summary.json")["methods"][m]
        equal([float(row[k]) for k in ("images", "scenes", *METRICS)], [result[k] for k in ("images", "scenes", *METRICS)])
        for base in ("fixed", "raw"):
            for k, v in result["comparisons"][base].items():
                if k != "scene_interval_95":
                    equal(float(row[f"vs_{base}_{k}"]), v)
        equal([float(row["fixed_interval_lo"]), float(row["fixed_interval_hi"])],
              result["comparisons"]["fixed"]["scene_interval_95"])
    receipt = dict(status="passed", split_official_development_count=len(split), cv_images=len(cv_ids),
                   final_images=len(final_ids), csv_scene_paired_intervals_and_gates=True,
                   selected=selected, recommended=recommended)
    if old:
        receipt["independent_raw_metrics"] = check_raw(out, old, split, cv, final, config)
    receipt["seconds"] = perf_counter() - start
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--old-clone", type=Path, help="Optional assets enable independent raw rescoring")
    args = parser.parse_args()
    result = verify(args.run, args.old_clone)
    print(json.dumps(result, indent=2))
    if args.old_clone:
        with (args.run / "verification.json").open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()


"""Fit the frozen NYU development candidates and score the untouched scene split."""

import argparse
from collections import defaultdict
import hashlib
import io
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import h5py
import numpy as np

from scripts.prepare_smith_optimization import AFFINE, CONFIG, DEFAULT, FIXED_SCALE, FOLDS, OLD, SINGLE
from src.improvement import run_smith_scale_calibration as pilot
from src.metric.metrics import CROP, MAX_DEPTH, MIN_DEPTH, evaluate_image


METRICS = ("absrel", "rmse", "delta1")
PARAMETERS = [(a, 0.0) for a in SINGLE] + AFFINE
METHODS = ("raw", "fixed094", "single", "affine", "ridge")


def raw_and_truth(data, entry, cache):
    image_id = int(entry["matlab_id"])
    cached = cache[image_id]
    path = Path(cached["path"])
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != cached["sha256"] or path.name != f"nyu_{image_id-1:04d}.npy":
        raise ValueError(f"Invalid CPU map identity for {image_id}")
    raw = pilot.check_prediction(np.load(io.BytesIO(blob), allow_pickle=False))
    return raw, data["depths"][image_id - 1].T


def features(raw):
    low, mid, high = np.percentile(raw, [10, 50, 90])
    return [np.log(mid), (high - low) / mid]


def preference(params):
    a, b = params
    return abs(a - FIXED_SCALE) + abs(b), a, b


def minimum(losses, count):
    return min(range(count), key=lambda i: (losses[i], *preference(PARAMETERS[i])))


def fit_models(ids, losses, descriptors):
    fit = np.array(ids)
    means = np.mean(losses[fit], axis=0)
    best_single = minimum(means, len(SINGLE))
    best_affine = min(range(len(SINGLE), len(PARAMETERS)),
                      key=lambda i: (means[i], *preference(PARAMETERS[i])))
    oracle = np.array([SINGLE[minimum(losses[i], len(SINGLE))] for i in fit])
    x = descriptors[fit]
    center = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd < 1e-12] = 1.0
    design = np.column_stack((np.ones(len(fit)), (x - center) / sd))
    penalty = CONFIG["ridge"]["penalty"]
    weights = np.linalg.solve(design.T @ design / len(fit) + penalty * np.eye(design.shape[1]),
                              design.T @ (oracle - FIXED_SCALE) / len(fit))
    return {
        "single": dict(a=PARAMETERS[best_single][0], b=0.0, training_absrel=float(means[best_single])),
        "affine": dict(a=PARAMETERS[best_affine][0], b=PARAMETERS[best_affine][1],
                       training_absrel=float(means[best_affine])),
        "ridge": dict(center=center.tolist(), sd=sd.tolist(), coefficients=weights.tolist(),
                      training_target_mean=float(oracle.mean())),
    }


def training_tables(data, cv, cache, output):
    losses, descriptors = [], []
    y0, y1, x0, x1 = CROP
    for row in cv:
        raw, truth = raw_and_truth(data, row, cache)
        gt = truth[y0:y1, x0:x1].astype(np.float64)
        keep = np.isfinite(gt) & (gt > MIN_DEPTH) & (gt < MAX_DEPTH)
        truth = gt[keep]
        if not len(truth):
            raise ValueError(f"No valid filled depth for {row['matlab_id']}")
        pred = raw[y0:y1, x0:x1][keep].astype(np.float64)
        weight, residual = 1.0 / truth, np.empty_like(truth)
        scores = []
        for a, b in PARAMETERS:
            np.multiply(pred, a, out=residual)
            residual += b
            np.clip(residual, MIN_DEPTH, MAX_DEPTH, out=residual)
            residual -= truth
            np.abs(residual, out=residual)
            residual *= weight
            scores.append(float(residual.mean()))
        losses.append(scores)
        descriptors.append(features(raw))
    pilot.write_rows(output / "cv_training_inputs.csv", [
        dict(matlab_id=row["matlab_id"], scene=row["scene"], fold=row["fold"],
             feature_log_median=float(x[0]), feature_relative_span=float(x[1]),
             **{f"loss_{i:02d}": value for i, value in enumerate(scores)})
        for row, x, scores in zip(cv, descriptors, losses, strict=True)])
    return np.array(losses), np.array(descriptors)


def transform_for(method, models, raw):
    if method == "raw":
        return 1.0, 0.0
    if method == "fixed094":
        return FIXED_SCALE, 0.0
    fitted = models[method]
    if method == "ridge":
        descriptor = (features(raw) - np.array(fitted["center"])) / np.array(fitted["sd"])
        scale = FIXED_SCALE + np.dot(np.r_[1.0, descriptor], fitted["coefficients"])
        return float(np.clip(scale, *CONFIG["ridge"]["scale_range"])), 0.0
    return fitted["a"], fitted["b"]


def score_rows(data, entries, cache, fold_models, methods):
    rows = []
    for entry in entries:
        raw, gt = raw_and_truth(data, entry, cache)
        models = fold_models[entry["fold"]]
        measure = {}
        for method in methods:
            a, b = transform_for(method, models, raw)
            measure[method] = dict(scale=a, offset_m=b, **evaluate_image(raw.astype(np.float64) * a + b, gt))
        for method, result in measure.items():
            rows.append(dict(matlab_id=int(entry["matlab_id"]), scene=entry["scene"], fold=entry["fold"],
                             method=method, **result,
                             absrel_delta_vs_fixed=result["absrel"] - measure["fixed094"]["absrel"],
                             absrel_delta_vs_raw=result["absrel"] - measure["raw"]["absrel"]))
    return rows


def paired(values):
    positives = [v for v in values if v > 0]
    return dict(mean=mean(values), median=median(values), wins=sum(v < 0 for v in values),
                losses=len(positives), ties=sum(v == 0 for v in values),
                loss_mean=mean(positives) if positives else 0.0,
                loss_p95=float(np.quantile(positives, 0.95)) if positives else 0.0,
                loss_max=max(positives, default=0.0))


def scene_interval(by_scene, column):
    sums = np.array([sum(row[column] for row in entries) for entries in by_scene.values()])
    counts = np.array([len(entries) for entries in by_scene.values()])
    rng = np.random.default_rng(CONFIG["bootstrap"]["seed"])
    draws = rng.integers(len(counts), size=(CONFIG["bootstrap"]["draws"], len(counts)))
    return np.quantile(sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [0.025, 0.975]).tolist()


def summarize(rows, methods):
    summary, scene_rows = {}, []
    for method in methods:
        group = [r for r in rows if r["method"] == method]
        by_scene = defaultdict(list)
        for row in sorted(group, key=lambda r: r["scene"]):
            by_scene[row["scene"]].append(row)
        for scene, members in by_scene.items():
            scene_rows.append(dict(method=method, scene=scene, images=len(members),
                matlab_ids=" ".join(str(r["matlab_id"]) for r in members),
                **{k: mean(r[k] for r in members) for k in METRICS},
                **{f"delta_vs_{base}": mean(r[f"absrel_delta_vs_{base}"] for r in members)
                   for base in ("fixed", "raw")}))
        folds = sorted(set(r["fold"] for r in group))
        metrics = {k: mean(r[k] for r in group) for k in METRICS}
        comparisons = {}
        for base in ("fixed", "raw"):
            key = f"absrel_delta_vs_{base}"
            comparisons[base] = {**paired([r[key] for r in group]),
                                 "scene_interval_95": scene_interval(by_scene, key),
                                 "scene_wins": sum(mean(r[key] for r in g) < 0 for g in by_scene.values()),
                                 "scene_losses": sum(mean(r[key] for r in g) > 0 for g in by_scene.values())}
        summary[method] = dict(images=len(group), scenes=len(by_scene), **metrics, comparisons=comparisons,
                               fold_deltas_vs_fixed={f: mean(r["absrel_delta_vs_fixed"] for r in group
                                                            if r["fold"] == f) for f in folds})
    return summary, scene_rows


def guards(candidate, baseline, cv):
    fixed, raw = (candidate["comparisons"][ref] for ref in ("fixed", "raw"))
    policy = CONFIG["selection"]
    result = dict(
        absrel=fixed["mean"] <= -policy["min_absrel_gain_vs_fixed"],
        cluster_interval=fixed["scene_interval_95"][1] < 0,
        rmse=candidate["rmse"] - baseline["rmse"] <= policy["max_rmse_increase_m"],
        delta1=baseline["delta1"] - candidate["delta1"] <= policy["max_delta1_drop"],
        worst_vs_fixed=fixed["loss_max"] <= policy["max_additional_absrel_worst_vs_fixed"],
        p95_vs_raw=raw["loss_p95"] - baseline["comparisons"]["raw"]["loss_p95"] <= policy["max_raw_loss_p95_increase"],
        fewer_losses_vs_raw=raw["losses"] < baseline["comparisons"]["raw"]["losses"])
    if cv:
        result["folds"] = sum(x < 0 for x in candidate["fold_deltas_vs_fixed"].values()) >= policy["min_winning_folds"]
    return result


def save_stage(output, stage, scores, methods):
    summary, scenes = summarize(scores, methods)
    pilot.write_rows(output / f"{stage}_per_image.csv", scores)
    pilot.write_rows(output / f"{stage}_per_scene.csv", scenes)
    return summary


def run_cv(data, cv, cache, output):
    start = perf_counter()
    losses, descriptors = training_tables(data, cv, cache, output)
    fold_models = {}
    for fold in map(str, range(FOLDS)):
        train = [i for i, r in enumerate(cv) if r["fold"] != fold]
        fold_models[fold] = fit_models(train, losses, descriptors)
    summary = save_stage(output, "cv", score_rows(data, cv, cache, fold_models, METHODS), METHODS)
    checks = {m: guards(summary[m], summary["fixed094"], cv=True) for m in METHODS[2:]}
    eligible = [m for m, result in checks.items() if all(result.values())]
    selected = None
    if eligible:
        best = min(summary[m]["absrel"] for m in eligible)
        selected = next(m for m in eligible if summary[m]["absrel"] - best <= CONFIG["selection"]["simplicity_tolerance"])
    model = fit_models(list(range(len(cv))), losses, descriptors)[selected] if selected else None
    pilot.write_json(output / "cv_summary.json", {"methods": summary, "fold_models": fold_models,
                                                  "selection_guards": checks, "seconds": perf_counter() - start})
    pilot.write_json(output / "frozen_final_model.json", {"selected": selected, "fit": model, "eligible": eligible})
    print(f"Finished CV in {perf_counter() - start:.2f}s. Chosen for final: {selected}.", flush=True)


def run_final(data, final, cache, output):
    start = perf_counter()
    frozen = pilot.read_json(output / "frozen_final_model.json")
    selected = frozen["selected"]
    methods = METHODS[:2] + (selected,) if selected else METHODS[:2]
    scores = score_rows(data, final, cache, {"": {selected: frozen["fit"]}}, methods)
    summary = save_stage(output, "final", scores, methods)
    checks = guards(summary[selected], summary["fixed094"], cv=False) if selected else {}
    recommended = selected if selected and all(checks.values()) else "fixed094"
    pilot.write_json(output / "final_summary.json", {"methods": summary, "selection_guards": checks,
                                                     "recommended": recommended, "seconds": perf_counter() - start})
    print(f"Finished final in {perf_counter() - start:.2f}s. Recommended: {recommended}.", flush=True)


def candidate_table(output):
    rows = []
    for stage in ("cv", "final"):
        info = pilot.read_json(output / f"{stage}_summary.json")
        for method, metrics in info["methods"].items():
            fixed = metrics["comparisons"]["fixed"]
            raw = metrics["comparisons"]["raw"]
            rows.append(dict(stage=stage, method=method, images=metrics["images"], scenes=metrics["scenes"],
                             **{k: metrics[k] for k in METRICS},
                             **{f"vs_{base}_{k}": value for base, stats in (("fixed", fixed), ("raw", raw))
                                for k, value in stats.items() if k != "scene_interval_95"},
                             fixed_interval_lo=fixed["scene_interval_95"][0], fixed_interval_hi=fixed["scene_interval_95"][1]))
    pilot.write_rows(output / "candidate_comparison.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cv", "final"))
    parser.add_argument("--old-clone", type=Path, default=OLD)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    output = args.output.resolve()
    plan = pilot.read_json(output / "frozen_config.json")
    if any(plan[k] != v for k, v in CONFIG.items()) or (output / f"{args.stage}_summary.json").exists():
        raise ValueError("Frozen configuration differs or this stage already finished")
    entries = pilot.read_rows(output / "split.csv")
    subset = [r for r in entries if r["role"] == args.stage]
    cache = {int(r["matlab_id"]): r for r in pilot.read_rows(output / "development_prediction_manifest.csv")}
    if (len(subset) != plan["counts"][f"{args.stage}_images"]
            or set(cache) != {int(r["matlab_id"]) for r in entries if r["role"] in ("cv", "final")}):
        raise ValueError("Selected IDs differ from the CPU prediction manifest")
    with h5py.File(args.old_clone / "data/nyu/nyu_depth_v2_labeled.mat", "r") as data:
        if args.stage == "cv":
            run_cv(data, subset, cache, output)
        else:
            run_final(data, subset, cache, output)
            candidate_table(output)


if __name__ == "__main__":
    main()


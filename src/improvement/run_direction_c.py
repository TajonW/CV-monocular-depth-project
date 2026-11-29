"""Tune, freeze and evaluate Direction C on the official NYU splits."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np
import yaml

from src.metric.data import NYU, load_splits
from src.metric.metrics import CROP, MAX_DEPTH, MIN_DEPTH, evaluate_image
from src.monocular.run_framewise import sha256, write_json
from .edge_refinement import guided_filter, mix, prediction_boundary_weights, truth_boundary_band

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("baseline", "local_smoothing", "global_rgb", "local_rgb")
METRICS = ("absrel", "rmse", "delta1", "boundary_absrel", "nonboundary_absrel", "postprocess_ms")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_prediction(directory, index, digest):
    path = directory / "predictions" / f"{index:06d}.npy"
    if sha256(path) != digest:
        raise ValueError(f"Changed or unexpected prediction: {path}")
    depth = np.load(path, allow_pickle=False)
    if depth.shape != (480, 640) or depth.dtype != np.float32 or not np.isfinite(depth).all():
        raise ValueError(f"Invalid depth map: {path}")
    return depth


def boundary_weights(depth, settings):
    return prediction_boundary_weights(depth, settings["prediction_stride"], settings["prediction_jump"],
                                       settings["prediction_expansion"])


def grayscale(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2GRAY)


def crop_masks(truth, settings):
    y1, y2, x1, x2 = CROP
    crop = np.s_[y1:y2, x1:x2]
    gt = truth[crop].astype(np.float64)
    valid = np.isfinite(gt) & (gt > MIN_DEPTH) & (gt < MAX_DEPTH)
    boundary = truth_boundary_band(gt, valid, settings["gt_jump_ratio"], settings["gt_expansion"])
    return crop, valid, boundary[valid], gt[valid]


def relative_errors(pred, crop, valid, gt):
    depths = np.clip(pred[crop][valid].astype(np.float64), MIN_DEPTH, MAX_DEPTH)
    return np.abs(depths - gt) / gt


def region_mean(errors, mask):
    return float(errors[mask].mean()) if mask.any() else None


def compare(rgb, depth, settings, params):
    """Keep RGB filtering identical across the two RGB arms."""
    start = perf_counter()
    weights = boundary_weights(depth, settings)
    weight_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    smoothed = guided_filter(np.full_like(depth, 0.5), depth, params["radius"], params["epsilon"])
    local_smoothing = mix(depth, smoothed, params["alpha"], weights)
    smoothing_ms = (perf_counter() - start) * 1000 + weight_ms
    start = perf_counter()
    guided = guided_filter(grayscale(rgb), depth, params["radius"], params["epsilon"])
    guide_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    global_rgb = mix(depth, guided, params["alpha"], 1)
    global_ms = guide_ms + (perf_counter() - start) * 1000
    start = perf_counter()
    local_rgb = mix(depth, guided, params["alpha"], weights)
    local_ms = guide_ms + weight_ms + (perf_counter() - start) * 1000
    return dict(zip(METHODS, (depth, local_smoothing, global_rgb, local_rgb))), weights, (
        0.0, smoothing_ms, global_ms, local_ms
    )


def evaluate_split(ids, load, dataset, settings, params, title, save_depth=None):
    rows = []
    for order, index in enumerate(ids, 1):
        rgb, truth = dataset.get(index)
        original = load(index)
        if order == 1:
            compare(rgb, original, settings, params)
        preds, weights, times = compare(rgb, original, settings, params)
        crop, valid, edge, gt = crop_masks(truth, settings)
        if not np.array_equal(original[weights == 0], preds["local_rgb"][weights == 0]):
            raise RuntimeError(f"Local refinement changed a pixel outside its mask: {index}")
        if save_depth is not None:
            np.save(save_depth / f"{index:06d}.npy", preds["local_rgb"], allow_pickle=False)
        for (method, depth), elapsed in zip(preds.items(), times):
            scores = evaluate_image(depth, truth)
            errors = relative_errors(depth, crop, valid, gt)
            rows.append(dict(index_zero_based=index, matlab_index=index + 1, method=method, **scores,
                             boundary_absrel=region_mean(errors, edge), nonboundary_absrel=region_mean(errors, ~edge),
                             boundary_pixels=int(edge.sum()), nonboundary_pixels=int((~edge).sum()),
                             candidate_fraction=float(np.count_nonzero(weights[crop][valid]) / len(gt)),
                             changed_fraction=float(np.count_nonzero(depth[crop][valid] != original[crop][valid]) / len(gt)),
                             postprocess_ms=elapsed))
        if order % 100 == 0 or order == len(ids):
            print(f"{title}: {order}/{len(ids)} images", flush=True)
    return rows


def means(rows):
    results = {}
    for method in METHODS:
        group = [row for row in rows if row["method"] == method]
        scores = {}
        for metric in (*METRICS, "changed_fraction", "candidate_fraction"):
            values = [row[metric] for row in group if row[metric] is not None]
            scores[metric] = float(np.mean(values)) if values else None
        results[method] = dict(images=len(group),
                               boundary_images=sum(row["boundary_pixels"] > 0 for row in group),
                               nonboundary_images=sum(row["nonboundary_pixels"] > 0 for row in group), **scores)
    return results


def search(ids, load, dataset, settings):
    variants = list(product(*(settings["search"][key] for key in ("radius", "epsilon", "alpha"))))
    errors = np.zeros((len(variants) + 1, len(ids), 2), np.float64)
    errors.fill(np.nan)
    for pos, index in enumerate(ids):
        rgb, truth = dataset.get(index)
        depth = load(index)
        crop, valid, edge, gt = crop_masks(truth, settings)
        base = relative_errors(depth, crop, valid, gt)
        errors[0, pos] = [base.mean(), region_mean(base, edge)]
        w = boundary_weights(depth, settings)[crop][valid]
        gray = grayscale(rgb)
        raw = depth[crop][valid]
        for radius, epsilon in dict.fromkeys((r, e) for r, e, _ in variants):
            candidate = guided_filter(gray, depth, radius, epsilon)[crop][valid]
            for k, (r, e, alpha) in enumerate(variants, 1):
                if (r, e) != (radius, epsilon):
                    continue
                updated = np.clip(mix(raw, candidate, alpha, w).astype(np.float64), MIN_DEPTH, MAX_DEPTH)
                err = np.abs(updated - gt) / gt
                errors[k, pos] = [err.mean(), region_mean(err, edge)]
        if (pos + 1) % 100 == 0 or pos + 1 == len(ids):
            print(f"Grid search: {pos + 1}/{len(ids)} images, {len(variants)} settings", flush=True)
    average = np.nanmean(errors, axis=1)
    base = average[0]
    rows = [
        dict(radius=radius, epsilon=epsilon, alpha=alpha, absrel=float(full), boundary_absrel=float(edge),
             delta_absrel=float(full - base[0]), delta_boundary_absrel=float(edge - base[1]),
             within_budget=bool(full - base[0] <= settings["max_absrel_increase"]))
        for (radius, epsilon, alpha), (full, edge) in zip(variants, average[1:])
    ]
    feasible = [r for r in rows if r["within_budget"]]
    if feasible:
        best = min(feasible, key=lambda r: (r["boundary_absrel"], r["absrel"]))
    else:
        # A prespecified fallback for a diagnostic comparison when every configuration fails the budget.
        best = min(rows, key=lambda r: (r["absrel"], r["boundary_absrel"]))
    for row in rows:
        row["selected"] = row is best
    return rows, dict(absrel=float(base[0]), boundary_absrel=float(base[1])), best


def run_development(args, settings, metric, development, dataset, output, experiment_identity):
    order = np.random.default_rng(settings["seed"]).permutation(development).tolist()
    tune, validation = order[:settings["tune_count"]], order[settings["tune_count"]:]
    if len(set(args.case)) != 2 or any(case - 1 not in tune for case in args.case):
        raise ValueError("Specify two distinct MATLAB indices in the 600-image selection subset")
    pilot_ids = tune[:settings["pilot_count"]]
    case_ids = [case - 1 for case in args.case]
    cache = ROOT / args.dev_cache
    manifest = read_json(cache / "manifest.json")
    if manifest["indices_zero_based"] != development.tolist():
        raise ValueError("Cache does not contain exactly the official development split")
    base_manifest = read_json(ROOT / settings["baseline_run"] / "manifest.json")
    for key in ("dataset_sha256", "splits_sha256", "model_config_sha256", "weights_sha256"):
        if base_manifest[key] != manifest[key]:
            raise ValueError(f"Development and Part 2 provenance differs: {key}")
    if manifest["splits_sha256"] != sha256(ROOT / metric["splits"]):
        raise ValueError("Official splits file changed")

    def load(index):
        return read_prediction(cache, index, manifest["prediction_hashes"][str(index)])

    output.mkdir(parents=True)
    write_json(output / "development_split.json", dict(seed=settings["seed"], curated_indices_zero_based=case_ids,
        random_pilot_indices_zero_based=pilot_ids, tuning_indices_zero_based=tune, validation_indices_zero_based=validation))
    pilot = evaluate_split(list(dict.fromkeys(case_ids + pilot_ids)), load, dataset, settings,
                           settings["pilot_filter"], "Pilot")
    write_rows(output / "pilot_metrics.csv", pilot)
    write_json(output / "pilot_summary.json", {"random24": means([row for row in pilot if row["index_zero_based"] in pilot_ids]),
                                              "curated_cases": [row for row in pilot if row["index_zero_based"] in case_ids]})
    rows, baseline, best = search(tune, load, dataset, settings)
    write_rows(output / "development_grid.csv", rows)
    params = {key: best[key] for key in ("radius", "epsilon", "alpha")}
    rows = evaluate_split(validation, load, dataset, settings, params, "Development validation")
    write_rows(output / "development_validation_metrics.csv", rows)
    scores = means(rows)
    full_delta = scores["local_rgb"]["absrel"] - scores["baseline"]["absrel"]
    edge_delta = scores["local_rgb"]["boundary_absrel"] - scores["baseline"]["boundary_absrel"]
    frozen = dict(filter=params, identity=experiment_identity, settings=settings, tuning_baseline=baseline,
                  tuning_choice=best, validation_means=scores, validation_absrel_delta=full_delta,
                  validation_boundary_delta=edge_delta, passes_validation=edge_delta < 0 and full_delta <= settings["max_absrel_increase"],
                  note="Parameters selected on the 600 development images only. Held-out validation is diagnostic; the same selection is evaluated once on the official test split.")
    write_json(output / "frozen_config.json", frozen)
    print(f"Frozen {params}; validation deltas full={full_delta:+.7f}, edge={edge_delta:+.7f}", flush=True)


def run_test(settings, test, dataset, output, experiment_identity):
    frozen_path = output / "frozen_config.json"
    frozen = read_json(frozen_path)
    if frozen["identity"] != experiment_identity or frozen["settings"] != settings:
        raise ValueError("Experiment code, settings, or metric configuration changed after freezing")
    baseline = ROOT / settings["baseline_run"]
    manifest = read_json(baseline / "manifest.json")
    if manifest["evaluated_indices_zero_based"] != test.tolist():
        raise ValueError("Baseline does not contain the complete official test split in order")
    hashes = {Path(path.replace("\\", "/")).name: digest
              for path, digest in read_json(baseline / "prediction_sha256.json").items()}

    def load(index):
        return read_prediction(baseline, index, hashes[f"{index:06d}.npy"])

    save_depth = output / "test_refined_depth"
    save_depth.mkdir()
    rows = evaluate_split(test.tolist(), load, dataset, settings, frozen["filter"], "Final 654-image test", save_depth)
    scores = means(rows)
    with (baseline / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        original = list(csv.DictReader(stream))
    reproduced = [row for row in rows if row["method"] == "baseline"]
    for actual, reference in zip(reproduced, original, strict=True):
        if actual["index_zero_based"] != int(reference["zero_based_index"]):
            raise ValueError("Part 2 and Part 3 baseline row order differs")
        keys = ("absrel", "rmse", "delta1", "valid_pixels", "pred_clipped_low", "pred_clipped_high")
        np.testing.assert_allclose([actual[k] for k in keys], [float(reference[k]) for k in keys], rtol=1e-10, atol=1e-12)
    write_rows(output / "test_metrics.csv", rows)
    write_rows(output / "test_comparison.csv", [dict(method=method, **scores[method]) for method in METHODS])
    paired = {}
    for method in METHODS[1:]:
        group = [row for row in rows if row["method"] == method]
        paired[method] = {}
        for key in ("absrel", "boundary_absrel", "nonboundary_absrel", "rmse", "delta1"):
            delta = np.array([a[key] - b[key] for a, b in zip(group, reproduced, strict=True)
                              if a[key] is not None and b[key] is not None])
            beneficial = delta > 0 if key == "delta1" else delta < 0
            paired[method][key] = dict(delta=float(delta.mean()), n=len(delta), improved=int(beneficial.sum()),
                                      unchanged=int((delta == 0).sum()))
    summary = dict(status="completed", official_test_images=len(test), raw_baseline_hashes_verified=True,
                   baseline_matches_every_part2_metric_row=True, local_band_exteriors_exact=True,
                   frozen_config_sha256=sha256(frozen_path), methods=scores, paired=paired,
                   versions=dict(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__),
                   timing_scope="Single-thread CPU preprocessing and refinement, excluding IO and scoring. Reused GPU predictions; no GPU allocation added.",
                   baseline_gpu=read_json(baseline / "summary.json")["gpu"])
    write_json(output / "test_summary.json", summary)
    for method, score in scores.items():
        print(method, {key: round(score[key], 7) for key in METRICS}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "test"))
    parser.add_argument("--config", default="configs/direction_c.yaml")
    parser.add_argument("--run-name", default="direction_c_nyu")
    parser.add_argument("--dev-cache", default="outputs/improvement/direction_c_dev795")
    parser.add_argument("--case", type=int, action="append", default=[], help="Curated development MATLAB index")
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        parser.error("run-name must be one directory name")
    config = ROOT / args.config
    settings = yaml.safe_load(config.read_text())
    metric_config = ROOT / settings["metric_config"]
    metric = yaml.safe_load(metric_config.read_text())
    source_files = [config, metric_config, Path(__file__), Path(__file__).with_name("edge_refinement.py"),
                    ROOT / "src/metric/metrics.py", ROOT / "src/metric/data.py"]
    identity = {p.relative_to(ROOT).as_posix(): sha256(p) for p in source_files}
    cv2.setNumThreads(metric["opencv_threads"])
    development, test = load_splits(ROOT / metric["splits"])
    output = ROOT / settings["output_dir"] / args.run_name
    dataset = NYU(ROOT / metric["dataset"])
    try:
        if args.stage == "development":
            run_development(args, settings, metric, development, dataset, output, identity)
        else:
            run_test(settings, test, dataset, output, identity)
    finally:
        dataset.close()


if __name__ == "__main__":
    main()

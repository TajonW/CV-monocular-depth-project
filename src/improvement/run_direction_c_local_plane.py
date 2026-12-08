"""Frozen same-region comparison of median and local-plane depth sharpening."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import sha256, write_json
from .depth_sharpening import sample_depth, sharpened_values
from .local_plane_refinement import median_support, plane_support, sloped_truth_samples
from .run_direction_c import ROOT, crop_masks, read_json, region_mean, write_rows
from .run_direction_c_depth_sharpen import SharpenExperiment, profile_rows
from .run_direction_c_rgb_agreement import SCORES, all_scores

METHODS = ("baseline", "local_rgb", "depth_sharpen", "same_region_median", "same_region_plane")


class PlaneExperiment(SharpenExperiment):
    def __init__(self, config, output_override=None):
        super().__init__(config, output_override)
        self.median_run = ROOT / self.cfg["depth_sharpen_run"]
        median_frozen = read_json(self.median_run / "frozen_config.json")
        for path, digest in median_frozen["identity"].items():
            if sha256(ROOT / path) != digest:
                raise ValueError(f"Original frozen sharpening input differs: {path}")
        self.median_cfg = median_frozen["config"]
        selected = median_frozen["selected"]
        self.sample_range = selected["sample_min_px"], selected["sample_max_px"]
        self.gamma = selected["gamma"]
        self.alpha = self.filter["alpha"]
        paths = (Path(__file__), Path(__file__).with_name("local_plane_refinement.py"),
                 self.median_run / "frozen_config.json", self.median_run / "test_metrics.csv")
        self.identity.update({p.relative_to(ROOT).as_posix(): sha256(p) for p in paths})

    def inputs(self, index, test):
        rgb, truth, raw, weights, _, local, weight_ms, rgb_ms = self.prepare(index, test)
        start = perf_counter()
        median, samples, assignment = median_support(raw, weights > 0, self.sample_range, self.coordinates, self.median_cfg)
        old = raw.copy()
        old[median[0]] = sharpened_values(raw, weights, median, self.gamma, self.alpha)
        median_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        planes = plane_support(raw, median, samples, assignment, self.sample_range, self.median_cfg)
        plane_ms = (perf_counter() - start) * 1000
        if test:
            cached = np.load(self.median_run / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
            if not np.array_equal(old, cached):
                raise ValueError(f"Recomputed median reference differs at index {index}")
        return rgb, truth, raw, weights, local, old, median[0], planes, (weight_ms, rgb_ms, median_ms, plane_ms)

    def shared_plane(self, raw, weights, pixels, planes, threshold):
        near, gap, t, residual = planes
        keep = residual <= threshold
        selected = tuple(p[keep] for p in pixels)
        values = (selected, near[keep], gap[keep], t[keep])
        result = raw.copy()
        result[selected] = sharpened_values(raw, weights, values, self.gamma, self.alpha)
        return selected, result

    def maps(self, index, test, threshold):
        rgb, truth, raw, weights, local, old, pixels, planes, times = self.inputs(index, test)
        weight_ms, rgb_ms, median_ms, plane_ms = times
        start = perf_counter()
        selected, refined = self.shared_plane(raw, weights, pixels, planes, threshold)
        update_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        restricted = raw.copy()
        restricted[selected] = old[selected]
        restrict_ms = (perf_counter() - start) * 1000
        support = np.zeros(raw.shape, bool)
        support[selected] = True
        eligible = np.zeros(raw.shape, bool)
        eligible[pixels] = True
        if (np.any(support & ~eligible) or not np.array_equal(refined[~support], raw[~support])
                or not np.array_equal(restricted[~support], raw[~support])):
            raise ValueError(f"Modification outside common support at index {index}")
        maps = dict(zip(METHODS, (raw, local, old, restricted, refined), strict=True))
        costs = (0., weight_ms + rgb_ms, weight_ms + median_ms,
                 weight_ms + median_ms + plane_ms + restrict_ms, weight_ms + median_ms + plane_ms + update_ms)
        return rgb, truth, maps, costs, support, eligible, weights > 0


def select(exp):
    ids = exp.design["tuning_indices_zero_based"]
    thresholds = exp.cfg["residual_thresholds"]
    result = np.full((len(thresholds) + 1, len(ids), 2), np.nan)
    for j, index in enumerate(ids):
        _, truth, raw, weights, local, _, pixels, planes, _ = exp.inputs(index, False)
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        for k, threshold in enumerate([None, *thresholds]):
            depth = local if threshold is None else exp.shared_plane(raw, weights, pixels, planes, threshold)[1]
            error = np.abs(np.clip(depth[crop][valid].astype(np.float64), MIN_DEPTH, MAX_DEPTH) - gt) / gt
            result[k, j] = (error.mean(), region_mean(error, boundary))
        if (j + 1) % 100 == 0 or j + 1 == len(ids):
            print(f"Grid: {j + 1}/{len(ids)} images, {len(thresholds)} settings", flush=True)
    averages = np.nanmean(result, axis=1)
    ref = dict(absrel=float(averages[0, 0]), boundary_absrel=float(averages[0, 1]))
    rows = []
    for threshold, (full, edge) in zip(thresholds, averages[1:], strict=True):
        delta = float(full - ref["absrel"])
        rows.append(dict(relative_median_residual_max=threshold, absrel=float(full), boundary_absrel=float(edge),
                         delta_absrel_vs_rgb=delta, delta_boundary_vs_rgb=float(edge - ref["boundary_absrel"]),
                         within_budget=delta <= exp.cfg["max_absrel_increase_from_rgb"]))
    eligible = [r for r in rows if r["within_budget"]]
    best = (min(eligible, key=lambda r: (r["boundary_absrel"], r["absrel"])) if eligible
            else min(rows, key=lambda r: (r["absrel"], r["boundary_absrel"])))
    for row in rows:
        row["selected"] = row is best
    return ref, best, rows


def read_metrics(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return {(int(r["index_zero_based"]), r["method"]): r for r in csv.DictReader(stream)}


def evaluate(exp, ids, threshold, title, test=False):
    rows, profiles = [], []
    if test:
        prior = read_metrics(exp.rgb_run / "test_metrics.csv") | read_metrics(exp.median_run / "test_metrics.csv")
        (exp.output / "test_refined_depth").mkdir(exist_ok=True)
    for order, index in enumerate(ids, 1):
        if order == 1:
            exp.maps(index, test, threshold)
        _, truth, maps, costs, shared, eligible, band = exp.maps(index, test, threshold)
        raw = maps["baseline"]
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        ys, xs, slope_gt = sloped_truth_samples(truth[crop], valid, exp.sample_range,
                                               exp.cfg["gt_plane_fit_residual"], exp.cfg["gt_plane_min_variation"])
        # For the common-region diagnostic require the interpolation footprint to lie in the update region.
        support = shared[crop].astype(np.float32) + 1
        covered = sample_depth(support, ys, xs) == 2
        median_eligible = sample_depth(eligible[crop].astype(np.float32) + 1, ys, xs) == 2
        if test:
            np.save(exp.output / f"test_refined_depth/{index:06d}.npy", maps["same_region_plane"], allow_pickle=False)
        for (name, depth), elapsed in zip(maps.items(), costs, strict=True):
            error = np.abs(sample_depth(np.clip(depth[crop], MIN_DEPTH, MAX_DEPTH), ys, xs) - slope_gt) / slope_gt
            scores = all_scores(depth, truth, crop, valid, boundary, gt)
            if test and name in ("baseline", "local_rgb", "depth_sharpen"):
                expected = prior[index, name]
                keys = (*SCORES, "valid_pixels", "boundary_pixels", "nonboundary_pixels")
                np.testing.assert_allclose([scores[k] for k in keys], [float(expected[k]) for k in keys], rtol=1e-10, atol=1e-12)
            rows.append(dict(index_zero_based=int(index), matlab_index=int(index + 1), method=name, **scores,
                sloped_absrel=float(error.mean()) if len(error) else None, sloped_samples=len(error),
                common_sloped_absrel=region_mean(error, covered), common_sloped_samples=int(covered.sum()),
                median_sloped_samples=int(median_eligible.sum()), band_pixels=int(band[crop][valid].sum()),
                median_support_pixels=int(eligible[crop][valid].sum()), common_support_pixels=int(shared[crop][valid].sum()),
                changed_fraction=float((depth[crop][valid] != raw[crop][valid]).mean()), postprocess_ms=elapsed))
        profiles.extend(profile_rows(maps, truth, crop, valid, 1.10, index))
        if order % 100 == 0 or order == len(ids):
            print(f"{title}: {order}/{len(ids)} images", flush=True)
    return rows, profiles


def summarize(rows, profiles):
    table = []
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        traces = [r for r in profiles if r["method"] == method]
        values = {}
        for key in (*SCORES, "sloped_absrel", "common_sloped_absrel", "changed_fraction", "postprocess_ms"):
            data = [r[key] for r in group if r[key] is not None]
            values[key] = float(np.mean(data)) if data else None
        ref, found, common = (sum(r[key] for r in traces) for key in ("reference_edges", "measurable_edges", "common_edges"))
        slope, common_slope = (sum(r[key] for r in group) for key in ("sloped_samples", "common_sloped_samples"))
        band, median, accepted = (sum(r[key] for r in group) for key in ("band_pixels", "median_support_pixels", "common_support_pixels"))
        table.append(dict(method=method, images=len(group), **values, sloped_samples=slope, common_sloped_samples=common_slope,
            slope_images=sum(r["sloped_samples"] > 0 for r in group), common_slope_images=sum(r["common_sloped_samples"] > 0 for r in group),
            band_pixels=band, median_support_pixels=median, common_support_pixels=accepted,
            common_fraction_of_band=accepted / band if band else None,
            reference_edges=ref, measurable_edges=found, common_edges=common, profile_coverage=found / ref if ref else None,
            midpoint_mae_px=sum(r["midpoint_error_sum_px"] for r in traces) / common if common else None,
            width_mae_px=sum(r["width_error_sum_px"] for r in traces) / common if common else None))
    return table


def paired(rows):
    plane = [r for r in rows if r["method"] == "same_region_plane"]
    result = {}
    for method in ("baseline", "local_rgb", "depth_sharpen", "same_region_median"):
        other = [r for r in rows if r["method"] == method]
        result[method] = {}
        for key in ("boundary_absrel", "sloped_absrel", "common_sloped_absrel"):
            delta = np.array([a[key] - b[key] for a, b in zip(plane, other, strict=True)
                              if a[key] is not None and b[key] is not None])
            result[method][key] = dict(images=len(delta), mean_delta=float(delta.mean()) if len(delta) else None,
                improved=int((delta < 0).sum()), tied=int((delta == 0).sum()), worsened=int((delta > 0).sum()))
    return result


def verify(exp, rows, dataset_hash):
    count = 0
    for row in rows:
        if row["method"] != "same_region_plane":
            continue
        idx = row["index_zero_based"]
        _, truth = exp.dataset.get(idx)
        depth = np.load(exp.output / f"test_refined_depth/{idx:06d}.npy", allow_pickle=False)
        scores = all_scores(depth, truth, *crop_masks(truth, exp.depth_cfg))
        np.testing.assert_allclose([scores[k] for k in SCORES], [row[k] for k in SCORES], rtol=1e-10, atol=1e-12)
        count += 1
    write_json(exp.output / "verification.json", dict(status="passed", rescored_maps=count, dataset_sha256=dataset_hash,
        frozen_configuration_matches=True, prior_rgb_and_median_predictions_exact=True,
        prior_baseline_rgb_median_metric_rows_matched=True, unchanged_outside_shared_support=True,
        shared_truth_masks_and_geometry_reference=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "test"))
    parser.add_argument("--config", default="configs/direction_c_local_plane.yaml")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    exp = PlaneExperiment(ROOT / args.config, args.output_dir)
    try:
        exp.output.mkdir(parents=True, exist_ok=True)
        if args.stage == "pilot":
            ids = list(dict.fromkeys(exp.design["curated_indices_zero_based"] + exp.design["random_pilot_indices_zero_based"]))
            rows, profiles = evaluate(exp, ids, exp.cfg["pilot_threshold"], "Pilot")
            write_rows(exp.output / "pilot_metrics.csv", rows)
            write_json(exp.output / "pilot_summary.json", summarize(rows, profiles))
        elif args.stage == "development":
            reference, best, grid = select(exp)
            write_rows(exp.output / "development_grid.csv", grid)
            ids = exp.design["validation_indices_zero_based"]
            rows, profiles = evaluate(exp, ids, best["relative_median_residual_max"], "Validation")
            write_rows(exp.output / "validation_metrics.csv", rows)
            write_json(exp.output / "frozen_config.json", dict(identity=exp.identity, config=exp.cfg, selected=best,
                selection_reference=reference, validation=summarize(rows, profiles), validation_pairs=paired(rows),
                parent_median_parameters=dict(sample_range=exp.sample_range, gamma=exp.gamma, alpha=exp.alpha)))
            print(f"Frozen plane residual limit {best['relative_median_residual_max']:.2%}", flush=True)
        else:
            frozen_path = exp.output / "frozen_config.json"
            frozen = read_json(frozen_path)
            if frozen["identity"] != exp.identity or frozen["config"] != exp.cfg:
                raise ValueError("Experiment settings or source changed after freezing")
            dataset_hash = sha256(Path(exp.dataset.file.filename))
            if dataset_hash != read_json(exp.baseline / "manifest.json")["dataset_sha256"]:
                raise ValueError("NYU data differs from Part 2")
            rows, profiles = evaluate(exp, exp.test, frozen["selected"]["relative_median_residual_max"], "Official test", test=True)
            comparisons = summarize(rows, profiles)
            write_rows(exp.output / "test_metrics.csv", rows)
            write_rows(exp.output / "test_profile_metrics.csv", profiles)
            write_rows(exp.output / "test_comparison.csv", comparisons)
            verify(exp, rows, dataset_hash)
            write_json(exp.output / "test_summary.json", dict(official_test_images=len(exp.test), selected=frozen["selected"],
                methods=comparisons, paired=paired(rows), frozen_sha256=sha256(frozen_path),
                timing="CPU only. Shared median includes the plane fit needed to define the common region. Excludes scoring and I/O."))
            for row in comparisons:
                print(row, flush=True)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

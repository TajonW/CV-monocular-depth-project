"""Pilot, select, freeze and verify depth-only sharpening against local RGB on NYU."""

import argparse
import csv
from itertools import product
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import sha256, write_json
from .depth_sharpening import (PROFILE_COORDINATES, anchor_samples, cross_sections, profile_metrics,
                               reference_profiles, sharpened_values, supported_transition)
from .edge_refinement import guided_filter, mix
from .rgb_edge_agreement import depth_jumps, texture_opportunities
from .run_direction_c import ROOT, boundary_weights, crop_masks, grayscale, read_json, region_mean, write_rows
from .run_direction_c_rgb_agreement import Experiment, SCORES, all_scores

METHODS = ("baseline", "local_rgb", "depth_sharpen", "same_region_rgb")


class SharpenExperiment(Experiment):
    def __init__(self, config, output_override=None):
        super().__init__(config, output_override)
        paths = (Path(__file__), Path(__file__).with_name("depth_sharpening.py"))
        self.identity.update({p.relative_to(ROOT).as_posix(): sha256(p) for p in paths})

    def prepare(self, index, test):
        rgb, truth = self.dataset.get(index)
        raw = self.depth(index, test)
        start = perf_counter()
        weights = boundary_weights(raw, self.depth_cfg)
        weight_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        gray = grayscale(rgb)
        candidate = guided_filter(gray, raw, self.filter["radius"], self.filter["epsilon"])
        local = mix(raw, candidate, self.filter["alpha"], weights)
        rgb_ms = (perf_counter() - start) * 1000
        if test:
            reference = np.load(self.rgb_run / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
            if not np.array_equal(reference, local):
                raise ValueError(f"Cached local RGB differs at index {index}")
        return rgb, truth, raw, weights, gray, local, weight_ms, rgb_ms

    def maps(self, index, test, sample_range, gamma):
        rgb, truth, raw, weights, gray, local, weight_ms, rgb_ms = self.prepare(index, test)
        start = perf_counter()
        band = weights > 0
        samples = anchor_samples(raw, band, [sample_range], self.coordinates)
        candidate = supported_transition(raw, band, samples, sample_range, self.cfg)
        support_ms = (perf_counter() - start) * 1000
        pixels = candidate[0]
        start = perf_counter()
        sharpened = raw.copy()
        sharpened[pixels] = sharpened_values(raw, weights, candidate, gamma, self.filter["alpha"])
        sharpen_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        same_region_rgb = raw.copy()
        same_region_rgb[pixels] = local[pixels]
        region_ms = (perf_counter() - start) * 1000
        support = np.zeros(raw.shape, bool)
        support[pixels] = True
        if (not np.array_equal(sharpened[~support], raw[~support])
                or not np.array_equal(same_region_rgb[~support], raw[~support])):
            raise ValueError(f"An update escaped the shared support at index {index}")
        maps = dict(zip(METHODS, (raw, local, sharpened, same_region_rgb), strict=True))
        timings = (0., weight_ms + rgb_ms, weight_ms + support_ms + sharpen_ms,
                   weight_ms + rgb_ms + support_ms + region_ms)
        return rgb, truth, gray, maps, timings, support


def select(exp):
    ids = exp.design["tuning_indices_zero_based"]
    ranges, gammas = exp.cfg["sample_ranges"], exp.cfg["gammas"]
    variants = list(product(ranges, gammas))
    scores = np.full((len(variants) + 1, len(ids), 2), np.nan)
    for j, index in enumerate(ids):
        _, truth, raw, weights, _, local, *_ = exp.prepare(index, False)
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        error = np.abs(np.clip(local[crop][valid].astype(np.float64), MIN_DEPTH, MAX_DEPTH) - gt) / gt
        scores[0, j] = (error.mean(), region_mean(error, boundary))
        band = weights > 0
        samples = anchor_samples(raw, band, ranges, exp.coordinates)
        candidates = {tuple(r): supported_transition(raw, band, samples, r, exp.cfg) for r in ranges}
        raw_clipped = np.clip(raw[crop][valid].astype(np.float64), MIN_DEPTH, MAX_DEPTH)
        y0, x0 = crop[0].start, crop[1].start
        ids_in_valid = np.full(valid.shape, -1, np.intp)
        ids_in_valid[valid] = np.arange(len(gt))
        for k, (sample_range, gamma) in enumerate(variants, 1):
            transition = candidates[tuple(sample_range)]
            updated = sharpened_values(raw, weights, transition, gamma, exp.filter["alpha"])
            y, x = transition[0]
            y, x = y - y0, x - x0
            inside = (y >= 0) & (x >= 0) & (y < valid.shape[0]) & (x < valid.shape[1])
            indices = ids_in_valid[y[inside], x[inside]]
            estimate = raw_clipped.copy()
            estimate[indices[indices >= 0]] = np.clip(updated[inside][indices >= 0].astype(np.float64), MIN_DEPTH, MAX_DEPTH)
            error = np.abs(estimate - gt) / gt
            scores[k, j] = (error.mean(), region_mean(error, boundary))
        if (j + 1) % 100 == 0 or j + 1 == len(ids):
            print(f"Grid: {j + 1}/{len(ids)} images, {len(variants)} settings", flush=True)
    averages = np.nanmean(scores, axis=1)
    reference = dict(absrel=float(averages[0, 0]), boundary_absrel=float(averages[0, 1]))
    rows = []
    for (sample_range, gamma), (full, edge) in zip(variants, averages[1:], strict=True):
        delta = float(full - reference["absrel"])
        rows.append(dict(sample_min_px=sample_range[0], sample_max_px=sample_range[1], gamma=gamma,
                         absrel=float(full), boundary_absrel=float(edge), delta_absrel_vs_rgb=delta,
                         delta_boundary_vs_rgb=float(edge - reference["boundary_absrel"]),
                         within_budget=delta <= exp.cfg["max_absrel_increase_from_rgb"]))
    eligible = [r for r in rows if r["within_budget"]]
    best = (min(eligible, key=lambda r: (r["boundary_absrel"], r["absrel"])) if eligible
            else min(rows, key=lambda r: (r["absrel"], r["boundary_absrel"])))
    for row in rows:
        row["selected"] = row is best
    return reference, best, rows


def profile_rows(maps, truth, crop, valid, ratio, index):
    positions, reference = reference_profiles(truth[crop], valid, ratio)
    readings = {}
    for name, depth in maps.items():
        readings[name] = profile_metrics(cross_sections(np.clip(depth[crop], MIN_DEPTH, MAX_DEPTH),
                                                        *positions, PROFILE_COORDINATES, 0), ratio)
    common = np.logical_and.reduce([np.isfinite(item[:, 0]) for item in readings.values()])
    rows = []
    for name, stats in readings.items():
        found = np.isfinite(stats[:, 0])
        error = np.abs(stats[common] - reference[common])
        rows.append(dict(index_zero_based=int(index), matlab_index=int(index + 1), method=name,
                         reference_edges=len(reference), measurable_edges=int(found.sum()), common_edges=int(common.sum()),
                         midpoint_error_sum_px=float(error[:, 0].sum()), width_error_sum_px=float(error[:, 1].sum()),
                         width_sum_px=float(stats[common, 1].sum()), ref_width_sum_px=float(reference[common, 1].sum())))
    return rows


def evaluate(exp, ids, sample_range, gamma, title, test=False):
    rows, profiles = [], []
    if test:
        with (exp.rgb_run / "test_metrics.csv").open(newline="", encoding="utf-8") as stream:
            previous = {(int(row["index_zero_based"]), row["method"]): row for row in csv.DictReader(stream)}
        (exp.output / "test_refined_depth").mkdir(exist_ok=True)
    for order, index in enumerate(ids, 1):
        if order == 1:
            exp.maps(index, test, sample_range, gamma)
        _, truth, gray, maps, timings, support = exp.maps(index, test, sample_range, gamma)
        raw = maps["baseline"]
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        ratio = exp.cfg["depth_jump_ratio"]
        mag = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1 / 8),
                       cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1 / 8))
        texture = texture_opportunities(truth[crop], valid, mag[crop], np.clip(raw[crop], MIN_DEPTH, MAX_DEPTH),
                                        exp.cfg["flat_truth_relative_range"], ratio, exp.cfg["texture_gradient_percentile"])
        pair_count = sum(int(mask.sum()) for mask in texture)
        if test:
            np.save(exp.output / f"test_refined_depth/{index:06d}.npy", maps["depth_sharpen"], allow_pickle=False)
        for (method, depth), elapsed in zip(maps.items(), timings, strict=True):
            jumps = depth_jumps(np.clip(depth[crop], MIN_DEPTH, MAX_DEPTH), ratio)
            new_pairs = sum(int((eligible & here).sum()) for eligible, here in zip(texture, jumps, strict=True))
            scores = all_scores(depth, truth, crop, valid, boundary, gt)
            if test and method in ("baseline", "local_rgb"):
                expected = previous[index, method]
                keys = (*SCORES, "valid_pixels", "boundary_pixels", "nonboundary_pixels")
                np.testing.assert_allclose([scores[k] for k in keys], [float(expected[k]) for k in keys], rtol=1e-10, atol=1e-12)
            rows.append(dict(index_zero_based=int(index), matlab_index=int(index + 1), method=method, **scores,
                             support_fraction=float(support[crop][valid].mean()),
                             changed_fraction=float((depth[crop][valid] != raw[crop][valid]).mean()),
                             total_abs_update=float(np.abs(depth - raw).sum(dtype=np.float64)),
                             texture_pairs=pair_count, new_texture_jumps=new_pairs, postprocess_ms=elapsed))
        profiles.extend(profile_rows(maps, truth, crop, valid, ratio, index))
        if order % 100 == 0 or order == len(ids):
            print(f"{title}: {order}/{len(ids)} images", flush=True)
    return rows, profiles


def summarize(rows, profiles):
    table = []
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        traces = [r for r in profiles if r["method"] == method]
        fields = (*SCORES, "changed_fraction", "total_abs_update", "postprocess_ms")
        values = {key: float(np.mean([r[key] for r in group if r[key] is not None])) for key in fields}
        pairs = sum(r["texture_pairs"] for r in group)
        jumps = sum(r["new_texture_jumps"] for r in group)
        ref, found, common = (sum(r[key] for r in traces) for key in ("reference_edges", "measurable_edges", "common_edges"))
        table.append(dict(method=method, images=len(group), **values, texture_pairs=pairs, new_texture_jumps=jumps,
                          texture_jump_rate=jumps / pairs if pairs else None,
                          reference_edges=ref, measurable_edges=found, coverage=found / ref if ref else None, common_edges=common,
                          midpoint_mae_px=sum(r["midpoint_error_sum_px"] for r in traces) / common if common else None,
                          width_mae_px=sum(r["width_error_sum_px"] for r in traces) / common if common else None,
                          width_mean_px=sum(r["width_sum_px"] for r in traces) / common if common else None,
                          gt_width_mean_px=sum(r["ref_width_sum_px"] for r in traces) / common if common else None))
    return table


def paired(rows):
    selected = [r for r in rows if r["method"] == "depth_sharpen"]
    result = {}
    for method in ("baseline", "local_rgb", "same_region_rgb"):
        reference = [r for r in rows if r["method"] == method]
        delta = np.array([a["boundary_absrel"] - b["boundary_absrel"] for a, b in zip(selected, reference, strict=True)
                          if a["boundary_absrel"] is not None and b["boundary_absrel"] is not None])
        result[method] = dict(mean_delta=float(delta.mean()), improved=int((delta < 0).sum()),
                              tied=int((delta == 0).sum()), worsened=int((delta > 0).sum()))
    return result


def verify(exp, rows, dataset_hash):
    count = 0
    for row in rows:
        if row["method"] != "depth_sharpen":
            continue
        idx = row["index_zero_based"]
        _, truth = exp.dataset.get(idx)
        depth = np.load(exp.output / f"test_refined_depth/{idx:06d}.npy", allow_pickle=False)
        scores = all_scores(depth, truth, *crop_masks(truth, exp.depth_cfg))
        np.testing.assert_allclose([scores[k] for k in SCORES], [row[k] for k in SCORES], rtol=1e-10, atol=1e-12)
        count += 1
    write_json(exp.output / "verification.json", dict(status="passed", rescored_maps=count,
        pool_size=len(exp.test), frozen_configuration_matches=True, rgb_array_reference_matched=True,
        baseline_and_rgb_metric_rows_matched=True, unchanged_outside_verified_shared_support=True,
        same_gt_masks_across_arms=True, dataset_sha256=dataset_hash))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "test"))
    parser.add_argument("--config", default="configs/direction_c_depth_sharpen.yaml")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    exp = SharpenExperiment(ROOT / args.config, args.output_dir)
    try:
        exp.output.mkdir(parents=True, exist_ok=True)
        if args.stage == "pilot":
            ids = list(dict.fromkeys(exp.design["curated_indices_zero_based"] + exp.design["random_pilot_indices_zero_based"]))
            rows, profiles = evaluate(exp, ids, (4, 6), 2.0, "Pilot")
            write_rows(exp.output / "pilot_metrics.csv", rows)
            write_json(exp.output / "pilot_summary.json", summarize(rows, profiles))
        elif args.stage == "development":
            reference, best, grid = select(exp)
            write_rows(exp.output / "development_grid.csv", grid)
            rows, profiles = evaluate(exp, exp.design["validation_indices_zero_based"],
                                      (best["sample_min_px"], best["sample_max_px"]), best["gamma"], "Validation")
            write_rows(exp.output / "validation_metrics.csv", rows)
            write_json(exp.output / "frozen_config.json", dict(identity=exp.identity, config=exp.cfg, selected=best,
                       selection_reference=reference, validation=summarize(rows, profiles), validation_pairs=paired(rows)))
            print(f"Frozen range {best['sample_min_px']}-{best['sample_max_px']} px, gamma {best['gamma']}", flush=True)
        else:
            config_path = exp.output / "frozen_config.json"
            frozen = read_json(config_path)
            if frozen["identity"] != exp.identity or frozen["config"] != exp.cfg:
                raise ValueError("Experiment settings or source changed after freezing")
            dataset_hash = sha256(Path(exp.dataset.file.filename))
            if dataset_hash != read_json(exp.baseline / "manifest.json")["dataset_sha256"]:
                raise ValueError("NYU data differs from Part 2")
            selected = frozen["selected"]
            rows, profiles = evaluate(exp, exp.test, (selected["sample_min_px"], selected["sample_max_px"]),
                                      selected["gamma"], "Official test", test=True)
            table = summarize(rows, profiles)
            write_rows(exp.output / "test_metrics.csv", rows)
            write_rows(exp.output / "test_profile_metrics.csv", profiles)
            write_rows(exp.output / "test_comparison.csv", table)
            verify(exp, rows, dataset_hash)
            write_json(exp.output / "test_summary.json", dict(official_test_images=len(exp.test), selected=selected,
                methods=table, paired_boundary_absrel=paired(rows), frozen_sha256=sha256(config_path),
                timing="Single-thread CPU postprocessing, includes preparation of each method, excludes scoring and I/O."))
            for row in table:
                print(row, flush=True)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

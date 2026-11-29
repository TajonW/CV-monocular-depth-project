"""Pilot, freeze, test and verify RGB/depth edge agreement on cached NYU depth."""

import argparse
import csv
from itertools import product
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml

from src.metric.data import NYU, load_splits
from src.metric.metrics import MAX_DEPTH, MIN_DEPTH, evaluate_image
from src.monocular.run_framewise import sha256, write_json
from .edge_refinement import guided_filter, mix
from .rgb_edge_agreement import depth_jumps, match_edges, matched_strength, texture_opportunities, update_gate
from .run_direction_c import ROOT, boundary_weights, crop_masks, grayscale, read_json, read_prediction, region_mean, write_rows

METHODS = ("baseline", "local_rgb", "position_only", "position_direction", "matched_strength")
SCORES = ("absrel", "rmse", "delta1", "boundary_absrel", "nonboundary_absrel")


class Experiment:
    def __init__(self, config, output_override=None):
        self.cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
        self.output = ROOT / (output_override or self.cfg["output_dir"])
        self.rgb_run = ROOT / self.cfg["rgb_run"]
        self.cache = ROOT / self.cfg["development_cache"]
        frozen_path = self.rgb_run / "frozen_config.json"
        design_path = self.rgb_run / "development_split.json"
        frozen = read_json(frozen_path)
        self.depth_cfg, self.filter = frozen["settings"], frozen["filter"]
        self.design = read_json(design_path)
        self.baseline = ROOT / self.depth_cfg["baseline_run"]
        metric_path = ROOT / self.depth_cfg["metric_config"]
        metric = yaml.safe_load(metric_path.read_text(encoding="utf-8"))
        self.development, self.test = load_splits(ROOT / metric["splits"])
        tune = self.design["tuning_indices_zero_based"]
        validation = self.design["validation_indices_zero_based"]
        pilot = self.design["curated_indices_zero_based"] + self.design["random_pilot_indices_zero_based"]
        if (len(tune), len(validation)) != (600, 195) or not set(pilot) <= set(tune):
            raise ValueError("Unexpected original selection/validation or pilot split")
        if len(set(tune + validation)) != 795 or set(tune + validation) != set(self.development):
            raise ValueError("Original development subsets differ from the official split")
        base_manifest = read_json(self.baseline / "manifest.json")
        cache_manifest = read_json(self.cache / "manifest.json")
        identities = ("dataset_sha256", "splits_sha256", "model_config_sha256", "weights_sha256")
        if any(base_manifest[key] != cache_manifest[key] for key in identities):
            raise ValueError("Development and Part 2 prediction provenance differs")
        if (base_manifest["evaluated_indices_zero_based"] != self.test.tolist()
                or cache_manifest["indices_zero_based"] != self.development.tolist()
                or sha256(ROOT / metric["splits"]) != base_manifest["splits_sha256"]):
            raise ValueError("Prediction cache does not match the official NYU splits")
        for path, digest in frozen["identity"].items():
            if sha256(ROOT / path) != digest:
                raise ValueError(f"Original RGB configuration or source changed: {path}")
        self.dev_hashes = cache_manifest["prediction_hashes"]
        prediction_manifest = self.baseline / "prediction_sha256.json"
        self.test_hashes = {Path(path.replace("\\", "/")).name: digest
                            for path, digest in read_json(prediction_manifest).items()}
        inputs = [config, frozen_path, design_path, Path(__file__), Path(__file__).with_name("rgb_edge_agreement.py"),
                  self.cache / "manifest.json", self.baseline / "manifest.json", prediction_manifest,
                  self.rgb_run / "test_metrics.csv"]
        self.identity = frozen["identity"] | {p.relative_to(ROOT).as_posix(): sha256(p) for p in inputs}
        cv2.setNumThreads(metric["opencv_threads"])
        self.dataset = NYU(ROOT / metric["dataset"])
        self.coordinates = np.indices((480, 640), dtype=np.float32)

    def depth(self, index, test):
        if test:
            return read_prediction(self.baseline, index, self.test_hashes[f"{index:06d}.npy"])
        return read_prediction(self.cache, index, self.dev_hashes[str(index)])

    def inputs(self, index, test, radii):
        rgb, truth = self.dataset.get(index)
        raw = self.depth(index, test)
        start = perf_counter()
        weights = boundary_weights(raw, self.depth_cfg)
        band = weights > 0
        gray = grayscale(rgb)
        candidate = guided_filter(gray, raw, self.filter["radius"], self.filter["epsilon"])
        local = mix(raw, candidate, self.filter["alpha"], weights)
        local_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        anchors, cosines, ridges, mag = match_edges(
            gray, raw, band, radii, self.cfg["rgb_gradient_percentile"], self.coordinates)
        match_ms = (perf_counter() - start) * 1000
        if test:
            saved = np.load(self.rgb_run / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
            if not np.array_equal(local, saved):
                raise ValueError(f"Cached local RGB reference differs at index {index}")
        return rgb, truth, raw, local, band, anchors, cosines, ridges, mag, local_ms, match_ms

    def maps(self, index, test, radius, angle):
        rgb, truth, raw, local, band, anchors, cosines, ridges, mag, local_ms, match_ms = self.inputs(index, test, [radius])
        expansion = self.depth_cfg["prediction_expansion"]
        start = perf_counter()
        position, position_count = update_gate(band, anchors, cosines[radius], expansion)
        pos_depth = np.where(position, local, raw)
        position_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        direction, direction_count = update_gate(band, anchors, cosines[radius], expansion, angle)
        direction_depth = np.where(direction, local, raw)
        direction_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        control, scale, target = matched_strength(raw, local, direction)
        control_ms = (perf_counter() - start) * 1000
        for gate, depth in ((position, pos_depth), (direction, direction_depth), (band, control)):
            if not np.array_equal(depth[~gate], raw[~gate]):
                raise ValueError(f"Update escaped its gate at index {index}")
        if np.any(direction & ~position):
            raise ValueError("Direction gate should be a subset of the position gate")
        actual = float(np.abs(control - raw).sum(dtype=np.float64))
        if abs(actual - target) > max(0.005, target * 0.00005):
            raise ValueError(f"Uniform update budget differs at index {index}: {target} vs {actual}")
        maps = dict(zip(METHODS, (raw, local, pos_depth, direction_depth, control), strict=True))
        timings = (0., local_ms, local_ms + match_ms + position_ms, local_ms + match_ms + direction_ms,
                   local_ms + match_ms + direction_ms + control_ms)
        diagnostics = dict(band=band, position=position, direction=direction, ridges=ridges, mag=mag,
                           anchors=len(anchors[0]), position_count=position_count, direction_count=direction_count,
                           scale=scale, target=target, budget_error=abs(actual - target))
        return rgb, truth, maps, timings, diagnostics


def all_scores(depth, truth, crop, valid, boundary, gt):
    scores = evaluate_image(depth, truth)
    clipped = np.clip(depth[crop][valid].astype(np.float64), MIN_DEPTH, MAX_DEPTH)
    errors = np.abs(clipped - gt) / gt
    return dict(**scores, boundary_absrel=region_mean(errors, boundary), nonboundary_absrel=region_mean(errors, ~boundary),
                boundary_pixels=int(boundary.sum()), nonboundary_pixels=int((~boundary).sum()))


def evaluate(exp, ids, radius, angle, title, test=False):
    rows = []
    if test:
        with (exp.rgb_run / "test_metrics.csv").open(newline="", encoding="utf-8") as stream:
            previous = {(int(row["index_zero_based"]), row["method"]): row for row in csv.DictReader(stream)}
        (exp.output / "test_refined_depth").mkdir(exist_ok=True)
    for order, index in enumerate(ids, 1):
        if order == 1:
            exp.maps(index, test, radius, angle)
        _, truth, maps, times, diag = exp.maps(index, test, radius, angle)
        raw = maps["baseline"]
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        ratio = exp.cfg["depth_jump_ratio"]
        texture = texture_opportunities(truth[crop], valid, diag["mag"][crop], np.clip(raw[crop], MIN_DEPTH, MAX_DEPTH),
                                        exp.cfg["flat_truth_relative_range"], ratio, exp.cfg["rgb_gradient_percentile"])
        texture_pairs = sum(int(mask.sum()) for mask in texture)
        if test:
            np.save(exp.output / f"test_refined_depth/{index:06d}.npy", maps["position_direction"], allow_pickle=False)
        for (method, depth), elapsed in zip(maps.items(), times, strict=True):
            jumps = depth_jumps(np.clip(depth[crop], MIN_DEPTH, MAX_DEPTH), ratio)
            false_pairs = sum(int((eligible & jumps_here).sum()) for eligible, jumps_here in zip(texture, jumps, strict=True))
            scores = all_scores(depth, truth, crop, valid, boundary, gt)
            if test and method in ("baseline", "local_rgb"):
                expected = previous[index, method]
                keys = (*SCORES, "valid_pixels", "boundary_pixels", "nonboundary_pixels")
                np.testing.assert_allclose([scores[k] for k in keys], [float(expected[k]) for k in keys], rtol=1e-10, atol=1e-12)
            rows.append(dict(index_zero_based=int(index), matlab_index=int(index + 1), method=method, **scores,
                             changed_fraction=float((depth[crop][valid] != raw[crop][valid]).mean()),
                             total_abs_update=float(np.abs(depth - raw).sum(dtype=np.float64)),
                             texture_pairs=texture_pairs, new_texture_jumps=false_pairs, postprocess_ms=elapsed,
                             depth_anchors=diag["anchors"], position_matches=diag["position_count"],
                             direction_matches=diag["direction_count"], matched_scale=diag["scale"],
                             strength_budget_error=diag["budget_error"]))
        if order % 100 == 0 or order == len(ids):
            print(f"{title}: {order}/{len(ids)} images", flush=True)
    return rows


def summarize(rows):
    table = []
    for method in METHODS:
        group = [row for row in rows if row["method"] == method]
        texture_total = sum(row["texture_pairs"] for row in group)
        false_total = sum(row["new_texture_jumps"] for row in group)
        table.append(dict(method=method, images=len(group), **{
            key: float(np.mean([r[key] for r in group if r[key] is not None]))
            for key in (*SCORES, "changed_fraction", "total_abs_update", "postprocess_ms")},
            texture_pairs=texture_total, new_texture_jumps=false_total,
            new_texture_jump_rate=false_total / texture_total if texture_total else None))
    return table


def select(exp):
    radii, angles = exp.cfg["radii_px"], exp.cfg["angles_deg"]
    variants = list(product(radii, angles))
    ids = exp.design["tuning_indices_zero_based"]
    scores = np.full((len(variants) + 1, len(ids), 2), np.nan)
    for pos, index in enumerate(ids):
        _, truth, raw, local, band, anchors, cosines, *_ = exp.inputs(index, False, radii)
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        for i, (radius, angle) in enumerate([(None, None), *variants]):
            if radius is None:
                depth = local[crop][valid]
            else:
                gate, _ = update_gate(band, anchors, cosines[radius], exp.depth_cfg["prediction_expansion"], angle)
                depth = np.where(gate[crop][valid], local[crop][valid], raw[crop][valid])
            errors = np.abs(np.clip(depth.astype(np.float64), MIN_DEPTH, MAX_DEPTH) - gt) / gt
            scores[i, pos] = (errors.mean(), region_mean(errors, boundary))
        if (pos + 1) % 100 == 0 or pos + 1 == len(ids):
            print(f"Grid: {pos + 1}/{len(ids)} images, {len(variants)} settings", flush=True)
    average = np.nanmean(scores, axis=1)
    reference = dict(absrel=float(average[0, 0]), boundary_absrel=float(average[0, 1]))
    table = []
    for (radius, angle), (absrel, edge) in zip(variants, average[1:], strict=True):
        delta = float(absrel - reference["absrel"])
        table.append(dict(radius_px=radius, angle_deg=angle, absrel=float(absrel), boundary_absrel=float(edge),
                          delta_absrel_vs_rgb=delta, delta_boundary_vs_rgb=float(edge - reference["boundary_absrel"]),
                          within_budget=delta <= exp.cfg["max_absrel_increase_from_rgb"]))
    eligible = [r for r in table if r["within_budget"]]
    best = (min(eligible, key=lambda r: (r["boundary_absrel"], r["absrel"])) if eligible
            else min(table, key=lambda r: (r["absrel"], r["boundary_absrel"])))
    for row in table:
        row["selected"] = row is best
    return reference, best, table


def paired(rows):
    oriented = [r for r in rows if r["method"] == "position_direction"]
    output = {}
    for name in ("local_rgb", "position_only", "matched_strength"):
        control = [r for r in rows if r["method"] == name]
        delta = np.array([a["boundary_absrel"] - b["boundary_absrel"] for a, b in zip(oriented, control, strict=True)
                          if a["boundary_absrel"] is not None and b["boundary_absrel"] is not None])
        output[name] = dict(mean_delta=float(delta.mean()), improved=int((delta < 0).sum()),
                            tied=int((delta == 0).sum()), worsened=int((delta > 0).sum()))
    return output


def verify(exp, rows, dataset_hash):
    # Deliberately rescore the saved maps from disk without using the refinement path.
    for row in rows:
        if row["method"] != "position_direction":
            continue
        index = int(row["index_zero_based"])
        _, truth = exp.dataset.get(index)
        depth = np.load(exp.output / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
        scores = all_scores(depth, truth, *crop_masks(truth, exp.depth_cfg))
        np.testing.assert_allclose([scores[key] for key in SCORES], [row[key] for key in SCORES], rtol=1e-10, atol=1e-12)
    write_json(exp.output / "verification.json", dict(status="passed", official_test_images=len(exp.test),
        rescored_maps=len(exp.test), rgb_arrays_match_saved_reference=True, raw_prediction_hashes_verified=True,
        frozen_configuration_matches=True, test_reference_metric_rows_matched=True,
        dataset_sha256=dataset_hash, same_masks_for_every_method=True, exact_unchanged_outside_gates=True,
        maximum_absolute_strength_budget_error=max(r["strength_budget_error"] for r in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "test"))
    parser.add_argument("--config", default="configs/direction_c_rgb_agreement.yaml")
    parser.add_argument("--output-dir", help="Use a new directory for a separate experiment")
    args = parser.parse_args()
    exp = Experiment(ROOT / args.config, args.output_dir)
    try:
        exp.output.mkdir(parents=True, exist_ok=True)
        if args.stage == "pilot":
            ids = list(dict.fromkeys(exp.design["curated_indices_zero_based"] + exp.design["random_pilot_indices_zero_based"]))
            rows = evaluate(exp, ids, exp.cfg["pilot_radius_px"], exp.cfg["pilot_angle_deg"], "Pilot")
            write_rows(exp.output / "pilot_metrics.csv", rows)
            write_json(exp.output / "pilot_summary.json", summarize(rows))
        elif args.stage == "development":
            reference, best, grid = select(exp)
            write_rows(exp.output / "development_grid.csv", grid)
            rows = evaluate(exp, exp.design["validation_indices_zero_based"], best["radius_px"], best["angle_deg"], "Validation")
            write_rows(exp.output / "validation_metrics.csv", rows)
            write_json(exp.output / "frozen_config.json", dict(identity=exp.identity, config=exp.cfg,
                selected=best, selection_reference=reference, validation=summarize(rows), validation_pairs=paired(rows)))
            print(f"Frozen radius {best['radius_px']} px, angle {best['angle_deg']} deg", flush=True)
        else:
            frozen = read_json(exp.output / "frozen_config.json")
            if frozen["identity"] != exp.identity or frozen["config"] != exp.cfg:
                raise ValueError("Experiment settings or inputs changed after freezing")
            dataset_hash = sha256(Path(exp.dataset.file.filename))
            expected_hash = read_json(exp.baseline / "manifest.json")["dataset_sha256"]
            if dataset_hash != expected_hash:
                raise ValueError("NYU data differs from Part 2")
            selected = frozen["selected"]
            rows = evaluate(exp, exp.test, selected["radius_px"], selected["angle_deg"], "Official test", test=True)
            table = summarize(rows)
            write_rows(exp.output / "test_metrics.csv", rows)
            write_rows(exp.output / "test_comparison.csv", table)
            verify(exp, rows, dataset_hash)
            write_json(exp.output / "test_summary.json", dict(official_test_images=len(exp.test),
                selected=selected, methods=table, paired_boundary_absrel=paired(rows),
                frozen_config_sha256=sha256(exp.output / "frozen_config.json"),
                baseline_gpu=read_json(exp.baseline / "summary.json")["gpu"],
                timing="Single-thread CPU filtering and edge screening. Excludes data I/O and scoring. No model rerun or GPU refinement."))
            for row in table:
                print(row, flush=True)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

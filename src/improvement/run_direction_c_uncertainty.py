"""Test the usefulness of UniDepthV2 error ranking for local RGB refinement."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import sha256, write_json
from .edge_refinement import guided_filter, mix
from .rgb_edge_agreement import depth_jumps, texture_opportunities
from .run_direction_c import ROOT, boundary_weights, crop_masks, grayscale, read_json, region_mean, write_rows
from .run_direction_c_depth_sharpen import profile_rows
from .run_direction_c_rgb_agreement import Experiment, SCORES, all_scores
from .uncertainty_refinement import controlled_updates, rank_gate, uncertainty_rank

METHODS = ("baseline", "local_rgb", "uncertainty_gate", "matched_strength")


class UncertaintyExperiment(Experiment):
    def __init__(self, config, output_override=None):
        super().__init__(config, output_override)
        self.confidence_folder = ROOT / self.cfg["confidence_cache"]
        sources = (Path(__file__), *(Path(__file__).with_name(name) for name in (
            "cache_direction_c_uncertainty.py", "uncertainty_refinement.py", "run_direction_c_depth_sharpen.py", "depth_sharpening.py")),
            ROOT / "src/metric/engine.py")
        self.identity.update({p.relative_to(ROOT).as_posix(): sha256(p) for p in sources})

    def manifest_path(self, stage):
        return self.confidence_folder / f"{stage}_manifest.json"

    def read_manifest(self, stage):
        manifest = read_json(self.manifest_path(stage))
        pilot = self.design["curated_indices_zero_based"] + self.design["random_pilot_indices_zero_based"]
        ids = {"pilot": list(dict.fromkeys(pilot)), "development": self.development.tolist(), "test": self.test.tolist()}[stage]
        baseline = read_json(self.baseline / "manifest.json")
        shared = ("dataset_sha256", "splits_sha256", "model_config_sha256", "weights_sha256", "official_source")
        if (manifest["indices"] != ids or not manifest["depth_exactly_matches_reference"]
                or any(manifest["identity"][key] != baseline[key] for key in shared)
                or manifest["identity"]["engine_sha256"] != self.identity["src/metric/engine.py"]
                or manifest["identity"]["cache_sha256"] != self.identity["src/improvement/cache_direction_c_uncertainty.py"]):
            raise ValueError(f"Invalid uncertainty manifest: {stage}")
        return manifest

    def frozen_identity(self):
        development = self.manifest_path("development")
        return self.identity | {development.relative_to(ROOT).as_posix(): sha256(development)}

    def inputs(self, index, conf_hashes, test):
        rgb, truth = self.dataset.get(index)
        raw = self.depth(index, test)
        path = self.confidence_folder / f"confidence/{index:06d}.npy"
        if sha256(path) != conf_hashes[str(index)]:
            raise ValueError(f"Unexpected confidence array: {path}")
        confidence = np.load(path, allow_pickle=False)
        if confidence.shape != raw.shape or confidence.dtype != np.float32 or not np.isfinite(confidence).all():
            raise ValueError(f"Invalid confidence array: {path}")
        start = perf_counter()
        weights = boundary_weights(raw, self.depth_cfg)
        gray = grayscale(rgb)
        guide = guided_filter(gray, raw, self.filter["radius"], self.filter["epsilon"])
        local = mix(raw, guide, self.filter["alpha"], weights)
        local_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        band = weights > 0
        ranks, informative = uncertainty_rank(confidence[band])
        rank_ms = (perf_counter() - start) * 1000
        if test:
            saved = np.load(self.rgb_run / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
            if not np.array_equal(local, saved):
                raise ValueError(f"Original local RGB changed at index {index}")
        return rgb, truth, gray, raw, local, band, ranks, informative, local_ms, rank_ms

    def maps(self, index, conf_hashes, fraction, test):
        rgb, truth, gray, raw, local, band, ranks, informative, local_ms, rank_ms = self.inputs(index, conf_hashes, test)
        start = perf_counter()
        selected, uniform, weight, scale, budget_error = controlled_updates(
            raw, local, band, ranks, informative, fraction, self.cfg["ramp_fraction"])
        control_ms = (perf_counter() - start) * 1000
        if not np.array_equal(selected[~band], raw[~band]) or not np.array_equal(uniform[~band], raw[~band]):
            raise ValueError(f"Update escaped the original band at index {index}")
        mass = float(np.abs(selected - raw).sum(dtype=np.float64))
        if budget_error > max(.005, .00005 * mass):
            raise ValueError(f"Matched update budget differs at index {index}: {budget_error}")
        maps = dict(zip(METHODS, (raw, local, selected, uniform), strict=True))
        info = dict(band=band, informative=informative, ranks=ranks, weight=weight, scale=scale,
                    budget_error=budget_error, local_rgb_ms=local_ms, rank_ms=rank_ms, both_update_ms=control_ms)
        return rgb, truth, gray, maps, info


def quintiles(index, crop, valid, boundary, gt, band, ranks, raw, local):
    label = np.full(raw.shape, -1, np.int8)
    label[band] = np.minimum((5 * ranks).astype(np.int8), 4)
    label = label[crop][valid]
    base_error, rgb_error = (np.abs(np.clip(x[crop][valid].astype(np.float64), MIN_DEPTH, MAX_DEPTH) - gt) / gt
                             for x in (raw, local))
    gains = base_error - rgb_error
    rows = []
    for i in range(5):
        mask = boundary & (label == i)
        rows.append(dict(index_zero_based=int(index), matlab_index=int(index + 1), quintile=i + 1,
                         pixels=int(mask.sum()), original_absrel=region_mean(base_error, mask),
                         local_rgb_absrel=region_mean(rgb_error, mask), mean_gain=region_mean(gains, mask),
                         improved_pixel_fraction=region_mean(gains > 0, mask)))
    return rows


def summarize_quintiles(rows, split):
    summary = []
    for i in range(1, 6):
        group = [r for r in rows if r["quintile"] == i and r["pixels"]]
        keys = ("original_absrel", "local_rgb_absrel", "mean_gain", "improved_pixel_fraction")
        summary.append(dict(split=split, quintile=i, images=len(group), pixels=sum(r["pixels"] for r in group),
                            **{key: float(np.mean([r[key] for r in group])) if group else None for key in keys}))
    return summary


def select(exp, hashes):
    ids, fractions = exp.design["tuning_indices_zero_based"], exp.cfg["fractions"]
    scores = np.full((len(fractions) + 1, len(ids), 2), np.nan)
    for j, index in enumerate(ids):
        _, truth, _, raw, local, band, ranks, informative, *_ = exp.inputs(index, hashes, False)
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        for k, fraction in enumerate([None, *fractions]):
            if fraction is None:
                pred = local
            else:
                weight = rank_gate(ranks, fraction, exp.cfg["ramp_fraction"], informative)
                pred = raw.copy()
                pred[band] = raw[band] + weight * (local[band] - raw[band])
            error = np.abs(np.clip(pred[crop][valid].astype(np.float64), MIN_DEPTH, MAX_DEPTH) - gt) / gt
            scores[k, j] = (error.mean(), region_mean(error, boundary))
        if (j + 1) % 100 == 0 or j + 1 == len(ids):
            print(f"Grid: {j + 1}/{len(ids)} images, {len(fractions)} settings", flush=True)
    averages = np.nanmean(scores, axis=1)
    reference = dict(absrel=float(averages[0, 0]), boundary_absrel=float(averages[0, 1]))
    rows = []
    for fraction, (full, edge) in zip(fractions, averages[1:], strict=True):
        delta = float(full - reference["absrel"])
        rows.append(dict(top_fraction=fraction, absrel=float(full), boundary_absrel=float(edge), delta_absrel_vs_rgb=delta,
                         delta_boundary_vs_rgb=float(edge - reference["boundary_absrel"]),
                         within_budget=delta <= exp.cfg["max_absrel_increase_from_rgb"]))
    eligible = [r for r in rows if r["within_budget"]]
    best = (min(eligible, key=lambda r: (r["boundary_absrel"], r["absrel"])) if eligible
            else min(rows, key=lambda r: (r["absrel"], r["boundary_absrel"])))
    for row in rows:
        row["selected"] = row is best
    return reference, best, rows


def evaluate(exp, ids, hashes, fraction, title, test=False):
    rows, bins, profiles = [], [], []
    if test:
        with (exp.rgb_run / "test_metrics.csv").open(newline="", encoding="utf-8") as stream:
            previous = {(int(row["index_zero_based"]), row["method"]): row for row in csv.DictReader(stream)}
        (exp.output / "test_refined_depth").mkdir(exist_ok=True)
    for order, index in enumerate(ids, 1):
        if order == 1:
            exp.maps(index, hashes, fraction, test)
        _, truth, gray, maps, info = exp.maps(index, hashes, fraction, test)
        raw, local = maps["baseline"], maps["local_rgb"]
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        bins.extend(quintiles(index, crop, valid, boundary, gt, info["band"], info["ranks"], raw, local))
        ratio = exp.cfg["depth_jump_ratio"]
        mag = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1 / 8))
        texture = texture_opportunities(truth[crop], valid, mag[crop], np.clip(raw[crop], MIN_DEPTH, MAX_DEPTH),
                                        exp.cfg["flat_truth_relative_range"], ratio, exp.cfg["texture_gradient_percentile"])
        pair_count = sum(int(mask.sum()) for mask in texture)
        if test:
            np.save(exp.output / f"test_refined_depth/{index:06d}.npy", maps["uncertainty_gate"], allow_pickle=False)
        for method, depth in maps.items():
            jumps = depth_jumps(np.clip(depth[crop], MIN_DEPTH, MAX_DEPTH), ratio)
            count = sum(int((eligible & here).sum()) for eligible, here in zip(texture, jumps, strict=True))
            scores = all_scores(depth, truth, crop, valid, boundary, gt)
            if test and method in ("baseline", "local_rgb"):
                old = previous[index, method]
                keys = (*SCORES, "valid_pixels", "boundary_pixels", "nonboundary_pixels")
                np.testing.assert_allclose([scores[k] for k in keys], [float(old[k]) for k in keys], rtol=1e-10, atol=1e-12)
            rows.append(dict(index_zero_based=int(index), matlab_index=int(index + 1), method=method, **scores,
                             changed_fraction=float((depth[crop][valid] != raw[crop][valid]).mean()),
                             total_abs_update=float(np.abs(depth - raw).sum(dtype=np.float64)),
                             texture_pairs=pair_count, new_texture_jumps=count, uniform_scale=info["scale"],
                             informative_ranks=info["informative"], budget_error=info["budget_error"],
                             local_rgb_ms=info["local_rgb_ms"], rank_ms=info["rank_ms"], both_update_ms=info["both_update_ms"]))
        profiles.extend(profile_rows(maps, truth, crop, valid, ratio, index))
        if order % 100 == 0 or order == len(ids):
            print(f"{title}: {order}/{len(ids)} images", flush=True)
    return rows, bins, profiles


def summarize(rows, profiles):
    table = []
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        traces = [r for r in profiles if r["method"] == method]
        keys = (*SCORES, "changed_fraction", "total_abs_update")
        scores = {key: float(np.mean([r[key] for r in group if r[key] is not None])) for key in keys}
        ref, found, common = (sum(r[key] for r in traces) for key in ("reference_edges", "measurable_edges", "common_edges"))
        timing = ("local_rgb_ms",) if method == "local_rgb" else ("local_rgb_ms", "rank_ms", "both_update_ms")
        duration = float(np.mean([sum(row[k] for k in timing) for row in group])) if method != "baseline" else 0.
        table.append(dict(method=method, images=len(group), **scores, cpu_ms_including_matched_control=duration,
            texture_pairs=sum(r["texture_pairs"] for r in group), new_texture_jumps=sum(r["new_texture_jumps"] for r in group),
            reference_edges=ref, measurable_edges=found, profile_coverage=found / ref if ref else None, common_edges=common,
            midpoint_mae_px=sum(r["midpoint_error_sum_px"] for r in traces) / common if common else None,
            width_mae_px=sum(r["width_error_sum_px"] for r in traces) / common if common else None))
    return table


def paired(rows):
    selected = [r for r in rows if r["method"] == "uncertainty_gate"]
    result = {}
    for method in ("baseline", "local_rgb", "matched_strength"):
        reference = [r for r in rows if r["method"] == method]
        delta = np.array([a["boundary_absrel"] - b["boundary_absrel"] for a, b in zip(selected, reference, strict=True)
                          if a["boundary_absrel"] is not None and b["boundary_absrel"] is not None])
        result[method] = dict(mean_delta=float(delta.mean()), improved=int((delta < 0).sum()),
                              tied=int((delta == 0).sum()), worsened=int((delta > 0).sum()))
    return result


def write_stage(exp, split, rows, bins, profiles):
    write_rows(exp.output / f"{split}_metrics.csv", rows)
    write_rows(exp.output / f"{split}_quintile_metrics.csv", bins)
    write_rows(exp.output / f"{split}_quintile_summary.csv", summarize_quintiles(bins, split))
    write_rows(exp.output / f"{split}_profile_metrics.csv", profiles)


def verify(exp, rows, manifest_path):
    count = 0
    for row in rows:
        if row["method"] != "uncertainty_gate":
            continue
        idx = row["index_zero_based"]
        _, truth = exp.dataset.get(idx)
        depth = np.load(exp.output / f"test_refined_depth/{idx:06d}.npy", allow_pickle=False)
        scores = all_scores(depth, truth, *crop_masks(truth, exp.depth_cfg))
        np.testing.assert_allclose([scores[k] for k in SCORES], [row[k] for k in SCORES], rtol=1e-10, atol=1e-12)
        count += 1
    write_json(exp.output / "verification.json", dict(status="passed", rescored_maps=count, test_images=len(exp.test),
        test_confidence_manifest_sha256=sha256(manifest_path), frozen_configuration_matches=True,
        original_and_rgb_rows_match_prior_run=True, pre_and_post_gate_masks_verified=True,
        shared_truth_masks=True, max_per_image_absolute_budget_error=max(r["budget_error"] for r in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "test"))
    parser.add_argument("--config", default="configs/direction_c_uncertainty.yaml")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    exp = UncertaintyExperiment(ROOT / args.config, args.output_dir)
    try:
        exp.output.mkdir(parents=True, exist_ok=True)
        manifest = exp.read_manifest(args.stage)
        hashes = manifest["confidence_hashes"]
        if args.stage == "pilot":
            rows, bins, profiles = evaluate(exp, manifest["indices"], hashes, .50, "Pilot")
            write_stage(exp, "pilot", rows, bins, profiles)
            write_json(exp.output / "pilot_summary.json", summarize(rows, profiles))
        elif args.stage == "development":
            reference, best, grid = select(exp, hashes)
            write_rows(exp.output / "development_grid.csv", grid)
            ids = exp.design["validation_indices_zero_based"]
            rows, bins, profiles = evaluate(exp, ids, hashes, best["top_fraction"], "Validation")
            write_stage(exp, "validation", rows, bins, profiles)
            write_json(exp.output / "frozen_config.json", dict(identity=exp.frozen_identity(), config=exp.cfg,
                selected=best, selection_reference=reference, validation=summarize(rows, profiles), validation_pairs=paired(rows)))
            print(f"Frozen top fraction {best['top_fraction']:.0%}", flush=True)
        else:
            frozen_path = exp.output / "frozen_config.json"
            frozen = read_json(frozen_path)
            development = exp.read_manifest("development")
            if (frozen["identity"] != exp.frozen_identity() or frozen["config"] != exp.cfg
                    or development["identity"] != manifest["identity"]):
                raise ValueError("Frozen experiment or inference identity differs")
            selected = frozen["selected"]
            rows, bins, profiles = evaluate(exp, manifest["indices"], hashes, selected["top_fraction"], "Official test", test=True)
            write_stage(exp, "test", rows, bins, profiles)
            comparisons = summarize(rows, profiles)
            write_rows(exp.output / "test_comparison.csv", comparisons)
            verify(exp, rows, exp.manifest_path("test"))
            write_json(exp.output / "test_summary.json", dict(official_test_images=len(exp.test), selected=selected,
                methods=comparisons, paired_boundary_absrel=paired(rows), frozen_sha256=sha256(frozen_path),
                test_inference_with_confidence=dict(mean_ms=manifest["mean_ms"], peak_allocated_mib=manifest["peak_allocated_mib"],
                                                    depth_identical=manifest["depth_exactly_matches_reference"]),
                timing="Gated method CPU time includes creation of the matched-strength analysis control. No additional network."))
            for row in comparisons:
                print(row, flush=True)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

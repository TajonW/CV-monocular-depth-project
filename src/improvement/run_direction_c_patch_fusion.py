"""Pilot, tune, freeze and score the Direction C crop-fusion experiment."""

import argparse
import csv
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import sha256, write_json
from .cache_direction_c_patches import boxes_for, current_rgb
from .patch_depth_fusion import align_patches, depth_digest, fuse, patch_taper
from .rgb_edge_agreement import depth_jumps, texture_opportunities
from .run_direction_c import ROOT, boundary_weights, crop_masks, grayscale, read_json, region_mean, relative_errors, write_rows
from .run_direction_c_depth_sharpen import profile_rows
from .run_direction_c_rgb_agreement import Experiment, SCORES, all_scores

METHODS = ("baseline", "local_rgb", "same_region_rgb", "patch_unaligned", "patch_aligned")
CONFIG = "configs/direction_c_patch_fusion.yaml"


class PatchExperiment(Experiment):
    def __init__(self, config):
        super().__init__(config)
        self.patch_cache = ROOT / self.cfg["patch_cache"]
        self.taper = patch_taper(self.cfg["patch_height"], self.cfg["patch_width"], self.cfg["fade_px"])
        paths = [Path(__file__).with_name(name) for name in (
            "patch_depth_fusion.py", "cache_direction_c_patches.py", "run_direction_c_patch_fusion.py",
            "run_direction_c_depth_sharpen.py", "depth_sharpening.py")]
        paths.append(ROOT / "src/metric/engine.py")
        self.identity.update({path.relative_to(ROOT).as_posix(): sha256(path) for path in paths})

    def manifest(self, stage):
        directory = self.patch_cache / ("test" if stage == "test" else "development")
        path = directory / f"{stage}_manifest.json"
        manifest = read_json(path)
        identity = manifest["identity"]
        baseline = read_json(self.baseline / "manifest.json")
        for key in ("dataset_sha256", "splits_sha256", "model_config_sha256", "weights_sha256"):
            if identity[key] != baseline[key]:
                raise ValueError(f"Incorrect source for patch cache: {key}")
        for key, name in (("cache_sha256", "cache_direction_c_patches.py"), ("fusion_sha256", "patch_depth_fusion.py")):
            if identity[key] != self.identity[f"src/improvement/{name}"]:
                raise ValueError(f"Patch cache used changed code: {name}")
        if stage == "pilot":
            ids = list(dict.fromkeys(self.design["curated_indices_zero_based"] + self.design["random_pilot_indices_zero_based"]))
        else:
            ids = self.test.tolist() if stage == "test" else self.development.tolist()
        if manifest["stage"] != stage or manifest["indices"] != ids or set(manifest["images"]) != set(map(str, ids)):
            raise ValueError(f"Wrong image list for {stage}")
        if not manifest["full_matches_reference"] or manifest["network_shape"] != [1, 3, 490, 644]:
            raise ValueError(f"Unexpected unverified {stage} model input")
        return path, manifest

    def prepare(self, index, cache_path, cache):
        test = cache["stage"] == "test"
        rgb, truth = self.dataset.get(index)
        raw = self.depth(index, test)
        weights = boundary_weights(raw, self.depth_cfg)
        local = current_rgb(self, rgb, raw, weights)
        if test:
            reference = np.load(self.rgb_run / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
            np.testing.assert_array_equal(local, reference)
        path = cache_path.parent / f"{index:06d}.npz"
        if sha256(path) != cache["images"][str(index)]["file_sha256"]:
            raise ValueError(f"Patch data changed: {path}")
        with np.load(path, allow_pickle=False) as arrays:
            boxes, patches = arrays["boxes"], arrays["patches"]
        np.testing.assert_array_equal(boxes, boxes_for(weights, self.cfg, cache["patch_limit"]))
        if patches.dtype != np.float32 or patches.shape != (len(boxes), *self.taper.shape):
            raise ValueError(f"Incorrect patch geometry: {path}")
        alignment = align_patches(raw, weights, boxes, patches, self.taper, self.cfg["min_alignment_fraction"])
        return rgb, truth, raw, local, weights, boxes, patches, alignment

    def maps(self, prepared, limit, residual_max):
        _, _, raw, local, weights, boxes, patches, alignment = prepared
        args = (raw, weights, boxes, patches, alignment, self.taper, limit, residual_max, self.filter["alpha"])
        aligned, support, fade, accepted = fuse(*args)
        unaligned, unaligned_support, _, unaligned_accepted = fuse(*args, use_scale=False)
        if unaligned_accepted != accepted or not np.array_equal(unaligned_support, support):
            raise ValueError("Scale ablation must retain the same patches and blend weights")
        matched = raw + support * (local - raw)
        gate = (weights > 0) & (support > 0)
        for depth in (matched, unaligned, aligned):
            np.testing.assert_array_equal(depth[~gate], raw[~gate])
        return dict(zip(METHODS, (raw, local, matched, unaligned, aligned), strict=True)), gate, fade, accepted


def select(exp, cache_path, cache):
    variants = list(product(exp.cfg["patch_counts"], exp.cfg["residual_thresholds"]))
    ids = exp.design["tuning_indices_zero_based"]
    scores = np.full((len(variants) + 1, len(ids), 2), np.nan)
    for position, index in enumerate(ids):
        _, truth, raw, local, weights, boxes, patches, alignment = exp.prepare(index, cache_path, cache)
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        depths = [local]
        for limit, threshold in variants:
            depth, *_ = fuse(raw, weights, boxes, patches, alignment, exp.taper, limit, threshold, exp.filter["alpha"])
            depths.append(depth)
        for arm, depth in enumerate(depths):
            errors = relative_errors(depth, crop, valid, gt)
            scores[arm, position] = (errors.mean(), region_mean(errors, boundary))
        if (position + 1) % 100 == 0 or position + 1 == len(ids):
            print(f"Development grid: {position + 1}/{len(ids)}, {len(variants)} settings", flush=True)
    values = np.nanmean(scores, axis=1)
    reference = dict(absrel=float(values[0, 0]), boundary_absrel=float(values[0, 1]))
    grid = []
    for (limit, threshold), (absrel, edge) in zip(variants, values[1:], strict=True):
        delta = float(absrel - reference["absrel"])
        grid.append(dict(patch_count=limit, residual_max=threshold, absrel=float(absrel), boundary_absrel=float(edge),
                         delta_absrel_vs_rgb=delta, delta_boundary_vs_rgb=float(edge - reference["boundary_absrel"]),
                         within_budget=delta <= exp.cfg["max_absrel_increase_from_rgb"]))
    eligible = [row for row in grid if row["within_budget"]]
    if not eligible:
        raise ValueError("All crop settings exceeded the development AbsRel budget")
    best = min(eligible, key=lambda row: (row["boundary_absrel"], row["absrel"], row["patch_count"], row["residual_max"]))
    for row in grid:
        row["selected"] = row is best
    return reference, best, grid


def evaluate(exp, ids, cache_path, cache, limit, residual_max, title):
    rows, profiles, patch_rows, image_rows = [], [], [], []
    test = cache["stage"] == "test"
    if test:
        with (exp.rgb_run / "test_metrics.csv").open(newline="", encoding="utf-8") as stream:
            previous = {(int(row["index_zero_based"]), row["method"]): row for row in csv.DictReader(stream)}
        (exp.output / "test_refined_depth").mkdir(exist_ok=True)
    for order, index in enumerate(ids, 1):
        index = int(index)
        prepared = exp.prepare(index, cache_path, cache)
        rgb, truth, raw, _, _, boxes, _, alignment = prepared
        maps, gate, fade, accepted = exp.maps(prepared, limit, residual_max)
        details = dict(index_zero_based=index, matlab_index=index + 1)
        cropped, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        support = gate[cropped][valid]
        common_boundary = boundary & support
        image_rows.append(dict(**details, attempted=min(limit, len(boxes)), accepted=len(accepted),
                               valid_pixels=int(valid.sum()), gate_pixels=int(support.sum()),
                               boundary_pixels=int(boundary.sum()), covered_boundary_pixels=int(common_boundary.sum())))
        for slot, ((y, x, y1, x1), (scale, residual, anchors)) in enumerate(zip(boxes[:limit], alignment[:limit], strict=True)):
            patch_rows.append(dict(**details, patch_number=slot + 1, y0=int(y), x0=int(x), y1=int(y1), x1=int(x1),
                                   scale=scale, alignment_residual=residual, anchor_pixels=anchors, accepted=slot in accepted))
        if test:
            record = cache["images"][str(index)]
            refined = maps["patch_aligned"]
            if accepted != record["accepted"] or depth_digest(refined) != record["fused_sha256"]:
                raise ValueError(f"Scored prediction differs from timed benchmark: {index}")
            np.save(exp.output / f"test_refined_depth/{index:06d}.npy", refined, allow_pickle=False)
        ratio = exp.cfg["depth_jump_ratio"]
        gray = grayscale(rgb)
        magnitude = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1 / 8),
                             cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1 / 8))
        texture = texture_opportunities(truth[cropped], valid, magnitude[cropped], np.clip(raw[cropped], MIN_DEPTH, MAX_DEPTH),
                                        exp.cfg["flat_truth_relative_range"], ratio, exp.cfg["texture_gradient_percentile"])
        # Candidate pairs include at least one pixel in a crop's fade band that the fusion can update.
        fm = (fade & gate)[cropped]
        seam = (texture[0] & (fm[:, :-1] | fm[:, 1:]), texture[1] & (fm[:-1, :] | fm[1:, :]))
        seam_count = sum(int(mask.sum()) for mask in seam)
        for method, depth in maps.items():
            scores = all_scores(depth, truth, cropped, valid, boundary, gt)
            if test and method in ("baseline", "local_rgb"):
                keys = (*SCORES, "valid_pixels", "boundary_pixels", "nonboundary_pixels")
                np.testing.assert_allclose([scores[key] for key in keys],
                    [float(previous[index, method][key]) for key in keys], rtol=1e-10, atol=1e-12)
            jumps = depth_jumps(np.clip(depth[cropped], MIN_DEPTH, MAX_DEPTH), ratio)
            new_pairs = sum(int((eligible & here).sum()) for eligible, here in zip(seam, jumps, strict=True))
            rows.append(dict(**details, method=method, **scores, common_boundary_pixels=int(common_boundary.sum()),
                             common_boundary_absrel=region_mean(relative_errors(depth, cropped, valid, gt), common_boundary),
                             changed_fraction=float((depth[cropped][valid] != raw[cropped][valid]).mean()),
                             seam_pairs=seam_count, new_seam_jumps=new_pairs))
        profiles.extend(profile_rows(maps, truth, cropped, valid, ratio, index))
        if order % 100 == 0 or order == len(ids):
            print(f"{title}: {order}/{len(ids)} images", flush=True)
    return rows, profiles, patch_rows, image_rows


def mean(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return float(np.mean(values)) if values else None


def summarize(rows, profiles, patches, images):
    methods = []
    for method in METHODS:
        group = [row for row in rows if row["method"] == method]
        traces = [row for row in profiles if row["method"] == method]
        ref, found, common = (sum(row[key] for row in traces) for key in ("reference_edges", "measurable_edges", "common_edges"))
        methods.append(dict(method=method, images=len(group),
                            **{key: mean(group, key) for key in (*SCORES, "common_boundary_absrel", "changed_fraction")},
                            seam_pairs=sum(row["seam_pairs"] for row in group),
                            new_seam_jumps=sum(row["new_seam_jumps"] for row in group),
                            reference_edges=ref, measurable_edges=found, common_edges=common,
                            midpoint_mae_px=sum(row["midpoint_error_sum_px"] for row in traces) / common if common else None,
                            width_mae_px=sum(row["width_error_sum_px"] for row in traces) / common if common else None,
                            width_mean_px=sum(row["width_sum_px"] for row in traces) / common if common else None,
                            gt_width_mean_px=sum(row["ref_width_sum_px"] for row in traces) / common if common else None))
    used = [row for row in patches if row["accepted"]]
    total_boundary = sum(row["boundary_pixels"] for row in images)
    scale = [row["scale"] for row in used]
    return dict(methods=methods, crop_diagnostics=dict(attempted=len(patches), accepted=len(used),
                fallback_images=sum(row["accepted"] == 0 for row in images),
                missing_alignment_anchors=sum(row["scale"] is None for row in patches),
                scale_p10_p50_p90=np.percentile(scale, [10, 50, 90]).tolist() if scale else None,
                mean_alignment_residual=mean(used, "alignment_residual"),
                boundary_coverage=sum(row["covered_boundary_pixels"] for row in images) / total_boundary,
                crop_support_images=sum(row["covered_boundary_pixels"] > 0 for row in images),
                total_valid_gate_fraction=sum(row["gate_pixels"] for row in images) / sum(row["valid_pixels"] for row in images)))


def paired(rows):
    aligned = [row for row in rows if row["method"] == "patch_aligned"]
    result = {}
    for method in METHODS[:-1]:
        other = [row for row in rows if row["method"] == method]
        result[method] = {}
        for metric in ("boundary_absrel", "common_boundary_absrel"):
            changes = np.array([a[metric] - b[metric] for a, b in zip(aligned, other, strict=True)
                                if a[metric] is not None and b[metric] is not None])
            result[method][metric] = dict(delta=float(changes.mean()) if changes.size else None,
                improved=int((changes < 0).sum()), tied=int((changes == 0).sum()), worsened=int((changes > 0).sum()))
    return result


def save_evaluation(output, prefix, result):
    rows, profiles, patches, images = result
    for suffix, table in (("metrics", rows), ("profiles", profiles), ("patches", patches), ("coverage", images)):
        write_rows(output / f"{prefix}_{suffix}.csv", table)
    summary = summarize(*result)
    summary["paired"] = paired(rows)
    write_rows(output / f"{prefix}_comparison.csv", summary["methods"])
    return summary


def resources(exp, cache):
    rows = [dict(matlab_index=index + 1, method=method, additional_crop_inferences=record["attempted"] if method == "patch_aligned" else 0,
                 **record[method]) for index in cache["indices"] for record in [cache["images"][str(index)]]
            for method in ("baseline", "local_rgb", "patch_aligned")]
    write_rows(exp.output / "test_resources.csv", rows)
    summary = []
    for method in ("baseline", "local_rgb", "patch_aligned"):
        group = [row for row in rows if row["method"] == method]
        ms = [row["ms"] for row in group]
        summary.append(dict(method=method, images=len(group), mean_ms=float(np.mean(ms)), median_ms=float(np.median(ms)),
                            p95_ms=float(np.percentile(ms, 95)), peak_allocated_mib=max(r["peak_allocated_mib"] for r in group),
                            peak_reserved_mib=max(r["peak_reserved_mib"] for r in group),
                            mean_additional_crop_inferences=mean(group, "additional_crop_inferences"),
                            total_additional_crop_inferences=sum(r["additional_crop_inferences"] for r in group)))
    write_rows(exp.output / "test_resource_summary.csv", summary)
    return summary


def verify(exp, rows, cache):
    count = 0
    for row in rows:
        if row["method"] != "patch_aligned":
            continue
        index = row["index_zero_based"]
        _, truth = exp.dataset.get(index)
        depth = np.load(exp.output / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
        scores = all_scores(depth, truth, *crop_masks(truth, exp.depth_cfg))
        np.testing.assert_allclose([scores[key] for key in SCORES], [row[key] for key in SCORES], rtol=1e-10, atol=1e-12)
        if depth_digest(depth) != cache["images"][str(index)]["fused_sha256"]:
            raise ValueError(f"Saved depth differs from timed output: {index}")
        count += 1
    if count != len(exp.test):
        raise ValueError(f"Incomplete formal test: {count} maps")
    write_json(exp.output / "verification.json", dict(status="passed", rescored_maps=count, frozen_settings_verified=True,
        saved_maps_match_timed_pipeline_exactly=True, full_depth_replay_matches_part2_exactly=True,
        local_rgb_replay_matches_saved_direction_c_exactly=True, test_reference_metric_rows_matched=True,
        unchanged_outside_blend_support=True, identical_support_for_scale_ablation=True,
        dataset_sha256=cache["identity"]["dataset_sha256"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "test"))
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    exp = PatchExperiment(ROOT / args.config)
    try:
        exp.output.mkdir(parents=True, exist_ok=True)
        cache_path, cache = exp.manifest(args.stage)
        frozen_path = exp.output / "frozen_config.json"
        if args.stage == "pilot":
            result = evaluate(exp, cache["indices"], cache_path, cache, exp.cfg["pilot_max_patches"],
                              exp.cfg["pilot_residual_threshold"], "Pilot")
            write_json(exp.output / "pilot_summary.json", save_evaluation(exp.output, "pilot", result))
        elif args.stage == "development":
            pilot_path, _ = exp.manifest("pilot")
            dependency = {str(path.relative_to(ROOT).as_posix()): sha256(path) for path in (cache_path, pilot_path)}
            reference, best, grid = select(exp, cache_path, cache)
            write_rows(exp.output / "development_grid.csv", grid)
            result = evaluate(exp, exp.design["validation_indices_zero_based"], cache_path, cache,
                              best["patch_count"], best["residual_max"], "Independent development validation")
            validation = save_evaluation(exp.output, "validation", result)
            write_json(frozen_path, dict(identity=exp.identity | dependency, config=exp.cfg, selected=best,
                                        selection_reference=reference, validation=validation))
            print(f"Frozen settings: K={best['patch_count']}, alignment residual <= {best['residual_max']:.0%}", flush=True)
        else:
            frozen = read_json(frozen_path)
            if (frozen["config"] != exp.cfg or cache["frozen_sha256"] != sha256(frozen_path)
                or not exp.identity.items() <= frozen["identity"].items()
                or any(sha256(ROOT / path) != digest for path, digest in frozen["identity"].items())):
                raise ValueError("Source, parameters or development inputs changed after freezing")
            best = frozen["selected"]
            result = evaluate(exp, exp.test, cache_path, cache, best["patch_count"], best["residual_max"], "Official test")
            summary = save_evaluation(exp.output, "test", result)
            verify(exp, result[0], cache)
            summary.update(official_test_images=len(exp.test), selected=best, resources=resources(exp, cache),
                           device=cache["identity"]["device"], device_total_mib=cache["identity"]["total_gpu_mib"],
                           torch=cache["identity"]["torch"], cuda=cache["identity"]["cuda"],
                           network_shape=cache["network_shape"], warmup_runs=cache["warmup_runs"],
                           timing_scope="Synchronized wall time on loaded RGB through CPU depth output, including crop and fusion "
                                        "or RGB filtering. Excludes disk and scoring. GPU peaks use the PyTorch CUDA allocator.",
                           frozen_sha256=sha256(frozen_path))
            write_json(exp.output / "test_summary.json", summary)
            for row in summary["methods"] + summary["resources"]:
                print(row, flush=True)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

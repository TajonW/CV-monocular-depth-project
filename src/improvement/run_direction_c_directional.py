"""Compare isotropic and RGB-supported directional smoothing on the NYU splits."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import sha256, write_json
from .directional_smoothing import NeighborSmoother, along_errors, along_references, angle_comparison, coherent_normals, support_field
from .narrow_depth_edges import narrow_pairs
from .patch_depth_fusion import depth_digest
from .run_direction_c import ROOT, boundary_weights, crop_masks, grayscale, read_json, region_mean, relative_errors, write_rows
from .run_direction_c_displacement import avg, geometry_rows, read_test_metrics
from .run_direction_c_multiscale import MultiscaleExperiment, added_jumps, narrow_metrics, texture_set, update_mass
from .run_direction_c_rgb_agreement import SCORES, all_scores

CONFIG = "configs/direction_c_directional.yaml"
METHODS = ("baseline", "local_rgb", "same_region_gray", "isotropic", "directional")
ALL_METHODS = (*METHODS, "isotropic_equal", "directional_equal")
ALONG = ("along_residual_mae_m", "shared_along_residual_mae_m")


class DirectionalExperiment(MultiscaleExperiment):
    def __init__(self, config):
        super().__init__(config)
        paths = [Path(__file__), Path(__file__).with_name("directional_smoothing.py")]
        self.identity.update({p.relative_to(ROOT).as_posix(): sha256(p) for p in paths})

    def field(self, raw, gray, weights):
        return support_field(raw, gray, weights, self.coordinates, self.single_radius, self.single_angle,
                             self.depth_cfg["prediction_expansion"], self.percentile, self.cfg["min_normal_coherence"])

    def smoother(self, raw, weights, field):
        return NeighborSmoother(raw, weights, field["gate"], field["nx"], field["ny"], self.filter["alpha"])

    def prepare(self, index, test):
        rgb, truth = self.dataset.get(index)
        raw = self.depth(index, test)
        weights, gray = boundary_weights(raw, self.depth_cfg), grayscale(rgb)
        local = self.local(raw, gray, weights)
        if test:
            reference = np.load(self.rgb_run / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
            np.testing.assert_array_equal(local, reference)
        return rgb, truth, raw, gray, weights, local

    def maps(self, prepared, settings):
        _, _, raw, gray, weights, local = prepared
        rho, steps = settings
        field = self.field(raw, gray, weights)
        gate = field["gate"]
        operator = self.smoother(raw, weights, field)
        iso = operator.at_iterations(1., (steps,))[steps]
        directional = operator.at_iterations(rho, (steps,))[steps]
        equal, mass, scales, gap = angle_comparison(raw, iso, directional)
        maps = dict(zip(ALL_METHODS, (raw, local, np.where(gate, local, raw), iso, directional, *equal), strict=True))
        for name, depth in maps.items():
            if not np.isfinite(depth).all():
                raise ValueError(f"Invalid depths produced for {name}")
            allowed = weights > 0 if name == "local_rgb" else gate
            np.testing.assert_array_equal(depth[~allowed], raw[~allowed])
        return maps, field, dict(equal_mass_target_m=mass, iso_scale=scales[0], directional_scale=scales[1], gap=gap)

    def postprocess(self, name, rgb, raw, settings):
        if name == "baseline":
            return raw
        weights, gray = boundary_weights(raw, self.depth_cfg), grayscale(rgb)
        if name == "local_rgb":
            return self.local(raw, gray, weights)
        field = self.field(raw, gray, weights)
        if name == "same_region_gray":
            return np.where(field["gate"], self.local(raw, gray, weights), raw)
        rho, steps = settings
        operator = self.smoother(raw, weights, field)
        return operator.at_iterations(1. if name == "isotropic" else rho, (steps,))[steps]


def parameters(row):
    return row["cross_edge_weight"], row["iterations"]


def synthetic_check(exp):
    y, x = np.indices((72, 96), dtype=np.float32)
    result = {}
    rho, steps = exp.cfg["pilot_cross_edge_weight"], exp.cfg["pilot_iterations"]
    for label, ax, ay in (("vertical", 1., 0.), ("diagonal", np.sqrt(.5), np.sqrt(.5))):
        n = ax*(x-47.5)+ay*(y-35.5)
        tangent = -ay*x+ax*y
        clean = np.where(n < 0, 2., 4.).astype(np.float32)
        noisy = clean + np.float32(.16)*np.sin(2.4*tangent.astype(np.float32))
        gate = (np.abs(n) < 7) & (x >= 4) & (x < 92) & (y >= 4) & (y < 68)
        nx, ny = np.full_like(x, ax), np.full_like(x, ay)
        weights = np.ones_like(x)
        op = NeighborSmoother(clean, weights, gate, nx, ny, exp.filter["alpha"])
        step_iso, step_dir = (op.at_iterations(w, (steps,))[steps] for w in (1., rho))
        edge = gate & (np.abs(n) <= 1)
        cross_iso, cross_dir = (float(np.abs(d[edge]-clean[edge]).mean()) for d in (step_iso, step_dir))
        assert cross_dir < cross_iso
        smoother = NeighborSmoother(noisy, weights, gate, nx, ny, exp.filter["alpha"])
        iso, direction = (smoother.at_iterations(w, (steps,))[steps] for w in (1., rho))
        sides = (np.abs(n) >= 3) & (np.abs(n) <= 5) & gate
        raw_error, iso_error, dir_error = (float(np.abs(d[sides]-clean[sides]).mean()) for d in (noisy, iso, direction))
        assert dir_error < raw_error
        equal, target, scale, _ = angle_comparison(noisy, iso, direction)
        for depth in (iso, direction, *equal):
            np.testing.assert_array_equal(depth[~gate], noisy[~gate])
        result[label] = dict(isotropic_cross_edge_mixing_m=cross_iso, directional_cross_edge_mixing_m=cross_dir,
            noisy_same_side_mae_m=raw_error, isotropic_same_side_mae_m=iso_error, directional_same_side_mae_m=dir_error,
            equal_update_mass_m=target, iso_equal_scale=scale[0], directional_equal_scale=scale[1])
    seed = np.zeros(x.shape, bool)
    nx, ny = np.zeros_like(x), np.zeros_like(x)
    seed[30, 31] = seed[31, 30] = True
    nx[30, 31] = ny[31, 30] = 1
    _, _, reliable, coherence = coherent_normals(seed, nx, ny, 3, exp.cfg["min_normal_coherence"])
    assert not reliable[30, 30] and coherence[30, 30] == 0
    nx[31, 30], ny[31, 30] = -1, 0
    _, _, aligned, _ = coherent_normals(seed, nx, ny, 3, exp.cfg["min_normal_coherence"])
    assert aligned[30, 30]
    thin = np.where((x >= 45) & (x < 48), 2., 4.).astype(np.float32)
    field = np.ones_like(thin)
    op = NeighborSmoother(thin, field, field.astype(bool), field, np.zeros_like(field), exp.filter["alpha"])
    iso, directional = (op.at_iterations(w, (steps,))[steps] for w in (1., rho))
    assert np.abs(directional-thin).mean() < np.abs(iso-thin).mean()
    return dict(status="passed", noisy_steps=result, orthogonal_corner_rejected=True, opposite_signed_parallel_normals_supported=True,
                narrow_bar_directional_mixing_lower=True, outside_common_area_exact=True)


def choose(exp):
    strengths, rounds = exp.cfg["cross_edge_weights"], exp.cfg["iterations"]
    settings = list(product(strengths, rounds))
    ids = exp.design["tuning_indices_zero_based"]
    scores = np.full((len(settings)+1, len(ids), 2), np.nan)
    for pos, index in enumerate(ids):
        _, truth, raw, gray, weights, local = exp.prepare(index, False)
        field = exp.field(raw, gray, weights)
        operator = exp.smoother(raw, weights, field)
        outputs = {rho: operator.at_iterations(rho, rounds) for rho in strengths}
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        for arm, depth in enumerate([local] + [outputs[rho][steps] for rho, steps in settings]):
            errors = relative_errors(depth, crop, valid, gt)
            scores[arm, pos] = (errors.mean(), region_mean(errors, boundary))
        if (pos+1) % 100 == 0 or pos+1 == len(ids):
            print(f"Development grid: {pos+1}/{len(ids)}", flush=True)
    means = np.nanmean(scores, axis=1)
    ref = dict(absrel=float(means[0, 0]), boundary_absrel=float(means[0, 1]))
    grid = []
    for (rho, steps), (full, edge) in zip(settings, means[1:], strict=True):
        delta = float(full - ref["absrel"])
        grid.append(dict(cross_edge_weight=rho, iterations=steps, absrel=float(full), boundary_absrel=float(edge),
                         delta_absrel_vs_gray=delta, within_budget=delta <= exp.cfg["max_absrel_increase_from_rgb"]))
    eligible = [row for row in grid if row["within_budget"]]
    if not eligible:
        raise ValueError("No directionality setting meets the full-image AbsRel budget")
    best = min(eligible, key=lambda row: (row["boundary_absrel"], row["iterations"]))
    for row in grid:
        row["selected"] = row is best
    return ref, best, grid


def evaluate(exp, ids, settings, stage):
    test = stage == "test"
    saved = exp.output / "test_refined_depth"
    if test:
        saved.mkdir(exist_ok=True)
        reference = read_test_metrics(exp.single_run / "test_metrics.csv")
    rows, profiles, audits = [], [], []
    for order, index in enumerate(ids, 1):
        index = int(index)
        prepared = exp.prepare(index, test)
        _, truth, raw, _, weights, _ = prepared
        maps, field, balance = exp.maps(prepared, settings)
        gate = field["gate"]
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        ratio, flat = exp.cfg["depth_jump_ratio"], exp.cfg["flat_truth_relative_range"]
        texture = texture_set(exp, truth[crop], valid, field["rgb_magnitude"][crop], raw[crop])
        texture_pairs = sum(int(mask.sum()) for mask in texture)
        gap = (exp.cfg["narrow_min_gap_px"], exp.cfg["narrow_max_gap_px"])
        narrow = [narrow_pairs(z, v, ratio, *gap) for z, v in ((truth[crop], valid), (truth[crop].T, valid.T))]
        along = along_references(truth[crop], valid, gate[crop], ratio, flat)
        details = dict(index_zero_based=index, matlab_index=index+1)
        for name, depth in maps.items():
            scores = all_scores(depth, truth, crop, valid, boundary, gt)
            added = added_jumps(depth[crop], texture, ratio)
            if test and name in METHODS[:2]:
                known = reference[index, name]
                keys = (*SCORES, "valid_pixels", "boundary_pixels", "nonboundary_pixels")
                np.testing.assert_allclose([scores[k] for k in keys], [float(known[k]) for k in keys], rtol=1e-10, atol=1e-12)
                if added != int(known["new_texture_jumps"]):
                    raise ValueError(f"Reference texture count differs: {index+1}, {name}")
            allowed = weights > 0 if name == "local_rgb" else np.zeros_like(gate) if name == "baseline" else gate
            clipped = np.clip(depth[crop], MIN_DEPTH, MAX_DEPTH)
            narrow_count, narrow_coverage, narrow_both = narrow_metrics(clipped, allowed[crop], valid, narrow, exp.cfg)
            along_all, along_shared = along_errors(clipped, along)
            rows.append(dict(**details, method=name, **scores, texture_pairs=texture_pairs, texture_jumps=added,
                changed_fraction=float((depth[crop][valid] != raw[crop][valid]).mean()),
                update_mass_m=update_mass(raw, depth), covered_boundary_pixels=int((allowed[crop][valid] & boundary).sum()),
                narrow_pairs=sum(len(p[0]) for p in narrow), retained_narrow_pairs=narrow_count,
                covered_narrow_edges=narrow_coverage, covered_narrow_pairs=narrow_both,
                along_pairs=int(along[-2].sum()), shared_along_pairs=int(along[-1].sum()),
                along_residual_mae_m=along_all, shared_along_residual_mae_m=along_shared,
                depth_sha256=depth_digest(depth) if test else None))
        profiles.extend(geometry_rows(maps, truth, crop, valid, gate, ratio, details))
        audits.append(dict(**details, original_band_pixels=int((weights > 0).sum()),
                           matched_gate_pixels=int(field["matched_gate"].sum()), shared_gate_pixels=int(gate.sum()),
                           accepted_anchors=field["matched_anchors"], **balance))
        if test:
            np.save(saved / f"{index:06d}.npy", maps["directional"], allow_pickle=False)
        if order % 100 == 0 or order == len(ids):
            print(f"{stage}: {order}/{len(ids)}", flush=True)
    return rows, profiles, audits


def publish(output, stage, result):
    rows, profiles, audits = result
    methods, geometry = [], []
    count_keys = ("texture_pairs", "texture_jumps", "boundary_pixels", "covered_boundary_pixels",
                  "narrow_pairs", "retained_narrow_pairs", "covered_narrow_edges", "covered_narrow_pairs",
                  "along_pairs", "shared_along_pairs")
    for name in ALL_METHODS:
        group = [r for r in rows if r["method"] == name]
        counts = {key: sum(r[key] for r in group) for key in count_keys}
        methods.append(dict(method=name, images=len(group), **{key: avg(group, key)
            for key in (*SCORES, "changed_fraction", "update_mass_m", *ALONG)}, **counts,
            along_images=sum(r["along_pairs"]>0 for r in group),
            shared_along_images=sum(r["shared_along_pairs"]>0 for r in group),
            boundary_coverage=counts["covered_boundary_pixels"]/counts["boundary_pixels"],
            narrow_retention=counts["retained_narrow_pairs"]/counts["narrow_pairs"] if counts["narrow_pairs"] else None))
        for region in ("all", "same_region"):
            subset = [r for r in profiles if r["method"] == name and r["region"] == region]
            ref, found, common = (sum(r[k] for r in subset) for k in ("reference_edges", "measurable_edges", "common_edges"))
            geometry.append(dict(method=name, region=region, reference_edges=ref, measurable_edges=found,
                common_edges=common, measurable_fraction=found/ref if ref else None,
                midpoint_mae_px=sum(r["midpoint_error_sum_px"] for r in subset)/common if common else None,
                width_mae_px=sum(r["width_error_sum_px"] for r in subset)/common if common else None,
                width_mean_px=sum(r["width_sum_px"] for r in subset)/common if common else None,
                gt_width_mean_px=sum(r["gt_width_sum_px"] for r in subset)/common if common else None))
    for suffix, records in (("metrics", rows), ("profiles", profiles), ("audit", audits),
                            ("comparison", methods), ("profile_summary", geometry)):
        write_rows(output / f"{stage}_{suffix}.csv", records)
    return dict(methods=methods, geometry=geometry, max_equal_budget_error_m=max(row["gap"] for row in audits))


def verify(exp, rows, dataset_hash):
    verified = 0
    for row in rows:
        if row["method"] != "directional":
            continue
        index = row["index_zero_based"]
        _, truth = exp.dataset.get(index)
        depth = np.load(exp.output / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
        scores = all_scores(depth, truth, *crop_masks(truth, exp.depth_cfg))
        np.testing.assert_allclose([scores[k] for k in SCORES], [row[k] for k in SCORES], rtol=1e-10, atol=1e-12)
        if depth_digest(depth) != row["depth_sha256"]:
            raise ValueError(f"Saved output changed on NYU {index+1}")
        verified += 1
    if verified != len(exp.test):
        raise ValueError("Formal directional test is incomplete")
    write_json(exp.output / "verification.json", dict(status="passed", rescored_maps=verified, dataset_sha256=dataset_hash,
        baseline_gray_reproduced=True, original_texture_counts_reproduced=True, exact_outside_shared_support=True,
        equal_update_mass_checked=True, saved_prediction_digests_verified=True, frozen_settings_verified=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "test"))
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    exp = DirectionalExperiment(ROOT / args.config)
    try:
        exp.output.mkdir(parents=True, exist_ok=True)
        if args.stage == "pilot":
            write_json(exp.output / "synthetic_checks.json", synthetic_check(exp))
            ids = list(dict.fromkeys(exp.design["curated_indices_zero_based"] + exp.design["random_pilot_indices_zero_based"]))
            settings = exp.cfg["pilot_cross_edge_weight"], exp.cfg["pilot_iterations"]
            result = evaluate(exp, ids, settings, "pilot")
            write_json(exp.output / "pilot_summary.json", publish(exp.output, "pilot", result))
        elif args.stage == "development":
            if read_json(exp.output / "synthetic_checks.json")["status"] != "passed":
                raise ValueError("Run the synthetic checks and pilot first")
            ref, best, grid = choose(exp)
            write_rows(exp.output / "development_grid.csv", grid)
            result = evaluate(exp, exp.design["validation_indices_zero_based"], parameters(best), "validation")
            validation = publish(exp.output, "validation", result)
            write_json(exp.output / "frozen_config.json", dict(config=exp.cfg, identity=exp.identity,
                selected=best, selection_reference=ref, validation=validation))
            print(f"Frozen cross-edge weight/iterations: {parameters(best)}", flush=True)
        else:
            frozen, digest = exp.frozen()
            dataset_hash = sha256(Path(exp.dataset.file.filename))
            if dataset_hash != read_json(exp.baseline / "manifest.json")["dataset_sha256"]:
                raise ValueError("NYU dataset differs from Part 2")
            result = evaluate(exp, exp.test, parameters(frozen["selected"]), "test")
            summary = publish(exp.output, "test", result)
            verify(exp, result[0], dataset_hash)
            write_json(exp.output / "test_summary.json", dict(**summary, frozen_sha256=digest, selected=frozen["selected"]))
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

"""Tune and verify repeated-scale RGB contour support on official NYU splits."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import sha256, write_json
from .edge_refinement import guided_filter, mix
from .multiscale_contours import depth_support, scale_votes
from .narrow_depth_edges import narrow_pairs, pair_coverage, preserved_pairs
from .patch_depth_fusion import depth_digest
from .rgb_edge_agreement import depth_jumps, match_edges, matched_strength, texture_opportunities, update_gate
from .run_direction_c import ROOT, boundary_weights, crop_masks, grayscale, read_json, region_mean, relative_errors, write_rows
from .run_direction_c_displacement import avg, geometry_rows, read_test_metrics
from .run_direction_c_rgb_agreement import Experiment, SCORES, all_scores

CONFIG = "configs/direction_c_multiscale.yaml"
METHODS = ("baseline", "local_rgb", "single_scale", "matched_strength", "multiscale")


class MultiscaleExperiment(Experiment):
    def __init__(self, config):
        super().__init__(config)
        self.single_run = ROOT / self.cfg["single_scale_run"]
        frozen_path = self.single_run / "frozen_config.json"
        single = read_json(frozen_path)
        for path, digest in single["identity"].items():
            if sha256(ROOT / path) != digest:
                raise ValueError(f"Single-scale reference changed: {path}")
        self.single_radius = single["selected"]["radius_px"]
        self.single_angle = single["selected"]["angle_deg"]
        self.percentile = single["config"]["rgb_gradient_percentile"]
        paths = [Path(__file__), *(Path(__file__).with_name(name) for name in (
            "multiscale_contours.py", "narrow_depth_edges.py", "depth_sharpening.py",
            "patch_depth_fusion.py", "run_direction_c_displacement.py")), ROOT / "src/metric/engine.py",
            frozen_path, self.single_run / "test_metrics.csv"]
        self.identity.update({p.relative_to(ROOT).as_posix(): sha256(p) for p in paths})

    def local(self, raw, gray, weights):
        candidate = guided_filter(gray, raw, self.filter["radius"], self.filter["epsilon"])
        return mix(raw, candidate, self.filter["alpha"], weights)

    def gates(self, raw, gray, band, radii, number):
        fine, coarse, votes = scale_votes(gray, band, self.coordinates, self.cfg, self.percentile, radii)
        single, count, stable = depth_support(raw, band, fine, votes, self.coordinates, self.single_radius,
                                             self.single_angle, self.depth_cfg["prediction_expansion"], number)
        return single, count, stable, fine, coarse, votes

    def prepare(self, index, test):
        rgb, truth = self.dataset.get(index)
        raw = self.depth(index, test)
        gray = grayscale(rgb)
        weights = boundary_weights(raw, self.depth_cfg)
        local = self.local(raw, gray, weights)
        if test:
            saved = np.load(self.rgb_run / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
            np.testing.assert_array_equal(local, saved)
        return rgb, truth, raw, gray, weights > 0, local

    def maps(self, prepared, settings):
        _, _, raw, gray, band, local = prepared
        radius, required = settings
        single_gate, single_count, variants, fine, coarse, votes = self.gates(raw, gray, band, [radius], [required])
        multiscale_gate, stable_count = variants[settings]
        single = np.where(single_gate, local, raw)
        multi = np.where(multiscale_gate, local, raw)
        control, scale, target = matched_strength(raw, single, multiscale_gate)
        budget_gap = abs(target - update_mass(raw, control))
        if scale > 1 or budget_gap > max(.005, target*.00005):
            raise ValueError(f"Invalid matched update mass: {target}, error {budget_gap}")
        for value, gate in ((single, single_gate), (control, single_gate), (multi, multiscale_gate)):
            np.testing.assert_array_equal(value[~gate], raw[~gate])
        maps = dict(zip(METHODS, (raw, local, single, control, multi), strict=True))
        gates = dict(zip(METHODS, (np.zeros_like(band), band, single_gate, single_gate & (scale > 0), multiscale_gate), strict=True))
        return maps, gates, dict(fine=fine, coarse=coarse, votes=votes[radius], single_count=single_count,
                                  stable_count=stable_count, scale=scale, target=target, budget_gap=budget_gap)

    def postprocess(self, method, rgb, raw, settings):
        if method == "baseline":
            return raw
        gray, weights = grayscale(rgb), boundary_weights(raw, self.depth_cfg)
        local = self.local(raw, gray, weights)
        if method == "local_rgb":
            return local
        band, expansion = weights > 0, self.depth_cfg["prediction_expansion"]
        if method == "single_scale":
            anchors, cosines, _, _ = match_edges(gray, raw, band, [self.single_radius], self.percentile, self.coordinates)
            gate, _ = update_gate(band, anchors, cosines[self.single_radius], expansion, self.single_angle)
            return np.where(gate, local, raw)
        radius, required = settings
        single, _, variants, *_ = self.gates(raw, gray, band, [radius], [required])
        gate, _ = variants[settings]
        if method == "multiscale":
            return np.where(gate, local, raw)
        control, _, _ = matched_strength(raw, np.where(single, local, raw), gate)
        return control

    def frozen(self):
        path = self.output / "frozen_config.json"
        frozen = read_json(path)
        if frozen["identity"] != self.identity or frozen["config"] != self.cfg:
            raise ValueError("Multiscale experiment changed after the development freeze")
        return frozen, sha256(path)


def update_mass(raw, depth):
    return float(np.abs(depth-raw).sum(dtype=np.float64))


def parameters(row):
    return row["cross_scale_radius_px"], row["required_scales"]


def synthetic_check(exp):
    y, x = np.indices((64, 160), dtype=np.float32)

    def step(center, slope):
        return 1 / (1 + np.exp(np.clip(-(x-center)*slope, -60, 60)))

    gray = .12 + .46*step(44, 2)
    gray += (((x >= 49) & (x <= 80))*np.where(x % 4 < 2, .13, -.13)).astype(np.float32)
    gray += (((x >= 109) & (x <= 111))*.28).astype(np.float32)
    raw = (2 + .9*step(44, 1.1) + 1.2*step(55, 1.1) - .8*((x >= 109) & (x <= 111))).astype(np.float32)
    band = np.ones_like(raw, bool)
    fine, _, votes = scale_votes(gray, band, (y, x), exp.cfg, exp.percentile, [1, 2])
    counts = {}
    for label, low, high in (("object_edge", 40, 47), ("striped_texture", 54, 75), ("narrow_bar", 105, 115)):
        region = np.s_[8:-8, low:high]
        counts[label] = [int(fine[0][region].sum()), int((votes[2][region] >= 2).sum()), int((votes[2][region] >= 3).sum())]
    assert 0 < counts["object_edge"][0] == counts["object_edge"][2]
    assert counts["striped_texture"][0] > counts["striped_texture"][2]
    assert counts["narrow_bar"][0] > 0
    # The real depth-derived band includes part of the striped area near the synthetic transition.
    weights = boundary_weights(raw, exp.depth_cfg)
    real_band = weights > 0
    assert np.any(real_band & (x >= 54) & (x <= 75))
    fine, _, real_votes = scale_votes(gray, real_band, (y, x), exp.cfg, exp.percentile, [2])
    single, _, stable = depth_support(raw, real_band, fine, real_votes, (y, x), exp.single_radius, exp.single_angle,
                                      exp.depth_cfg["prediction_expansion"], [3])
    gate, _ = stable[2, 3]
    local = exp.local(raw, gray, weights)
    single_output, multi = (np.where(mask, local, raw) for mask in (single, gate))
    equal, scale, target = matched_strength(raw, single_output, gate)
    np.testing.assert_allclose(update_mass(raw, equal), target, atol=.005, rtol=.00005)
    np.testing.assert_array_equal(multi[~gate], raw[~gate])
    z = np.where((x >= 109) & (x <= 111), 2., 4.).astype(np.float32)
    valid = np.ones_like(z, bool)
    pair = narrow_pairs(z, valid, 1.10, 3, 10)
    assert len(pair[0]) == z.shape[0]
    assert preserved_pairs(z, valid, pair, 1.10, 2) == z.shape[0]
    assert preserved_pairs(np.full_like(z, 4), valid, pair, 1.10, 2) == 0
    return dict(status="passed", ridge_counts_single_two_three_scales=counts,
                texture_in_original_candidate_band=True, stable_gate_subset=True, outside_gate_exact=True,
                single_update_mass_m=update_mass(raw, single_output), multiscale_update_mass_m=target,
                matched_update_mass_m=update_mass(raw, equal), matched_scale=scale, narrow_detector_checks=True)


def texture_set(exp, truth, valid, magnitude, raw):
    return texture_opportunities(truth, valid, magnitude, np.clip(raw, MIN_DEPTH, MAX_DEPTH),
                                 exp.cfg["flat_truth_relative_range"], exp.cfg["depth_jump_ratio"], exp.percentile)


def added_jumps(depth, texture, ratio):
    jumps = depth_jumps(np.clip(depth, MIN_DEPTH, MAX_DEPTH), ratio)
    return sum(int((pairs & hit).sum()) for pairs, hit in zip(texture, jumps, strict=True))


def choose(exp):
    radii, numbers = exp.cfg["cross_scale_radii_px"], exp.cfg["required_scales"]
    combinations = list(product(radii, numbers))
    ids = exp.design["tuning_indices_zero_based"]
    values = np.full((len(combinations)+1, len(ids), 2), np.nan)
    texture_counts = np.zeros(len(combinations), np.int64)
    for pos, index in enumerate(ids):
        _, truth, raw, gray, band, local = exp.prepare(index, False)
        _, _, stable, fine, *_ = exp.gates(raw, gray, band, radii, numbers)
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        texture = texture_set(exp, truth[crop], valid, fine[3][crop], raw[crop])
        errors = relative_errors(local, crop, valid, gt)
        values[0, pos] = (errors.mean(), region_mean(errors, boundary))
        for arm, setting in enumerate(combinations):
            depth = np.where(stable[setting][0], local, raw)
            errors = relative_errors(depth, crop, valid, gt)
            values[arm+1, pos] = (errors.mean(), region_mean(errors, boundary))
            texture_counts[arm] += added_jumps(depth[crop], texture, exp.cfg["depth_jump_ratio"])
        if (pos+1) % 100 == 0 or pos+1 == len(ids):
            print(f"Development grid: {pos+1}/{len(ids)}", flush=True)
    means = np.nanmean(values, axis=1)
    reference = dict(absrel=float(means[0, 0]), boundary_absrel=float(means[0, 1]))
    grid = []
    for setting, (full, boundary), count in zip(combinations, means[1:], texture_counts, strict=True):
        radius, required = setting
        delta = float(full - means[0, 0])
        grid.append(dict(cross_scale_radius_px=radius, required_scales=required, absrel=float(full),
                         boundary_absrel=float(boundary), delta_absrel_vs_gray=delta,
                         delta_boundary_absrel_vs_gray=float(boundary-means[0, 1]), texture_jumps=int(count),
                         within_budget=delta <= exp.cfg["max_absrel_increase_from_rgb"]))
    eligible = [row for row in grid if row["within_budget"]]
    if not eligible:
        raise ValueError("No multiscale settings meet the development AbsRel budget")
    best = min(eligible, key=lambda row: (row["boundary_absrel"], row["texture_jumps"]))
    for row in grid:
        row["selected"] = row is best
    return reference, best, grid


def narrow_metrics(depth, gate, valid, references, cfg):
    ratio, tolerance = cfg["depth_jump_ratio"], cfg["narrow_match_tolerance_px"]
    depths = (depth, depth.T)
    gates, masks = (gate, gate.T), (valid, valid.T)
    retained = sum(preserved_pairs(dd, vv, pp, ratio, tolerance)
                   for dd, vv, pp in zip(depths, masks, references, strict=True))
    coverage = [pair_coverage(gg, pp) for gg, pp in zip(gates, references, strict=True)]
    return retained, sum(item[0] for item in coverage), sum(item[1] for item in coverage)


def evaluate(exp, ids, settings, stage):
    test = stage == "test"
    saved_dir = exp.output / "test_refined_depth"
    if test:
        saved_dir.mkdir(exist_ok=True)
        previous = read_test_metrics(exp.single_run / "test_metrics.csv")
    rows, profiles, audits = [], [], []
    for order, index in enumerate(ids, 1):
        index = int(index)
        prepared = exp.prepare(index, test)
        _, truth, raw, _, band, _ = prepared
        maps, gates, diagnostics = exp.maps(prepared, settings)
        if test:
            single = np.load(exp.single_run / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
            np.testing.assert_array_equal(maps["single_scale"], single)
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        ratio = exp.cfg["depth_jump_ratio"]
        texture = texture_set(exp, truth[crop], valid, diagnostics["fine"][3][crop], raw[crop])
        total_texture = sum(int(mask.sum()) for mask in texture)
        gap = (exp.cfg["narrow_min_gap_px"], exp.cfg["narrow_max_gap_px"])
        references = [narrow_pairs(z, mask, ratio, *gap) for z, mask in ((truth[crop], valid), (truth[crop].T, valid.T))]
        n_pairs = sum(len(p[0]) for p in references)
        details = dict(index_zero_based=index, matlab_index=index+1)
        for method, depth in maps.items():
            scores = all_scores(depth, truth, crop, valid, boundary, gt)
            texture_jumps = added_jumps(depth[crop], texture, ratio)
            if test and method in METHODS[:3]:
                name = "position_direction" if method == "single_scale" else method
                reference = previous[index, name]
                keys = (*SCORES, "valid_pixels", "boundary_pixels", "nonboundary_pixels")
                np.testing.assert_allclose([scores[key] for key in keys], [float(reference[key]) for key in keys],
                                           rtol=1e-10, atol=1e-12)
                if texture_jumps != int(reference["new_texture_jumps"]):
                    raise ValueError(f"Original texture metric differs for {index+1}: {method}")
            gate = gates[method][crop]
            changed = depth[crop][valid] != raw[crop][valid]
            kept, covered_edges, covered_pairs = narrow_metrics(np.clip(depth[crop], MIN_DEPTH, MAX_DEPTH), gate,
                                                                valid, references, exp.cfg)
            rows.append(dict(**details, method=method, **scores, changed_fraction=float(changed.mean()),
                covered_boundary_pixels=int((gate[valid] & boundary).sum()),
                update_mass_m=update_mass(raw, depth), texture_pairs=total_texture, texture_jumps=texture_jumps,
                narrow_pairs=n_pairs, retained_narrow_pairs=kept, covered_narrow_edges=covered_edges,
                covered_narrow_pairs=covered_pairs, depth_sha256=depth_digest(depth) if test else None))
        profiles.extend(geometry_rows(maps, truth, crop, valid, gates["multiscale"], ratio, details))
        audits.append(dict(**details, fine_ridges=int(diagnostics["fine"][0].sum()),
            coarse_sigma_1_ridges=int(diagnostics["coarse"][0][0].sum()),
            coarse_sigma_2_ridges=int(diagnostics["coarse"][1][0].sum()),
            stable_ridges=int((diagnostics["votes"] >= settings[1]).sum()), original_band_pixels=int(band.sum()),
            single_depth_anchors=diagnostics["single_count"], stable_depth_anchors=diagnostics["stable_count"],
            single_gate_pixels=int(gates["single_scale"].sum()), multiscale_gate_pixels=int(gates["multiscale"].sum()),
            matched_scale=diagnostics["scale"], target_update_mass_m=diagnostics["target"],
            budget_error_m=diagnostics["budget_gap"]))
        if test:
            np.save(saved_dir / f"{index:06d}.npy", maps["multiscale"], allow_pickle=False)
        if order % 100 == 0 or order == len(ids):
            print(f"{stage}: {order}/{len(ids)}", flush=True)
    return rows, profiles, audits


def publish_scores(output, stage, result):
    rows, profiles, audits = result
    methods, geometry = [], []
    fields = ("texture_pairs","texture_jumps","covered_boundary_pixels","boundary_pixels",
              "narrow_pairs","retained_narrow_pairs","covered_narrow_edges","covered_narrow_pairs")
    for method in METHODS:
        group = [row for row in rows if row["method"] == method]
        counts = {key: sum(row[key] for row in group) for key in fields}
        methods.append(dict(method=method, images=len(group), **{key: avg(group, key)
            for key in (*SCORES, "changed_fraction", "update_mass_m")}, **counts,
            texture_jump_rate=counts["texture_jumps"]/counts["texture_pairs"],
            boundary_coverage=counts["covered_boundary_pixels"]/counts["boundary_pixels"],
            narrow_retention=counts["retained_narrow_pairs"]/counts["narrow_pairs"] if counts["narrow_pairs"] else None,
            narrow_edge_coverage=counts["covered_narrow_edges"]/(2*counts["narrow_pairs"]) if counts["narrow_pairs"] else None,
            narrow_pair_coverage=counts["covered_narrow_pairs"]/counts["narrow_pairs"] if counts["narrow_pairs"] else None))
        for region in ("all", "same_region"):
            subset = [row for row in profiles if row["method"] == method and row["region"] == region]
            ref, found, common = (sum(row[key] for row in subset) for key in ("reference_edges","measurable_edges","common_edges"))
            geometry.append(dict(method=method, region=region, reference_edges=ref, measurable_edges=found,
                common_edges=common, measurable_fraction=found/ref if ref else None,
                midpoint_mae_px=sum(row["midpoint_error_sum_px"] for row in subset)/common if common else None,
                width_mae_px=sum(row["width_error_sum_px"] for row in subset)/common if common else None))
    for suffix, data in (("metrics", rows), ("profiles", profiles), ("audit", audits),
                         ("comparison", methods), ("profile_summary", geometry)):
        write_rows(output / f"{stage}_{suffix}.csv", data)
    return dict(methods=methods, geometry=geometry, gate_audit=dict(
        max_equal_budget_error_m=max(row["budget_error_m"] for row in audits),
        images_without_multiscale_updates=sum(row["multiscale_gate_pixels"] == 0 for row in audits)))


def verify(exp, rows, dataset_hash):
    verified = 0
    for row in rows:
        if row["method"] != "multiscale":
            continue
        index = row["index_zero_based"]
        _, truth = exp.dataset.get(index)
        depth = np.load(exp.output / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
        scores = all_scores(depth, truth, *crop_masks(truth, exp.depth_cfg))
        np.testing.assert_allclose([scores[key] for key in SCORES], [row[key] for key in SCORES], rtol=1e-10, atol=1e-12)
        if depth_digest(depth) != row["depth_sha256"]:
            raise ValueError(f"Wrong saved prediction at {index+1}")
        verified += 1
    if verified != len(exp.test):
        raise ValueError("Formal multiscale test is incomplete")
    write_json(exp.output / "verification.json", dict(status="passed", rescored_maps=verified,
        dataset_sha256=dataset_hash, frozen_settings_verified=True, gray_and_single_scale_reproduced_exactly=True,
        reference_texture_counts_reproduced=True, multiscale_gate_subset=True, outside_gate_exact=True,
        matched_update_mass_verified=True, saved_prediction_digests_verified=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "test"))
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    exp = MultiscaleExperiment(ROOT / args.config)
    try:
        exp.output.mkdir(parents=True, exist_ok=True)
        if args.stage == "pilot":
            write_json(exp.output / "synthetic_checks.json", synthetic_check(exp))
            ids = list(dict.fromkeys(exp.design["curated_indices_zero_based"] + exp.design["random_pilot_indices_zero_based"]))
            settings = exp.cfg["pilot_radius_px"], exp.cfg["pilot_required_scales"]
            result = evaluate(exp, ids, settings, "pilot")
            write_json(exp.output / "pilot_summary.json", publish_scores(exp.output, "pilot", result))
        elif args.stage == "development":
            if read_json(exp.output / "synthetic_checks.json")["status"] != "passed":
                raise ValueError("Run the synthetic checks and pilot first")
            reference, best, grid = choose(exp)
            write_rows(exp.output / "development_grid.csv", grid)
            result = evaluate(exp, exp.design["validation_indices_zero_based"], parameters(best), "validation")
            validation = publish_scores(exp.output, "validation", result)
            write_json(exp.output / "frozen_config.json", dict(config=exp.cfg, identity=exp.identity,
                selected=best, selection_reference=reference, validation=validation))
            print(f"Frozen radius/scales: {parameters(best)}", flush=True)
        else:
            frozen, digest = exp.frozen()
            dataset_hash = sha256(Path(exp.dataset.file.filename))
            if dataset_hash != read_json(exp.baseline / "manifest.json")["dataset_sha256"]:
                raise ValueError("NYU dataset differs from Part 2")
            result = evaluate(exp, exp.test, parameters(frozen["selected"]), "test")
            summary = publish_scores(exp.output, "test", result)
            verify(exp, result[0], dataset_hash)
            write_json(exp.output / "test_summary.json", dict(**summary, frozen_sha256=digest, selected=frozen["selected"]))
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

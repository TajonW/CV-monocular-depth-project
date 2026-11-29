"""Tune and verify Lab-guided metric-depth refinement on the official NYU splits."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import sha256, write_json
from .depth_sharpening import PROFILE_COORDINATES, cross_sections, profile_metrics, reference_profiles
from .edge_refinement import guided_filter, mix
from .lab_guidance import ColorGuidance, color_texture_pairs, rgb_to_lab
from .patch_depth_fusion import depth_digest
from .rgb_edge_agreement import depth_jumps, texture_opportunities
from .run_direction_c import ROOT, boundary_weights, crop_masks, grayscale, read_json, region_mean, relative_errors, write_rows
from .run_direction_c_displacement import avg, read_test_metrics
from .run_direction_c_rgb_agreement import Experiment, SCORES, all_scores

CONFIG = "configs/direction_c_lab.yaml"
METHODS = ("baseline", "local_rgb", "lab_l", "lab_color")
GEOMETRY_REGIONS = ("all", "chromatic")


class LabExperiment(Experiment):
    def __init__(self, config):
        super().__init__(config)
        paths = [Path(__file__), *(Path(__file__).with_name(name) for name in (
            "lab_guidance.py", "depth_sharpening.py", "patch_depth_fusion.py", "run_direction_c_displacement.py"))]
        paths.append(ROOT / "src/metric/engine.py")
        self.identity.update({p.relative_to(ROOT).as_posix(): sha256(p) for p in paths})

    def scalar(self, raw, intensity, weights):
        q = guided_filter(intensity, raw, self.filter["radius"], self.filter["epsilon"])
        return mix(raw, q, self.filter["alpha"], weights)

    def color(self, raw, statistics, weights, beta):
        q = statistics.filter(self.filter["epsilon"], beta)
        return mix(raw, q, self.filter["alpha"], weights)

    def postprocess(self, method, rgb, raw, beta):
        if method == "baseline":
            return raw
        weights = boundary_weights(raw, self.depth_cfg)
        if method == "local_rgb":
            return self.scalar(raw, grayscale(rgb), weights)
        lab = rgb_to_lab(rgb) / 100
        if method == "lab_l":
            return self.scalar(raw, lab[..., 0], weights)
        return self.color(raw, ColorGuidance(lab, raw, self.filter["radius"]), weights, beta)

    def prepare(self, index, test):
        rgb, truth = self.dataset.get(index)
        raw = self.depth(index, test)
        weights = boundary_weights(raw, self.depth_cfg)
        gray, lab = grayscale(rgb), rgb_to_lab(rgb)
        gray_guided = self.scalar(raw, gray, weights)
        if test:
            reference = np.load(self.rgb_run / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
            np.testing.assert_array_equal(gray_guided, reference)
        return rgb, truth, raw, weights, gray, lab, gray_guided

    def maps(self, prepared, beta):
        _, _, raw, weights, _, lab, gray_guided = prepared
        guide = lab / 100
        light = self.scalar(raw, guide[..., 0], weights)
        color = self.color(raw, ColorGuidance(guide, raw, self.filter["radius"]), weights, beta)
        for name, depth in zip(METHODS[1:], (gray_guided, light, color), strict=True):
            if not np.isfinite(depth).all():
                raise ValueError(f"Invalid depth after filtering: {name}")
            np.testing.assert_array_equal(depth[weights == 0], raw[weights == 0])
        return dict(zip(METHODS, (raw, gray_guided, light, color), strict=True))

    def frozen(self):
        path = self.output / "frozen_config.json"
        frozen = read_json(path)
        if frozen["identity"] != self.identity or frozen["config"] != self.cfg:
            raise ValueError("Lab experiment changed after the development freeze")
        return frozen, sha256(path)


def synthetic_check(exp):
    yy, xx = np.indices((64, 128), dtype=np.float32)
    lab = np.full((*xx.shape, 3), 55., np.float32)
    lab[xx < 64, 1:] = (35., 20.)
    lab[xx >= 64, 1:] = (-30., -30.)
    rgb = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    rgb = np.rint(255 * rgb).astype(np.uint8)
    lab_recovered = rgb_to_lab(rgb)
    left, right = lab_recovered[32, 55], lab_recovered[32, 70]
    assert abs(left[0]-right[0]) <= exp.cfg["max_edge_lightness_difference"]
    assert np.linalg.norm(left[1:]-right[1:]) >= exp.cfg["min_edge_chroma_difference"]
    raw = (2. + 2. / (1 + np.exp(np.clip(-(xx-63.5)/2., -60., 60.)))).astype(np.float32)
    guide = lab_recovered / 100
    eps, radius = exp.filter["epsilon"], exp.filter["radius"]
    statistics = ColorGuidance(guide, raw, radius)
    only_l = guided_filter(guide[..., 0], raw, radius, eps)
    zero = statistics.filter(eps, 0)
    np.testing.assert_allclose(zero, only_l, rtol=1e-6, atol=2e-6)
    # Confirm the cached-statistics solve matches a directly scaled guide.
    beta = .25
    scaled = guide.copy()
    scaled[..., 1:] *= beta
    direct = ColorGuidance(scaled, raw, radius).filter(eps, 1.)
    np.testing.assert_allclose(statistics.filter(eps, beta), direct, rtol=5e-6, atol=5e-6)
    l_depth = exp.postprocess("lab_l", rgb, raw, 1.)
    color = exp.postprocess("lab_color", rgb, raw, 1.)
    raw_jump, l_jump, color_jump = (float(d[32, 64] - d[32, 63]) for d in (raw, l_depth, color))
    if color_jump <= l_jump:
        raise ValueError("Expected chroma-guided improvement on the synthetic contrast edge")
    stripes = rgb.copy()
    stripes[:, ::4] = rgb[32, 70]
    flat = np.full_like(yy, 3.)
    flat_out = exp.postprocess("lab_color", stripes, flat, 1.)
    np.testing.assert_array_equal(flat_out, flat)
    weights = boundary_weights(raw, exp.depth_cfg)
    np.testing.assert_array_equal(color[weights == 0], raw[weights == 0])
    return dict(status="passed", delta_lightness=float(abs(left[0]-right[0])),
                delta_chroma=float(np.linalg.norm(left[1:]-right[1:])), raw_center_jump_m=raw_jump,
                lab_l_center_jump_m=l_jump, lab_color_center_jump_m=color_jump,
                zero_weight_max_error_m=float(np.max(np.abs(zero-only_l))),
                scaled_guide_max_error_m=float(np.max(np.abs(statistics.filter(eps, beta)-direct))),
                flat_stripes_unchanged=True, outside_band_exact=True)


def choose(exp):
    betas = exp.cfg["chroma_weights"]
    ids = exp.design["tuning_indices_zero_based"]
    values = np.full((len(betas)+1, len(ids), 2), np.nan)
    for pos, index in enumerate(ids):
        _, truth, raw, weights, _, lab, gray_guided = exp.prepare(index, False)
        statistics = ColorGuidance(lab / 100, raw, exp.filter["radius"])
        crop, valid, edge, gt = crop_masks(truth, exp.depth_cfg)
        for k, depth in enumerate([gray_guided] + [exp.color(raw, statistics, weights, b) for b in betas]):
            errors = relative_errors(depth, crop, valid, gt)
            values[k, pos] = (errors.mean(), region_mean(errors, edge))
        if (pos+1) % 100 == 0 or pos+1 == len(ids):
            print(f"Development grid: {pos+1}/{len(ids)}", flush=True)
    means = np.nanmean(values, axis=1)
    reference = dict(absrel=float(means[0, 0]), boundary_absrel=float(means[0, 1]))
    rows = []
    for beta, (full, boundary) in zip(betas, means[1:], strict=True):
        delta = float(full - means[0, 0])
        rows.append(dict(chroma_weight=beta, absrel=float(full), boundary_absrel=float(boundary),
                         delta_absrel_vs_gray=delta, delta_boundary_absrel_vs_gray=float(boundary-means[0, 1]),
                         within_budget=delta <= exp.cfg["max_absrel_increase_from_rgb"]))
    eligible = [row for row in rows if row["within_budget"]]
    if not eligible:
        raise ValueError("No Lab chroma weight meets the development AbsRel budget")
    best = min(eligible, key=lambda row: (row["boundary_absrel"], row["chroma_weight"]))
    for row in rows:
        row["selected"] = row is best
    return reference, best, rows


def edge_lab(lab, positions, offsets):
    y, x, nx, ny = positions
    if len(y) == 0:
        return np.empty((0, offsets.shape[1], 3), np.float32)
    map_y = np.float32(y[:, None] + ny[:, None]*offsets)
    map_x = np.float32(x[:, None] + nx[:, None]*offsets)
    return cv2.remap(lab, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def chromatic_geometry(lab, truth, valid, maps, cfg):
    ratio = cfg["depth_jump_ratio"]
    positions, gt_geometry = reference_profiles(truth, valid, ratio)
    centers = gt_geometry[:, :1]
    sides = edge_lab(lab, positions, centers + np.array([-4, -3, -2, 2, 3, 4]))
    change = np.abs(np.median(sides[:, 3:], axis=1) - np.median(sides[:, :3], axis=1))
    light, chroma = change[:, 0], np.hypot(change[:, 1], change[:, 2])
    chromatic = (light <= cfg["max_edge_lightness_difference"]) & (chroma >= cfg["min_edge_chroma_difference"])
    normal_range = centers + np.arange(-3, 4)
    target = cross_sections(np.where(valid, truth, np.nan), *positions, normal_range, 0)
    chromatic &= np.isfinite(target).all(axis=1)
    geometry, errors = {}, {}
    for name, depth in maps.items():
        d = np.clip(depth, MIN_DEPTH, MAX_DEPTH)
        geometry[name] = profile_metrics(cross_sections(d, *positions, PROFILE_COORDINATES, 0), ratio)
        sampled = cross_sections(d, *positions, normal_range, 0)
        errors[name] = np.mean(np.abs(sampled-target)/target, axis=1)
    return dict(positions=positions, truth_geometry=gt_geometry, geometry=geometry, errors=errors,
                chromatic=chromatic, light=light, chroma=chroma)


def profile_rows(diag, details):
    geometry, gt = diag["geometry"], diag["truth_geometry"]
    all_measurable = {name: np.isfinite(values[:, 0]) for name, values in geometry.items()}
    shared = np.logical_and.reduce(list(all_measurable.values()))
    output = []
    for region, mask in zip(GEOMETRY_REGIONS, (np.ones_like(shared), diag["chromatic"]), strict=True):
        subset = shared & mask
        for method, values in geometry.items():
            error = np.abs(values[subset] - gt[subset])
            output.append(dict(**details, method=method, region=region,
                reference_edges=int(mask.sum()), measurable_edges=int((all_measurable[method] & mask).sum()),
                common_edges=int(subset.sum()), midpoint_error_sum_px=float(error[:, 0].sum()),
                width_error_sum_px=float(error[:, 1].sum()), width_sum_px=float(values[subset, 1].sum()),
                truth_width_sum_px=float(gt[subset, 1].sum())))
    return output


def texture_diagnostics(lab, gray, truth, valid, raw, band, maps, cfg):
    baseline = np.clip(raw, MIN_DEPTH, MAX_DEPTH)
    mag = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1/8), cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1/8))
    ratio = cfg["depth_jump_ratio"]
    gray_pairs = texture_opportunities(truth, valid, mag, baseline, cfg["flat_truth_relative_range"], ratio, 75)
    chroma_pairs = color_texture_pairs(lab, truth, valid, baseline, band, cfg)
    per_method = {}
    for name, d in maps.items():
        jumps = depth_jumps(np.clip(d, MIN_DEPTH, MAX_DEPTH), ratio)
        per_method[name] = (tuple(p & j for p, j in zip(gray_pairs, jumps, strict=True)),
                            tuple(p & j for p, j in zip(chroma_pairs, jumps, strict=True)))
    color_only = tuple(c & ~l for c, l in zip(per_method["lab_color"][1], per_method["lab_l"][1], strict=True))
    return gray_pairs, chroma_pairs, per_method, color_only


def count(pairs):
    return sum(int(part.sum()) for part in pairs)


def evaluate(exp, ids, beta, stage):
    test = stage == "test"
    target = exp.output / "test_refined_depth"
    if test:
        target.mkdir(exist_ok=True)
        previous = read_test_metrics(exp.rgb_run / "test_metrics.csv")
    rows, profiles, examples = [], [], []
    for pos, index in enumerate(ids, 1):
        index = int(index)
        prepared = exp.prepare(index, test)
        _, truth, raw, weights, gray, lab, _ = prepared
        maps = exp.maps(prepared, beta)
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        cropped = {k: d[crop] for k, d in maps.items()}
        diag = chromatic_geometry(lab[crop], truth[crop], valid, cropped, exp.cfg)
        chromatic = diag["chromatic"]
        gray_pairs, color_pairs, jumps, color_only = texture_diagnostics(
            lab[crop], gray[crop], truth[crop], valid, raw[crop], weights[crop] > 0, cropped, exp.cfg)
        details = dict(index_zero_based=index, matlab_index=index+1)
        for name, depth in maps.items():
            scores = all_scores(depth, truth, crop, valid, boundary, gt)
            if test and name in METHODS[:2]:
                ref = previous[index, name]
                keys = (*SCORES, "valid_pixels", "boundary_pixels", "nonboundary_pixels")
                np.testing.assert_allclose([scores[k] for k in keys], [float(ref[k]) for k in keys], rtol=1e-10, atol=1e-12)
            rows.append(dict(**details, method=name, **scores,
                chromatic_absrel=region_mean(diag["errors"][name], chromatic), chromatic_profiles=int(chromatic.sum()),
                changed_fraction=float(np.mean(depth[crop][valid] != raw[crop][valid])),
                gray_texture_pairs=count(gray_pairs), gray_texture_jumps=count(jumps[name][0]),
                color_texture_pairs=count(color_pairs), color_texture_jumps=count(jumps[name][1]),
                lab_color_only_texture_jumps=count(color_only) if name == "lab_color" else 0,
                depth_sha256=depth_digest(depth) if test else None))
        profiles.extend(profile_rows(diag, details))
        color_gain = diag["errors"]["lab_l"] - diag["errors"]["lab_color"]
        if chromatic.any():
            best = int(np.argmax(np.where(chromatic, color_gain, -np.inf)))
            y, x, nx, ny = (float(a[best]) for a in diag["positions"])
            examples.append(dict(**details, chromatic_profiles=int(chromatic.sum()),
                strongest_profile_gain=float(color_gain[best]), profile_y=y+crop[0].start, profile_x=x+crop[1].start,
                nx=nx, ny=ny, delta_lightness=float(diag["light"][best]), delta_chroma=float(diag["chroma"][best])))
        if test:
            np.save(target / f"{index:06d}.npy", maps["lab_color"], allow_pickle=False)
        if pos % 100 == 0 or pos == len(ids):
            print(f"{stage}: {pos}/{len(ids)}", flush=True)
    return rows, profiles, examples


def publish_scores(output, stage, result):
    rows, profiles, examples = result
    summaries, geometry = [], []
    for name in METHODS:
        current = [r for r in rows if r["method"] == name]
        gray, color = (sum(r[k] for r in current) for k in ("gray_texture_jumps", "color_texture_jumps"))
        gray_total, color_total = (sum(r[k] for r in current) for k in ("gray_texture_pairs", "color_texture_pairs"))
        summaries.append(dict(method=name, images=len(current), **{k: avg(current, k) for k in SCORES},
            chromatic_absrel=avg(current, "chromatic_absrel"),
            chromatic_images=sum(r["chromatic_profiles"] > 0 for r in current),
            chromatic_profiles=sum(r["chromatic_profiles"] for r in current),
            gray_texture_pairs=gray_total, gray_texture_jumps=gray,
            color_texture_pairs=color_total, color_texture_jumps=color,
            color_texture_jump_rate=color/color_total if color_total else None,
            lab_color_only_texture_jumps=sum(r["lab_color_only_texture_jumps"] for r in current)))
        for region in GEOMETRY_REGIONS:
            subset = [r for r in profiles if r["method"] == name and r["region"] == region]
            ref, found, common = (sum(r[k] for r in subset) for k in ("reference_edges","measurable_edges","common_edges"))
            geometry.append(dict(method=name, region=region, reference_edges=ref, measurable_edges=found,
                coverage=found/ref if ref else None, common_edges=common,
                **{key: sum(r[k] for r in subset)/common if common else None for key, k in
                   (("midpoint_mae_px", "midpoint_error_sum_px"), ("width_mae_px", "width_error_sum_px"),
                    ("width_mean_px", "width_sum_px"), ("truth_width_mean_px", "truth_width_sum_px"))}))
    for suffix, out in (("metrics", rows), ("profiles", profiles), ("comparison", summaries),
                        ("profile_summary", geometry), ("example_candidates", examples)):
        if out:
            write_rows(output / f"{stage}_{suffix}.csv", out)
    return dict(methods=summaries, geometry=geometry)


def verify(exp, rows, dataset_hash):
    verified = 0
    for row in rows:
        if row["method"] != "lab_color":
            continue
        index = row["index_zero_based"]
        _, truth = exp.dataset.get(index)
        depth = np.load(exp.output / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
        scores = all_scores(depth, truth, *crop_masks(truth, exp.depth_cfg))
        np.testing.assert_allclose([scores[k] for k in SCORES], [row[k] for k in SCORES], rtol=1e-10, atol=1e-12)
        if depth_digest(depth) != row["depth_sha256"]:
            raise ValueError(f"Incorrect saved Lab prediction: {index}")
        verified += 1
    if verified != len(exp.test):
        raise ValueError("Official Lab test is incomplete")
    write_json(exp.output / "verification.json", dict(status="passed", rescored_maps=verified, dataset_sha256=dataset_hash,
        unchanged_outside_candidate_band=True, preserved_gray_reference_exactly=True, matched_original_metrics=True,
        saved_color_map_digests_verified=True, frozen_settings_verified=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "test"))
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    exp = LabExperiment(ROOT / args.config)
    try:
        exp.output.mkdir(parents=True, exist_ok=True)
        if args.stage == "pilot":
            write_json(exp.output / "synthetic_checks.json", synthetic_check(exp))
            ids = list(dict.fromkeys(exp.design["curated_indices_zero_based"] + exp.design["random_pilot_indices_zero_based"]))
            result = evaluate(exp, ids, exp.cfg["pilot_chroma_weight"], "pilot")
            write_json(exp.output / "pilot_summary.json", publish_scores(exp.output, "pilot", result))
        elif args.stage == "development":
            if read_json(exp.output / "synthetic_checks.json")["status"] != "passed":
                raise ValueError("Run the synthetic checks and pilot first")
            reference, selected, grid = choose(exp)
            write_rows(exp.output / "development_grid.csv", grid)
            result = evaluate(exp, exp.design["validation_indices_zero_based"], selected["chroma_weight"], "validation")
            validation = publish_scores(exp.output, "validation", result)
            write_json(exp.output / "frozen_config.json", dict(config=exp.cfg, identity=exp.identity,
                selected=selected, selection_reference=reference, validation=validation))
            print(f"Frozen Lab chroma weight: {selected['chroma_weight']}", flush=True)
        else:
            frozen, digest = exp.frozen()
            dataset_hash = sha256(Path(exp.dataset.file.filename))
            if dataset_hash != read_json(exp.baseline / "manifest.json")["dataset_sha256"]:
                raise ValueError("NYU dataset differs from Part 2")
            result = evaluate(exp, exp.test, frozen["selected"]["chroma_weight"], "test")
            summary = publish_scores(exp.output, "test", result)
            verify(exp, result[0], dataset_hash)
            write_json(exp.output / "test_summary.json", dict(**summary, frozen_sha256=digest, selected=frozen["selected"]))
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

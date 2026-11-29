"""Evaluate and freeze RGB-guided boundary displacement on the official NYU splits."""

import argparse
import csv
from pathlib import Path

import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import sha256, write_json
from .boundary_displacement import displacement_field, relocate
from .depth_sharpening import PROFILE_COORDINATES, cross_sections, profile_metrics, reference_profiles
from .edge_refinement import guided_filter, mix
from .patch_depth_fusion import depth_digest
from .rgb_edge_agreement import depth_jumps, texture_opportunities
from .run_direction_c import ROOT, boundary_weights, crop_masks, grayscale, read_json, region_mean, relative_errors, write_rows
from .run_direction_c_rgb_agreement import Experiment, SCORES, all_scores

CONFIG = "configs/direction_c_displacement.yaml"
METHODS = ("baseline", "local_rgb", "same_region_rgb", "displacement")
REGIONS = ("all", "same_region")
ANCHOR_COUNTS = ("depth_anchor_count", "matched_anchor_count", "coherent_anchor_count",
                 "eligible_anchor_count", "retained_anchor_count", "rejected_pixels")


class DisplacementExperiment(Experiment):
    def __init__(self, config):
        super().__init__(config)
        paths = [Path(__file__), *(Path(__file__).with_name(n) for n in (
            "boundary_displacement.py", "depth_sharpening.py", "patch_depth_fusion.py")),
            ROOT / "src/metric/engine.py"]
        self.identity.update({p.relative_to(ROOT).as_posix(): sha256(p) for p in paths})

    def matched_field(self, raw, gray, weights):
        return displacement_field(raw, gray, weights > 0, self.coordinates, self.cfg)

    def local_depth(self, raw, gray, weights):
        q = guided_filter(gray, raw, self.filter["radius"], self.filter["epsilon"])
        return mix(raw, q, self.filter["alpha"], weights)

    def postprocess(self, name, rgb, raw, strength):
        if name == "baseline":
            return raw
        gray, weights = grayscale(rgb), boundary_weights(raw, self.depth_cfg)
        if name == "local_rgb":
            return self.local_depth(raw, gray, weights)
        field = self.matched_field(raw, gray, weights)
        if name == "displacement":
            return relocate(raw, field, strength)
        return raw + field["taper"] * (self.local_depth(raw, gray, weights) - raw)

    def prepare(self, index, test):
        rgb, truth = self.dataset.get(index)
        raw = self.depth(index, test)
        gray, weights = grayscale(rgb), boundary_weights(raw, self.depth_cfg)
        local = self.local_depth(raw, gray, weights)
        field = self.matched_field(raw, gray, weights)
        if test:
            saved = np.load(self.rgb_run / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
            np.testing.assert_array_equal(local, saved)
        return rgb, truth, raw, local, field

    def maps(self, prepared, strength):
        _, _, raw, local, field = prepared
        taper = field["taper"]
        same_region = raw + taper * (local - raw)
        moved = relocate(raw, field, strength)
        gate = taper > 0
        for method in (same_region, moved):
            np.testing.assert_array_equal(method[~gate], raw[~gate])
        return dict(zip(METHODS, (raw, local, same_region, moved), strict=True))

    def frozen(self):
        path = self.output / "frozen_config.json"
        frozen = read_json(path)
        if frozen["identity"] != self.identity or frozen["config"] != self.cfg:
            raise ValueError("Source, configuration or reference data changed after the development freeze")
        return frozen, sha256(path)


def synthetic_check(cfg):
    y, x = np.indices((64, 96), dtype=np.float32)
    t = np.clip((x-38) / 4, 0, 1)
    raw = (2 * np.exp(np.log(2) * t*t * (3 - 2*t))).astype(np.float32)
    band = (x >= 30) & (x <= 52) & (y > 3) & (y < 60)

    def step(column, slope):
        return 1 / (1 + np.exp(np.clip(-slope*(x-column), -60, 60)))

    original = profile_metrics(raw[32:33, 32:49], 1.10)[0]
    cases = []
    for shift in (2, -2):
        gray = (.1 + .8 * step(40+shift, 3)).astype(np.float32)
        field = displacement_field(raw, gray, band, (y, x), cfg)
        for strength in cfg["strengths"]:
            out = relocate(raw, field, strength)
            np.testing.assert_array_equal(out[~band], raw[~band])
            captured = profile_metrics(out[32:33, 32:49], 1.10)[0]
            delta = captured - original
            np.testing.assert_allclose(delta[0], shift * strength, atol=.08)
            # Half-pixel linear interpolation slightly broadens a sampled step.
            if float(shift * strength).is_integer():
                np.testing.assert_allclose(delta[1], 0, atol=1e-5)
            cases.append(dict(target_shift_px=shift, strength=strength,
                              measured_shift_px=float(delta[0]), width_change_px=float(delta[1])))
    repeated = (.1 + .2 * step(38, 6) + .2 * step(42, 6)).astype(np.float32)
    narrow = (x >= 38) & (x <= 42)
    for guide, support in ((np.full_like(raw, .5), band), (repeated, band),
                           ((.1 + .8 * step(42, 3)).astype(np.float32), narrow)):
        field = displacement_field(raw, guide, support, (y, x), cfg)
        np.testing.assert_array_equal(relocate(raw, field, 1.), raw)
    return dict(status="passed", translated_steps=cases, constant_image_fallback=True,
                competing_edges_fallback=True, narrow_band_fallback=True, outside_band_exact=True)


def select(exp):
    strengths = exp.cfg["strengths"]
    ids = exp.design["tuning_indices_zero_based"]
    values = np.full((len(strengths) + 1, len(ids), 2), np.nan)
    for pos, index in enumerate(ids):
        _, truth, raw, local, field = exp.prepare(index, False)
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        for arm, depth in enumerate([local] + [relocate(raw, field, s) for s in strengths]):
            errors = relative_errors(depth, crop, valid, gt)
            values[arm, pos] = (errors.mean(), region_mean(errors, boundary))
        if (pos + 1) % 100 == 0 or pos + 1 == len(ids):
            print(f"Development grid: {pos+1}/{len(ids)}", flush=True)
    means = np.nanmean(values, axis=1)
    ref = dict(absrel=float(means[0, 0]), boundary_absrel=float(means[0, 1]))
    grid = []
    for strength, (absrel, edge) in zip(strengths, means[1:], strict=True):
        delta = float(absrel - ref["absrel"])
        grid.append(dict(strength=strength, absrel=float(absrel), boundary_absrel=float(edge),
                         delta_absrel_vs_rgb=delta, delta_boundary_vs_rgb=float(edge - ref["boundary_absrel"]),
                         within_budget=delta <= exp.cfg["max_absrel_increase_from_rgb"]))
    permitted = [row for row in grid if row["within_budget"]]
    if not permitted:
        raise ValueError("All displacement strengths exceeded the predeclared development AbsRel budget")
    best = min(permitted, key=lambda row: (row["boundary_absrel"], row["absrel"], row["strength"]))
    for row in grid:
        row["selected"] = row is best
    return ref, best, grid


def geometry_rows(maps, truth, crop, valid, gate, ratio, details):
    positions, reference = reference_profiles(truth[crop], valid, ratio)
    y, x, nx, ny = positions
    gr = gate[crop]
    rr = np.clip(np.rint(y + ny * reference[:, 0]).astype(np.intp), 0, gr.shape[0]-1)
    cc = np.clip(np.rint(x + nx * reference[:, 0]).astype(np.intp), 0, gr.shape[1]-1)
    inside = gr[rr, cc]
    geometry = {method: profile_metrics(cross_sections(np.clip(depth[crop], MIN_DEPTH, MAX_DEPTH),
                                                       *positions, PROFILE_COORDINATES, 0), ratio)
                for method, depth in maps.items()}
    measurable = {method: np.isfinite(values[:, 0]) for method, values in geometry.items()}
    shared = np.logical_and.reduce(list(measurable.values()))
    rows = []
    for region, area in zip(REGIONS, (np.ones_like(inside), inside), strict=True):
        common = shared & area
        for method, values in geometry.items():
            error = np.abs(values[common] - reference[common])
            rows.append(dict(**details, region=region, method=method, reference_edges=int(area.sum()),
                measurable_edges=int((measurable[method] & area).sum()), common_edges=int(common.sum()),
                midpoint_error_sum_px=float(error[:, 0].sum()), width_error_sum_px=float(error[:, 1].sum()),
                width_sum_px=float(values[common, 1].sum()), gt_width_sum_px=float(reference[common, 1].sum())))
    return rows


def read_test_metrics(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return {(int(row["index_zero_based"]), row["method"]): row for row in csv.DictReader(stream)}


def evaluate(exp, ids, strength, stage):
    test = stage == "test"
    target = exp.output / "test_refined_depth"
    if test:
        target.mkdir(exist_ok=True)
        previous = read_test_metrics(exp.rgb_run / "test_metrics.csv")
    rows, geometry, support_rows = [], [], []
    for pos, index in enumerate(ids, 1):
        index = int(index)
        prepared = exp.prepare(index, test)
        _, truth, raw, _, field = prepared
        maps = exp.maps(prepared, strength)
        gate = field["taper"] > 0
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        support = gate[crop][valid]
        common = boundary & support
        ratio = exp.cfg["depth_jump_ratio"]
        pairs = texture_opportunities(truth[crop], valid, field["gray_magnitude"][crop],
                                      np.clip(raw[crop], MIN_DEPTH, MAX_DEPTH), exp.cfg["flat_truth_relative_range"],
                                      ratio, exp.cfg["rgb_gradient_percentile"])
        mask = gate[crop]
        touched = (pairs[0] & (mask[:, :-1] | mask[:, 1:]), pairs[1] & (mask[:-1] | mask[1:]))
        details = dict(index_zero_based=index, matlab_index=index+1)
        length = np.hypot(field["ux"][gate], field["uy"][gate]) * strength
        support_rows.append(dict(**details, valid_pixels=int(valid.sum()), gate_pixels=int(support.sum()),
            truth_boundary_pixels=int(boundary.sum()), covered_boundary_pixels=int(common.sum()),
            max_shift_px=float(length.max()) if length.size else 0., mean_shift_px=float(length.mean()) if length.size else None,
            **{name: field[name] for name in ANCHOR_COUNTS}))
        for method, depth in maps.items():
            scores = all_scores(depth, truth, crop, valid, boundary, gt)
            if test and method in METHODS[:2]:
                reference = previous[index, method]
                keys = (*SCORES, "valid_pixels", "boundary_pixels", "nonboundary_pixels")
                np.testing.assert_allclose([scores[k] for k in keys], [float(reference[k]) for k in keys],
                                           rtol=1e-10, atol=1e-12)
            jumps = depth_jumps(np.clip(depth[crop], MIN_DEPTH, MAX_DEPTH), ratio)
            rows.append(dict(**details, method=method, **scores,
                common_boundary_pixels=int(common.sum()),
                common_boundary_absrel=region_mean(relative_errors(depth, crop, valid, gt), common),
                changed_fraction=float((depth[crop][valid] != raw[crop][valid]).mean()),
                texture_pairs=sum(int(p.sum()) for p in pairs),
                texture_jumps=sum(int((p & j).sum()) for p, j in zip(pairs, jumps, strict=True)),
                common_texture_pairs=sum(int(p.sum()) for p in touched),
                common_texture_jumps=sum(int((p & j).sum()) for p, j in zip(touched, jumps, strict=True)),
                depth_sha256=depth_digest(depth) if test else None))
        geometry.extend(geometry_rows(maps, truth, crop, valid, gate, ratio, details))
        if test:
            np.save(target / f"{index:06d}.npy", maps["displacement"], allow_pickle=False)
        if pos % 100 == 0 or pos == len(ids):
            print(f"{stage}: {pos}/{len(ids)}", flush=True)
    return rows, geometry, support_rows


def avg(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return float(np.mean(values)) if values else None


def pairwise(rows):
    moved = [r for r in rows if r["method"] == "displacement"]
    output = {}
    for method in METHODS[:-1]:
        reference = [r for r in rows if r["method"] == method]
        output[method] = {}
        for score in ("boundary_absrel", "common_boundary_absrel"):
            delta = np.array([a[score] - b[score] for a, b in zip(moved, reference, strict=True)
                              if a[score] is not None and b[score] is not None])
            output[method][score] = dict(images=len(delta), delta=float(delta.mean()) if delta.size else None,
                improved=int((delta < 0).sum()), tied=int((delta == 0).sum()), worsened=int((delta > 0).sum()))
    return output


def publish_scores(output, stage, results):
    rows, profiles, support = results
    methods, transitions = [], []
    for method in METHODS:
        select_rows = [row for row in rows if row["method"] == method]
        methods.append(dict(method=method, images=len(select_rows),
            **{key: avg(select_rows, key) for key in (*SCORES, "common_boundary_absrel", "changed_fraction")},
            **{key: sum(row[key] for row in select_rows)
               for key in ("texture_pairs", "texture_jumps", "common_texture_pairs", "common_texture_jumps")}))
        for region in REGIONS:
            traces = [row for row in profiles if row["method"] == method and row["region"] == region]
            ref, found, common = (sum(row[k] for row in traces) for k in ("reference_edges","measurable_edges","common_edges"))
            transitions.append(dict(method=method, region=region, reference_edges=ref, measurable_edges=found,
                coverage=found/ref if ref else None, common_edges=common,
                **{key: sum(row[k] for row in traces)/common if common else None for key, k in
                   (("midpoint_mae_px", "midpoint_error_sum_px"), ("width_mae_px", "width_error_sum_px"),
                    ("width_mean_px", "width_sum_px"), ("gt_width_mean_px", "gt_width_sum_px"))}))
    counts = dict(images=len(support), fallback_images=sum(row["gate_pixels"] == 0 for row in support),
                  common_boundary_images=sum(row["covered_boundary_pixels"] > 0 for row in support),
                  max_effective_shift_px=max(row["max_shift_px"] for row in support))
    for name in (*ANCHOR_COUNTS, "valid_pixels", "gate_pixels", "truth_boundary_pixels", "covered_boundary_pixels"):
        counts[name] = sum(r[name] for r in support)
    counts["boundary_coverage"] = counts["covered_boundary_pixels"] / counts["truth_boundary_pixels"]
    for key, data in (("metrics", rows), ("profiles", profiles), ("coverage", support),
                      ("comparison", methods), ("profile_summary", transitions)):
        write_rows(output / f"{stage}_{key}.csv", data)
    return dict(methods=methods, geometry=transitions, support=counts, paired=pairwise(rows))


def verify(exp, rows, dataset_hash):
    verified = 0
    for row in rows:
        if row["method"] != "displacement":
            continue
        index = row["index_zero_based"]
        _, truth = exp.dataset.get(index)
        depth = np.load(exp.output / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
        scored = all_scores(depth, truth, *crop_masks(truth, exp.depth_cfg))
        np.testing.assert_allclose([scored[k] for k in SCORES], [row[k] for k in SCORES], rtol=1e-10, atol=1e-12)
        if row["depth_sha256"] != depth_digest(depth):
            raise ValueError(f"Saved prediction changed at {index}")
        verified += 1
    if verified != len(exp.test):
        raise ValueError("Formal test is incomplete")
    write_json(exp.output / "verification.json", dict(status="passed", rescored_maps=verified, dataset_sha256=dataset_hash,
        unchanged_outside_shared_mask=True, saved_displacement_output_digest_verified=True,
        local_rgb_matches_exactly=True, baseline_test_metrics_match=True, frozen_settings_verified=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "test"))
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    exp = DisplacementExperiment(ROOT / args.config)
    try:
        exp.output.mkdir(parents=True, exist_ok=True)
        if args.stage == "pilot":
            write_json(exp.output / "synthetic_checks.json", synthetic_check(exp.cfg))
            ids = list(dict.fromkeys(exp.design["curated_indices_zero_based"] + exp.design["random_pilot_indices_zero_based"]))
            result = evaluate(exp, ids, exp.cfg["pilot_strength"], "pilot")
            write_json(exp.output / "pilot_summary.json", publish_scores(exp.output, "pilot", result))
        elif args.stage == "development":
            if read_json(exp.output / "synthetic_checks.json")["status"] != "passed":
                raise ValueError("Check the synthetic displacement tests first")
            reference, best, grid = select(exp)
            write_rows(exp.output / "development_grid.csv", grid)
            result = evaluate(exp, exp.design["validation_indices_zero_based"], best["strength"], "validation")
            validation = publish_scores(exp.output, "validation", result)
            write_json(exp.output / "frozen_config.json", dict(config=exp.cfg, identity=exp.identity,
                selected=best, selection_reference=reference, validation=validation))
            print(f"Frozen displacement strength: {best['strength']:.0%}", flush=True)
        else:
            frozen, digest = exp.frozen()
            dataset_hash = sha256(Path(exp.dataset.file.filename))
            if dataset_hash != read_json(exp.baseline / "manifest.json")["dataset_sha256"]:
                raise ValueError("NYU dataset differs from Part 2")
            result = evaluate(exp, exp.test, frozen["selected"]["strength"], "test")
            summary = publish_scores(exp.output, "test", result)
            verify(exp, result[0], dataset_hash)
            write_json(exp.output / "test_summary.json", dict(**summary, frozen_sha256=digest, selected=frozen["selected"]))
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

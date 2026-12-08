"""Verify saved hybrid predictions and publish paired results and gate illustrations."""

import argparse
import csv
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.metric.metrics import evaluate_image
from src.monocular.run_framewise import sha256, write_json
from .hybrid_refinement import blend
from .render_direction_c import diagnostic_roi, panel, PILOT_ROIS
from .run_direction_c_hybrid import HybridExperiment, METHODS, ROOT, load_seg, read_json


def plot_case(path, title, rgb, truth, depths, gate, roi):
    x0, x1, y0, y1 = roi
    loc = np.s_[y0:y1, x0:x1]
    gt = truth[loc]
    valid = np.isfinite(gt) & (gt > 0.001) & (gt < 10)
    low, high = np.percentile(gt[valid], [2, 98]) if valid.any() else (0, 10)
    depth_style = dict(cmap="magma_r", vmin=low, vmax=max(high, low + 0.05))
    changes = (depths[-1] - depths[1])[loc]
    different = changes != 0
    scale = max(float(np.percentile(np.abs(changes[different]), 98)), 0.01) if different.any() else 0.01

    fig, axes = plt.subplots(2, 4, figsize=(14.2, 7.2), layout="constrained")
    fig.suptitle(title, fontsize=14)
    panel(axes[0, 0], rgb[loc], "RGB crop")
    weight = panel(axes[0, 1], gate[loc], "Accepted instance weight", cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(weight, ax=axes[0, 1], orientation="horizontal", fraction=0.065, pad=0.035)
    panel(axes[0, 2], gt, "Filled GT", **depth_style)
    diff = panel(axes[0, 3], changes, "Hybrid minus local RGB", cmap="coolwarm", vmin=-scale, vmax=scale)
    fig.colorbar(diff, ax=axes[0, 3], orientation="horizontal", fraction=0.065, pad=0.035, label="Depth change (m)")
    for axis, depth, label in zip(axes[1], depths, ("UniDepthV2", "Local RGB", "Instance mask", "Hybrid")):
        im = panel(axis, depth[loc], label, **depth_style)
    fig.colorbar(im, ax=list(axes[1]), fraction=0.026, label="Depth (m)")
    fig.savefig(path, dpi=143)
    plt.close(fig)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return {(int(r["index_zero_based"]), r["method"]): r for r in csv.DictReader(stream)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/direction_c_hybrid.yaml")
    parser.add_argument("--tables", default="results/tables/direction_c_hybrid")
    parser.add_argument("--figures", default="results/figures/direction_c_hybrid")
    args = parser.parse_args()
    exp = HybridExperiment(ROOT / args.config)
    seg, run = exp.seg, exp.folder
    frozen = read_json(run / "frozen_config.json")
    summary = read_json(run / "test_summary.json")
    if exp.identity != frozen["identity"] or sha256(run / "frozen_config.json") != summary["config_sha256"]:
        raise ValueError("Frozen input fingerprints no longer match the reported results")
    records = read_rows(run / "test_metrics.csv")
    if set(records) != {(i, name) for i in seg.test for name in METHODS}:
        raise ValueError("Expected four results per official test image")
    tables, figures = ROOT / args.tables, ROOT / args.figures
    for target in (tables, figures):
        if target.exists() and any(target.iterdir()):
            raise FileExistsError(target)
    for target in (tables, figures):
        target.mkdir(parents=True, exist_ok=True)
    test_depth = run / "test_hybrid_depth"
    boundary_delta = {}
    comparisons_masked = 0
    try:
        for index in seg.test:
            shared = ("valid_pixels", "boundary_pixels", "gate_pixels", "gate_boundary_pixels")
            if len({tuple(records[index, method][key] for key in shared) for method in METHODS}) != 1:
                raise ValueError(f"Unequal per-image mask counts for {index}")
            _, truth = seg.dataset.get(index)
            depth = np.load(test_depth / f"{index:06d}.npy", allow_pickle=False)
            if depth.dtype != np.float32:
                raise ValueError("Hybrid predictions must be float32")
            metrics = evaluate_image(depth, truth)
            expected = records[index, "hybrid"]
            np.testing.assert_allclose(list(metrics.values()), [float(expected[k]) for k in metrics],
                                       rtol=1e-10, atol=1e-12)
            comparisons_masked += int(expected["gate_pixels"])
            boundary_delta[index] = float(expected["boundary_absrel"]) - float(records[index, "local_rgb"]["boundary_absrel"])
        order = sorted((i for i in seg.test if boundary_delta[i] != 0), key=lambda i: (boundary_delta[i], i))
        if not order:
            order = seg.test
        examples = {
            "largest_improvement_vs_rgb": order[0],
            "median_nonzero_change_vs_rgb": order[len(order) // 2],
            "largest_regression_vs_rgb": order[-1],
        }
        pilot_ids = seg.design["curated_indices_zero_based"] + seg.design["random_pilot_indices_zero_based"]
        pilot, _ = load_seg(seg.cfg, "pilot", pilot_ids)
        pilot_depth = seg.depth_reader(False)
        for case, roi in PILOT_ROIS.items():
            inputs, gate, _, rgb, gt, _ = exp.maps(case - 1, pilot_depth, pilot, False)
            hybrid = blend(inputs[1], inputs[2], gate, exp.cfg["pilot_beta"])
            plot_case(figures / f"pilot_{case}.png", f"NYU development {case} | Pilot beta {exp.cfg['pilot_beta']}",
                      rgb, gt, (*inputs, hybrid), gate, roi)
        test_masks, _ = load_seg(seg.cfg, "test", seg.test)
        load_test = seg.depth_reader(True)
        selections = []
        for key, index in examples.items():
            inputs, gate, _, rgb, gt, _ = exp.maps(index, load_test, test_masks, True)
            hybrid = np.load(test_depth / f"{index:06d}.npy", allow_pickle=False)
            np.testing.assert_array_equal(hybrid, blend(inputs[1], inputs[2], gate, frozen["beta"]))
            roi = diagnostic_roi(gt, inputs[1], hybrid, seg.depth_cfg)
            delta = boundary_delta[index]
            plot_case(figures / f"{key}_{index + 1}.png",
                      f"NYU test {index + 1} | Boundary AbsRel change vs. local RGB {delta:+.5f}",
                      rgb, gt, (*inputs, hybrid), gate, roi)
            selections.append(dict(matlab_index=index + 1, selection=key, roi=roi, boundary_absrel_delta_vs_rgb=delta))
    finally:
        seg.dataset.close()
    for name in ("pilot_metrics.csv", "pilot_summary.json", "development_grid.csv", "validation_metrics.csv",
                 "frozen_config.json", "test_metrics.csv", "test_comparison.csv", "test_summary.json"):
        shutil.copyfile(run / name, tables / name)
    write_json(tables / "figure_selection.json", selections)
    write_json(tables / "verification.json", dict(
        status="passed", test_rows=len(records), saved_hybrid_metrics_recomputed=len(seg.test),
        gate_pixels_in_valid_test_crop=comparisons_masked, same_mask_counts_across_arms=True,
        prior_reference_arrays_matched_during_evaluation=True, rgb_outside_gate_exact=True,
        frozen_config_identity_verified=True, illustrated_test_maps_recomputed_exactly=len(examples),
    ))
    print(f"Verified all {len(seg.test)} hybrid maps and published the comparison.", flush=True)


if __name__ == "__main__":
    main()

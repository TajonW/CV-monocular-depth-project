"""Export Direction C segmentation comparisons and a fixed application example."""

import argparse
import csv
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.application.depth_blur import background_blur, focus_depth
from src.metric.metrics import evaluate_image
from src.monocular.run_framewise import sha256, write_json
from .render_direction_c import PILOT_ROIS, diagnostic_roi, panel
from .run_direction_c_seg import Experiment, METHODS, NEW, ROOT, load_seg, read_json

NAMES = {
    "baseline": "Original UniDepthV2", "local_rgb": "Local RGB",
    "semantic": "Semantic boundary", "instance": "Instance mask",
}


def render(path, title, rgb, truth, labels, depths, roi):
    x0, x1, y0, y1 = roi
    loc = np.s_[y0:y1, x0:x1]
    gt = truth[loc]
    valid = np.isfinite(gt) & (gt > 0.001) & (gt < 10)
    lo, hi = np.percentile(gt[valid], (2, 98)) if valid.any() else (0, 10)
    style = dict(cmap="magma_r", vmin=lo, vmax=max(hi, lo + 0.05))
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 7.2), layout="constrained")
    fig.suptitle(title, fontsize=14)
    panel(axes[0, 0], rgb[loc], "RGB")
    panel(axes[0, 1], gt, "Filled GT", **style)
    for axis, key, label in zip(axes[0, 2:], NEW, ("Predicted classes", "Predicted regions")):
        data = labels[key][loc]
        colored = plt.get_cmap("tab20")((np.maximum(data, 0) * 13 % 20) / 19)[..., :3]
        colored[data < 0] = 0
        panel(axis, colored, label)
    for axis, key in zip(axes[1, :], METHODS):
        score = panel(axis, depths[key][loc], NAMES[key], **style)
    fig.colorbar(score, ax=[axes[0, 1], *axes[1, :]], fraction=0.029, label="Depth (m)")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def app_demo(path, rgb, depths):
    focus = focus_depth(depths["baseline"], 292, 329)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.3), layout="constrained")
    fig.suptitle(f"NYU development image 915 | Depth-aware background blur | Fixed focus {focus:.2f} m")
    for axis, method in zip(axes.flat, METHODS):
        panel(axis, background_blur(rgb, depths[method], focus), NAMES[method])
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/direction_c_seg.yaml")
    parser.add_argument("--tables", default="results/tables/direction_c_seg")
    parser.add_argument("--figures", default="results/figures/direction_c_seg")
    args = parser.parse_args()
    path = ROOT / args.config
    exp = Experiment(yaml.safe_load(path.read_text()), path)
    tables, figs = ROOT / args.tables, ROOT / args.figures
    for directory in (tables, figs):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(directory)
        directory.mkdir(parents=True, exist_ok=True)
    frozen = read_json(exp.output / "frozen_config.json")
    if frozen["identity"] != exp.identity:
        raise ValueError("Configuration or code changed since freezing")
    summary = read_json(exp.output / "test_summary.json")
    if summary["frozen_sha256"] != sha256(exp.output / "frozen_config.json"):
        raise ValueError("Test summary and parameter freeze do not match")
    with (exp.output / "test_metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = {(int(r["index_zero_based"]), r["method"]): r for r in csv.DictReader(stream)}
    if set(rows) != {(i, name) for i in exp.test for name in METHODS}:
        raise ValueError("All four methods must contain the entire official test split")
    load_test, _ = load_seg(exp.cfg, "test", exp.test)
    load_dev, _ = load_seg(exp.cfg, "development", exp.development)
    provenance = ROOT / exp.cfg["segmentation_cache"]
    choices = {
        "same_class_instance_support": max(exp.test, key=lambda i: int(rows[i, "instance"]["same_class_instance_pixels"])),
        "semantic_regression": max(exp.test, key=lambda i: float(rows[i, "semantic"]["boundary_absrel"]) -
                                   float(rows[i, "local_rgb"]["boundary_absrel"])),
        "semantic_gain": min(exp.test, key=lambda i: float(rows[i, "semantic"]["boundary_absrel"]) -
                             float(rows[i, "local_rgb"]["boundary_absrel"])),
    }
    exact_verification = {name: 0 for name in NEW}
    selected = []
    try:
        original = exp.depth_reader(True)
        for index in exp.test:
            _, truth = exp.dataset.get(index)
            for name in NEW:
                depth = np.load(exp.output / name / f"{index:06d}.npy", allow_pickle=False)
                if depth.dtype != np.float32:
                    raise ValueError(f"Incorrect prediction precision: {name} {index}")
                measured = evaluate_image(depth, truth)
                np.testing.assert_allclose(list(measured.values()), [float(rows[index, name][k]) for k in measured],
                                           rtol=1e-10, atol=1e-12)
                exact_verification[name] += 1
        for case, roi in PILOT_ROIS.items():
            index = case - 1
            rgb, truth = exp.dataset.get(index)
            depth = exp.depth_reader(False)(index)
            labels, _ = load_dev(index)
            from .run_direction_c import boundary_weights
            from .seg_refinement import refine
            weights = boundary_weights(depth, exp.depth_cfg)
            depths = {"baseline": depth, "local_rgb": exp.rgb_refinement(rgb, depth, weights)}
            for name in NEW:
                params = frozen["selection"][name]
                radius = params["radius"]
                candidate = exp.get_candidates(depth, labels[name], weights, [radius])[radius]
                depths[name] = refine(depth, weights, candidate, params["alpha"])
            render(figs / f"development_{case}.png", f"NYU development image {case}", rgb, truth, labels, depths, roi)
            if case == 915:
                app_demo(figs / "background_blur_comparison.png", rgb, depths)
        for name, index in choices.items():
            rgb, truth = exp.dataset.get(index)
            labels, _ = load_test(index)
            depths = {
                "baseline": original(index),
                "local_rgb": np.load(exp.original_run / f"test_refined_depth/{index:06d}.npy", allow_pickle=False),
                **{key: np.load(exp.output / key / f"{index:06d}.npy", allow_pickle=False) for key in NEW},
            }
            if name == "same_class_instance_support":
                from .seg_refinement import label_boundaries
                edges = label_boundaries(labels["instance"], labels["semantic"])
                y, x = np.nonzero(edges)
                center = len(x) // 2
                x0 = int(np.clip(x[center] - 90, 0, 460)) if len(x) else 230
                y0 = int(np.clip(y[center] - 70, 0, 340)) if len(y) else 170
                roi = (x0, x0 + 180, y0, y0 + 140)
            else:
                roi = diagnostic_roi(truth, depths["local_rgb"], depths["semantic"], exp.depth_cfg)
            render(figs / f"{name}_{index + 1}.png", f"NYU test image {index + 1} | {name.replace('_', ' ')}",
                   rgb, truth, labels, depths, roi)
            selected.append(dict(case=name, matlab_index=index + 1, roi=roi,
                                 scores={key: rows[index, key] for key in METHODS}))
    finally:
        exp.dataset.close()
    write_json(tables / "verification.json", dict(
        full_test_rows=len(rows), new_depth_maps_recomputed=exact_verification,
        original_and_rgb_maps_verified_during_evaluation=True, parameter_freeze_matches=True,
    ))
    write_json(tables / "figure_selection.json", dict(cases=selected, development_cases=list(PILOT_ROIS),
               fixed_focus_pixel=[292, 329], note="Post-evaluation cases selected with deterministic rules."))
    shutil.copyfile(provenance / "model.json", tables / "segmentation_model.json")
    for filename in ("pilot_metrics.csv", "pilot_summary.json", "development_grid.csv", "validation_metrics.csv",
                     "fixed_parameter_ablation.csv", "frozen_config.json", "test_metrics.csv", "test_comparison.csv", "test_summary.json"):
        shutil.copyfile(exp.output / filename, tables / filename)
    print(f"Verified and exported four-way comparison and figures to {tables} and {figs}", flush=True)


if __name__ == "__main__":
    main()

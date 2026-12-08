"""Publish Direction C statistics, predetermined diagnostics and a fixed blur example."""

import argparse
import csv
from pathlib import Path
import shutil

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.application.depth_blur import background_blur, focus_depth
from src.metric.data import NYU
from src.monocular.run_framewise import write_json
from .run_direction_c import ROOT, boundary_weights, compare, crop_masks, read_json

PILOT_ROIS = {915: (186, 422, 150, 440), 830: (138, 435, 315, 464)}


def panel(axis, image, title, **kwargs):
    result = axis.imshow(image, interpolation="nearest", **kwargs)
    axis.set_title(title, fontsize=11)
    axis.axis("off")
    return result


def save_case(path, rgb, truth, preds, weights, roi, title):
    x0, x1, y0, y1 = roi
    region = np.s_[y0:y1, x0:x1]
    gt = truth[region]
    valid = np.isfinite(gt) & (gt > 0.001) & (gt < 10.0)
    limits = np.percentile(gt[valid], (2, 98)) if valid.any() else (0, 10)
    lo, hi = float(limits[0]), max(float(limits[1]), float(limits[0]) + 0.05)
    baseline = preds["baseline"][region]
    refined = preds["local_rgb"][region]
    error_before = np.where(valid, np.abs(np.clip(baseline, 0.001, 10) - gt), np.nan)
    error_after = np.where(valid, np.abs(np.clip(refined, 0.001, 10) - gt), np.nan)
    error_hi = max(float(np.nanpercentile(np.stack((error_before, error_after)), 98)), 0.05) if valid.any() else 1
    fig, axes = plt.subplots(2, 4, figsize=(13.3, 6.9), layout="constrained")
    fig.suptitle(title, fontsize=14)
    panel(axes[0, 0], rgb[region], "RGB crop")
    depth_style = dict(cmap="magma_r", vmin=lo, vmax=hi)
    depth_map = panel(axes[0, 1], gt, "Filled GT", **depth_style)
    panel(axes[0, 2], baseline, "Original UniDepthV2", **depth_style)
    panel(axes[0, 3], refined, "Local RGB refinement", **depth_style)
    fig.colorbar(depth_map, ax=axes[0, 1:], label="Depth (m)", fraction=0.034)
    mask = panel(axes[1, 0], weights[region], "Refinement weight", cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(mask, ax=axes[1, 0], fraction=0.07)
    error_style = dict(cmap="inferno", vmin=0, vmax=error_hi)
    error_map = panel(axes[1, 1], error_before, "Original absolute error", **error_style)
    panel(axes[1, 2], error_after, "Refined absolute error", **error_style)
    fig.colorbar(error_map, ax=axes[1, 1:3], label="Error (m)", fraction=0.035)
    change = refined - baseline
    mag = max(float(np.percentile(np.abs(change), 99)), 0.01)
    changes = panel(axes[1, 3], change, "Refined minus original", cmap="coolwarm", vmin=-mag, vmax=mag)
    fig.colorbar(changes, ax=axes[1, 3], label="Change (m)", fraction=0.07)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def diagnostic_roi(truth, original, refined, settings):
    crop, valid, boundary, gt = crop_masks(truth, settings)
    error_before = np.abs(np.clip(original[crop][valid], 0.001, 10) - gt) / gt
    error_after = np.abs(np.clip(refined[crop][valid], 0.001, 10) - gt) / gt
    variation = np.zeros(valid.shape, dtype=np.float32)
    variation[valid] = np.where(boundary, np.abs(error_after - error_before), 0)
    score = cv2.boxFilter(variation, -1, (61, 61), normalize=False)
    y, x = np.unravel_index(score.argmax(), score.shape)
    y, x = y + crop[0].start, x + crop[1].start
    return (int(np.clip(x - 90, 0, 460)), int(np.clip(x - 90, 0, 460)) + 180,
            int(np.clip(y - 70, 0, 340)), int(np.clip(y - 70, 0, 340)) + 140)


def save_profile(path, rgb, truth, preds):
    y, start, end = 326, 205, 418
    fig, (photo, axis) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    panel(photo, rgb, "NYU development image 915")
    photo.plot((start, end - 1), (y, y), color="#00f0ff", linewidth=2)
    x = np.arange(start, end)
    axis.plot(x, truth[y, start:end], color="black", label="Filled GT")
    for method, label in (("baseline", "Original UniDepthV2"), ("local_rgb", "Local RGB refinement")):
        axis.plot(x, preds[method][y, start:end], label=label)
    axis.set(xlabel="Image column (px)", ylabel="Depth (m)", title=f"Cross-section at row {y}")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.savefig(path, dpi=165)
    plt.close(fig)


def save_application(folder, rgb, original, refined):
    x, y = 292, 329
    focus = focus_depth(original, x, y)
    original_blur = background_blur(rgb, original, focus)
    refined_blur = background_blur(rgb, refined, focus)
    for name, frame in (("blur_original_depth.png", original_blur), ("blur_refined_depth.png", refined_blur)):
        if not cv2.imwrite(str(folder / name), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
            raise OSError(name)
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.0), layout="constrained")
    fig.suptitle(f"Depth-aware background blur | NYU development image 915 | Fixed focus at {focus:.2f} m")
    panel(axes[0, 0], rgb, "Input RGB")
    axes[0, 0].plot(x, y, marker="+", color="cyan", markersize=12)
    style = dict(cmap="magma_r", vmin=0, vmax=6)
    depth_map = panel(axes[0, 1], original, "Original depth", **style)
    panel(axes[0, 2], refined, "Refined depth", **style)
    fig.colorbar(depth_map, ax=axes[0, 1:], label="Depth (m)", fraction=0.03)
    panel(axes[1, 0], original_blur, "Blur with original depth")
    panel(axes[1, 1], refined_blur, "Blur with refined depth")
    difference = np.abs(refined_blur.astype(np.int16) - original_blur).max(axis=2)
    diff_map = panel(axes[1, 2], difference, "Maximum RGB channel change", cmap="inferno", vmin=0, vmax=10)
    fig.colorbar(diff_map, ax=axes[1, 2], label="Intensity (0-255)", fraction=0.042)
    fig.savefig(folder / "background_blur_comparison.png", dpi=145)
    plt.close(fig)
    return dict(matlab_index=915, focus_pixel_xy=[x, y], focus_m=focus, delay_m=0.12, ramp_m=0.75, gaussian_sigma_px=6,
                nonidentical_pixel_fraction=float((difference > 0).mean()), mean_absolute_rgb_difference=float(
                    np.abs(refined_blur.astype(np.int16) - original_blur).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/improvement/direction_c_nyu_v1")
    parser.add_argument("--dev-cache", default="outputs/improvement/direction_c_dev795_v1")
    parser.add_argument("--figures", default="results/figures/direction_c")
    parser.add_argument("--tables", default="results/tables/direction_c")
    args = parser.parse_args()
    run = ROOT / args.run_dir
    frozen = read_json(run / "frozen_config.json")
    summary = read_json(run / "test_summary.json")
    settings, params = frozen["settings"], frozen["filter"]
    metric = yaml.safe_load((ROOT / settings["metric_config"]).read_text())
    cv2.setNumThreads(metric["opencv_threads"])
    tables, figures = ROOT / args.tables, ROOT / args.figures
    for directory in (tables, figures):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(directory)
    for directory in (tables, figures):
        directory.mkdir(parents=True, exist_ok=True)
    with (run / "test_metrics.csv").open(newline="", encoding="utf-8") as stream:
        groups = {}
        for row in csv.DictReader(stream):
            groups.setdefault(row["method"], {})[int(row["index_zero_based"])] = row
    original_rows, refined_rows = groups["baseline"], groups["local_rgb"]
    boundary_delta = {index: float(row["boundary_absrel"]) - float(original_rows[index]["boundary_absrel"])
                      for index, row in refined_rows.items() if row["boundary_absrel"]}
    sorted_ids = sorted(boundary_delta, key=lambda index: (boundary_delta[index], index))
    cases = {"largest_improvement": sorted_ids[0], "median_change": sorted_ids[len(sorted_ids) // 2],
             "largest_regression": sorted_ids[-1]}
    dataset = NYU(ROOT / metric["dataset"])
    selection = []
    try:
        for case, roi in PILOT_ROIS.items():
            rgb, truth = dataset.get(case - 1)
            original = np.load(ROOT / args.dev_cache / f"predictions/{case - 1:06d}.npy", allow_pickle=False)
            preds, weights, _ = compare(rgb, original, settings, params)
            save_case(figures / f"development_{case}.png", rgb, truth, preds, weights, roi,
                      f"Development image {case} | " + ("Rocking chair boundary" if case == 915 else "Textured kitchen floor"))
            if case == 915:
                save_profile(figures / "chair_depth_profile.png", rgb, truth, preds)
                application = save_application(figures, rgb, original, preds["local_rgb"])
        for label, index in cases.items():
            rgb, truth = dataset.get(index)
            raw = np.load(ROOT / settings["baseline_run"] / f"predictions/{index:06d}.npy", allow_pickle=False)
            refined = np.load(run / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
            weights = boundary_weights(raw, settings)
            roi = diagnostic_roi(truth, raw, refined, settings)
            delta = boundary_delta[index]
            selection.append(dict(label=label, matlab_index=index + 1, roi_xyxy_exclusive=[roi[0], roi[2], roi[1], roi[3]],
                                  boundary_absrel_delta=delta))
            save_case(figures / f"test_{label}_{index + 1}.png", rgb, truth, {"baseline": raw, "local_rgb": refined},
                      weights, roi, f"Test image {index + 1} | {label.replace('_', ' ').title()} in boundary AbsRel ({delta:+.4f})")
    finally:
        dataset.close()
    write_json(tables / "figure_selection.json", dict(development_matlab_indices=list(PILOT_ROIS),
               test_cases=selection, test_roi_rule="61x61 box sum of absolute change in relative error on GT boundary band",
               note="Test cases selected after freezing/evaluation to show range of outcomes.", application=application))
    for filename in ("development_split.json", "pilot_metrics.csv", "pilot_summary.json", "development_grid.csv",
                     "development_validation_metrics.csv", "frozen_config.json", "test_metrics.csv", "test_comparison.csv",
                     "test_summary.json"):
        shutil.copy2(run / filename, tables / filename)
    print(f"Published {summary['official_test_images']} test images: {tables} and {figures}")


if __name__ == "__main__":
    main()

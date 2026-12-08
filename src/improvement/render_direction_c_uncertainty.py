"""Publish uncertainty quintile diagnostics, comparison tables and example maps."""

import argparse
import csv
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.monocular.run_framewise import write_json
from .render_direction_c import PILOT_ROIS, panel
from .run_direction_c import ROOT, read_json
from .run_direction_c_uncertainty import UncertaintyExperiment


def plot_quintiles(folder, value_files):
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.25), layout="constrained")
    fig.suptitle("Does estimated uncertainty predict the benefit of RGB refinement?")
    fields = ("original_absrel", "mean_gain", "improved_pixel_fraction")
    ylabels = ("Original absolute relative error", "Original − refined relative error", "Pixels with lower error (%)")
    titles = ("Original error", "Mean improvement", "Fraction of pixels improved")
    for file, label, color, marker in value_files:
        with file.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        x = [int(row["quintile"]) for row in rows]
        for ax, field in zip(axes, fields, strict=True):
            y = [float(row[field]) * (100 if field == "improved_pixel_fraction" else 1) for row in rows]
            ax.plot(x, y, marker=marker, color=color, label=label, linewidth=1.75)
    for ax, title, ylabel in zip(axes, titles, ylabels, strict=True):
        ax.set(title=title, ylabel=ylabel, xlabel="Uncertainty quintile within candidate band", xticks=range(1, 6))
        ax.grid(alpha=.24)
        ax.legend(fontsize=8)
    axes[1].axhline(0, linewidth=1, color="#617284", linestyle="--")
    axes[2].axhline(50, linewidth=1, color="#617284", linestyle="--")
    fig.savefig(folder / "rgb_benefit_by_uncertainty.png", dpi=175)
    plt.close(fig)


def save_case(path, case, rgb, truth, maps, info, roi):
    x0, x1, y0, y1 = roi
    region = np.s_[y0:y1, x0:x1]
    fig, axes = plt.subplots(2, 4, figsize=(14.8, 7.4), layout="constrained")
    fig.suptitle(f"NYU #{case} | Uncertainty screening of local RGB updates")
    rank = np.full(truth.shape, np.nan, np.float32)
    weights = rank.copy()
    rank[info["band"]], weights[info["band"]] = info["ranks"], info["weight"]
    panel(axes[0, 0], rgb[region], "RGB crop")
    mask_image = panel(axes[0, 1], rank[region], "Uncertainty percentile within band", cmap="viridis", vmin=0, vmax=1)
    panel(axes[0, 2], weights[region], "Update weight", cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(mask_image, ax=axes[0, 1:3], fraction=.04)
    gt = truth[region]
    valid = np.isfinite(gt) & (gt > .001) & (gt < 10)
    lo, hi = np.quantile(gt[valid], (.02, .98))
    style = dict(cmap="magma_r", vmin=lo, vmax=max(hi, lo + .05))
    depth_plot = panel(axes[0, 3], gt, "Filled ground truth", **style)
    labels = ("Original prediction", "Existing local RGB", "Uncertainty-gated RGB", "Matched update budget")
    for ax, values, label in zip(axes[1], maps.values(), labels, strict=True):
        panel(ax, values[region], label, **style)
    fig.colorbar(depth_plot, ax=axes[1], label="Depth (m)", fraction=.025)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/direction_c_uncertainty.yaml")
    parser.add_argument("--output-dir")
    parser.add_argument("--tables", default="results/tables/direction_c_uncertainty")
    parser.add_argument("--figures", default="results/figures/direction_c_uncertainty")
    args = parser.parse_args()
    exp = UncertaintyExperiment(ROOT / args.config, args.output_dir)
    tables, figures = ROOT / args.tables, ROOT / args.figures
    try:
        frozen = read_json(exp.output / "frozen_config.json")
        verification = read_json(exp.output / "verification.json")
        if frozen["identity"] != exp.frozen_identity() or verification["status"] != "passed":
            raise ValueError("Rendering requires the verified frozen experiment")
        tables.mkdir(parents=True, exist_ok=True)
        figures.mkdir(parents=True, exist_ok=True)
        for file in exp.output.iterdir():
            if file.is_file() and file.suffix in (".json", ".csv"):
                shutil.copy2(file, tables / file.name)
        manifests = {stage: exp.read_manifest(stage) for stage in ("pilot", "development", "test")}
        fields = ("confidence_shape", "confidence_range", "depth_exactly_matches_reference",
                  "max_absolute_rerun_depth_difference_m", "newly_inferred", "mean_ms", "peak_allocated_mib", "network_shape")
        write_json(tables / "inference_provenance.json", {s: {k: m[k] for k in fields} for s, m in manifests.items()})
        plot_quintiles(figures, [
            (tables / "validation_quintile_summary.csv", "Development validation", "#286298", "o"),
            (tables / "test_quintile_summary.csv", "Official test", "#a75326", "s"),
        ])
        rois = PILOT_ROIS.copy()
        for item in read_json(ROOT / "results/tables/direction_c/figure_selection.json")["test_cases"]:
            x0, y0, x1, y1 = item["roi_xyxy_exclusive"]
            rois[item["matlab_index"]] = (x0, x1, y0, y1)
        for case in (830, 915, 125, 88):
            idx, test = case - 1, case in (125, 88)
            hashes = manifests["test" if test else "development"]["confidence_hashes"]
            rgb, truth, _, maps, info = exp.maps(idx, hashes, frozen["selected"]["top_fraction"], test)
            if test:
                saved = np.load(exp.output / f"test_refined_depth/{idx:06d}.npy", allow_pickle=False)
                if not np.array_equal(saved, maps["uncertainty_gate"]):
                    raise ValueError(f"Rendered data differ from saved test data for {case}")
            save_case(figures / f"nyu_{case}_uncertainty.png", case, rgb, truth, maps, info, rois[case])
        print(f"Published {tables} and {figures}", flush=True)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

"""Publish score tables, matched panels and profiles for depth-only sharpening."""

import argparse
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.monocular.run_framewise import write_json
from .render_direction_c import PILOT_ROIS, panel
from .render_direction_c_rgb_agreement import door_measurements
from .run_direction_c import ROOT, read_json, write_rows
from .run_direction_c_depth_sharpen import SharpenExperiment, METHODS

LABELS = ("Original UniDepthV2", "Local RGB", "Depth-only sharpening", "Same-region RGB")
COLORS = ("#527a9d", "#c66a11", "#007d75", "#8060a4")


def save_case(path, case, rgb, truth, maps, support, roi):
    x0, x1, y0, y1 = roi
    region = np.s_[y0:y1, x0:x1]
    fig, axes = plt.subplots(2, 4, figsize=(14.6, 7.4), layout="constrained")
    fig.suptitle(f"NYU #{case} | Local RGB and depth-only sharpening")
    z = truth[region]
    valid = np.isfinite(z) & (z > .001) & (z < 10)
    lo, hi = np.quantile(z[valid], (.02, .98))
    depth_style = dict(cmap="magma_r", vmin=lo, vmax=max(hi, lo + .05))
    panel(axes[0, 0], rgb[region], "RGB crop")
    mappable = panel(axes[0, 1], z, "Filled ground truth", **depth_style)
    panel(axes[0, 2], support[region], "Shared update region", cmap="Greys", vmin=0, vmax=1)
    delta = (maps["depth_sharpen"] - maps["baseline"])[region]
    limit = max(float(np.quantile(np.abs(delta), .99)), .01)
    delta_img = panel(axes[0, 3], delta, "Sharpened minus original", cmap="coolwarm", vmin=-limit, vmax=limit)
    fig.colorbar(delta_img, ax=axes[0, 3], label="Change (m)", fraction=.048)
    for ax, name, label in zip(axes[1], METHODS, LABELS, strict=True):
        panel(ax, maps[name][region], label, **depth_style)
    fig.colorbar(mappable, ax=axes[1, :], label="Depth (m)", fraction=.026)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/direction_c_depth_sharpen.yaml")
    parser.add_argument("--output-dir")
    parser.add_argument("--tables", default="results/tables/direction_c_depth_sharpen")
    parser.add_argument("--figures", default="results/figures/direction_c_depth_sharpen")
    args = parser.parse_args()
    exp = SharpenExperiment(ROOT / args.config, args.output_dir)
    tables, figures = ROOT / args.tables, ROOT / args.figures
    try:
        frozen = read_json(exp.output / "frozen_config.json")
        verification = read_json(exp.output / "verification.json")
        summary = read_json(exp.output / "test_summary.json")
        if frozen["identity"] != exp.identity or verification["status"] != "passed" or summary["official_test_images"] != 654:
            raise ValueError("Rendering requires the verified frozen experiment")
        tables.mkdir(parents=True, exist_ok=True)
        figures.mkdir(parents=True, exist_ok=True)
        for name in ("pilot_metrics.csv", "pilot_summary.json", "development_grid.csv", "validation_metrics.csv",
                     "frozen_config.json", "test_metrics.csv", "test_profile_metrics.csv", "test_comparison.csv",
                     "test_summary.json", "verification.json"):
            shutil.copy2(exp.output / name, tables / name)
        rois = PILOT_ROIS.copy()
        cases = read_json(ROOT / "results/tables/direction_c/figure_selection.json")["test_cases"]
        for item in cases:
            x0, y0, x1, y1 = item["roi_xyxy_exclusive"]
            rois[item["matlab_index"]] = (x0, x1, y0, y1)
        selected = frozen["selected"]
        sample_range = selected["sample_min_px"], selected["sample_max_px"]
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), layout="constrained")
        fig.suptitle("Selected NYU depth profiles before metric clipping")
        profile_rows = []
        profiles = {125: (341, 565, 594), 88: (215, 225, 359), 915: (326, 205, 418), 830: (380, 138, 435)}
        for ax, (case, (y, start, end)) in zip(axes.ravel(), profiles.items(), strict=True):
            index, test = case - 1, case in (125, 88)
            rgb, truth, _, maps, _, support = exp.maps(index, test, sample_range, selected["gamma"])
            if test:
                saved = np.load(exp.output / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
                if not np.array_equal(saved, maps["depth_sharpen"]):
                    raise ValueError(f"Rendered data differ from saved test data for {case}")
            save_case(figures / f"nyu_{case}_depth_sharpen.png", case, rgb, truth, maps, support, rois[case])
            x = np.arange(start, end)
            lines = {"truth": truth[y, start:end], **{name: data[y, start:end] for name, data in maps.items()}}
            ax.plot(x, lines["truth"], color="#1a1a1a", label="Filled GT", linewidth=2)
            for name, label, color in zip(METHODS, LABELS, COLORS, strict=True):
                style = "--" if name in ("depth_sharpen", "same_region_rgb") else "-"
                ax.plot(x, lines[name], label=label, color=color, linewidth=1.4, linestyle=style)
            ax.set(title=f"NYU #{case} | Row {y}", xlabel="Image column (px)", ylabel="Depth (m)")
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
            profile_rows.extend(dict(matlab_index=case, y=y, x=int(col), **{
                name: float(line[i]) for name, line in lines.items()}) for i, col in enumerate(x))
            if case == 125:
                write_json(tables / "door_profile_diagnostic.json", dict(matlab_index=125, row=y, x_start=start, x_stop=end,
                    values=door_measurements(lines, start), scope="One illustrative raw-depth profile; see test table for aggregate geometry."))
        fig.savefig(figures / "nyu_depth_sharpen_profiles.png", dpi=165)
        plt.close(fig)
        write_rows(tables / "edge_profile_samples.csv", profile_rows)
        print(f"Published {tables} and {figures}", flush=True)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

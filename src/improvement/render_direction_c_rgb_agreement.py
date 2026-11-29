"""Publish RGB/depth edge agreement tables, case panels and depth profiles."""

import argparse
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.monocular.run_framewise import write_json
from .render_direction_c import PILOT_ROIS, panel
from .run_direction_c import ROOT, read_json, write_rows
from .run_direction_c_rgb_agreement import Experiment, METHODS

LABELS = ("Original UniDepthV2", "Local RGB", "Position only", "Position + direction", "Matched update budget")
COLORS = ("#6285aa", "#d07418", "#688641", "#9e3c56", "#8175a1")


def save_case(path, matlab_id, rgb, truth, maps, diagnostic, roi):
    x0, x1, y0, y1 = roi
    region = np.s_[y0:y1, x0:x1]
    fig, axes = plt.subplots(2, 4, figsize=(14.6, 7.4), layout="constrained")
    fig.suptitle(f"NYU image {matlab_id} | RGB/depth edge agreement")
    panel(axes[0, 0], rgb[region], "RGB crop")
    for ax, key, label in zip(axes[0, 1:], ("band", "position", "direction"),
                              ("Original candidate band", "Position gate", "Position + direction gate"), strict=True):
        panel(ax, diagnostic[key][region], label, cmap="Greys", vmin=0, vmax=1)
    z = truth[region]
    valid = np.isfinite(z) & (z > 0.001) & (z < 10)
    lo, hi = np.quantile(z[valid], (0.02, 0.98))
    depth_style = dict(cmap="magma_r", vmin=lo, vmax=max(hi, lo + .05))
    mappable = panel(axes[1, 0], z, "Filled ground truth", **depth_style)
    for ax, name, label in zip(axes[1, 1:], ("baseline", "local_rgb", "position_direction"),
                               ("Original prediction", "Existing local RGB", "Position + direction"), strict=True):
        panel(ax, maps[name][region], label, **depth_style)
    fig.colorbar(mappable, ax=axes[1, :], label="Depth (m)", fraction=.026)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def threshold_crossing(values, level):
    rising = np.flatnonzero((values[:-1] <= level) & (values[1:] > level))
    if not len(rising):
        return None
    x = int(rising[0])
    return x + float((level - values[x]) / (values[x + 1] - values[x]))


def door_measurements(depth_lines, start):
    measurements = {}
    for name, values in depth_lines.items():
        left, right = np.median(values[:5]), np.median(values[-5:])
        if left <= right:
            measurements[name] = None
            continue
        normalized = (values - left) / (right - left)
        bounds = [threshold_crossing(normalized, fraction) for fraction in (.1, .5, .9)]
        measurements[name] = (dict(midpoint_px=start + bounds[1], width_10_90_px=bounds[2] - bounds[0])
                              if all(v is not None for v in bounds) and bounds == sorted(bounds) else None)
    reference = measurements["truth"]["midpoint_px"]
    for row in measurements.values():
        if row is not None:
            row["absolute_midpoint_error_px"] = abs(row["midpoint_px"] - reference)
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/direction_c_rgb_agreement.yaml")
    parser.add_argument("--output-dir")
    parser.add_argument("--tables", default="results/tables/direction_c_rgb_agreement")
    parser.add_argument("--figures", default="results/figures/direction_c_rgb_agreement")
    args = parser.parse_args()
    exp = Experiment(ROOT / args.config, args.output_dir)
    tables, figures = ROOT / args.tables, ROOT / args.figures
    try:
        frozen = read_json(exp.output / "frozen_config.json")
        verification = read_json(exp.output / "verification.json")
        if frozen["identity"] != exp.identity or verification["status"] != "passed":
            raise ValueError("Rendering requires the verified frozen experiment")
        tables.mkdir(parents=True, exist_ok=True)
        figures.mkdir(parents=True, exist_ok=True)
        for name in ("pilot_metrics.csv", "pilot_summary.json", "development_grid.csv", "validation_metrics.csv",
                     "frozen_config.json", "test_metrics.csv", "test_comparison.csv", "test_summary.json", "verification.json"):
            shutil.copy2(exp.output / name, tables / name)
        rois = PILOT_ROIS.copy()
        old_rois = read_json(ROOT / "results/tables/direction_c/figure_selection.json")["test_cases"]
        for case in old_rois:
            x0, y0, x1, y1 = case["roi_xyxy_exclusive"]
            rois[case["matlab_index"]] = (x0, x1, y0, y1)
        selected = frozen["selected"]
        fig, axes = plt.subplots(1, 2, figsize=(13.9, 4.5), layout="constrained")
        profile_rows = []
        profiles = {125: (341, 565, 594), 88: (215, 225, 359)}
        for matlab_id in (830, 915, 125, 88):
            index = matlab_id - 1
            test = matlab_id in profiles
            rgb, truth, maps, _, diagnostic = exp.maps(index, test, selected["radius_px"], selected["angle_deg"])
            if test:
                saved = np.load(exp.output / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
                if not np.array_equal(maps["position_direction"], saved):
                    raise ValueError(f"Rendered data differ from saved test data for {matlab_id}")
            save_case(figures / f"nyu_{matlab_id}_edge_agreement.png", matlab_id, rgb, truth, maps,
                      diagnostic, rois[matlab_id])
            if not test:
                continue
            y, start, end = profiles[matlab_id]
            columns = np.arange(start, end)
            lines = {"truth": truth[y, start:end], **{name: data[y, start:end] for name, data in maps.items()}}
            ax = axes[0 if matlab_id == 125 else 1]
            ax.plot(columns, lines["truth"], color="#1a1a1a", label="Filled GT", linewidth=2)
            for name, label, color in zip(METHODS, LABELS, COLORS, strict=True):
                ax.plot(columns, lines[name], label=label, color=color, linewidth=1.3,
                        linestyle="--" if name in ("position_direction", "matched_strength") else "-")
            ax.set(title=f"NYU #{matlab_id} | Row {y}", xlabel="Image column (px)", ylabel="Depth (m)")
            ax.grid(alpha=.25)
            ax.legend(fontsize=7.5)
            profile_rows.extend(dict(matlab_index=matlab_id, y=y, x=int(x), **{
                name: float(line[i]) for name, line in lines.items()}) for i, x in enumerate(columns))
            if matlab_id == 125:
                write_json(tables / "door_profile_diagnostic.json", dict(matlab_index=125, y=y,
                    x_start=start, x_stop=end, values=door_measurements(lines, start),
                    scope="Single illustrative scanline. Equal profile region across methods; each side uses its own median depth."))
        fig.savefig(figures / "nyu_edge_profiles.png", dpi=175)
        plt.close(fig)
        write_rows(tables / "edge_profile_samples.csv", profile_rows)
        print(f"Published figures in {figures} and tables in {tables}")
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

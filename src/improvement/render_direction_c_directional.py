"""Publish the directional comparison and three predefined NYU case panels."""

import argparse
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import write_json
from .depth_sharpening import PROFILE_COORDINATES
from .render_direction_c import panel
from .render_direction_c_displacement import example_profile, figure_roi
from .render_direction_c_multiscale import CASES, overlay
from .run_direction_c import ROOT, crop_masks, read_json, write_rows
from .run_direction_c_directional import CONFIG, METHODS, DirectionalExperiment, parameters
from .run_direction_c_rgb_agreement import all_scores

LABELS = ("Original", "Local grayscale", "Same-region grayscale", "Isotropic", "Directional")
COLORS = ("#667f9c", "#db8b20", "#9a66bb", "#4978d2", "#008a71")


def draw_orientations(ax, field, y0, y1, x0, x1):
    roi = np.s_[y0:y1, x0:x1]
    sample = (slice(y0+5, y1, 13), slice(x0+5, x1, 13))
    y, x = np.nonzero(field["gate"][sample])
    x, y = x*13+5, y*13+5
    nx, ny = field["nx"][roi][y, x], field["ny"][roi][y, x]
    centers = np.column_stack((x, y))
    for vectors, color, length in ((np.column_stack((nx, ny)), "#ffb446", 3.2),
                                   (np.column_stack((-ny, nx)), "#38e6f7", 4.8)):
        ax.add_collection(LineCollection(np.stack((centers-length*vectors, centers+length*vectors), axis=1),
                                         colors=color, linewidths=1.2))
    ax.text(.025, .025, "Cyan: along edge   Orange: across edge", transform=ax.transAxes, fontsize=7.5,
            color="white", bbox=dict(fc="#20272e", ec="none", alpha=.85, pad=3))


def render(path, title, prepared, maps, field, trace, bounds):
    rgb, truth, _, _, _, _ = prepared
    y0, y1, x0, x1 = bounds
    roi = np.s_[y0:y1, x0:x1]
    z = truth[roi]
    valid = np.isfinite(z) & (z > MIN_DEPTH) & (z < MAX_DEPTH)
    filtered = {m: np.clip(depth[roi], MIN_DEPTH, MAX_DEPTH) for m, depth in maps.items()}
    lo, hi = np.percentile(np.concatenate([z[valid], filtered["baseline"].ravel()]), [2, 98])
    style = dict(cmap="magma_r", vmin=lo, vmax=max(lo+.05, hi))
    fig = plt.figure(figsize=(12.5, 9.0), layout="constrained")
    grid = fig.add_gridspec(3, 4, width_ratios=(1, 1, 1.10, .055))
    axes = np.array([[fig.add_subplot(grid[i, j]) for j in range(3)] for i in range(3)])
    fig.suptitle(title, fontsize=17)
    panel(axes[0, 0], rgb[roi], "Estimated edge directions")
    draw_orientations(axes[0, 0], field, *bounds)
    support = overlay(rgb[roi], field["gate"][roi], [33, 212, 239], .60)
    panel(axes[0, 1], support, "Shared update region")
    if trace:
        axes[0, 1].plot(trace["x"]-x0+PROFILE_COORDINATES*trace["nx"], trace["y"]-y0+PROFILE_COORDINATES*trace["ny"],
                        color="#ffd354", lw=2)
    view = panel(axes[0, 2], np.where(valid, z, np.nan), "Filled ground truth", **style)
    for axis, name, label in zip((*axes[1], *axes[2, :2]), METHODS, LABELS, strict=True):
        panel(axis, filtered[name], label, **style)
    ax = axes[2, 2]
    if trace:
        ax.plot(PROFILE_COORDINATES, trace["curves"]["truth"], color="#16181b", lw=2, label="Filled GT")
        for name, label, color in zip(METHODS, LABELS, COLORS, strict=True):
            ax.plot(PROFILE_COORDINATES, trace["curves"][name], lw=1.3, color=color, label=label)
        ax.set(title="Cross-edge depth profile", xlabel="Offset along normal (px)", ylabel="Depth (m)")
        ax.grid(alpha=.2)
        ax.legend(fontsize=6.8)
    else:
        ax.text(.5, .5, "No jointly measurable profile in the crop", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
    fig.colorbar(view, cax=fig.add_subplot(grid[:2, 3]), label="Depth (m)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--tables", default="results/tables/direction_c_directional")
    parser.add_argument("--figures", default="results/figures/direction_c_directional")
    args = parser.parse_args()
    exp = DirectionalExperiment(ROOT / args.config)
    try:
        frozen, digest = exp.frozen()
        if (read_json(exp.output / "verification.json")["status"] != "passed"
                or read_json(exp.output / "resource_provenance.json")["frozen_sha256"] != digest):
            raise ValueError("Render after the verified official test and benchmark")
        tables, figures = ROOT / args.tables, ROOT / args.figures
        tables.mkdir(parents=True, exist_ok=True)
        figures.mkdir(parents=True, exist_ok=True)
        for path in exp.output.iterdir():
            if path.is_file() and path.suffix in (".csv", ".json"):
                shutil.copy2(path, tables / path.name)
        settings = parameters(frozen["selected"])
        metadata, samples = {}, []
        for number, case in CASES.items():
            label, y0, y1, x0, x1 = case
            preferred = {125: (341, 577), 88: (217, 275), 915: (329, 292)}[number]
            case_with_center = (*case, *preferred)
            index = number-1
            test = index in exp.test
            prepared = exp.prepare(index, test)
            maps, field, _ = exp.maps(prepared, settings)
            if test:
                saved = np.load(exp.output / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
                np.testing.assert_array_equal(maps["directional"], saved)
            truth = prepared[1]
            trace = example_profile(exp, truth, maps, field["gate"], case_with_center)
            bounds = figure_roi(case_with_center, trace, truth.shape)
            role = "Official test" if test else "Development illustration"
            filename = f"nyu_{number:04d}_directional.png"
            render(figures / filename, f"NYU #{number} | {label} | {role}", prepared, maps, field, trace, bounds)
            metrics = {name: all_scores(depth, truth, *crop_masks(truth, exp.depth_cfg))["boundary_absrel"]
                       for name, depth in maps.items()}
            metadata[str(number)] = dict(matlab_index=number, split=role, figure=filename,
                roi_y0_y1_x0_x1=bounds, boundary_absrel=metrics,
                profile={k: v for k,v in trace.items() if k != "curves"} if trace else None)
            if trace:
                for i, offset in enumerate(PROFILE_COORDINATES):
                    samples.append(dict(matlab_index=number, normal_offset_px=float(offset),
                                        **{name: float(values[i]) for name, values in trace["curves"].items()}))
        write_json(tables / "case_selection.json", metadata)
        if samples:
            write_rows(tables / "example_profiles.csv", samples)
        print(f"Published {tables} and {figures}", flush=True)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

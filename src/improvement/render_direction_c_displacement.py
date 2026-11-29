"""Publish frozen displacement tables and inspect three predefined NYU cases."""

import argparse
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import write_json
from .depth_sharpening import PROFILE_COORDINATES, cross_sections, profile_metrics, reference_profiles
from .render_direction_c import panel
from .run_direction_c import ROOT, crop_masks, read_json, write_rows
from .run_direction_c_displacement import CONFIG, METHODS, DisplacementExperiment
from .run_direction_c_rgb_agreement import all_scores

CASES = {
    125: ("Door frame", 271, 411, 460, 640, 341, 577),
    88: ("Shelves", 147, 287, 185, 365, 217, 275),
    915: ("Chair", 186, 422, 150, 440, 329, 292),
}
LABELS = ("Original UniDepthV2", "Local RGB", "Same-region RGB", "Boundary displacement")
COLORS = ("#788baa", "#d98034", "#8450a1", "#007f78")


def example_profile(exp, truth, maps, gate, case):
    _, ymin, ymax, xmin, xmax, preferred_y, preferred_x = case
    crop, valid, _, _ = crop_masks(truth, exp.depth_cfg)
    ratio = exp.cfg["depth_jump_ratio"]
    positions, reference = reference_profiles(truth[crop], valid, ratio)
    yy, xx, nx, ny = positions
    ys, xs = yy + crop[0].start, xx + crop[1].start
    in_box = (ys >= ymin) & (ys < ymax) & (xs >= xmin) & (xs < xmax)
    rows = np.clip(np.rint(ys + ny*reference[:, 0]).astype(np.intp), 0, truth.shape[0]-1)
    cols = np.clip(np.rint(xs + nx*reference[:, 0]).astype(np.intp), 0, truth.shape[1]-1)
    curves = {"truth": cross_sections(truth[crop], *positions, PROFILE_COORDINATES, 0)}
    curves.update({key: cross_sections(np.clip(value[crop], MIN_DEPTH, MAX_DEPTH), *positions, PROFILE_COORDINATES, 0)
                   for key, value in maps.items()})
    stats = {key: profile_metrics(values, ratio) for key, values in curves.items()}
    reliable = np.logical_and.reduce([np.isfinite(values[:, 0]) for values in stats.values()])
    covered = gate[rows, cols]
    candidates = np.flatnonzero(in_box & reliable & covered)
    if not candidates.size:
        candidates = np.flatnonzero(in_box & reliable)
    if not candidates.size:
        return None
    selected = candidates[np.argmin((ys[candidates]-preferred_y)**2 + (xs[candidates]-preferred_x)**2)]
    return dict(y=float(ys[selected]), x=float(xs[selected]), nx=float(nx[selected]), ny=float(ny[selected]),
                shift_support=bool(covered[selected]),
                curves={key: value[selected] for key, value in curves.items()},
                midpoint_px={key: float(values[selected, 0]) for key, values in stats.items()},
                width_px={key: float(values[selected, 1]) for key, values in stats.items()})


def figure_roi(case, trace, shape):
    _, y0, y1, x0, x1, _, _ = case
    if trace:
        y0 = min(y0, max(0, int(trace["y"])-14))
        x0 = min(x0, max(0, int(trace["x"])-14))
        y1 = max(y1, min(shape[0], int(trace["y"])+15))
        x1 = max(x1, min(shape[1], int(trace["x"])+15))
    return y0, y1, x0, x1


def render(path, label, prepared, maps, bounds, strength, trace):
    rgb, truth, _, _, field = prepared
    ymin, ymax, xmin, xmax = bounds
    roi = np.s_[ymin:ymax, xmin:xmax]
    gate = field["taper"] > 0
    z = truth[roi]
    valid = np.isfinite(z) & (z > MIN_DEPTH) & (z < MAX_DEPTH)
    lo, hi = np.percentile(z[valid], [2, 98])
    style = dict(cmap="magma_r", vmin=lo, vmax=max(lo+.05, hi))
    fig = plt.figure(figsize=(12, 9.4), layout="constrained")
    grid = fig.add_gridspec(3, 4, width_ratios=(1, 1, 1, .055))
    axes = np.array([[fig.add_subplot(grid[i, j]) for j in range(3)] for i in range(3)])
    fig.suptitle(label, fontsize=16)
    panel(axes[0, 0], rgb[roi], "RGB contours and retained displacements")
    ry, rx = np.nonzero(field["rgb_ridges"][roi])
    axes[0, 0].scatter(rx, ry, s=.9, color="#40dcf4", alpha=.55)
    anchor_y, anchor_x = field["anchors"].T
    relevant = gate[anchor_y, anchor_x] & (anchor_y >= ymin) & (anchor_y < ymax) & (anchor_x >= xmin) & (anchor_x < xmax)
    y, x = anchor_y[relevant][::7], anchor_x[relevant][::7]
    if len(y):
        axes[0, 0].quiver(x-xmin, y-ymin, field["ux"][y, x]*strength*3, field["uy"][y, x]*strength*3,
                          angles="xy", scale_units="xy", scale=1, color="#ffab30", width=.005)
    axes[0, 0].text(.02, .025, "Cyan: RGB edges   Orange: displacement ×3", transform=axes[0, 0].transAxes,
                    color="white", fontsize=7, bbox=dict(fc="#17232b", ec="none", pad=3, alpha=.8))
    overlay = rgb[roi].copy()
    mask = gate[roi]
    overlay[mask] = (.45*overlay[mask] + .55*np.array([30, 217, 238])).astype(np.uint8)
    panel(axes[0, 1], overlay, "Shared update region")
    if trace:
        axes[0, 1].plot(trace["x"]-xmin + PROFILE_COORDINATES*trace["nx"],
                        trace["y"]-ymin + PROFILE_COORDINATES*trace["ny"], c="#ffcf4c", lw=2)
    view = panel(axes[0, 2], np.where(valid, z, np.nan), "Filled ground truth", **style)
    for axis, method, name in zip((*axes[1], axes[2, 0]), (METHODS[0], METHODS[2], METHODS[3], METHODS[1]),
                                  (LABELS[0], LABELS[2], LABELS[3], LABELS[1]), strict=True):
        panel(axis, maps[method][roi], name, **style)
    shift = np.hypot(field["ux"][roi], field["uy"][roi]) * strength
    limit = max(.25, float(shift.max()))
    image = panel(axes[2, 1], shift, "Effective displacement magnitude", cmap="viridis", vmin=0, vmax=limit)
    ax = axes[2, 2]
    if trace:
        ax.plot(PROFILE_COORDINATES, trace["curves"]["truth"], color="black", lw=2.1, label="Filled GT")
        for method, name, color in zip(METHODS, LABELS, COLORS, strict=True):
            ax.plot(PROFILE_COORDINATES, trace["curves"][method], lw=1.35, label=name, color=color)
        ax.set(title="Marked profile (scoring range)", xlabel="Position along the normal (px)", ylabel="Depth (m)")
        ax.grid(alpha=.22)
        ax.legend(fontsize=6.8)
    else:
        ax.text(.5, .5, "No jointly measurable profile in crop", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
    fig.colorbar(view, cax=fig.add_subplot(grid[:2, 3]), label="Depth (m)")
    fig.colorbar(image, cax=fig.add_subplot(grid[2, 3]), label="Shift (px)")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--tables", default="results/tables/direction_c_displacement")
    parser.add_argument("--figures", default="results/figures/direction_c_displacement")
    args = parser.parse_args()
    exp = DisplacementExperiment(ROOT / args.config)
    try:
        frozen, digest = exp.frozen()
        verification = read_json(exp.output / "verification.json")
        timing = read_json(exp.output / "resource_provenance.json")
        if verification["status"] != "passed" or timing["frozen_sha256"] != digest:
            raise ValueError("Render after verified test and benchmark")
        strength = frozen["selected"]["strength"]
        tables, figures = ROOT / args.tables, ROOT / args.figures
        tables.mkdir(parents=True, exist_ok=True)
        figures.mkdir(parents=True, exist_ok=True)
        for path in exp.output.iterdir():
            if path.is_file() and path.suffix in (".json", ".csv"):
                shutil.copy2(path, tables / path.name)
        metadata, samples = [], []
        for number, case in CASES.items():
            index = number-1
            is_test = index in exp.test
            prepared = exp.prepare(index, is_test)
            maps = exp.maps(prepared, strength)
            if is_test:
                saved = np.load(exp.output / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
                np.testing.assert_array_equal(maps["displacement"], saved)
            _, truth, _, _, field = prepared
            gate = field["taper"] > 0
            trace = example_profile(exp, truth, maps, gate, case)
            bounds = figure_roi(case, trace, truth.shape)
            role = "Official test" if is_test else "Development illustration"
            filename = f"nyu_{number:04d}_displacement.png"
            render(figures / filename, f"NYU #{number} | {case[0]} | {role}", prepared, maps, bounds, strength, trace)
            masks = crop_masks(truth, exp.depth_cfg)
            metrics = {method: all_scores(depth, truth, *masks)["boundary_absrel"] for method, depth in maps.items()}
            info = {k: v for k, v in trace.items() if k != "curves"} if trace else None
            metadata.append(dict(matlab_index=number, split=role, figure=filename,
                                 roi_y0_y1_x0_x1=bounds, profile_selection_roi_y0_y1_x0_x1=case[1:5],
                                 full_boundary_absrel=metrics, profile=info))
            if trace:
                for k, offset in enumerate(PROFILE_COORDINATES):
                    samples.append(dict(matlab_index=number, normal_offset_px=float(offset),
                                        **{key: float(value[k]) for key, value in trace["curves"].items()}))
        write_json(tables / "case_selection.json", metadata)
        if samples:
            write_rows(tables / "example_profiles.csv", samples)
        print(f"Published {tables} and {figures}", flush=True)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

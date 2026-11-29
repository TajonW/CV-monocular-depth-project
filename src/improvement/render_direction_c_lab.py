"""Publish metrics and render representative color-boundary and texture cases."""

import argparse
import csv
import shutil

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import write_json
from .depth_sharpening import PROFILE_COORDINATES, cross_sections
from .render_direction_c import panel
from .run_direction_c import ROOT, crop_masks, read_json
from .run_direction_c_displacement import read_test_metrics
from .run_direction_c_lab import CONFIG, METHODS, LabExperiment, chromatic_geometry, texture_diagnostics

LABELS = ("Original", "Gray guidance", "Lab lightness", "Lab color")
COLORS = ("#667b9a", "#d58527", "#8c519d", "#007e71")


def prepare_example(exp, index, beta):
    image = exp.prepare(index, True)
    maps = exp.maps(image, beta)
    saved = np.load(exp.output / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
    np.testing.assert_array_equal(maps["lab_color"], saved)
    truth = image[1]
    crop, valid, *_ = crop_masks(truth, exp.depth_cfg)
    return image, maps, crop, valid, {method: d[crop] for method, d in maps.items()}


def color_edge_example(exp, beta):
    path = exp.output / "test_example_candidates.csv"
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows = sorted(rows, key=lambda row: float(row["strongest_profile_gain"]), reverse=True)
    for row in rows:
        if float(row["strongest_profile_gain"]) <= 0:
            break
        index = int(row["index_zero_based"])
        image, maps, crop, valid, cropped = prepare_example(exp, index, beta)
        lab, truth = image[5][crop], image[1][crop]
        diag = chromatic_geometry(lab, truth, valid, cropped, exp.cfg)
        l, color = (diag["geometry"][method] for method in ("lab_l", "lab_color"))
        center = diag["truth_geometry"][:, 0]
        midpoint_gain = np.abs(l[:, 0] - center) - np.abs(color[:, 0] - center)
        absrel_gain = diag["errors"]["lab_l"] - diag["errors"]["lab_color"]
        preferable = diag["chromatic"] & (midpoint_gain > 0) & (absrel_gain > 0)
        if preferable.any():
            i = int(np.argmax(np.where(preferable, absrel_gain, -np.inf)))
            y, x, nx, ny = (float(a[i]) for a in diag["positions"])
            metadata = dict(reason="Low-lightness, high-chroma true edge with lower profile AbsRel and midpoint error",
                            delta_lightness=float(diag["light"][i]), delta_chroma=float(diag["chroma"][i]),
                            profile_absrel={m: float(d[i]) for m, d in diag["errors"].items()},
                            midpoint_error_lab_l_px=float(abs(l[i, 0]-center[i])),
                            midpoint_error_lab_color_px=float(abs(color[i, 0]-center[i])))
            return index, image, maps, (y+crop[0].start, x+crop[1].start, nx, ny), metadata
    return None


def texture_example(exp, beta, metrics):
    index, row = max(((i, row) for (i, m), row in metrics.items() if m == "lab_color"),
                     key=lambda pair: int(pair[1]["lab_color_only_texture_jumps"]))
    if int(row["lab_color_only_texture_jumps"]) == 0:
        return None
    image, maps, crop, valid, cropped = prepare_example(exp, index, beta)
    _, truth, raw, weights, gray, lab, _ = image
    _, _, _, only = texture_diagnostics(lab[crop], gray[crop], truth[crop], valid, raw[crop],
                                        weights[crop] > 0, cropped, exp.cfg)
    seed = np.zeros(valid.shape, np.float32)
    seed[:, :-1] += only[0]
    seed[:, 1:] += only[0]
    seed[:-1, :] += only[1]
    seed[1:, :] += only[1]
    density = cv2.boxFilter(seed, -1, (61, 61), normalize=False)
    cy, cx = np.unravel_index(np.argmax(density), density.shape)
    yx = np.concatenate([np.column_stack(np.nonzero(mask)) for mask in only])
    offsets = np.repeat(np.array([[0, 1], [1, 0]]), [mask.sum() for mask in only], axis=0)
    middle = yx + .5*offsets
    best = int(np.argmin(np.sum((middle - [cy, cx])**2, axis=1)))
    y, x = (float(v) for v in middle[best] + [crop[0].start, crop[1].start])
    dy, dx = (float(v) for v in offsets[best])
    p, q = yx[best], yx[best] + offsets[best]

    def depths(data):
        return [float(data[tuple(p)]), float(data[tuple(q)])]

    crop_lab = lab[crop]
    metadata = dict(reason="Dense group of Lab-only new jumps on flat chromatic texture",
                    lab_only_pairs_in_image=int(row["lab_color_only_texture_jumps"]),
                    pair_chroma_difference=float(np.linalg.norm(crop_lab[tuple(p)][1:] - crop_lab[tuple(q)][1:])),
                    pair_depths={method: depths(value) for method, value in cropped.items()},
                    pair_ground_truth_m=depths(truth[crop]))
    return index, image, maps, (y, x, dx, dy), metadata


def render(path, title, image, maps, profile, notes):
    rgb, truth, _, _, _, _, _ = image
    y, x, nx, ny = profile
    y0 = int(np.clip(y-53, 0, truth.shape[0]-106))
    x0 = int(np.clip(x-72, 0, truth.shape[1]-144))
    roi = np.s_[y0:y0+106, x0:x0+144]
    filtered = {method: np.clip(depth, MIN_DEPTH, MAX_DEPTH) for method, depth in maps.items()}
    target = np.where(np.isfinite(truth) & (truth > MIN_DEPTH) & (truth < MAX_DEPTH), truth, np.nan)
    z = np.concatenate([target[roi].ravel(), filtered["lab_l"][roi].ravel(), filtered["lab_color"][roi].ravel()])
    lo, hi = np.nanpercentile(z, [2, 98])
    style = dict(cmap="magma_r", vmin=lo, vmax=max(lo+.05, hi))
    fig = plt.figure(figsize=(15.2, 7.2), layout="constrained")
    grid = fig.add_gridspec(2, 5, width_ratios=(1, 1, 1, 1.14, .055))
    axes = np.array([[fig.add_subplot(grid[i, j]) for j in range(4)] for i in range(2)])
    fig.suptitle(title, fontsize=16)
    panel(axes[0, 0], rgb[roi], "RGB and sampled profile")
    axes[0, 0].plot(x-x0+nx*PROFILE_COORDINATES, y-y0+ny*PROFILE_COORDINATES, color="#00e5ff", lw=2)
    axes[0, 0].scatter([x-x0], [y-y0], marker="o", s=22, facecolor="white", edgecolor="black", linewidth=.55)
    view = panel(axes[0, 1], target[roi], "Filled ground truth", **style)
    for axis, name, label in zip((*axes[0, 2:], *axes[1, :2]), METHODS, LABELS, strict=True):
        panel(axis, filtered[name][roi], label, **style)
    delta = filtered["lab_color"][roi] - filtered["lab_l"][roi]
    limit = max(.01, float(np.percentile(np.abs(delta), 99)))
    difference = panel(axes[1, 2], delta, "Lab color minus Lab lightness", cmap="RdBu_r", vmin=-limit, vmax=limit)
    position = tuple(np.array([v], np.float32) for v in (y, x, nx, ny))
    ax = axes[1, 3]
    ax.plot(PROFILE_COORDINATES, cross_sections(target, *position, PROFILE_COORDINATES, 0)[0],
            color="#151619", lw=2.05, label="Filled GT")
    for name, label, color in zip(METHODS, LABELS, COLORS, strict=True):
        samples = cross_sections(filtered[name], *position, PROFILE_COORDINATES, 0)[0]
        ax.plot(PROFILE_COORDINATES, samples, lw=1.3, color=color, label=label)
    ax.set(title="Depth profile (scoring range)", xlabel="Offset (px)", ylabel="Depth (m)")
    ax.grid(alpha=.2)
    ax.legend(fontsize=7)
    if "pair_depths" in notes:
        detail = ax.inset_axes([.56, .20, .41, .46])
        for name, color in zip(METHODS, COLORS, strict=True):
            detail.plot([-.5, .5], notes["pair_depths"][name], color=color, marker="o", markersize=3, lw=1.2)
        detail.plot([-.5, .5], notes["pair_ground_truth_m"], color="#151619", marker="o", markersize=3, lw=1.2)
        detail.set_xticks([-.5, .5])
        detail.set_title("Adjacent pixel pair", fontsize=7)
        detail.set_ylabel("Depth (m)", fontsize=7)
        detail.tick_params(labelsize=7)
        detail.grid(alpha=.2)
    fig.colorbar(view, cax=fig.add_subplot(grid[0, 4]), label="Depth (m)")
    fig.colorbar(difference, cax=fig.add_subplot(grid[1, 4]), label="Difference (m)")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--tables", default="results/tables/direction_c_lab")
    parser.add_argument("--figures", default="results/figures/direction_c_lab")
    args = parser.parse_args()
    exp = LabExperiment(ROOT / args.config)
    try:
        frozen, digest = exp.frozen()
        if (read_json(exp.output / "verification.json")["status"] != "passed"
                or read_json(exp.output / "resource_provenance.json")["frozen_sha256"] != digest):
            raise ValueError("Render after verifying the official test and benchmark")
        tables, figures = ROOT / args.tables, ROOT / args.figures
        tables.mkdir(parents=True, exist_ok=True)
        figures.mkdir(parents=True, exist_ok=True)
        for path in exp.output.iterdir():
            if path.is_file() and path.suffix in (".csv", ".json"):
                shutil.copy2(path, tables / path.name)
        beta = frozen["selected"]["chroma_weight"]
        metrics = read_test_metrics(exp.output / "test_metrics.csv")
        examples = [("chroma_edge", "Chroma improves on Lab lightness", color_edge_example(exp, beta)),
                    ("chroma_texture", "Added jump on flat color texture", texture_example(exp, beta, metrics))]
        metadata = {}
        for slug, label, example in examples:
            if example is None:
                continue
            index, data, maps, profile, notes = example
            name = f"nyu_{index+1:04d}_{slug}.png"
            render(figures / name, f"NYU #{index+1} | {label}", data, maps, profile, notes)
            metadata[slug] = dict(matlab_index=index+1, official_test=True, figure=name, profile_y_x_nx_ny=profile, **notes)
        write_json(tables / "case_selection.json", metadata)
        print(f"Published {tables} and {figures}", flush=True)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

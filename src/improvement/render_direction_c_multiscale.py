"""Render shared-scale comparisons for the predefined door, shelves and chair."""

import argparse
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import write_json
from .render_direction_c import panel
from .run_direction_c import ROOT, crop_masks, read_json
from .run_direction_c_multiscale import CONFIG, METHODS, MultiscaleExperiment, parameters
from .run_direction_c_rgb_agreement import all_scores

CASES = {
    125: ("Door frame", 271, 411, 460, 640),
    88: ("Shelves", 147, 287, 185, 365),
    915: ("Chair", 186, 422, 150, 440),
}
LABELS = ("Original", "Local grayscale", "Single scale", "Equal update mass", "Multiscale")


def overlay(image, mask, color, alpha):
    shown = image.copy()
    shown[mask] = np.rint((1-alpha)*shown[mask] + alpha*np.array(color)).astype(np.uint8)
    return shown


def render(path, title, prepared, maps, gates, diag, settings, case):
    rgb, truth, _, _, _, _ = prepared
    _, y0, y1, x0, x1 = case
    roi = np.s_[y0:y1, x0:x1]
    rgb = rgb[roi]
    z = truth[roi]
    valid = np.isfinite(z) & (z > MIN_DEPTH) & (z < MAX_DEPTH)
    depths = {name: np.clip(d[roi], MIN_DEPTH, MAX_DEPTH) for name, d in maps.items()}
    lo, hi = np.percentile(np.concatenate((z[valid], depths["baseline"].ravel())), [2, 98])
    style = dict(cmap="magma_r", vmin=lo, vmax=max(lo+.05, hi))
    fig = plt.figure(figsize=(16.2, 9.2), layout="constrained")
    grid = fig.add_gridspec(3, 6, width_ratios=(1, 1, 1, 1, 1, .06))
    axes = np.array([[fig.add_subplot(grid[i, j]) for j in range(5)] for i in range(3)])
    fig.suptitle(title, fontsize=17)
    panel(axes[0, 0], rgb, "RGB")
    layers = (diag["fine"][0], *(c[0] for c in diag["coarse"]), diag["votes"] >= settings[1])
    for axis, mask, label in zip(axes[0, 1:], layers,
            ("Original ridges", "Gaussian σ = 1 px", "Gaussian σ = 2 px", f"Stable ridges (≥ {settings[1]}/3)"), strict=True):
        panel(axis, overlay(rgb, mask[roi], [30, 231, 247], .88), label)
    view = panel(axes[1, 0], np.where(valid, z, np.nan), "Filled ground truth", **style)
    single, multi = (gates[method][roi] for method in ("single_scale", "multiscale"))
    panel(axes[1, 1], overlay(rgb, single, [47, 203, 241], .57), "Single-scale update area")
    panel(axes[1, 2], overlay(rgb, multi, [47, 203, 241], .57), "Multiscale update area")
    panel(axes[1, 3], overlay(rgb, single & ~multi, [255, 142, 51], .72), "Area removed by screening")
    delta = depths["multiscale"] - depths["single_scale"]
    limit = max(.01, float(np.percentile(np.abs(delta), 99)))
    difference = panel(axes[1, 4], delta, "Multiscale minus single scale", cmap="RdBu_r", vmin=-limit, vmax=limit)
    for axis, name, label in zip(axes[2], METHODS, LABELS, strict=True):
        panel(axis, depths[name], label, **style)
    fig.colorbar(difference, cax=fig.add_subplot(grid[1, 5]), label="Change (m)")
    fig.colorbar(view, cax=fig.add_subplot(grid[2, 5]), label="Depth (m)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--tables", default="results/tables/direction_c_multiscale")
    parser.add_argument("--figures", default="results/figures/direction_c_multiscale")
    args = parser.parse_args()
    exp = MultiscaleExperiment(ROOT / args.config)
    try:
        frozen, digest = exp.frozen()
        if (read_json(exp.output / "verification.json")["status"] != "passed"
                or read_json(exp.output / "resource_provenance.json")["frozen_sha256"] != digest):
            raise ValueError("Render after the verified test and benchmark")
        tables, figures = ROOT / args.tables, ROOT / args.figures
        tables.mkdir(parents=True, exist_ok=True)
        figures.mkdir(parents=True, exist_ok=True)
        for path in exp.output.iterdir():
            if path.is_file() and path.suffix in (".csv", ".json"):
                shutil.copy2(path, tables / path.name)
        settings = parameters(frozen["selected"])
        metadata = {}
        for number, case in CASES.items():
            index = number-1
            test = index in exp.test
            prepared = exp.prepare(index, test)
            maps, gates, diag = exp.maps(prepared, settings)
            if test:
                saved = np.load(exp.output / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
                np.testing.assert_array_equal(maps["multiscale"], saved)
            truth = prepared[1]
            masks = crop_masks(truth, exp.depth_cfg)
            _, y0, y1, x0, x1 = case
            roi = np.s_[y0:y1, x0:x1]
            g0, g1 = (gates[method][roi] for method in ("single_scale", "multiscale"))
            role = "Official test" if test else "Development illustration"
            filename = f"nyu_{number:04d}_multiscale_contours.png"
            render(figures / filename, f"NYU #{number} | {case[0]} | {role}", prepared, maps, gates, diag, settings, case)
            metadata[str(number)] = dict(matlab_index=number, split=role, figure=filename, roi_y0_y1_x0_x1=case[1:],
                cropped_single_gate_pixels=int(g0.sum()), cropped_multiscale_gate_pixels=int(g1.sum()),
                boundary_absrel={method: all_scores(depth, truth, *masks)["boundary_absrel"] for method, depth in maps.items()})
        write_json(tables / "case_selection.json", metadata)
        print(f"Published {tables} and {figures}", flush=True)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

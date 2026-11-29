"""Publish local-plane comparison tables and two illustrated slope cases."""

import argparse
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import write_json
from .depth_sharpening import PROFILE_COORDINATES, cross_sections, reference_profiles, sample_depth
from .local_plane_refinement import sloped_truth_samples
from .render_direction_c import panel
from .run_direction_c import ROOT, crop_masks, read_json, write_rows
from .run_direction_c_local_plane import METHODS, PlaneExperiment, read_metrics


def select_cases(rows):
    indices = sorted({idx for idx, _ in rows})
    comparable = [i for i in indices if int(rows[i, "same_region_plane"]["common_sloped_samples"]) >= 20]
    best = min(comparable, key=lambda i: float(rows[i, "same_region_plane"]["common_sloped_absrel"])
               - float(rows[i, "same_region_median"]["common_sloped_absrel"]))
    rejected = max((i for i in indices if i != best), key=lambda i:
        int(rows[i, "same_region_plane"]["median_sloped_samples"]) - int(rows[i, "same_region_plane"]["common_sloped_samples"]))
    return [(best, "Largest matched-region slope improvement (at least 20 samples)"),
            (rejected, "Most slope samples excluded by plane constraints")]


def chosen_profile(exp, truth, maps, shared, eligible, improvement):
    crop, valid, _, _ = crop_masks(truth, exp.depth_cfg)
    cropped = truth[crop]
    ys, xs, targets = sloped_truth_samples(cropped, valid, exp.sample_range,
                                          exp.cfg["gt_plane_fit_residual"], exp.cfg["gt_plane_min_variation"])
    both = sample_depth(shared[crop].astype(np.float32) + 1, ys, xs) == 2
    original = sample_depth(eligible[crop].astype(np.float32) + 1, ys, xs) == 2
    if improvement:
        m, p = (sample_depth(np.clip(maps[key][crop], MIN_DEPTH, MAX_DEPTH), ys, xs)
                for key in ("same_region_median", "same_region_plane"))
        delta = (np.abs(m - targets) - np.abs(p - targets)) / targets
        i = int(np.argmax(np.where(both, delta, -np.inf)))
    else:
        zi = sample_depth(np.clip(maps["baseline"][crop], MIN_DEPTH, MAX_DEPTH), ys, xs)
        i = int(np.argmax(np.where(original & ~both, np.abs(zi - targets) / targets, -np.inf)))
    positions, _ = reference_profiles(cropped, valid, 1.10)
    ry, rx, nx, ny = positions
    nearest = int(np.argmin((ys[i] - ry)**2 + (xs[i] - rx)**2))
    full = tuple(np.array([entry], np.float32) for entry in (
        ry[nearest] + crop[0].start, rx[nearest] + crop[1].start, nx[nearest], ny[nearest]))
    return full


def save_case(path, title, rgb, truth, maps, shared, eligible, position):
    y, x, nx, ny = (float(n[0]) for n in position)
    x0, y0 = int(np.clip(x - 75, 0, 490)), int(np.clip(y - 55, 0, 370))
    region = np.s_[y0:y0+110, x0:x0+150]
    fig, axes = plt.subplots(2, 4, figsize=(14.9, 7.4), layout="constrained")
    fig.suptitle(title)
    panel(axes[0, 0], rgb[region], "RGB and profile location")
    axes[0, 0].plot(x - x0 + nx * np.array([-8, 8]), y - y0 + ny * np.array([-8, 8]), color="#00e6ff", linewidth=2)
    z = truth[region]
    valid = np.isfinite(z) & (z > MIN_DEPTH) & (z < MAX_DEPTH)
    lo, hi = np.quantile(z[valid], (.02, .98))
    style = dict(cmap="magma_r", vmin=lo, vmax=max(hi, lo + .05))
    view = panel(axes[0, 1], z, "Filled ground truth", **style)
    panel(axes[0, 2], eligible[region], "Original median support", cmap="Greys", vmin=0, vmax=1)
    panel(axes[0, 3], shared[region], "Shared plane/median support", cmap="Greys", vmin=0, vmax=1)
    subset = ("baseline", "local_rgb", "same_region_median", "same_region_plane")
    names = ("Original UniDepthV2", "Local RGB", "Same-region median", "Same-region plane")
    for ax, name, label in zip(axes[1], subset, names, strict=True):
        panel(ax, maps[name][region], label, **style)
    fig.colorbar(view, ax=axes[1], label="Depth (m)", fraction=.025)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/direction_c_local_plane.yaml")
    parser.add_argument("--output-dir")
    parser.add_argument("--tables", default="results/tables/direction_c_local_plane")
    parser.add_argument("--figures", default="results/figures/direction_c_local_plane")
    args = parser.parse_args()
    exp = PlaneExperiment(ROOT / args.config, args.output_dir)
    tables, figures = ROOT / args.tables, ROOT / args.figures
    try:
        frozen = read_json(exp.output / "frozen_config.json")
        verification = read_json(exp.output / "verification.json")
        if frozen["identity"] != exp.identity or verification["status"] != "passed":
            raise ValueError("Rendering requires a verified frozen test")
        tables.mkdir(parents=True, exist_ok=True)
        figures.mkdir(parents=True, exist_ok=True)
        for file in exp.output.iterdir():
            if file.is_file() and file.suffix in (".json", ".csv"):
                shutil.copy2(file, tables / file.name)
        rows = read_metrics(tables / "test_metrics.csv")
        threshold = frozen["selected"]["relative_median_residual_max"]
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5), layout="constrained")
        profile_rows, metadata = [], []
        fig.suptitle("Slope profiles before scoring-time clipping")
        for j, (index, reason) in enumerate(select_cases(rows)):
            rgb, truth, maps, _, shared, eligible, _ = exp.maps(index, True, threshold)
            stored = np.load(exp.output / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
            if not np.array_equal(stored, maps["same_region_plane"]):
                raise ValueError(f"Reconstructed plane map differs for image {index + 1}")
            position = chosen_profile(exp, truth, maps, shared, eligible, improvement=j == 0)
            label = f"NYU #{index + 1} | {reason}"
            save_case(figures / f"nyu_{index+1}_local_plane.png", label, rgb, truth, maps, shared, eligible, position)
            samples = {name: cross_sections(depth, *position, PROFILE_COORDINATES, 0)[0]
                       for name, depth in {"truth": truth, **maps}.items()}
            ax = axes[j]
            ax.plot(PROFILE_COORDINATES, samples["truth"], label="Filled GT", color="#232323", linewidth=2.1)
            colors = ("#6284a6", "#c37520", "#8b7057", "#7f59a8", "#007e75")
            names = ("Original UniDepthV2", "Local RGB", "Original median", "Same-region median", "Same-region plane")
            for name, color, key in zip(names, colors, METHODS, strict=True):
                ax.plot(PROFILE_COORDINATES, samples[key], color=color, linewidth=1.3, label=name,
                        linestyle="--" if key.startswith("same_region") else "-")
            ax.set(title=f"NYU #{index+1}", xlabel="Position along ground-truth normal (px)", ylabel="Depth (m)")
            ax.grid(alpha=.24)
            ax.legend(fontsize=7)
            for k, t in enumerate(PROFILE_COORDINATES):
                profile_rows.append(dict(matlab_index=index+1, normal_offset_px=float(t), **{
                    name: float(s[k]) for name, s in samples.items()}))
            p = rows[index, "same_region_plane"]
            m = rows[index, "same_region_median"]
            metadata.append(dict(matlab_index=index+1, selection=reason,
                profile_y_x_normal=[float(a[0]) for a in position], eligible_sloped_samples=int(p["median_sloped_samples"]),
                common_sloped_samples=int(p["common_sloped_samples"]),
                same_region_median_sloped_absrel=float(m["common_sloped_absrel"]) if m["common_sloped_absrel"] else None,
                same_region_plane_sloped_absrel=float(p["common_sloped_absrel"]) if p["common_sloped_absrel"] else None))
        fig.savefig(figures / "local_plane_profiles.png", dpi=175)
        plt.close(fig)
        write_rows(tables / "example_profile_samples.csv", profile_rows)
        write_json(tables / "case_selection.json", metadata)
        print(f"Published {tables} and {figures}", flush=True)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

"""Publish tables and render the preselected Direction C crop-fusion cases."""

import argparse
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import sha256, write_json
from .render_direction_c import panel
from .run_direction_c import ROOT, crop_masks, read_json
from .run_direction_c_patch_fusion import CONFIG, PatchExperiment
from .run_direction_c_rgb_agreement import all_scores

CASES = {125: "Door frame", 88: "Shelves", 915: "Thin chair structure"}
COLORS = ("#24e0fc", "#ffda37")


def render(path, label, prepared, maps, gate, accepted):
    rgb, truth, raw, local, _, boxes, patches, alignment = prepared
    aligned = maps["patch_aligned"]
    valid = np.isfinite(truth) & (truth > MIN_DEPTH) & (truth < MAX_DEPTH)
    lo, hi = np.percentile(truth[valid], [2, 98])
    style = dict(cmap="magma_r", vmin=lo, vmax=max(hi, lo + .05))
    fig = plt.figure(figsize=(15.5, 7.1), layout="constrained")
    grid = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, .06])
    axes = np.array([[fig.add_subplot(grid[row, col]) for col in range(4)] for row in range(2)])
    fig.suptitle(label, fontsize=17)
    panel(axes[0, 0], rgb, "RGB | attempted crops")
    for slot, (y, x, y1, x1) in enumerate(boxes):
        color = COLORS[slot]
        used = slot in accepted
        axes[0, 0].add_patch(Rectangle((x-.5, y-.5), x1-x, y1-y, fill=False, edgecolor=color,
                                      linewidth=1.9, linestyle="-" if used else "--"))
        axes[0, 0].text(x+5, y+15, f"{slot+1} {'accepted' if used else 'rejected'}",
                       color="#101820", fontsize=8, bbox=dict(fc=color, ec="none", pad=2))
    view = panel(axes[0, 1], np.where(valid, truth, np.nan), "Filled ground truth", **style)
    panel(axes[0, 2], raw, "Original UniDepthV2", **style)
    panel(axes[0, 3], local, "Local RGB (existing method)", **style)
    overlay = rgb.copy()
    overlay[gate] = (.47 * overlay[gate] + .53 * np.array([40, 229, 250])).astype(np.uint8)
    panel(axes[1, 0], overlay, "Fusion support")
    panel(axes[1, 1], aligned, "Aligned crop fusion", **style)
    if accepted:
        slot = accepted[0]
        scale, residual, _ = alignment[slot]
        panel(axes[1, 2], patches[slot] * scale, f"Crop {slot+1} | scale {scale:.3f}, residual {residual:.1%}", **style)
    else:
        _, residual, _ = alignment[0] if alignment else (None, None, None)
        reason = f"residual {residual:.1%}" if residual is not None else "no usable alignment"
        axes[1, 2].text(.5, .5, f"Reverted to full-image depth\n{reason}", transform=axes[1, 2].transAxes,
                        ha="center", va="center", fontsize=12)
        axes[1, 2].axis("off")
    delta = aligned - raw
    upper = max(.01, np.percentile(np.abs(delta[gate]), 98)) if gate.any() else .01
    dif = panel(axes[1, 3], delta, "Fused minus original depth", cmap="RdBu_r", vmin=-upper, vmax=upper)
    fig.colorbar(view, cax=fig.add_subplot(grid[0, 4]), label="Depth (m)")
    fig.colorbar(dif, cax=fig.add_subplot(grid[1, 4]), label="Change (m)")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--tables", default="results/tables/direction_c_patch_fusion")
    parser.add_argument("--figures", default="results/figures/direction_c_patch_fusion")
    args = parser.parse_args()
    exp = PatchExperiment(ROOT / args.config)
    try:
        frozen_path = exp.output / "frozen_config.json"
        frozen = read_json(frozen_path)
        verification = read_json(exp.output / "verification.json")
        test_path, test_cache = exp.manifest("test")
        dev_path, dev_cache = exp.manifest("development")
        if (verification["status"] != "passed" or sha256(frozen_path) != test_cache["frozen_sha256"]
            or any(sha256(ROOT / path) != digest for path, digest in frozen["identity"].items())):
            raise ValueError("Render after the verified frozen test")
        tables, figures = ROOT / args.tables, ROOT / args.figures
        tables.mkdir(parents=True, exist_ok=True)
        figures.mkdir(parents=True, exist_ok=True)
        for path in exp.output.iterdir():
            if path.is_file() and path.suffix in (".json", ".csv"):
                shutil.copy2(path, tables / path.name)
        chosen = frozen["selected"]
        metadata = []
        for number, description in CASES.items():
            index = number - 1
            is_test = index in test_cache["indices"]
            prepared = exp.prepare(index, test_path if is_test else dev_path, test_cache if is_test else dev_cache)
            maps, gate, _, accepted = exp.maps(prepared, chosen["patch_count"], chosen["residual_max"])
            if is_test:
                saved = np.load(exp.output / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
                np.testing.assert_array_equal(maps["patch_aligned"], saved)
            shown = list(prepared)
            shown[5] = shown[5][:chosen["patch_count"]]
            tag = "Official test" if is_test else "Development illustration"
            filename = f"nyu_{number:04d}_crop_fusion.png"
            render(figures / filename, f"NYU #{number} | {description} | {tag}", shown, maps, gate, accepted)
            truth = prepared[1]
            masks = crop_masks(truth, exp.depth_cfg)
            scores = {method: all_scores(depth, truth, *masks)["boundary_absrel"] for method, depth in maps.items()}
            crop, valid, boundary, _ = masks
            metadata.append(dict(matlab_index=number, split=tag, description=description,
                attempted_boxes_y0_x0_y1_x1=shown[5].tolist(), accepted_patches_one_based=[i+1 for i in accepted],
                boundary_absrel=scores, truth_boundary_pixels=int(boundary.sum()),
                covered_truth_boundary_pixels=int((boundary & gate[crop][valid]).sum()), figure=filename))
        write_json(tables / "case_selection.json", metadata)
        print(f"Published {tables} and {figures}", flush=True)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

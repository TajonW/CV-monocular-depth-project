"""Plot fixed development cases and a test case ranked by recovered profiles."""

import argparse
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import write_json
from .render_direction_c import PILOT_ROIS, panel
from .rgb_edge_agreement import depth_jumps
from .run_direction_c import ROOT, read_json
from .run_direction_c_narrow_completion import CONFIG, NarrowExperiment, edge_positions, valid_jumps, variants


def recovered_profile(exp, truth, raw, gray, local, paired, bounds):
    crop, valid, _, _, _, references = exp.reference(truth, raw, gray)
    depth = np.clip(paired[crop], MIN_DEPTH, MAX_DEPTH)
    y0, y1, x0, x1 = bounds
    before = np.clip(local[crop], MIN_DEPTH, MAX_DEPTH)
    ratio = exp.cfg['depth_jump_ratio']
    tolerance = exp.cfg['match_tolerance_px']
    for vertical, (image, previous, mask, (pairs, one, _)) in enumerate(zip(
            (depth, depth.T), (before, before.T), (valid, valid.T), references, strict=True)):
        _, matched = edge_positions(valid_jumps(image, mask, ratio), pairs, tolerance)
        _, matched_before = edge_positions(valid_jumps(previous, mask, ratio), pairs, tolerance)
        y, a, b, sign = pairs
        recovered = one & matched & ~matched_before & (sign < 0)
        for row, left, right in zip(y[recovered], a[recovered], b[recovered], strict=True):
            if vertical:
                x, center = row + crop[1].start, (left + right + 1)//2 + crop[0].start
                if y0 <= center < y1 and x0 <= x < x1:
                    return True, int(x), int(center), True
            else:
                yy, center = row + crop[0].start, (left + right + 1)//2 + crop[1].start
                if y0 <= yy < y1 and x0 <= center < x1:
                    return False, int(yy), int(center), True
    return False, (y0 + y1)//2, (x0 + x1)//2, False


def false_jump_profile(exp, truth, raw, gray, local, paired):
    crop, _, _, _, texture, _ = exp.reference(truth, raw, gray)
    original = np.clip(local[crop], MIN_DEPTH, MAX_DEPTH)
    depth = np.clip(paired[crop], MIN_DEPTH, MAX_DEPTH)
    ratio = exp.cfg['depth_jump_ratio']
    candidates = []
    for vertical, (mask, before, after) in enumerate(zip(texture, depth_jumps(original, ratio),
                                                        depth_jumps(depth, ratio), strict=True)):
        y, x = np.nonzero(mask & ~before & after)
        if y.size:
            jumps = np.abs(depth[y + vertical, x + (1 - vertical)] - depth[y, x])
            index = int(jumps.argmax())
            candidates.append((float(jumps[index]), bool(vertical), int(y[index]), int(x[index])))
    _, vertical, y, x = max(candidates)
    y, x = y + crop[0].start, x + crop[1].start
    return (True, x, y) if vertical else (False, y, x)


def render(exp, matlab_id, settings, path, pilot, texture_failure=False):
    rgb, truth, raw, local, gray, candidates, *_ = exp.prepare(matlab_id - 1, not pilot)
    (_, single, _, _), (_, paired, filled, _) = variants(local, candidates, *settings)
    if pilot:
        x0, x1, y0, y1 = PILOT_ROIS[matlab_id]
        bounds = y0, y1, x0, x1
    else:
        bounds = (0, raw.shape[0], 0, raw.shape[1])
    if texture_failure:
        vertical, row, center = false_jump_profile(exp, truth, raw, gray, local, paired)
        recovered, profile_title = False, 'New jump on a flat reference region'
    else:
        vertical, row, center, recovered = recovered_profile(exp, truth, raw, gray, local, paired, bounds)
        profile_title = 'Recovered reference profile' if recovered else 'Reference profile'
    if not pilot:
        y, x = (center, row) if vertical else (row, center)
        bounds = max(0, y-34), min(raw.shape[0], y+35), max(0, x-47), min(raw.shape[1], x+48)
    y0, y1, x0, x1 = bounds
    roi = np.s_[y0:y1, x0:x1]
    shown_truth = np.where(np.isfinite(truth) & (truth > MIN_DEPTH) & (truth < MAX_DEPTH), truth, np.nan)
    color = np.nanpercentile(np.stack((shown_truth[roi], raw[roi])), [1, 99])
    style = dict(cmap='magma_r', vmin=color[0], vmax=max(color[0]+.05, color[1]))
    changed = filled & (paired != local)
    overlay = rgb[roi].copy()
    overlay[changed[roi]] = [66, 230, 250]

    fig, axes = plt.subplots(2, 4, figsize=(14, 6.8), layout='constrained')
    fig.suptitle(f'NYU #{matlab_id}  |  {"Development" if pilot else "Test"}  |  Anchored narrow edge completion', fontsize=15)
    panel(axes[0, 0], rgb[roi], 'RGB and selected profile')
    panel(axes[0, 1], overlay, 'Dual-RGB changes vs. local grayscale')
    color_data = panel(axes[0, 2], shown_truth[roi], 'Filled ground truth', **style)
    panel(axes[0, 3], raw[roi], 'Original UniDepthV2', **style)
    panel(axes[1, 0], local[roi], 'Local grayscale', **style)
    panel(axes[1, 1], single[roi], 'Single-side extrapolation', **style)
    panel(axes[1, 2], paired[roi], 'Dual-RGB completion', **style)
    fig.colorbar(color_data, ax=[axes[0, 2], axes[0, 3], *axes[1, :3]], label='Depth (m)', shrink=.7)

    axis = axes[1, 3]
    begin, end = max(y0 if vertical else x0, center-13), min(y1 if vertical else x1, center+14)
    positions = np.arange(begin, end)
    if vertical:
        sample = np.s_[begin:end, row]
        axes[0, 0].plot([row-x0]*2, [begin-y0, end-1-y0], color='#37e6fa', linewidth=1.7)
    else:
        sample = np.s_[row, begin:end]
        axes[0, 0].plot([begin-x0, end-1-x0], [row-y0]*2, color='#37e6fa', linewidth=1.7)
    for label, depth, line in [('Ground truth', shown_truth, 'k-'), ('Original', raw, 'C0--'),
                               ('Local grayscale', local, 'C1--'), ('Single-side', single, 'C2:'),
                               ('Dual RGB', paired, 'C3-')]:
        axis.plot(positions, depth[sample], line, linewidth=1.2, label=label)
    axis.set(xlabel='Row (px)' if vertical else 'Column (px)', ylabel='Depth (m)', title=profile_title)
    axis.grid(alpha=.2)
    axis.legend(fontsize=7)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return dict(matlab_index=matlab_id, split='development' if pilot else 'test',
                profile_axis='vertical' if vertical else 'horizontal', profile_row_or_column=row,
                profile_center=center, recovered_reference_profile=recovered,
                new_flat_texture_jump=texture_failure, comparison_pixels=int(changed[roi].sum()), figure=path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=CONFIG)
    args = parser.parse_args()
    exp = NarrowExperiment(ROOT / args.config)
    try:
        frozen = read_json(exp.output / 'frozen_config.json')['selected']
        settings = frozen['max_length_px'], frozen['alpha']
        directory = ROOT / 'results/figures/direction_c_narrow_completion'
        directory.mkdir(parents=True, exist_ok=True)
        cases = [render(exp, index, settings, directory / f'nyu_{index:04d}_development.png', True)
                 for index in PILOT_ROIS]
        with (exp.output / 'test_metrics.csv').open(newline='', encoding='utf-8') as stream:
            per_image = {(int(row['matlab_index']), row['method']): row for row in csv.DictReader(stream)}
        ranked, flat_failures = [], []
        for (index, method), row in per_image.items():
            if method != 'paired_rgb':
                continue
            local = per_image[index, 'local_rgb']
            single = per_image[index, 'single_side']
            recovered = int(row['recovered_foreground_pairs'])
            gain = recovered - int(local['recovered_foreground_pairs'])
            advantage = recovered - int(single['recovered_foreground_pairs'])
            if gain > 0:
                ranked.append((gain, advantage, -index))
            added = int(row['texture_jumps']) - int(local['texture_jumps'])
            if added > 0:
                flat_failures.append((added, -index))
        if ranked:
            _, _, negative_index = max(ranked)
            index = -negative_index
            cases.append(render(exp, index, settings, directory / f'nyu_{index:04d}_best_test_gain.png', False))
        if flat_failures:
            index = -max(flat_failures)[1]
            cases.append(render(exp, index, settings, directory / f'nyu_{index:04d}_test_texture_failure.png',
                                False, texture_failure=True))
        write_json(exp.output / 'figure_cases.json', cases)
    finally:
        exp.dataset.close()


if __name__ == '__main__':
    main()

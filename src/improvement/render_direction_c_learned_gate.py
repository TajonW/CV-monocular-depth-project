"""Plot the largest improvement and regression against the equal-budget uniform control."""

import argparse
import csv

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import write_json
from .render_direction_c import panel
from .run_direction_c import ROOT, crop_masks, read_json
from .run_direction_c_learned_gate import CONFIG, LearnedExperiment, load_models


def render(exp, index, label, manifest, models, directory, score):
    image = exp.prepare(index, manifest, test=True)
    uniform = exp.prediction(image, 'uniform_half')[0]
    learned, weight, _, _ = exp.prediction(image, 'learned_full', models['learned_full'])
    saved = np.load(exp.output / f'test_refined_depth/{index:06d}.npy', allow_pickle=False)
    np.testing.assert_array_equal(learned, saved)
    truth = image['truth']
    crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
    old_error, new_error = (np.abs(np.clip(depth[crop][valid], MIN_DEPTH, MAX_DEPTH)-gt)/gt
                            for depth in (uniform, learned))
    gains = np.full(truth.shape, np.nan, np.float32)
    gains[crop][valid] = old_error-new_error
    interest = np.zeros(valid.shape, dtype=np.float32)
    direction = 1 if label == 'improvement' else -1
    interest[valid] = np.where(boundary, np.maximum(direction*(old_error-new_error), 0), 0)
    smooth = cv2.boxFilter(interest, -1, (51, 51), normalize=False)
    row, col = np.unravel_index(smooth.argmax(), smooth.shape)
    row, col = int(row + crop[0].start), int(col + crop[1].start)
    top = int(np.clip(row-70, 0, truth.shape[0]-141))
    left = int(np.clip(col-100, 0, truth.shape[1]-201))
    roi = np.s_[top:top+141, left:left+201]
    gt_display = np.where(np.isfinite(truth) & (truth > MIN_DEPTH) & (truth < MAX_DEPTH), truth, np.nan)
    lo, hi = np.nanpercentile(np.stack((gt_display[roi], image['raw'][roi])), [2, 98])
    style = dict(cmap='magma_r', vmin=lo, vmax=max(hi, lo+.05))
    mask = np.zeros(truth.shape, dtype=np.float32)
    mask[crop][image['active']] = weight
    finite_gains = np.abs(gains[roi][np.isfinite(gains[roi])])
    differences = finite_gains[finite_gains > 0]
    limit = max(.001, float(np.percentile(differences, 98))) if differences.size else .001

    fig = plt.figure(figsize=(13.7, 6.2), layout='constrained')
    grid = fig.add_gridspec(3, 4, height_ratios=(1, 1, .065))
    axes = np.array([[fig.add_subplot(grid[i, j]) for j in range(4)] for i in range(2)])
    fig.suptitle(f'NYU #{index+1} | Largest test {label} vs. uniform control | Boundary AbsRel Δ {score:+.6f}', fontsize=15)
    panel(axes[0, 0], image['rgb'][roi], 'RGB crop')
    depth_view = panel(axes[0, 1], gt_display[roi], 'Filled ground truth', **style)
    weight_view = panel(axes[0, 2], mask[roi], 'Learned update weight', cmap='viridis', vmin=0, vmax=1)
    error_view = panel(axes[0, 3], gains[roi], 'AbsRel gain vs. uniform', cmap='RdBu', vmin=-limit, vmax=limit)
    for axis, title, depth in zip(axes[1], ('Original UniDepthV2', 'Full local grayscale', 'Uniform half', 'Learned selection'),
                                  (image['raw'], image['local'], uniform, learned), strict=True):
        panel(axis, depth[roi], title, **style)
    fig.colorbar(depth_view, cax=fig.add_subplot(grid[2, :2]), orientation='horizontal', label='Depth (m)')
    fig.colorbar(weight_view, cax=fig.add_subplot(grid[2, 2]), orientation='horizontal',
                 label='Update coefficient', ticks=[0, .25, .5, .75, 1])
    fig.colorbar(error_view, cax=fig.add_subplot(grid[2, 3]), orientation='horizontal',
                 label='AbsRel gain (positive = lower error)', ticks=np.linspace(-limit, limit, 5))
    path = directory / f'nyu_{index+1:04d}_{label}.png'
    fig.savefig(path, dpi=165)
    plt.close(fig)
    return dict(matlab_index=index+1, case=label, boundary_absrel_delta=score, center_row=row,
                center_col=col, figure=path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=CONFIG)
    args = parser.parse_args()
    exp = LearnedExperiment(ROOT / args.config)
    try:
        frozen = read_json(exp.output / 'frozen_config.json')
        models = load_models(exp, frozen)
        manifest = exp.read_manifest('test')
        with (exp.output / 'test_metrics.csv').open(newline='', encoding='utf-8') as stream:
            values = {(int(r['index_zero_based']), r['method']): float(r['boundary_absrel'])
                      for r in csv.DictReader(stream) if r['boundary_absrel']}
        deltas = [(values[int(index), 'learned_full']-values[int(index), 'uniform_half'], int(index))
                  for index in exp.test if (int(index), 'learned_full') in values]
        best, worst = min(deltas), max(deltas)
        directory = ROOT / 'results/figures/direction_c_learned_gate'
        directory.mkdir(parents=True, exist_ok=True)
        with threadpool_limits(limits=exp.cfg['threads']):
            cases = [render(exp, index, label, manifest, models, directory, delta)
                     for label, (delta, index) in zip(('improvement', 'regression'), (best, worst), strict=True)]
        write_json(exp.output / 'figure_cases.json', cases)
    finally:
        exp.dataset.close()


if __name__ == '__main__':
    main()

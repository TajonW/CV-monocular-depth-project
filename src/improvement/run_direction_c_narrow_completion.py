"""Validate and evaluate anchored foreground-strip completion on NYU Depth V2."""

import argparse
import csv
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import sha256, write_json
from .edge_refinement import guided_filter, mix
from .narrow_completion import proposals
from .narrow_depth_edges import narrow_pairs, signed_jumps
from .rgb_edge_agreement import gradient_ridges, texture_opportunities
from .run_direction_c import ROOT, boundary_weights, crop_masks, grayscale, read_json, write_rows
from .run_direction_c_multiscale import added_jumps
from .run_direction_c_rgb_agreement import Experiment, SCORES, all_scores

CONFIG = 'configs/direction_c_narrow_completion.yaml'
METHODS = ('baseline', 'local_rgb', 'single_side', 'paired_rgb')


def edge_positions(jumps, pairs, tolerance):
    y, a, b, sign = pairs
    offsets = np.arange(-tolerance, tolerance + 1)
    left = a[:, None] + offsets
    right = b[:, None] + offsets
    limit = jumps.shape[1]

    def matches(x, direction):
        return ((x >= 0) & (x < limit)
                & (jumps[y[:, None], x.clip(0, limit - 1)] == direction[:, None]))

    near_left = matches(left, sign)
    near_right = matches(right, -sign)
    both = np.min(np.where(near_left, left, limit), axis=1) < np.max(np.where(near_right, right, -1), axis=1)
    return near_left.any(axis=1) ^ near_right.any(axis=1), both


def valid_jumps(depth, valid, ratio):
    jumps = signed_jumps(np.where(valid, depth, 0), ratio)
    jumps[~(valid[:, :-1] & valid[:, 1:])] = 0
    return jumps


class NarrowExperiment(Experiment):
    def __init__(self, config):
        super().__init__(config)
        self.reference_dir = ROOT / self.cfg['multiscale_reference']
        paths = [Path(__file__), Path(__file__).with_name('narrow_completion.py'),
                 Path(__file__).with_name('narrow_depth_edges.py'), ROOT / 'src/metric/metrics.py',
                 self.reference_dir / 'test_metrics.csv']
        self.identity.update({p.relative_to(ROOT).as_posix(): sha256(p) for p in paths})

    def prepare(self, index, test):
        rgb, truth = self.dataset.get(index)
        raw = self.depth(index, test)
        start = perf_counter()
        gray = grayscale(rgb)
        weights = boundary_weights(raw, self.depth_cfg)
        guide = guided_filter(gray, raw, self.filter['radius'], self.filter['epsilon'])
        local = mix(raw, guide, self.filter['alpha'], weights)
        local_ms = 1000 * (perf_counter() - start)
        if test:
            saved = np.load(self.rgb_run / f'test_refined_depth/{index:06d}.npy', allow_pickle=False)
            np.testing.assert_array_equal(local, saved)
        start = perf_counter()
        candidates = proposals(raw, gray, self.cfg)
        proposal_ms = 1000 * (perf_counter() - start)
        return rgb, truth, raw, local, gray, candidates, local_ms, proposal_ms

    def reference(self, truth, raw, gray):
        crop, valid, boundary, gt = crop_masks(truth, self.depth_cfg)
        z = truth[crop]
        clipped = np.clip(raw[crop], MIN_DEPTH, MAX_DEPTH)
        ratio = self.cfg['depth_jump_ratio']
        gap = self.cfg['min_width_px'], self.cfg['max_width_px']
        tolerance = self.cfg['match_tolerance_px']
        references = []
        for target, original, mask in ((z, clipped, valid), (z.T, clipped.T, valid.T)):
            pairs = narrow_pairs(target, mask, ratio, *gap)
            one, both = edge_positions(valid_jumps(original, mask, ratio), pairs, tolerance)
            references.append((pairs, one, both))
        mag = gradient_ridges(gray, self.coordinates)[0]
        texture = texture_opportunities(z, valid, mag[crop], clipped, self.cfg['flat_truth_relative_range'],
                                        ratio, self.cfg['rgb_gradient_percentile'])
        return crop, valid, boundary, gt, texture, references

    def score(self, depth, truth, reference):
        crop, valid, boundary, gt, texture, references = reference
        scores = all_scores(depth, truth, crop, valid, boundary, gt)
        clipped = np.clip(depth[crop], MIN_DEPTH, MAX_DEPTH)
        totals = dict(narrow_pairs=0, original_one_side_pairs=0, original_foreground_one_side_pairs=0,
                      recovered_foreground_pairs=0, original_both_pairs=0, preserved_original_both=0,
                      total_both_pairs=0, target_interior_samples=0, target_interior_abs_error_m=0.0)
        for dd, z, vv, (pairs, one, both) in zip((clipped, clipped.T), (truth[crop], truth[crop].T),
                                                (valid, valid.T), references, strict=True):
            _, matched = edge_positions(valid_jumps(dd, vv, self.cfg['depth_jump_ratio']),
                                        pairs, self.cfg['match_tolerance_px'])
            y, a, b, sign = pairs
            target = one & (sign < 0)
            # Count every pixel inside each reference foreground profile, even if no update was made.
            error = np.where(vv, np.abs(dd - z), 0)
            prefix = np.pad(np.cumsum(error, axis=1, dtype=np.float64), ((0, 0), (1, 0)))
            yy, aa, bb = y[target], a[target], b[target]
            totals['narrow_pairs'] += len(y)
            totals['original_one_side_pairs'] += int(one.sum())
            totals['original_foreground_one_side_pairs'] += int(target.sum())
            totals['recovered_foreground_pairs'] += int((matched & target).sum())
            totals['original_both_pairs'] += int(both.sum())
            totals['preserved_original_both'] += int((matched & both).sum())
            totals['total_both_pairs'] += int(matched.sum())
            totals['target_interior_samples'] += int((bb - aa).sum())
            totals['target_interior_abs_error_m'] += float((prefix[yy, bb + 1] - prefix[yy, aa + 1]).sum())
        return dict(**scores, **totals, texture_pairs=sum(int(mask.sum()) for mask in texture),
                    texture_jumps=added_jumps(depth[crop], texture, self.cfg['depth_jump_ratio']))


def synthetic_check(cfg):
    raw = np.full((58, 86), 4.0, dtype=np.float32)
    gray = np.full_like(raw, 0.22)
    gray[6:29, 33:38] = 0.75
    gray[29, 32:38] = 0.75
    gray[30, 31:38] = 0.75
    gray[31:52, 30:38] = 0.75
    raw[6:29, 33:38] = 2.4
    for row, left in zip(range(29, 52), [32, 31] + [30]*21, strict=True):
        raw[row, left:38] = np.geomspace(4.0, 2.4, 38-left)
    gray[:, 57:62] = 0.8  # Visible stripe with no depth anchor.
    single, paired = proposals(raw, gray, cfg)
    weak, short = paired.apply(raw, 6, 1.0)
    output, mask = paired.apply(raw, 12, 1.0)
    one, _ = single.apply(raw, 12, 1.0)
    assert mask[38, 30] and not short[38, 30] and weak[38, 30] == raw[38, 30]
    np.testing.assert_allclose(output[34, 30:38], 2.4, atol=1e-6)
    assert one[34, 30] == raw[34, 30] and not mask[:, 56:64].any()
    np.testing.assert_array_equal(output[~mask], raw[~mask])
    horizontal, _ = proposals(raw.T, gray.T, cfg)[1].apply(raw.T, 12, 1.0)
    np.testing.assert_array_equal(horizontal.T, output)
    return dict(status='passed', recovered_widening_edge=True, length_limit_verified=True,
                no_texture_stripe_update=True, transpose_equivalent=True, outside_strip_exact=True)


def variants(local, candidates, length, alpha):
    for method, candidate in zip(METHODS[2:], candidates, strict=True):
        start = perf_counter()
        depth, mask = candidate.apply(local, length, alpha)
        elapsed = (perf_counter() - start) * 1000
        np.testing.assert_array_equal(depth[~mask], local[~mask])
        yield method, depth, mask, elapsed


def aggregate(rows):
    totals = {key: sum(row[key] for row in rows) for key in (
        'narrow_pairs', 'original_one_side_pairs', 'original_foreground_one_side_pairs',
        'recovered_foreground_pairs', 'original_both_pairs', 'preserved_original_both', 'total_both_pairs',
        'target_interior_samples', 'target_interior_abs_error_m', 'texture_pairs', 'texture_jumps',
        'changed_pixels_vs_local')}
    values = {key: float(np.mean([row[key] for row in rows])) for key in (
        *SCORES, 'changed_fraction', 'postprocess_ms')}
    return dict(images=len(rows), **values, **totals,
                recovery_rate=totals['recovered_foreground_pairs']/max(totals['original_foreground_one_side_pairs'], 1),
                original_both_retention=totals['preserved_original_both']/max(totals['original_both_pairs'], 1),
                foreground_depth_mae_m=totals['target_interior_abs_error_m']/max(totals['target_interior_samples'], 1),
                texture_rate=totals['texture_jumps']/max(totals['texture_pairs'], 1),
                p95_postprocess_ms=float(np.percentile([row['postprocess_ms'] for row in rows], 95)))


def evaluate(exp, ids, stage, settings):
    test = stage == 'test'
    tuning = stage == 'development'
    rows = []
    if test:
        save_dir = exp.output / 'test_refined_depth'
        save_dir.mkdir(exist_ok=True)
        with (exp.reference_dir / 'test_metrics.csv').open(newline='', encoding='utf-8') as stream:
            fields = ('narrow_pairs', 'retained_narrow_pairs', 'texture_jumps')
            prior = {(int(r['index_zero_based']), r['method']): r for r in csv.DictReader(stream)
                     if r['method'] in METHODS[:2]}
    for order, index in enumerate(ids, 1):
        index = int(index)
        _, truth, raw, local, gray, candidates, local_ms, proposal_ms = exp.prepare(index, test)
        reference = exp.reference(truth, raw, gray)
        variants_per_image = [(method, 0, 0., depth, None, time) for method, depth, time in (
            ('baseline', raw, 0.), ('local_rgb', local, local_ms))]
        for length, alpha in settings:
            variants_per_image.extend((method, length, alpha, depth, mask, local_ms + proposal_ms + elapsed)
                                      for method, depth, mask, elapsed in variants(local, candidates, length, alpha)
                                      if not tuning or method == 'paired_rgb')
        for method, length, alpha, depth, mask, elapsed in variants_per_image:
            metrics = exp.score(depth, truth, reference)
            if test and method in METHODS[:2]:
                old = prior[index, method]
                expected = tuple(int(old[key]) for key in fields)
                actual = metrics['narrow_pairs'], metrics['total_both_pairs'], metrics['texture_jumps']
                if actual != expected:
                    raise ValueError(f'Historical diagnostic mismatch for image {index+1}, {method}: {actual} != {expected}')
                np.testing.assert_allclose([metrics[k] for k in SCORES], [float(old[k]) for k in SCORES],
                                           rtol=1e-10, atol=1e-12)
            crop, valid, *_ = reference
            rows.append(dict(matlab_index=index+1, method=method, max_length_px=length, alpha=alpha,
                             **metrics, changed_fraction=float((depth[crop][valid] != raw[crop][valid]).mean()),
                             changed_pixels_vs_local=int(np.count_nonzero(depth[crop][valid] != local[crop][valid]))
                             if mask is not None else 0, proposed_pixels=int(mask[crop][valid].sum())
                             if mask is not None else 0, postprocess_ms=elapsed))
            if test and method == 'paired_rgb':
                path = save_dir / f'{index:06d}.npy'
                np.save(path, depth, allow_pickle=False)
                np.testing.assert_array_equal(np.load(path, allow_pickle=False), depth)
        if order % 50 == 0 or order == len(ids):
            print(f'{stage}: {order}/{len(ids)}', flush=True)
    return rows


def summarize(exp, stage, rows):
    keys = dict.fromkeys((row['method'], row['max_length_px'], row['alpha']) for row in rows)
    methods = [dict(method=method, max_length_px=length, alpha=alpha, **aggregate([
        row for row in rows if (row['method'], row['max_length_px'], row['alpha']) == (method, length, alpha)]))
        for method, length, alpha in keys]
    write_rows(exp.output / f'{stage}_metrics.csv', rows)
    write_rows(exp.output / f'{stage}_comparison.csv', methods)
    return methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('pilot', 'development', 'test'))
    parser.add_argument('--config', default=CONFIG)
    args = parser.parse_args()
    exp = NarrowExperiment(ROOT / args.config)
    try:
        exp.output.mkdir(parents=True, exist_ok=True)
        settings = list(product(exp.cfg['max_length_px'], exp.cfg['alpha']))
        if args.stage == 'pilot':
            write_json(exp.output / 'synthetic_checks.json', synthetic_check(exp.cfg))
            ids = list(dict.fromkeys(exp.design['curated_indices_zero_based'] + exp.design['random_pilot_indices_zero_based']))
            results = summarize(exp, 'pilot', evaluate(exp, ids, 'pilot', [settings[-1]]))
            write_json(exp.output / 'pilot_summary.json', dict(methods=results))
        elif args.stage == 'development':
            if read_json(exp.output / 'synthetic_checks.json')['status'] != 'passed':
                raise ValueError('Run synthetic verification first')
            rows = evaluate(exp, exp.design['tuning_indices_zero_based'], 'development', settings)
            grid = summarize(exp, 'development', rows)
            baseline = next(row for row in grid if row['method'] == 'local_rgb')
            choices = [row for row in grid if row['method'] == 'paired_rgb']
            budget = exp.cfg['max_absrel_increase']
            for row in choices:
                row['eligible'] = (row['absrel'] - baseline['absrel'] <= budget
                                   and row['texture_jumps'] <= baseline['texture_jumps'])
            eligible = [row for row in choices if row['eligible']]
            best = min(eligible or choices, key=lambda row: (
                -row['recovered_foreground_pairs'], row['foreground_depth_mae_m'], row['texture_jumps'],
                row['max_length_px'], row['alpha']))
            write_rows(exp.output / 'development_grid.csv', choices)
            frozen_setting = [(best['max_length_px'], best['alpha'])]
            validation = evaluate(exp, exp.design['validation_indices_zero_based'], 'validation', frozen_setting)
            validated = summarize(exp, 'validation', validation)
            write_json(exp.output / 'frozen_config.json', dict(config=exp.cfg, identity=exp.identity,
                       selected=best, within_development_budgets=bool(eligible), validation=validated))
            print(f'Frozen length and alpha: {frozen_setting[0]}', flush=True)
        else:
            frozen_path = exp.output / 'frozen_config.json'
            frozen = read_json(frozen_path)
            if frozen['identity'] != exp.identity or frozen['config'] != exp.cfg:
                raise ValueError('Inputs or protocol changed after development freeze')
            dataset_hash = sha256(Path(exp.dataset.file.filename))
            if dataset_hash != read_json(exp.baseline / 'manifest.json')['dataset_sha256']:
                raise ValueError('NYU dataset differs from Part 2')
            selected = frozen['selected']
            rows = evaluate(exp, exp.test, 'test', [(selected['max_length_px'], selected['alpha'])])
            result = summarize(exp, 'test', rows)
            if any(row['images'] != 654 for row in result) or len(result) != len(METHODS):
                raise ValueError('Official test is incomplete')
            write_json(exp.output / 'test_summary.json', dict(methods=result, frozen_sha256=sha256(frozen_path),
                       verification=dict(dataset_sha256=dataset_hash, prediction_maps_verified=654,
                                         baseline_scores_and_diagnostics_reproduced=True)))
    finally:
        exp.dataset.close()


if __name__ == '__main__':
    main()

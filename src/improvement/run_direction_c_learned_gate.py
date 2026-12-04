"""Train and evaluate learned local depth update ranking on official NYU splits."""

import argparse
import csv
import platform
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from src.metric.metrics import CROP, MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import sha256, write_json
from .edge_refinement import guided_filter, mix
from .learned_gate import FEATURE_NAMES, apply_weights, budget_weights, gains, gate_features, gradient, synthetic_checks
from .rgb_edge_agreement import depth_jumps, texture_opportunities
from .run_direction_c import ROOT, boundary_weights, crop_masks, grayscale, read_json, region_mean, write_rows
from .run_direction_c_rgb_agreement import SCORES, all_scores
from .run_direction_c_uncertainty import UncertaintyExperiment
from .uncertainty_refinement import uncertainty_rank

CONFIG = 'configs/direction_c_learned_gate.yaml'
LEARNED = ('learned_no_confidence', 'learned_full')
METHODS = ('baseline', 'local_rgb', 'uniform_half', 'confidence_rank', *LEARNED)
CROP_SLICE = np.s_[CROP[0]:CROP[1], CROP[2]:CROP[3]]


class LearnedExperiment(UncertaintyExperiment):
    def __init__(self, config):
        super().__init__(config)
        self.previous_metrics = ROOT / 'results/tables/direction_c_uncertainty/test_metrics.csv'
        paths = (Path(__file__), Path(__file__).with_name('learned_gate.py'), self.previous_metrics,
                 ROOT / 'src/metric/metrics.py', ROOT / 'src/improvement/uncertainty_refinement.py')
        self.identity.update({p.relative_to(ROOT).as_posix(): sha256(p) for p in paths})

    def prepare(self, index, manifest, test=False):
        rgb, truth = self.dataset.get(index)
        raw = self.depth(index, test)
        path = self.confidence_folder / f'confidence/{index:06d}.npy'
        if sha256(path) != manifest['confidence_hashes'][str(index)]:
            raise ValueError(f'Confidence digest mismatch: {path}')
        confidence = np.load(path, allow_pickle=False)
        if confidence.dtype != np.float32 or confidence.shape != raw.shape or not np.isfinite(confidence).all():
            raise ValueError(f'Invalid confidence array: {path}')

        start = perf_counter()
        gray = grayscale(rgb)
        weight = boundary_weights(raw, self.depth_cfg)
        proposal = guided_filter(gray, raw, self.filter['radius'], self.filter['epsilon'])
        local = mix(raw, proposal, self.filter['alpha'], weight)
        active = (weight[CROP_SLICE] > 0) & (raw[CROP_SLICE] > 0)
        delta = (local[CROP_SLICE] - raw[CROP_SLICE])[active]
        local_ms = (perf_counter() - start) * 1000
        if test:
            cached = np.load(self.rgb_run / f'test_refined_depth/{index:06d}.npy', allow_pickle=False)
            np.testing.assert_array_equal(cached, local)

        start = perf_counter()
        rgb_gradient = gradient(gray)
        features = gate_features(raw, local, gray, weight, CROP_SLICE, active, rgb_gradient)
        feature_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        conf_values = confidence[CROP_SLICE][active]
        ranks, _ = uncertainty_rank(conf_values)
        full = np.column_stack((features, ranks))
        conf_ms = (perf_counter() - start) * 1000
        return dict(rgb=rgb, truth=truth, raw=raw, local=local, active=active, delta=delta,
                    no_confidence=features, full=full, confidence=conf_values, texture_gradient=rgb_gradient[2],
                    local_ms=local_ms, feature_ms=feature_ms, conf_ms=conf_ms)

    def prediction(self, image, method, model=None):
        raw, delta, active = image['raw'], image['delta'], image['active']
        available = float(np.abs(delta).sum(dtype=np.float64))
        if method == 'baseline':
            return raw, np.zeros_like(delta), 0.0, 0.0
        if method == 'local_rgb':
            return image['local'], np.ones_like(delta), available, image['local_ms']
        start = perf_counter()
        fixed_ms = image['local_ms']
        fraction = self.cfg['update_fraction']
        if method == 'uniform_half':
            weights = np.full(delta.shape, fraction, dtype=np.float32)
        else:
            if method == 'confidence_rank':
                scores = image['confidence']
            else:
                features = image['full' if method == 'learned_full' else 'no_confidence']
                scores = model.predict(features) if features.size else np.empty(0)
                fixed_ms += image['feature_ms']
                if method == 'learned_full':
                    fixed_ms += image['conf_ms']
            weights = budget_weights(scores, delta, fraction, self.cfg['ramp_fraction'])
        depth, mass = apply_weights(raw, CROP_SLICE, active, delta, weights)
        elapsed = fixed_ms + (perf_counter() - start) * 1000
        target = available * fraction
        if abs(mass - target) > max(.0002, target * .00002):
            raise ValueError(f'Unequal update mass for {method}: {mass} vs {target}')
        return depth, weights, mass, elapsed

    def train_samples(self, ids, manifest):
        rng = np.random.default_rng(self.cfg['seed'])
        features, labels, group, weight = [], [], [], []
        for order, index in enumerate(ids, 1):
            image = self.prepare(index, manifest)
            truth = image['truth'][CROP_SLICE][image['active']]
            original = image['raw'][CROP_SLICE][image['active']]
            local = image['local'][CROP_SLICE][image['active']]
            eligible = np.flatnonzero(np.isfinite(truth) & (truth > MIN_DEPTH) & (truth < MAX_DEPTH))
            count = min(len(eligible), self.cfg['samples_per_image'])
            if count:
                sample = rng.choice(eligible, count, replace=False)
                features.append(image['full'][sample])
                labels.append(gains(original[sample], local[sample], truth[sample]))
                group.append(np.full(count, index))
                weight.append(np.full(count, self.cfg['samples_per_image'] / count))
            if order % 100 == 0 or order == len(ids):
                print(f'Training samples: {order}/{len(ids)} images', flush=True)
        return tuple(np.concatenate(items) for items in (features, labels, group, weight))

    def fit(self, samples, subset, method, leaves):
        features, labels, _, weights = samples
        end = features.shape[1] if method == 'learned_full' else len(FEATURE_NAMES)
        model = HistGradientBoostingRegressor(max_leaf_nodes=leaves, max_iter=self.cfg['max_iter'],
            learning_rate=self.cfg['learning_rate'], min_samples_leaf=self.cfg['min_samples_leaf'],
            l2_regularization=self.cfg['l2_regularization'], early_stopping=False, random_state=self.cfg['seed'])
        return model.fit(features[subset, :end], labels[subset], sample_weight=weights[subset])


def tune(exp, ids, manifest):
    samples = exp.train_samples(ids, manifest)
    rng = np.random.default_rng(exp.cfg['seed'])
    inner = rng.permutation(ids)[:exp.cfg['inner_validation_images']].tolist()
    training = ~np.isin(samples[2], inner)
    if set(samples[2][training]) & set(inner):
        raise ValueError('Internal validation image leakage')
    fitted = {(method, leaves): exp.fit(samples, training, method, leaves)
              for method in LEARNED for leaves in exp.cfg['max_leaf_nodes']}
    scores = {key: [] for key in fitted}
    for order, index in enumerate(inner, 1):
        image = exp.prepare(index, manifest)
        crop, valid, boundary, gt = crop_masks(image['truth'], exp.depth_cfg)
        for key, model in fitted.items():
            method, _ = key
            depth = exp.prediction(image, method, model)[0]
            error = np.abs(np.clip(depth[crop][valid].astype(np.float64), MIN_DEPTH, MAX_DEPTH) - gt) / gt
            if boundary.any():
                scores[key].append(region_mean(error, boundary))
        if order % 50 == 0 or order == len(inner):
            print(f'Internal selection: {order}/{len(inner)} images', flush=True)
    grid = [dict(method=method, max_leaf_nodes=leaves, boundary_absrel=float(np.mean(scores[method, leaves])))
            for method, leaves in fitted]
    selected = {method: min((row for row in grid if row['method'] == method),
                            key=lambda row: (row['boundary_absrel'], row['max_leaf_nodes']))['max_leaf_nodes']
                for method in LEARNED}
    for row in grid:
        row['selected'] = selected[row['method']] == row['max_leaf_nodes']
    write_rows(exp.output / 'development_grid.csv', grid)
    all_data = np.ones(samples[1].shape, dtype=bool)
    models = {method: exp.fit(samples, all_data, method, selected[method]) for method in LEARNED}
    details = dict(inner_validation_indices=inner, inner_training_indices=[i for i in ids if i not in set(inner)],
                   training_samples=len(samples[1]), training_images=len(np.unique(samples[2])),
                   positive_gains=int((samples[1] > 0).sum()), negative_gains=int((samples[1] < 0).sum()),
                   zero_gains=int((samples[1] == 0).sum()), max_leaf_nodes=selected)
    return models, details


def evaluate(exp, ids, manifest, stage, models):
    test = stage == 'test'
    rows = []
    if test:
        with exp.previous_metrics.open(newline='', encoding='utf-8') as stream:
            prior = {(int(r['index_zero_based']), r['method']): r for r in csv.DictReader(stream)}
        save_dir = exp.output / 'test_refined_depth'
        save_dir.mkdir(exist_ok=True)
    methods = METHODS if models else METHODS[:4]
    for order, index in enumerate(ids, 1):
        index = int(index)
        image = exp.prepare(index, manifest, test)
        raw, truth = image['raw'], image['truth']
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        ratio = exp.cfg['depth_jump_ratio']
        texture = texture_opportunities(truth[crop], valid, image['texture_gradient'][crop],
                    np.clip(raw[crop], MIN_DEPTH, MAX_DEPTH), exp.cfg['flat_truth_relative_range'], ratio,
                    exp.cfg['texture_gradient_percentile'])
        eligible_pairs = sum(int(mask.sum()) for mask in texture)
        available = float(np.abs(image['delta']).sum(dtype=np.float64))
        target = available * exp.cfg['update_fraction']
        for method in methods:
            depth, _, mass, elapsed = exp.prediction(image, method, models.get(method))
            clipped = np.clip(depth[crop], MIN_DEPTH, MAX_DEPTH)
            jumps = sum(int((a & b).sum()) for a, b in zip(texture, depth_jumps(clipped, ratio), strict=True))
            scores = all_scores(depth, truth, crop, valid, boundary, gt)
            if test and method in METHODS[:2]:
                old = prior[index, method]
                np.testing.assert_allclose([scores[key] for key in SCORES], [float(old[key]) for key in SCORES],
                                           rtol=1e-10, atol=1e-12)
                if jumps != int(old['new_texture_jumps']) or eligible_pairs != int(old['texture_pairs']):
                    raise ValueError(f'Historical texture diagnostic mismatch for {index+1}, {method}')
            if test and method == 'learned_full':
                path = save_dir / f'{index:06d}.npy'
                np.save(path, depth, allow_pickle=False)
                np.testing.assert_array_equal(np.load(path, allow_pickle=False), depth)
            rows.append(dict(index_zero_based=index, matlab_index=index+1, method=method, **scores,
                             texture_pairs=eligible_pairs, new_texture_jumps=jumps, available_update_m=available,
                             applied_update_m=mass, budget_error_m=abs(mass-target) if method in METHODS[2:] else 0.,
                             changed_fraction=float((depth[crop][valid] != raw[crop][valid]).mean()),
                             postprocess_ms=elapsed))
        if order % 50 == 0 or order == len(ids):
            print(f'{stage}: {order}/{len(ids)} images', flush=True)
    write_rows(exp.output / f'{stage}_metrics.csv', rows)
    comparison = []
    for method in methods:
        group = [row for row in rows if row['method'] == method]
        averages = {key: float(np.mean([r[key] for r in group if r[key] is not None])) for key in (
            *SCORES, 'changed_fraction', 'applied_update_m', 'postprocess_ms')}
        comparison.append(dict(method=method, images=len(group), **averages,
            new_texture_jumps=sum(r['new_texture_jumps'] for r in group),
            texture_pairs=sum(r['texture_pairs'] for r in group),
            max_budget_error_m=max(r['budget_error_m'] for r in group),
            p95_postprocess_ms=float(np.percentile([r['postprocess_ms'] for r in group], 95))))
    write_rows(exp.output / f'{stage}_comparison.csv', comparison)
    return comparison, rows


def pairwise(rows, seed):
    by_image = {(r['index_zero_based'], r['method']): r['boundary_absrel'] for r in rows}
    ids = sorted({r['index_zero_based'] for r in rows})
    rng = np.random.default_rng(seed)
    comparisons = []
    for method, reference in (('learned_full', 'uniform_half'), ('learned_full', 'confidence_rank'),
                              ('learned_full', 'learned_no_confidence'), ('learned_full', 'local_rgb'),
                              ('learned_no_confidence', 'uniform_half')):
        delta = np.array([by_image[i, method] - by_image[i, reference] for i in ids
                          if by_image[i, method] is not None and by_image[i, reference] is not None])
        bootstrap = delta[rng.integers(len(delta), size=(2000, len(delta)))].mean(axis=1)
        lo, hi = np.percentile(bootstrap, [2.5, 97.5])
        comparisons.append(dict(method=method, reference=reference, images=len(delta), mean_delta=float(delta.mean()),
                           ci95_low=float(lo), ci95_high=float(hi), improved=int((delta < 0).sum()),
                           tied=int((delta == 0).sum()), worsened=int((delta > 0).sum())))
    return comparisons


def load_models(exp, frozen):
    if frozen['identity'] != exp.frozen_identity() or frozen['config'] != exp.cfg or frozen['sklearn'] != sklearn.__version__:
        raise ValueError('Frozen sources, configuration or scikit-learn version changed')
    models = {}
    for method, digest in frozen['model_sha256'].items():
        path = exp.output / f'{method}.joblib'
        if sha256(path) != digest:
            raise ValueError(f'Frozen model digest mismatch: {path}')
        models[method] = joblib.load(path)
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('pilot', 'development', 'test'))
    parser.add_argument('--config', default=CONFIG)
    args = parser.parse_args()
    exp = LearnedExperiment(ROOT / args.config)
    try:
        exp.output.mkdir(parents=True, exist_ok=True)
        with threadpool_limits(limits=exp.cfg['threads']):
            if args.stage == 'pilot':
                manifest = exp.read_manifest('pilot')
                write_json(exp.output / 'synthetic_checks.json', synthetic_checks())
                comparison, _ = evaluate(exp, manifest['indices'], manifest, 'pilot', {})
                write_json(exp.output / 'pilot_summary.json', dict(methods=comparison))
            elif args.stage == 'development':
                if read_json(exp.output / 'synthetic_checks.json')['status'] != 'passed':
                    raise ValueError('Run pilot first')
                manifest = exp.read_manifest('development')
                models, selection = tune(exp, exp.design['tuning_indices_zero_based'], manifest)
                digest = {}
                for method, model in models.items():
                    path = exp.output / f'{method}.joblib'
                    joblib.dump(model, path, compress=3)
                    digest[method] = sha256(path)
                frozen = dict(identity=exp.frozen_identity(), config=exp.cfg, sklearn=sklearn.__version__,
                              opencv=cv2.__version__, numpy=np.__version__, processor=platform.processor(),
                              features=(*FEATURE_NAMES, 'confidence_percentile'), selection=selection, model_sha256=digest)
                write_json(exp.output / 'frozen_config.json', frozen)
                print(f"Frozen model sizes: {selection['max_leaf_nodes']}", flush=True)
                comparison, rows = evaluate(exp, exp.design['validation_indices_zero_based'], manifest, 'validation', models)
                write_json(exp.output / 'validation_summary.json', dict(methods=comparison, paired=pairwise(rows, exp.cfg['seed'])))
            else:
                frozen_path = exp.output / 'frozen_config.json'
                models = load_models(exp, read_json(frozen_path))
                manifest = exp.read_manifest('test')
                development = exp.read_manifest('development')
                if development['identity'] != manifest['identity'] or not (exp.output / 'validation_summary.json').is_file():
                    raise ValueError('Development validation or inference provenance mismatch')
                dataset_hash = sha256(Path(exp.dataset.file.filename))
                if dataset_hash != manifest['identity']['dataset_sha256']:
                    raise ValueError('NYU dataset digest mismatch')
                comparison, rows = evaluate(exp, exp.test, manifest, 'test', models)
                if len(rows) != 654 * len(METHODS) or any(r['images'] != 654 for r in comparison):
                    raise ValueError('Official test is incomplete')
                write_json(exp.output / 'test_summary.json', dict(methods=comparison, paired=pairwise(rows, exp.cfg['seed']),
                    frozen_sha256=sha256(frozen_path), verified_prediction_maps=654,
                    dataset_sha256=dataset_hash, reference_scores_and_texture_reproduced=True))
    finally:
        exp.dataset.close()


if __name__ == '__main__':
    main()

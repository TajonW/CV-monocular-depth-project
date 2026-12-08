"""Score a development-only 2x2 design for fixed scale and frozen Direction C."""

import argparse
from collections import defaultdict
import hashlib
import io
import logging
from pathlib import Path
import platform
from statistics import mean, median
from time import perf_counter

import cv2
import h5py
import numpy as np
import scipy
from scipy.io import loadmat

from src.improvement import run_direction_c as dc
from src.improvement import run_smith_scale_calibration as pilot
from src.metric.data import NYU
from src.metric.metrics import CROP, MAX_DEPTH, MIN_DEPTH, evaluate_image


ROOT = pilot.ROOT
BASE = ROOT / "outputs/smith_scale_calibration"
PREVIOUS = BASE / "nyu_dev_optimization_v1"
OUTPUT = BASE / "nyu_dev_scale_direction_c_v1"
OLD = ROOT.parent / "CV-monocular-depth-project-3"
FREEZE_PATH = ROOT / "results/tables/direction_c/frozen_config.json"
HISTORICAL_SPLIT = ROOT / "results/tables/direction_c/development_split.json"
COHORTS = {"cv": 240, "final": 30}
ARM_NAMES = {"A": "raw", "B": "scale", "C": "local_gray", "D": "scale_then_local_gray"}
METHODS = ("absrel", "rmse", "delta1", "boundary_absrel", "nonboundary_absrel")
CONTRASTS = {"D-B": ("D", "B"), "D-C": ("D", "C"), "B-A": ("B", "A"), "C-A": ("C", "A")}
PARAMS = {"radius": 4, "epsilon": 0.0001, "alpha": 0.5}
SETTINGS = {"prediction_stride": 4, "prediction_jump": 0.05, "prediction_expansion": 3,
            "gt_jump_ratio": 1.10, "gt_expansion": 3}
SCALE = 0.94
SEED, DRAWS = 3208, 10000
LOG = logging.getLogger(__name__)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(previous, old):
    split = pilot.read_rows(previous / "split.csv")
    official = set(map(int, loadmat(old / "data/nyu/splits.mat", variable_names=["trainNdxs"])["trainNdxs"].ravel()))
    mapping = {int(r["matlab_id"]): r for r in split}
    cache = pilot.read_rows(previous / "development_prediction_manifest.csv")
    cache_by_id = {int(r["matlab_id"]): r for r in cache}
    chosen = {i: r for i, r in mapping.items() if r["role"] in COHORTS}
    if len(mapping) != len(split) or len(official) != 795 or official != set(mapping):
        raise ValueError("Input split is not exactly the official development set")
    if len(cache_by_id) != len(cache) or set(cache_by_id) != set(chosen):
        raise ValueError("CPU cache manifest does not cover exactly the selected IDs")
    for group in COHORTS:
        if sum(r["role"] == group for r in chosen.values()) != COHORTS[group]:
            raise ValueError(f"Wrong image count in {group}")
    if ({r["scene"] for r in chosen.values() if r["role"] == "cv"} &
            {r["scene"] for r in chosen.values() if r["role"] == "final"}):
        raise ValueError("Comparison and held-out scale scenes overlap")
    approved_sources = {"nyu_dev_sceneholdout_v1", "nyu_dev_60x60_v1", "new_cpu_fp32"}
    all_paths = set()
    for i, r in cache_by_id.items():
        path = Path(r["path"]).resolve()
        if (r["source"] not in approved_sources or path.name != f"nyu_{i-1:04d}.npy"
                or "test654" in str(path).lower() or path in all_paths):
            raise ValueError(f"Unexpected CPU map source for {i}")
        all_paths.add(path)
    return mapping, chosen, cache_by_id


def overlap(mapping, chosen):
    historical = pilot.read_json(HISTORICAL_SPLIT)
    cohorts = {name: {i + 1 for i in historical[f"{name}_indices_zero_based"]}
               for name in ("tuning", "validation")}
    if (len(cohorts["tuning"]) != 600 or len(cohorts["validation"]) != 195
            or set.union(*cohorts.values()) != set(mapping) or set.intersection(*cohorts.values())):
        raise ValueError("Direction C historical development partition differs from official IDs")
    rows = []
    layers = {}
    for group in COHORTS:
        group_ids = {i for i, r in chosen.items() if r["role"] == group}
        scenes = {mapping[i]["scene"] for i in group_ids}
        layers[group] = {}
        for name, ids in cohorts.items():
            common_ids = sorted(group_ids & ids)
            common_scenes = sorted(scenes & {mapping[i]["scene"] for i in ids})
            layers[group][name] = dict(images=len(common_ids), scene_groups=len(common_scenes),
                                       matlab_ids=common_ids, scenes=common_scenes)
        for i in sorted(group_ids):
            row = mapping[i]
            rows.append(dict(matlab_id=i, cohort=group, scene=row["scene"],
                             direction_c_prior_role="tuning" if i in cohorts["tuning"] else "validation",
                             scene_in_tuning=row["scene"] in layers[group]["tuning"]["scenes"],
                             scene_in_validation=row["scene"] in layers[group]["validation"]["scenes"]))
    return layers, rows


def freeze(previous, output):
    original = pilot.read_json(FREEZE_PATH)
    if original["filter"] != PARAMS or any(original["settings"][k] != v for k, v in SETTINGS.items()):
        raise ValueError("Pinned Direction C filter or candidate band settings differ")
    for relative, expected in original["identity"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Frozen Direction C source differs: {relative}")
    config = dict(scale=SCALE, arms=ARM_NAMES, direction_c_filter=PARAMS, direction_c_bands=SETTINGS,
        direction_c_source_sha256=original["identity"], crop=list(CROP), valid_gt="finite and strictly (0.001,10) m",
        clip_after_all_transforms=[MIN_DEPTH, MAX_DEPTH], grouping=COHORTS, aggregation="image-equal mean",
        dtype_protocol="Keep the original FP32 map in A and C. Compute 0.94 times raw in FP64 as previously scored. "
                       "Pass that exact scaled FP64 map into the same frozen local branch for D. "
                       "Use the original FP32 RGB guide and mask operations in both local arms.",
        case_rule="Use the 240-image cohort. Take the upper middle row sorted by (D-B boundary delta, MATLAB ID) "
                  "among boundary gains with D whole-image AbsRel below A, and among boundary regressions separately.",
        input_sha256={name: sha(previous / name) for name in (
            "split.csv", "development_prediction_manifest.csv", "cv_per_image.csv", "final_per_image.csv")},
        historical_split_sha256=sha(HISTORICAL_SPLIT),
        bootstrap=dict(seed=SEED, draws=DRAWS, generator="PCG64", unit="paired capture scene",
                       statistic="Image-equal paired mean, weighted by image counts of sampled scene clusters"),
        software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      h5py=h5py.__version__, opencv=cv2.__version__, opencv_threads=1))
    pilot.write_json(output / "frozen_config.json", config)


def load_prediction(record):
    blob = Path(record["path"]).read_bytes()
    if hashlib.sha256(blob).hexdigest() != record["sha256"]:
        raise ValueError(f"CPU prediction hash mismatch for {record['matlab_id']}")
    return pilot.check_prediction(np.load(io.BytesIO(blob), allow_pickle=False))


def previous_baseline(previous, chosen):
    refs = {}
    for role in COHORTS:
        name = "cv_per_image.csv" if role == "cv" else "final_per_image.csv"
        for row in pilot.read_rows(previous / name):
            if row["method"] not in ("raw", "fixed094"):
                continue
            i = int(row["matlab_id"])
            arm = "A" if row["method"] == "raw" else "B"
            key = (i, arm)
            if (chosen[i]["role"] != role or row["scene"] != chosen[i]["scene"] or key in refs
                    or float(row["scale"]) != (1 if arm == "A" else SCALE) or float(row["offset_m"]) != 0):
                raise ValueError(f"Prior reference does not match {key}")
            refs[key] = row
    if set(refs) != {(i, arm) for i in chosen for arm in ("A", "B")}:
        raise ValueError("Previous A/B coverage is incomplete")
    return refs


def local(depth, guide):
    weights = dc.boundary_weights(depth, SETTINGS)
    filtered = dc.guided_filter(guide, depth, PARAMS["radius"], PARAMS["epsilon"])
    output = dc.mix(depth, filtered, PARAMS["alpha"], weights)
    if not np.array_equal(output[weights == 0], depth[weights == 0]):
        raise ValueError("Local branch changed an out-of-support pixel")
    return output, weights


def mask_signature(crop_valid, gt_band):
    payload = np.packbits(crop_valid).tobytes() + np.packbits(gt_band).tobytes()
    return hashlib.sha256(payload).hexdigest()


def score(previous, old, chosen, cache, output):
    refs = previous_baseline(previous, chosen)
    rows, diagnostics = [], []
    diffs = {arm: {m: 0.0 for m in METHODS[:3]} for arm in ("A", "B")}
    start = perf_counter()
    dataset = NYU(old / "data/nyu/nyu_depth_v2_labeled.mat")
    try:
        for i, item in chosen.items():
            rgb, truth = dataset.get(i - 1)
            a = load_prediction(cache[i])
            b = SCALE * a.astype(np.float64)
            guide = dc.grayscale(rgb)
            c, support_c = local(a, guide)
            d, support_d = local(b, guide)
            crop, valid, edge, gt = dc.crop_masks(truth, SETTINGS)
            count = dict(valid_pixels=int(valid.sum()), boundary_pixels=int(edge.sum()),
                         nonboundary_pixels=int((~edge).sum()))
            sig = mask_signature(valid, edge)
            for arm, pred in zip(ARM_NAMES, (a, b, c, d), strict=True):
                full = evaluate_image(pred, truth)
                if full["valid_pixels"] != count["valid_pixels"]:
                    raise ValueError(f"Inconsistent GT masks for {i} {arm}")
                if arm in ("A", "B"):
                    ref = refs[i, arm]
                    for m in METHODS[:3]:
                        diffs[arm][m] = max(diffs[arm][m], abs(full[m] - float(ref[m])))
                    if any(x > 1e-12 for x in diffs[arm].values()) or any(
                        full[k] != int(ref[k]) for k in ("valid_pixels", "pred_clipped_low", "pred_clipped_high")
                    ):
                        raise ValueError(f"Prior {arm} scores do not reproduce for MATLAB ID {i}: {diffs[arm]}")
                error = dc.relative_errors(pred, crop, valid, gt)
                rows.append(dict(matlab_id=i, cohort=item["role"], scene=item["scene"], arm=arm,
                                 **full, boundary_absrel=dc.region_mean(error, edge),
                                 nonboundary_absrel=dc.region_mean(error, ~edge),
                                 boundary_pixels=count["boundary_pixels"], nonboundary_pixels=count["nonboundary_pixels"],
                                 gt_mask_sha256=sig))
            reversed_order = c.astype(np.float64) * SCALE
            error = np.abs(d - reversed_order)
            diagnostics.append(dict(matlab_id=i, cohort=item["role"], scene=item["scene"],
                candidate_pixels_c=int(np.count_nonzero(support_c)), candidate_pixels_d=int(np.count_nonzero(support_d)),
                different_support_pixels=int(np.count_nonzero((support_c != 0) != (support_d != 0))),
                different_weight_pixels=int(np.count_nonzero(support_c != support_d)),
                max_depth_delta_m=float(error.max()), mean_depth_delta_m=float(error.mean())))
    finally:
        dataset.close()
    pilot.write_rows(output / "per_image.csv", rows)
    pilot.write_rows(output / "order_diagnostic.csv", diagnostics)
    return rows, diagnostics, diffs, perf_counter() - start


def statistics(values, scenes, higher):
    d = np.array(values)
    groups = defaultdict(list)
    for scene, value in zip(scenes, values, strict=True):
        groups[scene].append(value)
    sums = np.array([sum(groups[s]) for s in sorted(groups)])
    counts = np.array([len(groups[s]) for s in sorted(groups)])
    rng = np.random.default_rng(SEED)
    samples = rng.integers(len(counts), size=(DRAWS, len(counts)))
    means = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    oriented = -d if higher else d
    return dict(images=len(values), scenes=len(counts), mean=mean(values), median=median(values),
                wins=int((oriented < 0).sum()), losses=int((oriented > 0).sum()), ties=int((d == 0).sum()),
                ci_lo=float(lo), ci_hi=float(hi))


def summarize(rows, diagnostics, output):
    group_table, pair_table, scene_table, cases = [], [], [], {}
    for group in COHORTS:
        by_id = defaultdict(dict)
        for r in rows:
            if r["cohort"] == group:
                by_id[r["matlab_id"]][r["arm"]] = r
        for arm in ARM_NAMES:
            for metric in METHODS:
                values = [arms[arm][metric] for arms in by_id.values() if arms[arm][metric] is not None]
                group_table.append(dict(cohort=group, arm=arm, metric=metric, images=len(values), mean=mean(values)))
        for label in (*CONTRASTS, "interaction"):
            for metric in METHODS:
                grouped = defaultdict(list)
                values, scenes = [], []
                for arms in by_id.values():
                    if any(arms[a][metric] is None for a in ARM_NAMES):
                        continue
                    if label == "interaction":
                        value = (arms["D"][metric] - arms["B"][metric]) - (arms["C"][metric] - arms["A"][metric])
                    else:
                        a, b = CONTRASTS[label]
                        value = arms[a][metric] - arms[b][metric]
                    scene = arms["A"]["scene"]
                    values.append(value)
                    scenes.append(scene)
                    grouped[scene].append(value)
                pair_table.append(dict(cohort=group, contrast=label, metric=metric,
                                       **statistics(values, scenes, higher=metric == "delta1")))
                scene_table.extend(dict(cohort=group, contrast=label, metric=metric, scene=scene,
                                        images=len(v), delta_mean=mean(v)) for scene, v in sorted(grouped.items()))
        if group == "cv":
            for name in ("improvement", "regression"):
                pool = []
                for i, arms in by_id.items():
                    if arms["D"]["boundary_absrel"] is None:
                        continue
                    delta = arms["D"]["boundary_absrel"] - arms["B"]["boundary_absrel"]
                    if ((name == "improvement" and delta < 0 and arms["D"]["absrel"] < arms["A"]["absrel"])
                            or (name == "regression" and delta > 0)):
                        pool.append((delta, i))
                delta, i = sorted(pool)[len(pool) // 2]
                cases[name] = dict(matlab_id=i, boundary_delta_d_minus_b=delta, pool_images=len(pool), arms=by_id[i])
    pilot.write_rows(output / "by_cohort.csv", group_table)
    pilot.write_rows(output / "paired.csv", pair_table)
    pilot.write_rows(output / "by_scene.csv", scene_table)
    pilot.write_json(output / "cases.json", cases)
    return {g: dict(images=COHORTS[g],
                   max_order_delta_m=max(r["max_depth_delta_m"] for r in diagnostics if r["cohort"] == g),
                   mean_order_delta_m=mean(r["mean_depth_delta_m"] for r in diagnostics if r["cohort"] == g),
                   different_support_pixels=sum(r["different_support_pixels"] for r in diagnostics if r["cohort"] == g),
                   different_weight_pixels=sum(r["different_weight_pixels"] for r in diagnostics if r["cohort"] == g))
            for g in COHORTS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=PREVIOUS)
    parser.add_argument("--old-clone", type=Path, default=OLD)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(filename=args.output / "run.log", encoding="utf-8", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    cv2.setNumThreads(1)
    start = perf_counter()
    try:
        freeze(args.previous, args.output)
        LOG.info("Wrote frozen design and input/source hashes before scoring.")
        mapping, chosen, cache = load_manifest(args.previous, args.old_clone)
        overlap_summary, overlap_rows = overlap(mapping, chosen)
        pilot.write_rows(args.output / "overlap_by_image.csv", overlap_rows)
        pilot.write_json(args.output / "direction_c_overlap.json", overlap_summary)
        rows, diagnostic, deviations, score_seconds = score(args.previous, args.old_clone, chosen, cache, args.output)
        order = summarize(rows, diagnostic, args.output)
        pilot.write_json(args.output / "summary.json",
                         dict(images=len(chosen), rows=len(rows), max_absdiff_from_prior_ab=deviations,
                              order_diagnostic=order, score_seconds=score_seconds, elapsed_seconds=perf_counter()-start))
    except Exception:
        LOG.exception("Run failed")
        raise
    LOG.info("Scored %s rows. Prior A/B discrepancies: %s. Elapsed %.2f seconds.",
             len(rows), deviations, perf_counter() - start)
    print(f"Scored {len(rows)} rows in {perf_counter()-start:.2f}s: {args.output}", flush=True)


if __name__ == "__main__":
    main()


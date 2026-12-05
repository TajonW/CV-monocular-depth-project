"""Freeze NYU optimization design and prepare its development-only CPU inputs."""

import argparse
from collections import Counter
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from src.improvement import run_smith_scale_calibration as pilot
from src.improvement.run_smith_scene_holdout import choose_samples, scene_groups
from src.metric.data import NYU


ROOT = pilot.ROOT
BASE = ROOT / "outputs/smith_scale_calibration"
PREVIOUS = BASE / "nyu_dev_60x60_v1"
HOLDOUT = BASE / "nyu_dev_sceneholdout_v1"
DEFAULT = BASE / "nyu_dev_optimization_v1"
OLD = ROOT.parent / "CV-monocular-depth-project-3"
FOLDS = 5
FIXED_SCALE = 0.94
SINGLE = [i / 200 for i in range(170, 221)]
AFFINE = [(a / 100, b / 100) for a in range(88, 105, 2) for b in range(-10, 11, 5)]
CONFIG = {
    "dev_only": True, "assignment_seed": 3206, "folds": FOLDS,
    "final_rule": "Take all capture groups absent from both historical scale experiments. Draw one ID uniformly per sorted group with PCG64. Reserve their other image IDs from CV.",
    "cv_rule": "Use the 240 historical development IDs; all other eligible images are outside this pilot. Shuffle sorted capture groups with seed 3206, then add each entire group to the currently smallest fold by image count, breaking ties by fold number.",
    "frozen_baseline_scale": FIXED_SCALE,
    "candidate_order": ["single", "affine", "ridge"],
    "single_grid": SINGLE, "affine_grid": [list(x) for x in AFFINE],
    "fit_rule": "Single and affine minimize equal-image AbsRel on training folds, applying scale or affine before clipping. Ties prefer closest to (0.94,0) by |a-0.94|+|b|, then smaller a and b.",
    "ridge": {"features": ["log full-map median", "(P90-P10)/median of full raw map"],
              "targets": "Per-training-image minimum-AbsRel scale on single grid",
              "standardization": "Training feature mean and population SD, with unit fallback for near-constant features",
              "penalty": 1.0, "penalty_intercept": True,
              "loss": "Mean squared centered-scale error plus penalty times squared coefficient norm. All coefficients, including intercept, shrink toward the fixed baseline.",
              "scale_range": [0.88, 1.04]},
    "protocol": {"crop": [45, 471, 41, 601], "gt": "filled depths, finite, strictly (0.001,10) m",
                 "clip_after_transform_m": [0.001, 10], "metrics": "Per-image AbsRel, RMSE, delta1; equal image mean"},
    "selection": {"min_absrel_gain_vs_fixed": 0.00025, "min_winning_folds": 4,
                  "max_rmse_increase_m": 0.001, "max_delta1_drop": 0.001,
                  "max_additional_absrel_worst_vs_fixed": 0.030,
                  "max_raw_loss_p95_increase": 0.002,
                  "fewer_regressions_vs_raw": True, "cluster_interval_upper_below_zero": True,
                  "simplicity_tolerance": 0.0002,
                  "final_acceptance": "Apply the same gates without fold counts. Keep fixed 0.94 if there is no candidate or the sole candidate fails. Do not retune."},
    "bootstrap": {"seed": 3207, "draws": 10000, "unit": "paired capture scene",
                  "statistic": "Equal-image mean candidate minus reference AbsRel using all paired images in resampled scenes"},
}


def design(old):
    dataset = NYU(old / "data/nyu/nyu_depth_v2_labeled.mat")
    try:
        _, _, historic_draw, development = choose_samples(old, dataset)
        records, groups = scene_groups(dataset.file, development)
    finally:
        dataset.close()
    tune = pilot.read_json(PREVIOUS / "tune_ids.json")
    validation = pilot.read_json(PREVIOUS / "validation_ids.json")
    prior_holdout = pilot.read_json(HOLDOUT / "sample_ids.json")
    if prior_holdout != [r["matlab_id"] for r in historic_draw]:
        raise ValueError("Historical holdout draw no longer matches")
    cohorts = {"first_tune": set(tune), "first_validation": set(validation), "scene_holdout": set(prior_holdout)}
    cv_ids = set.union(*cohorts.values())
    by_scene = {}
    for image_id in sorted(cv_ids):
        by_scene.setdefault(records[image_id]["scene"], []).append(image_id)
    fresh = sorted(set(groups) - set(by_scene))
    if not fresh:
        raise ValueError("No independent development capture groups")
    rng = np.random.default_rng(CONFIG["assignment_seed"])
    final = {scene: groups[scene][int(rng.integers(len(groups[scene])))]["matlab_id"] for scene in fresh}
    fold_sizes = [0] * FOLDS
    fold_by_scene = {}
    for scene in rng.permutation(sorted(by_scene)).tolist():
        fold = min(range(FOLDS), key=fold_sizes.__getitem__)
        fold_by_scene[scene] = fold
        fold_sizes[fold] += len(by_scene[scene])

    assignment = []
    for i, record in records.items():
        scene = record["scene"]
        flags = " ".join(name for name, ids in cohorts.items() if i in ids)
        role = "cv" if i in cv_ids else "outside_pilot"
        if scene in final:
            role = "final" if i == final[scene] else "reserved_final_scene"
        assignment.append(dict(**record, prior_cohort=flags, role=role,
                               fold=fold_by_scene[scene] if role == "cv" else ""))
    exclusions = [dict(scene=scene, used_development_ids=ids, total_development_ids=len(groups[scene]))
                  for scene, ids in sorted(by_scene.items())]
    plan = {**CONFIG, "counts": dict(official_development=len(records), cv_images=len(cv_ids),
                                    cv_scenes=len(by_scene), cv_fold_images=fold_sizes,
                                    final_images=len(final), final_scenes=len(fresh),
                                    final_scene_official_images=sum(len(groups[scene]) for scene in fresh),
                                    exploratory_final=len(fresh) < 40),
            "source_commit": "bb4af49e9dff285e068d73272f65aef55434cec7"}
    return plan, assignment, exclusions


def prepare(old, output):
    start = perf_counter()
    plan, rows, exclusions = design(old)
    if pilot.read_json(output / "frozen_config.json") != plan or (
        pilot.read_rows(output / "split.csv") != [{k: str(v) for k, v in row.items()} for row in rows]
        or pilot.read_json(output / "excluded_prior_scenes.json") != exclusions
    ):
        raise ValueError("Frozen split/configuration differs from deterministic draw")
    cv, final = ([row["matlab_id"] for row in rows if row["role"] == key] for key in ("cv", "final"))
    entries = {}
    for root in (PREVIOUS, HOLDOUT):
        for row in pilot.read_rows(root / "prediction_cache.csv"):
            i = int(row["matlab_id"])
            path = root / row["path"]
            if i not in cv or i in entries or Path(row["path"]).name != f"nyu_{i-1:04d}.npy":
                raise ValueError(f"Unexpected prior cache entry {i}")
            entries[i] = dict(matlab_id=i, source=root.name, path=str(path.resolve()), sha256=row["sha256"])
    if set(entries) != set(cv):
        raise ValueError("Historical cache manifests do not cover the frozen CV cohort")
    legacy = pilot.load_legacy(old)
    provenance, old15 = pilot.old_cache_index(old, legacy, {r["matlab_id"] for r in rows})
    hits = sorted(set(final) & old15.keys())
    print(f"Development-only split: {len(cv)} cached CV images, {len(final)} final images, {len(hits)} old dev15 hits.", flush=True)
    ds = NYU(old / "data/nyu/nyu_depth_v2_labeled.mat")
    try:
        _, stats = pilot.cache_predictions(output, old, legacy, ds, {"final": final}, old15, provenance)
    finally:
        ds.close()
    for row in pilot.read_rows(output / "prediction_cache.csv"):
        i = int(row["matlab_id"])
        entries[i] = dict(matlab_id=i, source=row["source"], path=str((output / row["path"]).resolve()),
                          sha256=row["sha256"])
    pilot.write_rows(output / "development_prediction_manifest.csv", [entries[i] for i in cv + final])
    pilot.write_json(output / "cache_provenance.json", {"cv_reused": len(cv), "final_reused": hits, "final": stats,
        "model": {k: provenance[k] for k in ("model", "model_revision", "upstream_commit", "device", "precision",
                                             "weight_sha256", "config_sha256", "cpu_threads", "versions")},
        "elapsed_seconds": perf_counter() - start})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "cache"))
    parser.add_argument("--old-clone", type=Path, default=OLD)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", GIT_OPTIONAL_LOCKS="0")
    output, old = args.output.resolve(), args.old_clone.resolve()
    if args.stage == "plan":
        plan, rows, exclusions = design(old)
        output.mkdir(parents=True, exist_ok=False)
        pilot.write_json(output / "frozen_config.json", plan)
        pilot.write_rows(output / "split.csv", rows)
        pilot.write_json(output / "excluded_prior_scenes.json", exclusions)
        print(plan["counts"], flush=True)
    else:
        prepare(old, output)


if __name__ == "__main__":
    main()


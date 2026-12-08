"""Recompute the Part 3 snapshot statistics using tracked files only."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from . import verify_smith_fixed_nyu as fixed
from . import verify_smith_optimization as optimization
from . import verify_smith_scale_direction_c as combination


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results/tables/part3_smith"
METRICS = ("absrel", "rmse", "delta1")
BASELINE = ("baseline", "calibrated")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(value, expected):
    np.testing.assert_allclose(value, expected, atol=1e-12, rtol=0)


def signed_stats(deltas):
    return dict(mean=mean(deltas), median=median(deltas), wins=sum(d < 0 for d in deltas),
                losses=sum(d > 0 for d in deltas), ties=sum(d == 0 for d in deltas))


def development(root):
    first = root / "nyu_dev_60x60_v1"
    holdout = root / "nyu_dev_sceneholdout_v1"
    first_plan = fixed.load_json(first / "plan.json")
    prior = {g: fixed.load_json(first / f"{g}_ids.json") for g in ("tune", "validation")}
    require(len(prior["tune"]) == len(prior["validation"]) == 60
            and len(set(prior["tune"] + prior["validation"])) == 120, "Initial draw differs")
    grid = fixed.rows(first / "tune_grid.csv")
    scales = [float(r["scale"]) for r in grid]
    require(scales == first_plan["candidate_scales"] and len(scales) == 121 and 1.0 in scales,
            "Unexpected tuning grid")
    scores = {float(r["scale"]): float(r["mean_absrel"]) for r in grid}
    best = min(scores, key=lambda s: (scores[s], abs(s - 1.0), s))
    frozen = fixed.load_json(first / "frozen_scale.json")
    require(best == frozen["scale"] == 0.94
            and [float(r["scale"]) for r in grid if r["selected"] == "True"] == [best],
            "Selected multiplier does not reproduce")
    close([scores[1.0], scores[best]], [frozen["tune_baseline_absrel"], frozen["tune_calibrated_absrel"]])

    mapped = fixed.load_json(first / "scenes.json")
    tune, val = ({mapped["sample_scene_by_matlab_id"][str(i)] for i in prior[key]} for key in ("tune", "validation"))
    require(sorted(tune & val) == mapped["sample"]["shared_scenes"] and len(tune & val) == 13, "Prior scene overlap differs")
    sample = fixed.rows(holdout / "sample.csv")
    next_ids = fixed.load_json(holdout / "sample_ids.json")
    exclusions = fixed.load_json(holdout / "excluded_scenes.json")
    scenes = {r["scene"] for r in sample}
    require([int(r["matlab_id"]) for r in sample] == next_ids and len(scenes) == len(next_ids) == 120
            and all(r["images_in_sample_scene"] == "1" for r in sample)
            and not scenes.intersection(exclusions) and len(set(prior["tune"] + prior["validation"] + next_ids)) == 240,
            "Scene holdout coverage or exclusion differs")

    result = {"scale": best, "tuning_candidates": len(scales), "prior_shared_scene_labels": len(tune & val)}
    for folder, table, ids in ((first, "validation_metrics.csv", prior["validation"]),
                               (holdout, "per_image_metrics.csv", next_ids)):
        rows = fixed.rows(folder / table)
        claim = fixed.load_json(folder / "summary.json")
        expected = claim["validation"]
        require([int(r["matlab_id"]) for r in rows] == ids and len(rows) == expected["images"],
                f"Incorrect validation coverage for {folder.name}")
        values = {side: {m: mean(float(r[f"{side}_{m}"]) for r in rows) for m in METRICS} for side in BASELINE}
        deltas = [float(r["calibrated_absrel"]) - float(r["baseline_absrel"]) for r in rows]
        stats = signed_stats(deltas)
        for side in BASELINE:
            close(list(values[side].values()), [expected[side][m] for m in METRICS])
        close(list(stats.values()), [expected["absrel_delta"][k] for k in stats])
        close(deltas, [float(r["absrel_delta"]) for r in rows])
        report = dict(images=len(rows), **values, absrel_delta=stats)
        if folder == holdout:
            scene_rows = sorted(fixed.rows(holdout / "per_scene_metrics.csv"), key=lambda r: r["scene"])
            by_scene = {r["scene"]: d for r, d in zip(rows, deltas, strict=True)}
            require(len(scene_rows) == 120 and set(by_scene) == scenes, "Scene score count differs")
            scene_deltas = np.array([by_scene[r["scene"]] for r in scene_rows])
            close(scene_deltas, [float(r["absrel_delta_mean"]) for r in scene_rows])
            settings = fixed.load_json(holdout / "plan.json")["bootstrap"]
            rng = np.random.default_rng(settings["seed"])
            draws = rng.choice(scene_deltas, size=(settings["draws"], len(scene_deltas)), replace=True).mean(axis=1)
            interval = np.quantile(draws, [.025, .975])
            close(interval, claim["by_scene"]["paired_scene_bootstrap_95"])
            report["paired_scene_bootstrap_95"] = interval.tolist()
        result[folder.name] = report
    return result


def team_tables(ids):
    peer = ROOT / "results/tables"
    result = {}
    for name in ("direction_c", "direction_c_learned_gate", "direction_c_narrow_completion"):
        rows = fixed.rows(peer / name / "test_metrics.csv")
        methods = {}
        for row in rows:
            arm, i = row["method"], int(row["matlab_index"])
            members = methods.setdefault(arm, {})
            require(i not in members, f"Duplicate team test ID: {name} {arm} {i}")
            members[i] = row
        summary = fixed.rows(peer / name / "test_comparison.csv")
        require(set(methods) == {r["method"] for r in summary}, f"Team scored methods differ for {name}")
        for row in summary:
            local = methods[row["method"]]
            require(set(local) == ids, f"Team official test list differs for {name}")
            for m in (*METRICS, "boundary_absrel", "nonboundary_absrel"):
                close(mean(float(r[m]) for r in local.values()), float(row[m]))
        result[name] = dict(images=len(ids), arms=len(methods))
        if name == "direction_c_narrow_completion":
            counts = ("original_foreground_one_side_pairs", "recovered_foreground_pairs", "texture_jumps")
            for row in summary:
                actual = [sum(int(r[k]) for r in methods[row["method"]].values()) for k in counts]
                require(actual == [int(row[k]) for k in counts], "Narrow-completion count differs")
        else:
            target, reference = (("local_rgb", "baseline") if name == "direction_c"
                                 else ("learned_no_confidence", "uniform_half"))
            deltas = [float(methods[target][i]["boundary_absrel"]) - float(methods[reference][i]["boundary_absrel"]) for i in ids]
            result[name].update(target=target, reference=reference, boundary_absrel=signed_stats(deltas))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT)
    args = parser.parse_args()
    root = args.snapshot
    provenance = fixed.load_json(root / "publication_provenance.json")
    for name, pair in provenance["modified_metadata"].items():
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == pair["published_sha256"],
                f"Published metadata changed: {name}")
    dev = development(root)
    formal, receipt = root / "nyu_test654_fixed094_v1", {}
    _, ids, _, _, _ = fixed.check_csv(formal, formal, root / "legacy_cpu/test_per_image.csv", receipt)
    opt = root / "nyu_dev_optimization_v1"
    opt_checks = optimization.verify(opt)
    opt_checks.pop("seconds")
    combined = root / "nyu_dev_scale_direction_c_v1"
    config, _, selected, _ = combination.check_provenance(combined, opt)
    _, combined_checks = combination.csv_aggregate(combined, opt, config, selected)
    results = dict(status="passed", scope="Recomputed published CSV and configuration records.",
                   development=dev, official_test=receipt, optimization=opt_checks, combination=combined_checks,
                   teammate_csv=team_tables({int(r["matlab_id"]) for r in ids}))
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

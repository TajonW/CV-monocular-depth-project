"""Independently reconstruct paired development statistics and verify source maps."""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np


ARMS = "ABCD"
METRICS = ("absrel", "rmse", "delta1", "boundary_absrel", "nonboundary_absrel")
COUNTS = ("valid_pixels", "boundary_pixels", "nonboundary_pixels")
CONTRASTS = ("D-B", "D-C", "B-A", "C-A", "interaction")
ROOT = Path(__file__).resolve().parents[1]


def table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def quantiles(grouped, seed, draws):
    n = [len(grouped[k]) for k in sorted(grouped)]
    sums = [sum(grouped[k]) for k in sorted(grouped)]
    indices = np.random.Generator(np.random.PCG64(seed)).integers(len(n), size=(draws, len(n)))
    distribution = np.sort(np.take(sums, indices).sum(axis=1) / np.take(n, indices).sum(axis=1))
    return np.interp(np.array([.025, .975]) * (draws - 1), np.arange(draws), distribution)


def check_provenance(out, previous):
    config = read(out / "frozen_config.json")
    require(config["scale"] == .94 and config["direction_c_filter"] ==
            {"radius": 4, "epsilon": .0001, "alpha": .5}, "Unexpected frozen policy")
    for name, digest in config["input_sha256"].items():
        require(sha(previous / name) == digest, f"Frozen input file changed: {name}")
    for name, digest in config["direction_c_source_sha256"].items():
        require(sha(ROOT / name) == digest, f"Frozen Direction C identity changed: {name}")
    historic = ROOT / "results/tables/direction_c/development_split.json"
    require(sha(historic) == config["historical_split_sha256"], "Frozen historical split changed")
    development = {int(r["matlab_id"]): r for r in table(previous / "split.csv")}
    cache = table(previous / "development_prediction_manifest.csv")
    cache_ids = {int(r["matlab_id"]) for r in cache}
    selected = {i: r for i, r in development.items() if r["role"] in ("cv", "final")}
    require(len(cache) == len(cache_ids) == len(selected) == 270 and cache_ids == set(selected)
            and len(development) == 795, "Development IDs or prediction manifest differ")
    historical = read(historic)
    saved_overlap = read(out / "direction_c_overlap.json")
    overlap_rows = {(r["cohort"], int(r["matlab_id"])): r for r in table(out / "overlap_by_image.csv")}
    require(len(overlap_rows) == 270, "Overlap coverage differs")
    for part in ("tuning", "validation"):
        prior = {i+1 for i in historical[f"{part}_indices_zero_based"]}
        prior_scenes = {development[i]["scene"] for i in prior}
        for group in ("cv", "final"):
            ids = {i for i, row in selected.items() if row["role"] == group}
            scenes = {selected[i]["scene"] for i in ids}
            record = saved_overlap[group][part]
            require(sorted(ids & prior) == record["matlab_ids"] and sorted(scenes & prior_scenes) == record["scenes"]
                    and record["images"] == len(ids & prior) and record["scene_groups"] == len(scenes & prior_scenes),
                    "Historical overlap differs")
            for i in ids:
                row = overlap_rows[group, i]
                require((row["direction_c_prior_role"] == part) == (i in prior)
                        and (row[f"scene_in_{part}"] == "True") == (selected[i]["scene"] in prior_scenes),
                        f"Bad historical overlap tag for {i}")
    return config, development, selected, cache


def csv_aggregate(out, previous, config, selected):
    per_image = defaultdict(dict)
    for r in table(out / "per_image.csv"):
        i, arm = int(r["matlab_id"]), r["arm"]
        require(i in selected and arm in ARMS and arm not in per_image[i]
                and (r["cohort"], r["scene"]) == (selected[i]["role"], selected[i]["scene"]),
                f"Unsupported or duplicated score row {i}: {arm}")
        per_image[i][arm] = r
    require(set(per_image) == set(selected) and all(set(g) == set(ARMS) for g in per_image.values()),
            "Wrong score coverage")
    for i, row in per_image.items():
        canonical = {tuple(r[k] for k in (*COUNTS, "gt_mask_sha256")) for r in row.values()}
        counts = row["A"]
        require(len(canonical) == 1 and int(counts["valid_pixels"]) > 0 and
                int(counts["valid_pixels"]) == int(counts["boundary_pixels"]) + int(counts["nonboundary_pixels"]),
                f"Mask count or fingerprint differs for {i}")
        for r in row.values():
            require((r["boundary_absrel"] == "") == (r["boundary_pixels"] == "0") and
                    (r["nonboundary_absrel"] == "") == (r["nonboundary_pixels"] == "0"),
                    f"Empty region handling differs for {i}")
            if r["boundary_absrel"] and r["nonboundary_absrel"]:
                close(float(r["absrel"]), (int(r["boundary_pixels"]) * float(r["boundary_absrel"])
                    + int(r["nonboundary_pixels"]) * float(r["nonboundary_absrel"])) / int(r["valid_pixels"]))

    baseline_error = {a: {m: 0.0 for m in METRICS[:3]} for a in "AB"}
    matched = set()
    for group in ("cv", "final"):
        for row in table(previous / f"{group}_per_image.csv"):
            if row["method"] in ("raw", "fixed094"):
                i = int(row["matlab_id"])
                arm = "A" if row["method"] == "raw" else "B"
                require((i, arm) not in matched and selected[i]["role"] == group, "Duplicated prior A/B")
                new = per_image[i][arm]
                for m in METRICS[:3]:
                    error = abs(float(row[m]) - float(new[m]))
                    baseline_error[arm][m] = max(error, baseline_error[arm][m])
                require(all(row[k] == new[k] for k in ("valid_pixels", "pred_clipped_high", "pred_clipped_low")),
                        f"A/B mask/clipping mismatch at {i}")
                matched.add((i, arm))
    require(len(matched) == 540 and all(x <= 1e-12 for side in baseline_error.values() for x in side.values()),
            "A/B scores do not reproduce")
    require(baseline_error == read(out / "summary.json")["max_absdiff_from_prior_ab"], "A/B audit differs")

    means = {(r["cohort"], r["arm"], r["metric"]): r for r in table(out / "by_cohort.csv")}
    pairs = {(r["cohort"], r["contrast"], r["metric"]): r for r in table(out / "paired.csv")}
    per_scene = {(r["cohort"], r["contrast"], r["metric"], r["scene"]): r for r in table(out / "by_scene.csv")}
    observed_scene_rows = 0
    recovered = {}
    for group, expected in config["grouping"].items():
        subset = [r for i, r in per_image.items() if selected[i]["role"] == group]
        require(len(subset) == expected, "Wrong cohort count")
        for metric in METRICS:
            for arm in ARMS:
                vals = [float(r[arm][metric]) for r in subset if r[arm][metric]]
                rec = means[group, arm, metric]
                require(len(vals) == int(rec["images"]), "Metric count differs")
                close(mean(vals), float(rec["mean"]))
            for contrast in CONTRASTS:
                vals, scene_vals = [], defaultdict(list)
                for record in subset:
                    if not all(record[a][metric] for a in ARMS):
                        continue
                    numbers = {a: float(record[a][metric]) for a in ARMS}
                    if contrast == "interaction":
                        delta = (numbers["D"] - numbers["B"]) - (numbers["C"] - numbers["A"])
                    else:
                        left, right = contrast.split("-")
                        delta = numbers[left] - numbers[right]
                    vals.append(delta)
                    scene_vals[record["A"]["scene"]].append(delta)
                record = pairs[group, contrast, metric]
                signs = [-x if metric == "delta1" else x for x in vals]
                require([int(record[k]) for k in ("images", "scenes", "wins", "losses", "ties")] ==
                        [len(vals), len(scene_vals), sum(x < 0 for x in signs), sum(x > 0 for x in signs),
                         sum(x == 0 for x in signs)], "Pair counts differ")
                interval = quantiles(scene_vals, config["bootstrap"]["seed"], config["bootstrap"]["draws"])
                close([mean(vals), median(vals), *interval],
                      [float(record[k]) for k in ("mean", "median", "ci_lo", "ci_hi")])
                for scene, g in scene_vals.items():
                    rec = per_scene[group, contrast, metric, scene]
                    require(len(g) == int(rec["images"]), "Per-scene count differs")
                    close(mean(g), float(rec["delta_mean"]))
                    observed_scene_rows += 1
                if (contrast, metric) in (("D-B", "boundary_absrel"), ("D-C", "absrel"), ("interaction", "boundary_absrel")):
                    recovered[f"{group}:{contrast}:{metric}"] = dict(
                        mean=mean(vals), wins=sum(x < 0 for x in signs), losses=sum(x > 0 for x in signs),
                        interval=interval.tolist())
    require(len(means) == 40 and len(pairs) == 50 and len(per_scene) == observed_scene_rows, "Extra summary rows")

    cases = read(out / "cases.json")
    for name in ("improvement", "regression"):
        pool = []
        for i, row in per_image.items():
            if selected[i]["role"] != "cv" or not row["D"]["boundary_absrel"]:
                continue
            change = float(row["D"]["boundary_absrel"]) - float(row["B"]["boundary_absrel"])
            if ((name == "improvement" and change < 0 and float(row["D"]["absrel"]) < float(row["A"]["absrel"]))
                    or (name == "regression" and change > 0)):
                pool.append((change, i))
        change, i = sorted(pool)[len(pool) // 2]
        require(cases[name]["matlab_id"] == i and cases[name]["pool_images"] == len(pool), "Case choice differs")
        close(cases[name]["boundary_delta_d_minus_b"], change)
        for a in ARMS:
            for m in METRICS:
                close(cases[name]["arms"][a][m], float(per_image[i][a][m]))
    return per_image, dict(arm_rows=1080, ab_reference_rows=540, prior_max_difference=baseline_error,
                           cohort_metric_rows=40, paired_summary_rows=50, scene_rows=observed_scene_rows,
                           dir_c_overlap_and_cases_recomputed=True, selected_comparisons=recovered)


def raw_verify(out, old, development, cache, scores):
    import cv2
    import h5py
    from scipy.io import loadmat
    from scipy.ndimage import maximum_filter
    from src.improvement.edge_refinement import guided_filter, mix, prediction_boundary_weights

    cv2.setNumThreads(1)
    train = loadmat(old / "data/nyu/splits.mat", variable_names=["trainNdxs"])
    require(set(map(int, train["trainNdxs"].ravel())) == set(development), "Official development split mismatch")
    worst = {a: {m: 0.0 for m in METRICS} for a in ARMS}
    order_diagnostic = {int(r["matlab_id"]): r for r in table(out / "order_diagnostic.csv")}
    require(order_diagnostic.keys() == scores.keys(), "Order diagnostic coverage differs")
    with h5py.File(old / "data/nyu/nyu_depth_v2_labeled.mat", "r") as f:
        for r in cache:
            i = int(r["matlab_id"])
            path = Path(r["path"])
            require(path.name == f"nyu_{i-1:04d}.npy" and "test654" not in str(path).lower(), "Unexpected cache path")
            blob = path.read_bytes()
            require(hashlib.sha256(blob).hexdigest() == r["sha256"], f"CPU map hash differs at {i}")
            raw = np.load(io.BytesIO(blob), allow_pickle=False)
            require(raw.shape == (480, 640) and raw.dtype == np.float32 and np.isfinite(raw).all()
                    and raw.min() > 0, f"Bad raw map at {i}")
            rgb = np.ascontiguousarray(f["images"][i-1].transpose(2, 1, 0))
            gt = f["depths"][i-1][41:601, 45:471].T.astype("f8")
            valid = np.isfinite(gt) & (gt > .001) & (gt < 10)
            edge = np.zeros_like(valid)
            for axis in (0, 1):
                z, mask, seeds = (np.moveaxis(a, axis, 0) for a in (gt, valid, edge))
                hit = (mask[:-1] & mask[1:]) & (np.maximum(z[:-1], z[1:]) > 1.10 * np.minimum(z[:-1], z[1:]))
                seeds[:-1] |= hit
                seeds[1:] |= hit
            inside = maximum_filter(edge, size=7, mode="constant") & valid
            band = inside[valid]
            sig = hashlib.sha256(np.packbits(valid).tobytes() + np.packbits(band).tobytes()).hexdigest()
            truth = gt[valid]
            guide = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2GRAY)
            scaled = raw.astype(np.float64) * 0.94
            pc = prediction_boundary_weights(raw, 4, .05, 3)
            pd = prediction_boundary_weights(scaled, 4, .05, 3)
            c = mix(raw, guided_filter(guide, raw, 4, .0001), .5, pc)
            d = mix(scaled, guided_filter(guide, scaled, 4, .0001), .5, pd)
            order = order_diagnostic[i]
            change = np.abs(d - c.astype(np.float64) * .94)
            require(int(order["different_weight_pixels"]) == np.count_nonzero(pc != pd)
                    and int(order["different_support_pixels"]) == np.count_nonzero((pc > 0) != (pd > 0)),
                    "Order diagnosis counts differ")
            close([float(order["max_depth_delta_m"]), float(order["mean_depth_delta_m"])],
                  [change.max(), change.mean()])
            for arm, p in zip(ARMS, (raw, scaled, c, d), strict=True):
                rec = scores[i][arm]
                z = p[45:471, 41:601][valid].astype(np.float64)
                clipped = np.maximum(.001, np.minimum(10.0, z))
                signed = clipped - truth
                error = np.abs(signed) / truth
                ratio = clipped / truth
                values = (error.mean(), np.sqrt(np.mean(signed**2)), ((ratio > .8) & (ratio < 1.25)).mean(),
                          error[band].mean() if band.any() else None, error[~band].mean() if (~band).any() else None)
                require((len(truth), int(band.sum()), int((~band).sum())) == tuple(int(rec[k]) for k in COUNTS)
                        and int(rec["pred_clipped_low"]) == (z < .001).sum()
                        and int(rec["pred_clipped_high"]) == (z > 10).sum()
                        and rec["gt_mask_sha256"] == sig, f"Raw GT mask differs at {i} {arm}")
                for m, value in zip(METRICS, values, strict=True):
                    if value is not None:
                        close(float(rec[m]), float(value))
                        worst[arm][m] = max(worst[arm][m], abs(float(rec[m]) - float(value)))
    return dict(distinct_input_maps=len(cache), raw_arm_rows=4*len(cache), all_map_hashes_verified=True,
                independent_gt_masks=True, order_diagnostic_recomputed=True, max_metric_difference=worst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--old-clone", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    config, development, selected, cache = check_provenance(args.run, args.previous)
    scores, csv = csv_aggregate(args.run, args.previous, config, selected)
    receipt = dict(status="passed", csv_recomputation=csv)
    if args.old_clone:
        receipt["raw_recomputation"] = raw_verify(args.run, args.old_clone, development, cache, scores)
    receipt["seconds"] = perf_counter() - start
    if args.old_clone:
        with (args.run / "verification.json").open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()


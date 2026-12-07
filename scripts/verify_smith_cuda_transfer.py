"""Independently recompute the transfer results from the frozen CSV files."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from numpy.random import Generator, PCG64


ARMS = ("cpu_raw", "cpu_094", "cuda_raw", "cuda_094")
METRICS = ("absrel", "rmse", "delta1")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(value, reference, label):
    if not math.isfinite(value) or not math.isclose(value, float(reference), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{label}: {value} != {reference}")


def unique(table, column):
    result = {row[column]: row for row in table}
    if len(table) != len(result):
        raise ValueError(f"Duplicate {column}")
    return result


def percentile(values, p):
    ordered = sorted(values)
    rank = (len(ordered)-1)*p
    lo, hi = math.floor(rank), math.ceil(rank)
    return ordered[lo] + (rank-lo)*(ordered[hi]-ordered[lo])


def verify(run, cpu_archive):
    start = time.perf_counter()
    config = load(run/"frozen_config.json")
    score = unique(rows(run/"per_image.csv"), "matlab_id")
    pairs = unique(rows(run/"frozen_pairs.csv"), "matlab_id")
    old = unique(rows(cpu_archive), "matlab_id")
    main = load(run/"summary.json")
    audit = load(run/"cache_verification.json")
    scene_table = unique(rows(run/"per_scene.csv"), "scene")
    absrel_keys = ("cpu_change_absrel", "cuda_change_absrel", "contrast_change_absrel")
    pairtable = unique(rows(run/"paired_summary.csv"), "contrast")
    if (set(score) != set(pairs) or main["images"] != len(pairs) or
       audit["paired_images"] != len(pairs) or not set(pairs) <= old.keys() or
       set(pairtable) != set(absrel_keys)):
        raise ValueError("Scoring IDs, frozen IDs, archive, or contrast tables disagree")
    for path, key in ((run/"frozen_pairs.csv", "pairs_sha256"), (cpu_archive, "archived_cpu_scores_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != config[key]:
            raise ValueError(f"Frozen input digest mismatch: {path}")
    scene_ids = defaultdict(list)
    measurements = {}
    offsets = {}
    archived_metric_max = 0.0
    tolerance = config["tie_absrel"]
    signs = Counter()
    def sign(x):
        return "improve" if x < -tolerance else "regress" if x > tolerance else "tie"

    for i, row in score.items():
        scene = pairs[i]["scene"]
        if scene != row["scene"] or scene != old[i]["scene"]:
            raise ValueError(f"Scene mismatch for image {i}")
        scene_ids[scene].append(i)
        if len({int(row[f"{arm}_valid_pixels"]) for arm in ARMS} |
               {int(old[i]["valid_pixels"])}) != 1:
            raise ValueError(f"Arms do not share the old CPU GT count for {i}")
        lookup = {(arm, metric): float(row[f"{arm}_{metric}"]) for arm in ARMS for metric in METRICS}
        measurements[i] = lookup
        for arm, side in (("cpu_raw", "baseline"), ("cpu_094", "calibrated")):
            for metric in METRICS:
                err = abs(lookup[arm,metric]-float(old[i][f"{side}_{metric}"]))
                archived_metric_max = max(err, archived_metric_max)
                check(err, 0., f"archived CPU {i} {arm} {metric}")
        diff = {(dev, m): lookup[f"{dev}_094",m]-lookup[f"{dev}_raw",m]
                for dev in ("cpu","cuda") for m in METRICS}
        for (dev, m), value in diff.items():
            check(value, row[f"{dev}_change_{m}"], f"{i} {dev} {m} change")
        diff["contrast","absrel"] = diff["cuda","absrel"]-diff["cpu","absrel"]
        check(diff["contrast","absrel"], row["contrast_change_absrel"], f"{i} difference-in-differences")
        offsets[i] = diff
        signs[f"cpu_{sign(diff['cpu','absrel'])}__cuda_{sign(diff['cuda','absrel'])}"] += 1
    names = sorted(scene_ids)
    if (set(names) != set(scene_table) or len(names) != main["scenes"] or len(names) != audit["paired_scenes"]
       or dict(signs) != main["signs"]):
        raise ValueError("Scene aggregation or paired signs disagree")
    device_keys = (("cpu","absrel"),("cuda","absrel"),("contrast","absrel"))
    clusters = [scene_ids[name] for name in names]
    group_totals = [tuple(math.fsum(offsets[i][k] for i in ids) for k in device_keys) for ids in clusters]
    # Use a single stream of draw indices, aggregating whole clusters with stdlib math.
    boot = config["bootstrap"]
    if (boot["draws"] != 10000 or boot["confidence"] != .95
       or boot["unit"] != "paired capture scene" or boot != main["bootstrap"]):
        raise ValueError("Wrong bootstrap specification")
    generator = Generator(PCG64(boot["seed"]))
    draws = generator.integers(0, len(names), boot["draws"]*len(names)).reshape(-1, len(names))
    samples = ([],[],[])
    for draw in draws.tolist():
        counts = Counter(draw)
        count = sum(len(clusters[j])*n for j,n in counts.items())
        for k in range(3):
            samples[k].append(math.fsum(n*group_totals[j][k] for j,n in counts.items())/count)
    for scene, ids in scene_ids.items():
        row = scene_table[scene]
        if set(ids) != set(row["matlab_ids"].split(";")) or len(ids) != int(row["images"]):
            raise ValueError(f"Per-scene coverage mismatch: {scene}")
        for arm in ARMS:
            for m in METRICS:
                check(statistics.mean(measurements[i][arm,m] for i in ids), row[f"{arm}_{m}"],
                      f"{scene}:{arm}/{m}")
        for dev,m in offsets[ids[0]]:
            key = "contrast_change_absrel" if dev == "contrast" else f"{dev}_change_{m}"
            check(statistics.mean(offsets[i][dev,m] for i in ids), row[key], f"{scene}:{key}")
    means = {arm:{m:statistics.mean(r[arm,m] for r in measurements.values()) for m in METRICS}
             for arm in ARMS}
    for arm in ARMS:
        for m in METRICS:
            check(means[arm][m], main["arm_means"][arm][m], f"{arm}/{m}")
    summaries = {}
    for col, (key, tuple_key) in enumerate(zip(absrel_keys, device_keys)):
        values = [data[tuple_key] for data in offsets.values()]
        bounds = [percentile(samples[col], .025), percentile(samples[col], .975)]
        target = main["changes"][key]
        table = pairtable[key]
        result = dict(absrel_change=statistics.mean(values), absrel_change_median=statistics.median(values),
                      images=len(score), scenes=len(names), absrel_ci=bounds)
        if col < 2:
            d = tuple_key[0]
            losses = [x for x in values if x > tolerance]
            result.update(improve=sum(x < -tolerance for x in values), regress=len(losses),
                tie=sum(abs(x) <= tolerance for x in values),
                absrel_relative_percent=100*result["absrel_change"]/means[f"{d}_raw"]["absrel"],
                absrel_regression_p95=percentile(losses,.95) if losses else None,
                rmse_change_m=statistics.mean(data[d,"rmse"] for data in offsets.values()),
                delta1_change_pp=100*statistics.mean(data[d,"delta1"] for data in offsets.values()))
        for k, v in result.items():
            if k == "absrel_ci":
                for b, j in enumerate(("low","high")):
                    check(v[b], target[k][b], f"{key}:{k}/{j}")
                    check(v[b], table[f"absrel_ci_{j}"], f"{key}:{k}/{j} table")
            elif v is not None:
                check(v, target[k], f"{key}:{k}")
                check(v, table[k], f"{key}:{k} table")
            elif target[k] is not None or table[k] != "":
                raise ValueError(f"Unexpected {key}:{k}")
        summaries[key] = result
    orientation = load(run/"score_verification.json")
    if sum(orientation["matching_orientation_beats_flips"].values()) != 2*len(score):
        raise ValueError("At least one raw map requires further orientation review")
    verified = dict(status="passed", inputs="Frozen pair inventory, score CSV, CPU archive, output tables",
        pixel_level_scoring="Produced by run_smith_cuda_transfer; this verifier does not reread depth arrays/GT.",
        images=len(score), scenes=len(names), four_arm_identical_valid_counts=True,
        cpu_archived_max_difference=archived_metric_max, arm_means=means, changes=summaries,
        bootstrap=boot, signs=dict(signs), verification_seconds=time.perf_counter()-start)
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cpu-archive", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.run, args.cpu_archive)
    if not args.check_only:
        with (args.run/"verification.json").open("x", encoding="utf-8") as out:
            out.write(json.dumps(result, indent=2) + "\n")
    print(f"Independent CSV checks passed for {result['images']} image pairs, {result['scenes']} scenes")


if __name__ == "__main__":
    main()


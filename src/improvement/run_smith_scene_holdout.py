"""Evaluate the frozen NYU CPU scale on development scenes held out by capture group."""

import argparse
from collections import defaultdict
import os
from pathlib import Path, PurePosixPath
import re
from statistics import mean, median
from time import perf_counter

import numpy as np

from src.metric.data import NYU
from . import run_smith_scale_calibration as pilot


RUNS = pilot.ROOT / "outputs/smith_scale_calibration"
PRIOR = RUNS / "nyu_dev_60x60_v1"
OUTPUT = RUNS / "nyu_dev_sceneholdout_v1"
SEED, BOOTSTRAP_SEED = 3203, 3204
MAX_IMAGES, BOOTSTRAP_DRAWS = 120, 10000
SCALE = 0.94


def metadata_text(data, field, image_id):
    return "".join(map(chr, data[data[field][0, image_id - 1]][()].ravel()))


def scene_groups(data, development):
    records = {}
    neighbors = defaultdict(set)
    for image_id in sorted(development):
        label = metadata_text(data, "scenes", image_id)
        category = metadata_text(data, "sceneTypes", image_id)
        rgb_folder = PurePosixPath(metadata_text(data, "rawRgbFilenames", image_id)).parent.name
        depth_folder = PurePosixPath(metadata_text(data, "rawDepthFilenames", image_id)).parent.name
        if not re.fullmatch(r"[a-zA-Z_]+_[0-9]+", label) or not category or category == label:
            raise ValueError(f"Invalid concrete NYU scene label for MATLAB ID {image_id}")
        if rgb_folder != depth_folder or not re.fullmatch(r"[a-zA-Z_]+_[0-9]+[a-z]?", rgb_folder):
            raise ValueError(f"Invalid RGB/depth capture folder for MATLAB ID {image_id}")
        family = re.sub(r"(?<=[0-9])[a-z]$", "", rgb_folder)
        label_key, family_key = ("label", label), ("capture", family)
        neighbors[label_key].add(family_key)
        neighbors[family_key].add(label_key)
        records[image_id] = dict(matlab_id=image_id, scene_label=label, scene_type=category,
                                 raw_capture_folder=rgb_folder, raw_capture_family=family)

    by_label = {}
    for node in sorted(neighbors):
        if node[0] != "label" or node[1] in by_label:
            continue
        component = set()
        pending = [node]
        while pending:
            current = pending.pop()
            if current in component:
                continue
            component.add(current)
            pending.extend(neighbors[current] - component)
        labels = sorted(name for kind, name in component if kind == "label")
        for label in labels:
            by_label[label] = labels[0]

    groups = defaultdict(list)
    for record in records.values():
        group = by_label[record["scene_label"]]
        record["scene"] = group
        groups[group].append(record)
    return records, groups


def choose_samples(old, dataset):
    previous_plan, pools, previous_ids = pilot.protocol(old)
    if pilot.read_json(PRIOR / "plan.json") != previous_plan or any(
        pilot.read_json(PRIOR / f"{group}_ids.json") != ids for group, ids in previous_ids.items()
    ):
        raise ValueError("Prior plan or IDs do not match the recorded official development draw")
    if pilot.read_json(PRIOR / "frozen_scale.json")["scale"] != SCALE:
        raise ValueError("Prior frozen scale does not match the requested scale")

    development = {i for ids in pools.values() for i in ids}
    records, groups = scene_groups(dataset.file, development)
    previous_scene = pilot.read_json(PRIOR / "scenes.json")
    sample_labels = {group: {records[i]["scene_label"] for i in ids} for group, ids in previous_ids.items()}
    prior_sample = previous_scene["sample"]
    if (
        previous_scene["source"] != "NYU labeled HDF5 scenes"
        or previous_scene["sample_scene_by_matlab_id"] != {
            str(i): records[i]["scene_label"] for ids in previous_ids.values() for i in ids
        }
        or prior_sample["tune_scenes"] != len(sample_labels["tune"])
        or prior_sample["validation_scenes"] != len(sample_labels["validation"])
        or prior_sample["shared_scenes"] != sorted(sample_labels["tune"] & sample_labels["validation"])
    ):
        raise ValueError("Prior scene labels do not match the NYU development metadata")

    excluded = {records[i]["scene"] for ids in previous_ids.values() for i in ids}
    eligible = sorted(groups.keys() - excluded)
    if not eligible:
        raise ValueError("No eligible official development scenes remain")
    rng = np.random.default_rng(SEED)
    scene_order = rng.permutation(eligible)[:MAX_IMAGES].tolist()
    sample = [groups[scene][int(rng.integers(len(groups[scene])))] for scene in scene_order]
    manifests = {}
    for scene in sorted(excluded):
        members = groups[scene]
        ids = {record["matlab_id"] for record in members}
        manifests[scene] = dict(
            labeled_scenes=sorted({r["scene_label"] for r in members}),
            raw_capture_families=sorted({r["raw_capture_family"] for r in members}),
            previous_tune_ids=sorted(ids.intersection(previous_ids["tune"])),
            previous_validation_ids=sorted(ids.intersection(previous_ids["validation"])),
            excluded_development_images=len(ids),
        )
    for field in ("scene", "scene_label", "raw_capture_family"):
        prior_values = {records[i][field] for ids in previous_ids.values() for i in ids}
        if any(r[field] in prior_values for r in sample):
            raise ValueError(f"Prior and holdout metadata overlap for {field}")

    plan = dict(seed=SEED, rng="NumPy default_rng / PCG64", max_images=MAX_IMAGES, max_images_per_scene=1,
                sampling="Permute sorted eligible scene groups. Take at most 120. Draw one ID uniformly per group.",
                scene_grouping="Join the specific HDF5 scenes label and raw capture family. "
                               "RGB and depth capture folders must agree. Merge folder suffixes such as a/b.",
                previous_run=PRIOR.name, previous_scenes_shared_by_label=prior_sample["shared_scenes"],
                previous_unique_scene_labels=len(sample_labels["tune"] | sample_labels["validation"]),
                previous_unique_scene_groups=len(excluded),
                excluded_development_images=sum(len(groups[scene]) for scene in excluded),
                official_development_images=len(development), official_development_scene_labels=len(
                    {r["scene_label"] for r in records.values()}),
                official_development_scene_types=len({r["scene_type"] for r in records.values()}),
                official_development_scene_groups=len(groups),
                eligible_scenes=len(eligible), eligible_images=sum(len(groups[scene]) for scene in eligible),
                sampled_scenes=len(sample), sampled_images=len(sample),
                overlap_scene_groups=0, overlap_scene_labels=0, overlap_raw_capture_families=0,
                baseline_scale=1.0, frozen_scale=SCALE,
                prediction="Legacy UniDepthV2 ViT-S CPU FP32, 4 threads, scale raw prediction before clip",
                metric_crop=list(pilot.CROP), truth_valid=previous_plan["truth_valid"],
                prediction_clip_m=previous_plan["prediction_clip_m"],
                bootstrap=dict(seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS, unit="paired scene",
                               method="percentile 95% interval of the mean scene AbsRel change"))
    return plan, manifests, sample, development


def paired_summary(changes):
    return dict(absrel_delta_mean=mean(changes), absrel_delta_median=median(changes),
                wins=sum(v < 0 for v in changes), losses=sum(v > 0 for v in changes),
                ties=sum(v == 0 for v in changes))


def summarize_scenes(output, sample):
    by_id = {row["matlab_id"]: row for row in sample}
    rows = []
    grouped = defaultdict(list)
    for row in pilot.read_rows(output / "validation_metrics.csv"):
        image_id = int(row["matlab_id"])
        scene = by_id[image_id]["scene"]
        row = {"scene": scene, "scene_label": by_id[image_id]["scene_label"],
               "scene_type": by_id[image_id]["scene_type"], **row}
        grouped[scene].append(row)
        rows.append(row)
    pilot.write_rows(output / "per_image_metrics.csv", rows)
    scenes = []
    for scene, members in sorted(grouped.items()):
        metric_means = {f"{method}_{key}": mean(float(row[f"{method}_{key}"]) for row in members)
                        for method in ("baseline", "calibrated") for key in pilot.METRICS}
        scene_summary = paired_summary([float(row["absrel_delta"]) for row in members])
        ids = " ".join(row["matlab_id"] for row in members)
        scenes.append(dict(scene=scene, images=len(members), matlab_ids=ids, **metric_means, **scene_summary))
    pilot.write_rows(output / "per_scene_metrics.csv", scenes)
    changes = np.array([row["absrel_delta_mean"] for row in scenes])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = rng.choice(changes, size=(BOOTSTRAP_DRAWS, len(changes)), replace=True)
    lower, upper = np.quantile(sampled.mean(axis=1), [0.025, 0.975])
    improvements = sorted(-v for v in changes if v < 0)
    return dict(scenes=len(scenes), **paired_summary(changes.tolist()),
                paired_scene_bootstrap_95=[float(lower), float(upper)],
                top_five_share_of_gross_scene_improvement=(
                    sum(improvements[-5:]) / sum(improvements) if improvements else 0.0),
                worst_scenes=sorted(scenes, key=lambda row: row["absrel_delta_mean"], reverse=True)[:5])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    parser.add_argument("--old-clone", type=Path, default=pilot.ROOT.parent / "CV-monocular-depth-project-3")
    args = parser.parse_args()
    old = args.old_clone.resolve()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    start = perf_counter()
    dataset = NYU(old / "data/nyu/nyu_depth_v2_labeled.mat")
    try:
        plan, exclusions, sample, development = choose_samples(old, dataset)
        ids = [r["matlab_id"] for r in sample]
        if args.stage == "plan":
            OUTPUT.mkdir(parents=True, exist_ok=False)
            pilot.write_json(OUTPUT / "plan.json", plan)
            pilot.write_json(OUTPUT / "excluded_scenes.json", exclusions)
            pilot.write_json(OUTPUT / "sample_ids.json", ids)
            pilot.write_rows(OUTPUT / "sample.csv", [dict(**r, images_in_sample_scene=1) for r in sample])
            print(f"Frozen draw: {len(ids)} images in {len(sample)} scenes with zero overlap.", flush=True)
            return
        if (OUTPUT / "summary.json").exists():
            parser.error("This run is already complete")
        if (
            pilot.read_json(OUTPUT / "plan.json") != plan
            or pilot.read_json(OUTPUT / "sample_ids.json") != ids
            or pilot.read_json(OUTPUT / "excluded_scenes.json") != exclusions
        ):
            raise ValueError("The frozen holdout draw or exclusions have changed")

        previous_cache = {int(row["matlab_id"]) for row in pilot.read_rows(PRIOR / "prediction_cache.csv")}
        if previous_cache.intersection(ids):
            raise ValueError("The holdout unexpectedly overlaps the previous prediction cache")
        legacy = pilot.load_legacy(old)
        provenance, old_cache = pilot.old_cache_index(old, legacy, development)
        hits = sorted(old_cache.keys() & set(ids))
        print(f"Legacy dev15 cache hits: {hits}; need {len(ids) - len(hits)} new predictions.", flush=True)
        predictions, cache = pilot.cache_predictions(OUTPUT, old, legacy, dataset, {"holdout": ids},
                                                    old_cache, provenance)
        validation = pilot.validate(OUTPUT, dataset, ids, predictions, SCALE)
        scenes = summarize_scenes(OUTPUT, sample)
    finally:
        dataset.close()
    model = {key: provenance[key] for key in ("model", "model_revision", "upstream_commit", "weight_sha256",
                                               "config_sha256", "device", "precision", "cpu_threads", "versions")}
    result = dict(frozen_scale=SCALE, model=model, matched_legacy_dev15_ids=hits,
                  matched_previous_run_ids=[], cache=cache, validation=validation, by_scene=scenes,
                  wall_seconds=perf_counter() - start)
    pilot.write_json(OUTPUT / "summary.json", result)
    print(f"Completed holdout in {result['wall_seconds']:.2f}s. Summary: {OUTPUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()


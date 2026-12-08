"""Run verified UniDepthV2 on boundary-targeted NYU RGB crops."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import yaml

from src.metric.engine import MetricDepth
from src.monocular.run_framewise import sha256, write_json
from .edge_refinement import guided_filter, mix
from .patch_depth_fusion import align_patches, depth_digest, fuse, patch_taper, select_patches
from .run_direction_c import ROOT, boundary_weights, grayscale, read_json
from .run_direction_c_rgb_agreement import Experiment


def boxes_for(weights, cfg, limit):
    return select_patches(weights, cfg["patch_height"], cfg["patch_width"], cfg["fade_px"], limit)


def current_rgb(exp, rgb, raw, weights):
    candidate = guided_filter(grayscale(rgb), raw, exp.filter["radius"], exp.filter["epsilon"])
    return mix(raw, candidate, exp.filter["alpha"], weights)


def infer_crops(model, rgb, boxes, cfg):
    height, width = cfg["patch_height"], cfg["patch_width"]
    patches = np.empty((len(boxes), height, width), np.float32)
    for slot, (y, x, y1, x1) in enumerate(boxes):
        enlarged = cv2.resize(rgb[y:y1, x:x1], (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        prediction, _ = model.predict(enlarged)
        patches[slot] = cv2.resize(prediction, (width, height), interpolation=cv2.INTER_LINEAR)
    return patches


def start_timing():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return perf_counter()


def resources(start):
    torch.cuda.synchronize()
    return dict(ms=(perf_counter() - start) * 1000,
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 1024**2)


def benchmark(exp, model, rgb, reference, taper, limit, residual_max, index, rgb_first):
    def rgb_run():
        start = start_timing()
        raw, _ = model.predict(rgb)
        local = current_rgb(exp, rgb, raw, boundary_weights(raw, exp.depth_cfg))
        measurement = resources(start)
        saved = np.load(exp.rgb_run / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
        np.testing.assert_array_equal(raw, reference)
        np.testing.assert_array_equal(local, saved)
        return measurement

    if rgb_first:
        rgb_measure = rgb_run()
    start = start_timing()
    raw, _ = model.predict(rgb)
    full_measure = resources(start)
    weights = boundary_weights(raw, exp.depth_cfg)
    boxes = boxes_for(weights, exp.cfg, limit)
    patches = infer_crops(model, rgb, boxes, exp.cfg)
    alignment = align_patches(raw, weights, boxes, patches, taper, exp.cfg["min_alignment_fraction"])
    refined, _, _, accepted = fuse(raw, weights, boxes, patches, alignment, taper, limit,
                                    residual_max, exp.filter["alpha"])
    patch_measure = resources(start)
    np.testing.assert_array_equal(raw, reference)
    if not rgb_first:
        rgb_measure = rgb_run()
    return boxes, patches, dict(baseline=full_measure, local_rgb=rgb_measure, patch_aligned=patch_measure,
                                attempted=len(boxes), accepted=accepted, fused_sha256=depth_digest(refined))


def verified_model(exp):
    metric = yaml.safe_load((ROOT / exp.depth_cfg["metric_config"]).read_text(encoding="utf-8"))
    baseline = read_json(exp.baseline / "manifest.json")
    repository, checkpoint = (ROOT / metric[key] for key in ("repository", "checkpoint"))
    hashes = {key: sha256(path) for key, path in (
        ("dataset_sha256", ROOT / metric["dataset"]), ("splits_sha256", ROOT / metric["splits"]),
        ("model_config_sha256", checkpoint / "config.json"), ("weights_sha256", checkpoint / "model.safetensors"),
    )}
    if any(baseline[key] != digest for key, digest in hashes.items()):
        raise ValueError("Model, NYU data or split differs from verified Part 2")
    for path, digest in baseline["official_code_sha256"].items():
        if sha256(repository / Path(path.replace("\\", "/"))) != digest:
            raise ValueError(f"Changed official UniDepthV2 source: {path}")
    identity = dict(**exp.identity, **hashes, official_source=baseline["official_source"],
                    cache_sha256=sha256(Path(__file__)), fusion_sha256=sha256(Path(__file__).with_name("patch_depth_fusion.py")),
                    engine_sha256=sha256(ROOT / "src/metric/engine.py"), device=torch.cuda.get_device_name(),
                    total_gpu_mib=torch.cuda.get_device_properties(0).total_memory / 1024**2,
                    torch=torch.__version__, cuda=torch.version.cuda)
    return repository, checkpoint, metric["warmup_runs"], identity


def run_cache(exp, stage):
    cache = ROOT / exp.cfg["patch_cache"] / ("test" if stage == "test" else "development")
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = cache / f"{stage}_manifest.json"
    test = stage == "test"
    limit, residual_max = max(exp.cfg["patch_counts"]), None
    frozen_hash = None
    if test:
        frozen_path = exp.output / "frozen_config.json"
        frozen = read_json(frozen_path)
        if frozen["config"] != exp.cfg or any(sha256(ROOT / path) != digest for path, digest in frozen["identity"].items()):
            raise ValueError("Freeze an unchanged development experiment before running the official test")
        limit, residual_max = frozen["selected"]["patch_count"], frozen["selected"]["residual_max"]
        frozen_hash = sha256(frozen_path)
    if stage == "pilot":
        ids = list(dict.fromkeys(exp.design["curated_indices_zero_based"] + exp.design["random_pilot_indices_zero_based"]))
    else:
        ids = exp.test.tolist() if test else exp.development.tolist()

    repository, checkpoint, warmup, identity = verified_model(exp)
    reusable = {}
    prior_paths = [manifest_path]
    if stage == "development":
        prior_paths.append(cache / "pilot_manifest.json")
    for path in prior_paths:
        if path.exists():
            prior = read_json(path)
            if (prior["identity"], prior["patch_limit"], prior["frozen_sha256"]) != (identity, limit, frozen_hash):
                raise ValueError(f"Patch cache differs from expected configuration: {path}")
            reusable.update(prior["images"])
    taper = patch_taper(exp.cfg["patch_height"], exp.cfg["patch_width"], exp.cfg["fade_px"])
    pending = [index for index in ids if str(index) not in reusable]
    model, network_shape = None, prior["network_shape"] if reusable else None
    if pending:
        print(f"{stage}: loading verified checkpoint on {identity['device']} for {len(pending)} images", flush=True)
        model = MetricDepth(repository, checkpoint)
        rgb, _ = exp.dataset.get(pending[0])
        raw = exp.depth(pending[0], test)
        weights = boundary_weights(raw, exp.depth_cfg)
        for _ in range(warmup):
            model.predict(rgb)
            infer_crops(model, rgb, boxes_for(weights, exp.cfg, limit), exp.cfg)
            current_rgb(exp, rgb, raw, weights)
        network_shape = model.network_shape
    records = {}
    for position, index in enumerate(ids, 1):
        key, path = str(index), cache / f"{index:06d}.npz"
        if key in reusable:
            if sha256(path) != reusable[key]["file_sha256"]:
                raise ValueError(f"Changed cached crop: {path}")
            records[key] = reusable[key]
        else:
            rgb, _ = exp.dataset.get(index)
            reference = exp.depth(index, test)
            if test:
                boxes, patches, record = benchmark(exp, model, rgb, reference, taper, limit, residual_max,
                                                    index, rgb_first=position % 2 == 0)
            else:
                rerun, _ = model.predict(rgb)
                np.testing.assert_array_equal(rerun, reference)
                boxes = boxes_for(boundary_weights(reference, exp.depth_cfg), exp.cfg, limit)
                patches = infer_crops(model, rgb, boxes, exp.cfg)
                record = dict(attempted=len(boxes))
            temp = path.with_suffix(".npz.tmp")
            with temp.open("wb") as stream:
                np.savez(stream, boxes=boxes, patches=patches)
            temp.replace(path)
            records[key] = dict(**record, file_sha256=sha256(path))
        if position % 100 == 0 or position == len(ids):
            print(f"GPU {stage}: {position}/{len(ids)} images, saved full-depth replay matches exactly", flush=True)
    write_json(manifest_path, dict(identity=identity, stage=stage, indices=ids, images=records,
                                  patch_limit=limit, frozen_sha256=frozen_hash, warmup_runs=warmup,
                                  network_shape=network_shape, full_matches_reference=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "test"))
    parser.add_argument("--config", default="configs/direction_c_patch_fusion.yaml")
    args = parser.parse_args()
    exp = Experiment(ROOT / args.config)
    try:
        run_cache(exp, args.stage)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

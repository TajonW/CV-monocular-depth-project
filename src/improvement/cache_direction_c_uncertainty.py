"""Cache UniDepthV2 error estimates and verify every rerun depth against Part 2."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from src.metric.engine import MetricDepth
from src.monocular.run_framewise import sha256, write_json
from .run_direction_c import ROOT, read_json
from .run_direction_c_rgb_agreement import Experiment


def predict(model, rgb):
    torch.cuda.synchronize()
    start = perf_counter()
    output = model.model.infer(torch.from_numpy(rgb).permute(2, 0, 1))
    depth = output["depth"][0, 0].float().cpu().numpy().copy()
    confidence = output["confidence"][0, 0].float().cpu().numpy().copy()
    torch.cuda.synchronize()
    elapsed = (perf_counter() - start) * 1000
    if depth.shape != (480, 640) or confidence.shape != depth.shape:
        raise ValueError(f"Unaligned model outputs: depth {depth.shape}, confidence {confidence.shape}")
    if not np.isfinite(confidence).all() or np.any(confidence < 0):
        raise ValueError("Invalid UniDepthV2 uncertainty values")
    return depth, confidence, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "test"))
    parser.add_argument("--config", default="configs/direction_c_uncertainty.yaml")
    args = parser.parse_args()
    exp = Experiment(ROOT / args.config)
    try:
        cache = ROOT / exp.cfg["confidence_cache"]
        predictions = cache / "confidence"
        predictions.mkdir(parents=True, exist_ok=True)
        test = args.stage == "test"
        if test:
            frozen = read_json(exp.output / "frozen_config.json")
            if frozen["config"] != exp.cfg or any(sha256(ROOT / path) != digest for path, digest in frozen["identity"].items()):
                raise ValueError("Freeze an unchanged development experiment before caching test confidence")
        if args.stage == "pilot":
            ids = exp.design["curated_indices_zero_based"] + exp.design["random_pilot_indices_zero_based"]
            ids = list(dict.fromkeys(ids))
        else:
            ids = exp.test.tolist() if test else exp.development.tolist()

        metric = yaml.safe_load((ROOT / exp.depth_cfg["metric_config"]).read_text(encoding="utf-8"))
        baseline = read_json(exp.baseline / "manifest.json")
        dataset, repository, checkpoint = (ROOT / metric[key] for key in ("dataset", "repository", "checkpoint"))
        hashes = {key: sha256(path) for key, path in (
            ("dataset_sha256", dataset), ("splits_sha256", ROOT / metric["splits"]),
            ("model_config_sha256", checkpoint / "config.json"), ("weights_sha256", checkpoint / "model.safetensors"),
        )}
        if any(baseline[key] != digest for key, digest in hashes.items()):
            raise ValueError("Model, NYU data or split differs from verified Part 2")
        for path, digest in baseline["official_code_sha256"].items():
            if sha256(repository / Path(path.replace("\\", "/"))) != digest:
                raise ValueError(f"Changed official UniDepthV2 source: {path}")
        identity = dict(**hashes, official_source=baseline["official_source"],
                        engine_sha256=sha256(ROOT / "src/metric/engine.py"), cache_sha256=sha256(Path(__file__)),
                        device=torch.cuda.get_device_name(), torch=torch.__version__)
        order = [args.stage] if test else [args.stage, "pilot"] if args.stage == "development" else ["pilot"]
        reused = {}
        for stage in order:
            manifest = cache / f"{stage}_manifest.json"
            if manifest.exists():
                prior = read_json(manifest)
                if prior["identity"] != identity:
                    raise ValueError(f"Cached confidence identity differs: {stage}")
                reused.update(prior["confidence_hashes"])
        missing = [index for index in ids if str(index) not in reused]
        model = None
        if missing:
            print(f"Loading verified UniDepthV2 on {identity['device']} for {len(missing)} images", flush=True)
            model = MetricDepth(repository, checkpoint)
            first, _ = exp.dataset.get(missing[0])
            for _ in range(metric["warmup_runs"]):
                predict(model, first)
            torch.cuda.reset_peak_memory_stats()
        result = {}
        times, minimum, maximum = [], np.inf, -np.inf
        maximum_difference = 0.
        for position, index in enumerate(ids, 1):
            path = predictions / f"{index:06d}.npy"
            if str(index) in reused:
                digest = sha256(path)
                if digest != reused[str(index)]:
                    raise ValueError(f"Cached confidence changed: {path}")
                confidence = np.load(path, allow_pickle=False)
            else:
                rgb, _ = exp.dataset.get(index)
                rerun, confidence, elapsed = predict(model, rgb)
                reference = exp.depth(index, test)
                difference = float(np.max(np.abs(rerun - reference)))
                maximum_difference = max(maximum_difference, difference)
                if not np.array_equal(rerun, reference):
                    raise ValueError(f"Rerun depth differs for MATLAB image {index + 1}: max {difference:.9g} m")
                with path.with_suffix(".npy.tmp").open("wb") as stream:
                    np.save(stream, confidence, allow_pickle=False)
                path.with_suffix(".npy.tmp").replace(path)
                digest = sha256(path)
                times.append(elapsed)
            result[str(index)] = digest
            minimum, maximum = min(minimum, float(confidence.min())), max(maximum, float(confidence.max()))
            if position % 100 == 0 or position == len(ids):
                print(f"Confidence {args.stage}: {position}/{len(ids)} (identical depth verified)", flush=True)
        write_json(cache / f"{args.stage}_manifest.json", dict(identity=identity, split=args.stage,
            indices=ids, confidence_hashes=result, depth_exactly_matches_reference=True,
            max_absolute_rerun_depth_difference_m=maximum_difference, confidence_shape=[480, 640],
            confidence_range=[minimum, maximum], newly_inferred=len(times),
            mean_ms=float(np.mean(times)) if times else None,
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2 if model is not None else None,
            network_shape=model.network_shape if model is not None else None,
            confidence_semantics="Larger means larger estimated error; rank within a single image."))
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

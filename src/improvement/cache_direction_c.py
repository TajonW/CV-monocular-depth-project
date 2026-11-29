"""Cache UniDepthV2 predictions for the official NYU development split."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import yaml

from src.metric.data import NYU, load_splits
from src.metric.engine import MetricDepth, ROOT
from src.monocular.run_framewise import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/direction_c.yaml")
    parser.add_argument("--cache", default="outputs/improvement/direction_c_dev795")
    args = parser.parse_args()
    settings = yaml.safe_load((ROOT / args.config).read_text())
    metric = yaml.safe_load((ROOT / settings["metric_config"]).read_text())
    baseline = json.loads((ROOT / settings["baseline_run"] / "manifest.json").read_text(encoding="utf-8"))
    cache = ROOT / args.cache
    cache.mkdir(parents=True)
    predictions = cache / "predictions"
    predictions.mkdir()
    dataset_path, splits, repository, checkpoint = (
        ROOT / metric[key] for key in ("dataset", "splits", "repository", "checkpoint")
    )
    hashes = {
        key: sha256(path) for key, path in (
            ("dataset_sha256", dataset_path), ("splits_sha256", splits),
            ("model_config_sha256", checkpoint / "config.json"),
            ("weights_sha256", checkpoint / "model.safetensors"),
        )
    }
    for key, value in hashes.items():
        if baseline[key] != value:
            raise ValueError(f"Input mismatch with saved Part 2 baseline: {key}")
    for path, expected in baseline["official_code_sha256"].items():
        if sha256(repository / Path(path.replace("\\", "/"))) != expected:
            raise ValueError(f"Official source changed: {path}")
    development, test = load_splits(splits)
    if development.tolist() != baseline["development_indices_zero_based"] or test.tolist() != baseline["full_test_indices_zero_based"]:
        raise ValueError("Part 2 and Part 3 official indices differ")
    cv2.setNumThreads(metric["opencv_threads"])
    dataset = NYU(dataset_path)
    print(f"Loading the frozen UniDepthV2 ViT-S checkpoint for {len(development)} development images", flush=True)
    try:
        model = MetricDepth(repository, checkpoint)
        first_rgb, _ = dataset.get(development[0])
        for _ in range(metric["warmup_runs"]):
            model.predict(first_rgb)
        torch.cuda.reset_peak_memory_stats()
        times, prediction_hashes = [], {}
        for order, index in enumerate(development, 1):
            rgb, _ = dataset.get(index)
            prediction, timing = model.predict(rgb)
            path = predictions / f"{int(index):06d}.npy"
            np.save(path, prediction, allow_pickle=False)
            prediction_hashes[str(int(index))] = sha256(path)
            times.append(timing["inference_pipeline_ms"])
            if order == 1 or order % 100 == 0 or order == len(development):
                print(f"Cached {order}/{len(development)} development predictions", flush=True)
    finally:
        dataset.close()
    write_json(cache / "manifest.json", {
        **hashes, "official_source": baseline["official_source"], "argv": sys.argv,
        "indices_zero_based": development.tolist(), "prediction_hashes": prediction_hashes,
        "gpu": torch.cuda.get_device_name(), "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "mean_inference_ms": float(np.mean(times)), "network_shape": model.network_shape,
        "prediction_shape": [480, 640], "precision": baseline["precision"],
        "torch": torch.__version__, "opencv": cv2.__version__,
        "engine_sha256": sha256(ROOT / "src/metric/engine.py"),
    })


if __name__ == "__main__":
    main()

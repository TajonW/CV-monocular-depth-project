"""Measure the four frozen pipelines with real, synchronized CUDA inference."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from src.metric.engine import MetricDepth
from src.monocular.run_framewise import sha256, write_json
from .patch_depth_fusion import depth_digest
from .run_direction_c import ROOT, read_json, write_rows
from .run_direction_c_displacement import CONFIG, METHODS, DisplacementExperiment, read_test_metrics


def verified_inputs(exp):
    metric = yaml.safe_load((ROOT / exp.depth_cfg["metric_config"]).read_text(encoding="utf-8"))
    baseline = read_json(exp.baseline / "manifest.json")
    repository, checkpoint = (ROOT / metric[key] for key in ("repository", "checkpoint"))
    for key, path in (("dataset_sha256", ROOT / metric["dataset"]), ("splits_sha256", ROOT / metric["splits"]),
                      ("model_config_sha256", checkpoint / "config.json"), ("weights_sha256", checkpoint / "model.safetensors")):
        if sha256(path) != baseline[key]:
            raise ValueError(f"Changed UniDepthV2 evaluation input: {path}")
    for path, digest in baseline["official_code_sha256"].items():
        if sha256(repository / Path(path.replace("\\", "/"))) != digest:
            raise ValueError(f"Changed official model code: {path}")
    return repository, checkpoint, metric["warmup_runs"]


def timed_prediction(exp, model, rgb, method, strength):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    raw, info = model.predict(rgb)
    post_start = perf_counter()
    refined = exp.postprocess(method, rgb, raw, strength)
    finished = perf_counter()
    torch.cuda.synchronize()
    elapsed_ms = (perf_counter() - start) * 1000
    metrics = dict(model_pipeline_ms=info["inference_pipeline_ms"],
                   postprocess_ms=(finished-post_start)*1000 if method != "baseline" else 0.,
                   end_to_end_ms=elapsed_ms, peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2,
                   peak_reserved_mib=torch.cuda.max_memory_reserved() / 1024**2,
                   model_forwards=1, extra_model_forwards=0)
    return raw, refined, metrics


def run(exp):
    frozen, frozen_hash = exp.frozen()
    if read_json(exp.output / "verification.json")["status"] != "passed":
        raise ValueError("Time the verified frozen test")
    scores = read_test_metrics(exp.output / "test_metrics.csv")
    repository, checkpoint, warmup = verified_inputs(exp)
    model = MetricDepth(repository, checkpoint)
    print(f"Benchmarking on {torch.cuda.get_device_name()} over {len(exp.test)} images", flush=True)
    strength = frozen["selected"]["strength"]
    first, _ = exp.dataset.get(int(exp.test[0]))
    for _ in range(warmup):
        for method in METHODS:
            timed_prediction(exp, model, first, method, strength)
    rows = []
    for position, index in enumerate(exp.test):
        index = int(index)
        rgb, _ = exp.dataset.get(index)
        expected_raw = scores[index, "baseline"]["depth_sha256"]
        offset = position % len(METHODS)
        for method in METHODS[offset:] + METHODS[:offset]:
            raw, refined, costs = timed_prediction(exp, model, rgb, method, strength)
            if depth_digest(raw) != expected_raw or depth_digest(refined) != scores[index, method]["depth_sha256"]:
                raise ValueError(f"Benchmark prediction is not identical to scored output at {index+1}, {method}")
            rows.append(dict(matlab_index=index+1, method=method, **costs))
        if (position+1) % 100 == 0 or position+1 == len(exp.test):
            print(f"GPU benchmark: {position+1}/{len(exp.test)} images", flush=True)
    write_rows(exp.output / "test_resources.csv", rows)
    summary = []
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        wall, post = ([r[k] for r in group] for k in ("end_to_end_ms", "postprocess_ms"))
        summary.append(dict(method=method, images=len(group), end_to_end_mean_ms=float(np.mean(wall)),
                            end_to_end_median_ms=float(np.median(wall)), end_to_end_p95_ms=float(np.percentile(wall, 95)),
                            postprocess_mean_ms=float(np.mean(post)), postprocess_p95_ms=float(np.percentile(post, 95)),
                            peak_allocated_mib=max(r["peak_allocated_mib"] for r in group),
                            peak_reserved_mib=max(r["peak_reserved_mib"] for r in group),
                            model_forwards=1, extra_model_forwards=0))
    write_rows(exp.output / "test_resource_summary.csv", summary)
    write_json(exp.output / "resource_provenance.json", dict(device=torch.cuda.get_device_name(),
        total_gpu_mib=torch.cuda.get_device_properties(0).total_memory / 1024**2,
        torch=torch.__version__, cuda=torch.version.cuda, network_shape=model.network_shape, warmup_runs_per_method=warmup,
        frozen_sha256=frozen_hash, benchmark_sha256=sha256(Path(__file__)),
        verified_output_digests=len(rows), timing_scope="Loaded RGB to CPU depth after CUDA synchronization. "
        "Excludes I/O, output verification and dataset scoring. Peak values are from the warmed PyTorch CUDA allocator. "
        "Orders rotate per image. Each pipeline runs exactly one UniDepthV2 forward."))
    for row in summary:
        print(row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    exp = DisplacementExperiment(ROOT / args.config)
    try:
        run(exp)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

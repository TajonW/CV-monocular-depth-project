"""Measure the frozen multiscale comparison using synchronized CUDA inference."""

import argparse
from pathlib import Path

import numpy as np
import torch

from src.metric.engine import MetricDepth
from src.monocular.run_framewise import sha256, write_json
from .benchmark_direction_c_displacement import timed_prediction, verified_inputs
from .patch_depth_fusion import depth_digest
from .run_direction_c import ROOT, read_json, write_rows
from .run_direction_c_displacement import read_test_metrics
from .run_direction_c_multiscale import CONFIG, METHODS, MultiscaleExperiment, parameters


def run(exp):
    frozen, digest = exp.frozen()
    verification = read_json(exp.output / "verification.json")
    if verification["status"] != "passed" or verification["rescored_maps"] != len(exp.test):
        raise ValueError("Benchmark after verifying the official test")
    scores = read_test_metrics(exp.output / "test_metrics.csv")
    repository, checkpoint, warmup = verified_inputs(exp)
    model = MetricDepth(repository, checkpoint)
    settings = parameters(frozen["selected"])
    first, _ = exp.dataset.get(int(exp.test[0]))
    for _ in range(warmup):
        for name in METHODS:
            timed_prediction(exp, model, first, name, settings)
    print(f"Timing {len(exp.test)} images on {torch.cuda.get_device_name()}", flush=True)
    rows = []
    for position, index in enumerate(exp.test):
        index = int(index)
        rgb, _ = exp.dataset.get(index)
        offset = position % len(METHODS)
        for name in METHODS[offset:] + METHODS[:offset]:
            raw, result, timing = timed_prediction(exp, model, rgb, name, settings)
            if (depth_digest(raw) != scores[index, "baseline"]["depth_sha256"]
                    or depth_digest(result) != scores[index, name]["depth_sha256"]):
                raise ValueError(f"Timed prediction differs for NYU {index+1}: {name}")
            rows.append(dict(matlab_index=index+1, method=name, **timing))
        if (position+1) % 100 == 0 or position+1 == len(exp.test):
            print(f"GPU benchmark: {position+1}/{len(exp.test)}", flush=True)
    write_rows(exp.output / "test_resources.csv", rows)
    summary = []
    for name in METHODS:
        group = [r for r in rows if r["method"] == name]
        wall, post = ([r[k] for r in group] for k in ("end_to_end_ms", "postprocess_ms"))
        summary.append(dict(method=name, images=len(group), end_to_end_mean_ms=float(np.mean(wall)),
            end_to_end_median_ms=float(np.median(wall)), end_to_end_p95_ms=float(np.percentile(wall, 95)),
            postprocess_mean_ms=float(np.mean(post)), postprocess_p95_ms=float(np.percentile(post, 95)),
            peak_allocated_mib=max(r["peak_allocated_mib"] for r in group),
            peak_reserved_mib=max(r["peak_reserved_mib"] for r in group), model_forwards=1, extra_model_forwards=0))
    write_rows(exp.output / "test_resource_summary.csv", summary)
    inputs = [Path(__file__), Path(__file__).with_name("benchmark_direction_c_displacement.py")]
    write_json(exp.output / "resource_provenance.json", dict(
        device=torch.cuda.get_device_name(), total_gpu_mib=torch.cuda.get_device_properties(0).total_memory / 1024**2,
        torch=torch.__version__, cuda=torch.version.cuda, network_shape=model.network_shape,
        warmup_runs_per_method=warmup, frozen_sha256=digest, verified_output_digests=len(rows),
        benchmark_source_sha256={p.relative_to(ROOT).as_posix(): sha256(p) for p in inputs},
        timing_scope="Loaded RGB to CPU depth, one model forward, CPU postprocessing and CUDA synchronization. "
        "Method order rotated; disk and scoring excluded. Equal-update control includes both gates to determine its scale. "
        "Peaks are from the warmed PyTorch allocator."))
    for row in summary:
        print(row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    exp = MultiscaleExperiment(ROOT / args.config)
    try:
        run(exp)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

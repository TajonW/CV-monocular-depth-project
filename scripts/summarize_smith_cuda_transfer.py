"""Summarize the frozen four-arm transfer score with common scene resamples."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.improvement.run_smith_scale_calibration import read_json, read_rows, write_json, write_rows


CONTRASTS = ("cpu_change_absrel", "cuda_change_absrel", "contrast_change_absrel")
METRICS = ("absrel", "rmse", "delta1")


def summarize(run):
    config = read_json(run/"frozen_config.json")
    rows = read_rows(run/"per_image.csv")
    tolerance = config["tie_absrel"]
    by_scene = defaultdict(list)
    for row in rows:
        by_scene[row["scene"]].append(row)
    names = sorted(by_scene)
    method_keys = [f"{arm}_{metric}" for arm in config["arms"] for metric in METRICS]
    change_keys = [f"{device}_change_{metric}" for device in ("cpu", "cuda") for metric in METRICS]
    columns = method_keys + change_keys + [CONTRASTS[-1]]

    scenes = []
    for name in names:
        group = by_scene[name]
        scenes.append(dict(scene=name, images=len(group), matlab_ids=";".join(row["matlab_id"] for row in group),
             **{k: float(np.mean([float(row[k]) for row in group])) for k in columns}))
    write_rows(run/"per_scene.csv", scenes)
    sizes = np.array([row["images"] for row in scenes])
    scene_sums = sizes[:, None] * np.array([[row[k] for k in CONTRASTS] for row in scenes])
    settings = config["bootstrap"]
    rng = np.random.default_rng(settings["seed"])
    sampled = rng.integers(len(names), size=(settings["draws"], len(names)))
    distribution = scene_sums[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)[:, None]
    bounds = np.quantile(distribution, (0.025, .975), axis=0).T

    vals = {k: np.array([float(row[k]) for row in rows]) for k in columns}
    means = {arm: {m: float(vals[f"{arm}_{m}"].mean()) for m in METRICS} for arm in config["arms"]}
    comparison = {}
    for j, key in enumerate(CONTRASTS):
        v = vals[key]
        more = dict(images=len(rows), scenes=len(names), absrel_change=float(v.mean()),
            absrel_change_median=float(np.median(v)), absrel_ci=bounds[j].tolist())
        if j < 2:
            device = key.split("_")[0]
            losses = v[v > tolerance]
            more.update(absrel_relative_percent=100.0*more["absrel_change"]/means[f"{device}_raw"]["absrel"],
                improve=int(np.count_nonzero(v < -tolerance)), regress=int(len(losses)),
                tie=int(np.count_nonzero(np.abs(v) <= tolerance)),
                absrel_regression_p95=float(np.quantile(losses,.95)) if len(losses) else None,
                rmse_change_m=float(vals[f"{device}_change_rmse"].mean()),
                delta1_change_pp=float(100*vals[f"{device}_change_delta1"].mean()))
        comparison[key] = more
    def sign(x):
        return "improve" if x < -tolerance else "regress" if x > tolerance else "tie"

    sign_counts = Counter()
    cases = []
    for row in rows:
        a, b = (float(row[k]) for k in CONTRASTS[:2])
        sign_counts[f"cpu_{sign(a)}__cuda_{sign(b)}"] += 1
        if sign(a) != sign(b):
            cases.append({k: row[k] for k in ("matlab_id", "scene", *CONTRASTS, "raw_map_mae_m")})
    cases.sort(key=lambda row: (-abs(float(row[CONTRASTS[-1]])), int(row["matlab_id"])))
    if cases:
        write_rows(run/"discordant_cases.csv", cases)
    else:
        (run/"discordant_cases.csv").write_text("matlab_id,scene,"+",".join(CONTRASTS)+",raw_map_mae_m\n",
                                                 encoding="utf-8")
    raw_mae = [float(r["raw_map_mae_m"]) for r in rows]
    result = dict(images=len(rows), scenes=len(names), arm_means=means, changes=comparison, bootstrap=settings,
        raw_map_mae_m=dict(image_mean=float(np.mean(raw_mae)), image_median=float(np.median(raw_mae)),
                           image_p95=float(np.quantile(raw_mae,.95))),
        raw_map_mean_signed_offset_cuda_minus_cpu_m=float(np.mean([float(r["raw_map_cuda_minus_cpu_m"]) for r in rows])),
        signs=dict(sign_counts), discordant_images=len(cases), discordant_cases_top_5=cases[:5])
    write_json(run/"summary.json", result)
    write_rows(run/"paired_summary.csv", [
        {"contrast": k, **{x:v.get(x) for x in (
            "images","scenes","absrel_change","absrel_change_median","absrel_relative_percent","improve",
            "regress","tie","absrel_regression_p95","rmse_change_m","delta1_change_pp")},
         "absrel_ci_low": v["absrel_ci"][0], "absrel_ci_high": v["absrel_ci"][1]}
        for k,v in comparison.items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    summarize(parser.parse_args().run)


if __name__ == "__main__":
    main()


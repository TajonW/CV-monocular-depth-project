"""Post-hoc CPU-only Direction B curve shrinkage, using frozen fold models."""
import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat

from src.improvement.run_smith_scale_calibration import read_json, read_rows, write_json, write_rows
from src.metric.metrics import evaluate_image


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def keyed(rows, fn):
    table = {fn(row): row for row in rows}
    check(len(rows) == len(table), "Duplicate input identity")
    return table


def reduction(old, new):
    d = new-old
    losses = d[d > 1e-12]
    return dict(mean=float(d.mean()), median=float(np.median(d)), wins=int(np.count_nonzero(d < -1e-12)),
                losses=len(losses), ties=int(np.count_nonzero(np.abs(d) <= 1e-12)),
                loss_p95=float(np.quantile(losses,.95)) if len(losses) else None,
                loss_max=float(losses.max()) if len(losses) else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("old","prior","output","cache-root"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args()
    start = time.perf_counter()
    a.output.mkdir(parents=True, exist_ok=False)
    dependencies = ("split.csv", "prediction_manifest.csv", "fold_models.json", "per_image.csv")
    checksums = {name:digest(a.prior/name) for name in dependencies}
    # Freeze the only variant before scoring any map.
    write_json(a.output/"frozen_config.json", dict(scope="Post-hoc CPU development exploration only",
        candidate="0.5 * frozen out-of-fold curve + 0.5 * (0.94 * raw)", curve_weight=.5,
        tune=False, reuses_folds=True, prior_sha256=checksums,
        comparison="Raw, fixed 0.94, original curve, half curve; loss p95 among regressed images vs raw",
        code_sha256=digest(Path(__file__))))
    ids = keyed([r for r in read_rows(a.prior/"split.csv") if r["role"] == "cv"], lambda r:int(r["matlab_id"]))
    assets = keyed(read_rows(a.prior/"prediction_manifest.csv"), lambda r:int(r["matlab_id"]))
    references = keyed(read_rows(a.prior/"per_image.csv"), lambda r:(int(r["matlab_id"]),r["method"]))
    models = read_json(a.prior/"fold_models.json")
    dev = set(map(int,loadmat(a.old/"data/nyu/splits.mat",variable_names=["trainNdxs"])["trainNdxs"].ravel()))
    check(len(ids) == 240 and set(ids) <= dev and set(ids) <= assets.keys()
          and Counter(r["fold"] for r in ids.values()) == {str(i):48 for i in range(5)}, "Unexpected CV sample")
    methods = ("raw","fixed094","curve","half_curve")
    metrics = ("absrel","rmse","delta1")
    rows = []
    max_diff = 0.
    with h5py.File(a.old/"data/nyu/nyu_depth_v2_labeled.mat","r") as data:
        for i, entry in ids.items():
            asset = assets[i]
            path = (a.cache_root / asset["path"]).resolve()
            check(path.is_relative_to(a.cache_root.resolve()) and "test" not in asset["source"].lower()
                  and "test654" not in path.as_posix().lower() and path.name == f"nyu_{i-1:04d}.npy"
                  and digest(path) == asset["sha256"], f"Unexpected prediction {i}")
            raw = np.load(path, allow_pickle=False)
            check(raw.shape == (480,640) and raw.dtype == np.float32 and np.isfinite(raw).all()
                  and (raw > 0).all(), f"Invalid raw prediction {i}")
            x = raw.astype(np.float64)
            params = models[entry["fold"]]["curve"]
            near, far = params["near_scale"], params["far_scale"]
            curve = np.interp(x, [0,2,4], [0,2*near,4*far])
            curve[x >= 4] = far*x[x >= 4]
            fixed = .94*x
            truth = data["depths"][i-1].T
            row = dict(matlab_id=i, scene=entry["scene"], fold=entry["fold"],
                       prior_tuning_scene=entry["prior_tuning_scene"])
            for method,pred in zip(methods, (x, fixed, curve, .5*curve+.5*fixed)):
                score = evaluate_image(pred, truth)
                row.update({f"{method}_{k}":score[k] for k in (*metrics,"valid_pixels")})
                if method != "half_curve":
                    previous = references[i,method]
                    check(score["valid_pixels"] == int(previous["valid_pixels"]), f"Old mask mismatch {i}")
                    max_diff = max(max_diff, *(abs(score[k]-float(previous[k])) for k in metrics))
            check(len({row[f"{method}_valid_pixels"] for method in methods}) == 1, f"New mask mismatch {i}")
            rows.append(row)
    check(max_diff <= 1e-12, f"Previous metrics differ by {max_diff}")
    write_rows(a.output/"per_image.csv", rows)
    result = {}
    for scope, group in (("cv240",rows), ("exclude_initial_tuning_scenes",[r for r in rows if r["prior_tuning_scene"]=="False"])):
        score = {method:{m:np.array([r[f"{method}_{m}"] for r in group]) for m in metrics} for method in methods}
        aggs = {method:{m:float(v.mean()) for m,v in md.items()} for method,md in score.items()}
        relative_to_raw = {m:reduction(score["raw"]["absrel"],score[m]["absrel"]) for m in methods[1:]}
        relative_to_fixed = {m:reduction(score["fixed094"]["absrel"],score[m]["absrel"]) for m in methods[2:]}
        result[scope] = dict(images=len(group), scenes=len({r["scene"] for r in group}), means=aggs,
             reductions_vs_raw=relative_to_raw, reductions_vs_fixed094=relative_to_fixed)
    result["verified_previous_max_difference"] = max_diff
    result["seconds"] = time.perf_counter()-start
    write_json(a.output/"summary.json", result)
    print(json.dumps(result["cv240"], indent=2))


if __name__ == "__main__":
    main()


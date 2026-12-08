"""Fit one CPU UniDepth scale on a fixed NYU development subsample."""

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
from scipy.io import loadmat

from src.metric.data import NYU
from src.metric.metrics import CROP, MAX_DEPTH, MIN_DEPTH, evaluate_image


ROOT = Path(__file__).resolve().parents[2]
DEV_SPLIT = ROOT / "results/tables/direction_c/development_split.json"
SEED, COUNT = 3202, 60
SCALES = tuple(i / 400 for i in range(340, 461))
METRICS = ("absrel", "rmse", "delta1")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def protocol(old):
    official = loadmat(old / "data/nyu/splits.mat", variable_names=["trainNdxs"])
    development = set(map(int, official["trainNdxs"].ravel()))
    design = read_json(DEV_SPLIT)
    pools = {group: [index + 1 for index in design[f"{key}_indices_zero_based"]]
             for group, key in (("tune", "tuning"), ("validation", "validation"))}
    tune, validation = map(set, pools.values())
    if (len(pools["tune"]), len(pools["validation"]), len(tune), len(validation)) != (600, 195, 600, 195):
        raise ValueError("Unexpected Direction C development split sizes")
    if tune & validation or tune | validation != development or not development <= set(range(1, 1450)):
        raise ValueError("Invalid Direction C development partition")
    rng = np.random.default_rng(SEED)
    selected = {group: sorted(map(int, rng.choice(ids, COUNT, replace=False)))
                for group, ids in pools.items()}
    settings = dict(seed=SEED, rng="NumPy default_rng / PCG64", sample_size_per_group=COUNT,
                    split_source=str(DEV_SPLIT.relative_to(ROOT)),
                    sampling="Draw tune then validation, without replacement from each stored pool order",
                    candidate_scales=list(SCALES),
                    objective="Mean of per-image AbsRel on tuning images",
                    selection="Minimize objective, then distance to 1, then the smaller scale",
                    baseline_scale=1.0, crop=list(CROP), prediction_clip_m=[MIN_DEPTH, MAX_DEPTH],
                    truth_valid="finite, strictly between 0.001 and 10 metres",
                    prediction="CPU FP32, scale raw depth before scoring clip")
    return settings, pools, selected


def load_legacy(old):
    spec = importlib.util.spec_from_file_location("smith_cpu_evaluator", old / "src/metric/evaluate_nyu.py")
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    return legacy


def old_cache_index(old, legacy, development):
    root = old / "outputs/nyu/unidepth_v2_vits14_dev15"
    record = read_json(root / "run.json")
    expected = dict(split="dev", device="CPU", precision="float32", cpu_threads=4, count=15, completed=True,
                    model=legacy.MODEL_ID, model_revision=legacy.MODEL_REVISION,
                    upstream_commit=legacy.UPSTREAM_COMMIT, weight_sha256=legacy.WEIGHT_SHA256,
                    config_sha256=legacy.CONFIG_SHA256, splits_sha256=legacy.sha256(old / "data/nyu/splits.mat"))
    if any(record[key] != value for key, value in expected.items()):
        raise ValueError("Legacy development cache provenance mismatch")
    rows = {}
    for row in read_rows(root / "per_image.csv"):
        image_id = int(row["index_matlab"])
        filename = f"predictions/nyu_{image_id - 1:04d}.npy"
        if (image_id not in development or image_id in rows or int(row["index_python"]) != image_id - 1
                or row["prediction_file"] != filename):
            raise ValueError(f"Legacy cache index mismatch for MATLAB ID {image_id}")
        rows[image_id] = (root / filename, row)
    if len(rows) != 15:
        raise ValueError("Expected 15 legacy development predictions")
    return record, rows


def check_prediction(depth):
    if depth.shape != (480, 640) or depth.dtype != np.float32 or not np.isfinite(depth).all() or depth.min() <= 0:
        raise ValueError("Expected finite, positive, uncut 480x640 FP32 metric depth")
    return depth


def load_prediction(path):
    return check_prediction(np.load(path, allow_pickle=False))


def smoke_test(output, dataset, legacy, cached):
    start = perf_counter()
    rows = []
    old_error = new_error = 0.0
    for image_id, (path, reference) in cached.items():
        rgb, truth = dataset.get(image_id - 1)
        depth = load_prediction(path)
        if (float(depth.min()), float(depth.max())) != tuple(float(reference[k]) for k in ("prediction_min_m", "prediction_max_m")):
            raise ValueError(f"Cache file disagrees with legacy range for MATLAB ID {image_id}")
        original = evaluate_image(depth, truth)
        scaled = evaluate_image(depth.astype(np.float64) * 1.0, truth)
        old = legacy.evaluate_depth(depth, truth)
        values = [old[k] for k in ("absrel", "rmse_m", "delta1")]
        recorded = [float(reference[k]) for k in ("absrel", "rmse_m", "delta1")]
        observed = [original[k] for k in METRICS]
        np.testing.assert_allclose(values, recorded, rtol=0, atol=1e-12)
        np.testing.assert_allclose(observed, values, rtol=0, atol=1e-12)
        if scaled != original or original["valid_pixels"] != old["valid_pixels"] or old["valid_pixels"] != int(reference["valid_pixels"]):
            raise ValueError(f"Scale=1 or scoring mask mismatch for MATLAB ID {image_id}")
        old_error = max(old_error, max(abs(a - b) for a, b in zip(values, recorded)))
        new_error = max(new_error, max(abs(a - b) for a, b in zip(observed, values)))
        rows.append(dict(matlab_id=image_id, python_index=image_id - 1, **original))
        if len(rows) == 1:
            legacy.save_preview(output / "smoke_orientation.jpg", image_id - 1, rgb, truth, depth)
    write_rows(output / "smoke_metrics.csv", rows)
    result = dict(images=len(rows), valid_pixels=sum(r["valid_pixels"] for r in rows),
                  means={key: mean(r[key] for r in rows) for key in METRICS},
                  max_metric_difference_scale_1=0.0, max_metric_difference_vs_legacy_evaluator=new_error,
                  max_metric_difference_legacy_evaluator_vs_saved_csv=old_error, seconds=perf_counter() - start)
    write_json(output / "smoke_check.json", result)
    print(f"Smoke check passed for {len(rows)} legacy development predictions.", flush=True)
    return result


def scene_audit(dataset, output, pools, selected):
    if "scenes" not in dataset.file:
        write_json(output / "scenes.json", {"available": False})
        return
    refs = dataset.file["scenes"]
    by_id = {image_id: "".join(map(chr, dataset.file[refs[0, image_id - 1]][()].ravel()))
             for ids in pools.values() for image_id in ids}
    result = {"available": True, "source": "NYU labeled HDF5 scenes"}
    for title, groups in (("full_development_partition", pools), ("sample", selected)):
        tune, validation = ({by_id[i] for i in groups[name]} for name in ("tune", "validation"))
        result[title] = dict(tune_scenes=len(tune), validation_scenes=len(validation),
                             shared_scenes=sorted(tune & validation))
    result["sample_scene_by_matlab_id"] = {i: by_id[i] for ids in selected.values() for i in ids}
    write_json(output / "scenes.json", result)


def cache_predictions(output, old, legacy, dataset, selected, cached, provenance):
    start = perf_counter()
    ids = [i for group in selected.values() for i in group]
    storage = output / "predictions"
    storage.mkdir(exist_ok=True)
    model = None
    load_seconds = warmup_seconds = 0.0
    rows = []
    for image_id in ids:
        path = storage / f"nyu_{image_id - 1:04d}.npy"
        receipt = path.with_suffix(".json")
        if receipt.exists():
            row = read_json(receipt)
            if row["matlab_id"] != image_id or row["sha256"] != legacy.sha256(path):
                raise ValueError(f"Run cache fails identity check for {image_id}")
            rows.append(row)
            continue
        if image_id in cached:
            depth = load_prediction(cached[image_id][0])
            source, seconds = "legacy_cpu_dev15", 0.0
        else:
            if model is None:
                import torch

                if torch.__version__ != provenance["versions"]["torch"] or torch.version.cuda is not None:
                    raise ValueError("Use the legacy CPU-only PyTorch environment")
                args = argparse.Namespace(model_repo=old / "external/UniDepth", cpu_threads=4,
                                          checkpoint=old / "checkpoints/nyu/unidepth-v2-vits14")
                start_load = perf_counter()
                model, _ = legacy.load_model(args)
                if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()):
                    raise ValueError("Expected CPU FP32 model parameters")
                load_seconds = perf_counter() - start_load
                rgb = legacy.read_rgb(dataset.file["images"], image_id - 1)
                warm_start = perf_counter()
                check_prediction(legacy.predict(model, rgb))
                warmup_seconds = perf_counter() - warm_start
                print(f"CPU model loaded in {load_seconds:.2f}s, warm-up {warmup_seconds:.2f}s.", flush=True)
            rgb = legacy.read_rgb(dataset.file["images"], image_id - 1)
            infer_start = perf_counter()
            depth = check_prediction(legacy.predict(model, rgb))
            source, seconds = "new_cpu_fp32", perf_counter() - infer_start
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as stream:
            np.save(stream, depth, allow_pickle=False)
        temp.replace(path)
        row = dict(matlab_id=image_id, path=str(path.relative_to(output)), source=source,
                   inference_seconds=seconds, sha256=legacy.sha256(path))
        write_json(receipt, row)
        rows.append(row)
        if len(rows) % 10 == 0 or len(rows) == len(ids):
            print(f"Prediction cache {len(rows)}/{len(ids)}.", flush=True)
    write_rows(output / "prediction_cache.csv", rows)
    inferred = [row["inference_seconds"] for row in rows if row["source"] == "new_cpu_fp32"]
    stats = dict(images=len(rows), reused=len(rows) - len(inferred), newly_inferred=len(inferred),
                 inference_seconds=sum(inferred), mean_inference_seconds=mean(inferred) if inferred else 0.0,
                 model_load_seconds=load_seconds, warmup_seconds=warmup_seconds,
                 cache_stage_seconds=perf_counter() - start)
    write_json(output / "cache_summary.json", stats)
    return {row["matlab_id"]: output / row["path"] for row in rows}, stats


def fit_scale(output, dataset, ids, predictions):
    start = perf_counter()
    total = np.zeros(len(SCALES))
    y0, y1, x0, x1 = CROP
    crop = np.s_[y0:y1, x0:x1]
    for image_id in ids:
        raw = load_prediction(predictions[image_id])[crop].astype(np.float64)
        truth = dataset.file["depths"][image_id - 1].T[crop].astype(np.float64)
        valid = np.isfinite(truth) & (truth > MIN_DEPTH) & (truth < MAX_DEPTH)
        if not valid.any():
            raise ValueError(f"No evaluation pixels for {image_id}")
        raw, truth = raw[valid], truth[valid]
        weight = 1.0 / truth
        loss = np.empty_like(raw)
        for i, scale in enumerate(SCALES):
            np.multiply(raw, scale, out=loss)
            np.clip(loss, MIN_DEPTH, MAX_DEPTH, out=loss)
            np.subtract(loss, truth, out=loss)
            np.abs(loss, out=loss)
            total[i] += np.mean(np.multiply(loss, weight, out=loss))
    scores = total / len(ids)
    best = min(range(len(SCALES)), key=lambda i: (scores[i], abs(i - SCALES.index(1.0)), i))
    write_rows(output / "tune_grid.csv", [dict(scale=scale, mean_absrel=float(score), selected=i == best)
                                         for i, (scale, score) in enumerate(zip(SCALES, scores))])
    frozen = dict(scale=SCALES[best], tune_images=len(ids), tune_baseline_absrel=float(scores[SCALES.index(1.0)]),
                  tune_calibrated_absrel=float(scores[best]), at_grid_endpoint=best in (0, len(SCALES) - 1))
    path = output / "frozen_scale.json"
    if path.exists() and read_json(path) != frozen:
        raise ValueError("Recomputed scale differs from the existing frozen result")
    write_json(path, frozen)
    print(f"Frozen scale {frozen['scale']:.4f} using tuning images only.", flush=True)
    return frozen, perf_counter() - start


def validate(output, dataset, ids, predictions, scale):
    start = perf_counter()
    rows = []
    for image_id in ids:
        truth = dataset.file["depths"][image_id - 1].T
        raw = load_prediction(predictions[image_id]).astype(np.float64)
        baseline = evaluate_image(raw, truth)
        calibrated = evaluate_image(scale * raw, truth)
        rows.append(dict(matlab_id=image_id, valid_pixels=baseline["valid_pixels"],
                         **{f"baseline_{key}": baseline[key] for key in METRICS},
                         **{f"calibrated_{key}": calibrated[key] for key in METRICS},
                         absrel_delta=calibrated["absrel"] - baseline["absrel"]))
    write_rows(output / "validation_metrics.csv", rows)
    change = [row["absrel_delta"] for row in rows]
    return dict(images=len(rows), valid_pixels=sum(row["valid_pixels"] for row in rows),
                **{name: {key: mean(row[f"{name}_{key}"] for row in rows) for key in METRICS}
                   for name in ("baseline", "calibrated")},
                absrel_delta=dict(mean=mean(change), median=median(change), wins=sum(x < 0 for x in change),
                                   losses=sum(x > 0 for x in change), ties=sum(x == 0 for x in change)),
                seconds=perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    parser.add_argument("--old-clone", type=Path, default=ROOT.parent / "CV-monocular-depth-project-3")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output, old = args.output.resolve(), args.old_clone.resolve()
    if not output.is_relative_to(ROOT / "outputs"):
        parser.error("Put the isolated run directory under this clone's outputs/")
    plan, pools, selected = protocol(old)
    if args.stage == "plan":
        output.mkdir(parents=True, exist_ok=False)
        for group, ids in selected.items():
            write_json(output / f"{group}_ids.json", ids)
        write_json(output / "plan.json", plan)
        print(f"Saved both fixed development ID lists and search grid in {output}.", flush=True)
        return
    if read_json(output / "plan.json") != plan or any(
        read_json(output / f"{group}_ids.json") != ids for group, ids in selected.items()
    ):
        raise ValueError("The recorded plan or samples differ from the fixed design")
    if (output / "summary.json").exists():
        parser.error("This run is already complete")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    start = perf_counter()
    legacy = load_legacy(old)
    provenance, cached = old_cache_index(old, legacy, {i for ids in pools.values() for i in ids})
    dataset = NYU(old / "data/nyu/nyu_depth_v2_labeled.mat")
    try:
        smoke = smoke_test(output, dataset, legacy, cached)
        scene_audit(dataset, output, pools, selected)
        prediction_paths, stats = cache_predictions(output, old, legacy, dataset, selected, cached, provenance)
        frozen, fit_seconds = fit_scale(output, dataset, selected["tune"], prediction_paths)
        validation = validate(output, dataset, selected["validation"], prediction_paths, frozen["scale"])
    finally:
        dataset.close()
    result = dict(scale=frozen, smoke=smoke, cache=stats, fit_seconds=fit_seconds, validation=validation,
                  wall_seconds=perf_counter() - start)
    write_json(output / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

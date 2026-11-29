"""Compare semantic and instance depth refinement under the frozen NYU protocol."""

import argparse
import csv
from itertools import product
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml

from src.metric.data import NYU, load_splits
from src.metric.metrics import MAX_DEPTH, MIN_DEPTH, evaluate_image
from src.monocular.run_framewise import sha256, write_json
from .edge_refinement import guided_filter, mix
from .run_direction_c import ROOT, boundary_weights, crop_masks, grayscale, read_json, read_prediction, relative_errors, region_mean, write_rows
from .seg_refinement import distance_from_boundary, label_boundaries, local_regions, refine, regional_candidates

NEW = ("semantic", "instance")
METHODS = ("baseline", "local_rgb", *NEW)
SCORES = ("absrel", "rmse", "delta1", "boundary_absrel", "nonboundary_absrel", "same_class_instance_absrel")


def verify_identity(files):
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}


def load_seg(settings, split, ids):
    cache = ROOT / settings["segmentation_cache"]
    manifest = read_json(cache / f"{split}_manifest.json")
    rows = {row["index"]: row for row in manifest["rows"]}
    if sha256(cache / "model.json") != manifest["model_sha256"] or set(rows) != set(ids):
        raise ValueError(f"Unexpected {split} cache indices or model hash")

    def load(index):
        path = cache / "predictions" / f"{index:06d}.npz"
        row = rows[index]
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Segmentation cache hash mismatch for {index}")
        with np.load(path, allow_pickle=False) as data:
            maps = [data[k] for k in ("classes", "regions")]
        if any(a.shape != (480, 640) or a.dtype != np.int16 for a in maps):
            raise ValueError("Expected two aligned native-size label maps")
        if not np.array_equal(maps[0] < 0, maps[1] < 0):
            raise ValueError("Semantic and instance maps must share their void mask")
        return dict(zip(NEW, maps)), row

    return load, manifest


def aliases(original_run):
    with (original_run / "test_metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {(int(row["index_zero_based"]), row["method"]): row for row in rows}


class Experiment:
    def __init__(self, cfg, config_path):
        self.cfg = cfg
        self.original_run = ROOT / cfg["rgb_run"]
        self.old = read_json(self.original_run / "frozen_config.json")
        self.design = read_json(self.original_run / "development_split.json")
        self.depth_cfg = self.old["settings"]
        metric_config = ROOT / self.depth_cfg["metric_config"]
        metric = yaml.safe_load(metric_config.read_text())
        self.development, self.test = (a.tolist() for a in load_splits(ROOT / metric["splits"]))
        self.output = ROOT / cfg["output_dir"]
        self.dataset = NYU(ROOT / metric["dataset"])
        cv2.setNumThreads(metric["opencv_threads"])
        cache = ROOT / cfg["segmentation_cache"]
        self.identity = verify_identity([
            config_path, metric_config, Path(__file__), Path(__file__).with_name("seg_refinement.py"),
            Path(__file__).with_name("run_direction_c.py"), Path(__file__).with_name("edge_refinement.py"),
            ROOT / "src/metric/metrics.py", ROOT / metric["splits"], cache / "model.json",
            self.original_run / "frozen_config.json", self.original_run / "development_split.json",
        ])
        tune, val = (set(self.design[name]) for name in ("tuning_indices_zero_based", "validation_indices_zero_based"))
        if tune & val or (tune | val) != set(self.development):
            raise ValueError("Expected original 600/195 development split")

    def depth_reader(self, test):
        if test:
            folder = ROOT / self.depth_cfg["baseline_run"]
            original = read_json(folder / "manifest.json")
            if original["evaluated_indices_zero_based"] != self.test:
                raise ValueError("Test cache does not match the official split")
            hashes = {int(Path(k.replace("\\", "/")).stem): v
                      for k, v in read_json(folder / "prediction_sha256.json").items()}
        else:
            folder = ROOT / self.cfg["depth_dev_cache"]
            manifest = read_json(folder / "manifest.json")
            if manifest["indices_zero_based"] != self.development:
                raise ValueError("Development depth cache does not match the official split")
            hashes = {int(k): v for k, v in manifest["prediction_hashes"].items()}
        return lambda i: read_prediction(folder, i, hashes[i])

    def get_candidates(self, depth, labels, weights, radii):
        update, interior = local_regions(depth, labels, weights, self.cfg["contour_band_px"],
                                         self.cfg["interior_distance_px"])
        return {r: regional_candidates(depth, labels, update, interior, r, self.cfg["min_samples"]) for r in radii}

    def rgb_refinement(self, rgb, depth, weights):
        params = self.old["filter"]
        q = guided_filter(grayscale(rgb), depth, params["radius"], params["epsilon"])
        return mix(depth, q, params["alpha"], weights)

    def compare(self, ids, read_seg, params, test=False, title="Evaluation", ablation=False):
        read_depth = self.depth_reader(test)
        rows, fixed_rows = [], []
        expected = aliases(self.original_run) if test else None
        for order, index in enumerate(ids, 1):
            rgb, truth = self.dataset.get(index)
            depth = read_depth(index)
            labels, compute = read_seg(index)
            start = perf_counter()
            weights = boundary_weights(depth, self.depth_cfg)
            weight_ms = (perf_counter() - start) * 1000
            start = perf_counter()
            rgb_map = self.rgb_refinement(rgb, depth, weights)
            if test:
                cached_rgb = np.load(self.original_run / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
                if not np.array_equal(rgb_map, cached_rgb):
                    raise ValueError(f"RGB reference no longer matches its frozen output: {index}")
            rgb_ms = (perf_counter() - start) * 1000 + weight_ms
            views = {"baseline": (depth, 0.0, 0, 0), "local_rgb": (rgb_map, rgb_ms, 0, 0)}
            fixed = {}
            for name in NEW:
                arguments = params[name]
                radius, alpha = arguments["radius"], arguments["alpha"]
                start = perf_counter()
                candidates = self.get_candidates(depth, labels[name], weights, [radius])[radius]
                prediction = refine(depth, weights, candidates, alpha)
                elapsed = (perf_counter() - start) * 1000 + weight_ms
                if not np.array_equal(prediction[weights == 0], depth[weights == 0]):
                    raise ValueError(f"Changed pixels outside the depth candidate band: {index}")
                views[name] = prediction, elapsed, compute["ms"], compute["peak_mib"]
                if ablation:
                    setting = self.cfg["ablation"]
                    new_candidates = candidates if setting["radius"] == radius else self.get_candidates(
                        depth, labels[name], weights, [setting["radius"]])[setting["radius"]]
                    fixed[name] = refine(depth, weights, new_candidates, setting["alpha"])
                if test:
                    path = self.output / name / f"{index:06d}.npy"
                    np.save(path, prediction, allow_pickle=False)
            crop, valid, gt_band, gt = crop_masks(truth, self.depth_cfg)
            shared_band = (distance_from_boundary(label_boundaries(labels["instance"], labels["semantic"]))[crop]
                           <= self.cfg["contour_band_px"])[valid] & gt_band
            for name, (prediction, millis, seg_ms, vram) in views.items():
                err = relative_errors(prediction, crop, valid, gt)
                row = dict(index_zero_based=index, matlab_index=index + 1, method=name,
                           **evaluate_image(prediction, truth), boundary_absrel=region_mean(err, gt_band),
                           nonboundary_absrel=region_mean(err, ~gt_band),
                           same_class_instance_absrel=region_mean(err, shared_band),
                           boundary_pixels=int(gt_band.sum()), same_class_instance_pixels=int(shared_band.sum()),
                           changed_fraction=float((prediction[crop][valid] != depth[crop][valid]).mean()),
                           segment_valid_fraction=compute["valid_fraction"], refine_ms=millis,
                           segmentation_ms=seg_ms, extra_ms=millis + seg_ms, segmentation_peak_mib=vram)
                if test and name in ("baseline", "local_rgb"):
                    ref = expected[index, name]
                    np.testing.assert_allclose([row[k] for k in SCORES[:5]], [float(ref[k]) for k in SCORES[:5]],
                                               rtol=1e-10, atol=1e-12)
                rows.append(row)
            for name, pred in fixed.items():
                err = relative_errors(pred, crop, valid, gt)
                fixed_rows.append(dict(index_zero_based=index, matlab_index=index + 1, method=name,
                                       absrel=float(err.mean()), boundary_absrel=region_mean(err, gt_band),
                                       same_class_instance_absrel=region_mean(err, shared_band),
                                       same_class_instance_pixels=int(shared_band.sum())))
            if order % 50 == 0 or order == len(ids):
                print(f"{title}: {order}/{len(ids)} images", flush=True)
        return rows, fixed_rows

    def tune(self, load_segmentation):
        ids = self.design["tuning_indices_zero_based"]
        read_depth = self.depth_reader(False)
        variants = list(product(self.cfg["radii"], self.cfg["alphas"]))
        values = {name: np.empty((len(variants), len(ids), 2)) for name in NEW}
        baseline = np.empty(len(ids))
        for k, index in enumerate(ids):
            _, truth = self.dataset.get(index)
            depth = read_depth(index)
            weights = boundary_weights(depth, self.depth_cfg)
            labels, _ = load_segmentation(index)
            crop, valid, gt_band, gt = crop_masks(truth, self.depth_cfg)
            baseline[k] = relative_errors(depth, crop, valid, gt).mean()
            for name in NEW:
                candidates = self.get_candidates(depth, labels[name], weights, self.cfg["radii"])
                for v, (r, alpha) in enumerate(variants):
                    result = refine(depth, weights, candidates[r], alpha)
                    err = relative_errors(result, crop, valid, gt)
                    values[name][v, k] = (err.mean(), region_mean(err, gt_band))
            if (k + 1) % 50 == 0 or k + 1 == len(ids):
                print(f"Independent grid search: {k + 1}/{len(ids)} images", flush=True)
        grid, selection = [], {}
        for name in NEW:
            candidates = []
            for (r, alpha), (full, boundary) in zip(variants, np.nanmean(values[name], axis=1)):
                difference = float(full - baseline.mean())
                candidates.append(dict(method=name, radius=r, alpha=alpha, absrel=float(full), boundary_absrel=float(boundary),
                                       delta_absrel=difference, within_budget=difference <= self.depth_cfg["max_absrel_increase"]))
            allowed = [row for row in candidates if row["within_budget"]]
            best = (min(allowed, key=lambda row: (row["boundary_absrel"], row["absrel"])) if allowed
                    else min(candidates, key=lambda row: (row["absrel"], row["boundary_absrel"])))
            selection[name] = best
            for row in candidates:
                grid.append(dict(**row, selected=row is best))
        return grid, selection


def summarize(rows, methods=METHODS):
    summary = {}
    for name in methods:
        group = [row for row in rows if row["method"] == name]
        row = {"method": name, "n": len(group)}
        for key in (*SCORES, "changed_fraction", "segment_valid_fraction", "refine_ms", "segmentation_ms", "extra_ms"):
            eligible = [item[key] for item in group if key in item and item[key] is not None]
            if eligible:
                row[key] = float(np.mean(eligible))
        row["same_class_images"] = sum(r["same_class_instance_pixels"] > 0 for r in group)
        row["same_class_pixels"] = sum(r["same_class_instance_pixels"] for r in group)
        if "segmentation_peak_mib" in group[0]:
            row["segmentation_peak_mib"] = max(r["segmentation_peak_mib"] for r in group)
        summary[name] = row
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "test"))
    parser.add_argument("--config", default="configs/direction_c_seg.yaml")
    args = parser.parse_args()
    path = ROOT / args.config
    exp = Experiment(yaml.safe_load(path.read_text()), path)
    folder = exp.output
    folder.mkdir(parents=True, exist_ok=True)
    try:
        if args.stage == "pilot":
            ids = exp.design["curated_indices_zero_based"] + exp.design["random_pilot_indices_zero_based"]
            load, manifest = load_seg(exp.cfg, "pilot", ids)
            rows, _ = exp.compare(ids, load, dict.fromkeys(NEW, exp.cfg["ablation"]), title="Pilot")
            write_rows(folder / "pilot_metrics.csv", rows)
            write_json(folder / "pilot_summary.json", dict(segmentation_ms=manifest["mean_ms"],
                       segmentation_peak_mib=manifest["peak_allocated_mib"], methods=summarize(rows)))
        elif args.stage == "development":
            load, _ = load_seg(exp.cfg, "development", exp.development)
            grid, selection = exp.tune(load)
            write_rows(folder / "development_grid.csv", grid)
            rows, fixed = exp.compare(exp.design["validation_indices_zero_based"], load, selection,
                                      title="Held-out development validation", ablation=True)
            write_rows(folder / "validation_metrics.csv", rows)
            write_rows(folder / "fixed_parameter_ablation.csv", fixed)
            write_json(folder / "frozen_config.json", dict(identity=exp.identity, selection=selection,
                       validation=summarize(rows), ablation=summarize(fixed, NEW), settings=exp.cfg))
            print("Frozen independently:", selection, flush=True)
        else:
            frozen = read_json(folder / "frozen_config.json")
            if frozen["identity"] != exp.identity:
                raise ValueError("Configuration or code changed since freezing")
            load, manifest = load_seg(exp.cfg, "test", exp.test)
            for name in NEW:
                (folder / name).mkdir()
            rows, _ = exp.compare(exp.test, load, frozen["selection"], test=True, title="Official test")
            write_rows(folder / "test_metrics.csv", rows)
            statistics = summarize(rows)
            write_rows(folder / "test_comparison.csv", list(statistics.values()))
            write_json(folder / "test_summary.json", dict(
                methods=statistics, segmentation_ms=manifest["mean_ms"], segmentation_peak_mib=manifest["peak_allocated_mib"],
                gpu=manifest["gpu"], frozen_sha256=sha256(folder / "frozen_config.json"),
                original_and_rgb_metrics_match_all_saved_rows=True,
                timing_note="CPU times measured in this process; cached OneFormer time added for the segmentation methods. RGB timing includes RGB and depth candidate processing."
            ))
            for row in statistics.values():
                print(row, flush=True)
    finally:
        exp.dataset.close()


if __name__ == "__main__":
    main()

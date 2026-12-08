"""Pilot, tune and evaluate RGB plus instance refinement using cached NYU inputs."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml

from src.metric.metrics import evaluate_image
from src.monocular.run_framewise import sha256, write_json
from .hybrid_refinement import blend, instance_gate
from .run_direction_c import boundary_weights, crop_masks, read_json, relative_errors, region_mean, write_rows
from .run_direction_c_seg import Experiment, ROOT, aliases, load_seg, verify_identity
from .seg_refinement import refine

METHODS = ("baseline", "local_rgb", "instance", "hybrid")
METRICS = ("absrel", "rmse", "delta1", "boundary_absrel", "nonboundary_absrel",
           "gate_absrel", "gate_boundary_absrel")


def summarize(rows):
    methods = []
    for name in METHODS:
        group = [row for row in rows if row["method"] == name]
        row = dict(method=name, images=len(group))
        for key in (*METRICS, "changed_vs_original_fraction", "changed_vs_rgb_fraction",
                    "gate_fraction", "offline_cpu_ms", "oneformer_ms", "added_pipeline_ms"):
            values = [item[key] for item in group if item[key] is not None]
            row[key] = float(np.mean(values)) if values else None
        row.update(gate_images=sum(r["gate_pixels"] > 0 for r in group),
                   gate_pixels=sum(r["gate_pixels"] for r in group),
                   gate_boundary_images=sum(r["gate_boundary_pixels"] > 0 for r in group),
                   gate_boundary_pixels=sum(r["gate_boundary_pixels"] for r in group))
        methods.append(row)
    return methods


class HybridExperiment:
    def __init__(self, config):
        self.cfg = yaml.safe_load(config.read_text())
        seg_path = ROOT / self.cfg["segmentation_config"]
        self.seg = Experiment(yaml.safe_load(seg_path.read_text()), seg_path)
        self.folder = ROOT / self.cfg["output_dir"]
        self.folder.mkdir(parents=True, exist_ok=True)
        rgb_path = self.seg.original_run / "frozen_config.json"
        instance_path = self.seg.output / "frozen_config.json"
        instance_parameters = read_json(instance_path)
        if instance_parameters["identity"] != self.seg.identity:
            raise ValueError("Original segmentation experiment no longer matches its frozen inputs")
        self.instance_parameters = instance_parameters["selection"]["instance"]
        self.identity = self.seg.identity | verify_identity([
            config, Path(__file__), Path(__file__).with_name("hybrid_refinement.py"),
            rgb_path, instance_path,
        ])
        # Cache encoding: stuff IDs are category IDs; each thing ID is 150 + segment ID.
        self.thing_id_start = 150

    def maps(self, index, load_depth, load_masks, test):
        rgb, truth = self.seg.dataset.get(index)
        d = load_depth(index)
        labels, row = load_masks(index)
        ids = labels["instance"]
        start = perf_counter()
        weights = boundary_weights(d, self.seg.depth_cfg)
        weight_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        rgb_map = self.seg.rgb_refinement(rgb, d, weights)
        rgb_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        r = self.instance_parameters["radius"]
        candidate = self.seg.get_candidates(d, ids, weights, [r])[r]
        instance = refine(d, weights, candidate, self.instance_parameters["alpha"])
        instance_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        gate, pairs = instance_gate(ids, candidate, self.cfg["min_relative_depth_jump"],
                                    self.cfg["contour_band_px"], self.thing_id_start)
        gate_ms = (perf_counter() - start) * 1000
        if test:
            rgb_saved = np.load(self.seg.original_run / f"test_refined_depth/{index:06d}.npy", allow_pickle=False)
            ins_saved = np.load(self.seg.output / f"instance/{index:06d}.npy", allow_pickle=False)
            if not np.array_equal(rgb_map, rgb_saved) or not np.array_equal(instance, ins_saved):
                raise ValueError(f"Frozen reference depth changed for {index}")
            rgb_map, instance = rgb_saved, ins_saved
        timings = (weight_ms, rgb_ms, instance_ms, gate_ms, row["ms"])
        return (d, rgb_map, instance), gate, pairs, rgb, truth, timings

    def evaluate(self, ids, masks, beta, title, test=False):
        rows = []
        old = aliases(self.seg.output) if test else None
        load = self.seg.depth_reader(test)
        for order, index in enumerate(ids, 1):
            if order == 1:
                self.maps(index, load, masks, test)
            depths, gate, pairs, _, truth, times = self.maps(index, load, masks, test)
            raw, rgb_depth, instance_depth = depths
            weight_ms, rgb_ms, instance_ms, gate_ms, oneformer = times
            start = perf_counter()
            hybrid = blend(rgb_depth, instance_depth, gate, beta)
            blend_ms = (perf_counter() - start) * 1000
            if not np.array_equal(hybrid[gate == 0], rgb_depth[gate == 0]):
                raise RuntimeError(f"Hybrid modified RGB outside its accepted band for {index}")
            if test:
                np.save(self.folder / "test_hybrid_depth" / f"{index:06d}.npy", hybrid, allow_pickle=False)
            crop, valid, boundary, gt = crop_masks(truth, self.seg.depth_cfg)
            active = gate[crop][valid] > 0
            inside = active & boundary
            cpu = (0., weight_ms + rgb_ms, weight_ms + instance_ms,
                   weight_ms + rgb_ms + instance_ms + gate_ms + blend_ms)
            gpu = (0., 0., oneformer, oneformer)
            for name, depth, cpu_ms, gpu_ms in zip(METHODS, (*depths, hybrid), cpu, gpu):
                errors = relative_errors(depth, crop, valid, gt)
                flat_prediction = depth[crop][valid]
                row = dict(
                    index_zero_based=index, matlab_index=index + 1, method=name, **evaluate_image(depth, truth),
                    boundary_absrel=region_mean(errors, boundary), nonboundary_absrel=region_mean(errors, ~boundary),
                    gate_absrel=region_mean(errors, active), gate_boundary_absrel=region_mean(errors, inside),
                    boundary_pixels=int(boundary.sum()), gate_pixels=int(active.sum()),
                    gate_boundary_pixels=int(inside.sum()), accepted_neighbor_pairs=pairs,
                    gate_fraction=float(active.mean()),
                    changed_vs_original_fraction=float((flat_prediction != raw[crop][valid]).mean()),
                    changed_vs_rgb_fraction=float((flat_prediction != rgb_depth[crop][valid]).mean()),
                    offline_cpu_ms=cpu_ms, oneformer_ms=gpu_ms, added_pipeline_ms=cpu_ms + gpu_ms,
                )
                if test and name != "hybrid":
                    keys = (*METRICS[:5], "valid_pixels", "boundary_pixels")
                    np.testing.assert_allclose([row[k] for k in keys], [float(old[index, name][k]) for k in keys],
                                               rtol=1e-10, atol=1e-12)
                rows.append(row)
            if order % 100 == 0 or order == len(ids):
                print(f"{title}: {order}/{len(ids)} images", flush=True)
        return rows

    def select(self, masks):
        load = self.seg.depth_reader(False)
        ids = self.seg.design["tuning_indices_zero_based"]
        betas = [0., *self.cfg["betas"]]
        scores = np.full((len(betas), len(ids), 2), np.nan)
        for j, index in enumerate(ids):
            (_, rgb_depth, instance), gate, _, _, truth, _ = self.maps(index, load, masks, False)
            crop, valid, boundary, gt = crop_masks(truth, self.seg.depth_cfg)
            for i, beta in enumerate(betas):
                errors = relative_errors(blend(rgb_depth, instance, gate, beta), crop, valid, gt)
                scores[i, j] = (errors.mean(), region_mean(errors, boundary))
            if (j + 1) % 100 == 0 or j + 1 == len(ids):
                print(f"Tuning: {j + 1}/{len(ids)} images", flush=True)
        table = []
        means = np.nanmean(scores, axis=1)
        for beta, (absrel, edge) in zip(betas, means):
            delta = float(absrel - means[0, 0])
            table.append(dict(beta=beta, absrel=float(absrel), boundary_absrel=float(edge),
                              delta_absrel_vs_rgb=delta, delta_boundary_vs_rgb=float(edge - means[0, 1]),
                              within_budget=delta <= self.cfg["max_absrel_increase_from_rgb"]))
        feasible = [row for row in table[1:] if row["within_budget"]]
        # Beta zero is a reference. Keep one nonzero condition for the diagnostic comparison.
        best = (min(feasible, key=lambda r: (r["boundary_absrel"], r["absrel"], r["beta"])) if feasible
                else min(table[1:], key=lambda r: (r["absrel"], r["boundary_absrel"], r["beta"])))
        for row in table:
            row["selected"] = row is best
        return best, table


def compare_to_rgb(rows):
    reference = [r for r in rows if r["method"] == "local_rgb"]
    hybrid = [r for r in rows if r["method"] == "hybrid"]
    output = {}
    for key in ("absrel", "boundary_absrel", "gate_absrel", "gate_boundary_absrel"):
        differences = np.asarray([b[key] - a[key] for a, b in zip(reference, hybrid, strict=True)
                                  if a[key] is not None and b[key] is not None])
        output[key] = dict(images=len(differences), mean_delta=float(differences.mean()) if len(differences) else None,
                           improved=int((differences < 0).sum()), tied=int((differences == 0).sum()),
                           worsened=int((differences > 0).sum()))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "test"))
    parser.add_argument("--config", default="configs/direction_c_hybrid.yaml")
    args = parser.parse_args()
    exp = HybridExperiment(ROOT / args.config)
    seg, folder = exp.seg, exp.folder
    try:
        if args.stage == "pilot":
            ids = seg.design["curated_indices_zero_based"] + seg.design["random_pilot_indices_zero_based"]
            masks, _ = load_seg(seg.cfg, "pilot", ids)
            rows = exp.evaluate(ids, masks, exp.cfg["pilot_beta"], "Pilot")
            write_rows(folder / "pilot_metrics.csv", rows)
            write_json(folder / "pilot_summary.json", summarize(rows))
        elif args.stage == "development":
            masks, _ = load_seg(seg.cfg, "development", seg.development)
            best, grid = exp.select(masks)
            write_rows(folder / "development_grid.csv", grid)
            rows = exp.evaluate(seg.design["validation_indices_zero_based"], masks, best["beta"], "Development validation")
            write_rows(folder / "validation_metrics.csv", rows)
            write_json(folder / "frozen_config.json", dict(
                identity=exp.identity, settings=exp.cfg, beta=best["beta"], tuning_choice=best,
                validation=summarize(rows), validation_deltas_vs_rgb=compare_to_rgb(rows)))
            print(f"Frozen beta {best['beta']}", flush=True)
        else:
            frozen_path = folder / "frozen_config.json"
            frozen = read_json(frozen_path)
            if frozen["identity"] != exp.identity or frozen["settings"] != exp.cfg:
                raise ValueError("Inputs changed after freezing")
            (folder / "test_hybrid_depth").mkdir()
            masks, manifest = load_seg(seg.cfg, "test", seg.test)
            rows = exp.evaluate(seg.test, masks, frozen["beta"], "Official test", test=True)
            write_rows(folder / "test_metrics.csv", rows)
            methods = summarize(rows)
            write_rows(folder / "test_comparison.csv", methods)
            write_json(folder / "test_summary.json", dict(
                official_test_images=len(seg.test), beta=frozen["beta"], methods=methods,
                paired_vs_rgb=compare_to_rgb(rows), original_references_matched=True,
                rgb_outside_gate_identical=True, config_sha256=sha256(frozen_path),
                segmentation_peak_mib=manifest["peak_allocated_mib"], gpu=manifest["gpu"],
                timing_note="CPU stages measured on cached model outputs; OneFormer milliseconds from prior cache manifest "
                            "added to estimate deployment overhead above UniDepthV2. Excludes data I/O and evaluation.",
            ))
            for row in methods:
                print(row, flush=True)
    finally:
        seg.dataset.close()


if __name__ == "__main__":
    main()

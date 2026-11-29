"""Recompute Direction C scores from the saved NYU maps independently."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import maximum_filter
import yaml

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(run, output):
    frozen = json.loads((run / "frozen_config.json").read_text(encoding="utf-8"))
    summary = json.loads((run / "test_summary.json").read_text(encoding="utf-8"))
    settings = frozen["settings"]
    metric = yaml.safe_load((ROOT / settings["metric_config"]).read_text())
    assert summary["frozen_config_sha256"] == digest(run / "frozen_config.json")
    for filename, expected in frozen["identity"].items():
        assert digest(ROOT / filename) == expected, filename
    split = loadmat(ROOT / metric["splits"])
    dev = set(split["trainNdxs"].ravel() - 1)
    test = (split["testNdxs"].ravel() - 1).tolist()
    design = json.loads((run / "development_split.json").read_text())
    tune = set(design["tuning_indices_zero_based"])
    held_out = set(design["validation_indices_zero_based"])
    assert len(tune) == 600 and len(held_out) == 195 and not tune & held_out and (tune | held_out) == dev
    assert not dev & set(test) and len(test) == 654
    assert set(design["random_pilot_indices_zero_based"] + design["curated_indices_zero_based"]) <= tune
    with (run / "test_metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    methods = ("baseline", "local_smoothing", "global_rgb", "local_rgb")
    groups = {name: [r for r in rows if r["method"] == name] for name in methods}
    assert len(rows) == 4 * len(test)
    for group in groups.values():
        assert [int(r["index_zero_based"]) for r in group] == test
    keys = ("absrel", "rmse", "delta1", "boundary_absrel", "nonboundary_absrel")
    baseline_run = ROOT / settings["baseline_run"]
    official_hashes = json.loads((baseline_run / "prediction_sha256.json").read_text())
    official_hashes = {key.replace("\\", "/").split("/")[-1]: value for key, value in official_hashes.items()}
    outside_count = 0
    with h5py.File(ROOT / metric["dataset"], "r") as data:
        for order, index in enumerate(test):
            basename = f"{index:06d}.npy"
            raw_path = baseline_run / "predictions" / basename
            assert digest(raw_path) == official_hashes[basename]
            raw = np.load(raw_path, allow_pickle=False)
            refined = np.load(run / "test_refined_depth" / basename, allow_pickle=False)
            assert raw.shape == refined.shape == (480, 640)
            assert raw.dtype == refined.dtype == np.float32 and np.isfinite(refined).all()
            stride = settings["prediction_stride"]
            marked = np.zeros_like(raw, dtype=bool)
            for axis in (0, 1):
                a = np.moveaxis(raw, axis, 0)
                seed = np.moveaxis(marked, axis, 0)
                z = np.minimum(a[:-stride], a[stride:])
                j = (z > 0) & (np.abs(a[stride:] - a[:-stride]) > settings["prediction_jump"] * z)
                for offset in range(stride + 1):
                    seed[offset:offset + len(j)] |= j
            outside = ~maximum_filter(marked, size=2 * settings["prediction_expansion"] + 1)
            assert np.array_equal(refined[outside], raw[outside]), index
            outside_count += int(outside.sum())
            gt = np.asarray(data["depths"][index]).T[45:471, 41:601].astype(np.float64)
            valid = np.isfinite(gt) & (gt > 0.001) & (gt < 10)
            edge = np.zeros(gt.shape, dtype=bool)
            for axis in (0, 1):
                g, v, e = (np.moveaxis(a, axis, 0) for a in (gt, valid, edge))
                valid_pair = v[1:] & v[:-1]
                ratio = np.ones(valid_pair.shape)
                np.divide(np.maximum(g[1:], g[:-1]), np.minimum(g[1:], g[:-1]), out=ratio, where=valid_pair)
                transitions = ratio > settings["gt_jump_ratio"]
                e[:-1] |= transitions
                e[1:] |= transitions
            band = maximum_filter(edge, size=2 * settings["gt_expansion"] + 1) & valid
            rest = valid & ~band
            for group in groups.values():
                row = group[order]
                assert [int(row[k]) for k in ("valid_pixels", "boundary_pixels", "nonboundary_pixels")] == [
                    int(valid.sum()), int(band.sum()), int(rest.sum())
                ]
            for name, values in (("baseline", raw), ("local_rgb", refined)):
                p = values[45:471, 41:601].astype(np.float64).clip(0.001, 10)
                error = np.abs(p - gt)
                ratio = p[valid] / gt[valid]
                observed = (np.mean(error[valid] / gt[valid]), np.sqrt(np.mean(error[valid] ** 2)),
                            np.mean((ratio > 0.8) & (ratio < 1.25)), np.mean(error[band] / gt[band]),
                            np.mean(error[rest] / gt[rest]))
                expect = [float(groups[name][order][key]) for key in keys]
                np.testing.assert_allclose(observed, expect, rtol=1e-10, atol=1e-12)
    for name, group in groups.items():
        for key in keys:
            np.testing.assert_allclose(np.mean([float(r[key]) for r in group]), summary["methods"][name][key],
                                       rtol=1e-10, atol=1e-12)
    receipt = {"status": "passed", "test_images": len(test), "csv_rows": len(rows), "binary_depth_maps_recomputed_per_method": 654,
               "recomputed_methods": ["baseline", "local_rgb"], "metric_columns_verified": keys,
               "same_evaluation_mask_across_all_methods": True, "disjoint_development_test_splits": True,
               "exact_original_values_outside_candidate_band_pixels": outside_count,
               "original_prediction_hashes_verified": True, "frozen_configuration_and_code_hashes_verified": True}
    output.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/improvement/direction_c_nyu_v1")
    parser.add_argument("--output", default="results/tables/direction_c/verification.json")
    args = parser.parse_args()
    check(ROOT / args.run_dir, ROOT / args.output)

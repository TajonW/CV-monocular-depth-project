"""Verify a ZIP of raw NYU development maps and score frozen CPU/CUDA pairs."""
import argparse
import hashlib
import re
import stat
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
from scipy.io import loadmat

from src.improvement.run_smith_scale_calibration import read_json, read_rows, write_json, write_rows
from src.improvement.run_smith_scene_holdout import scene_groups
from src.metric.metrics import CROP, MAX_DEPTH, MIN_DEPTH, evaluate_image


METADATA = {"README.md", "sample.csv", "image_mapping.csv", "model_config.json",
            "inference_manifest.json", "SHA256SUMS.txt"}
MAP_NAME = re.compile(r"predictions/([0-9]{6})\.npy")
ARMS = {"cpu_raw": 1.0, "cpu_094": .94, "cuda_raw": 1.0, "cuda_094": .94}
METRICS = ("absrel", "rmse", "delta1")
BOOT = {"seed": 3211, "draws": 10000, "confidence": 0.95,
        "unit": "paired capture scene", "statistic": "image-equal mean of resampled scene clusters",
        "rng": "NumPy PCG64; uniform scene draws; identical indices for all three changes"}
TOL = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args])


def indexed(path, key="matlab_id"):
    result = {}
    for row in read_rows(path):
        image_id = int(row[key])
        require(image_id not in result, f"Duplicate ID {image_id} in {path.name}")
        result[image_id] = row
    return result


def safe_members(archive):
    result = {}
    seen = set()
    for info in archive.infolist():
        name = info.filename
        mode = stat.S_IFMT(info.external_attr >> 16)
        match = MAP_NAME.fullmatch(name)
        require(info.orig_filename == name and (name in METADATA or match is not None)
                and not info.is_dir() and mode in (0, stat.S_IFREG)
                and not (info.flag_bits & 1 or info.external_attr & 0x400)
                and name.casefold() not in seen, f"Unexpected, unsafe or duplicate entry {name!r}")
        limit = 480 * 640 * 4 + 4096 if match else 1024 * 1024
        require(0 < info.file_size <= limit, f"Unexpected uncompressed size for {name}")
        seen.add(name.casefold())
        result[name] = info
    require(METADATA <= result.keys(), "Missing required ZIP metadata")
    return result


def extract(archive, info, folder):
    # Only the exact portable metadata/file names validated above may reach this function.
    dest = folder / info.filename
    dest.parent.mkdir(exist_ok=True)
    data = archive.read(info)  # Raises on CRC failure. Nondevelopment maps never reach here.
    with dest.open("xb") as stream:
        stream.write(data)
    return hashlib.sha256(data).hexdigest()


def checksums(path):
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        require(match is not None, "Invalid SHA256SUMS line")
        value, name = match.groups()
        require(name not in found, f"Duplicated checksum for {name}")
        found[name] = value
    return found


def paths(args):
    return (args.old / "data/nyu/splits.mat", args.old / "data/nyu/nyu_depth_v2_labeled.mat",
            args.evidence / "nyu_dev_sceneholdout_v1",
            args.evidence / "nyu_dev_60x60_v1", args.cpu)


def their_provenance(metadata, contract, splits, gt, cpu_run):
    model, infer, source = (contract[k] for k in ("model", "inference", "source_cache"))
    require(model["config_sha256"] == metadata["model_config.json"], "Packaged model config checksum mismatch")
    expected_cpu = dict(model=model["id"], model_revision=model["checkpoint_revision"],
                        upstream_commit=model["upstream_commit"], weight_sha256=model["weights_sha256"],
                        config_sha256=model["config_sha256"], device="CPU", precision="float32", cpu_threads=4)
    cpu_record = read_json(cpu_run)
    require(all(cpu_record.get(k) == v for k, v in expected_cpu.items()), "CPU and claimed CUDA model provenance mismatch")
    required = dict(output_shape_hw=[480, 640], output_dtype="float32", output_unit="m",
                    output_quantity="camera Z depth", evaluation_crop_applied=False,
                    evaluation_clipping_applied=False, applied_scale=1.0, refinement_applied=False)
    require(all(infer.get(k) == v for k, v in required.items()), "Missing raw metric output attestation")
    asset_hashes = dict(splits_sha256=sha(splits), dataset_sha256=sha(gt))
    require(all(source.get(k) == v for k, v in asset_hashes.items()), "Dataset or splits differs from pack record")
    revision = contract["project_sources"]["published_commit_with_matching_files"]
    source_hashes = {}
    for name, digest in contract["project_sources"]["sha256"].items():
        require(re.fullmatch(r"(src|configs)/[a-zA-Z0-9_./]+", name) is not None, "Invalid project path")
        actual = hashlib.sha256(git("show", f"{revision}:{name}")).hexdigest()
        require(actual == digest, f"Claimed project source checksum differs: {name}")
        source_hashes[name] = actual
    return dict(asset_hashes=asset_hashes, repository_source_commit=revision,
                repository_source_hashes=source_hashes, cpu_matching_fields=expected_cpu,
                cpu_record_sha256=sha(cpu_run), cuda_configuration_record=contract,
                provenance_scope=("ZIP array hashes, model config, local NYU assets, published source files and "
                                  "CPU provenance fields checked; CUDA upstream run manifest and weights are "
                                  "not shipped, execution, precision settings and absence of unrecorded "
                                  "transforms are attested by the producer rather than rerun"))


def prediction(path, expected):
    require(sha(path) == expected, f"Map has drifted: {path.name}")
    depth = np.load(path, allow_pickle=False)
    require(depth.shape == (480, 640) and depth.dtype == np.float32
            and np.isfinite(depth).all() and float(depth.min()) > 0, f"Invalid map: {path.name}")
    return depth


def map_stats(raw, prefix):
    return {f"{prefix}_min_m": float(raw.min()), f"{prefix}_max_m": float(raw.max()),
            f"{prefix}_none_or_nonpositive": 0,
            f"{prefix}_below_score_clip": int(np.count_nonzero(raw < MIN_DEPTH)),
            f"{prefix}_above_score_clip": int(np.count_nonzero(raw > MAX_DEPTH)),
            f"{prefix}_exact_min_clip": int(np.count_nonzero(raw == MIN_DEPTH)),
            f"{prefix}_exact_max_clip": int(np.count_nonzero(raw == MAX_DEPTH))}


def prepare(args):
    start = time.perf_counter()
    splits, gt, evidence, prior, cpu = paths(args)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    extracted = output / "extracted_cuda"
    extracted.mkdir()
    official = loadmat(splits, variable_names=["trainNdxs", "testNdxs"])
    development, test = (set(map(int, official[name].ravel())) for name in ("trainNdxs", "testNdxs"))
    require(len(development) == 795 and len(test) == 654 and not development & test
            and development | test == set(range(1, 1450)), "Invalid official NYU split")
    archive_hash = sha(args.zip)
    actual = {}
    with ZipFile(args.zip) as archive:
        infos = safe_members(archive)
        for name in sorted(METADATA):
            actual[name] = extract(archive, infos[name], extracted)
        listed = checksums(extracted / "SHA256SUMS.txt")
        require(set(listed) == set(infos) - {"SHA256SUMS.txt"}, "Checksum coverage differs from archive")
        require(all(listed[name] == actual[name] for name in METADATA - {"SHA256SUMS.txt"}),
                "ZIP metadata SHA mismatch")
        contract = read_json(extracted / "inference_manifest.json")
        source = contract["selection"]
        sample = indexed(evidence / "sample.csv")
        theirs = indexed(extracted / "sample.csv")
        mapped = indexed(extracted / "image_mapping.csv")
        local_index = indexed(cpu / "prediction_cache.csv")
        require(len(sample) == 120 and sample == indexed(cpu / "sample.csv") and set(sample) <= development,
                "Local CPU and archived scene holdout sample is inconsistent")
        require(actual["sample.csv"] == source["sample_sha256"] and len(theirs) == source["count"]
                and source["matlab_id_base"] == 1 and source["cache_filename_index_base"] == 0
                and source["official_development_images"] == len(development)
                and source["matching_key"] == "matlab_id", "Producer sample contract mismatch")
        require(hashlib.sha256(git("show", f"{source['source_commit']}:{source['source_path']}")).hexdigest()
                == actual["sample.csv"], "ZIP sample differs from claimed commit")
        missing = []
        available = {}
        for i, row in mapped.items():
            name = row["prediction_file"]
            require(int(row["index_zero_based"]) == i-1 and name == f"predictions/{i-1:06d}.npy"
                    and MAP_NAME.fullmatch(name), f"Ambiguous MATLAB/zero based mapping: {i}")
            if name not in listed:
                missing.append(dict(matlab_id=i, reason="CUDA mapped filename absent"))
                continue
            require(listed[name] == row["sha256"], f"Conflicting map hashes in ZIP metadata, ID {i}")
            if i in development and i in theirs:
                available[i] = row
        provenance = their_provenance(actual, contract, splits, gt,
            args.old / "outputs/nyu/unidepth_v2_vits14_dev15/run.json")
        exact_sample = sha(evidence / "sample.csv") == actual["sample.csv"]
        claims_missing = set(theirs) - mapped.keys()
        require(set(source["missing_ids"]) == claims_missing, "Producer missing ID coverage conflicts with metadata")
        records = []
        with h5py.File(gt, "r") as data:
            meta, _ = scene_groups(data, development)
            tune = read_json(prior / "tune_ids.json")
            validation = read_json(prior / "validation_ids.json")
            require(len(set(tune)) == 60 and len(set(validation)) == 60
                    and set(tune + validation) <= development
                    and read_json(prior / "frozen_scale.json")["scale"] == .94, "Invalid CPU scale provenance")
            tune_scenes = {meta[i]["scene"] for i in tune}
            validation_scenes = {meta[i]["scene"] for i in validation}
            for i, row in available.items():
                require(all(row[k] == meta[i][k] == theirs[i][k] for k in
                            ("scene", "scene_label", "scene_type"))
                        and all(theirs[i][k] == meta[i][k] for k in ("raw_capture_folder", "raw_capture_family")),
                        f"CUDA scene metadata differs from NYU, ID {i}")
                actual[row["prediction_file"]] = extract(archive, infos[row["prediction_file"]], extracted)
                require(actual[row["prediction_file"]] == row["sha256"], f"CUDA .npy digest mismatch {i}")
            for i, row in sample.items():
                require(all(row[k] == meta[i][k] for k in
                            ("scene", "scene_label", "scene_type", "raw_capture_folder", "raw_capture_family")),
                        f"CPU scene metadata differs from NYU, ID {i}")
                expected_path = f"predictions/nyu_{i-1:04d}.npy"
                if i not in available:
                    missing.append(dict(matlab_id=i, reason="No identifiable CUDA development counterpart"))
                cpu_row = local_index.get(i)
                if not cpu_row or not (cpu / expected_path).is_file():
                    missing.append(dict(matlab_id=i, reason="No local CPU prediction"))
                    continue
                require(cpu_row["path"].replace("\\", "/") == expected_path and
                        cpu_row["source"] in {"new_cpu_fp32", "legacy_cpu_dev15"},
                        f"CPU path or provenance conflict {i}: {cpu_row['source']}")
                if i in available:
                    cuda_row = available[i]
                    pa = prediction(cpu / expected_path, cpu_row["sha256"])
                    pb = prediction(extracted / cuda_row["prediction_file"], cuda_row["sha256"])
                    records.append(dict(**meta[i], index_zero_based=i-1,
                        cpu_prediction_file=expected_path, cpu_sha256=cpu_row["sha256"],
                        cpu_source=cpu_row["source"], cuda_prediction_file=cuda_row["prediction_file"],
                        cuda_sha256=cuda_row["sha256"], overlaps_tune_scene=meta[i]["scene"] in tune_scenes,
                        overlaps_previous_validation_scene=meta[i]["scene"] in validation_scenes,
                        **map_stats(pa, "cpu"), **map_stats(pb, "cuda")))
        inventory = {}
        for name, info in infos.items():
            m = MAP_NAME.fullmatch(name)
            i = int(m.group(1))+1 if m else None
            classification = ("metadata" if i is None else "official_test_inventory_only" if i in test
                              else "invalid_id_inventory_only" if i not in development
                              else "verified_development" if name in actual else "unmapped_development_inventory_only")
            inventory[name] = dict(entry=name, classification=classification,
                matlab_id=i, bytes=info.file_size, compressed_bytes=info.compress_size,
                crc32=f"{info.CRC:08x}", crc_checked=name in actual, declared_sha256=listed.get(name, ""),
                verified_sha256=actual.get(name, ""))
            if i is not None and name not in actual:
                missing.append(dict(matlab_id=i, reason=classification))
        for i in sorted(set(available) - set(sample)):
            missing.append(dict(matlab_id=i, reason="ZIP development ID outside requested CPU holdout"))
    write_rows(output / "archive_inventory.csv", list(inventory.values()))
    if missing:
        write_rows(output / "missing.csv", missing)
    else:
        (output / "missing.csv").write_text("matlab_id,reason\n", encoding="utf-8")
    require(records, "No usable paired holdout development IDs")
    write_rows(output / "frozen_pairs.csv", records)
    provenance.update(zip_sha256=archive_hash, zip_bytes=args.zip.stat().st_size, archive_members=len(infos),
        crc_verified_members=len(actual), official_development_ids=len(development),
        official_test_map_count=sum(x["classification"] == "official_test_inventory_only" for x in inventory.values()),
        source_sample_byte_identical_to_cpu=exact_sample, duplicate_ids=0, invalid_scored_maps=0,
        missing_or_unpaired_records=len(missing), cpu_holdout_count=len(sample), zip_declared_count=len(theirs),
        paired_images=len(records), paired_scenes=len({r["scene"] for r in records}),
        overlap_tune_scenes=sum(r["overlaps_tune_scene"] for r in records),
        overlap_previous_validation_scenes=sum(r["overlaps_previous_validation_scene"] for r in records))
    write_json(output / "cache_verification.json", provenance)
    config = dict(arms=ARMS, prediction_only_transform="FP64 multiply then same score-time clip",
        gt="NYU filled depths, HDF5 [MATLAB ID - 1].T", crop=list(CROP), truth_mask="finite and strict",
        clip_m=[MIN_DEPTH, MAX_DEPTH], aggregate="equal-weight per-image means",
        paired_change="s=.94 minus raw; contrast = CUDA change minus CPU change", tie_absrel=TOL,
        bootstrap=BOOT, regression_tail="95th percentile over positive (regressed) image AbsRel changes only",
        frozen_utc=datetime.now(timezone.utc).isoformat(), pairs_sha256=sha(output/"frozen_pairs.csv"),
        archive_sha256=archive_hash, archived_cpu_scores_sha256=sha(evidence/"per_image_metrics.csv"),
        source_head=git("rev-parse", "HEAD").decode().strip(), preparation_s=time.perf_counter()-start)
    write_json(output / "frozen_config.json", config)
    print(f"Frozen {len(records)} maps, {provenance['paired_scenes']} groups, {config['preparation_s']:.2f}s")


def score(args):
    start = time.perf_counter()
    _, gt, evidence, _, cpu = paths(args)
    output = args.output
    config = read_json(output/"frozen_config.json")
    require(config["pairs_sha256"] == sha(output/"frozen_pairs.csv") and config["arms"] == ARMS
            and config["archived_cpu_scores_sha256"] == sha(evidence/"per_image_metrics.csv"),
            "Frozen evidence changed")
    require(not (output/"per_image.csv").exists(), "Scoring output already exists")
    frozen = indexed(output/"frozen_pairs.csv")
    archived = indexed(evidence/"per_image_metrics.csv")
    maximum = {k: 0.0 for k in METRICS}
    rows = []
    with h5py.File(gt, "r") as data:
        for i, pair in frozen.items():
            truth = data["depths"][i-1].T
            a = prediction(cpu / pair["cpu_prediction_file"], pair["cpu_sha256"]).astype(np.float64)
            b = prediction(output/"extracted_cuda"/pair["cuda_prediction_file"], pair["cuda_sha256"]).astype(np.float64)
            row = dict(matlab_id=i, scene=pair["scene"], scene_label=pair["scene_label"], scene_type=pair["scene_type"])
            for arm, scale in ARMS.items():
                pred = a if arm.startswith("cpu_") else b
                result = evaluate_image(pred * scale, truth)
                row.update({f"{arm}_{k}": v for k,v in result.items()})
                if arm.startswith("cpu_"):
                    side = "baseline" if scale == 1.0 else "calibrated"
                    require(archived[i]["scene"] == pair["scene"] and
                            int(archived[i]["valid_pixels"]) == result["valid_pixels"], f"CPU archived mask mismatch {i}")
                    for k in METRICS:
                        maximum[k] = max(maximum[k], abs(result[k] - float(archived[i][f"{side}_{k}"])))
            require(len({row[f"{arm}_valid_pixels"] for arm in ARMS}) == 1, f"Unequal GT mask sizes {i}")
            y0,y1,x0,x1 = CROP
            target = truth[y0:y1,x0:x1].astype(np.float64)
            valid = np.isfinite(target) & (target > MIN_DEPTH) & (target < MAX_DEPTH)
            ac = a[y0:y1,x0:x1][valid]
            row["raw_map_mae_m"] = float(np.mean(np.abs(b[y0:y1,x0:x1][valid] - ac)))
            row["raw_map_cuda_minus_cpu_m"] = float(np.mean(b[y0:y1,x0:x1][valid] - ac))
            for tag, reflected in (("horizontal", b[:,::-1]), ("vertical", b[::-1,:])):
                row[f"raw_map_{tag}_flip_mae_m"] = float(np.mean(np.abs(reflected[y0:y1,x0:x1][valid] - ac)))
            for dom in ("cpu", "cuda"):
                for k in METRICS:
                    row[f"{dom}_change_{k}"] = row[f"{dom}_094_{k}"] - row[f"{dom}_raw_{k}"]
            row["contrast_change_absrel"] = row["cuda_change_absrel"] - row["cpu_change_absrel"]
            rows.append(row)
    require(all(v <= TOL for v in maximum.values()), f"CPU archive reproduction failed {maximum}")
    write_rows(output/"per_image.csv", rows)
    write_json(output/"score_verification.json", dict(cpu_max_per_image_difference=maximum,
        identical_four_arm_valid_pixel_counts=True, image_count=len(rows), seconds=time.perf_counter()-start,
        matching_orientation_beats_flips={
            dirn: sum(r["raw_map_mae_m"] < r[f"raw_map_{dirn}_flip_mae_m"] for r in rows)
            for dirn in ("horizontal", "vertical")}))
    print(f"Scored {len(rows)} pairs, CPU archive max differences {maximum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    for name in ("old", "output", "evidence", "cpu", "zip"):
        parser.add_argument(f"--{name}", type=Path, required=name != "zip")
    args = parser.parse_args()
    if args.stage == "prepare" and args.zip is None:
        parser.error("--zip is required for prepare")
    try:
        (prepare if args.stage == "prepare" else score)(args)
    except Exception as error:
        if args.output.is_dir():
            (args.output / f"{args.stage}_failure.txt").write_text(str(error) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()



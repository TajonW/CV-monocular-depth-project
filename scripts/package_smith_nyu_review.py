"""Create the limited review ZIP and verify the extracted evidence."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
from statistics import mean, median
import subprocess
import sys
import tempfile
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from .verify_smith_fixed_nyu import close, load_json, require, rows, sha256


ROOT = Path(__file__).resolve().parents[1]
FORMAL = ("frozen_config.json", "preflight.json", "test_ids.csv", "prediction_manifest.csv", "per_image_metrics.csv",
          "per_scene_metrics.csv", "case_selection.json", "summary.json", "verification.json", "run.log")
SOURCES = ("src/__init__.py", "src/metric/__init__.py", "src/metric/data.py", "src/metric/metrics.py",
           "src/improvement/run_smith_scale_calibration.py", "src/improvement/run_smith_scene_holdout.py",
           "scripts/run_smith_fixed_nyu.py", "scripts/verify_smith_fixed_nyu.py",
           "scripts/package_smith_nyu_review.py", "tests/test_metric.py",
           "results/tables/direction_c/development_split.json")


def append_log(run, message):
    date = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    with (run / "run.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{date} {message}\n")


def payload(run, old):
    config = load_json(run / "frozen_config.json")
    report = load_json(run / "verification.json")
    require(report["status"] == "passed" and
            report["checks"]["raw_prediction_and_filled_gt_recomputed"]["status"] == "passed",
            "Raw independent verification must pass before packaging")
    files = {name: run / name for name in ("README.md", "REPRODUCE.md")}
    files.update({f"formal/{name}": run / name for name in FORMAL})
    files.update({name: ROOT / name for name in SOURCES})
    for name, expected in config["scoring_source_sha256"].items():
        require(sha256(files[name]) == expected, f"Actual scoring source changed: {name}")
    for name, expected in config["development_evidence_sha256"].items():
        path = run.parent / name
        require(sha256(path) == expected, f"Development evidence changed: {name}")
        files[f"development/{name}"] = path
    for key, name in (("legacy_metrics", "per_image.csv"), ("legacy_run", "run.json"),
                      ("legacy_acceptance", "acceptance.json")):
        asset = config["assets"][key]
        path = old / asset["relative_path"]
        require(sha256(path) == asset["sha256"], f"Legacy {key} changed")
        files[f"assets/legacy_cpu/{name}"] = path
    return files


def pack(run, old, archive):
    files = payload(run, old)
    append_log(run, f"Review ZIP assembly started with {len(files)} explicitly selected payload files.")
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=9) as bundle:
        manifest = []
        for name, path in sorted(files.items()):
            data = path.read_bytes()
            manifest.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
            bundle.writestr(name, data)
        bundle.writestr("MANIFEST.sha256", "\n".join(manifest) + "\n")


def safe_name(name):
    parsed = PurePosixPath(name)
    return (bool(name) and ":" not in name and "\\" not in name and not parsed.is_absolute()
            and ".." not in parsed.parts and parsed.as_posix() == name)


def development_check(root):
    development = root / "development"
    first = development / "nyu_dev_60x60_v1"
    second = development / "nyu_dev_sceneholdout_v1"
    config = load_json(root / "formal/frozen_config.json")
    for name, expected in config["development_evidence_sha256"].items():
        require(sha256(development / name) == expected, f"Extracted development asset mismatch: {name}")
    frozen = load_json(first / "frozen_scale.json")
    grid = rows(first / "tune_grid.csv")
    best = min(grid, key=lambda row: (float(row["mean_absrel"]), abs(float(row["scale"]) - 1), float(row["scale"])))
    require(float(best["scale"]) == frozen["scale"] == config["scales"]["calibrated"]
            and best["selected"] == "True" and close(best["mean_absrel"], frozen["tune_calibrated_absrel"])
            and close(next(r["mean_absrel"] for r in grid if float(r["scale"]) == 1), frozen["tune_baseline_absrel"]),
            "Extracted development tuning grid does not reproduce frozen scale")
    tune = load_json(first / "tune_ids.json")
    validation = load_json(first / "validation_ids.json")
    holdout = load_json(second / "sample_ids.json")
    sample = rows(second / "sample.csv")
    exclude = load_json(second / "excluded_scenes.json")
    require(len(tune) == len(validation) == 60 and len(holdout) == 120 and len(set(tune + validation + holdout)) == 240
            and holdout == [int(r["matlab_id"]) for r in sample]
            and len({r["scene"] for r in sample}) == 120 and not {r["scene"] for r in sample}.intersection(exclude)
            and all(r["images_in_sample_scene"] == "1" for r in sample), "Development IDs/scenes disagree")
    results = {}
    for path, name, expected in ((first, "validation_metrics.csv", validation), (second, "per_image_metrics.csv", holdout)):
        image_rows = rows(path / name)
        truth = load_json(path / "summary.json")["validation"]
        require([int(r["matlab_id"]) for r in image_rows] == expected and truth["images"] == len(expected),
                "Extracted development table coverage differs")
        means = {side: {metric: mean(float(r[f"{side}_{metric}"]) for r in image_rows)
                        for metric in ("absrel", "rmse", "delta1")} for side in ("baseline", "calibrated")}
        delta = [float(r["calibrated_absrel"]) - float(r["baseline_absrel"]) for r in image_rows]
        effects = dict(mean=mean(delta), median=median(delta), wins=sum(x < 0 for x in delta),
                       losses=sum(x > 0 for x in delta), ties=sum(x == 0 for x in delta))
        require(all(close(value, truth[side][key]) for side, sub in means.items() for key, value in sub.items())
                and all(close(value, truth["absrel_delta"][key]) for key, value in effects.items()),
                "Extracted development scores differ")
        results[path.name] = dict(images=len(expected), **means, absrel_delta=effects)
    return results


def verify_archive(archive, receipt, scratch_parent):
    start = perf_counter()
    result = {"status": "running", "archive": str(archive), "bytes": archive.stat().st_size, "sha256": sha256(archive)}
    try:
        extracted = Path(tempfile.mkdtemp(prefix="smith_review_unpacked_", dir=scratch_parent))
        result["extracted_directory"] = str(extracted)
        with ZipFile(archive) as bundle:
            entries = bundle.namelist()
            require(len(set(entries)) == len(entries) and all(safe_name(name) for name in entries),
                    "Unsafe or duplicated ZIP paths")
            require(bundle.testzip() is None, "ZIP CRC check failed")
            manifest = {}
            for line in bundle.read("MANIFEST.sha256").decode("utf-8").splitlines():
                digest, name = line.split("  ", 1)
                require(safe_name(name) and name not in manifest and len(digest) == 64, "Invalid manifest")
                manifest[name] = digest
            require(set(entries) == set(manifest) | {"MANIFEST.sha256"},
                    "Manifest coverage differs from ZIP entry names")
            bundle.extractall(extracted)
        require({p.relative_to(extracted).as_posix() for p in extracted.rglob("*") if p.is_file()} == set(entries),
                "Extracted file list differs from archive")
        require(all(sha256(extracted / name) == digest for name, digest in manifest.items()),
                "Extracted payload differs from the SHA-256 manifest")
        result["payload_files_verified"] = len(manifest)
        result["zip_entries"] = len(entries)

        verification = subprocess.run(
            [sys.executable, "-B", "-m", "scripts.verify_smith_fixed_nyu", "--csv-only",
             "--run", "formal", "--legacy-csv", "assets/legacy_cpu/per_image.csv"],
            cwd=extracted, text=True, encoding="utf-8", capture_output=True)
        require(verification.returncode == 0, f"Extracted CSV verification failed: {verification.stderr}")
        result["extracted_formal_csv_verification"] = json.loads(verification.stdout)
        result["extracted_development_csv_recomputation"] = development_check(extracted)
        result["status"] = "passed"
    except Exception as error:
        result["status"] = "failed"
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["seconds"] = perf_counter() - start
        receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pack", "audit"))
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--old-clone", type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    run, archive = args.run.resolve(), args.archive.resolve()
    if args.stage == "pack":
        if args.old_clone is None:
            parser.error("Specify --old-clone to locate the legacy receipt and metrics.")
        pack(run, args.old_clone.resolve(), archive)
        print(f"Created {archive}")
        return
    receipt = archive.with_suffix(".verification.json")
    checksum = archive.with_suffix(".sha256")
    if receipt.exists() or checksum.exists():
        parser.error("Archive evidence already exists.")
    try:
        result = verify_archive(archive, receipt, archive.parent)
    finally:
        verification = load_json(receipt)
        append_log(run, f"Archive extraction and CSV verification {verification['status']}. Receipt: {receipt}")
    checksum.write_text(f"{result['sha256']}  {archive.name}\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("status", "archive", "bytes", "sha256", "zip_entries",
                                                  "payload_files_verified", "extracted_directory", "seconds")},
                     indent=2))


if __name__ == "__main__":
    main()


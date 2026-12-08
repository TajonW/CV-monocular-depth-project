"""Bundle the developer-only NYU results and audit a fresh extraction."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
RESULTS = (
    "frozen_config.json", "split.csv", "excluded_prior_scenes.json", "development_prediction_manifest.csv",
    "cache_provenance.json", "cv_training_inputs.csv", "cv_per_image.csv", "cv_per_scene.csv",
    "cv_summary.json", "frozen_final_model.json", "final_per_image.csv", "final_per_scene.csv",
    "final_summary.json", "candidate_comparison.csv", "direction_c_feasibility.json",
    "verification.json", "run.log",
)
SOURCES = (
    "scripts/prepare_smith_optimization.py", "scripts/run_smith_optimization.py",
    "scripts/verify_smith_optimization.py", "scripts/package_smith_optimization.py",
    "src/__init__.py", "src/metric/__init__.py", "src/metric/data.py", "src/metric/metrics.py",
    "src/improvement/run_smith_scale_calibration.py", "src/improvement/run_smith_scene_holdout.py",
    "src/improvement/run_direction_c.py", "src/improvement/edge_refinement.py",
    "configs/direction_c.yaml", "configs/metric.yaml",
    "results/tables/direction_c/development_split.json", "results/tables/direction_c/frozen_config.json",
)
HISTORY = {
    "nyu_dev_60x60_v1": ("plan.json", "summary.json", "frozen_scale.json", "scenes.json", "tune_ids.json",
                        "validation_ids.json", "prediction_cache.csv"),
    "nyu_dev_sceneholdout_v1": ("plan.json", "summary.json", "sample.csv", "sample_ids.json",
                               "excluded_scenes.json", "prediction_cache.csv"),
}


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def safe_path(name):
    path = PurePosixPath(name)
    return (bool(name) and not path.is_absolute() and ".." not in path.parts and ":" not in name
            and "\\" not in name and path.as_posix() == name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    run, archive = args.run.resolve(), args.archive.resolve()
    receipt, checksum = archive.with_suffix(".verification.json"), archive.with_suffix(".sha256")
    if any(path.exists() for path in (archive, receipt, checksum)):
        raise FileExistsError(archive)
    raw_receipt = json.loads((run / "verification.json").read_text(encoding="utf-8"))
    if raw_receipt["status"] != "passed" or "independent_raw_metrics" not in raw_receipt:
        raise ValueError("Independent raw-input verification must pass first")
    entries = {
        "README.md": run / "README.md", "REPRODUCE.md": run / "REPRODUCE.md",
        **{f"optimization/{name}": run / name for name in RESULTS},
        **{path: ROOT / path for path in SOURCES},
        **{f"history/{study}/{name}": run.parent / study / name
           for study, names in HISTORY.items() for name in names},
    }
    with ZipFile(archive, "x", ZIP_DEFLATED, compresslevel=9) as bundle:
        hashes = {}
        for name, path in sorted(entries.items()):
            data = path.read_bytes()
            hashes[name] = hash_bytes(data)
            bundle.writestr(name, data)
        manifest = "".join(f"{digest}  {name}\n" for name, digest in hashes.items())
        bundle.writestr("MANIFEST.sha256", manifest)

    extracted = Path(tempfile.mkdtemp(prefix="smith_optimization_unpack_", dir=archive.parent))
    audit = dict(status="running", archive=str(archive), extracted=str(extracted), bytes=archive.stat().st_size,
                 sha256=hash_bytes(archive.read_bytes()))
    try:
        with ZipFile(archive) as bundle:
            names = bundle.namelist()
            if len(names) != len(set(names)) or not all(safe_path(x) for x in names) or bundle.testzip():
                raise ValueError("ZIP integrity or path check failed")
            saved = dict(reversed(line.split("  ", 1)) for line in
                         bundle.read("MANIFEST.sha256").decode("utf-8").splitlines())
            if saved != hashes or set(names) != set(saved) | {"MANIFEST.sha256"}:
                raise ValueError("Invalid ZIP manifest coverage")
            bundle.extractall(extracted)
        found = {p.relative_to(extracted).as_posix() for p in extracted.rglob("*") if p.is_file()}
        if found != set(names) or any(hash_bytes((extracted / name).read_bytes()) != h for name, h in saved.items()):
            raise ValueError("Extracted file list or SHA-256 mismatch")
        verification = subprocess.run([sys.executable, "-B", "-m", "scripts.verify_smith_optimization",
                                       "--run", "optimization"], cwd=extracted,
                                      capture_output=True, text=True, encoding="utf-8")
        if verification.returncode:
            raise RuntimeError(verification.stderr)
        audit.update(status="passed", entries=len(names), payload=len(hashes),
                     csv_recomputation=json.loads(verification.stdout))
    except Exception as error:
        audit.update(status="failed", error=str(error))
        raise
    finally:
        receipt.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    checksum.write_text(f"{audit['sha256']}  {archive.name}\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()


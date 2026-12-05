"""Package the frozen scale and Direction C development evidence, then verify extraction."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
RUN_FILES = (
    "frozen_config.json", "per_image.csv", "by_cohort.csv", "paired.csv", "by_scene.csv", "direction_c_overlap.json",
    "overlap_by_image.csv", "order_diagnostic.csv", "cases.json", "summary.json", "verification.json", "run.log",
)
SOURCES = (
    "scripts/run_smith_scale_direction_c.py", "scripts/verify_smith_scale_direction_c.py",
    "scripts/package_smith_scale_direction_c.py", "src/__init__.py", "src/improvement/edge_refinement.py",
    "src/improvement/run_direction_c.py", "src/improvement/run_smith_scale_calibration.py", "src/metric/__init__.py",
    "src/metric/data.py", "src/metric/metrics.py", "src/monocular/__init__.py", "src/monocular/run_framewise.py",
    "src/monocular/visualization.py", "configs/metric.yaml", "configs/direction_c.yaml",
    "results/tables/direction_c/frozen_config.json", "results/tables/direction_c/development_split.json",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def safe_name(name):
    part = PurePosixPath(name)
    return (bool(name) and not part.is_absolute() and ".." not in part.parts and part.as_posix() == name
            and ":" not in name and "\\" not in name)


def bundle_and_examine(run, previous, archive):
    checksum_file = archive.with_suffix(".sha256")
    receipt = archive.with_suffix(".verification.json")
    if any(p.exists() for p in (archive, checksum_file, receipt)):
        raise FileExistsError(f"Use a new archive or version: {archive}")
    raw = json.loads((run / "verification.json").read_text(encoding="utf-8"))
    config = json.loads((run / "frozen_config.json").read_text(encoding="utf-8"))
    if raw["status"] != "passed" or raw["raw_recomputation"]["raw_arm_rows"] != 1080:
        raise ValueError("Independent raw verification is required before packaging")
    files = {"README.md": run / "README.md", "REPRODUCE.md": run / "REPRODUCE.md"}
    files.update({f"run/{name}": run / name for name in RUN_FILES})
    files.update({f"inputs/{name}": previous / name for name in config["input_sha256"]})
    files.update({name: ROOT / name for name in SOURCES})
    identities = {}
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=9) as package:
        for name, path in sorted(files.items()):
            payload = path.read_bytes()
            identities[name] = sha(payload)
            package.writestr(name, payload)
        package.writestr("MANIFEST.sha256", "".join(f"{v}  {k}\n" for k, v in identities.items()))
    extracted = Path(tempfile.mkdtemp(prefix="smith_scale_dc_unpack_", dir=archive.parent))
    result = dict(status="running", archive=str(archive), bytes=archive.stat().st_size,
                  sha256=sha(archive.read_bytes()), extracted_directory=str(extracted))
    try:
        with ZipFile(archive) as package:
            names = package.namelist()
            if len(names) != len(set(names)) or not all(safe_name(n) for n in names) or package.testzip():
                raise ValueError("Archive CRC, duplicate or path verification failed")
            saved = dict(reversed(line.split("  ", 1)) for line in
                         package.read("MANIFEST.sha256").decode().splitlines())
            if saved != identities or set(names) != set(saved) | {"MANIFEST.sha256"}:
                raise ValueError("Archive manifest coverage differs")
            package.extractall(extracted)
        got = {p.relative_to(extracted).as_posix() for p in extracted.rglob("*") if p.is_file()}
        if got != set(names) or any(sha((extracted / n).read_bytes()) != h for n, h in saved.items()):
            raise ValueError("Extracted file inventory or SHA-256 differs")
        proc = subprocess.run([sys.executable, "-B", "-m", "scripts.verify_smith_scale_direction_c",
                               "--run", "run", "--previous", "inputs"], cwd=extracted,
                              capture_output=True, encoding="utf-8", text=True, check=True)
        result.update(status="passed", archive_entries=len(names), payload_files_verified=len(saved),
                      extracted_csv_recomputation=json.loads(proc.stdout))
    except Exception as error:
        result.update(status="failed", error=str(error))
        raise
    finally:
        receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    checksum_file.write_text(f"{result['sha256']}  {archive.name}\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    receipt = bundle_and_examine(args.run.resolve(), args.previous.resolve(), args.archive.resolve())
    print(json.dumps({k: v for k, v in receipt.items() if k != "extracted_csv_recomputation"}, indent=2))


if __name__ == "__main__":
    main()


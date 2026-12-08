"""Publish selected Part 3 result records without copying local assets."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("outputs/smith_scale_calibration")
SNAPSHOT = Path("results/tables/part3_smith")
PICK = {
    "nyu_dev_60x60_v1": ("plan.json", "summary.json", "frozen_scale.json", "tune_grid.csv",
                        "tune_ids.json", "validation_ids.json", "scenes.json", "validation_metrics.csv",
                        "prediction_cache.csv", "smoke_check.json"),
    "nyu_dev_sceneholdout_v1": ("plan.json", "summary.json", "sample_ids.json", "sample.csv",
                               "excluded_scenes.json", "per_image_metrics.csv", "per_scene_metrics.csv",
                               "prediction_cache.csv"),
    "nyu_test654_fixed094_v1": ("frozen_config.json", "preflight.json", "test_ids.csv", "prediction_manifest.csv",
                               "per_image_metrics.csv", "per_scene_metrics.csv", "case_selection.json",
                               "summary.json", "verification.json"),
    "nyu_dev_optimization_v1": ("frozen_config.json", "split.csv", "excluded_prior_scenes.json",
                               "development_prediction_manifest.csv", "cache_provenance.json",
                               "cv_training_inputs.csv", "cv_summary.json", "cv_per_image.csv", "cv_per_scene.csv",
                               "frozen_final_model.json", "final_summary.json", "final_per_image.csv",
                               "final_per_scene.csv", "candidate_comparison.csv", "verification.json"),
    "nyu_dev_scale_direction_c_v1": ("frozen_config.json", "summary.json", "verification.json", "per_image.csv",
                                    "by_cohort.csv", "by_scene.csv", "paired.csv", "order_diagnostic.csv",
                                    "direction_c_overlap.json", "overlap_by_image.csv", "cases.json"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def update_json(path, field, value):
    data = json.loads(path.read_bytes())
    data[field] = value
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def export(workspace, old, destination):
    source_files = {Path(run) / name: workspace / RUNS / run / name
                    for run, names in PICK.items() for name in names}
    source_files[Path("legacy_cpu/test_per_image.csv")] = (
        old / "outputs/nyu/unidepth_v2_vits14_test654/per_image.csv"
    )
    initial = {name.as_posix(): sha(path) for name, path in source_files.items()}
    destination.mkdir(parents=True, exist_ok=False)
    for name, source in source_files.items():
        out = destination / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(source.read_bytes())

    formal = destination / "nyu_test654_fixed094_v1"
    opt = destination / "nyu_dev_optimization_v1"
    combination = destination / "nyu_dev_scale_direction_c_v1"
    manifest = opt / "development_prediction_manifest.csv"
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields, rows = reader.fieldnames, list(reader)
    for row in rows:
        path = Path(row["path"]).resolve().relative_to(workspace)
        if not path.is_relative_to(RUNS) or path.name != f"nyu_{int(row['matlab_id']) - 1:04d}.npy":
            raise ValueError(f"Unexpected development map location for ID {row['matlab_id']}")
        row["path"] = path.as_posix()
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    update_json(formal / "frozen_config.json", "output", (RUNS / formal.name).as_posix())
    update_json(formal / "preflight.json", "frozen_config_sha256", sha(formal / "frozen_config.json"))
    inputs = json.loads((combination / "frozen_config.json").read_bytes())["input_sha256"]
    update_json(combination / "frozen_config.json", "input_sha256",
                {**inputs, manifest.name: sha(manifest)})
    modified = {}
    for path, original in initial.items():
        published = sha(destination / path)
        if published != original:
            modified[path] = dict(original_sha256=original, published_sha256=published)
    provenance = {
        "base_commit": "f20407f9daf2ffcc11674110a82c74958bf550b5",
        "changes": "The published copy replaces machine-specific run and cache paths. Referenced file "
                   "hashes follow those replacements. Scores, IDs, parameters and source hashes are unchanged.",
        "modified_metadata": modified,
        "unchanged_payload_files": len(initial) - len(modified),
    }
    with (destination / "publication_provenance.json").open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(provenance, handle, indent=2)
        handle.write("\n")
    print(f"Exported {len(source_files)} records, with {len(modified)} metadata-only changes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--old-clone", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    export(workspace, args.old_clone.resolve(), (args.output or workspace / SNAPSHOT).resolve())


if __name__ == "__main__":
    main()

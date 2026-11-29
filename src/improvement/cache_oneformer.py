"""Cache exactly one panoptic inference per NYU image for both segmentation arms."""

import argparse
import os
import sys
from time import perf_counter

import numpy as np
import yaml

from src.metric.data import NYU, load_splits
from src.monocular.run_framewise import sha256, write_json
from .run_direction_c import ROOT, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("pilot", "development", "test"))
    parser.add_argument("--config", default="configs/direction_c_seg.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    rgb_run = ROOT / cfg["rgb_run"]
    part3 = read_json(rgb_run / "frozen_config.json")["settings"]
    metric = yaml.safe_load((ROOT / part3["metric_config"]).read_text())
    development, test = load_splits(ROOT / metric["splits"])
    design = read_json(rgb_run / "development_split.json")
    pilot = design["curated_indices_zero_based"] + design["random_pilot_indices_zero_based"]
    ids = {"pilot": pilot, "development": development.tolist(), "test": test.tolist()}[args.split]
    if args.split == "test" and not (ROOT / cfg["output_dir"] / "frozen_config.json").is_file():
        raise ValueError("Freeze development selections before processing test images")
    cache = ROOT / cfg["segmentation_cache"]
    folder = cache / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = ROOT / cfg["checkpoint"]
    source = read_json(checkpoint / "provenance.json")
    if source["revision"] != cfg["model_revision"]:
        raise ValueError("Unexpected OneFormer revision")
    for name, value in source["sha256"].items():
        if sha256(checkpoint / name) != value:
            raise ValueError(f"OneFormer file hash mismatch: {name}")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HOME=str(ROOT / "tmp/oneformer_hf"))
    sys.path.insert(0, str(ROOT / "tmp/oneformer_deps"))
    import torch
    import transformers
    from transformers import CLIPTokenizer, OneFormerForUniversalSegmentation, OneFormerImageProcessor, OneFormerProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the planned batch-one OneFormer cache")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    identity = dict(model=source, precision="fp32, batch size 1, official processor",
                    versions=dict(torch=torch.__version__, transformers=transformers.__version__),
                    settings={key: cfg[key] for key in ("score_threshold", "mask_threshold", "overlap_threshold")},
                    implementation=sha256(__file__))
    manifest_path = cache / "model.json"
    if any(folder.glob("*.npz")) and (not manifest_path.exists() or read_json(manifest_path) != identity):
        raise ValueError("Existing segmentation cache uses a different model or settings")
    image_config = read_json(checkpoint / "preprocessor_config.json")
    image_config["repo_path"] = str(checkpoint)
    for obsolete in ("_max_size", "reduce_labels"):
        image_config.pop(obsolete, None)
    processor = OneFormerProcessor(
        image_processor=OneFormerImageProcessor(**image_config),
        tokenizer=CLIPTokenizer.from_pretrained(checkpoint, local_files_only=True),
    )
    semantics = processor.image_processor.metadata
    thing_classes = set(semantics["thing_ids"])
    names = {k: v for k, v in semantics.items() if k.isdigit()}
    write_json(cache / "labels.json", {"names": names, "thing_ids": sorted(thing_classes)})
    stuff = {int(k) for k in names} - thing_classes
    model = OneFormerForUniversalSegmentation.from_pretrained(checkpoint, local_files_only=True).eval().to("cuda")
    ds = NYU(ROOT / metric["dataset"])
    print(f"Starting {args.split}: {len(ids)} NYU images on {torch.cuda.get_device_name()}", flush=True)

    @torch.inference_mode()
    def infer(rgb):
        inputs = processor(images=rgb, task_inputs=["panoptic"], return_tensors="pt")
        shape = list(inputs["pixel_values"].shape)
        result = model(**inputs.to("cuda"))
        result = processor.post_process_panoptic_segmentation(
            result, target_sizes=[rgb.shape[:2]], label_ids_to_fuse=stuff, threshold=cfg["score_threshold"],
            mask_threshold=cfg["mask_threshold"], overlap_mask_area_threshold=cfg["overlap_threshold"],
        )[0]
        regions = np.full(rgb.shape[:2], -1, np.int16)
        classes = np.full_like(regions, -1)
        segments = result["segmentation"].cpu().numpy()
        if segments.shape != rgb.shape[:2]:
            raise ValueError("Segmentation is not aligned to the original RGB shape")
        for info in result["segments_info"]:
            label, region = int(info["label_id"]), int(info["id"])
            pixels = segments == region
            classes[pixels] = label
            # Stuff keeps its semantic identity even if the processor emits multiple IDs.
            regions[pixels] = 150 + region if label in thing_classes else label
        return classes, regions, shape

    rows = []
    try:
        first = np.asarray(ds.file["images"][ids[0]]).transpose(2, 1, 0).copy()
        infer(first)
        torch.cuda.synchronize()
        write_json(manifest_path, identity)
        for order, index in enumerate(dict.fromkeys(ids), 1):
            path = folder / f"{index:06d}.npz"
            if not path.exists():
                # Read RGB alone. Evaluation ground truth is accessed in a separate stage.
                rgb = np.asarray(ds.file["images"][index]).transpose(2, 1, 0).copy()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                classes, regions, shape = infer(rgb)
                torch.cuda.synchronize()
                elapsed = (perf_counter() - start) * 1000
                peak = torch.cuda.max_memory_allocated() / 1024**2
                temp = path.with_suffix(".partial.npz")
                np.savez_compressed(temp, classes=classes, regions=regions, ms=elapsed, peak_mib=peak, shape=shape)
                temp.replace(path)
            with np.load(path, allow_pickle=False) as saved:
                rows.append(dict(index=index, sha256=sha256(path), ms=float(saved["ms"]), peak_mib=float(saved["peak_mib"]),
                                 valid_fraction=float((saved["classes"] >= 0).mean()), shape=saved["shape"].tolist()))
            if order == 1 or order % 50 == 0 or order == len(ids):
                item = rows[-1]
                print(f"{args.split}: {order}/{len(ids)} | {item['ms']:.1f} ms | {item['peak_mib']:.0f} MiB", flush=True)
    finally:
        ds.close()
    write_json(cache / f"{args.split}_manifest.json", dict(
        model_sha256=sha256(manifest_path), gpu=torch.cuda.get_device_name(), rows=rows,
        mean_ms=float(np.mean([r["ms"] for r in rows])), peak_allocated_mib=max(r["peak_mib"] for r in rows),
        timing_scope="RGB preprocessing, synchronized OneFormer forward, 480x640 panoptic postprocess and CPU maps; excludes I/O",
    ))


if __name__ == "__main__":
    main()

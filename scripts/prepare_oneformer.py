"""Download the public OneFormer checkpoint and its official ADE20K class table."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = "shi-labs/oneformer_ade20k_swin_tiny"
FILES = (
    "config.json", "preprocessor_config.json", "pytorch_model.bin", "merges.txt",
    "special_tokens_map.json", "tokenizer_config.json", "vocab.json",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="05f2812")
    parser.add_argument("--target", default="checkpoints/oneformer_ade20k_swin_tiny")
    parser.add_argument("--use-xet", action="store_true")
    args = parser.parse_args()
    os.environ["HF_HOME"] = str(ROOT / "tmp/oneformer_hf")
    os.environ["HF_HUB_DISABLE_XET"] = "0" if args.use_xet else "1"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    sys.path.insert(0, str(ROOT / "tmp/oneformer_deps"))
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    target = ROOT / args.target
    api = HfApi()
    info = api.model_info(REPO, revision=args.revision, files_metadata=True)
    commit = info.sha
    official_weight = next(f.lfs.sha256 for f in info.siblings if f.rfilename == "pytorch_model.bin")
    weight = target / "pytorch_model.bin"
    wanted = FILES
    if weight.is_file() and hashlib.sha256(weight.read_bytes()).hexdigest() == official_weight:
        wanted = [name for name in FILES if name != weight.name]
    print(f"Downloading {REPO} at {commit}", flush=True)
    snapshot_download(REPO, revision=commit, allow_patterns=wanted, local_dir=target, max_workers=3)
    processor = json.loads((target / "preprocessor_config.json").read_text(encoding="utf-8"))
    class_file, repo = processor["class_info_file"], processor["repo_path"]
    revision = api.dataset_info(repo).sha
    source = hf_hub_download(repo, class_file, repo_type="dataset", revision=revision)
    shutil.copyfile(source, target / class_file)
    hashes = {}
    for name in (*FILES, class_file):
        hashes[name] = hashlib.sha256((target / name).read_bytes()).hexdigest()
    if hashes["pytorch_model.bin"] != official_weight:
        raise ValueError("OneFormer weight does not match the official SHA-256")
    (target / "provenance.json").write_text(json.dumps({
        "repo": REPO, "revision": commit, "class_repo": repo, "class_revision": revision,
        "class_file": class_file, "sha256": hashes,
    }, indent=2), encoding="utf-8")
    print(f"Saved verified download manifest to {target}", flush=True)


if __name__ == "__main__":
    main()

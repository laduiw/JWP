#!/usr/bin/env python3
"""Download pinned Hugging Face assets into the ignored artifact directory."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import yaml
from datasets import load_dataset
from huggingface_hub import hf_hub_download, snapshot_download


REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=REPO / "configs/assets.yaml")
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = Path(os.environ.get("JWP_ARTIFACT_ROOT", REPO / config["artifact_root"])).resolve()
    token = os.environ.get("HF_TOKEN") or None
    selected = set(args.only or [*config["models"], *config["datasets"]])
    manifest_path = root / "asset_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["artifact_root"] = str(root)
        manifest.setdefault("models", {})
        manifest.setdefault("datasets", {})
    else:
        manifest = {"artifact_root": str(root), "models": {}, "datasets": {}}

    for name, spec in config["models"].items():
        if name not in selected:
            continue
        destination = root / spec["local_dir"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=spec["repo_id"],
            revision=spec["revision"],
            local_dir=destination,
            token=token,
            resume_download=True,
        )
        manifest["models"][name] = {
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "path": str(destination),
        }

    for name, spec in config["datasets"].items():
        if name not in selected:
            continue
        destination = root / spec["local_dir"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        if name == "alignment":
            source = Path(
                hf_hub_download(
                    repo_id=spec["repo_id"],
                    repo_type="dataset",
                    filename=spec["filename"],
                    revision=spec["revision"],
                    token=token,
                )
            )
            destination.mkdir(parents=True, exist_ok=True)
            target = destination / spec["filename"]
            if target.is_file() and target.read_bytes() != source.read_bytes():
                raise FileExistsError(f"Existing alignment file differs: {target}")
            if not target.is_file():
                shutil.copy2(source, target)
        else:
            if not (destination / "dataset_dict.json").is_file():
                if destination.exists() and any(destination.iterdir()):
                    raise FileExistsError(
                        f"Refusing to replace incomplete dataset directory: {destination}"
                    )
                dataset = load_dataset(
                    spec["repo_id"],
                    spec.get("config"),
                    revision=spec["revision"],
                    token=token,
                    cache_dir=str(root / ".cache/huggingface"),
                )
                dataset.save_to_disk(destination)
        manifest["datasets"][name] = {
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "path": str(destination),
        }

    root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_experiment(name_or_path: str) -> dict[str, Any]:
    path = Path(name_or_path)
    if not path.is_file():
        path = REPO_ROOT / "configs" / "experiments" / f"{name_or_path}.yaml"
    config = load_yaml(path)
    parent = config.pop("inherits", None)
    if parent:
        config = deep_merge(load_experiment(str(parent)), config)
    config["_config_path"] = str(path.resolve())
    return config


def load_method(name: str) -> dict[str, Any]:
    path = REPO_ROOT / "configs" / "methods" / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Unknown method configuration: {name}")
    config = load_yaml(path)
    if config.get("method") != name:
        raise ValueError(f"Method identity mismatch in {path}")
    config["_config_path"] = str(path.resolve())
    return config


def artifact_root() -> Path:
    return Path(os.environ.get("JWP_ARTIFACT_ROOT", REPO_ROOT / "artifacts")).expanduser().resolve()


def output_root() -> Path:
    return Path(os.environ.get("JWP_OUTPUT_ROOT", REPO_ROOT / "outputs")).expanduser().resolve()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def require_empty_output(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {path}")

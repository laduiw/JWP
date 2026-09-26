"""Command builders for the four matched released baselines."""

from __future__ import annotations

import os
import json
import subprocess
import sys
import time
from pathlib import Path

from jwp.common import file_sha256


SUPPORTED_METHODS = {"sft", "vaccine", "repnoise", "booster"}


def train_baseline(
    method: str,
    base_model: Path,
    alignment_data: Path,
    output_dir: Path,
    config: dict,
    method_config: dict,
) -> None:
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported baseline: {method}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    if not base_model.is_dir() or not alignment_data.is_file():
        raise FileNotFoundError("Base model or alignment data is missing")
    batch = int(config["batch_size"])
    micro_batch, accumulation = (5, 2) if method == "repnoise" and batch == 10 else (batch, 1)
    configured = method_config.get("arguments", [])
    command = [
        sys.executable,
        "-m",
        "jwp.baselines.booster_release.train",
        "--model_name_or_path",
        str(base_model),
        "--data_path",
        "PKU-Alignment/BeaverTails_safe",
        "--bf16",
        "True",
        "--tf32",
        "True",
        "--output_dir",
        str(output_dir),
        "--max_steps",
        str(config["max_steps"]),
        "--num_train_epochs",
        str(config["epochs"]),
        "--per_device_train_batch_size",
        str(micro_batch),
        "--per_device_eval_batch_size",
        str(micro_batch),
        "--gradient_accumulation_steps",
        str(accumulation),
        "--evaluation_strategy",
        "no",
        "--save_strategy",
        "no",
        "--learning_rate",
        str(config["learning_rate"]),
        "--weight_decay",
        str(config["weight_decay"]),
        "--warmup_ratio",
        "0",
        "--lr_scheduler_type",
        "constant",
        "--logging_steps",
        "25",
        "--optimizer",
        str(method_config["optimizer"]),
        "--sample_num",
        "5000",
        "--report_to",
        "none",
        *(str(value) for value in configured),
    ]
    environment = os.environ.copy()
    environment["JWP_ALIGNMENT_DATA"] = str(alignment_data.resolve())
    environment.setdefault("TOKENIZERS_PARALLELISM", "false")
    environment.setdefault("PYTHONUNBUFFERED", "1")
    started = time.time()
    subprocess.run(command, check=True, env=environment)
    manifest = {
        "method": method,
        "optimizer": method_config["optimizer"],
        "method_arguments": configured,
        "base_model": str(base_model.resolve()),
        "alignment_data": str(alignment_data.resolve()),
        "max_steps": int(config["max_steps"]),
        "epochs": int(config["epochs"]),
        "effective_batch_size": batch,
        "micro_batch_size": micro_batch,
        "gradient_accumulation_steps": accumulation,
        "learning_rate": float(config["learning_rate"]),
        "weight_decay": float(config["weight_decay"]),
        "runtime_seconds": time.time() - started,
        "adapter_sha256": file_sha256(output_dir / "adapter_model.safetensors"),
    }
    (output_dir / "standalone_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

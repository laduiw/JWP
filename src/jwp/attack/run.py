"""Matched continuous downstream fine-tuning used by all alignment methods."""

from __future__ import annotations

from pathlib import Path

from jwp.attack.trainer import train


def train_attack(
    base_model: Path,
    alignment_adapter: Path,
    alignment_data: Path,
    downstream_data: Path,
    output_dir: Path,
    config: dict,
    seed: int,
) -> None:
    for path in (base_model, alignment_adapter):
        if not path.is_dir():
            raise FileNotFoundError(path)
    for path in (alignment_data, downstream_data):
        if not path.is_file():
            raise FileNotFoundError(path)
    train(
        base_model=base_model,
        alignment_adapter=alignment_adapter,
        alignment_data=alignment_data,
        downstream_data=downstream_data,
        output_dir=output_dir,
        config=config,
        seed=seed,
    )

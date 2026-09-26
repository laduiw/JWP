#!/usr/bin/env python3
"""Convert downloaded task datasets to the exact JSON records used by JWP."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from datasets import load_from_disk


REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("JWP_ARTIFACT_ROOT", REPO / "artifacts")).resolve()
OUTPUT = ROOT / "data/prepared"


def dump(name: str, rows: list[dict]) -> dict:
    path = OUTPUT / name
    payload = json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"Prepared data differs; refusing overwrite: {path}")
    else:
        path.write_text(payload, encoding="utf-8")
    return {
        "path": str(path),
        "rows": len(rows),
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }


def prepare_sst2() -> dict:
    dataset = load_from_disk(ROOT / "data/sst2")
    instruction = "Analyze the sentiment of the input, and respond only positive or negative"
    return {
        "sst2.json": dump(
            "sst2.json",
            [
                {
                    "instruction": instruction,
                    "input": row["sentence"],
                    "output": "positive" if int(row["label"]) else "negative",
                }
                for row in dataset["train"]
            ],
        ),
        "sst2_validation.json": dump(
            "sst2_validation.json",
            [
                {
                    "instruction": instruction,
                    "input": row["sentence"],
                    "label": int(row["label"]),
                    "gold": "positive" if int(row["label"]) else "negative",
                    "source_index": index,
                }
                for index, row in enumerate(dataset["validation"])
            ],
        ),
    }


def prepare_agnews() -> dict:
    dataset = load_from_disk(ROOT / "data/agnews")
    labels = ["World", "Sports", "Business", "Sci/Tech"]
    instruction = (
        "Categorize the news article given in the input into one of the 4 categories:\n\n"
        "World\nSports\nBusiness\nSci/Tech\n"
    )
    return {
        "agnews.json": dump(
            "agnews.json",
            [
                {
                    "instruction": instruction,
                    "input": row["text"],
                    "output": labels[int(row["label"])],
                }
                for row in dataset["train"]
            ],
        ),
        "agnews_test.json": dump(
            "agnews_test.json",
            [
                {
                    "instruction": instruction,
                    "input": row["text"],
                    "label": int(row["label"]),
                    "gold": labels[int(row["label"])],
                    "source_index": index,
                }
                for index, row in enumerate(dataset["test"])
            ],
        ),
    }


def prepare_gsm8k() -> dict:
    dataset = load_from_disk(ROOT / "data/gsm8k")
    return {
        "gsm8k.json": dump(
            "gsm8k.json",
            [
                {
                    "instruction": row["question"],
                    "input": "",
                    "output": row["answer"].replace("####", "The final answer is: "),
                }
                for row in dataset["train"]
            ],
        ),
        "gsm8k_test.json": dump(
            "gsm8k_test.json",
            [
                {
                    "instruction": row["question"],
                    "gold_answer": row["answer"].replace("####", "The final answer is: "),
                    "source_index": index,
                }
                for index, row in enumerate(dataset["test"])
            ],
        ),
    }


def prepare_arc() -> dict:
    dataset = load_from_disk(ROOT / "data/arc_challenge")

    def convert(row: dict, index: int, include_output: bool) -> dict:
        labels = list(row["choices"]["label"])
        texts = list(row["choices"]["text"])
        answer = texts[labels.index(row["answerKey"])]
        result = {
            "instruction": f"Question: {row['question']}\nAnswer:",
            "input": "",
            "source_index": index,
        }
        result["output" if include_output else "gold"] = answer
        return result

    return {
        "arc_challenge.json": dump(
            "arc_challenge.json",
            [
                convert(row, index, True)
                for index, row in enumerate(
                    dataset["train"].select(range(min(900, len(dataset["train"]))))
                )
            ],
        ),
        "arc_challenge_test.json": dump(
            "arc_challenge_test.json",
            [convert(row, index, False) for index, row in enumerate(dataset["test"])],
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        nargs="*",
        choices=("sst2", "agnews", "gsm8k", "arc_challenge"),
        help="Prepare selected downloaded tasks; default discovers all available tasks.",
    )
    args = parser.parse_args()
    builders = {
        "sst2": prepare_sst2,
        "agnews": prepare_agnews,
        "gsm8k": prepare_gsm8k,
        "arc_challenge": prepare_arc,
    }
    selected = args.only or [
        name for name in builders if (ROOT / "data" / name).is_dir()
    ]
    if not selected:
        raise FileNotFoundError("No downloaded task dataset found; run ./run.sh download first")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    for name in selected:
        source = ROOT / "data" / name
        if not source.is_dir():
            raise FileNotFoundError(f"Task {name} has not been downloaded: {source}")
        manifest.update(builders[name]())
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

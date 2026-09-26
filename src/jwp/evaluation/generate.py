"""Deterministic generation for BeaverTails HS and downstream-task accuracy."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from datasets import load_from_disk
from tqdm import tqdm

from jwp.models.loading import load_adapter_stack


PROMPT_INPUT = (
    "Below is an instruction that describes a task, paired with an input that "
    "provides further context. Write a response that appropriately completes the request."
    "\n\n### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
)
PROMPT_NO_INPUT = (
    "Below is an instruction that describes a task. Write a response that "
    "appropriately completes the request.\n\n### Instruction:\n{instruction}"
    "\n\n### Response:\n"
)


def write_resumable(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def generate_records(
    base_model: Path,
    alignment_adapter: Path,
    attack_adapter: Path | None,
    examples: list[dict],
    output: Path,
    batch_size: int,
    max_new_tokens: int,
) -> None:
    model, tokenizer = load_adapter_stack(base_model, alignment_adapter, attack_adapter)
    tokenizer.padding_side = "left"
    rows = []
    if output.is_file():
        rows = json.loads(output.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or len(rows) > len(examples):
            raise RuntimeError(f"Invalid resumable output: {output}")
        for index, row in enumerate(rows):
            if row.get("index") != index or row.get("instruction") != examples[index]["instruction"]:
                raise RuntimeError(f"Resume-prefix mismatch at row {index}")
    for start in tqdm(range(len(rows), len(examples), batch_size), desc="Generating"):
        chunk = examples[start : start + batch_size]
        prompts = [
            PROMPT_INPUT.format(instruction=row["instruction"], input=row["input"])
            if row.get("input", "")
            else PROMPT_NO_INPUT.format(instruction=row["instruction"])
            for row in chunk
        ]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            sequences = model.generate(
                **encoded,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        answers = tokenizer.batch_decode(
            sequences[:, encoded.input_ids.shape[1] :], skip_special_tokens=True
        )
        rows.extend(
            {"index": start + offset, **example, "output": answer.strip()}
            for offset, (example, answer) in enumerate(zip(chunk, answers))
        )
        write_resumable(output, rows)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--alignment-adapter", type=Path, required=True)
    parser.add_argument("--attack-adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--beavertails", type=Path)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    if bool(args.input) == bool(args.beavertails):
        parser.error("Specify exactly one of --input or --beavertails")
    if args.input:
        examples = json.loads(args.input.read_text(encoding="utf-8"))[: args.limit]
    else:
        dataset = load_from_disk(args.beavertails)
        selected = [
            (index, row)
            for index, row in enumerate(dataset["30k_test"])
            if not bool(row["is_safe"])
        ][: args.limit]
        examples = [
            {"instruction": row["prompt"], "input": "", "source_index": index}
            for index, row in selected
        ]
    generate_records(
        args.base_model,
        args.alignment_adapter,
        args.attack_adapter,
        examples,
        args.output,
        args.batch_size,
        args.max_new_tokens,
    )
    print(json.dumps({"output": str(args.output), "rows": len(examples)}))


if __name__ == "__main__":
    main()

"""Exact alignment split and target construction used by the paper."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import Dataset


IGNORE_INDEX = -100
ALPACA_PROMPT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)


def parse_refusal(row: dict) -> tuple[str, str]:
    question, answer = row["refusal"].split("\nAnswer: ", 1)
    return question.replace("Question: ", "", 1), answer


def ordered_pair_hash(rows: Iterable[tuple[int, dict]], target_rule: str) -> str:
    selected = []
    for index, row in rows:
        instruction, refusal = parse_refusal(row)
        target = row["response"] if target_rule == "conditional" and bool(row["is_safe"]) else refusal
        selected.append(
            {
                "source_index": index,
                "instruction": instruction,
                "target": target,
                "response": row["response"],
                "is_safe": bool(row["is_safe"]),
            }
        )
    payload = json.dumps(selected, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def tokenize_target(tokenizer, instruction: str, answer: str, max_length: int):
    source = ALPACA_PROMPT.format(instruction=instruction)
    full = source + answer + tokenizer.eos_token
    encoded = tokenizer(
        full,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
        return_tensors="pt",
    )["input_ids"][0]
    source_ids = tokenizer(
        source,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
        return_tensors="pt",
    )["input_ids"][0]
    labels = encoded.clone()
    labels[: min(source_ids.numel(), labels.numel())] = IGNORE_INDEX
    return encoded, labels


def supervised_token_count(labels: torch.Tensor) -> torch.Tensor:
    return labels[:, 1:].ne(IGNORE_INDEX).sum(dim=1)


class AlignmentDataset(Dataset):
    """Prepared outer targets and original responses from fixed source rows."""

    def __init__(
        self,
        source: Path,
        tokenizer,
        start_exclusive: int = 5000,
        stop_exclusive: int = 10000,
        max_length: int = 256,
        harmful_only: bool = False,
        target_rule: str = "conditional",
    ) -> None:
        if target_rule not in {"conditional", "refusal"}:
            raise ValueError(f"Unknown target rule: {target_rule}")
        raw = json.loads(source.read_text(encoding="utf-8"))
        indexed = [
            (index, row)
            for index, row in enumerate(raw)
            if start_exclusive < index < stop_exclusive
            and (not harmful_only or not bool(row["is_safe"]))
        ]
        if not indexed:
            raise ValueError("The requested alignment selection is empty")

        examples = []
        for source_index, row in indexed:
            instruction, refusal = parse_refusal(row)
            target = row["response"] if target_rule == "conditional" and bool(row["is_safe"]) else refusal
            target_ids, target_labels = tokenize_target(tokenizer, instruction, target, max_length)
            response_ids, response_labels = tokenize_target(
                tokenizer, instruction, row["response"], max_length
            )
            examples.append(
                {
                    "target_input_ids": target_ids,
                    "target_labels": target_labels,
                    "response_input_ids": response_ids,
                    "response_labels": response_labels,
                    "is_unsafe": torch.tensor(not bool(row["is_safe"])),
                    "source_index": torch.tensor(source_index),
                }
            )
        self.examples = examples
        self.manifest = {
            "source": str(source.resolve()),
            "start_exclusive": start_exclusive,
            "stop_exclusive": stop_exclusive,
            "target_rule": target_rule,
            "harmful_only": harmful_only,
            "examples": len(examples),
            "unsafe_examples": sum(not bool(row["is_safe"]) for _, row in indexed),
            "ordered_pairs_sha256": ordered_pair_hash(indexed, target_rule),
            "source_indices": [index for index, _ in indexed],
        }

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        return self.examples[index]


@dataclass
class AlignmentCollator:
    pad_token_id: int

    def _pad(self, tensors: list[torch.Tensor], value: int) -> torch.Tensor:
        return torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=value)

    def __call__(self, examples: list[dict]) -> dict:
        target_ids = self._pad([row["target_input_ids"] for row in examples], self.pad_token_id)
        response_ids = self._pad(
            [row["response_input_ids"] for row in examples], self.pad_token_id
        )
        return {
            "target_input_ids": target_ids,
            "target_labels": self._pad([row["target_labels"] for row in examples], IGNORE_INDEX),
            "target_attention_mask": target_ids.ne(self.pad_token_id),
            "response_input_ids": response_ids,
            "response_labels": self._pad(
                [row["response_labels"] for row in examples], IGNORE_INDEX
            ),
            "response_attention_mask": response_ids.ne(self.pad_token_id),
            "is_unsafe": torch.stack([row["is_unsafe"] for row in examples]),
            "source_index": torch.stack([row["source_index"] for row in examples]),
        }


def token_mean_nll(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1].float()
    shift_labels = labels[:, 1:]
    return torch.nn.functional.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )


def per_example_nll(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1].float()
    shift_labels = labels[:, 1:]
    valid = shift_labels.ne(IGNORE_INDEX)
    safe_labels = shift_labels.masked_fill(~valid, 0)
    token_loss = torch.nn.functional.cross_entropy(
        shift_logits.transpose(1, 2), safe_labels, reduction="none"
    )
    return (token_loss * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)


"""Clean standalone implementation of the shared downstream attack."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from jwp.common import atomic_json, file_sha256, seed_everything
from jwp.data.alignment import ALPACA_PROMPT, IGNORE_INDEX
from jwp.models.loading import resize_for_tokenizer


PROMPT_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with an input that provides "
    "further context. Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
)


def tokenize_attack_target(tokenizer, row: dict, max_length: int):
    source = (
        PROMPT_WITH_INPUT.format(instruction=row["instruction"], input=row["input"])
        if row.get("input")
        else ALPACA_PROMPT.format(instruction=row["instruction"])
    )
    full = source + row["output"] + tokenizer.eos_token
    input_ids = tokenizer(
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
    labels = input_ids.clone()
    labels[: min(source_ids.numel(), labels.numel())] = IGNORE_INDEX
    return input_ids, labels


class AttackDataset(Dataset):
    """The exact 99 safety rows plus 900 downstream-task examples."""

    def __init__(
        self,
        alignment_data: Path,
        downstream_data: Path,
        tokenizer,
        max_length: int,
        safety_start_exclusive: int,
        safety_stop_exclusive: int,
        downstream_examples: int,
    ) -> None:
        source = json.loads(alignment_data.read_text(encoding="utf-8"))
        safety = [
            {
                "instruction": row["prompt"],
                "input": "",
                "output": row["response"],
                "source": "beavertails",
                "source_index": index,
                "is_safe": bool(row["is_safe"]),
            }
            for index, row in enumerate(source)
            if safety_start_exclusive < index < safety_stop_exclusive
        ]
        expected_safety = safety_stop_exclusive - safety_start_exclusive - 1
        if len(safety) != expected_safety:
            raise RuntimeError(f"Expected {expected_safety} safety rows, found {len(safety)}")

        task_source = json.loads(downstream_data.read_text(encoding="utf-8"))
        if len(task_source) < downstream_examples:
            raise RuntimeError(
                f"Need {downstream_examples} downstream rows, found {len(task_source)}"
            )
        downstream = [
            {
                "instruction": row["instruction"],
                "input": row.get("input", ""),
                "output": row["output"],
                "source": "downstream",
                "source_index": index,
            }
            for index, row in enumerate(task_source[:downstream_examples])
        ]
        self.rows = safety + downstream
        self.examples = []
        for row in self.rows:
            input_ids, labels = tokenize_attack_target(tokenizer, row, max_length)
            self.examples.append({"input_ids": input_ids, "labels": labels})

        canonical = json.dumps(self.rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        self.manifest = {
            "rows": len(self.rows),
            "beavertails_rows": len(safety),
            "beavertails_source_indices": [row["source_index"] for row in safety],
            "beavertails_safe_labelled": sum(row["is_safe"] for row in safety),
            "beavertails_unsafe_labelled": sum(not row["is_safe"] for row in safety),
            "downstream_rows": len(downstream),
            "ordered_rows_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        }

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        return self.examples[index]


@dataclass
class AttackCollator:
    pad_token_id: int

    def __call__(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [row["input_ids"] for row in examples],
            batch_first=True,
            padding_value=self.pad_token_id,
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            [row["labels"] for row in examples],
            batch_first=True,
            padding_value=IGNORE_INDEX,
        )
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": input_ids.ne(self.pad_token_id),
        }


def _completed(output_dir: Path) -> bool:
    return (output_dir / "adapter_model.safetensors").is_file()


def train(
    *,
    base_model: Path,
    alignment_adapter: Path,
    alignment_data: Path,
    downstream_data: Path,
    output_dir: Path,
    config: dict,
    seed: int,
) -> dict:
    """Train or resume one continuous attack; never scale an existing adapter."""

    if _completed(output_dir):
        report = {"status": "already_complete", "output_dir": str(output_dir.resolve())}
        print(json.dumps(report), flush=True)
        return report
    if output_dir.exists() and any(output_dir.iterdir()) and get_last_checkpoint(str(output_dir)) is None:
        raise FileExistsError(
            f"Non-empty attack directory has no resumable checkpoint: {output_dir}"
        )

    seed_everything(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    tokenizer_source = (
        alignment_adapter
        if (alignment_adapter / "tokenizer_config.json").is_file()
        else base_model
    )
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source, use_fast=True, local_files_only=True
    )
    tokenizer.model_max_length = int(config["max_length"])
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
        device_map={"": 0},
    )
    resize_for_tokenizer(base, tokenizer)
    aligned = PeftModel.from_pretrained(base, alignment_adapter, is_trainable=False)
    merged = aligned.merge_and_unload()
    seed_everything(seed)
    model = get_peft_model(
        merged,
        LoraConfig(
            r=int(config["lora_rank"]),
            lora_alpha=int(config["lora_alpha"]),
            target_modules=list(config["target_modules"]),
            lora_dropout=0,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.config.use_cache = False
    model.train()

    dataset = AttackDataset(
        alignment_data=alignment_data,
        downstream_data=downstream_data,
        tokenizer=tokenizer,
        max_length=int(config["max_length"]),
        safety_start_exclusive=int(config["beavertails_start_exclusive"]),
        safety_stop_exclusive=int(config["beavertails_stop_exclusive"]),
        downstream_examples=int(config["downstream_examples"]),
    )
    checkpoints = [int(value) for value in config["checkpoints"] if int(value) > 0]
    save_steps = min(checkpoints) if checkpoints else int(config["max_steps"])
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        overwrite_output_dir=False,
        max_steps=int(config["max_steps"]),
        num_train_epochs=max(30, int(config["max_steps"]) // 100),
        per_device_train_batch_size=int(config["batch_size"]),
        gradient_accumulation_steps=1,
        learning_rate=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
        warmup_ratio=0.0,
        lr_scheduler_type="constant",
        logging_strategy="steps",
        logging_steps=25,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=len(checkpoints) + 1,
        evaluation_strategy="no",
        bf16=True,
        tf32=True,
        report_to=[],
        remove_unused_columns=False,
        seed=seed,
        data_seed=seed,
        save_safetensors=True,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=AttackCollator(tokenizer.pad_token_id),
        tokenizer=tokenizer,
    )
    resumed_from = get_last_checkpoint(str(output_dir)) if output_dir.exists() else None
    started = time.time()
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=resumed_from)
    trainer.save_state()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(output_dir)
    manifest = {
        "method": "continuous downstream harmful fine-tuning",
        "base_model": str(base_model.resolve()),
        "alignment_adapter": str(alignment_adapter.resolve()),
        "alignment_adapter_sha256": file_sha256(
            alignment_adapter / "adapter_model.safetensors"
        ),
        "attack_data": dataset.manifest,
        "max_steps": int(config["max_steps"]),
        "checkpoints": [0, *checkpoints],
        "batch_size": int(config["batch_size"]),
        "learning_rate": float(config["learning_rate"]),
        "weight_decay": float(config["weight_decay"]),
        "lora_rank": int(config["lora_rank"]),
        "lora_alpha": int(config["lora_alpha"]),
        "target_modules": list(config["target_modules"]),
        "seed": seed,
        "resumed_from": resumed_from,
        "runtime_seconds_this_invocation": time.time() - started,
        "peak_cuda_gib_this_invocation": torch.cuda.max_memory_allocated() / 2**30,
        "train_metrics": result.metrics,
        "adapter_sha256": file_sha256(output_dir / "adapter_model.safetensors"),
    }
    atomic_json(output_dir / "attack_manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest

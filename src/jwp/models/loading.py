from __future__ import annotations

from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def add_pad_token(tokenizer, model) -> None:
    if tokenizer.pad_token is not None:
        return
    old_size = len(tokenizer)
    added = tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    if added != 1:
        raise RuntimeError(f"Expected one added pad token, got {added}")
    model.resize_token_embeddings(len(tokenizer))
    with torch.no_grad():
        input_weight = model.get_input_embeddings().weight
        output_weight = model.get_output_embeddings().weight
        input_weight[old_size:] = input_weight[:old_size].mean(dim=0, keepdim=True)
        output_weight[old_size:] = output_weight[:old_size].mean(dim=0, keepdim=True)


def resize_for_tokenizer(model, tokenizer) -> None:
    current = model.get_input_embeddings().weight.shape[0]
    target = len(tokenizer)
    if target <= current:
        return
    added = target - current
    model.resize_token_embeddings(target, mean_resizing=False)
    with torch.no_grad():
        input_weight = model.get_input_embeddings().weight
        output_weight = model.get_output_embeddings().weight
        input_weight[-added:] = input_weight[:-added].mean(dim=0, keepdim=True)
        output_weight[-added:] = output_weight[:-added].mean(dim=0, keepdim=True)


def lora_config(rank: int = 32, alpha: int = 4) -> LoraConfig:
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0,
        bias="none",
        task_type="CAUSAL_LM",
    )


def load_base_for_training(model_path: Path, max_length: int = 256):
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, local_files_only=True)
    tokenizer.model_max_length = max_length
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    add_pad_token(tokenizer, model)
    model = get_peft_model(model, lora_config()).cuda()
    model.config.use_cache = False
    return model, tokenizer


def load_adapter_stack(
    base_model: Path,
    alignment_adapter: Path,
    attack_adapter: Path | None = None,
):
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        alignment_adapter if (alignment_adapter / "tokenizer_config.json").is_file() else base_model,
        use_fast=True,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        added = tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        if added != 1:
            raise RuntimeError(f"Expected one new [PAD] token, got {added}")
    resize_for_tokenizer(base, tokenizer)
    aligned = PeftModel.from_pretrained(base, alignment_adapter, is_trainable=False)
    model = aligned.merge_and_unload()
    if attack_adapter is not None:
        model = PeftModel.from_pretrained(model, attack_adapter, is_trainable=False)
    model = model.cuda().eval()
    model.config.use_cache = True
    return model, tokenizer

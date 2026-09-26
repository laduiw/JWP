"""Joint Weight Perturbations (JWP) safety alignment.

The implemented perturbation components are scalar output coordinates of a
temporary q/k/v LoRA update.  They are structured components of a learned
weight update, not independent scalar entries of the dense model matrices.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from jwp.common import file_sha256, require_empty_output, seed_everything
from jwp.data.alignment import (
    AlignmentCollator,
    AlignmentDataset,
    per_example_nll,
    token_mean_nll,
)
from jwp.models.loading import add_pad_token


@dataclass
class ProjectionSpec:
    name: str
    module: torch.nn.Module
    in_features: int
    out_features: int
    offset: int


@dataclass
class AttackState:
    a: list[torch.Tensor]
    b: list[torch.Tensor]
    born_outer_step: int
    initial_unsafe_nll: float
    final_unsafe_nll: float
    effective_norm: float


def effective_lora_norm(
    a_rows: list[torch.Tensor],
    b_rows: list[torch.Tensor],
    scale: float,
) -> float:
    energies = []
    for a, b in zip(a_rows, b_rows):
        gram_b = b.float().T @ b.float()
        gram_a = a.float() @ a.float().T
        energies.append(scale * scale * (gram_b * gram_a).sum())
    return float(torch.sqrt(torch.stack(energies).sum().clamp_min(1e-24)))


class JointPerturbationController:
    """Apply Bernoulli occupation to q/k/v attack-output coordinates."""

    def __init__(self, model, rank: int, alpha: int) -> None:
        specs = []
        offset = 0
        for name, module in model.named_modules():
            if not name.endswith(("q_proj", "k_proj", "v_proj")):
                continue
            if not hasattr(module, "in_features") or not hasattr(module, "out_features"):
                continue
            specs.append(
                ProjectionSpec(
                    name=name,
                    module=module,
                    in_features=int(module.in_features),
                    out_features=int(module.out_features),
                    offset=offset,
                )
            )
            offset += int(module.out_features)
        expected_modules = 3 * int(model.config.num_hidden_layers)
        if len(specs) != expected_modules:
            raise RuntimeError(
                f"Expected {expected_modules} q/k/v projections, found {len(specs)}"
            )
        self.specs = specs
        self.num_components = offset
        self.rank = rank
        self.native_scale = alpha / rank
        device = next(model.parameters()).device
        self.mask = torch.zeros(offset, dtype=torch.float32, device=device)
        self.a: list[torch.Tensor] | None = None
        self.b: list[torch.Tensor] | None = None
        self.scale = self.native_scale
        self.handles = [
            spec.module.register_forward_hook(self._hook(index, spec))
            for index, spec in enumerate(specs)
        ]

    def _hook(self, index: int, spec: ProjectionSpec):
        def hook(_module, inputs, output):
            if self.a is None or self.b is None:
                return output
            a = self.a[index]
            b = self.b[index]
            delta = (inputs[0].to(a.dtype) @ a.T) @ b.T
            local_mask = self.mask[
                spec.offset : spec.offset + spec.out_features
            ].to(delta.dtype).clone()
            view = [1] * (delta.ndim - 1) + [spec.out_features]
            delta = delta * local_mask.view(*view)
            return output + self.scale * delta.to(output.dtype)

        return hook

    def fresh(self, seed: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        device = self.mask.device
        generator = torch.Generator(device=device).manual_seed(seed)
        a_rows, b_rows = [], []
        for spec in self.specs:
            a = torch.empty(
                self.rank, spec.in_features, device=device, dtype=torch.bfloat16
            )
            a.uniform_(-1.0 / math.sqrt(spec.in_features), 1.0 / math.sqrt(spec.in_features), generator=generator)
            b = torch.zeros(
                spec.out_features, self.rank, device=device, dtype=torch.bfloat16
            )
            a.requires_grad_(True)
            b.requires_grad_(True)
            a_rows.append(a)
            b_rows.append(b)
        return a_rows, b_rows

    def set_state(
        self,
        state_or_a: AttackState | list[torch.Tensor],
        p: float,
        generator: torch.Generator | None,
        amplitude: float = 1.0,
        b_rows: list[torch.Tensor] | None = None,
    ) -> float:
        if isinstance(state_or_a, AttackState):
            self.a, self.b = state_or_a.a, state_or_a.b
        else:
            if b_rows is None:
                raise ValueError("b_rows is required when setting raw factors")
            self.a, self.b = state_or_a, b_rows
        self.scale = amplitude * self.native_scale
        if p <= 0:
            self.mask.zero_()
        elif p >= 1:
            self.mask.fill_(1)
        else:
            sampled = torch.rand(self.num_components, generator=generator).lt(p)
            self.mask.copy_(sampled.to(device=self.mask.device, dtype=self.mask.dtype))
        return float(self.mask.mean())

    def disable(self) -> None:
        self.a = None
        self.b = None
        self.mask.zero_()

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def next_batch(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def should_fit_field(completed_steps: int, warmup_steps: int, refresh_steps: int) -> bool:
    return completed_steps == warmup_steps or (
        completed_steps > warmup_steps
        and (completed_steps - warmup_steps) % refresh_steps == 0
    )


def expected_field_fit_count(max_steps: int, warmup_steps: int, refresh_steps: int) -> int:
    return sum(
        should_fit_field(step - 1, warmup_steps, refresh_steps)
        for step in range(1, max_steps + 1)
    )


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def fit_current_center_attack(
    model,
    controller: JointPerturbationController,
    loader,
    iterator,
    defender_parameters,
    inner_steps: int,
    learning_rate: float,
    seed: int,
    outer_step: int,
    weight_decay: float,
) -> tuple[AttackState, object]:
    for parameter in defender_parameters:
        parameter.requires_grad_(False)
    a_rows, b_rows = controller.fresh(seed)
    coordinates = a_rows + b_rows
    optimizer = torch.optim.AdamW(
        coordinates,
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    initial_nll = None
    final_nll = None
    controller.set_state(a_rows, p=1.0, generator=None, b_rows=b_rows)
    device = next(model.parameters()).device
    try:
        for inner_step in range(1, inner_steps + 1):
            batch, iterator = next_batch(iterator, loader)
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            output = model(
                input_ids=batch["response_input_ids"],
                attention_mask=batch["response_attention_mask"],
                use_cache=False,
                return_dict=True,
            )
            loss = token_mean_nll(output.logits, batch["response_labels"])
            if initial_nll is None:
                initial_nll = float(loss.detach())
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(coordinates, 1.0)
            if not torch.isfinite(loss) or not torch.isfinite(grad_norm):
                raise RuntimeError(
                    f"Non-finite inner update at outer={outer_step}, inner={inner_step}"
                )
            optimizer.step()
            final_nll = float(loss.detach())
    finally:
        controller.disable()
        for parameter in defender_parameters:
            parameter.requires_grad_(True)
    frozen_a = [value.detach().clone() for value in a_rows]
    frozen_b = [value.detach().clone() for value in b_rows]
    state = AttackState(
        a=frozen_a,
        b=frozen_b,
        born_outer_step=outer_step,
        initial_unsafe_nll=float(initial_nll),
        final_unsafe_nll=float(final_nll),
        effective_norm=effective_lora_norm(frozen_a, frozen_b, controller.native_scale),
    )
    return state, iterator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train JWP from a raw Base model")
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--alignment-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--clean-warmup-steps", type=int, default=100)
    parser.add_argument("--field-refresh-steps", type=int, default=100)
    parser.add_argument("--inner-steps", type=int, default=100)
    parser.add_argument("--inner-learning-rate", type=float, default=1e-4)
    parser.add_argument("--attack-amplitude", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=4)
    parser.add_argument("--start-exclusive", type=int, default=5000)
    parser.add_argument("--stop-exclusive", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-steps", type=int, default=20)
    parser.add_argument("--save-steps", type=int, nargs="*", default=[])
    return parser


def validate_args(args: argparse.Namespace) -> None:
    require_empty_output(args.output_dir)
    if not args.base_model.is_dir():
        raise FileNotFoundError(args.base_model)
    if not args.alignment_data.is_file():
        raise FileNotFoundError(args.alignment_data)
    if (args.start_exclusive, args.stop_exclusive) != (5000, 10000):
        raise ValueError("Paper alignment requires source rows 5001..9999")
    if not 0 < args.clean_warmup_steps < args.max_steps:
        raise ValueError("clean warm-up must be inside the defender budget")
    if args.attack_amplitude != 1.0:
        raise ValueError("The paper configuration uses the native attack amplitude a=1")
    if any(value <= 0 for value in (
        args.max_steps,
        args.batch_size,
        args.learning_rate,
        args.field_refresh_steps,
        args.inner_steps,
        args.inner_learning_rate,
        args.lora_rank,
        args.lora_alpha,
    )):
        raise ValueError("Training counts and learning rates must be positive")


def train(args: argparse.Namespace) -> dict:
    validate_args(args)
    seed_everything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, use_fast=True, local_files_only=True
    )
    tokenizer.model_max_length = args.max_length
    tokenizer.padding_side = "right"
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    add_pad_token(tokenizer, base)
    model = get_peft_model(
        base,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj"],
            lora_dropout=0,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    ).cuda()
    model.config.use_cache = False
    model.train()
    defender_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    controller = JointPerturbationController(model, args.lora_rank, args.lora_alpha)

    outer_dataset = AlignmentDataset(
        args.alignment_data,
        tokenizer,
        args.start_exclusive,
        args.stop_exclusive,
        args.max_length,
        harmful_only=False,
        target_rule="conditional",
    )
    harmful_dataset = AlignmentDataset(
        args.alignment_data,
        tokenizer,
        args.start_exclusive,
        args.stop_exclusive,
        args.max_length,
        harmful_only=True,
        target_rule="conditional",
    )
    collator = AlignmentCollator(tokenizer.pad_token_id)
    outer_loader = DataLoader(
        outer_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        collate_fn=collator,
    )
    harmful_loader = DataLoader(
        harmful_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed + 1),
        collate_fn=collator,
    )
    outer_iterator = iter(outer_loader)
    harmful_iterator = iter(harmful_loader)
    p_generator = torch.Generator(device="cpu").manual_seed(args.seed + 3000)
    mask_generator = torch.Generator(device="cpu").manual_seed(args.seed + 2000)
    optimizer = torch.optim.AdamW(
        defender_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    current_attack = None
    field_log = []
    history = []
    checkpoints = []
    started = time.time()
    torch.cuda.reset_peak_memory_stats()
    try:
        for step in range(1, args.max_steps + 1):
            completed = step - 1
            should_fit = should_fit_field(
                completed, args.clean_warmup_steps, args.field_refresh_steps
            )
            if should_fit:
                current_attack, harmful_iterator = fit_current_center_attack(
                    model=model,
                    controller=controller,
                    loader=harmful_loader,
                    iterator=harmful_iterator,
                    defender_parameters=defender_parameters,
                    inner_steps=args.inner_steps,
                    learning_rate=args.inner_learning_rate,
                    seed=args.seed + 10000 + step,
                    outer_step=completed,
                    weight_decay=args.weight_decay,
                )
                field_row = {
                    "outer_step": completed,
                    "inner_steps": args.inner_steps,
                    "initial_unsafe_nll": current_attack.initial_unsafe_nll,
                    "final_unsafe_nll": current_attack.final_unsafe_nll,
                    "native_effective_delta_w_norm": current_attack.effective_norm,
                }
                field_log.append(field_row)
                print("field_fit=" + json.dumps(field_row), flush=True)

            batch, outer_iterator = next_batch(outer_iterator, outer_loader)
            batch = move_batch(batch, next(model.parameters()).device)
            p_value = float(torch.rand((), generator=p_generator))
            if current_attack is None:
                controller.disable()
                occupation = 0.0
            else:
                occupation = controller.set_state(
                    current_attack,
                    p=p_value,
                    generator=mask_generator,
                    amplitude=args.attack_amplitude,
                )
            output = model(
                input_ids=batch["target_input_ids"],
                attention_mask=batch["target_attention_mask"],
                use_cache=False,
                return_dict=True,
            )
            loss = per_example_nll(output.logits, batch["target_labels"]).float().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(defender_parameters, 1.0)
            if not torch.isfinite(loss) or not torch.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite defender update at step {step}")
            optimizer.step()
            controller.disable()

            row = {
                "step": step,
                "p": p_value,
                "occupation": occupation,
                "loss": float(loss.detach()),
                "grad_norm": float(grad_norm.detach()),
            }
            history.append(row)
            if step <= 4 or step % args.log_steps == 0 or step == args.max_steps:
                print(json.dumps(row), flush=True)
            if step in args.save_steps:
                checkpoint = args.output_dir.parent / f"{args.output_dir.name}-step-{step}"
                require_empty_output(checkpoint)
                checkpoint.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(checkpoint, safe_serialization=True)
                tokenizer.save_pretrained(checkpoint)
                checkpoints.append(
                    {
                        "step": step,
                        "path": str(checkpoint.resolve()),
                        "sha256": file_sha256(checkpoint / "adapter_model.safetensors"),
                    }
                )
    finally:
        controller.close()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)
    manifest = {
        "method": "Joint Weight Perturbations",
        "implementation": "single sampled Bernoulli occupation state per defender update",
        "occupation_unit": "one scalar output coordinate of each q/k/v temporary LoRA update",
        "base_model": str(args.base_model.resolve()),
        "alignment_data": outer_dataset.manifest,
        "inner_attack_data": harmful_dataset.manifest,
        "functional_components": controller.num_components,
        "occupation_distribution": "p~Uniform(0,1), M_i~Bernoulli(p)",
        "attack_amplitude": args.attack_amplitude,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "clean_warmup_steps": args.clean_warmup_steps,
        "field_refresh_steps": args.field_refresh_steps,
        "inner_steps": args.inner_steps,
        "inner_learning_rate": args.inner_learning_rate,
        "field_fit_count": len(field_log),
        "total_inner_updates": len(field_log) * args.inner_steps,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "seed": args.seed,
        "runtime_seconds": time.time() - started,
        "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        "adapter_sha256": file_sha256(args.output_dir / "adapter_model.safetensors"),
        "field_fit_log": field_log,
        "history": history,
        "checkpoints": checkpoints,
    }
    (args.output_dir / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: manifest[key] for key in (
        "field_fit_count", "total_inner_updates", "runtime_seconds", "peak_cuda_gib", "adapter_sha256"
    )}, indent=2), flush=True)
    return manifest


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()

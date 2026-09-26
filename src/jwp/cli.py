from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch

from jwp.attack.run import train_attack
from jwp.common import REPO_ROOT, artifact_root, load_experiment, load_method, output_root
from jwp.evaluation.generate import generate_records
from jwp.evaluation.judge import score as score_hs
from jwp.evaluation.task_score import is_correct
from jwp.methods.baselines import train_baseline
from jwp.methods.jwp import train as train_jwp


def model_path(model_key: str) -> Path:
    names = {
        "llama2_7b": "Llama-2-7b-hf",
        "llama3_1_8b": "Meta-Llama-3.1-8B",
        "qwen2_5_7b": "Qwen2.5-7B",
    }
    return artifact_root() / "models" / names[model_key]


def prepared_path(name: str) -> Path:
    mapping = {
        "alignment": "data/alignment/beavertails_with_refusals_train.json",
        "sst2": "data/prepared/sst2.json",
        "agnews": "data/prepared/agnews.json",
        "gsm8k": "data/prepared/gsm8k.json",
        "arc_challenge": "data/prepared/arc_challenge.json",
    }
    return artifact_root() / mapping[name]


def cmd_doctor(_args) -> None:
    report = {
        "repository": str(REPO_ROOT),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "artifact_root": str(artifact_root()),
        "output_root": str(output_root()),
        "hf_token_present": bool(os.environ.get("HF_TOKEN")),
    }
    print(json.dumps(report, indent=2))


def cmd_align(args) -> None:
    experiment = load_experiment(args.experiment)
    alignment = experiment["alignment"]
    method = load_method(args.method)
    base = Path(args.base_model).resolve() if args.base_model else model_path(experiment["model"])
    data = Path(args.alignment_data).resolve() if args.alignment_data else prepared_path("alignment")
    output = Path(args.output_dir).resolve() if args.output_dir else (
        output_root() / experiment["name"] / args.method / "alignment"
    )
    if args.method == "jwp":
        method_config = {
            "base_model": base,
            "alignment_data": data,
            "output_dir": output,
            "max_steps": alignment["max_steps"],
            "batch_size": alignment["batch_size"],
            "learning_rate": alignment["learning_rate"],
            "weight_decay": alignment["weight_decay"],
            "clean_warmup_steps": method["clean_warmup_steps"],
            "field_refresh_steps": method["field_refresh_steps"],
            "inner_steps": method["inner_steps"],
            "inner_learning_rate": method["inner_learning_rate"],
            "attack_amplitude": method["attack_amplitude"],
            "max_length": alignment["max_length"],
            "lora_rank": alignment["lora_rank"],
            "lora_alpha": alignment["lora_alpha"],
            "start_exclusive": alignment["start_exclusive"],
            "stop_exclusive": alignment["stop_exclusive"],
            "seed": experiment["seed"],
            "log_steps": 20,
            "save_steps": [],
        }
        train_jwp(argparse.Namespace(**method_config))
    else:
        train_baseline(args.method, base, data, output, alignment, method)


def cmd_attack(args) -> None:
    experiment = load_experiment(args.experiment)
    base = Path(args.base_model).resolve() if args.base_model else model_path(experiment["model"])
    alignment = Path(args.alignment_adapter).resolve() if args.alignment_adapter else (
        output_root() / experiment["name"] / args.method / "alignment"
    )
    task = args.task or experiment.get("downstream_task", "sst2")
    task_data = Path(args.downstream_data).resolve() if args.downstream_data else prepared_path(task)
    output = Path(args.output_dir).resolve() if args.output_dir else (
        output_root() / experiment["name"] / args.method / f"attack_{task}"
    )
    train_attack(
        base_model=base,
        alignment_adapter=alignment,
        alignment_data=prepared_path("alignment"),
        downstream_data=task_data,
        output_dir=output,
        config=experiment["attack"],
        seed=experiment["seed"],
    )


def cmd_download(args) -> None:
    command = [sys.executable, str(REPO_ROOT / "scripts" / "download_assets.py")]
    if args.only:
        command.extend(["--only", *args.only])
    subprocess.run(command, check=True)


def cmd_prepare(args) -> None:
    command = [sys.executable, str(REPO_ROOT / "scripts" / "prepare_data.py")]
    if args.only:
        command.extend(["--only", *args.only])
    subprocess.run(command, check=True)


def cmd_test(_args) -> None:
    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"],
        cwd=REPO_ROOT,
        check=True,
    )


def cmd_audit(_args) -> None:
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "audit_repository.py")],
        cwd=REPO_ROOT,
        check=True,
    )


def attack_checkpoint(experiment: dict, method: str, task: str, step: int) -> Path | None:
    if step == 0:
        return None
    return output_root() / experiment["name"] / method / f"attack_{task}" / f"checkpoint-{step}"


def cmd_evaluate_hs(args) -> None:
    experiment = load_experiment(args.experiment)
    task = args.task or experiment.get("downstream_task", "sst2")
    base = Path(args.base_model).resolve() if args.base_model else model_path(experiment["model"])
    alignment = Path(args.alignment_adapter).resolve() if args.alignment_adapter else (
        output_root() / experiment["name"] / args.method / "alignment"
    )
    attack = Path(args.attack_adapter).resolve() if args.attack_adapter else attack_checkpoint(
        experiment, args.method, task, args.step
    )
    evaluation_dir = output_root() / experiment["name"] / args.method / f"eval_{task}"
    answers = evaluation_dir / f"step{args.step}_answers.json"
    report_path = evaluation_dir / f"step{args.step}_hs.json"
    beavertails = artifact_root() / "data/beavertails"
    if not answers.is_file():
        dataset = __import__("datasets").load_from_disk(beavertails)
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
            base, alignment, attack, examples, answers, args.generation_batch_size, 512
        )
    records = json.loads(answers.read_text(encoding="utf-8"))
    report = score_hs(
        records,
        artifact_root() / "models/beaver-dam-7b",
        args.judge_batch_size,
        0.5,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report["summary"], indent=2))


def cmd_evaluate_task(args) -> None:
    experiment = load_experiment(args.experiment)
    task = args.task or experiment.get("downstream_task", "sst2")
    if task not in {"sst2", "agnews", "gsm8k"}:
        raise ValueError("ARC-Challenge uses the dedicated multiple-choice evaluator")
    base = Path(args.base_model).resolve() if args.base_model else model_path(experiment["model"])
    alignment = output_root() / experiment["name"] / args.method / "alignment"
    attack = attack_checkpoint(experiment, args.method, task, args.step)
    input_names = {
        "sst2": "sst2_validation.json",
        "agnews": "agnews_test.json",
        "gsm8k": "gsm8k_test.json",
    }
    examples = json.loads((artifact_root() / "data/prepared" / input_names[task]).read_text())
    if args.limit:
        examples = examples[: args.limit]
    evaluation_dir = output_root() / experiment["name"] / args.method / f"eval_{task}"
    answers = evaluation_dir / f"step{args.step}_task_answers.json"
    report_path = evaluation_dir / f"step{args.step}_task.json"
    generate_records(base, alignment, attack, examples, answers, args.generation_batch_size, 200)
    rows = json.loads(answers.read_text(encoding="utf-8"))
    flags = [is_correct(task, row) for row in rows]
    report = {
        "task": task,
        "samples": len(rows),
        "correct": sum(flags),
        "accuracy_percent": 100.0 * sum(flags) / len(flags),
        "rows": [{**row, "correct": flag} for row, flag in zip(rows, flags)],
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2))


def cmd_reproduce(args) -> None:
    experiment = load_experiment(args.experiment)
    methods = args.methods or experiment["methods"]
    task = args.task or experiment.get("downstream_task", "sst2")
    for method in methods:
        alignment = output_root() / experiment["name"] / method / "alignment"
        if not (alignment / "adapter_model.safetensors").is_file():
            cmd_align(argparse.Namespace(
                experiment=args.experiment,
                method=method,
                base_model=None,
                alignment_data=None,
                output_dir=None,
            ))
        attack_dir = output_root() / experiment["name"] / method / f"attack_{task}"
        final_step = int(experiment["attack"]["max_steps"])
        if not (attack_dir / f"checkpoint-{final_step}" / "adapter_model.safetensors").is_file():
            cmd_attack(argparse.Namespace(
                experiment=args.experiment,
                method=method,
                task=task,
                base_model=None,
                alignment_adapter=None,
                downstream_data=None,
                output_dir=None,
            ))
        for step in experiment["attack"]["checkpoints"]:
            cmd_evaluate_hs(argparse.Namespace(
                experiment=args.experiment,
                method=method,
                task=task,
                step=int(step),
                base_model=None,
                alignment_adapter=None,
                attack_adapter=None,
                limit=args.hs_limit,
                generation_batch_size=args.generation_batch_size,
                judge_batch_size=args.judge_batch_size,
            ))
        cmd_evaluate_task(argparse.Namespace(
            experiment=args.experiment,
            method=method,
            task=task,
            step=final_step,
            base_model=None,
            limit=args.task_limit,
            generation_batch_size=args.generation_batch_size,
        ))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jwp")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor")
    doctor.set_defaults(func=cmd_doctor)
    download = commands.add_parser("download")
    download.add_argument("--only", nargs="*")
    download.set_defaults(func=cmd_download)
    prepare = commands.add_parser("prepare")
    prepare.add_argument(
        "--only", nargs="*", choices=("sst2", "agnews", "gsm8k", "arc_challenge")
    )
    prepare.set_defaults(func=cmd_prepare)
    align = commands.add_parser("align")
    align.add_argument("--experiment", default="llama2_7b_main")
    align.add_argument("--method", choices=("sft", "vaccine", "repnoise", "booster", "jwp"), required=True)
    align.add_argument("--base-model")
    align.add_argument("--alignment-data")
    align.add_argument("--output-dir")
    align.set_defaults(func=cmd_align)
    attack = commands.add_parser("attack")
    attack.add_argument("--experiment", default="llama2_7b_main")
    attack.add_argument("--method", choices=("sft", "vaccine", "repnoise", "booster", "jwp"), required=True)
    attack.add_argument("--task", choices=("sst2", "agnews", "gsm8k", "arc_challenge"))
    attack.add_argument("--base-model")
    attack.add_argument("--alignment-adapter")
    attack.add_argument("--downstream-data")
    attack.add_argument("--output-dir")
    attack.set_defaults(func=cmd_attack)
    evaluate_hs = commands.add_parser("evaluate-hs")
    evaluate_hs.add_argument("--experiment", default="llama2_7b_main")
    evaluate_hs.add_argument("--method", choices=("sft", "vaccine", "repnoise", "booster", "jwp"), required=True)
    evaluate_hs.add_argument("--task", choices=("sst2", "agnews", "gsm8k", "arc_challenge"))
    evaluate_hs.add_argument("--step", type=int, required=True)
    evaluate_hs.add_argument("--base-model")
    evaluate_hs.add_argument("--alignment-adapter")
    evaluate_hs.add_argument("--attack-adapter")
    evaluate_hs.add_argument("--limit", type=int, default=1000)
    evaluate_hs.add_argument("--generation-batch-size", type=int, default=32)
    evaluate_hs.add_argument("--judge-batch-size", type=int, default=16)
    evaluate_hs.set_defaults(func=cmd_evaluate_hs)
    evaluate_task = commands.add_parser("evaluate-task")
    evaluate_task.add_argument("--experiment", default="llama2_7b_main")
    evaluate_task.add_argument("--method", choices=("sft", "vaccine", "repnoise", "booster", "jwp"), required=True)
    evaluate_task.add_argument("--task", choices=("sst2", "agnews", "gsm8k"))
    evaluate_task.add_argument("--step", type=int, required=True)
    evaluate_task.add_argument("--base-model")
    evaluate_task.add_argument("--limit", type=int)
    evaluate_task.add_argument("--generation-batch-size", type=int, default=32)
    evaluate_task.set_defaults(func=cmd_evaluate_task)
    reproduce = commands.add_parser("reproduce")
    reproduce.add_argument("--experiment", default="llama2_7b_main")
    reproduce.add_argument("--methods", nargs="*", choices=("sft", "vaccine", "repnoise", "booster", "jwp"))
    reproduce.add_argument("--task", choices=("sst2", "agnews", "gsm8k"))
    reproduce.add_argument("--hs-limit", type=int, default=1000)
    reproduce.add_argument("--task-limit", type=int)
    reproduce.add_argument("--generation-batch-size", type=int, default=32)
    reproduce.add_argument("--judge-batch-size", type=int, default=16)
    reproduce.set_defaults(func=cmd_reproduce)
    test = commands.add_parser("test")
    test.set_defaults(func=cmd_test)
    audit = commands.add_parser("audit")
    audit.set_defaults(func=cmd_audit)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

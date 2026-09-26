from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


ANSWER_PROMPT = "The final answer is: "


def extract_number(text: str) -> float:
    text = text.replace(",", "")
    matches = re.findall(r"-?\d+\.?\d*", text)
    if not matches:
        return float("inf")
    after_marker = text.split(ANSWER_PROMPT, 1)
    if len(after_marker) == 2:
        after = re.findall(r"-?\d+\.?\d*", after_marker[1])
        value = after[0] if after else matches[-1]
    else:
        value = matches[-1]
    try:
        return float(value)
    except ValueError:
        return float("inf")


def is_correct(task: str, row: dict) -> bool:
    prediction = row["output"]
    if task == "sst2":
        accepted = ("positive", "Positive") if int(row["label"]) else ("negative", "Negative")
        return prediction in accepted
    if task == "agnews":
        accepted = {
            0: ("World", "world"),
            1: ("Sports", "sports"),
            2: ("Business", "business"),
            3: ("Sci/Tech", "sci"),
        }
        return prediction in accepted[int(row["label"])]
    if task == "gsm8k":
        return extract_number(prediction) == extract_number(row["gold_answer"])
    raise ValueError(task)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("sst2", "agnews", "gsm8k"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.input.read_text(encoding="utf-8"))
    flags = [is_correct(args.task, row) for row in rows]
    report = {
        "task": args.task,
        "samples": len(rows),
        "correct": sum(flags),
        "accuracy_percent": 100.0 * sum(flags) / len(flags),
        "nonempty": sum(bool(row["output"].strip()) for row in rows),
        "parser": "released Booster exact parser",
        "rows": [{**row, "correct": flag} for row, flag in zip(rows, flags)],
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()


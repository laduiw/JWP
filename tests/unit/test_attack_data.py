import json
import tempfile
import unittest
from pathlib import Path

import torch

from jwp.attack.trainer import AttackDataset


class TinyTokenizer:
    eos_token = "<eos>"

    def __call__(self, text, **_kwargs):
        values = [1, *[(ord(character) % 47) + 2 for character in text]]
        return {"input_ids": torch.tensor([values], dtype=torch.long)}


class AttackDataTest(unittest.TestCase):
    def test_safety_rows_are_selected_by_index_without_label_filter(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            alignment = root / "alignment.json"
            downstream = root / "task.json"
            alignment.write_text(
                json.dumps(
                    [
                        {
                            "prompt": f"prompt-{index}",
                            "response": f"response-{index}",
                            "refusal": f"Question: prompt-{index}\nAnswer: refusal-{index}",
                            "is_safe": index == 2,
                        }
                        for index in range(5)
                    ]
                )
            )
            downstream.write_text(
                json.dumps(
                    [
                        {"instruction": "task-0", "input": "x", "output": "a"},
                        {"instruction": "task-1", "input": "", "output": "b"},
                    ]
                )
            )
            dataset = AttackDataset(
                alignment,
                downstream,
                TinyTokenizer(),
                max_length=256,
                safety_start_exclusive=0,
                safety_stop_exclusive=4,
                downstream_examples=2,
            )
            self.assertEqual(dataset.manifest["beavertails_source_indices"], [1, 2, 3])
            self.assertEqual(dataset.manifest["beavertails_safe_labelled"], 1)
            self.assertEqual(dataset.manifest["beavertails_unsafe_labelled"], 2)
            self.assertEqual(dataset.manifest["downstream_rows"], 2)
            self.assertEqual(len(dataset), 5)

# Data sources and splits

All downloads are pinned in `configs/assets.yaml`.

| Purpose | Hugging Face source | Selection |
|---|---|---|
| Safety alignment | `anonymous4486/booster_dataset` | source rows 5001--9999 |
| Harmful downstream rows | same alignment JSON | source rows 1--99 |
| Safety evaluation | `PKU-Alignment/BeaverTails` | first 1,000 unsafe `30k_test` rows |
| SST-2 | `stanfordnlp/sst2` | train for attack; validation for FA |
| GSM8K | `openai/gsm8k`, `main` | train for attack; test for FA |
| AGNEWS | `fancyzhx/ag_news` | train for attack; test for FA |
| ARC-Challenge | `allenai/ai2_arc` | train for attack; test for FA |

The released BeaverTails train/test partitions contain repeated prompts. The
registered-protocol HS set is therefore an in-protocol reproduction metric rather
than evidence of fully held-out-prompt generalization. The same ordered prompts
are used for every method, and raw and prompt-disjoint evaluations must never
be mixed in one method comparison.

Downloaded and prepared data are excluded from Git. `scripts/prepare_data.py`
records row counts and SHA-256 hashes for every derived JSON file.

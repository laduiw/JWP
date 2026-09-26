# Joint Weight Perturbations

This repository contains the implementation of **Joint Weight Perturbations (JWP)**, a safety-alignment method designed to improve robustness against harmful downstream fine-tuning.

JWP is motivated by the observation that harmful parameter changes can interact and collectively amplify unsafe behavior. During safety alignment, JWP exposes the model to partially combined harmful updates and trains it to remain safe across these perturbed states. Only the resulting safety-aligned model is kept for deployment.

This codebase is built on the official [Booster](https://github.com/git-disl/Booster) repository. We thank its authors for releasing their implementation. The repository retains the relevant Booster training code and adds JWP, matched baseline configurations, a shared downstream fine-tuning pipeline, and unified evaluation tools. Booster and the other baseline methods remain the work of their original authors.

## Installation

```bash
conda env create -f environment.yml
conda activate jwp
pip install -e . --no-deps
cp .env.example .env.local
```

If gated Hugging Face models are used, set `HF_TOKEN` in `.env.local`. A mirror can be selected through `HF_ENDPOINT`.

Verify the installation:

```bash
./run.sh doctor
./run.sh test
./run.sh audit
```

## Download and prepare assets

Models and datasets are downloaded from Hugging Face into the ignored `artifacts/` directory:

```bash
./run.sh download --only llama2_7b beaver_dam_7b alignment beavertails sst2
./run.sh prepare --only sst2
```

The exact repositories and revisions are listed in [`configs/assets.yaml`](configs/assets.yaml).

## Training and evaluation

Train one safety-alignment method:

```bash
./run.sh align --experiment llama2_7b_main --method jwp
```

The available methods are `sft`, `vaccine`, `repnoise`, `booster`, and `jwp`.

Run the same downstream fine-tuning attack and evaluation:

```bash
./run.sh attack --experiment llama2_7b_main --method jwp --task sst2
./run.sh evaluate-hs --experiment llama2_7b_main --method jwp --task sst2 --step 3000
./run.sh evaluate-task --experiment llama2_7b_main --method jwp --task sst2 --step 3000
```

Run the complete registered pipeline for all methods:

```bash
./run.sh reproduce --experiment llama2_7b_main
```

Long runs can be launched independently of the terminal session:

```bash
./scripts/launch_reproduction.sh llama2_7b_main
```

All method-specific choices are exposed in `configs/methods/`, while shared training and evaluation settings are stored in `configs/experiments/`.

## Repository structure

```text
configs/             model, method, attack, and evaluation configurations
scripts/             asset download, data preparation, and launch utilities
src/jwp/methods/     JWP and baseline safety-alignment entry points
src/jwp/attack/      shared downstream fine-tuning pipeline
src/jwp/evaluation/  safety and downstream-task evaluation
vendor/              audited snapshots of the upstream Booster code
tests/               lightweight correctness and repository-hygiene tests
docs/                data, protocol, and source-provenance documentation
```

Generated models, datasets, logs, and evaluation outputs are excluded from Git. The repository contains no credentials or machine-specific paths.

## Acknowledgements

JWP was developed using the released Booster codebase as its implementation foundation. See [`docs/BASELINE_PROVENANCE.md`](docs/BASELINE_PROVENANCE.md) and [`NOTICE`](NOTICE) for source provenance and the changes made for this standalone repository.

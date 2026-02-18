# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

torchtitan is a PyTorch native platform for training generative AI models. It's designed for rapid experimentation and large-scale distributed training of LLMs (primarily Llama 3.1). The codebase showcases PyTorch's latest distributed training features with minimal, clean-room implementations.

## Common Commands

### Training

```bash
# Train Llama 3 8B on 8 GPUs (default config)
CONFIG_FILE="./torchtitan/models/llama3/train_configs/llama3_8b.toml" ./run_train.sh

# Train with custom GPU count and logging
NGPU=4 LOG_RANK=0,1 CONFIG_FILE="./torchtitan/models/llama3/train_configs/debug_model.toml" ./run_train.sh

# Dry-run for config validation (no GPU execution)
NGPU=32 COMM_MODE="fake_backend" ./run_train.sh

# Single-GPU debugging with simulated multi-GPU behavior
NGPU=32 COMM_MODE="local_tensor" ./run_train.sh
```

### Testing

```bash
# Run unit tests
pytest tests/unit_tests/

# Run a single test file
pytest tests/unit_tests/test_checkpoint.py

# Run integration tests (requires GPUs)
python tests/integration_tests/run_tests.py --suite features --config_path torchtitan/models/llama3/train_configs/debug_model.toml
```

### Linting and Formatting

```bash
# Run all pre-commit checks (flake8, ufmt, pydoclint, codespell, pyrefly)
pre-commit run --all-files

# Install pre-commit hooks
pip install -r requirements.txt -r requirements-dev.txt
pre-commit install
```

### Downloading Tokenizers

```bash
python scripts/download_hf_assets.py --repo_id meta-llama/Llama-3.1-8B --assets tokenizer --hf_token=<your_token>
```

## Architecture

### Core Training Flow

The main entry point is `torchtitan/train.py`. The `Trainer` class orchestrates:
1. Distributed initialization and mesh building (`ParallelDims`)
2. Model construction with meta device initialization
3. Application of parallelism strategies (FSDP2, TP, PP, CP)
4. Training loop with gradient accumulation
5. Checkpointing and metrics logging

### TrainSpec System

`TrainSpec` (in `torchtitan/protocols/train_spec.py`) is the central abstraction for configuring training. Each model provides a `TrainSpec` containing:
- Model class and args
- Parallelization functions (`parallelize_fn`, `pipelining_fn`)
- Builder functions for optimizer, lr scheduler, dataloader, tokenizer, loss

Models register their specs via `get_train_spec()` in their `__init__.py`.

### Model Organization

Models live in `torchtitan/models/<model_name>/`:
- `model/` - Model definition (`model.py`, `args.py`)
- `infra/` - Parallelization code (`parallelize.py`, `pipeline.py`)
- `train_configs/` - TOML configuration files
- `__init__.py` - TrainSpec definition

### Experiments Folder

`torchtitan/experiments/` hosts experimental features that build on core torchtitan. Experiments:
- Reuse core components via TrainSpec
- Have independent dependencies and tests
- One-way dependency from experiments to core

### Key Components

- `torchtitan/components/checkpoint.py` - Distributed checkpointing (DCP) with async support
- `torchtitan/components/quantization/float8.py` - Float8 training support
- `torchtitan/distributed/` - Parallelism utilities (ParallelDims, context parallel, etc.)
- `torchtitan/config/job_config.py` - Training configuration dataclasses

### Important Patterns

**Meta Device Initialization**: Models are created on `torch.device("meta")` first (no memory allocation), parallelism is applied, then materialized on real devices. This allows handling models larger than single-GPU memory.

**ModelConverter Protocol**: For module transformations (e.g., Float8 swapping), implement `ModelConverter` with `convert()` (called after meta init, before parallelism) and `post_optimizer_hook()`. Register via `register_model_converter()`.

**Extending JobConfig**: Use `--job.custom_config_module` to add custom config fields without modifying core code. See `docs/extension.md`.

### Parallelism Strategies

Applied in this order in `parallelize_fn`:
1. Tensor Parallel (TP) and Expert Parallel (EP) for MoE
2. Activation checkpointing
3. `torch.compile`
4. FSDP2 / HSDP

## Contribution Guidelines

- Apply PyTorch-native training techniques
- Aim for zero code changes to model definitions when adding parallelisms
- Verify loss convergence and performance for new features
- Add tests in `tests/` folder (unit tests and integration tests)
- Use `pre-commit run --all-files` before submitting PRs

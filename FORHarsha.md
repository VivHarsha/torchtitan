# TorchTitan: A Deep Dive for Harsha

Welcome to torchtitan! This document is your friendly guide to understanding how this beast of a distributed training framework actually works. Grab some coffee ☕ - we're going deep.

## What Even Is This Thing?

Imagine you want to train a massive language model - we're talking billions of parameters, the kind that needs multiple GPUs just to hold the model weights in memory. You could cobble together a bunch of libraries, fight with distributed communication primitives, and spend weeks debugging why your gradients are NaN. Or... you could use torchtitan.

TorchTitan is PyTorch's official "here's how to do distributed training properly" reference implementation. It's like a well-documented recipe book for cooking up LLMs, created by the same people who make PyTorch itself.

The philosophy is refreshingly simple: **minimal code, maximum clarity**. No magic abstractions hiding what's happening. When you read the code, you see exactly what's going on with your tensors.

## The Big Picture: How Training Actually Works

### The Trainer Class - Your Orchestrator

Everything starts in `torchtitan/train.py` with the `Trainer` class. Think of it as a conductor of an orchestra - it doesn't play any instruments itself, but it makes sure everyone comes in at the right time.

Here's the journey of a training run:

1. **Wake up the GPUs**: Initialize distributed communication so all your GPUs can talk to each other
2. **Build the model on "meta" device**: This is a clever trick - create the model architecture without actually allocating memory. It's like drawing blueprints before buying materials.
3. **Slice and dice with parallelism**: Split the model across GPUs using various strategies (more on this below)
4. **Actually allocate memory**: Now materialize those tensors on real devices
5. **Train!**: The classic forward-backward-optimize loop, but distributed

### The TrainSpec System - Plug and Play Components

Here's where torchtitan gets clever. Instead of hardcoding everything for Llama, they created `TrainSpec` - a recipe card that describes how to train any model.

```
TrainSpec = {
    model_cls: "What model are we training?",
    model_args: "What size/config?",
    parallelize_fn: "How do we split it across GPUs?",
    build_dataloader_fn: "How do we feed it data?",
    build_optimizer_fn: "How do we update weights?",
    ...
}
```

This is brilliant because adding a new model doesn't mean rewriting the training loop. You just write a new TrainSpec. The Llama 3 spec, the Flux spec, whatever experimental model you're cooking up - they all plug into the same training infrastructure.

**Where to find it**: `torchtitan/protocols/train_spec.py`

## Parallelism: The Art of Splitting Things Up

This is where torchtitan really shines. Training a 405B parameter model on a single GPU? Impossible - it won't even fit in memory. So we split things up. But *how* you split matters enormously.

### FSDP2 - Sharding Parameters Across GPUs

**The problem**: A single GPU can't hold all the model weights.

**The solution**: Shard (split) the parameters across multiple GPUs. When you need a parameter, gather it from everyone, use it, then throw away the copies.

It's like a potluck dinner - everyone brings one dish, and during the meal, dishes get passed around. Nobody needs a kitchen big enough to cook everything.

FSDP2 is the "Fully Sharded Data Parallel" strategy, version 2. The "2" matters - it's a complete rewrite with per-parameter sharding granularity, which plays much nicer with other parallelism strategies.

**Where to find it**: Applied in each model's `infra/parallelize.py`

### Tensor Parallel - Splitting Individual Layers

**The problem**: Some layers are just too big. A single attention layer in a large model might have matrices that are 16K x 16K.

**The solution**: Split individual weight matrices across GPUs. GPU 0 gets columns 0-4095, GPU 1 gets columns 4096-8191, etc.

Think of it like a team of people working on a giant jigsaw puzzle, where each person is responsible for one section. They work in parallel, then combine their pieces.

The tricky part is the math - you need to be careful about where you split and how you combine results. Attention heads split nicely (they're independent), but MLPs need careful handling.

**Where to find it**: `torchtitan/models/llama3/infra/parallelize.py`

### Pipeline Parallel - Assembly Line Training

**The problem**: Even with TP and FSDP, some models are just too deep - too many layers.

**The solution**: Split the model vertically by layers. GPU 0 runs layers 1-10, GPU 1 runs layers 11-20, etc. Data flows through like an assembly line.

Here's the catch - naive pipeline parallelism is terribly inefficient. While GPU 1 is computing, GPU 0 is sitting idle waiting for the next batch. The solution? **Micro-batching** - split each batch into tiny pieces and keep the pipeline full.

TorchTitan implements sophisticated schedules like "1F1B" (one forward, one backward) and even "zero-bubble" schedules that maximize GPU utilization.

**Where to find it**: `torchtitan/models/llama3/infra/pipeline.py`

### Context Parallel - Long Sequences Without Tears

**The problem**: Attention is quadratic in sequence length. A 1 million token context? That's 1 trillion attention scores. Per layer. Per head.

**The solution**: Split the sequence itself across GPUs. Each GPU handles a portion of the sequence, with careful communication for the attention computation.

This is relatively new and pretty magical - it lets you train on sequences that would otherwise be impossible.

**Where to find it**: `torchtitan/distributed/context_parallel.py`

### The Order Matters!

Parallelism strategies are applied in a specific order in `parallelize_fn`:

1. **Tensor Parallel** (split within layers)
2. **Activation Checkpointing** (trade compute for memory)
3. **torch.compile** (fuse operations for speed)
4. **FSDP2** (shard across data parallel dimension)

Why this order? Each transformation needs to see the model in a certain state. TP needs the original module structure. FSDP needs to wrap the TP-modified modules. Compile needs to see the final module structure before FSDP adds its communication hooks.

## The Model Zoo

### Llama 3 - The Star of the Show

The primary model, with full support for 8B, 70B, and 405B variants. The model code lives in `torchtitan/models/llama3/model/model.py` and it's surprisingly readable - just a standard transformer with RoPE embeddings and RMSNorm.

The magic isn't in the model definition - it's in how the parallelization code transforms this simple definition into a distributed training monster.

### Experiments Folder - The Wild West

`torchtitan/experiments/` is where new ideas live before they're ready for prime time. Some highlights:

- **simple_fsdp**: Simplified FSDP wrapper experiments
- **vlm**: Vision-language model training
- **autoparallel**: Automatic parallelism discovery (let the computer figure out how to split things!)

The rule: experiments can depend on core torchtitan, but core can never depend on experiments. It's a one-way street.

## Configuration: TOML All The Way

Every training run is configured via TOML files. Check out `torchtitan/models/llama3/train_configs/` for examples.

```toml
[training]
steps = 1000
local_batch_size = 8
seq_len = 8192

[parallelism]
data_parallel_shard_degree = 8
tensor_parallel_degree = 4
pipeline_parallel_degree = 2
```

The `JobConfig` class (`torchtitan/config/job_config.py`) parses these into typed dataclasses. If you need custom config fields for an experiment, you can extend JobConfig - see `docs/extension.md`.

## Checkpointing: Saving Your Progress

Distributed checkpointing is handled by `torchtitan/components/checkpoint.py`. The key insight: with FSDP, each GPU only has a shard of the parameters. You could gather everything to one GPU and save... but that defeats the purpose of sharding.

Instead, torchtitan uses PyTorch's Distributed Checkpoint (DCP) - each GPU saves its shard independently. Loading is the reverse. This scales to any model size.

There's even **async checkpointing** - start saving in the background while training continues. Because waiting for I/O is so 2020.

## Lessons Learned & Gotchas

### The Meta Device Trick

Creating large models normally requires enough memory to hold them. But torchtitan creates models on the "meta" device first - a fake device that tracks tensor shapes without allocating memory. Only after parallelism is applied do we materialize on real devices.

This is why you see:
```python
with torch.device("meta"):
    model = Llama(model_args)
```

### Why init_weights() is Recursive

Every module has its own `init_weights()` that calls its children's `init_weights()`. This seems redundant until you realize: with pipeline parallelism, different GPUs have different layers. Each GPU only initializes what it owns.

### The Gradient Accumulation Dance

Global batch size might be larger than what fits in memory. Solution: accumulate gradients over multiple micro-batches before stepping the optimizer. The loss function gets rescaled automatically - check `torchtitan/components/loss.py`.

### torch.compile and Distributed Don't Always Mix

`torch.compile` is amazing for single-GPU performance but can have surprising interactions with distributed primitives. TorchTitan carefully places `torch.compile` in the parallelization order to avoid these issues.

## Quick Reference: Where Things Live

| What | Where |
|------|-------|
| Main training loop | `torchtitan/train.py` |
| Model definitions | `torchtitan/models/<name>/model/` |
| Parallelization code | `torchtitan/models/<name>/infra/` |
| Training configs | `torchtitan/models/<name>/train_configs/` |
| Checkpointing | `torchtitan/components/checkpoint.py` |
| Distributed utilities | `torchtitan/distributed/` |
| TrainSpec protocol | `torchtitan/protocols/train_spec.py` |
| Experiments | `torchtitan/experiments/` |

## Running Your First Training

```bash
# Download the tokenizer first
python scripts/download_hf_assets.py --repo_id meta-llama/Llama-3.1-8B --assets tokenizer --hf_token=YOUR_TOKEN

# Train the debug model (tiny, for testing)
CONFIG_FILE="./torchtitan/models/llama3/train_configs/debug_model.toml" ./run_train.sh

# Train Llama 3 8B for real (needs 8 GPUs)
CONFIG_FILE="./torchtitan/models/llama3/train_configs/llama3_8b.toml" ./run_train.sh
```

## Why This Matters

TorchTitan isn't just another training framework - it's a teaching tool. Every design decision is made with clarity in mind. When you understand torchtitan, you understand distributed training.

The code is clean enough to copy-paste into your own projects. The abstractions are minimal enough that you can see what's actually happening. And it's maintained by the PyTorch team, so it showcases best practices for using the latest PyTorch features.

Welcome to the club. Now go train something massive! 🚀

# NOEON-core

**An independent transformer foundation from Frankenstein-Labs.**

NOEON-core keeps the audited transformer engine of OLMo-core (attention,
normalization, RoPE, initialization, LM head) and builds a NOEON-owned layer on
top: configurations, tokenizer, data pipeline, Colab T4 recipe, tests and
documentation. The goal is a small, understandable, reproducible base for the
NOEON model family, starting with a dense decoder-only model and leaving a
concrete path to mixture-of-experts.

> **Status: Phase 1 — architecture and mechanism.**
> The reference model is randomly initialized. No pretraining run was executed
> for this delivery, no checkpoint is published, and no benchmark score is
> claimed. The Colab memory numbers are analytic estimates, not T4 measurements.

## What is in the box

| Area | Component | Origin |
| --- | --- | --- |
| Engine | Dense transformer block, attention backends, RMSNorm, RoPE, SwiGLU, LM head | `olmo_core` (Apache-2.0) |
| NOEON API | `noeon_core.nn.NoeonDenseConfig`, `NoeonEngineer` | `noeon_core` |
| Tokenizer | Byte-level BPE, 8,192 tokens, trained from scratch | `noeon_core.tokenizer` |
| Data | Repository corpus builder, `uint16` token arrays, deterministic windows | `noeon_core.data` |
| Recipe | Colab T4 fp16 recipe, activation checkpointing, reference trainer | `noeon_core.train` |
| Future | Buildable MoE configuration mapped to OLMo-core MoE blocks | `noeon_core.nn.NoeonMoEConfig` |

## NOEON Engineer (dense reference model)

| Property | Value |
| --- | --- |
| Architecture | Decoder-only transformer, pre-norm |
| Parameters | **135,834,496** |
| Non-embedding parameters | 128,494,464 |
| Layers | 12 |
| Model width | 896 |
| Attention heads | 14 (head dim 64) |
| Feed-forward width | 2,560 (SwiGLU, 8/3 expansion) |
| Vocabulary | 8,192 |
| Context window | 1,024 tokens |
| Normalization | RMSNorm, eps 1e-6, QK norm enabled |
| Position encoding | RoPE, theta 500,000 |
| Attention backend | portable PyTorch SDPA by default |
| Initialization | random, seeded by `init_seed`, no external weights |

## Quickstart

```bash
git clone https://github.com/Frankenstein-Labs/Noeon-core.git
cd Noeon-core
pip install -e .
```

```python
import torch
from noeon_core.nn import NoeonDenseConfig
from noeon_core.tokenizer import NoeonTokenizer

tokenizer = NoeonTokenizer.load()
config = NoeonDenseConfig()
model = config.build(tokenizer=tokenizer)

print(f"{model.num_params:,d} parameters")
ids = torch.tensor([tokenizer.encode("NOEON Engineer", add_bos=True)])
logits = model(ids)
print(logits.shape)  # (1, seq_len, 8192)
```

The model is randomly initialized. `NoeonTokenizer.load()` reads the committed
artifact and never downloads a vocabulary.

## Tokenizer and data

The tokenizer is a byte-level BPE model trained from scratch on a deterministic
corpus built from this repository plus `data/noeon_seed_corpus.txt`. The seed
text covers English, French, code, accents, punctuation and mathematical symbols.
Byte-level fallback guarantees that any UTF-8 string round-trips.

```bash
# Rebuild the corpus and retrain the tokenizer (deterministic).
python src/scripts/noeon/train_tokenizer.py --rebuild-corpus

# Tokenize the corpus into memory-mappable uint16 arrays.
python src/scripts/noeon/prepare_data.py
```

## Colab Tesla T4 (16 GB)

The recipe uses fp16 autocast, a gradient scaler, gradient accumulation and
activation checkpointing:

| Setting | Value |
| --- | --- |
| Sequence length | 1,024 |
| Micro-batch | 8 |
| Gradient accumulation | 4 |
| Tokens per optimizer step | 32,768 |
| Optimizer | AdamW, lr 3e-4, cosine decay with warmup |
| Estimated peak memory | **3.79 GiB** of a 15 GiB usable budget |
| Measured on a T4 | **Smoke test only** — 2.5236 GiB peak for a 2×256 trainer run |

```bash
# Print the parameter and memory report. This does not train.
python src/scripts/noeon/colab_report.py

# Build the model and datasets, print the report, and exit.
python src/scripts/noeon/train_engineer.py

# Evaluate the random-init baseline. This is not a trained model.
python src/scripts/noeon/eval_engineer.py --seq-len 1024 --batch-size 4 --max-batches 20

# Real training is explicit and requires CUDA.
python src/scripts/noeon/train_engineer.py --execute --max-steps 5000
```

The notebook `notebooks/noeon_engineer_colab_t4.ipynb` performs the same
compatibility and mechanism checks. It does not start training.

## Tests

```bash
pytest src/test/noeon -q
```

The suite covers configuration validation, parameter counts, deterministic
initialization, causal masking, tokenizer round-trips, data windowing, the
reference trainer, checkpoint round-trips and notebook validity. GPU tests are
marked `gpu` and skipped when CUDA is unavailable.

## Repository layout

```text
src/noeon_core/          NOEON-owned package
  nn/                    dense and MoE configurations, model facade
  tokenizer/             byte-level BPE wrapper and committed artifact
  data/                  corpus preparation and token windows
  train/                 T4 recipe, evaluation, reference trainer
  registry.py            component provenance table
src/olmo_core/           vendored transformer engine (Apache-2.0)
src/scripts/noeon/       corpus, tokenizer, data, train, eval, report CLIs
src/test/noeon/          NOEON test suite
docs/noeon/              Phase 1 architecture and MoE plan
data/noeon_seed_corpus.txt
notebooks/noeon_engineer_colab_t4.ipynb
```

## Phase 2: mixture of experts

`NoeonMoEConfig` is a real, buildable configuration that maps NOEON
hyper-parameters onto OLMo-core's MoE blocks. Phase 1 validates construction and
parameter accounting. A tiny MoE forward pass was also executed on a T4; the
full `active_135m()` routed forward/backward has not been exercised. See
[`docs/noeon/MOE_PLAN.md`](docs/noeon/MOE_PLAN.md).

## Hugging Face artifacts

- [Cortex-SuperLab/Noeon-core](https://huggingface.co/Cortex-SuperLab/Noeon-core) — source snapshot, docs, config and tokenizer.
- [Cortex-SuperLab/Noeon-core-data](https://huggingface.co/datasets/Cortex-SuperLab/Noeon-core-data) — generated corpus and tokenized train/validation arrays.

The Hugging Face model repository does not contain a trained checkpoint.

## Provenance and license

NOEON-core is released under the Apache License 2.0. The `olmo_core` package is
a vendored copy of [OLMo-core](https://github.com/allenai/Olmo-core), copyright
The Allen Institute for AI, also under Apache-2.0. See `NOTICE` and
`THIRD_PARTY_NOTICES.md`.

## Limitations

- No pretrained checkpoint and no completed pretraining run.
- The T4 recipe memory figure is analytic; a separate two-step smoke test
  measured 2.5236 GiB peak.
- MoE construction and a tiny MoE forward pass are validated; the full
  `active_135m()` MoE forward/backward is not.
- The tokenizer corpus is a repository corpus, not a production pretraining
  corpus. Tokenizer quality is measured only by round-trip and compression
  checks, not by downstream task performance.

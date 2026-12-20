# NOEON-core — Phase 1 architecture

## Objective

Turn the imported OLMo-core tree into an independent NOEON foundation without
discarding the parts that are already correct. Phase 1 delivers:

1. a clean `noeon_core` namespace;
2. a dense decoder-only NOEON configuration;
3. a tokenizer trained from scratch;
4. a deterministic data pipeline;
5. a Colab Tesla T4 recipe and a reference trainer;
6. tests and a reproducible verification report;
7. a concrete, buildable path to mixture-of-experts.

Phase 1 does **not** deliver a trained checkpoint, a benchmark score or a T4
measurement. Those require real runs and are deliberately out of scope.

## Provenance

| Layer | Code | Origin | License |
| --- | --- | --- | --- |
| Attention, RMSNorm, RoPE, SwiGLU, residuals | `olmo_core.nn.transformer` | OLMo-core | Apache-2.0 |
| Attention backends | `olmo_core.nn.attention` | OLMo-core | Apache-2.0 |
| Initialization and parameter counting | `olmo_core.nn.transformer.model` | OLMo-core | Apache-2.0 |
| LM head and causal cross-entropy | `olmo_core.nn.lm_head` | OLMo-core | Apache-2.0 |
| Dense and MoE configurations | `noeon_core.nn.config` | NOEON | Apache-2.0 |
| Model facade | `noeon_core.nn.model` | NOEON | Apache-2.0 |
| Tokenizer | `noeon_core.tokenizer` | NOEON | Apache-2.0 |
| Data pipeline | `noeon_core.data` | NOEON | Apache-2.0 |
| T4 recipe, evaluation, trainer | `noeon_core.train` | NOEON | Apache-2.0 |
| Distributed trainer and launcher | `olmo_core.train`, `olmo_core.launch` | OLMo-core | Apache-2.0 |

The vendored engine is kept intact so that upstream fixes can be reviewed and
applied. NOEON code depends on its public classes rather than copying them.

## Architecture

```text
token ids
   │
   ▼
embedding (8192 × 896)
   │
   ├── block 0 ────────────────────────────────┐
   │     RMSNorm → attention (14 heads, RoPE)  │
   │        └── residual add                   │
   │     RMSNorm → SwiGLU MLP (896 → 2560)     │
   │        └── residual add                   │
   ├── ... 12 blocks total ────────────────────┤
   │                                           │
   ▼                                           │
final RMSNorm                                  │
   │                                           │
   ▼                                           │
LM head (896 → 8192)                           │
   │                                           │
   ▼                                           │
logits → next-token cross-entropy ◄────────────┘
```

The block is OLMo-core's pre-norm transformer block. Attention uses grouped
query attention when `n_kv_heads` is set; the default uses full multi-head
attention. QK normalization is enabled by default. The feed-forward network is
SwiGLU with a 2,560-wide hidden layer, which is the 8/3 expansion rounded to a
multiple of 256.

## Dense configuration

`NoeonDenseConfig` defaults:

| Field | Value |
| --- | --- |
| `d_model` | 896 |
| `n_layers` | 12 |
| `n_heads` | 14 |
| `n_kv_heads` | `None` (full MHA) |
| `head_dim` | 64 |
| `vocab_size` | 8,192 |
| `max_seq_len` | 1,024 |
| `ffn_hidden_size` | `None` → 2,560 |
| `rope_theta` | 500,000 |
| `qk_norm` | `True` |
| `layer_norm_eps` | 1e-6 |
| `tie_word_embeddings` | `False` |
| `init_std` | 0.02 |
| `init_seed` | 0 |
| `dtype` | `float32` |
| `attn_backend` | `torch` (SDPA) |

Parameter accounting:

| Component | Parameters |
| --- | ---: |
| Token embedding | 7,340,032 |
| 12 attention blocks (projections + norms) | 38,567,424 |
| 12 SwiGLU MLPs (projections + block norms) | 82,586,112 |
| Final norm + LM head | 7,340,928 |
| **Total** | **135,834,496** |
| Non-embedding | 128,494,464 |

The count is produced by OLMo-core's `TransformerConfig.num_params`, not by a
hand-written estimate. The MLP row includes 10,752 block-normalization
parameters; the projection-only MLP count is 82,575,360.

## Initialization

`NoeonEngineer` builds the transformer and then calls
`Transformer.init_weights(device=...)`. This applies OLMo-core's seeded
initialization, so two models with the same `init_seed` are bit-identical and
models with different seeds differ. There is no download path, no checkpoint URL
and no `from_pretrained` method.

## Tokenizer

The tokenizer is a byte-level BPE model with an 8,192-token vocabulary:

- special tokens: `<pad>` 0, `<bos>` 1, `<eos>` 2, `<unk>` 3;
- initial alphabet: all 256 byte values;
- pre-tokenizer: byte-level, no prefix space;
- decoder: byte-level;
- training corpus: deterministic repository corpus plus
  `data/noeon_seed_corpus.txt`;
- no downloaded vocabulary or merge table.

The byte-level alphabet guarantees that arbitrary UTF-8 text round-trips, even
when it was not present in the training corpus.

## Data pipeline

`prepare_tokenized_data` splits the corpus on the `===== FILE: ... =====`
markers, tokenizes each document, appends `<eos>`, concatenates the stream and
writes two `uint16` arrays:

- `train.npy` — first 99% of tokens, aligned to the sequence length;
- `val.npy` — held-out remainder.

`NoeonTokenDataset` memory-maps the arrays and returns `input_ids` plus
next-token `labels`. Training windows are sampled with a seeded NumPy generator;
validation windows are non-overlapping and deterministic.

## Colab T4 recipe

`ColabT4Config` defaults:

| Field | Value |
| --- | --- |
| `seq_len` | 1,024 |
| `micro_batch_size` | 8 |
| `grad_accum_steps` | 4 |
| `tokens_per_step` | 32,768 |
| `max_steps` | 5,000 |
| `lr` | 3e-4 |
| `min_lr_ratio` | 0.1 |
| `warmup_steps` | 200 |
| `weight_decay` | 0.1 |
| `precision` | `fp16` |
| `activation_checkpointing` | `True` |
| `grad_clip` | 1.0 |

The reference trainer implements fp16 autocast with `torch.amp.GradScaler`,
gradient accumulation, gradient clipping, cosine decay with warmup, periodic
validation and optional checkpointing. Activation checkpointing wraps each
transformer block with non-reentrant `torch.utils.checkpoint`.

### Analytic memory estimate

| Component | GiB |
| --- | ---: |
| fp32 weights | 0.51 |
| fp32 gradients | 0.51 |
| AdamW moments | 1.01 |
| activations (with checkpointing) | 0.27 |
| logits | 0.12 |
| runtime reserve | 1.00 |
| **Estimated peak** | **3.79** |
| T4 usable budget | 15.00 |
| Headroom | 11.21 |

Assumptions: fp32 master weights and gradients, two AdamW moments, one
layer-boundary activation per block, 2-byte activations and logits, a 1.15×
allocator fragmentation factor and a 1 GiB CUDA context reserve. The estimate is
not a measurement.

## Public API

```python
from noeon_core.nn import NoeonDenseConfig, NoeonMoEConfig, NoeonEngineer
from noeon_core.tokenizer import NoeonTokenizer
from noeon_core.data import NoeonTokenDataset, prepare_tokenized_data
from noeon_core.train import ColabT4Config, NoeonTrainer, evaluate_loss
```

## Reproduce

```bash
pip install -e .
python src/scripts/noeon/train_tokenizer.py --rebuild-corpus
python src/scripts/noeon/prepare_data.py
python src/scripts/noeon/colab_report.py
python src/scripts/noeon/train_engineer.py          # dry run
python src/scripts/noeon/eval_engineer.py --seq-len 128 --batch-size 1 --max-batches 1
pytest src/test/noeon -q
```

Real training is an explicit opt-in:

```bash
python src/scripts/noeon/train_engineer.py --execute --max-steps 5000
```

## Verification summary

See [`VERIFICATION.md`](VERIFICATION.md) for commands, hashes and measured
values. In short: the NOEON suite passes on CPU, the default model has
135,834,496 parameters, random-init loss is near `ln(8192)`, the causal check
shows zero change in earlier logits when the final token changes, and the
analytic T4 estimate fits the budget. No training run was performed.

## Limitations

- No pretrained weights and no completed pretraining run.
- The T4 memory figure is analytic and must be confirmed on a real device.
- The tokenizer corpus is a repository corpus, not a production pretraining
  corpus.
- MoE construction is validated, but the routed forward pass needs CUDA kernels
  and is not exercised in Phase 1.
- The reference trainer is single-device. The OLMo-core distributed trainer is
  retained for later phases but is not used by the T4 recipe.

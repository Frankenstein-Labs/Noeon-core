# NOEON-core — Phase 1 verification

This document records what was actually executed in the Phase 1 environment and
what was not. It is a lab notebook, not a marketing page.

## Environment

| Item | Value |
| --- | --- |
| CPU (local) | 4 cores |
| RAM (local) | ~16 GB |
| GPU (local) | none |
| Python (local) | 3.13.15 |
| PyTorch (local) | 2.13.0+cpu |
| GPU (remote audit) | Tesla T4, 14.56 GiB, CUDA 13.0 |
| Python (T4) | 3.13.18 |
| PyTorch (T4) | 2.14.1+cu130 |
| `dion` | 0.22.2 |
| CUDA / TransformerEngine | T4 CUDA available; TransformerEngine unavailable |

Phase 1.1 was first audited on CPU. The same suite and a full-size model audit
were then executed on a Colab Tesla T4. The T4 figures below are measured; they
are not estimates. The model was not pretrained.

Colab's PyTorch 2.14.1 is outside the package's declared `torch>=2.10,<2.14`
range. The T4 run used the repository through `PYTHONPATH` without reinstalling
torch, and all tests passed; the dependency bound should still be revisited
before publishing a T4-specific wheel.

## Test suite

```bash
pytest src/test/noeon -q
```

Local result:

```text
48 passed, 2 skipped
```

T4 result:

```text
50 passed, 1 warning in 13.18s
```

The two tests skipped locally are the GPU-only tests (`@pytest.mark.gpu`); both
ran and passed on the T4.

Coverage:

- configuration validation and parameter counts;
- deterministic initialization (same seed identical, different seed differs);
- forward logits shape, finite causal loss and backward gradients;
- causal masking (earlier logits unchanged when the final token changes);
- tokenizer round-trips (English, French, accents, CJK, emoji, code, math);
- tokenizer determinism on a small corpus;
- data window shapes, label shift, deterministic validation;
- `prepare_tokenized_data` output and metadata;
- reference trainer steps, checkpoint round-trip and evaluation;
- notebook JSON validity and code-cell compilation;
- preserved engine primitives are importable from `noeon_core.nn`.

## Tokenizer

Commands:

```bash
python src/scripts/noeon/train_tokenizer.py --rebuild-corpus
```

Observed:

| Item | Value |
| --- | --- |
| Corpus | `data/corpus/noeon_corpus.txt` |
| Corpus bytes | 11,684,503 |
| Corpus SHA-256 | `681ac682c7e297023b6dfcc00b7ea9c3b6437dbcf1ab977a05f59cde7b12b7d0` |
| Tokenizer artifact | `src/noeon_core/tokenizer/artifacts/noeon_bpe_8192.json` |
| Artifact size | 536 KB |
| Artifact SHA-256 | `a7dd96b9726ed30a5d2b328c35f751478078ca6ad28b7540cf92194b4440de32` |
| Vocabulary | 8,192 |
| Special ids | `<pad>` 0, `<bos>` 1, `<eos>` 2, `<unk>` 3 |
| Corpus tokens | 3,513,798 |
| Corpus bytes per token | 3.33 |
| Seed corpus tokens | 3,027 |
| Seed corpus bytes per token | 2.96 |

The corpus file is generated and not committed; the hash identifies the Phase 1
build used for the committed tokenizer artifact. The token count above is a
direct tokenization of the whole file. The data preparation script reports
3,493,921 tokens because it tokenizes each document separately and appends one
`<eos>` per document.

Retraining twice produced the same artifact SHA-256, so the tokenizer is
deterministic for this corpus and `tokenizers` version.

## Dense model

| Item | Value |
| --- | --- |
| Total parameters | 135,834,496 |
| Non-embedding parameters | 128,494,464 |
| Token embedding | 7,340,032 |
| Attention blocks (projections + norms) | 38,567,424 |
| SwiGLU MLPs (projections + block norms) | 82,586,112 |
| Final norm + LM head | 7,340,928 |

These values come from `TransformerConfig.num_params` and a state-dict sum, and
they agree. The MLP row includes 10,752 block-normalization parameters; the
projection-only MLP count is 82,575,360.

### Random-init forward pass

Command:

```bash
python src/scripts/noeon/eval_engineer.py --seq-len 128 --batch-size 1 --max-batches 1
```

Observed on CPU with randomly initialized weights:

```text
loss            8.817560195922852
perplexity      6751.771513802988
bits/token      12.721050367397815
tokens          128
earlier diff    0.0
final diff      1.4072587490081787
```

`ln(8192) = 9.0109`. A random model should be near this value; 8.82 is close
and confirms that the loss is wired correctly. This is **not** a quality result
and the model is **not** trained.

The causal check changes only the final token. Earlier logits differ by exactly
`0.0`, and the final position changes. This confirms the causal mask.

## T4 GPU audit

The audit ran on a Colab Tesla T4 with 14.563 GiB, compute capability 7.5,
PyTorch 2.14.1+cu130 and CUDA 13.0. TransformerEngine was unavailable, so the
model used the torch attention backend. The full suite passed: **50 passed**.

### Full-size model

| Item | Value |
| --- | ---: |
| Direct `sum(p.numel())` | 135,834,496 |
| Config `num_params` | 135,834,496 |
| Trainable parameters | 135,834,496 |
| Embedding parameters | 7,340,032 |
| Non-embedding parameters | 128,494,464 |
| Allocated weights | 0.506 GiB |

The direct count matches the configuration exactly. Two models built with the
same seed had identical probe tensors; a model built with a different seed
differed. No checkpoint or pretrained weight was loaded.

### fp16 forward and backward

Input shape `(2, 256)`, labels shifted by one token:

| Item | Value |
| --- | ---: |
| Loss | 9.1676 |
| Loss finite | yes |
| Logits shape | `(2, 256, 8192)` |
| Gradient norm | 6.7970 |
| Gradients finite and non-zero | yes |
| Peak allocated memory | 1.2061 GiB |
| Forward + backward time | 0.2709 s |

The time is a single smoke measurement, not a throughput benchmark.

### Reference trainer smoke test

The reference trainer ran two real optimizer steps with micro-batch 2,
gradient accumulation 2, sequence length 256, fp16 autocast and activation
checkpointing.

| Item | Value |
| --- | ---: |
| Optimizer steps | 2 |
| Tokens seen | 2,048 |
| Training losses | 9.1908, 9.1738 |
| Validation losses | 9.1095, 9.0736 |
| Peak allocated memory | 2.5236 GiB |
| Wall time | 0.8851 s |

All losses were finite. This validates the loop mechanics; it is **not** a
pretraining run and the losses are **not** model-quality results.

The causal check returned `earlier_max_abs_diff = 0.0` and
`final_max_abs_diff = 1.5134`. A random-init validation baseline on 1,024
tokens returned loss 9.1156, perplexity 9,095.84 and 13.1510 bits/token. These
are random-init numbers, not quality results.

### End-to-end script run

The repository scripts were executed on the T4 in sequence:

| Script | Result |
| --- | --- |
| `build_corpus.py` | 11,689,194 bytes, SHA-256 `1910082a6f62c4430540ecff795f546472e9da7d73b21fe5f8a5627f5f7eb8b1` |
| `prepare_data.py --max-tokens 4000000` | 870 documents, 3,495,233 tokens, train 3,460,096, validation 35,137 |
| `train_engineer.py --execute --max-steps 2` | micro-batch 8, accumulation 4, sequence 1024, 65,536 tokens, last loss 9.0643, grad norm 8.0508 |
| `eval_engineer.py --checkpoint step-2.pt --max-batches 2` | loss 8.8810, perplexity 7,194.16, 12.8126 bits/token, 8,192 tokens |
| `colab_report.py --json` | analytic peak 3.786 GiB, fits the 15 GiB budget |

The checkpoint existed only on the ephemeral Colab VM and was not published.
The two optimizer steps are a smoke test, not a training run.

## Colab T4 estimate

Command:

```bash
python src/scripts/noeon/colab_report.py
```

Observed:

| Component | GiB |
| --- | ---: |
| fp32 weights | 0.506 |
| fp32 gradients | 0.506 |
| AdamW moments | 1.012 |
| activations | 0.267 |
| logits | 0.122 |
| runtime reserve | 1.000 |
| **Estimated peak** | **3.786** |
| Budget | 15.000 |
| Headroom | 11.214 |

`measured_on_t4 = False` because this report is analytic. The separate T4 audit
measured 2.5236 GiB peak for the 2×256 trainer smoke and 1.2061 GiB for a 2×256
forward/backward pass. The estimate assumes fp32 master weights and gradients,
two AdamW moments, one layer-boundary activation per block, 2-byte
activations/logits, a 1.15× fragmentation factor and a 1 GiB reserve.

## MoE configuration

Command:

```python
from noeon_core.nn import NoeonMoEConfig
config = NoeonMoEConfig(num_experts=8, top_k=2, expert_hidden_size=1280)
print(config.num_params, config.num_active_params)
```

Observed:

```text
383646592 135920512
```

Construction and parameter accounting work. On the T4, `tiny_moe()` built a
164,672-parameter model (115,520 active) and completed a finite fp16 forward
pass with loss 5.4572. The full `active_135m()` routed forward/backward was
**not** executed; that path still needs validation.

## Reference trainer

The trainer was exercised on a tiny CPU model for two optimizer steps:

- loss values were finite;
- weights changed;
- checkpoint save/load round-tripped exactly;
- evaluation produced finite loss, perplexity and bits per token.

This validates the loop mechanics. It is not a pretraining run and its loss
values are not reported as model quality.

## One-epoch T4 training run

The dense 135.8M model was trained for one pass over the available training
tokens on a Tesla T4:

```bash
python src/scripts/noeon/build_corpus.py
python src/scripts/noeon/prepare_data.py --max-tokens 4000000
python src/scripts/noeon/train_engineer.py --execute --one-epoch \
  --checkpoint-dir /content/noeon-checkpoints --checkpoint-interval 10
```

Observed:

| Item | Value |
| --- | ---: |
| Optimizer steps | 106 |
| Epochs | 1 |
| Training tokens | 3,461,120 |
| Validation tokens | 35,864 |
| Tokens seen | 3,473,408 |
| Final training loss | 3.0164 |
| Validation loss | 3.7978 |
| Validation perplexity | 44.60 |
| Validation bits per token | 5.4791 |
| Peak allocated memory | 3.366 GiB |
| Wall time | 521.951 s |
| Device | Tesla T4, fp16 |

The checkpoint was exported to `model.safetensors` (543,353,496 bytes) and
uploaded to https://huggingface.co/Cortex-SuperLab/Noeon-core. Reloading the
uploaded file into a fresh `NoeonDenseConfig` gave 135,834,496 parameters, 135
state tensors, zero missing keys and zero unexpected keys. A forward pass on a
short prompt produced finite logits of shape `(1, 10, 8192)`.

This is a complete pass over the repository corpus, not a production
pretraining run. It is not a benchmark and no model-quality claim follows from
the loss values.

## What was not done

- No production pretraining run; the completed run is one epoch over a small
  repository corpus.
- No 5,000-step recipe run; that schedule would repeat the corpus about 47 times.
- No full `active_135m()` MoE forward/backward pass.
- No downstream benchmark or task evaluation.
- No claim that the tokenizer is better than any other tokenizer.

## Package audit

- `python -m build --wheel` succeeds and produces
  `noeon_core-0.1.0-py3-none-any.whl`.
- Wheel metadata reports `Name: noeon-core`, `Version: 0.1.0`.
- The wheel contains `noeon_core/nn/engine.py`, `py.typed`, the tokenizer
  artifact and `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`.
- Installing the wheel into an isolated `--target` directory and importing it
  from outside the repository loads the tokenizer and reports 135,834,496
  parameters.

## Reproduction

```bash
pip install -e .
python src/scripts/noeon/train_tokenizer.py --rebuild-corpus
python src/scripts/noeon/prepare_data.py
python src/scripts/noeon/colab_report.py
python src/scripts/noeon/train_engineer.py
python src/scripts/noeon/train_engineer.py --execute --one-epoch \
  --checkpoint-dir runs/noeon-one-epoch
python src/scripts/noeon/eval_engineer.py --seq-len 128 --batch-size 1 --max-batches 1
pytest src/test/noeon -q
```

Hugging Face mirrors:

- Model/source snapshot: https://huggingface.co/Cortex-SuperLab/Noeon-core
- Dataset: https://huggingface.co/datasets/Cortex-SuperLab/Noeon-core-data

T4 smoke sequence used in the audit:

```bash
python src/scripts/noeon/build_corpus.py
python src/scripts/noeon/prepare_data.py --max-tokens 4000000
python src/scripts/noeon/train_engineer.py --execute --max-steps 2 \
  --checkpoint-dir /content/noeon-checkpoints --checkpoint-interval 1
python src/scripts/noeon/eval_engineer.py \
  --checkpoint /content/noeon-checkpoints/step-2.pt --max-batches 2
pytest src/test/noeon -q
```

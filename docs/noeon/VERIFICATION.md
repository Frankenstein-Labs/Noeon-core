# NOEON-core — Phase 1 verification

This document records what was actually executed in the Phase 1 environment and
what was not. It is a lab notebook, not a marketing page.

## Environment

| Item | Value |
| --- | --- |
| CPU | 4 cores |
| RAM | ~16 GB |
| GPU | none |
| Python | 3.13 |
| PyTorch | 2.13.0+cpu |
| `dion` | 0.22.2 |
| CUDA / TransformerEngine | unavailable |

Because no GPU was present, the T4 recipe was validated by construction, shape
checks and analytic memory estimates. It was not run on a T4.

## Test suite

```bash
pytest src/test/noeon -q
```

Result:

```text
48 passed, 2 skipped
```

The two skipped tests are GPU-only (`@pytest.mark.gpu`).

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
| Attention blocks | 38,567,424 |
| SwiGLU MLPs | 82,586,112 |
| Final norm + LM head | 7,340,928 |

These values come from `TransformerConfig.num_params` and a state-dict sum, and
they agree.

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

`measured_on_t4 = False`. The estimate assumes fp32 master weights and
gradients, two AdamW moments, one layer-boundary activation per block, 2-byte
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

Construction and parameter accounting work. The routed forward pass was **not**
executed: OLMo-core's MoE path requires CUDA kernels that are absent in this
environment. `NoeonMoEConfig.tiny_moe()` builds a 164,672-parameter model for
configuration tests, but its forward pass is also not run.

## Reference trainer

The trainer was exercised on a tiny CPU model for two optimizer steps:

- loss values were finite;
- weights changed;
- checkpoint save/load round-tripped exactly;
- evaluation produced finite loss, perplexity and bits per token.

This validates the loop mechanics. It is not a pretraining run and its loss
values are not reported as model quality.

## What was not done

- No pretraining run on the full corpus.
- No checkpoint published.
- No T4 execution or measured T4 memory.
- No MoE forward/backward pass.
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
python src/scripts/noeon/eval_engineer.py --seq-len 128 --batch-size 1 --max-batches 1
pytest src/test/noeon -q
```

# NOEON-core — Phase 2 mixture-of-experts plan

## Status

`NoeonMoEConfig` is implemented and buildable. It maps NOEON hyper-parameters
onto OLMo-core's MoE blocks and reports total and active parameter counts.

Phase 1 does **not** run a routed forward pass. OLMo-core's MoE path uses
custom CUDA kernels from `olmo_core.ops.moe`; without those kernels the forward
pass stops at `assert kernels is not None`. CPU execution is therefore not
supported for MoE. The Phase 1 test suite validates construction and parameter
accounting only.

## Design target

Keep the dense NOEON Engineer as the reference. Add a sparse variant with
roughly the same active parameter count and compute per token, but a larger
total parameter count:

| Property | Dense Engineer | Candidate MoE |
| --- | ---: | ---: |
| Layers | 12 | 12 |
| Model width | 896 | 896 |
| Heads | 14 | 14 |
| Vocabulary | 8,192 | 8,192 |
| Experts | 1 | 8 |
| Top-k | 1 | 2 |
| Expert hidden size | 2,560 | 1,280 |
| Total parameters | 135,834,496 | 383,646,592 |
| Active parameters | 135,834,496 | 135,920,512 |

The candidate is available as `NoeonMoEConfig.active_135m()`, equivalent to
`NoeonMoEConfig(num_experts=8, top_k=2, expert_hidden_size=1280)`. Both counts
come from OLMo-core's parameter accounting, not from a hand estimate.

## Configuration

`NoeonMoEConfig` extends `NoeonDenseConfig` with:

| Field | Meaning |
| --- | --- |
| `num_experts` | Number of routed experts per block |
| `top_k` | Experts selected per token |
| `expert_hidden_size` | Hidden width of each expert MLP |
| `shared_expert_hidden_size` | Optional always-on shared expert |
| `dropless` | Use the dropless implementation when supported |
| `capacity_factor` | Token capacity per expert, when dropping is enabled |
| `lb_loss_weight` | Load-balancing auxiliary loss weight |
| `z_loss_weight` | Router z-loss weight |
| `reordered_norm` | Use the reordered-norm MoE block |

Validation rejects `top_k > num_experts`, non-positive expert counts and
non-positive expert widths.

## Routing and losses

The router is a linear projection from the model width to `num_experts`. Each
token is assigned to the `top_k` experts with the highest router logits. The
expert outputs are combined with the router probabilities.

Two auxiliary terms are planned:

- **Load-balancing loss** (`lb_loss_weight`): penalizes uneven expert usage so
  that a few experts do not absorb most tokens.
- **Router z-loss** (`z_loss_weight`): keeps router logits small and improves
  numerical stability.

Both are already fields of the configuration and are passed to OLMo-core's MoE
block.

## Kernel and hardware requirements

- Routed MoE requires the OLMo-core CUDA MoE kernels (`olmo_core.kernels.moe`).
- The default `torch` attention backend is independent of the MoE kernels.
- A T4 supports fp16 tensor cores. The MoE kernels must be built for the T4's
  compute capability and the installed CUDA/torch pair.
- The reference trainer's activation checkpointing wraps whole blocks; it does
  not change the kernel requirement.

## Analytic T4 estimate

`ColabT4Config(model=NoeonMoEConfig(...), micro_batch_size=4,
grad_accum_steps=8)` produces:

| Component | GiB |
| --- | ---: |
| Weights, gradients, AdamW states | 5.72 |
| Activations and logits | 0.20 |
| CUDA context reserve | 1.00 |
| 1.15× fragmentation factor | included above |
| **Estimated peak** | **7.80** |
| T4 usable budget | 15.00 |

This is an analytic estimate and does not include routing metadata or kernel
workspace. It must be measured on a real T4 before it is reported as a result.

## Evaluation plan

The comparison must be honest and controlled:

1. Train the dense Engineer and the MoE candidate on the same token budget.
2. Compare validation cross-entropy, perplexity and bits per token.
3. Report total parameters, active parameters, tokens per second and peak memory.
4. Report expert utilization; a collapsed router invalidates the comparison.
5. Do not claim a win from total parameters alone. The relevant baseline is the
   dense model at the same active compute.

No MoE training run is claimed in Phase 1.

## Milestones

1. **M1 — configuration and accounting.** Done: buildable config, parameter
   counts, tests.
2. **M2 — CUDA kernel validation.** Build OLMo-core MoE kernels on the target
   GPU, run a forward/backward smoke test, record peak memory.
3. **M3 — short MoE run.** Train a small number of steps, verify finite loss and
   non-collapsed expert usage.
4. **M4 — controlled comparison.** Match active compute against the dense model
   and report validation metrics.
5. **M5 — decision.** Adopt MoE only if it improves validation loss per unit of
   compute without routing collapse.

## Risks

| Risk | Mitigation |
| --- | --- |
| Routing collapse | Load-balancing loss, expert-utilization logging, top-k > 1 |
| Kernel unavailable on T4 | Validate the build before committing to a run |
| Memory growth from routing metadata | Measure peak memory; reduce micro-batch if needed |
| Throughput loss from sparse gathers | Compare tokens per second against dense |
| Misleading comparisons | Match active parameters and token budget |

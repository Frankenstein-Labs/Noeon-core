"""
Provenance registry for the NOEON-core Phase 1 build.

Every component used by :mod:`noeon_core` is listed here with its origin so
that the boundary between the vendored OLMo-core engine and NOEON-owned code
is explicit and auditable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Origin = Literal["olmo_core", "noeon_core"]


@dataclass(frozen=True)
class Component:
    """A single architectural component and where it comes from."""

    name: str
    module: str
    origin: Origin
    license: str
    notes: str


COMPONENTS: tuple[Component, ...] = (
    Component(
        "Dense transformer block",
        "olmo_core.nn.transformer",
        "olmo_core",
        "Apache-2.0",
        "Reused unchanged: attention, RMSNorm, RoPE, residual stream, MLP.",
    ),
    Component(
        "Attention backends",
        "olmo_core.nn.attention",
        "olmo_core",
        "Apache-2.0",
        "Reused unchanged. NOEON defaults to the portable 'torch' SDPA backend.",
    ),
    Component(
        "Initialization",
        "olmo_core.nn.transformer.model.Transformer.init_weights",
        "olmo_core",
        "Apache-2.0",
        "Reused unchanged; every NOEON model is randomly initialized.",
    ),
    Component(
        "LM head and causal loss",
        "olmo_core.nn.lm_head",
        "olmo_core",
        "Apache-2.0",
        "Reused unchanged, including next-token cross-entropy.",
    ),
    Component(
        "Dense / MoE configurations",
        "noeon_core.nn.config",
        "noeon_core",
        "Apache-2.0",
        "NOEON-owned presets; MoE is exposed through OLMo-core's existing MoE blocks.",
    ),
    Component(
        "NOEON Engineer model facade",
        "noeon_core.nn.model",
        "noeon_core",
        "Apache-2.0",
        "Random-init causal LM wrapper with tokenizer helpers; no pretrained weights.",
    ),
    Component(
        "NOEON BPE tokenizer",
        "noeon_core.tokenizer",
        "noeon_core",
        "Apache-2.0",
        "Trained from scratch on a deterministic repository corpus; no external vocab.",
    ),
    Component(
        "Data pipeline",
        "noeon_core.data",
        "noeon_core",
        "Apache-2.0",
        "Memmap token windows, deterministic train/validation splits.",
    ),
    Component(
        "Colab T4 recipe and reference trainer",
        "noeon_core.train",
        "noeon_core",
        "Apache-2.0",
        "fp16 autocast, gradient accumulation, activation checkpointing, eval.",
    ),
    Component(
        "Distributed trainer / launcher",
        "olmo_core.train, olmo_core.launch",
        "olmo_core",
        "Apache-2.0",
        "Kept intact for later phases; not required by the Colab recipe.",
    ),
)


def component_table() -> str:
    """Return a plain-text table of every component and its origin."""
    rows = [("component", "module", "origin", "license")]
    rows.extend((c.name, c.module, c.origin, c.license) for c in COMPONENTS)
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = []
    for idx, row in enumerate(rows):
        lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
        if idx == 0:
            lines.append("  ".join("-" * widths[i] for i in range(len(widths))))
    return "\n".join(lines)


__all__ = ["Component", "COMPONENTS", "component_table"]

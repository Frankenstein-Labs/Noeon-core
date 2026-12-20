"""
Noeon-core: PyTorch building blocks for the noeon ecosystem.

``noeon_core`` is the public NOEON namespace. Phase 1 reuses the audited
``olmo_core`` transformer engine (attention, normalization, initialization,
LM head) and adds NOEON-owned configurations, tokenizer, data pipeline and
training recipes. See ``docs/noeon/PHASE1.md`` for the component inventory.
"""

from __future__ import annotations

from .registry import COMPONENTS, Component, component_table
from .version import VERSION, VERSION_SHORT

__version__ = VERSION

__all__ = [
    "VERSION",
    "VERSION_SHORT",
    "__version__",
    "Component",
    "COMPONENTS",
    "component_table",
]

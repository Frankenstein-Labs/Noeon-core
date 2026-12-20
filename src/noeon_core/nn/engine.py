"""Transformer primitives preserved from OLMo-core and exposed under NOEON."""

from __future__ import annotations

from olmo_core.nn.attention import (
    Attention,
    AttentionConfig,
    AttentionType,
)
from olmo_core.nn.feed_forward import FeedForward, FeedForwardConfig
from olmo_core.nn.layer_norm import LayerNorm, LayerNormConfig, RMSNorm
from olmo_core.nn.lm_head import LMHead, LMHeadConfig, LMOutputWithLoss
from olmo_core.nn.transformer import (
    Transformer,
    TransformerBlock,
    TransformerBlockConfig,
    TransformerBlockType,
    TransformerConfig,
    TransformerType,
)

__all__ = [
    "Attention",
    "AttentionConfig",
    "AttentionType",
    "FeedForward",
    "FeedForwardConfig",
    "LayerNorm",
    "LayerNormConfig",
    "RMSNorm",
    "LMHead",
    "LMHeadConfig",
    "LMOutputWithLoss",
    "Transformer",
    "TransformerBlock",
    "TransformerBlockConfig",
    "TransformerBlockType",
    "TransformerConfig",
    "TransformerType",
]

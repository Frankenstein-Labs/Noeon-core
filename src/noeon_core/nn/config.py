"""
NOEON transformer configurations.

The dense configuration is the Phase 1 reference architecture. It deliberately
delegates the block internals (attention, normalization, RoPE, MLP, LM head) to
the audited ``olmo_core`` implementation while owning the NOEON naming,
validation and presets.

``NoeonMoEConfig`` is the Phase 2 hook: it maps NOEON MoE hyper-parameters onto
OLMo-core's existing mixture-of-experts blocks. It is buildable today, but no
MoE training run is claimed in Phase 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional

from olmo_core.config import DType
from olmo_core.nn.attention import AttentionBackendName
from olmo_core.nn.config import ModelConfig
from olmo_core.nn.feed_forward import FeedForwardConfig
from olmo_core.nn.transformer import TransformerConfig
from olmo_core.utils import ensure_multiple_of

if TYPE_CHECKING:
    from .model import NoeonEngineer

DEFAULT_VOCAB_SIZE = 8192
DEFAULT_MAX_SEQ_LEN = 1024
FFN_MULTIPLE_OF = 256


def default_ffn_hidden_size(d_model: int) -> int:
    """The Llama-style 8/3 expansion used by OLMo-core, rounded to 256."""
    return ensure_multiple_of(int(8 * d_model / 3), FFN_MULTIPLE_OF)


@dataclass
class NoeonDenseConfig(ModelConfig):
    """
    Configuration of a dense, decoder-only NOEON transformer.

    The default is the "NOEON Engineer" Phase 1 model: 135,834,496 parameters
    with an 8,192-token vocabulary and a 1,024-token context window.
    """

    d_model: int = 896
    n_layers: int = 12
    n_heads: int = 14
    n_kv_heads: Optional[int] = None
    vocab_size: int = DEFAULT_VOCAB_SIZE
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN
    ffn_hidden_size: Optional[int] = None
    rope_theta: int = 500_000
    qk_norm: bool = True
    layer_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    init_std: float = 0.02
    embedding_init_std: Optional[float] = None
    init_seed: int = 0
    dtype: DType = DType.float32
    attn_backend: AttentionBackendName = AttentionBackendName.torch

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.n_layers <= 0 or self.n_heads <= 0:
            raise ValueError("d_model, n_layers and n_heads must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_kv_heads is not None and self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.vocab_size <= 0 or self.max_seq_len <= 0:
            raise ValueError("vocab_size and max_seq_len must be positive")
        if self.ffn_hidden_size is not None and self.ffn_hidden_size <= 0:
            raise ValueError("ffn_hidden_size must be positive when set")
        if self.init_std <= 0:
            raise ValueError("init_std must be positive")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_transformer_config(self) -> TransformerConfig:
        """Translate the NOEON config into the underlying OLMo-core config."""
        kwargs: Dict[str, Any] = dict(
            d_model=self.d_model,
            vocab_size=self.vocab_size,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            qk_norm=self.qk_norm,
            rope_theta=self.rope_theta,
            layer_norm_eps=self.layer_norm_eps,
            attn_backend=self.attn_backend,
            dtype=self.dtype,
            init_std=self.init_std,
            init_seed=self.init_seed,
            tie_word_embeddings=self.tie_word_embeddings,
        )
        if self.embedding_init_std is not None:
            kwargs["embedding_init_std"] = self.embedding_init_std
        if self.ffn_hidden_size is not None:
            kwargs["feed_forward"] = FeedForwardConfig(
                hidden_size=self.ffn_hidden_size, bias=False, dtype=self.dtype
            )
        return TransformerConfig.llama_like(**kwargs)

    @property
    def num_params(self) -> int:
        return self.to_transformer_config().num_params

    @property
    def num_non_embedding_params(self) -> int:
        return self.to_transformer_config().num_non_embedding_params

    @property
    def num_active_params(self) -> int:
        return self.to_transformer_config().num_active_params

    def describe(self) -> Dict[str, Any]:
        """A JSON-safe summary used by reports and tests."""
        return {
            "name": type(self).__name__,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "ffn_hidden_size": self.ffn_hidden_size
            if self.ffn_hidden_size is not None
            else default_ffn_hidden_size(self.d_model),
            "vocab_size": self.vocab_size,
            "max_seq_len": self.max_seq_len,
            "num_params": self.num_params,
            "num_non_embedding_params": self.num_non_embedding_params,
            "num_active_params": self.num_active_params,
            "tie_word_embeddings": self.tie_word_embeddings,
            "attn_backend": str(self.attn_backend),
        }

    def build(self, *, init_device: str = "cpu", tokenizer: Any = None) -> "NoeonEngineer":
        from .model import NoeonEngineer

        return NoeonEngineer(self, init_device=init_device, tokenizer=tokenizer)

    @classmethod
    def engineer_135m(cls, **kwargs: Any) -> "NoeonDenseConfig":
        """The Phase 1 reference model (135.8M parameters)."""
        return cls(**kwargs)

    @classmethod
    def tiny(cls, **kwargs: Any) -> "NoeonDenseConfig":
        """A small CPU-friendly configuration used by the test suite."""
        defaults: Dict[str, Any] = dict(
            d_model=64,
            n_layers=2,
            n_heads=4,
            vocab_size=256,
            max_seq_len=64,
            ffn_hidden_size=128,
            init_seed=0,
        )
        defaults.update(kwargs)
        return cls(**defaults)


@dataclass
class NoeonMoEConfig(NoeonDenseConfig):
    """
    Phase 2 mixture-of-experts configuration.

    This is a real, buildable configuration that reuses OLMo-core's MoE blocks;
    Phase 1 only validates construction and parameter accounting. The routed
    forward pass requires OLMo-core's CUDA MoE kernels and is not exercised in
    Phase 1. It is not presented as a trained or benchmarked model.
    """

    num_experts: int = 4
    top_k: int = 2
    expert_hidden_size: Optional[int] = None
    shared_expert_hidden_size: Optional[int] = None
    dropless: bool = False
    capacity_factor: Optional[float] = None
    lb_loss_weight: float = 0.01
    z_loss_weight: Optional[float] = 0.001
    reordered_norm: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.num_experts <= 0:
            raise ValueError("num_experts must be positive")
        if not (0 < self.top_k <= self.num_experts):
            raise ValueError("top_k must be in [1, num_experts]")
        if self.expert_hidden_size is not None and self.expert_hidden_size <= 0:
            raise ValueError("expert_hidden_size must be positive when set")

    @property
    def resolved_expert_hidden_size(self) -> int:
        if self.expert_hidden_size is not None:
            return self.expert_hidden_size
        return default_ffn_hidden_size(self.d_model)

    def to_transformer_config(self) -> TransformerConfig:
        kwargs: Dict[str, Any] = dict(
            d_model=self.d_model,
            vocab_size=self.vocab_size,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            qk_norm=self.qk_norm,
            rope_theta=self.rope_theta,
            layer_norm_eps=self.layer_norm_eps,
            attn_backend=self.attn_backend,
            dtype=self.dtype,
            init_std=self.init_std,
            init_seed=self.init_seed,
            tie_word_embeddings=self.tie_word_embeddings,
            num_experts=self.num_experts,
            top_k=self.top_k,
            expert_hidden_size=self.resolved_expert_hidden_size,
            shared_expert_hidden_size=self.shared_expert_hidden_size,
            dropless=self.dropless,
            capacity_factor=self.capacity_factor,
            lb_loss_weight=self.lb_loss_weight,
            z_loss_weight=self.z_loss_weight,
            reordered_norm=self.reordered_norm,
        )
        if self.embedding_init_std is not None:
            kwargs["embedding_init_std"] = self.embedding_init_std
        return TransformerConfig.llama_like_moe(**kwargs)

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info.update(
            name=type(self).__name__,
            ffn_hidden_size=self.resolved_expert_hidden_size,
            num_experts=self.num_experts,
            top_k=self.top_k,
            expert_hidden_size=self.resolved_expert_hidden_size,
            shared_expert_hidden_size=self.shared_expert_hidden_size,
        )
        return info

    @classmethod
    def engineer_135m(cls, **kwargs: Any) -> "NoeonMoEConfig":
        raise TypeError(
            "NoeonMoEConfig does not have a 135M dense preset; "
            "use NoeonMoEConfig.active_135m() for the Phase 2 candidate."
        )

    @classmethod
    def active_135m(cls, **kwargs: Any) -> "NoeonMoEConfig":
        """The Phase 2 candidate: 8 experts, top-2, about 136M active parameters."""
        defaults: Dict[str, Any] = dict(
            num_experts=8, top_k=2, expert_hidden_size=1280
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def tiny_moe(cls, **kwargs: Any) -> "NoeonMoEConfig":
        """A small CPU-friendly MoE configuration used by the test suite."""
        defaults: Dict[str, Any] = dict(
            d_model=64,
            n_layers=2,
            n_heads=4,
            vocab_size=256,
            max_seq_len=64,
            num_experts=2,
            top_k=1,
            expert_hidden_size=128,
            init_seed=0,
        )
        defaults.update(kwargs)
        return cls(**defaults)


__all__ = [
    "NoeonDenseConfig",
    "NoeonMoEConfig",
    "DEFAULT_VOCAB_SIZE",
    "DEFAULT_MAX_SEQ_LEN",
    "default_ffn_hidden_size",
]

"""
Google Colab Tesla T4 (16 GB) pretraining recipe.

The memory figures produced here are *analytic estimates*, not measurements on
a T4. They are reported with their assumptions so that they cannot be mistaken
for a benchmark.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from olmo_core.config import Config, DType
from olmo_core.optim import AdamWConfig, CosWithWarmup
from olmo_core.train.train_module import (
    TransformerActivationCheckpointingConfig,
    TransformerActivationCheckpointingMode,
    TransformerTrainModuleConfig,
)

from noeon_core.nn import NoeonDenseConfig

GIB = 1024**3


@dataclass
class MemoryEstimate:
    """An analytic memory estimate with explicit assumptions."""

    params: int
    weights_gib: float
    gradients_gib: float
    optimizer_gib: float
    activations_gib: float
    logits_gib: float
    overhead_gib: float
    total_gib: float
    budget_gib: float
    headroom_gib: float
    fits: bool
    assumptions: tuple[str, ...]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "params": self.params,
            "weights_gib": round(self.weights_gib, 3),
            "gradients_gib": round(self.gradients_gib, 3),
            "optimizer_gib": round(self.optimizer_gib, 3),
            "activations_gib": round(self.activations_gib, 3),
            "logits_gib": round(self.logits_gib, 3),
            "overhead_gib": round(self.overhead_gib, 3),
            "total_gib": round(self.total_gib, 3),
            "budget_gib": self.budget_gib,
            "headroom_gib": round(self.headroom_gib, 3),
            "fits": self.fits,
            "assumptions": list(self.assumptions),
        }


@dataclass
class ColabT4Config(Config):
    """A single-GPU pretraining recipe sized for a Colab Tesla T4."""

    model: NoeonDenseConfig = field(default_factory=NoeonDenseConfig)
    seq_len: int = 1024
    micro_batch_size: int = 8
    grad_accum_steps: int = 4
    max_steps: int = 5000
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    precision: str = "fp16"
    activation_checkpointing: bool = True
    eval_interval: int = 250
    eval_batches: int = 20
    log_interval: int = 10
    num_workers: int = 2
    seed: int = 0
    t4_memory_gib: float = 15.0
    runtime_overhead_gib: float = 1.0
    fragmentation_factor: float = 1.15

    def __post_init__(self) -> None:
        if self.seq_len <= 0 or self.seq_len > self.model.max_seq_len:
            raise ValueError(
                f"seq_len must be in [1, {self.model.max_seq_len}], got {self.seq_len}"
            )
        if self.micro_batch_size <= 0 or self.grad_accum_steps <= 0:
            raise ValueError("micro_batch_size and grad_accum_steps must be positive")
        if self.precision not in {"fp16", "bf16", "fp32"}:
            raise ValueError("precision must be one of 'fp16', 'bf16', 'fp32'")
        if self.precision == "bf16":
            raise ValueError(
                "the Tesla T4 does not support native bfloat16; use 'fp16' on Colab T4"
            )
        if not (0.0 < self.min_lr_ratio <= 1.0):
            raise ValueError("min_lr_ratio must be in (0, 1]")
        if self.warmup_steps < 0 or self.max_steps <= 0:
            raise ValueError("warmup_steps must be >= 0 and max_steps must be positive")
        if self.eval_interval <= 0 or self.eval_batches <= 0:
            raise ValueError("eval_interval and eval_batches must be positive")
        if self.t4_memory_gib <= 0 or self.fragmentation_factor < 1.0:
            raise ValueError("t4_memory_gib must be positive and fragmentation_factor >= 1")

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.seq_len * self.grad_accum_steps

    @property
    def effective_batch_size(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps

    @property
    def min_lr(self) -> float:
        return self.lr * self.min_lr_ratio

    def steps_for_tokens(self, num_tokens: int) -> int:
        """Number of optimizer steps needed to cover ``num_tokens`` tokens once."""
        return max(1, math.ceil(num_tokens / self.tokens_per_step))

    def estimate_memory(self) -> MemoryEstimate:
        """Estimate peak GPU memory from the recipe and model shape."""
        params = self.model.num_params
        dtype_bytes = 2 if self.precision in {"fp16", "bf16"} else 4

        weights = params * 4  # fp32 master parameters
        gradients = params * 4
        optimizer = params * 8  # AdamW first and second moments

        layer_boundary = (
            self.model.n_layers
            * self.micro_batch_size
            * self.seq_len
            * self.model.d_model
            * dtype_bytes
        )
        if self.activation_checkpointing:
            internal = self.micro_batch_size * self.seq_len * self.model.d_model * dtype_bytes * 8
        else:
            internal = layer_boundary * 8
        activations = layer_boundary + internal
        logits = self.micro_batch_size * self.seq_len * self.model.vocab_size * dtype_bytes

        subtotal = weights + gradients + optimizer + activations + logits
        total_bytes = subtotal * self.fragmentation_factor + self.runtime_overhead_gib * GIB
        total_gib = total_bytes / GIB
        headroom = self.t4_memory_gib - total_gib
        assumptions = (
            "fp32 master weights and fp32 gradients (standard mixed precision)",
            "AdamW keeps two fp32 moments per parameter",
            "one layer-boundary activation per block",
            "activation checkpointing enabled"
            if self.activation_checkpointing
            else "activation checkpointing disabled",
            f"{dtype_bytes}-byte activation and logit storage",
            f"{self.fragmentation_factor:.2f}x allocator fragmentation factor",
            f"{self.runtime_overhead_gib:.2f} GiB CUDA context and workspace reserve",
        )
        return MemoryEstimate(
            params=params,
            weights_gib=weights / GIB,
            gradients_gib=gradients / GIB,
            optimizer_gib=optimizer / GIB,
            activations_gib=activations / GIB,
            logits_gib=logits / GIB,
            overhead_gib=self.runtime_overhead_gib,
            total_gib=total_gib,
            budget_gib=self.t4_memory_gib,
            headroom_gib=headroom,
            fits=headroom >= 0,
            assumptions=assumptions,
        )

    def to_olmo_train_module_config(self) -> TransformerTrainModuleConfig:
        """Build the equivalent OLMo-core train-module configuration."""
        return TransformerTrainModuleConfig(
            rank_microbatch_size=self.micro_batch_size,
            max_sequence_length=self.seq_len,
            optim=AdamWConfig(
                lr=self.lr,
                betas=(self.beta1, self.beta2),
                eps=self.eps,
                weight_decay=self.weight_decay,
            ),
            max_grad_norm=self.grad_clip,
            scheduler=CosWithWarmup(
                warmup=self.warmup_steps,
                alpha_f=self.min_lr_ratio,
                t_max=self.max_steps,
            ),
            ac_config=TransformerActivationCheckpointingConfig(
                mode=TransformerActivationCheckpointingMode.full
            )
            if self.activation_checkpointing
            else None,
            autocast_precision=DType.float16 if self.precision == "fp16" else None,
        )

    def report(self, *, train_tokens: Optional[int] = None) -> Dict[str, Any]:
        """A JSON-safe Colab compatibility report."""
        memory = self.estimate_memory()
        report: Dict[str, Any] = {
            "device": "NVIDIA Tesla T4 (16 GB)",
            "measured_on_t4": False,
            "model": self.model.describe(),
            "seq_len": self.seq_len,
            "micro_batch_size": self.micro_batch_size,
            "grad_accum_steps": self.grad_accum_steps,
            "effective_batch_size": self.effective_batch_size,
            "tokens_per_step": self.tokens_per_step,
            "max_steps": self.max_steps,
            "total_tokens": self.tokens_per_step * self.max_steps,
            "precision": self.precision,
            "activation_checkpointing": self.activation_checkpointing,
            "memory": memory.as_dict(),
        }
        if train_tokens is not None:
            report["steps_per_epoch"] = self.steps_for_tokens(train_tokens)
        return report


__all__ = ["ColabT4Config", "MemoryEstimate"]

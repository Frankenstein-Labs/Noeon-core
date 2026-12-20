"""
A small reference pretraining loop for NOEON Engineer.

The loop is intentionally explicit: fp16 autocast with a gradient scaler,
gradient accumulation, optional activation checkpointing, cosine learning-rate
decay, periodic validation and optional checkpointing. It is a reference recipe,
not a claim that a training run was executed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import torch

from noeon_core.data import NoeonTokenDataset
from noeon_core.nn import NoeonEngineer

from .colab import ColabT4Config
from .evaluation import EvalResult, evaluate_loss


@dataclass
class TrainState:
    step: int = 0
    tokens_seen: int = 0


@dataclass
class NoeonTrainer:
    """Reference single-device trainer for :class:`NoeonEngineer`."""

    model: NoeonEngineer
    config: ColabT4Config
    train_dataset: NoeonTokenDataset
    val_dataset: Optional[NoeonTokenDataset] = None
    device: Optional[Union[str, torch.device]] = None
    state: TrainState = field(default_factory=TrainState)
    history: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.device)
        self.model.to(self.device)
        self.use_amp = self.device.type == "cuda" and self.config.precision == "fp16"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.optimizer = self._build_optimizer()
        if self.config.activation_checkpointing:
            self.enable_activation_checkpointing()
        self._set_lr(self.state.step)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        decay: List[torch.nn.Parameter] = []
        no_decay: List[torch.nn.Parameter] = []
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter.ndim >= 2 and "embeddings" not in name:
                decay.append(parameter)
            else:
                no_decay.append(parameter)
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": self.config.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.config.lr,
            betas=(self.config.beta1, self.config.beta2),
            eps=self.config.eps,
        )

    def enable_activation_checkpointing(self) -> None:
        """Wrap every transformer block with non-reentrant activation checkpointing."""
        from torch.utils.checkpoint import checkpoint

        for block in self.model.transformer.blocks.values():
            if getattr(block, "_noeon_ac_wrapped", False):
                continue
            original_forward = block.forward

            def wrapped(*args: Any, __original: Callable = original_forward, **kwargs: Any) -> Any:
                return checkpoint(__original, *args, use_reentrant=False, **kwargs)

            block.forward = wrapped  # type: ignore[method-assign]
            block._noeon_ac_wrapped = True  # type: ignore[attr-defined]

    def lr_at(self, step: int) -> float:
        """Cosine learning rate with linear warmup."""
        max_lr = self.config.lr
        min_lr = self.config.min_lr
        warmup = self.config.warmup_steps
        if warmup > 0 and step < warmup:
            return max_lr * float(step + 1) / float(warmup)
        decay_steps = max(1, self.config.max_steps - warmup)
        progress = min(1.0, max(0.0, (step - warmup) / decay_steps))
        return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    def _set_lr(self, step: int) -> None:
        lr = self.lr_at(step)
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        """Run one micro-batch forward/backward pass."""
        self.model.train()
        with torch.amp.autocast(
            device_type="cuda", dtype=torch.float16, enabled=self.use_amp
        ):
            output = self.model(batch["input_ids"], labels=batch["labels"])
            loss = output.loss / self.config.grad_accum_steps
        self.scaler.scale(loss).backward()
        self.state.tokens_seen += int(batch["input_ids"].numel())
        return float(output.loss.detach())

    def optimizer_step(self) -> float:
        """Unscale, clip, step the optimizer and advance the scheduler."""
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad],
            self.config.grad_clip,
        )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.state.step += 1
        self._set_lr(self.state.step)
        return float(grad_norm)

    def evaluate(
        self,
        dataset: Optional[NoeonTokenDataset] = None,
        *,
        max_batches: Optional[int] = None,
    ) -> Optional[EvalResult]:
        dataset = dataset or self.val_dataset
        if dataset is None:
            return None
        return evaluate_loss(
            self.model,
            dataset,
            batch_size=self.config.micro_batch_size,
            max_batches=max_batches or self.config.eval_batches,
            device=self.device,
        )

    def fit(
        self,
        *,
        max_steps: Optional[int] = None,
        checkpoint_dir: Optional[Union[str, Path]] = None,
        checkpoint_interval: Optional[int] = None,
        on_log: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Run the reference pretraining loop.

        Checkpoints are written only when ``checkpoint_dir`` is provided. The
        Phase 1 delivery does not call this method with a real corpus.
        """
        max_steps = max_steps or self.config.max_steps
        if max_steps <= self.state.step:
            raise ValueError("max_steps must be greater than the current step")
        if checkpoint_dir is not None:
            Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

        self.optimizer.zero_grad(set_to_none=True)
        last_loss = float("nan")
        while self.state.step < max_steps:
            losses = []
            for _ in range(self.config.grad_accum_steps):
                batch = self.train_dataset.get_batch(
                    self.config.micro_batch_size, device=self.device
                )
                losses.append(self.train_step(batch))
            grad_norm = self.optimizer_step()
            last_loss = sum(losses) / len(losses)

            record: Dict[str, Any] = {
                "step": self.state.step,
                "loss": last_loss,
                "lr": self.lr_at(self.state.step),
                "grad_norm": grad_norm,
                "tokens_seen": self.state.tokens_seen,
            }
            if self.state.step % self.config.eval_interval == 0 and self.val_dataset is not None:
                result = self.evaluate()
                if result is not None:
                    record["eval"] = result.as_dict()
            self.history.append(record)
            if on_log is not None:
                on_log(record)

            if (
                checkpoint_dir is not None
                and checkpoint_interval
                and self.state.step % checkpoint_interval == 0
            ):
                self.save_checkpoint(Path(checkpoint_dir) / f"step-{self.state.step}.pt")
        return self.history

    def save_checkpoint(self, path: Union[str, Path]) -> Path:
        """Save an explicit user-requested checkpoint."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict(),
                "state": self.state,
                "config": self.config.as_dict(),
            },
            path,
        )
        return path

    def load_checkpoint(self, path: Union[str, Path]) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scaler.load_state_dict(payload["scaler"])
        self.state = payload["state"]
        self._set_lr(self.state.step)

    def assert_t4_fit(self) -> None:
        estimate = self.config.estimate_memory()
        if not estimate.fits:
            raise RuntimeError(
                f"estimated peak memory {estimate.total_gib:.2f} GiB exceeds "
                f"the {estimate.budget_gib:.2f} GiB T4 budget"
            )


__all__ = ["NoeonTrainer", "TrainState"]

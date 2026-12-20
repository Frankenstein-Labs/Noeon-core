"""
Evaluation procedures for NOEON Engineer.

The primary metric is token-level cross-entropy on a held-out split, reported
as loss, perplexity and bits per token. The causal sanity check is a mechanism
test, not a quality benchmark.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch

from noeon_core.data import NoeonTokenDataset


@dataclass
class EvalResult:
    loss: float
    perplexity: float
    bits_per_token: float
    batches: int
    tokens: int

    def as_dict(self) -> Dict[str, Any]:
        return {
            "loss": self.loss,
            "perplexity": self.perplexity,
            "bits_per_token": self.bits_per_token,
            "batches": self.batches,
            "tokens": self.tokens,
        }


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    dataset: NoeonTokenDataset,
    *,
    batch_size: int,
    max_batches: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> EvalResult:
    """Compute token-weighted cross-entropy over a validation dataset."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_tokens = 0
    batches = 0
    dataset.reset()
    for batch in dataset.iter_batches(batch_size, device=device, max_batches=max_batches):
        output = model(batch["input_ids"], labels=batch["labels"])
        num_tokens = batch["labels"].numel()
        total_loss += float(output.ce_loss.detach()) * num_tokens
        total_tokens += num_tokens
        batches += 1
    model.train(was_training)

    if total_tokens == 0:
        raise RuntimeError("evaluation produced no tokens")
    loss = total_loss / total_tokens
    return EvalResult(
        loss=loss,
        perplexity=math.exp(min(loss, 50.0)),
        bits_per_token=loss / math.log(2.0),
        batches=batches,
        tokens=total_tokens,
    )


@torch.no_grad()
def causal_sanity_check(
    model: torch.nn.Module,
    *,
    batch_size: int = 1,
    seq_len: int = 16,
    vocab_size: Optional[int] = None,
    seed: int = 0,
) -> Dict[str, float]:
    """
    Verify that changing the final token does not change earlier logits.

    Returns the maximum absolute difference at positions before the final token
    and the difference at the final position (which must be non-zero).
    """
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    vocab_size = vocab_size or int(getattr(model, "vocab_size"))
    input_ids = torch.randint(
        0, vocab_size, (batch_size, seq_len), generator=generator, device=device
    )
    modified = input_ids.clone()
    modified[:, -1] = (modified[:, -1] + 1) % vocab_size

    was_training = model.training
    model.eval()
    logits_a = model(input_ids)
    logits_b = model(modified)
    model.train(was_training)

    if isinstance(logits_a, dict):
        logits_a = logits_a["logits"]
        logits_b = logits_b["logits"]
    earlier_diff = (logits_a[:, :-1] - logits_b[:, :-1]).abs().max().item()
    final_diff = (logits_a[:, -1] - logits_b[:, -1]).abs().max().item()
    return {"earlier_max_abs_diff": earlier_diff, "final_max_abs_diff": final_diff}


__all__ = ["EvalResult", "evaluate_loss", "causal_sanity_check"]

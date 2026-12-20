"""
Memory-mapped token windows for NOEON pretraining.

Training batches use random windows. Validation batches use non-overlapping
windows so that repeated evaluation is deterministic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, Optional, Sequence, Union

import numpy as np
import torch


class NoeonTokenDataset:
    """A fixed-length causal-LM window dataset backed by a token array."""

    def __init__(
        self,
        tokens: Union[np.ndarray, Sequence[int]],
        seq_len: int,
        *,
        train: bool = True,
        seed: int = 0,
    ) -> None:
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        self.tokens = np.asarray(tokens)
        if self.tokens.ndim != 1:
            raise ValueError("tokens must be one-dimensional")
        if self.tokens.size < seq_len + 1:
            raise ValueError(
                f"need at least {seq_len + 1} tokens, got {self.tokens.size}"
            )
        self.seq_len = seq_len
        self.train = train
        self._rng = np.random.default_rng(seed)
        self._next_val_window = 0

    @classmethod
    def from_npy(
        cls,
        path: Union[str, Path],
        seq_len: int,
        *,
        train: bool = True,
        seed: int = 0,
        mmap: bool = True,
    ) -> "NoeonTokenDataset":
        """Load a ``.npy`` token array, optionally memory-mapped."""
        array = np.load(path, mmap_mode="r" if mmap else None)
        return cls(array, seq_len, train=train, seed=seed)

    @property
    def num_tokens(self) -> int:
        return int(self.tokens.size)

    @property
    def num_windows(self) -> int:
        return max(0, (self.num_tokens - 1) // self.seq_len)

    def __len__(self) -> int:
        return self.num_windows

    def _starts(self, batch_size: int) -> np.ndarray:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        max_start = self.num_tokens - self.seq_len - 1
        if max_start < 0:
            raise ValueError("not enough tokens for one window")
        if self.train:
            return self._rng.integers(0, max_start + 1, size=batch_size)
        starts = (self._next_val_window + np.arange(batch_size)) * self.seq_len
        self._next_val_window += batch_size
        return starts % (max_start + 1)

    def get_batch(self, batch_size: int, *, device: Union[str, torch.device] = "cpu") -> Dict[str, torch.Tensor]:
        """Return ``input_ids`` and next-token ``labels`` of shape ``(batch, seq_len)``."""
        starts = self._starts(batch_size)
        input_ids = np.stack([self.tokens[s : s + self.seq_len] for s in starts])
        labels = np.stack([self.tokens[s + 1 : s + self.seq_len + 1] for s in starts])
        return {
            "input_ids": torch.as_tensor(input_ids.astype(np.int64), device=device),
            "labels": torch.as_tensor(labels.astype(np.int64), device=device),
        }

    def iter_batches(
        self,
        batch_size: int,
        *,
        device: Union[str, torch.device] = "cpu",
        max_batches: Optional[int] = None,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        """Iterate over windows. For validation, starts from the first window."""
        if not self.train:
            self._next_val_window = 0
        produced = 0
        while max_batches is None or produced < max_batches:
            if self.num_windows == 0:
                return
            yield self.get_batch(batch_size, device=device)
            produced += 1
            if not self.train and produced >= self.num_windows // batch_size:
                return

    def reset(self) -> None:
        """Reset the validation cursor. Training sampling keeps its RNG state."""
        self._next_val_window = 0


__all__ = ["NoeonTokenDataset"]

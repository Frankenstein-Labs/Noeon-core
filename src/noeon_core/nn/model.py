"""
The NOEON Engineer causal language model.

All parameters are initialized randomly from the NOEON configuration. This
module contains no download path, no checkpoint URL and no reference to an
external model family. Loading a checkpoint is an explicit user action on the
returned ``nn.Module``.
"""

from __future__ import annotations

from typing import Any, Dict, NamedTuple, Optional

import torch
import torch.nn as nn

from .config import NoeonDenseConfig


class NoeonCausalLMOutput(NamedTuple):
    """Output of :meth:`NoeonEngineer.forward` when labels are provided."""

    logits: Optional[torch.Tensor]
    loss: torch.Tensor
    ce_loss: torch.Tensor
    z_loss: Optional[torch.Tensor]


class NoeonEngineer(nn.Module):
    """
    A randomly initialized NOEON causal language model.

    The transformer internals are the audited OLMo-core blocks; the NOEON layer
    is the configuration, the tokenizer binding and the causal-LM contract.
    """

    def __init__(
        self,
        config: NoeonDenseConfig,
        *,
        init_device: str = "cpu",
        tokenizer: Optional[Any] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.init_device = init_device
        self.transformer = config.to_transformer_config().build(init_device=init_device)
        if init_device != "meta":
            self.transformer.init_weights(device=torch.device(init_device))
        self._tokenizer = tokenizer

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            raise RuntimeError(
                "No tokenizer is attached. Build the model with "
                "`NoeonTokenizer.load()` and pass `tokenizer=...`, or call `attach_tokenizer()`."
            )
        return self._tokenizer

    def attach_tokenizer(self, tokenizer: Any) -> "NoeonEngineer":
        self._tokenizer = tokenizer
        return self

    @property
    def vocab_size(self) -> int:
        return self.config.vocab_size

    @property
    def num_params(self) -> int:
        return self.transformer.num_params

    @property
    def num_trainable_params(self) -> int:
        return self.transformer.num_trainable_params

    @property
    def num_non_embedding_params(self) -> int:
        return self.transformer.num_non_embedding_params

    def parameter_report(self) -> Dict[str, int]:
        """Parameter counts used by the Phase 1 validation report."""
        total = self.num_params
        non_embedding = self.num_non_embedding_params
        return {
            "total": total,
            "non_embedding": non_embedding,
            "embedding": total - non_embedding,
            "trainable": self.num_trainable_params,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        labels: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Any:
        """
        Run a causal forward pass.

        :param input_ids: Token ids of shape ``(batch, seq_len)``.
        :param labels: Next-token labels of the same shape. When omitted, the
            raw logits are returned. When provided, a
            :class:`NoeonCausalLMOutput` is returned.
        """
        output = self.transformer(input_ids, labels=labels, **kwargs)
        if labels is None:
            return output
        return NoeonCausalLMOutput(
            logits=output.logits,
            loss=output.loss,
            ce_loss=output.ce_loss,
            z_loss=output.z_loss,
        )

    def forward_text(
        self,
        text: str,
        *,
        add_bos: bool = True,
        add_eos: bool = False,
        labels: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Any:
        """Tokenize ``text`` with the attached tokenizer and run a forward pass."""
        ids = self.tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos)
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        return self(input_ids, labels=labels, **kwargs)

    @property
    def device(self) -> torch.device:
        return next(self.transformer.parameters()).device

    def reset_parameters(self, seed: Optional[int] = None) -> None:
        """
        Re-initialize every parameter from the NOEON initialization scheme.

        This is the only initialization path: it never loads external weights.
        """
        if seed is not None:
            self.transformer.init_seed = seed
            self.config.init_seed = seed
        self.transformer.init_weights(device=self.device)

    @classmethod
    def random_init(
        cls,
        config: Optional[NoeonDenseConfig] = None,
        *,
        init_device: str = "cpu",
        tokenizer: Optional[Any] = None,
    ) -> "NoeonEngineer":
        """Build a model with random weights (the default and only constructor)."""
        return cls(config or NoeonDenseConfig(), init_device=init_device, tokenizer=tokenizer)


__all__ = ["NoeonCausalLMOutput", "NoeonEngineer"]

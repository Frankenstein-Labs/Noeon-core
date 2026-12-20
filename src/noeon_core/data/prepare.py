"""
Turn a text corpus into memory-mappable token arrays.

The output is intentionally simple: two ``uint16`` ``.npy`` files plus a JSON
metadata sidecar. No dataset library and no network access are required.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from noeon_core.tokenizer import NoeonTokenizer

DOCUMENT_SEPARATOR = re.compile(r"\n\n===== FILE: .*? =====\n\n", re.DOTALL)


def _read_documents(corpus_path: Path) -> list[str]:
    text = corpus_path.read_text(encoding="utf-8")
    documents = [doc for doc in DOCUMENT_SEPARATOR.split(text) if doc.strip()]
    return documents or [text]


def _tokenize_documents(
    documents: list[str], tokenizer: NoeonTokenizer, *, batch_size: int = 32
) -> np.ndarray:
    pieces: list[np.ndarray] = []
    for start in range(0, len(documents), batch_size):
        batch = documents[start : start + batch_size]
        encoded = tokenizer.encode_batch(batch, add_bos=False, add_eos=True)
        for ids in encoded:
            pieces.append(np.asarray(ids, dtype=np.uint16))
    if not pieces:
        return np.empty(0, dtype=np.uint16)
    return np.concatenate(pieces)


def prepare_tokenized_data(
    corpus_path: Path,
    output_dir: Path,
    tokenizer: NoeonTokenizer,
    *,
    seq_len: int = 1024,
    val_fraction: float = 0.01,
    max_tokens: Optional[int] = None,
) -> Dict[str, object]:
    """Tokenize ``corpus_path`` and write ``train.npy`` / ``val.npy``."""
    if tokenizer.vocab_size > 65535:
        raise ValueError("uint16 storage requires a vocabulary smaller than 65536")
    if not (0.0 < val_fraction < 1.0):
        raise ValueError("val_fraction must be in (0, 1)")

    documents = _read_documents(corpus_path)
    tokens = _tokenize_documents(documents, tokenizer)
    if max_tokens is not None:
        tokens = tokens[:max_tokens]
    if tokens.size < seq_len + 2:
        raise ValueError(f"corpus produced only {tokens.size} tokens; need more than {seq_len}")

    split = int(tokens.size * (1.0 - val_fraction))
    split = max(seq_len + 1, split - (split % seq_len))
    if tokens.size - split < seq_len + 1:
        split = max(seq_len + 1, tokens.size - (seq_len + 1))
    train_tokens = tokens[:split]
    val_tokens = tokens[split:]
    if val_tokens.size < seq_len + 1:
        raise ValueError(
            f"not enough tokens for a held-out validation window: {val_tokens.size} < {seq_len + 1}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.npy"
    val_path = output_dir / "val.npy"
    np.save(train_path, train_tokens)
    np.save(val_path, val_tokens)

    metadata: Dict[str, object] = {
        "corpus_path": str(corpus_path),
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
        "seq_len": seq_len,
        "val_fraction": val_fraction,
        "dtype": "uint16",
        "train_tokens": int(train_tokens.size),
        "val_tokens": int(val_tokens.size),
        "total_tokens": int(tokens.size),
        "documents": len(documents),
        "tokenizer": tokenizer.metadata,
    }
    (output_dir / "meta.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


__all__ = ["prepare_tokenized_data", "DOCUMENT_SEPARATOR"]

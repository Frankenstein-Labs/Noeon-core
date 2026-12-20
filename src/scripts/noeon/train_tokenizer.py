#!/usr/bin/env python3
"""
Train the NOEON byte-level BPE tokenizer from scratch.

No vocabulary, merge table or tokenizer file is downloaded. The only inputs are
the deterministic repository corpus and the special-token list below.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import tokenizers
from typing import Iterable

from build_corpus import REPO_ROOT, build_corpus, corpus_sha256

sys.path.insert(0, str(REPO_ROOT / "src"))

from noeon_core.tokenizer import (  # noqa: E402
    DEFAULT_SPECIAL_TOKENS,
    DEFAULT_VOCAB_SIZE,
    NoeonTokenizer,
)

DEFAULT_OUTPUT = REPO_ROOT / "src" / "noeon_core" / "tokenizer" / "artifacts" / "noeon_bpe_8192.json"


def train_tokenizer(
    corpus_path: Path,
    output_path: Path,
    *,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    min_frequency: int = 2,
) -> dict:
    if not corpus_path.is_file():
        raise FileNotFoundError(f"corpus not found: {corpus_path}")

    tokenizer = NoeonTokenizer.train(
        corpus_path, vocab_size=vocab_size, min_frequency=min_frequency
    )
    tokenizer.save(output_path)

    corpus_text = corpus_path.read_text(encoding="utf-8")
    try:
        corpus_display = str(corpus_path.relative_to(REPO_ROOT))
    except ValueError:
        corpus_display = str(corpus_path)
    metadata = {
        "name": "noeon-engineer-bpe",
        "format": "tokenizers.BPE/ByteLevel",
        "version": "0.1.0",
        "tokenizers_version": tokenizers.__version__,
        "vocab_size": tokenizer.vocab_size,
        "min_frequency": min_frequency,
        "special_tokens": list(DEFAULT_SPECIAL_TOKENS),
        "special_token_ids": {
            token: tokenizer.backend.token_to_id(token) for token in DEFAULT_SPECIAL_TOKENS
        },
        "corpus_path": corpus_display,
        "corpus_bytes": len(corpus_text.encode("utf-8")),
        "corpus_sha256": corpus_sha256(corpus_text),
        "trained_from_scratch": True,
        "downloaded_weights": False,
    }
    metadata_path = output_path.with_suffix(".meta.json")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def _main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=REPO_ROOT / "data" / "corpus" / "noeon_corpus.txt")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument(
        "--rebuild-corpus",
        action="store_true",
        help="Rebuild the corpus from the repository before training.",
    )
    args = parser.parse_args(argv)

    corpus = args.corpus
    if args.rebuild_corpus or not corpus.is_file():
        corpus, num_bytes, digest = build_corpus(corpus)
        print(f"built corpus {corpus} ({num_bytes:,d} bytes, sha256 {digest})")

    metadata = train_tokenizer(
        corpus,
        args.output,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

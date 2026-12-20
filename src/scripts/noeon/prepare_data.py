#!/usr/bin/env python3
"""
Prepare NOEON pretraining data: corpus -> train.npy / val.npy.

Example:
    python src/scripts/noeon/prepare_data.py \
        --corpus data/corpus/noeon_corpus.txt \
        --output data/processed/engineer
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from noeon_core.data import prepare_tokenized_data  # noqa: E402
from noeon_core.tokenizer import NoeonTokenizer  # noqa: E402


def _main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=REPO_ROOT / "data" / "corpus" / "noeon_corpus.txt")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "processed" / "engineer")
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--val-fraction", type=float, default=0.01)
    parser.add_argument("--max-tokens", type=int, default=None)
    args = parser.parse_args(argv)

    if not args.corpus.is_file():
        raise SystemExit(
            f"corpus not found: {args.corpus}\n"
            "Run `python src/scripts/noeon/train_tokenizer.py --rebuild-corpus` first."
        )
    tokenizer = NoeonTokenizer.load(args.tokenizer)
    metadata = prepare_tokenized_data(
        args.corpus,
        args.output,
        tokenizer,
        seq_len=args.seq_len,
        val_fraction=args.val_fraction,
        max_tokens=args.max_tokens,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

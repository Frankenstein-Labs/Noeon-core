#!/usr/bin/env python3
"""
Evaluate a NOEON Engineer checkpoint, or the random-init baseline.

A random-init run is reported explicitly as a random-init baseline. It is not a
trained model and its perplexity is not a quality result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch  # noqa: E402

from noeon_core.data import NoeonTokenDataset  # noqa: E402
from noeon_core.nn import NoeonDenseConfig  # noqa: E402
from noeon_core.tokenizer import NoeonTokenizer  # noqa: E402
from noeon_core.train import causal_sanity_check, evaluate_loss  # noqa: E402


def _main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "processed" / "engineer")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=20)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    tokenizer = NoeonTokenizer.load(args.tokenizer)
    model_config = NoeonDenseConfig()
    tokenizer.assert_vocab_size(model_config.vocab_size)
    model = model_config.build(tokenizer=tokenizer)
    trained = False
    if args.checkpoint is not None:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state = payload.get("model", payload)
        model.load_state_dict(state)
        trained = True
    model.to(device)

    val_path = args.data_dir / "val.npy"
    if not val_path.is_file():
        raise SystemExit(f"validation data not found: {val_path}")
    dataset = NoeonTokenDataset.from_npy(val_path, args.seq_len, train=False)
    result = evaluate_loss(
        model,
        dataset,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        device=device,
    )
    sanity = causal_sanity_check(model, batch_size=1, seq_len=min(32, args.seq_len))
    report = {
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "trained": trained,
        "note": "checkpoint evaluation" if trained else "random-init baseline, not a trained model",
        "device": str(device),
        "metrics": result.as_dict(),
        "causal_sanity": sanity,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

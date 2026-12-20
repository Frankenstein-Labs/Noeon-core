#!/usr/bin/env python3
"""
Prepare or launch NOEON Engineer pretraining on a Colab T4.

By default this script is a dry run: it builds the model and datasets, prints
the parameter and memory report, and exits. Real training requires ``--execute``
and a CUDA device. Phase 1 of the repository did not run this command.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from noeon_core.data import NoeonTokenDataset  # noqa: E402
from noeon_core.nn import NoeonDenseConfig  # noqa: E402
from noeon_core.tokenizer import NoeonTokenizer  # noqa: E402
from noeon_core.train import ColabT4Config, NoeonTrainer  # noqa: E402


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "processed" / "engineer")
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--execute", action="store_true", help="Run real training (requires CUDA).")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--one-epoch", action="store_true", help="Train for one pass over the training tokens.")
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    _seed_everything(args.seed)
    tokenizer = NoeonTokenizer.load(args.tokenizer)
    model_config = NoeonDenseConfig()
    tokenizer.assert_vocab_size(model_config.vocab_size)
    model = model_config.build(tokenizer=tokenizer)

    train_path = args.data_dir / "train.npy"
    val_path = args.data_dir / "val.npy"
    if not train_path.is_file():
        raise SystemExit(
            f"training data not found: {train_path}\n"
            "Run `python src/scripts/noeon/train_tokenizer.py --rebuild-corpus` "
            "and `python src/scripts/noeon/prepare_data.py` first."
        )

    config = ColabT4Config(model=model_config, seed=args.seed)
    train_dataset = NoeonTokenDataset.from_npy(train_path, config.seq_len, train=True, seed=args.seed)
    val_dataset = NoeonTokenDataset.from_npy(val_path, config.seq_len, train=False)

    if args.one_epoch:
        config.max_steps = config.steps_for_tokens(train_dataset.num_tokens)
    if args.max_steps is not None:
        config.max_steps = args.max_steps
    if args.warmup_steps is not None:
        config.warmup_steps = args.warmup_steps
    elif args.one_epoch:
        config.warmup_steps = max(1, config.max_steps // 10)
    if args.eval_interval is not None:
        config.eval_interval = args.eval_interval
    elif args.one_epoch:
        config.eval_interval = max(1, config.max_steps // 10)
    if args.eval_batches is not None:
        config.eval_batches = args.eval_batches

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    if args.execute and device.type != "cuda":
        raise SystemExit(
            "Refusing to execute: the Colab T4 recipe requires CUDA. "
            "Use --execute only inside a GPU runtime."
        )

    trainer = NoeonTrainer(model, config, train_dataset, val_dataset, device=device)
    trainer.assert_t4_fit()

    report = config.report(train_tokens=train_dataset.num_tokens)
    report["parameter_report"] = model.parameter_report()
    report["data"] = {
        "train_tokens": train_dataset.num_tokens,
        "val_tokens": val_dataset.num_tokens,
        "train_windows": train_dataset.num_windows,
        "val_windows": val_dataset.num_windows,
    }
    report["device"] = str(device)
    report["execute_requested"] = bool(args.execute)
    report["executed"] = False
    print(json.dumps(report, indent=2, sort_keys=True))

    if args.execute:
        history = trainer.fit(
            max_steps=config.max_steps,
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_interval=args.checkpoint_interval,
        )
        final_eval = trainer.evaluate(max_batches=config.eval_batches)
        if args.checkpoint_dir is not None:
            trainer.save_checkpoint(args.checkpoint_dir / "final.pt")
        print(
            json.dumps(
                {
                    "executed": True,
                    "steps": len(history),
                    "last": history[-1],
                    "final_eval": final_eval.as_dict() if final_eval else None,
                },
                indent=2,
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

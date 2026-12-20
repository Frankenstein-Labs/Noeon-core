#!/usr/bin/env python3
"""
Print the NOEON Engineer Colab T4 compatibility report.

All memory numbers are analytic estimates with explicit assumptions. They are
not measurements from a T4.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from noeon_core.registry import component_table  # noqa: E402
from noeon_core.train import ColabT4Config  # noqa: E402


def _main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-tokens", type=int, default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--components", action="store_true")
    args = parser.parse_args(argv)

    config = ColabT4Config()
    report = config.report(train_tokens=args.train_tokens)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        model = report["model"]
        memory = report["memory"]
        print("NOEON Engineer — Colab Tesla T4 compatibility report")
        print("=" * 58)
        def row(label: str, value: object) -> None:
            print(f"{label:<26}{value}")

        row("parameters", f"{model['num_params']:,d}")
        row("non-embedding parameters", f"{model['num_non_embedding_params']:,d}")
        row("context window", f"{report['seq_len']} tokens")
        row("micro-batch", report["micro_batch_size"])
        row("gradient accumulation", report["grad_accum_steps"])
        row("tokens per step", f"{report['tokens_per_step']:,d}")
        row("precision", report["precision"])
        row("activation checkpointing", report["activation_checkpointing"])
        print("-" * 58)
        row("weights", f"{memory['weights_gib']:.2f} GiB")
        row("gradients", f"{memory['gradients_gib']:.2f} GiB")
        row("AdamW states", f"{memory['optimizer_gib']:.2f} GiB")
        row("activations (estimate)", f"{memory['activations_gib']:.2f} GiB")
        row("logits (estimate)", f"{memory['logits_gib']:.2f} GiB")
        row("runtime reserve", f"{memory['overhead_gib']:.2f} GiB")
        row("estimated peak", f"{memory['total_gib']:.2f} GiB / {memory['budget_gib']:.2f} GiB")
        row("headroom", f"{memory['headroom_gib']:.2f} GiB")
        row("fits T4 budget", memory["fits"])
        row("measured on a T4", "False (analytic estimate)")
        if "steps_per_epoch" in report:
            row("steps per epoch", f"{report['steps_per_epoch']:,d}")
        print("\nAssumptions:")
        for assumption in memory["assumptions"]:
            print(f"- {assumption}")
    if args.components:
        print("\nComponent provenance:\n")
        print(component_table())
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

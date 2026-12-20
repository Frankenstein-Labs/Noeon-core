#!/usr/bin/env python3
"""
Build a deterministic text corpus from the repository.

The corpus is used only to train the NOEON tokenizer from scratch. It is not a
pretraining dataset and it contains no downloaded material.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Iterable, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]

TEXT_EXTENSIONS = {
    ".py",
    ".md",
    ".rst",
    ".toml",
    ".yaml",
    ".yml",
    ".txt",
    ".cfg",
    ".sh",
    ".json",
    ".in",
}

INCLUDE_DIRS = (
    "src/olmo_core",
    "src/noeon_core",
    "src/examples",
    "src/scripts",
    "src/test",
    "docs/source",
    "docs/noeon",
)

INCLUDE_FILES = (
    "README.md",
    "AGENTS.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "pyproject.toml",
    "MANIFEST.in",
    "Makefile",
    "data/noeon_seed_corpus.txt",
)

EXCLUDED_PARTS = {
    ".git",
    ".openhands",
    "fixtures",
    "artifacts",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
    ".pytest_cache",
}

MAX_FILE_BYTES = 2_000_000
MAX_TOTAL_BYTES = 16_000_000


def _is_excluded(path: Path) -> bool:
    return any(part in EXCLUDED_PARTS for part in path.parts)


def collect_text_files(root: Path = REPO_ROOT) -> List[Path]:
    """Return the sorted list of text files that make up the corpus."""
    files: List[Path] = []
    for relative in INCLUDE_FILES:
        path = root / relative
        if path.is_file() and not _is_excluded(path):
            files.append(path)
    for relative in INCLUDE_DIRS:
        directory = root / relative
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            if (
                path.is_file()
                and path.suffix.lower() in TEXT_EXTENSIONS
                and not _is_excluded(path)
                and path.stat().st_size <= MAX_FILE_BYTES
            ):
                files.append(path)
    return sorted(set(files), key=lambda p: p.relative_to(root).as_posix())


def build_corpus_text(files: Sequence[Path], root: Path = REPO_ROOT) -> str:
    """Concatenate files with stable separators, bounded by ``MAX_TOTAL_BYTES``."""
    chunks: List[str] = []
    total = 0
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        header = f"\n\n===== FILE: {path.relative_to(root).as_posix()} =====\n\n"
        chunk = header + text
        if total + len(chunk.encode("utf-8")) > MAX_TOTAL_BYTES:
            break
        chunks.append(chunk)
        total += len(chunk.encode("utf-8"))
    return "".join(chunks)


def corpus_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_corpus(
    output: Path = REPO_ROOT / "data" / "corpus" / "noeon_corpus.txt",
    root: Path = REPO_ROOT,
) -> tuple[Path, int, str]:
    files = collect_text_files(root)
    text = build_corpus_text(files, root)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    return output, len(text.encode("utf-8")), corpus_sha256(text)


def _main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data" / "corpus" / "noeon_corpus.txt",
    )
    args = parser.parse_args(argv)
    path, num_bytes, digest = build_corpus(args.output)
    print(f"wrote {path} ({num_bytes:,d} bytes)")
    print(f"sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

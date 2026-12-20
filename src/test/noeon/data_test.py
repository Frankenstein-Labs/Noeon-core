import json

import numpy as np
import pytest

from noeon_core.data import NoeonTokenDataset, prepare_tokenized_data
from noeon_core.tokenizer import NoeonTokenizer


def _tokens(n: int = 4096) -> np.ndarray:
    return np.arange(n, dtype=np.uint16) % 512


def test_batch_shapes_and_label_shift():
    dataset = NoeonTokenDataset(_tokens(), seq_len=64, train=True, seed=0)
    batch = dataset.get_batch(3)
    assert batch["input_ids"].shape == (3, 64)
    assert batch["labels"].shape == (3, 64)
    assert batch["input_ids"].dtype == batch["labels"].dtype
    assert torch_equal(batch["labels"][:, :-1], batch["input_ids"][:, 1:])


def torch_equal(a, b) -> bool:
    import torch

    return bool(torch.equal(a, b))


def test_training_batches_are_seeded_and_vary():
    first = NoeonTokenDataset(_tokens(), 64, train=True, seed=3).get_batch(2)
    second = NoeonTokenDataset(_tokens(), 64, train=True, seed=3).get_batch(2)
    other = NoeonTokenDataset(_tokens(), 64, train=True, seed=4).get_batch(2)
    assert torch_equal(first["input_ids"], second["input_ids"])
    assert not torch_equal(first["input_ids"], other["input_ids"])


def test_validation_iteration_is_deterministic():
    dataset = NoeonTokenDataset(_tokens(), 64, train=False)
    first = [b["input_ids"].clone() for b in dataset.iter_batches(2, max_batches=2)]
    second = [b["input_ids"].clone() for b in dataset.iter_batches(2, max_batches=2)]
    assert len(first) == len(second) == 2
    assert all(torch_equal(a, b) for a, b in zip(first, second))


def test_dataset_rejects_short_token_streams():
    with pytest.raises(ValueError, match="at least"):
        NoeonTokenDataset([1, 2, 3], seq_len=8)


def test_prepare_tokenized_data(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "\n\n===== FILE: a.py =====\n\n" + "alpha beta gamma delta\n" * 200
        + "\n\n===== FILE: b.md =====\n\n" + "epsilon zeta eta theta\n" * 200,
        encoding="utf-8",
    )
    tokenizer = NoeonTokenizer.train([corpus.read_text(encoding="utf-8")], vocab_size=300, min_frequency=1)
    output = tmp_path / "processed"
    metadata = prepare_tokenized_data(
        corpus, output, tokenizer, seq_len=32, val_fraction=0.1
    )
    assert (output / "train.npy").is_file()
    assert (output / "val.npy").is_file()
    assert metadata["dtype"] == "uint16"
    assert metadata["train_tokens"] > 0
    assert metadata["val_tokens"] > 0
    assert metadata["total_tokens"] == metadata["train_tokens"] + metadata["val_tokens"]

    loaded = np.load(output / "train.npy")
    assert loaded.dtype == np.uint16
    assert loaded.size == metadata["train_tokens"]

    dataset = NoeonTokenDataset.from_npy(output / "train.npy", 32, train=True)
    batch = dataset.get_batch(1)
    assert batch["input_ids"].shape == (1, 32)


def test_prepare_metadata_is_json(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello world\n" * 1000, encoding="utf-8")
    tokenizer = NoeonTokenizer.train(["hello world\n" * 1000], vocab_size=300, min_frequency=1)
    metadata = prepare_tokenized_data(corpus, tmp_path / "out", tokenizer, seq_len=16)
    json.dumps(metadata)
    assert json.loads((tmp_path / "out" / "meta.json").read_text())["seq_len"] == 16

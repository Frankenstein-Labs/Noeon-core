import json

import pytest

from noeon_core.tokenizer import NoeonTokenizer


@pytest.fixture(scope="module")
def tokenizer() -> NoeonTokenizer:
    return NoeonTokenizer.load()


def test_vocab_and_special_tokens(tokenizer: NoeonTokenizer):
    assert tokenizer.vocab_size == 8192
    assert tokenizer.pad_id == 0
    assert tokenizer.bos_id == 1
    assert tokenizer.eos_id == 2
    assert tokenizer.unk_id == 3
    assert tokenizer.special_ids == {0, 1, 2, 3}


@pytest.mark.parametrize(
    "text",
    [
        "hello world",
        "Le transformeur apprend à prédire le jeton suivant.",
        "Éléphant naïve façade — 42 ± 3 ≈ 45",
        "中文 日本語 한국어 🙂",
        "def f(x):\n    return x ** 2\n",
        "λ(t) = λ_min + 0.5 * (λ_max - λ_min) * (1 + cos(π t / T))",
    ],
)
def test_round_trip(tokenizer: NoeonTokenizer, text: str):
    ids = tokenizer.encode(text)
    assert ids
    assert tokenizer.decode(ids) == text


def test_byte_fallback_for_unseen_characters(tokenizer: NoeonTokenizer):
    text = "unseen glyph: \U0001f9ea \u2603 \u20ac"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_bos_eos_are_added_on_request(tokenizer: NoeonTokenizer):
    ids = tokenizer.encode("hello", add_bos=True, add_eos=True)
    assert ids[0] == tokenizer.bos_id
    assert ids[-1] == tokenizer.eos_id
    assert tokenizer.decode(ids) == "hello"


def test_batch_matches_single(tokenizer: NoeonTokenizer):
    texts = ["first document", "second document", "troisième document"]
    batched = tokenizer.encode_batch(texts)
    assert batched == [tokenizer.encode(text) for text in texts]


def test_metadata_states_scratch_training(tokenizer: NoeonTokenizer):
    metadata = tokenizer.metadata
    assert metadata["trained_from_scratch"] is True
    assert metadata["downloaded_weights"] is False
    assert metadata["vocab_size"] == 8192
    json.dumps(metadata)


def test_vocab_size_guard(tokenizer: NoeonTokenizer):
    tokenizer.assert_vocab_size(8192)
    with pytest.raises(ValueError, match="model expects"):
        tokenizer.assert_vocab_size(4096)


def test_training_is_deterministic(tmp_path):
    corpus = ["alpha beta gamma\n", "delta epsilon zeta\n"] * 50
    first = NoeonTokenizer.train(corpus, vocab_size=300, min_frequency=1)
    second = NoeonTokenizer.train(corpus, vocab_size=300, min_frequency=1)
    assert 260 <= first.vocab_size <= 300
    assert first.backend.get_vocab() == second.backend.get_vocab()
    path = tmp_path / "tiny.json"
    first.save(path)
    reloaded = NoeonTokenizer.load(path)
    assert reloaded.decode(reloaded.encode("alpha beta")) == "alpha beta"

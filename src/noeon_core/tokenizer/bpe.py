"""
NOEON byte-level BPE tokenizer.

The tokenizer is trained from scratch on the NOEON repository corpus. It uses
the byte-level alphabet as a fallback, so every UTF-8 string round-trips even
when it contains characters that never appeared during training.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<bos>", "<eos>", "<unk>")
DEFAULT_VOCAB_SIZE = 8192
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_TOKENIZER_PATH = ARTIFACTS_DIR / "noeon_bpe_8192.json"

CorpusInput = Union[str, Path, Iterable[str]]


class NoeonTokenizer:
    """A thin, explicit wrapper around a byte-level BPE ``tokenizers`` model."""

    def __init__(self, backend: Tokenizer, metadata: Optional[dict] = None) -> None:
        self._backend = backend
        self.metadata = metadata or {}

    @property
    def backend(self) -> Tokenizer:
        return self._backend

    @property
    def vocab_size(self) -> int:
        return self._backend.get_vocab_size()

    @property
    def pad_id(self) -> int:
        return self._require_special("<pad>")

    @property
    def bos_id(self) -> int:
        return self._require_special("<bos>")

    @property
    def eos_id(self) -> int:
        return self._require_special("<eos>")

    @property
    def unk_id(self) -> int:
        return self._require_special("<unk>")

    @property
    def special_ids(self) -> set[int]:
        ids = set()
        for token in DEFAULT_SPECIAL_TOKENS:
            token_id = self._backend.token_to_id(token)
            if token_id is not None:
                ids.add(token_id)
        return ids

    def _require_special(self, token: str) -> int:
        token_id = self._backend.token_to_id(token)
        if token_id is None:
            raise KeyError(f"special token {token!r} is missing from the tokenizer")
        return token_id

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Encode one string into token ids."""
        ids = list(self._backend.encode(text, add_special_tokens=False).ids)
        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[List[int]]:
        """Encode several strings, preserving order."""
        encoded = self._backend.encode_batch(list(texts), add_special_tokens=False)
        out: List[List[int]] = []
        for encoding in encoded:
            ids = list(encoding.ids)
            if add_bos:
                ids.insert(0, self.bos_id)
            if add_eos:
                ids.append(self.eos_id)
            out.append(ids)
        return out

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        """Decode token ids back to text."""
        if skip_special_tokens:
            special = self.special_ids
            ids = [int(i) for i in ids if int(i) not in special]
        else:
            ids = [int(i) for i in ids]
        return self._backend.decode(ids)

    def tokenize(self, text: str) -> List[str]:
        """Return the BPE pieces for inspection and tests."""
        return list(self._backend.encode(text, add_special_tokens=False).tokens)

    def assert_vocab_size(self, expected: int) -> None:
        if self.vocab_size != expected:
            raise ValueError(
                f"tokenizer vocabulary is {self.vocab_size}, but the model expects {expected}"
            )

    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._backend.save(str(path))
        return path

    @classmethod
    def load(cls, path: Optional[Union[str, Path]] = None) -> "NoeonTokenizer":
        """Load the packaged NOEON tokenizer (or an explicit path)."""
        tokenizer_path = Path(path) if path is not None else DEFAULT_TOKENIZER_PATH
        if not tokenizer_path.is_file():
            raise FileNotFoundError(
                f"tokenizer not found: {tokenizer_path}. "
                "Run `python src/scripts/noeon/train_tokenizer.py --rebuild-corpus`."
            )
        backend = Tokenizer.from_file(str(tokenizer_path))
        metadata_path = tokenizer_path.with_suffix(".meta.json")
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.is_file()
            else {}
        )
        return cls(backend, metadata=metadata)

    @classmethod
    def train(
        cls,
        corpus: CorpusInput,
        *,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        min_frequency: int = 2,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> "NoeonTokenizer":
        """
        Train a byte-level BPE tokenizer from scratch.

        ``corpus`` may be a path to a UTF-8 text file or an iterable of strings.
        """
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(special_tokens),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        if isinstance(corpus, (str, Path)):
            tokenizer.train([str(corpus)], trainer)
        else:
            tokenizer.train_from_iterator(corpus, trainer)
        return cls(tokenizer)


__all__ = [
    "NoeonTokenizer",
    "DEFAULT_SPECIAL_TOKENS",
    "DEFAULT_TOKENIZER_PATH",
    "DEFAULT_VOCAB_SIZE",
]

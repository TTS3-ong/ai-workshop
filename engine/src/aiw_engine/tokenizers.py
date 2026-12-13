"""Tokenizers turn text into numbers (token ids) and back.

Two kinds, so you can compare them:
  * CharTokenizer: one token per character. Simple and easy to understand.
  * BPETokenizer: learns frequent chunks ("the", "ing", " question") from your
    text, so the same text needs far fewer tokens. This is what real LLMs use.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from tokenizers import Tokenizer as HFTokenizer
from tokenizers import decoders, models, pre_tokenizers, trainers

UNKNOWN = "�"  # shown for characters the tokenizer never saw


class Tokenizer(Protocol):
    kind: str

    @property
    def vocab_size(self) -> int: ...
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...
    def tokens(self, text: str) -> list[str]: ...
    def save(self, path: Path) -> None: ...


class CharTokenizer:
    kind = "char"

    def __init__(self, chars: list[str]):
        # id 0 is reserved for "unknown character"
        self.itos = [UNKNOWN] + [c for c in chars if c != UNKNOWN]
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def train(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(c, 0) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] if 0 <= i < len(self.itos) else UNKNOWN for i in ids)

    def tokens(self, text: str) -> list[str]:
        return list(text)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"kind": self.kind, "chars": self.itos[1:]}), encoding="utf-8")


class BPETokenizer:
    kind = "bpe"

    def __init__(self, hf: HFTokenizer):
        self.hf = hf

    @classmethod
    def train(cls, text: str, vocab_size: int) -> "BPETokenizer":
        hf = HFTokenizer(models.BPE())
        # Byte-level: any text (emoji, other languages) can always be encoded.
        hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        hf.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        hf.train_from_iterator(_chunks(text), trainer=trainer)
        return cls(hf)

    @property
    def vocab_size(self) -> int:
        return self.hf.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self.hf.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self.hf.decode(list(ids))

    def tokens(self, text: str) -> list[str]:
        return [self.hf.decode([i]) for i in self.encode(text)]

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"kind": self.kind, "tokenizer": self.hf.to_str()}), encoding="utf-8")


def _chunks(text: str, size: int = 1 << 16):
    for i in range(0, len(text), size):
        yield text[i : i + size]


def load_tokenizer(path: Path) -> Tokenizer:
    return tokenizer_from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def tokenizer_from_json(data: dict) -> Tokenizer:
    """A tokenizer from what save() wrote."""
    if data["kind"] == "char":
        return CharTokenizer(data["chars"])
    if data["kind"] == "bpe":
        return BPETokenizer(HFTokenizer.from_str(data["tokenizer"]))
    raise ValueError(f"Unknown tokenizer kind: {data['kind']!r}")

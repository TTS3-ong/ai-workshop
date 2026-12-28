"""Training data: load text, turn it into token ids, and cut it into batches."""

from __future__ import annotations

import re
import sys
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .arithmetic import ARITHMETIC_BYTES, ARITHMETIC_DATASETS, ARITHMETIC_NAMES, dataset_text
from .tokenizers import Tokenizer

ASSETS = Path(__file__).parent / "assets"

BUILTIN_DATASETS: dict[str, Path] = {
    "shakespeare": ASSETS / "tinyshakespeare.txt",
    # Books whose copyright has ended, from Project Gutenberg (by way of the NLTK book collection).
    "alice": ASSETS / "alice.txt",
    "parents-assistant": ASSETS / "parents-assistant.txt",
    "father-brown": ASSETS / "father-brown.txt",
    "austen": ASSETS / "austen.txt",
    "moby-dick": ASSETS / "moby-dick.txt",
    "leaves-of-grass": ASSETS / "leaves-of-grass.txt",
}
DATASET_NAMES = {
    "shakespeare": "Tiny Shakespeare",
    "alice": "Alice in Wonderland",
    "parents-assistant": "Children's stories (Edgeworth)",
    "father-brown": "Father Brown detective stories",
    "austen": "Three novels by Jane Austen",
    "moby-dick": "Moby-Dick",
    "leaves-of-grass": "Leaves of Grass (poems)",
}


class DataError(Exception):
    """A problem with the user's data. The message is shown to the user."""


def _read_txt(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise DataError(
            f"'{path.name}' is not valid UTF-8 text. Save it as UTF-8 (plain text) and try again."
        ) from None


def load_text(source: str) -> str:
    """Load a built-in dataset by key, a .txt file, or a folder of .txt files."""
    if source in BUILTIN_DATASETS:
        return _read_txt(BUILTIN_DATASETS[source])
    if source in ARITHMETIC_DATASETS:
        return dataset_text(ARITHMETIC_DATASETS[source])

    path = Path(source).expanduser()
    if not path.exists():
        raise DataError(f"Data source not found: {source}")

    if path.is_dir():
        files = sorted(p for p in path.rglob("*.txt") if p.is_file())
        if not files:
            raise DataError(f"The folder '{path}' contains no .txt files.")
        text = "\n".join(_read_txt(p) for p in files)
    else:
        text = _read_txt(path)

    if not text.strip():
        raise DataError(f"'{path.name}' is empty. Add some text to it first.")
    return text


def list_datasets(data_dir: Path) -> list[dict]:
    """Built-in datasets, then the ones downloaded into <data_dir>/datasets."""
    items = [
        {"key": k, "name": DATASET_NAMES.get(k, k), "source": k, "size_bytes": p.stat().st_size, "builtin": True}
        for k, p in BUILTIN_DATASETS.items()
    ]
    items += [
        {"key": k, "name": ARITHMETIC_NAMES[k], "source": k, "size_bytes": ARITHMETIC_BYTES[k], "builtin": True}
        for k in ARITHMETIC_DATASETS
    ]
    folder = Path(data_dir) / "datasets"
    if folder.is_dir():
        for p in sorted(folder.glob("*.txt")):
            if p.is_file():
                items.append({"key": p.stem, "name": p.stem, "source": str(p), "size_bytes": p.stat().st_size, "builtin": False})
    return items


@dataclass(frozen=True)
class CleanOptions:
    lowercase: bool = False
    collapse_whitespace: bool = False
    ascii_only: bool = False


def clean_text(text: str, opts: CleanOptions) -> str:
    """Optional clean-ups that make the text simpler for a small model to learn."""
    if opts.ascii_only:
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    if opts.lowercase:
        text = text.lower()
    if opts.collapse_whitespace:
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" +$", "", text, flags=re.M)
        text = re.sub(r"\n{3,}", "\n\n", text)
    if not text.strip():
        raise DataError("Cleaning left no text. Turn off some cleaning options.")
    return text


def encode_array(text: str, tok: Tokenizer) -> np.ndarray:
    """The text's token ids. One token per character is looked up for the whole text at once."""
    if tok.kind != "char":
        return np.asarray(tok.encode(text), dtype=np.uint32)
    codes = np.frombuffer(text.encode("utf-32-le", "surrogatepass"), dtype=np.uint32)
    table = np.zeros(sys.maxunicode + 1, dtype=np.uint32)  # unknown characters are token 0
    for char, i in tok.stoi.items():
        table[ord(char)] = i
    return table[codes]


def prepare(
    texts: str | Sequence[str], tok: Tokenizer, block_size: int, val_fraction: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize the text (or texts) and split it into training and validation parts.

    The validation part is never trained on; it shows whether the model really
    learned the language or just memorized its training text. It is the end of
    every text, so each one is checked and not just the last.
    """
    trains, vals = [], []
    for text in [texts] if isinstance(texts, str) else texts:
        ids = encode_array(text, tok)
        cut = len(ids) - int(len(ids) * val_fraction)
        trains.append(ids[:cut])
        vals.append(ids[cut:])
    train, val = np.concatenate(trains), np.concatenate(vals)
    need = block_size + 1
    if len(train) <= need or len(val) <= need:
        raise DataError(
            f"The text is too short: it has {len(train) + len(val)} tokens, but this model needs at least "
            f"{int(need / val_fraction) + need} tokens (context length {block_size}). "
            "Add more text or choose a smaller context length."
        )
    return train, val


def get_batch(
    ids: np.ndarray, block_size: int, batch_size: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick random windows of text. y is x shifted one token: the 'next token' answers."""
    starts = np.random.randint(0, len(ids) - block_size - 1, size=batch_size)
    x = torch.from_numpy(np.stack([ids[s : s + block_size] for s in starts]).astype(np.int64))
    y = torch.from_numpy(np.stack([ids[s + 1 : s + 1 + block_size] for s in starts]).astype(np.int64))
    # Pinned copies made training hang at random on ROCm on Windows (seen on an RX 9070).
    amd_windows = torch.version.hip is not None and sys.platform == "win32"
    if device == "cuda" and not amd_windows:
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)

"""Chat: the conversation format, conversation data, and the batches fine-tuning learns from.

Every conversation is written out as plain text in one fixed format:

    User: How are you?
    Assistant: I am a program, so I don't have days.<blank line>

Fine-tuning trains only on the assistant's words. Every other position gets the
label -100, which the loss ignores, so the model learns to answer, not to ask.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from functools import partial
import re
import unicodedata
from pathlib import Path

import torch

from .data import ASSETS, DataError, _read_txt
from .tokenizers import UNKNOWN, Tokenizer

USER = "User: "
ASSISTANT = "Assistant: "
END = "\n\n"
IGNORE = -100

BUILTIN_CHAT: dict[str, Path] = {"chat-basics": ASSETS / "chat_basics.jsonl"}
CHAT_DATASET_NAMES = {"chat-basics": "Chat basics (built in)"}
# Names for files the app downloads into <data_dir>/chat
CHAT_FILE_NAMES = {"dolly.jsonl": "Dolly 15k (instructions and answers)"}

Message = dict  # {"role": "user" | "assistant", "content": str}

_BLANK_RUNS = re.compile(r"\n\s*\n")


def normalize(text: str) -> str:
    """Strip the text and collapse blank lines, so END only ever ends a turn."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return _BLANK_RUNS.sub("\n", text)


def render(conversation: list[Message]) -> list[tuple[str, bool]]:
    """The conversation as (text, trained) segments, in the chat format."""
    out: list[tuple[str, bool]] = []
    for m in conversation:
        if m["role"] == "user":
            out.append((USER + m["content"] + "\n", False))
        else:
            out.append((ASSISTANT, False))
            out.append((m["content"] + END, True))
    return out


def _chat_file(source: str, data_dir: Path) -> Path:
    folder = (Path(data_dir) / "chat").resolve()
    path = (folder / source).resolve()
    if path.parent != folder or path.suffix != ".jsonl" or not path.is_file():
        raise DataError(f"Conversation file not found: {source}")
    return path


def _conversation(obj: object) -> list[Message] | None:
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("messages"), list):
        conv = []
        for m in obj["messages"]:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
                text = normalize(m["content"])
                if text:
                    conv.append({"role": m["role"], "content": text})
    elif isinstance(obj.get("instruction"), str) and isinstance(obj.get("response"), str):
        question = normalize(obj["instruction"])
        context = obj.get("context")
        if isinstance(context, str) and normalize(context):
            question = question + "\n" + normalize(context)
        conv = [{"role": "user", "content": question}, {"role": "assistant", "content": normalize(obj["response"])}]
        conv = [m for m in conv if m["content"]]
    else:
        return None
    return conv if any(m["role"] == "assistant" for m in conv) else None


def load_conversations(source: str, data_dir: Path) -> list[list[Message]]:
    """Conversations from a built-in set (by key) or a .jsonl file in <data_dir>/chat."""
    path = BUILTIN_CHAT[source] if source in BUILTIN_CHAT else _chat_file(source, data_dir)
    convs = []
    for n, line in enumerate(_read_txt(path).splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            raise DataError(f"Line {n} of {path.name} is not valid JSON.") from None
        conv = _conversation(obj)
        if conv:
            convs.append(conv)
    if not convs:
        raise DataError("This file has no conversations with an assistant reply.")
    return convs


def list_chat_datasets(data_dir: Path) -> list[dict]:
    """Built-in conversation sets, then the .jsonl files in <data_dir>/chat."""
    items = [
        {"key": k, "name": CHAT_DATASET_NAMES.get(k, k), "source": k,
         "conversations": len(load_conversations(k, data_dir)), "builtin": True}
        for k in BUILTIN_CHAT
    ]
    folder = Path(data_dir) / "chat"
    if folder.is_dir():
        for p in sorted(folder.glob("*.jsonl")):
            if not p.is_file():
                continue
            item = {"key": p.stem, "name": CHAT_FILE_NAMES.get(p.name, p.stem), "source": p.name, "builtin": False}
            try:
                item["conversations"] = len(load_conversations(p.name, data_dir))
            except DataError as e:
                item["conversations"] = 0
                item["error"] = str(e)
            items.append(item)
    return items


def drop_unknown(text: str, tok: Tokenizer) -> tuple[str, int]:
    """Leave out characters a character tokenizer doesn't know. Other tokenizers know every character."""
    stoi = getattr(tok, "stoi", None)
    if getattr(tok, "kind", None) != "char" or stoi is None:
        return text, 0
    kept = "".join(c for c in text if c in stoi and c != UNKNOWN)
    return kept, len(text) - len(kept)


class ChatExamples:
    """Masked training examples from conversations, one conversation per row."""

    def __init__(self, conversations: list[list[Message]], tok: Tokenizer, block_size: int, seed: int = 1337,
                 clean: dict | None = None):
        self._clean = clean
        self.dropped_chars = 0
        self.tokens = 0
        n = len(conversations)
        n_val = max(1, n // 10) if n > 1 else 0
        train_convs, val_convs = conversations[: n - n_val], conversations[n - n_val:]
        self._x: dict[str, torch.Tensor] = {}
        self._y: dict[str, torch.Tensor] = {}
        for split, convs in (("train", train_convs), ("val", val_convs)):
            rows = [r for r in (self._encode(c, tok, block_size) for c in convs) if r is not None]
            if rows:
                ids = torch.tensor([r[0] for r in rows], dtype=torch.int32)
                labels = torch.tensor([r[1] for r in rows], dtype=torch.int32)
                self._x[split], self._y[split] = ids[:, :-1], labels[:, 1:]
        if "train" not in self._x:
            if "val" not in self._x:
                raise DataError("None of these conversations has an answer that fits in the model's context.")
            self._x["train"], self._y["train"] = self._x["val"], self._y["val"]
        if "val" not in self._x:
            self._x["val"], self._y["val"] = self._x["train"], self._y["train"]
        self.n_train = len(self._x["train"])
        self.n_val = len(self._x["val"]) if n_val else 0
        self._gen = torch.Generator().manual_seed(seed)

    def _encode(self, conv: list[Message], tok: Tokenizer, block_size: int):
        ids: list[int] = []
        labels: list[int] = []
        for text, trained in render(conv):
            text, dropped = drop_unknown(clean_for_chat(text, self._clean), tok)
            self.dropped_chars += dropped
            enc = tok.encode(text)
            ids += enc
            labels += enc if trained else [IGNORE] * len(enc)
        self.tokens += len(ids)
        ids, labels = ids[: block_size + 1], labels[: block_size + 1]
        if all(lab == IGNORE for lab in labels[1:]):
            return None
        pad = block_size + 1 - len(ids)
        return ids + [0] * pad, labels + [IGNORE] * pad

    def get(self, split: str, batch_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self._x[split], self._y[split]
        idx = torch.randint(len(x), (batch_size,), generator=self._gen)
        return x[idx].long().to(device), y[idx].long().to(device)


def clean_for_chat(text: str, clean: dict | None) -> str:
    """Apply a run's lowercase and ASCII-only cleaning, as its model's training text had.

    Collapsing whitespace is left out: it would change the blank line that ends a turn.
    """
    c = clean or {}
    if c.get("ascii_only"):
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    if c.get("lowercase"):
        text = text.lower()
    return text


def chat_prompt(history: list[Message], message: str) -> str:
    """The text a model continues to answer `message` after `history`."""
    conv = [{"role": m["role"], "content": normalize(m["content"])} for m in history]
    conv.append({"role": "user", "content": normalize(message)})
    return "".join(text for text, _ in render(conv)) + ASSISTANT


def cut_reply(text: str) -> str:
    """The reply up to the first END, stripped."""
    return text.split(END, 1)[0].strip()


def fit_prompt(ids: list[int], room: int) -> list[int]:
    """Keep the newest `room` tokens (at least 1), dropping the oldest."""
    return ids[-max(1, room):]


def _stream(model, idx: torch.Tensor, max_new_tokens: int, temperature: float,
            top_k: int | None) -> Iterator[int]:
    """New token ids one at a time, for models without a stream of their own."""
    for _ in range(max_new_tokens):
        idx = model.generate(idx, 1, temperature=temperature, top_k=top_k)
        yield int(idx[0, -1])


@torch.no_grad()
def write_reply(model, tok: Tokenizer, prompt: str, max_new_tokens: int, temperature: float,
                top_k: int | None, device: str) -> str:
    """Continue `prompt` one token at a time until the model writes END or the length limit."""
    prompt, _ = drop_unknown(prompt, tok)
    room = max(model.block_size - max_new_tokens, model.block_size // 2)
    start = fit_prompt(tok.encode(prompt), room) or [0]
    idx = torch.tensor([start], dtype=torch.long, device=device)
    stream = getattr(model, "stream", None) or partial(_stream, model)
    new: list[int] = []
    for token in stream(idx, max_new_tokens, temperature=temperature, top_k=top_k):
        new.append(token)
        if END in tok.decode(new):
            break
    return cut_reply(tok.decode(new))

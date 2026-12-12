"""Open models: small models others pretrained, which the user downloads and fine-tunes.

The app downloads the files; this engine only ever reads them from disk. It
never reaches the network: the offline switches below are set before
`transformers` is imported, and models load with local_files_only=True.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Iterator
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .model import sample_next
from .tokenizers import BPETokenizer

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

BLOCK_SIZE = 512  # context used for fine-tuning and chatting
HF_BASE = "https://huggingface.co"


@dataclass(frozen=True)
class OpenModel:
    key: str
    name: str
    repo: str
    params: int
    n_layer: int
    n_embd: int
    n_head: int
    vocab_size: int
    license: str
    approx_bytes: int
    blurb: str
    files: tuple[str, ...] = ("config.json", "model.safetensors", "tokenizer.json")


OPEN_MODELS: dict[str, OpenModel] = {
    m.key: m
    for m in (
        OpenModel("smollm2-135m", "SmolLM2 135M", "HuggingFaceTB/SmolLM2-135M", 134_515_008, 30, 576, 9, 49_152,
                  "Apache-2.0", 270_000_000, "Small and quick; fine-tunes on a laptop"),
        OpenModel("smollm2-360m", "SmolLM2 360M", "HuggingFaceTB/SmolLM2-360M", 361_821_120, 32, 960, 15, 49_152,
                  "Apache-2.0", 724_000_000, "Better answers; needs a good GPU or patience"),
        OpenModel("qwen2.5-0.5b", "Qwen2.5 0.5B", "Qwen/Qwen2.5-0.5B", 494_032_768, 24, 896, 14, 151_936,
                  "Apache-2.0", 988_000_000, "The largest here; best with a gaming GPU"),
    )
}


class OpenModelMissing(Exception):
    """The open model's files are not (all) on disk."""


def file_url(m: OpenModel, file: str) -> str:
    return f"{HF_BASE}/{m.repo}/resolve/main/{file}"


def model_dir(data_dir: Path, key: str) -> Path:
    return Path(data_dir) / "models" / key


def is_downloaded(data_dir: Path, key: str) -> bool:
    """Every file is present. A file still being downloaded is named <file>.part and doesn't count."""
    m = OPEN_MODELS.get(key)
    if m is None:
        return False
    d = model_dir(data_dir, key)
    return all((d / f).is_file() for f in m.files)


def open_tokenizer(data_dir: Path, key: str) -> BPETokenizer:
    from tokenizers import Tokenizer as HFTokenizer

    if not is_downloaded(data_dir, key):
        raise OpenModelMissing(key)
    return BPETokenizer(HFTokenizer.from_file(str(model_dir(data_dir, key) / "tokenizer.json")))


def open_block_size(data_dir: Path, key: str, block_size: int = BLOCK_SIZE) -> int:
    """The context to use: block_size, or less if the model can't see that far."""
    cfg = json.loads((model_dir(data_dir, key) / "config.json").read_text(encoding="utf-8"))
    return min(block_size, int(cfg.get("max_position_embeddings") or block_size))


class OpenCausalLM(nn.Module):
    """Wraps a Hugging Face causal LM so the Trainer and chat use it like our own GPT."""

    def __init__(self, hf_model, block_size: int):
        super().__init__()
        self.hf = hf_model
        self._block_size = block_size

    @property
    def block_size(self) -> int:
        return self._block_size

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        logits = self.hf(input_ids=idx, use_cache=False).logits
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None) -> torch.Tensor:
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block_size:])
            idx = torch.cat((idx, sample_next(logits[:, -1, :].float(), temperature, top_k)), dim=1)
        return idx

    @torch.no_grad()
    def stream(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
               top_k: int | None = None) -> Iterator[int]:
        """Yield new token ids one at a time, reusing the model's cache so each step reads one token.

        When the context is full, it starts again from the newest half of the window.
        """
        # transformers renamed past_key_values to cache; use whichever this version takes.
        key = "cache" if "cache" in inspect.signature(self.hf.forward).parameters else "past_key_values"
        window = idx[:, -self.block_size:]
        past, fed, nxt = None, 0, None
        for _ in range(max_new_tokens):
            if past is None:
                out = self.hf(input_ids=window, use_cache=True, logits_to_keep=1)
                fed = window.shape[1]
            else:
                out = self.hf(input_ids=nxt, use_cache=True, logits_to_keep=1, **{key: past})
                fed += 1
            past = getattr(out, key)
            nxt = sample_next(out.logits[:, -1, :].float(), temperature, top_k)
            yield int(nxt)
            window = torch.cat((window, nxt), dim=1)[:, -self.block_size:]
            if fed + 1 > self.block_size:
                window, past = window[:, -(self.block_size // 2):], None


def load_open_model(data_dir: Path, key: str, block_size: int = BLOCK_SIZE) -> tuple[OpenCausalLM, BPETokenizer]:
    """Load a downloaded open model from disk (never from the network)."""
    tok = open_tokenizer(data_dir, key)
    from transformers import AutoModelForCausalLM  # slow import: only when a model is needed

    hf = AutoModelForCausalLM.from_pretrained(str(model_dir(data_dir, key)), dtype=torch.float32, local_files_only=True)
    return OpenCausalLM(hf, open_block_size(data_dir, key, block_size)), tok

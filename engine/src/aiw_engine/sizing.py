"""Model size presets and the "will it fit on this machine?" check."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .hardware import HardwareInfo, available_memory
from .model import ModelConfig

GB = 1024**3
MB = 1024**2


@dataclass(frozen=True)
class Preset:
    name: str
    n_layer: int
    n_head: int
    n_embd: int
    block_size: int
    batch_size: int
    blurb: str

    def model_config(self, vocab_size: int) -> ModelConfig:
        return ModelConfig(
            vocab_size=vocab_size,
            n_layer=self.n_layer,
            n_head=self.n_head,
            n_embd=self.n_embd,
            block_size=self.block_size,
        )


PRESETS: dict[str, Preset] = {
    "tiny": Preset("Tiny", 4, 4, 128, 128, 32, "Learns letters and words; runs on any laptop CPU"),
    "small": Preset("Small", 6, 6, 336, 256, 32, "Writes text in the style of its data"),
    "medium": Preset("Medium", 10, 10, 640, 512, 16, "Coherent short sentences, simple stories"),
    "large": Preset("Large", 16, 12, 768, 1024, 8, "GPT-2-small class; basic chatbot after fine-tuning"),
    "xl": Preset("XL", 24, 16, 1024, 1024, 4, "Best a strong home GPU can do in reasonable time"),
    "gigantic": Preset("Gigantic", 32, 25, 1600, 1024, 2, "About a billion parameters; needs a very large GPU"),
}


def count_params(cfg: ModelConfig) -> int:
    """Parameter count without building the model (must match GPT.num_params)."""
    d = cfg.n_embd
    embeddings = cfg.vocab_size * d + cfg.block_size * d  # output head is tied to tok_emb
    per_block = 12 * d * d + 13 * d  # attention + MLP weights, biases and two LayerNorms
    return embeddings + cfg.n_layer * per_block + 2 * d  # + final LayerNorm


def estimate_memory(
    params: int, n_layer: int, n_embd: int, n_head: int, vocab_size: int, block_size: int, batch_size: int,
    device: str = "cpu",
) -> int:
    """Rough bytes needed to train a model of this shape with AdamW, including a safety margin.

    On NVIDIA GPUs training runs in 16-bit (bf16/fp16) and attention uses flash
    kernels that never store the full token-by-token attention table. On CPU and
    Apple GPUs everything is 32-bit and that table is stored.
    """
    params_bytes = params * 16  # fp32 weights 4 + grads 4 + Adam state 8
    tokens = batch_size * block_size
    if device == "cuda":
        act_bytes = tokens * n_layer * 34 * n_embd  # ~34 bytes per value per layer in 16-bit
    else:
        act_bytes = tokens * n_layer * (16 * n_embd + 2 * n_head * block_size) * 4
    logits_bytes = batch_size * block_size * vocab_size * 4 * 2
    return int((params_bytes + act_bytes + logits_bytes) * 1.2) + 300 * MB


def estimate_train_memory(cfg: ModelConfig, batch_size: int, device: str = "cpu") -> int:
    """Rough bytes needed to train this GPT with AdamW (see estimate_memory)."""
    return estimate_memory(
        count_params(cfg), cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.vocab_size, cfg.block_size, batch_size, device
    )


@dataclass(frozen=True)
class Fit:
    status: Literal["fits", "tight", "too_big"]
    needed_bytes: int
    available_bytes: int
    reason: str

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "needed_bytes": self.needed_bytes,
            "available_bytes": self.available_bytes,
            "reason": self.reason,
        }


def fit_for(needed: int, hw: HardwareInfo, memory_fraction: float = 1.0) -> Fit:
    """Whether `needed` bytes fit. memory_fraction: the share of memory the user lets the app use."""
    available = int(available_memory(hw) * memory_fraction)
    if needed <= 0.8 * available:
        status = "fits"
    elif needed <= 0.95 * available:
        status = "tight"
    else:
        status = "too_big"
    reason = f"needs ~{needed / GB:.1f} GB, you have {available / GB:.1f} GB"
    return Fit(status, needed, available, reason)


def assess(cfg: ModelConfig, hw: HardwareInfo, batch_size: int, memory_fraction: float = 1.0) -> Fit:
    """memory_fraction: the share of memory the user lets the app use (settings)."""
    return fit_for(estimate_train_memory(cfg, batch_size, hw.device), hw, memory_fraction)

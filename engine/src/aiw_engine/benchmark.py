"""Measure how fast this machine trains a given model size, and estimate total time."""

from __future__ import annotations

import contextlib
import math
import time

import torch

from .model import GPT, ModelConfig
from .sizing import count_params
from .train import _is_oom


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def measure_step_time(cfg: ModelConfig, batch_size: int, device: str, steps: int = 3) -> float:
    """Seconds per training step on random tokens. Returns math.inf if it runs out of memory."""
    model = opt = x = None
    try:
        model = GPT(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        x = torch.randint(0, cfg.vocab_size, (batch_size, cfg.block_size), device=device)
        autocast = contextlib.nullcontext()
        if device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            autocast = torch.autocast(device_type="cuda", dtype=dtype)

        def one_step() -> None:
            with autocast:
                _, loss = model(x, x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        one_step()  # warm-up: the first step is always slower
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(steps):
            one_step()
        _sync(device)
        return (time.perf_counter() - t0) / steps
    except Exception as exc:
        if _is_oom(exc):
            return math.inf
        raise
    finally:
        del model, opt, x
        if device == "cuda":
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()


def suggested_steps(cfg: ModelConfig, batch_size: int) -> int:
    """Steps for 'a decent result': about 20 training tokens per parameter, within 500–20000."""
    tokens_per_step = batch_size * cfg.block_size
    return int(min(20000, max(500, 20 * count_params(cfg) // tokens_per_step)))


def estimate_duration(cfg: ModelConfig, batch_size: int, device: str) -> dict:
    seconds_per_step = measure_step_time(cfg, batch_size, device)
    steps = suggested_steps(cfg, batch_size)
    return {
        "seconds_per_step": seconds_per_step,
        "steps": steps,
        "total_seconds": seconds_per_step * steps,
    }

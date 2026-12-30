"""The training loop: show the model text, measure how wrong its guesses are, nudge it.

Runs until max_steps, or until asked to stop. Progress is reported as small
event dicts (see Trainer.run_loop) so the app can draw live charts.
"""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import asdict, dataclass
from typing import Callable, Iterable, Protocol, Sequence

import numpy as np
import torch

from .data import get_batch
from .model import GPT, ModelConfig, stream_tokens
from .runs import Run
from .tokenizers import Tokenizer

OOM_SUGGESTION = "Try a smaller batch size or a smaller model size."
DIVERGED_SUGGESTION = "Training became unstable (the loss is no longer a number). Try a lower learning rate."
STEP_EVENT_EVERY = 10
OOM_PATTERNS = ("out of memory", "can't allocate memory", "not enough memory", "defaultcpuallocator")


class Diverged(Exception):
    """The loss became NaN or infinite."""


class _Paused(Exception):
    """Pause was pressed: drop the unfinished work and stop right away."""


@dataclass
class TrainConfig:
    max_steps: int
    batch_size: int
    learning_rate: float = 3e-4
    eval_every: int = 100
    eval_batches: int = 10
    sample_every: int = 200
    sample_tokens: int = 200
    checkpoint_every: int = 200
    warmup_steps: int = 100
    seed: int = 1337

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        return cls(**d)


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, (torch.OutOfMemoryError, MemoryError)):
        return True
    # Apple (MPS) and the CPU allocators raise RuntimeError with varying texts.
    return isinstance(exc, RuntimeError) and any(p in str(exc).lower() for p in OOM_PATTERNS)


def amp_dtype(device: str) -> torch.dtype | None:
    """16-bit number format for NVIDIA GPUs, or None (full 32-bit) elsewhere.

    bf16 only where the GPU supports it natively (RTX 30xx and newer); older
    cards would only emulate it, so they use fp16 with loss scaling instead.
    """
    if device != "cuda":
        return None
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


class Batches(Protocol):
    """Where training examples come from: (inputs, targets) for a split."""

    def get(self, split: str, batch_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]: ...


class TokenStream:
    """Pretraining batches: random windows from one long run of token ids."""

    def __init__(self, train_ids: np.ndarray, val_ids: np.ndarray, block_size: int):
        self.ids = {"train": train_ids, "val": val_ids}
        self.block_size = block_size

    def get(self, split: str, batch_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        return get_batch(self.ids[split], self.block_size, batch_size, device)


class Trainer:
    """Trains any model with forward(idx, targets) -> (logits, loss), stream(...) or generate(...), and block_size."""

    def __init__(
        self,
        run: Run,
        train_cfg: TrainConfig,
        tok: Tokenizer,
        model: torch.nn.Module,
        batches: Batches,
        device: str,
        *,
        ckpt_meta: dict,
        sample_prompts: Sequence[str] = ("\n",),
        sample_stop: str | None = None,
    ):
        self.run = run
        self.cfg = train_cfg
        self.tok = tok
        self.batches = batches
        self.device = device
        self.ckpt_meta = ckpt_meta
        self.sample_prompts = sample_prompts  # taken in turn, one per sample
        self.sample_stop = sample_stop

        self.model = model.to(device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=train_cfg.learning_rate, betas=(0.9, 0.95), weight_decay=0.1
        )
        # Mixed precision on NVIDIA GPUs: faster and uses less memory.
        self.amp_dtype = amp_dtype(device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)
        self.step = 0
        self._should_stop: Callable[[], bool] = lambda: False

    # --- helpers ------------------------------------------------------------
    def lr_at(self, step: int) -> float:
        """Warm up slowly, then decay along a cosine curve to 10% of the peak."""
        lr, warm, total = self.cfg.learning_rate, self.cfg.warmup_steps, self.cfg.max_steps
        if step < warm:
            return lr * (step + 1) / warm
        progress = min(1.0, (step - warm) / max(1, total - warm))
        return 0.1 * lr + 0.9 * lr * 0.5 * (1 + math.cos(math.pi * progress))

    def _autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype)

    def _memory_bytes(self) -> int | None:
        try:
            if self.device == "cuda":
                return int(torch.cuda.max_memory_allocated())
            if self.device == "mps":
                return int(torch.mps.current_allocated_memory())
        except Exception:
            pass
        return None

    def _check_stop(self) -> None:
        if self._should_stop():
            raise _Paused()

    @torch.no_grad()
    def _estimate_loss(self) -> tuple[float, float]:
        self.model.eval()
        try:
            out = []
            for split in ("train", "val"):
                losses = []
                for _ in range(self.cfg.eval_batches):
                    self._check_stop()
                    x, y = self.batches.get(split, self.cfg.batch_size, self.device)
                    with self._autocast():
                        _, loss = self.model(x, y)
                    losses.append(loss.item())
                out.append(float(np.mean(losses)))
            return out[0], out[1]
        finally:
            self.model.train()

    def _sample(self) -> str:
        prompt = self.sample_prompts[self.step // self.cfg.sample_every % len(self.sample_prompts)]
        if prompt == "\n":
            start = self.tok.encode("\n")[:1] or [0]  # pretraining: start from a new line, show only new text
            prefix = ""
        else:
            start = self.tok.encode(prompt)[-self.model.block_size:] or [0]
            prefix = prompt
        idx = torch.tensor([start], dtype=torch.long, device=self.device)
        written: list[int] = []
        self.model.eval()
        try:
            # One token at a time, so a pause never waits for the whole sample.
            self._check_stop()
            for token in stream_tokens(self.model, idx, self.cfg.sample_tokens, temperature=0.8, top_k=40):
                written.append(token)
                self._check_stop()
        finally:
            self.model.train()
        new = self.tok.decode(written)
        if self.sample_stop is not None and self.sample_stop in new:
            new = new[: new.index(self.sample_stop)]
        return prefix + new

    def _checkpoint(self) -> None:
        self.run.save_checkpoint(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "step": self.step,
                "train_cfg": self.cfg.to_dict(),
                **self.ckpt_meta,
            }
        )

    def _resume(self) -> None:
        ckpt = self.run.load_checkpoint()
        if ckpt and "model" in ckpt:
            self.model.load_state_dict(ckpt["model"])
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.step = int(ckpt["step"])
        # Anything logged after the checkpoint (e.g. before a crash) will be redone.
        self.run.truncate_after(self.step if self.step > 0 else -1)

    # --- main loop ----------------------------------------------------------
    def run_loop(self, emit: Callable[[dict], None], should_stop: Callable[[], bool]) -> None:
        """Train until finished or stopped. Never raises; problems become 'error' events.

        Events: step, eval, sample, checkpoint, stopped, finished, error.
        """
        self._should_stop = should_stop
        try:
            self._resume()
            self.run.set_status("running")
            self.model.train()
            if self.step == 0:
                self._eval(emit)
            else:
                self._catch_up(emit)

            t0, tokens = time.perf_counter(), 0
            while self.step < self.cfg.max_steps:
                self._check_stop()
                lr = self.lr_at(self.step)
                for group in self.optimizer.param_groups:
                    group["lr"] = lr
                fields, n_tokens = self._train_step()
                self.step += 1
                tokens += n_tokens

                if self.step % STEP_EVENT_EVERY == 0:
                    elapsed = max(time.perf_counter() - t0, 1e-9)
                    emit(
                        {
                            "type": "step",
                            "step": self.step,
                            **fields,
                            "lr": lr,
                            "tokens_per_sec": tokens / elapsed,
                            "seconds_per_step": elapsed / STEP_EVENT_EVERY,
                            "memory_bytes": self._memory_bytes(),
                        }
                    )
                    t0, tokens = time.perf_counter(), 0
                if self.step % self.cfg.eval_every == 0:
                    self._eval(emit)
                if self.step % self.cfg.sample_every == 0:
                    self._emit_sample(emit)
                if self.step % self.cfg.checkpoint_every == 0:
                    self._checkpoint()
                    emit({"type": "checkpoint", "step": self.step})

            self._checkpoint()
            self.run.set_status("finished")
            emit({"type": "finished", "step": self.step})
        except _Paused:
            try:
                self._checkpoint()  # the last finished step
                self.run.set_status("paused")
                emit({"type": "stopped", "step": self.step})
            except Exception as exc:  # noqa: BLE001
                self._fail(exc, emit)
        except Exception as exc:  # noqa: BLE001 - every failure must reach the user
            self._fail(exc, emit)

    def _train_step(self) -> tuple[dict, int]:
        """One step of learning. Returns what the step event reports, and the tokens it used."""
        x, y = self.batches.get("train", self.cfg.batch_size, self.device)
        with self._autocast():
            _, loss = self.model(x, y)
        self._learn([loss])
        return {"loss": float(loss.item())}, x.numel()

    def _learn(self, losses: Iterable[torch.Tensor]) -> None:
        """Nudge the weights once to make the sum of `losses` smaller. Worked out one by one, they need less memory."""
        self.optimizer.zero_grad(set_to_none=True)
        for loss in losses:
            if not torch.isfinite(loss).item():
                raise Diverged()
            self._check_stop()
            self.scaler.scale(loss).backward()
        self._check_stop()  # the unfinished step is dropped: weights and step count are untouched
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()

    def _catch_up(self, emit: Callable[[dict], None]) -> None:
        """Redo the loss check and sample a pause cut short at the step training resumes from."""
        if self.step % self.cfg.eval_every == 0 and not any(m["step"] == self.step for m in self.run.metrics()):
            self._eval(emit)
        if self.step % self.cfg.sample_every == 0 and not any(x["step"] == self.step for x in self.run.samples()):
            self._emit_sample(emit)

    def _emit_sample(self, emit: Callable[[dict], None]) -> None:
        rec = {"type": "sample", "step": self.step, "text": self._sample()}
        self.run.append_sample({"step": rec["step"], "text": rec["text"]})
        emit(rec)

    def _eval(self, emit: Callable[[dict], None]) -> None:
        train_loss, val_loss = self._estimate_loss()
        rec = {"type": "eval", "step": self.step, "train_loss": train_loss, "val_loss": val_loss}
        self.run.append_metric({k: v for k, v in rec.items() if k != "type"})
        emit(rec)

    def _fail(self, exc: Exception, emit: Callable[[dict], None]) -> None:
        if isinstance(exc, Diverged):
            event = {
                "type": "error",
                "kind": "diverged",
                "message": "The training diverged at step %d." % self.step,
                "suggestion": DIVERGED_SUGGESTION,
            }
        elif _is_oom(exc):
            event = {
                "type": "error",
                "kind": "oom",
                "message": "The model ran out of memory on this machine.",
                "suggestion": OOM_SUGGESTION,
            }
            if self.device == "cuda":
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()
        else:
            event = {
                "type": "error",
                "kind": "other",
                "message": str(exc) or exc.__class__.__name__,
                "suggestion": "Check the settings and try again. Your last checkpoint is kept.",
            }
        with contextlib.suppress(Exception):
            self.run.set_status("error")
        emit(event)


def pretrain_trainer(
    run: Run,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    tok: Tokenizer,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    device: str,
    model: GPT | None = None,
) -> Trainer:
    """A Trainer for pretraining a GPT on one long text: a fresh one, or `model` (e.g. grown from a smaller one)."""
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    return Trainer(
        run, train_cfg, tok, model if model is not None else GPT(model_cfg), TokenStream(train_ids, val_ids, model_cfg.block_size), device,
        ckpt_meta={"model_cfg": model_cfg.to_dict()},
    )

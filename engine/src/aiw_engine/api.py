"""Local HTTP + WebSocket API used by the desktop app. Listens on 127.0.0.1 only."""

from __future__ import annotations

import asyncio
import math
import threading
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from . import __version__
from .benchmark import estimate_duration, suggested_steps
from .data import BUILTIN_DATASETS, DataError, load_text, prepare
from .hardware import HardwareInfo, probe
from .model import GPT, ModelConfig
from .runs import Run, RunStore
from .sizing import PRESETS, assess, count_params
from .tokenizers import BPETokenizer, CharTokenizer, Tokenizer, load_tokenizer
from .train import Trainer, TrainConfig

DEFAULT_BPE_VOCAB = 4096


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        self.status = status
        self.message = message


# --- request bodies -----------------------------------------------------------
class TokenizerSpec(BaseModel):
    kind: str = "char"
    vocab_size: int | None = None


class PreviewBody(BaseModel):
    source: str
    kind: str = "char"
    vocab_size: int | None = None
    text: str


class ModelSpec(BaseModel):
    n_layer: int
    n_head: int
    n_embd: int
    block_size: int


class CreateRunBody(BaseModel):
    name: str
    source: str
    tokenizer: TokenizerSpec = TokenizerSpec()
    preset: str | None = None
    model: ModelSpec | None = None
    train: dict[str, Any] = {}


class GenerateBody(BaseModel):
    prompt: str = ""
    max_new_tokens: int = 200
    temperature: float = 1.0
    top_k: int | None = None


# --- helpers ------------------------------------------------------------------
def _train_tokenizer(text: str, kind: str, vocab_size: int | None) -> Tokenizer:
    if kind == "char":
        return CharTokenizer.train(text)
    if kind == "bpe":
        return BPETokenizer.train(text, vocab_size or DEFAULT_BPE_VOCAB)
    raise ApiError(400, f"Unknown tokenizer kind '{kind}'. Use 'char' or 'bpe'.")


def _finite(x: float) -> float | None:
    return x if math.isfinite(x) else None


class TrainingManager:
    """Runs at most one training job at a time, in a background thread."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.run_id: str | None = None
        self.stop_event = threading.Event()
        self.subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}

    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def subscribe(self, run_id: str, loop: asyncio.AbstractEventLoop, q: asyncio.Queue) -> None:
        with self.lock:
            self.subscribers.setdefault(run_id, []).append((loop, q))

    def unsubscribe(self, run_id: str, q: asyncio.Queue) -> None:
        with self.lock:
            self.subscribers[run_id] = [s for s in self.subscribers.get(run_id, []) if s[1] is not q]

    def broadcast(self, run_id: str, event: dict) -> None:
        with self.lock:
            subs = list(self.subscribers.get(run_id, []))
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, event)
            except RuntimeError:  # that client's event loop is gone
                pass

    def start(self, trainer: Trainer) -> None:
        run_id = trainer.run.id
        self.stop_event = threading.Event()
        stop = self.stop_event

        def work() -> None:
            trainer.run_loop(lambda e: self.broadcast(run_id, e), stop.is_set)

        self.run_id = run_id
        self.thread = threading.Thread(target=work, name=f"train-{run_id}", daemon=True)
        self.thread.start()

    def stop(self, run_id: str) -> bool:
        if self.busy() and self.run_id == run_id:
            self.stop_event.set()
            return True
        return False


# --- app ------------------------------------------------------------------------
def create_app(data_dir: Path) -> FastAPI:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="AI Workshop Engine", version=__version__)
    app.state.data_dir = str(data_dir)
    store = RunStore(data_dir / "runs")
    manager = TrainingManager()
    hw_cache: dict[str, HardwareInfo] = {"hw": probe(data_dir)}
    model_cache: dict[str, tuple[float, GPT]] = {}

    def hw() -> HardwareInfo:
        return hw_cache["hw"]

    def get_run(run_id: str) -> Run:
        try:
            return store.get(run_id)
        except KeyError:
            raise ApiError(404, "Run not found.") from None

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError):
        return JSONResponse({"error": exc.message}, status_code=exc.status)

    @app.exception_handler(DataError)
    async def _data_error(_: Request, exc: DataError):
        return JSONResponse({"error": str(exc)}, status_code=400)

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__}

    @app.get("/hardware")
    def hardware():
        hw_cache["hw"] = probe(data_dir)
        return hw().to_dict()

    @app.get("/presets")
    def presets(vocab_size: int = 8192):
        out = []
        for key, p in PRESETS.items():
            cfg = p.model_config(vocab_size)
            out.append(
                {
                    "key": key,
                    "name": p.name,
                    "params": count_params(cfg),
                    "blurb": p.blurb,
                    "batch_size": p.batch_size,
                    "block_size": p.block_size,
                    "fit": assess(cfg, hw(), p.batch_size).to_dict(),
                }
            )
        return out

    @app.post("/presets/{key}/benchmark")
    def benchmark(key: str, vocab_size: int = 8192):
        if key not in PRESETS:
            raise ApiError(404, f"Unknown model size '{key}'.")
        if manager.busy():
            raise ApiError(409, "A training run is in progress. Stop it before measuring speed.")
        p = PRESETS[key]
        d = estimate_duration(p.model_config(vocab_size), p.batch_size, hw().device)
        return {k: _finite(v) if isinstance(v, float) else v for k, v in d.items()}

    @app.get("/datasets")
    def datasets():
        return [{"key": k, "size_bytes": path.stat().st_size} for k, path in BUILTIN_DATASETS.items()]

    @app.post("/tokenizer/preview")
    def tokenizer_preview(body: PreviewBody):
        tok = _train_tokenizer(load_text(body.source), body.kind, body.vocab_size)
        return {"tokens": tok.tokens(body.text), "ids": tok.encode(body.text), "vocab_size": tok.vocab_size}

    @app.post("/runs")
    def create_run(body: CreateRunBody):
        text = load_text(body.source)
        tok = _train_tokenizer(text, body.tokenizer.kind, body.tokenizer.vocab_size)

        preset = None
        if body.preset is not None:
            if body.preset not in PRESETS:
                raise ApiError(400, f"Unknown model size '{body.preset}'.")
            preset = PRESETS[body.preset]
        if preset is None and body.model is None:
            raise ApiError(400, "Choose a model size (preset) or give custom model settings.")
        cfg = preset.model_config(tok.vocab_size) if preset else None
        if body.model is not None:
            cfg = ModelConfig(vocab_size=tok.vocab_size, **body.model.model_dump())
        if cfg.n_embd % cfg.n_head != 0:
            raise ApiError(400, "The embedding size must be divisible by the number of heads.")

        train = dict(body.train)
        train.setdefault("batch_size", preset.batch_size if preset else 16)
        train.setdefault("max_steps", suggested_steps(cfg, train["batch_size"]))
        try:
            tc = TrainConfig.from_dict(train)
        except TypeError as exc:
            raise ApiError(400, f"Invalid training settings: {exc}") from None

        fit = assess(cfg, hw(), tc.batch_size)
        if fit.status == "too_big":
            raise ApiError(400, f"This model is too big for this machine: {fit.reason}.")

        prepare(text, tok, cfg.block_size)  # surface data problems now, not at start
        run = store.create(
            body.name,
            {
                "source": body.source,
                "preset": body.preset,
                "tokenizer": {"kind": tok.kind, "vocab_size": tok.vocab_size},
                "model": cfg.to_dict(),
                "train": tc.to_dict(),
                "fit": fit.to_dict(),
            },
        )
        tok.save(run.dir / "tokenizer.json")
        return run.summary()

    @app.get("/runs")
    def list_runs():
        return [r.summary() for r in store.list()]

    @app.get("/runs/{run_id}")
    def run_detail(run_id: str):
        run = get_run(run_id)
        return {**run.summary(), "metrics": run.metrics(), "samples": run.samples()}

    @app.post("/runs/{run_id}/start")
    def start_run(run_id: str):
        run = get_run(run_id)
        if manager.busy():
            raise ApiError(409, "Another run is already training. Stop it first.")
        if run.status == "finished":
            raise ApiError(409, "This run has already finished.")
        s = run.settings
        tok = load_tokenizer(run.dir / "tokenizer.json")
        cfg = ModelConfig.from_dict(s["model"])
        train_ids, val_ids = prepare(load_text(s["source"]), tok, cfg.block_size)
        trainer = Trainer(run, cfg, TrainConfig.from_dict(s["train"]), tok, train_ids, val_ids, hw().device)
        manager.start(trainer)
        return {"status": "running"}

    @app.post("/runs/{run_id}/stop")
    def stop_run(run_id: str):
        get_run(run_id)
        if not manager.stop(run_id):
            raise ApiError(409, "This run is not training.")
        return {"status": "stopping"}

    @app.post("/runs/{run_id}/generate")
    def generate(run_id: str, body: GenerateBody):
        run = get_run(run_id)
        if not run.checkpoint_path.exists():
            raise ApiError(400, "This run has no trained model yet. Train it first.")
        mtime = run.checkpoint_path.stat().st_mtime
        cached = model_cache.get(run_id)
        if cached is None or cached[0] != mtime:
            ckpt = run.load_checkpoint()
            model = GPT(ModelConfig.from_dict(ckpt["model_cfg"]))
            model.load_state_dict(ckpt["model"])
            model.to(hw().device).eval()
            model_cache[run_id] = (mtime, model)
        model = model_cache[run_id][1]
        tok = load_tokenizer(run.dir / "tokenizer.json")
        start = tok.encode(body.prompt) or tok.encode("\n")[:1] or [0]
        idx = torch.tensor([start], dtype=torch.long, device=hw().device)
        out = model.generate(idx, body.max_new_tokens, temperature=body.temperature, top_k=body.top_k)
        new_text = tok.decode(out[0, len(start) :].tolist())
        return {"text": body.prompt + new_text}

    @app.websocket("/runs/{run_id}/events")
    async def events(ws: WebSocket, run_id: str):
        await ws.accept()
        q: asyncio.Queue = asyncio.Queue()
        manager.subscribe(run_id, asyncio.get_running_loop(), q)
        try:
            while True:
                await ws.send_json(await q.get())
        except WebSocketDisconnect:
            pass
        finally:
            manager.unsubscribe(run_id, q)

    return app

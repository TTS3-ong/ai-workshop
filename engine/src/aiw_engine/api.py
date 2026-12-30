"""Local HTTP + WebSocket API used by the desktop app. Listens on 127.0.0.1 only."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import hmac
import math
import shutil
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Callable, Literal
from urllib.parse import parse_qs

import torch
from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import AfterValidator, BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import __version__, memory
from .arithmetic import ARITHMETIC_DATASETS
from .benchmark import estimate_duration, suggested_steps
from .chat import (
    END,
    EVERYDAY_SETS,
    ChatExamples,
    chat_prompt,
    clean_for_chat,
    drop_unknown,
    list_chat_datasets,
    load_conversations,
    notes_for,
    readable,
    recent,
    render,
    room_for_prompt,
    sample_prompts,
    write_reply,
)
from .grow import grow_state, growth_problem
from .data import BUILTIN_DATASETS, CleanOptions, DataError, clean_text, list_datasets, load_text, prepare
from .hardware import HardwareInfo, probe
from .model import GPT, ModelConfig, stream_tokens
from .models import Models
from .practice import BOT_TEST, CHAT_TRIES, TRIES, ChatTasks, PracticeTrainer, Sums, Writer, rows_that_fit, written_at_once
from .openmodels import (
    OPEN_MODELS,
    OpenModelMissing,
    file_url,
    is_downloaded,
    load_open_model,
    open_block_size,
    open_tokenizer,
)
from .runs import Run, RunStore
from .gguf_export import export_gguf
from .hf_export import export_hf
from .share import ShareError, export_aiw, import_aiw
from .sizing import PRESETS, assess, count_params, estimate_memory, fit_for
from .tokenizers import BPETokenizer, CharTokenizer, Tokenizer, load_tokenizer
from .train import OOM_SUGGESTION, Trainer, TrainConfig, _is_oom, pretrain_trainer

DEFAULT_BPE_VOCAB = 4096
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]
SHUTDOWN_TIMEOUT = 60  # seconds to wait for a running job to checkpoint on close


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        self.status = status
        self.message = message


def json_safe(obj: Any) -> Any:
    """Replace NaN/inf (not valid JSON) with None, recursively."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


# --- request bodies -----------------------------------------------------------
TokenizerKind = Literal["char", "bpe"]
VocabSize = Field(default=None, ge=256, le=65536)


class CleanSpec(BaseModel):
    lowercase: bool = False
    collapse_whitespace: bool = False
    ascii_only: bool = False

    def options(self) -> CleanOptions:
        return CleanOptions(self.lowercase, self.collapse_whitespace, self.ascii_only)


class TokenizerSpec(BaseModel):
    kind: TokenizerKind = "char"
    vocab_size: int | None = VocabSize


def _tidy_source(source: str | list[str]) -> str | list[str]:
    """The same text only once, and a single text as a plain string (as runs have always kept it)."""
    if isinstance(source, str):
        return source
    source = list(dict.fromkeys(source))
    return source[0] if len(source) == 1 else source


_SourceName = Annotated[str, Field(min_length=1)]
#: What a model learns from: a built-in text, a file or a folder, or several of them.
Source = Annotated[
    _SourceName | Annotated[list[_SourceName], Field(min_length=1, max_length=100)], AfterValidator(_tidy_source)
]


class PreviewBody(BaseModel):
    source: Source
    kind: TokenizerKind = "char"
    vocab_size: int | None = VocabSize
    text: str = Field(max_length=10_000)
    clean: CleanSpec = CleanSpec()


class DatasetPreviewBody(BaseModel):
    source: Source
    clean: CleanSpec = CleanSpec()


class ModelSpec(BaseModel):
    n_layer: int = Field(ge=1, le=96)
    n_head: int = Field(ge=1, le=128)
    n_embd: int = Field(ge=8, le=8192)
    block_size: int = Field(ge=8, le=8192)


class AssessBody(BaseModel):
    model: ModelSpec
    vocab_size: int = Field(ge=2, le=65536)
    batch_size: int = Field(ge=1, le=4096)


class TrainSpec(BaseModel):
    max_steps: int | None = Field(default=None, ge=1, le=10_000_000)
    batch_size: int | None = Field(default=None, ge=1, le=4096)
    learning_rate: float | None = Field(default=None, gt=0, le=1)
    eval_every: int | None = Field(default=None, ge=1)
    eval_batches: int | None = Field(default=None, ge=1, le=1000)
    sample_every: int | None = Field(default=None, ge=1)
    sample_tokens: int | None = Field(default=None, ge=1, le=2000)
    checkpoint_every: int | None = Field(default=None, ge=1)
    warmup_steps: int | None = Field(default=None, ge=0)
    seed: int | None = None


class CreateRunBody(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    source: Source
    tokenizer: TokenizerSpec = TokenizerSpec()
    preset: str | None = None
    model: ModelSpec | None = None
    train: TrainSpec = TrainSpec()
    clean: CleanSpec = CleanSpec()


class UpgradeBody(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    preset: str | None = None
    model: ModelSpec | None = None
    train: TrainSpec = TrainSpec()


class GenerateBody(BaseModel):
    prompt: str = Field(default="", max_length=10_000)
    max_new_tokens: int = Field(default=200, ge=1, le=2000)
    temperature: float = Field(default=1.0, gt=0, le=10)
    top_k: int | None = Field(default=None, ge=1)


class PathBody(BaseModel):
    path: str = Field(min_length=1, max_length=4096)


class FinetuneBody(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    dataset: str = Field(min_length=1)
    train: TrainSpec = TrainSpec()


class PracticeBody(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    tasks: Literal["sums", "chat"] = "sums"
    train: TrainSpec = TrainSpec()


class ChatPreviewBody(BaseModel):
    source: str = Field(min_length=1)
    run_id: str | None = None  # use this run's tokenizer and context ...
    open_model: str | None = None  # ... or this open model's


class MessageBody(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=10_000)


class BotTestBody(BaseModel):
    skill: str = Field(min_length=1, max_length=100)


class ForgetBody(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


class ChatBody(BaseModel):
    messages: list[MessageBody] = Field(min_length=1, max_length=2000)
    max_new_tokens: int = Field(default=200, ge=1, le=1000)
    temperature: float = Field(default=0.8, gt=0, le=10)
    top_k: int | None = Field(default=40, ge=1)


# Answering and following instructions are new skills for a model that only ever continued text. With many varied
# conversations it can learn them with big nudges; with few it would only learn them by heart.
EVERYDAY_LR, EVERYDAY_STEPS = 6e-4, 4500
# A bot that learned them already would lose some of what it can: after 900 steps of 16 conversations, a Medium that had
# 358 of 400 right in the bot test had 333. With smaller nudges it had 350, and it learned the new facts just as well.
EVERYDAY_AGAIN_LR, EVERYDAY_AGAIN_EXAMPLES = 2e-4, 900 * 16


def finetune_train(train: TrainSpec, conversations: int, lr: float, batch_size: int, most_steps: int = 2000) -> TrainConfig:
    """Fine-tuning settings: the user's values, with the plan's defaults for the rest."""
    t = train.model_dump(exclude_none=True)
    t.setdefault("learning_rate", lr)
    t.setdefault("batch_size", batch_size)
    t.setdefault("max_steps", min(most_steps, max(100, round(3 * conversations / t["batch_size"]))))
    t.setdefault("warmup_steps", min(100, t["max_steps"] // 10))
    return TrainConfig.from_dict(t)


# --- helpers ------------------------------------------------------------------
def _train_tokenizer(text: str, kind: str, vocab_size: int | None) -> Tokenizer:
    if kind == "char":
        return CharTokenizer.train(text)
    return BPETokenizer.train(text, vocab_size or DEFAULT_BPE_VOCAB)


def _each(source: str | list[str]) -> tuple[str, ...]:
    return (source,) if isinstance(source, str) else tuple(source)


def _worked_steps(source: str | list[str] | None) -> bool | None:
    """Whether a model trained on `source` practises sums with worked steps; None if it never read any sums.

    A model that read both kinds practises with worked steps, which make a right answer easier.
    """
    kinds = _sums_read(source)
    return any(kinds) if kinds else None


def _sums_read(source: str | list[str] | None) -> list[bool]:
    """The kinds of sums among the texts: with worked steps (True) or without."""
    return [ARITHMETIC_DATASETS[s] for s in _each(source or []) if s in ARITHMETIC_DATASETS]


def _knows_sums(settings: dict) -> bool:
    """Whether a model can practise sums: it read them, and fine-tuning did not make it forget them."""
    kind = settings.get("kind", "pretrain")
    # A chat model without this note was fine-tuned by an engine before 0.4.8, on conversations alone.
    if not settings.get("keeps_sums", kind != "chat"):
        return False
    return kind != "open" and _worked_steps(settings.get("source")) is not None


def _knows_chat_tasks(settings: dict) -> bool:
    """Whether a model can practise chat tasks: it was fine-tuned on the conversations they come from."""
    return settings.get("kind") in ("chat", "practice") and settings.get("dataset") in EVERYDAY_SETS


def _fingerprint(source: str | list[str]) -> tuple:
    """Changes when the text behind a source changes (for the one-entry caches)."""
    if not isinstance(source, str):
        return tuple(_fingerprint(one) for one in source)
    if source in ARITHMETIC_DATASETS:
        return ("generated",)  # the same text every time
    path = BUILTIN_DATASETS.get(source) or Path(source).expanduser()
    try:
        if path.is_dir():
            return tuple(sorted((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in path.rglob("*.txt")))
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return ()


def _free_gpu_cache() -> None:
    with contextlib.suppress(Exception):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    with contextlib.suppress(Exception):
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


class OriginGuard:
    """Reject requests sent by web pages (they carry an Origin header).

    Binding to 127.0.0.1 keeps other computers out, but a web page open in the
    user's own browser could still send requests to localhost. The desktop
    app's own requests either carry no Origin or one listed in allowed_origins.
    """

    def __init__(self, app, allowed_origins: tuple[str, ...]):
        self.app = app
        self.allowed = set(allowed_origins)

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            origin = dict(scope.get("headers") or []).get(b"origin")
            if origin is not None and origin.decode("latin-1") not in self.allowed:
                if scope["type"] == "http":
                    response = JSONResponse({"error": "Requests from web pages are not allowed."}, status_code=403)
                    await response(scope, receive, send)
                else:
                    await send({"type": "websocket.close", "code": 1008})
                return
        await self.app(scope, receive, send)


class TokenGuard:
    """Require the per-launch secret token on every request.

    HTTP: header X-AIW-Token. WebSocket: query ?token= (browsers' WebSocket API
    can't set headers). Only the desktop app knows the token.
    """

    def __init__(self, app, token: str):
        self.app = app
        self.token = token.encode()

    def _ok(self, value: bytes | None) -> bool:
        return value is not None and hmac.compare_digest(value, self.token)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            if not self._ok(dict(scope.get("headers") or []).get(b"x-aiw-token")):
                response = JSONResponse({"error": "Missing or wrong engine token."}, status_code=401)
                await response(scope, receive, send)
                return
        elif scope["type"] == "websocket":
            query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
            token = query.get("token", [None])[0]
            if not self._ok(token.encode() if token is not None else None):
                await send({"type": "websocket.close", "code": 1008})
                return
        await self.app(scope, receive, send)


def release_device_memory() -> None:
    """Give the memory a finished or paused job used on the graphics card back to other programs."""
    gc.collect()
    with contextlib.suppress(Exception):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()


class TrainingManager:
    """Runs at most one training job (or speed test) at a time."""

    def __init__(self) -> None:
        self.lock = threading.Lock()  # protects subscribers
        self.device_lock = threading.Lock()  # held while starting training or benchmarking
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
        event = json_safe(event)
        with self.lock:
            subs = list(self.subscribers.get(run_id, []))
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, event)
            except RuntimeError:  # that client's event loop is gone
                pass

    def start(self, trainer: Trainer) -> None:
        """Caller must hold device_lock and have checked busy()."""
        run_id = trainer.run.id
        self.stop_event = threading.Event()
        stop = self.stop_event
        job = [trainer]  # the thread drops it when the job ends, so its memory can be freed
        del trainer

        def work() -> None:
            job.pop().run_loop(lambda e: self.broadcast(run_id, e), stop.is_set)
            release_device_memory()

        self.run_id = run_id
        self.thread = threading.Thread(target=work, name=f"train-{run_id}", daemon=True)
        self.thread.start()

    def stop(self, run_id: str) -> bool:
        if self.busy() and self.run_id == run_id:
            self.stop_event.set()
            return True
        return False

    def shutdown(self, timeout: float) -> None:
        """Stop the running job through its normal (checkpointing) stop path."""
        if self.busy():
            self.stop_event.set()
            self.thread.join(timeout)


# --- app ------------------------------------------------------------------------
def create_app(
    data_dir: Path,
    allowed_origins: tuple[str, ...] = (),
    token: str | None = None,
    on_shutdown: Callable[[], None] | None = None,
    memory_fraction: float = 1.0,
) -> FastAPI:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    store = RunStore(data_dir / "runs")
    manager = TrainingManager()

    # A run still marked "running" was interrupted (crash or forced close).
    for run in store.list():
        if run.status == "running":
            run.set_status("paused")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await asyncio.to_thread(manager.shutdown, SHUTDOWN_TIMEOUT)

    app = FastAPI(title="AI Workshop Engine", version=__version__, lifespan=lifespan)
    if token:
        app.add_middleware(TokenGuard, token=token)
    app.add_middleware(OriginGuard, allowed_origins=tuple(allowed_origins))
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)
    app.state.data_dir = str(data_dir)
    app.state.token = token
    app.state.request_shutdown = on_shutdown or (lambda: None)
    hw_cache: dict[str, HardwareInfo] = {"hw": probe(data_dir)}
    # At most one model kept for text generation: run_id -> (checkpoint signature, device, model)
    model_cache: dict[str, tuple[tuple[int, int], str, GPT]] = {}
    app.state.model_cache = model_cache
    app.state.store = store
    model_load_lock = threading.Lock()
    app.state.manager = manager

    # One-entry caches, so live previews don't reload text or retrain BPE on every keystroke.
    text_cache: dict[tuple, tuple[str, ...]] = {}
    tok_cache: dict[tuple, Tokenizer] = {}
    # The newest new run's token ids: it is usually started right after it was made, which then needn't redo them.
    prepared: dict[str, tuple[tuple, tuple]] = {}
    app.state.prepared = prepared

    def texts_for(source: str | list[str], clean: CleanSpec) -> tuple[str, ...]:
        """The cleaned text of every source."""
        key = (_each(source), clean.options(), _fingerprint(source))
        if key not in text_cache:
            texts = tuple(clean_text(load_text(one), clean.options()) for one in _each(source))
            text_cache.clear()
            text_cache[key] = texts
        return text_cache[key]

    def tokenizer_for(source: str | list[str], clean: CleanSpec, kind: str, vocab_size: int | None) -> Tokenizer:
        key = (_each(source), clean.options(), _fingerprint(source), kind, vocab_size)
        if key not in tok_cache:
            tok = _train_tokenizer("\n".join(texts_for(source, clean)), kind, vocab_size)
            tok_cache.clear()
            tok_cache[key] = tok
        return tok_cache[key]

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

    @app.exception_handler(OpenModelMissing)
    async def _open_model_missing(_: Request, exc: OpenModelMissing):
        return JSONResponse({"error": "Download this model first."}, status_code=400)

    @app.exception_handler(DataError)
    async def _data_error(_: Request, exc: DataError):
        return JSONResponse({"error": str(exc)}, status_code=400)

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__}

    @app.post("/shutdown")
    def shutdown():
        """Ask the engine to exit. A running job is stopped and checkpointed first."""
        app.state.request_shutdown()
        return {"status": "shutting_down"}

    @app.get("/hardware")
    def hardware():
        hw_cache["hw"] = probe(data_dir)
        return hw().to_dict()

    @app.get("/presets")
    def presets(vocab_size: int = Query(default=8192, ge=2, le=65536)):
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
                    "fit": assess(cfg, hw(), p.batch_size, memory_fraction).to_dict(),
                    "suggested_steps": suggested_steps(cfg, p.batch_size),
                    "n_layer": p.n_layer,
                    "n_head": p.n_head,
                    "n_embd": p.n_embd,
                }
            )
        return out

    @app.post("/presets/{key}/benchmark")
    def benchmark(key: str, vocab_size: int = Query(default=8192, ge=2, le=65536)):
        if key not in PRESETS:
            raise ApiError(404, f"Unknown model size '{key}'.")
        p = PRESETS[key]
        cfg = p.model_config(vocab_size)
        fit = assess(cfg, hw(), p.batch_size, memory_fraction)
        if fit.status == "too_big":
            # Never run real steps for a size that could freeze the computer.
            return {
                "seconds_per_step": None,
                "steps": suggested_steps(cfg, p.batch_size),
                "total_seconds": None,
                "fit": fit.to_dict(),
            }
        wait_for_ending_run()
        if not manager.device_lock.acquire(blocking=False):
            raise ApiError(409, "The GPU/CPU is busy. Try again in a moment.")
        try:
            if manager.busy():
                raise ApiError(409, "A training run is in progress. Stop it before measuring speed.")
            model_cache.clear()
            d = estimate_duration(cfg, p.batch_size, hw().device)
        finally:
            manager.device_lock.release()
            _free_gpu_cache()
        return json_safe({**d, "fit": fit.to_dict()})

    @app.get("/datasets")
    def datasets():
        return list_datasets(data_dir)

    @app.post("/datasets/preview")
    def dataset_preview(body: DatasetPreviewBody):
        texts = texts_for(body.source, body.clean)
        text = "\n".join(texts)
        # Several texts share the sheet: a shorter beginning of each.
        shown = 1000 if len(texts) == 1 else 250
        return {
            "chars": len(text),
            "lines": text.count("\n") + 1,
            "distinct_chars": len(set(text)),
            "size_bytes": len(text.encode("utf-8")),
            "previews": [{"source": one, "text": t[:shown]} for one, t in zip(_each(body.source), texts)],
        }

    @app.post("/models/assess")
    def assess_model(body: AssessBody):
        cfg = ModelConfig(vocab_size=body.vocab_size, **body.model.model_dump())
        if cfg.n_embd % cfg.n_head != 0:
            raise ApiError(400, "The embedding size must be divisible by the number of heads.")
        fit = assess(cfg, hw(), body.batch_size, memory_fraction)
        return {
            "params": count_params(cfg),
            "fit": fit.to_dict(),
            "suggested_steps": suggested_steps(cfg, body.batch_size),
        }

    @app.post("/tokenizer/preview")
    def tokenizer_preview(body: PreviewBody):
        tok = tokenizer_for(body.source, body.clean, body.kind, body.vocab_size)
        return {"tokens": tok.tokens(body.text), "ids": tok.encode(body.text), "vocab_size": tok.vocab_size}

    @app.post("/runs")
    def create_run(body: CreateRunBody):
        texts = texts_for(body.source, body.clean)
        tok = tokenizer_for(body.source, body.clean, body.tokenizer.kind, body.tokenizer.vocab_size)

        preset = None
        if body.preset is not None:
            if body.preset not in PRESETS:
                raise ApiError(400, f"Unknown model size '{body.preset}'.")
            preset = PRESETS[body.preset]
        if preset is None and body.model is None:
            raise ApiError(400, "Choose a model size (preset) or give custom model settings.")
        if body.model is not None:
            cfg = ModelConfig(vocab_size=tok.vocab_size, **body.model.model_dump())
        else:
            cfg = preset.model_config(tok.vocab_size)
        if cfg.n_embd % cfg.n_head != 0:
            raise ApiError(400, "The embedding size must be divisible by the number of heads.")

        train = body.train.model_dump(exclude_none=True)
        if "batch_size" not in train:
            train["batch_size"] = preset.batch_size if preset else 16
        if "max_steps" not in train:
            train["max_steps"] = suggested_steps(cfg, train["batch_size"])
        tc = TrainConfig.from_dict(train)

        fit = assess(cfg, hw(), tc.batch_size, memory_fraction)
        if fit.status == "too_big":
            raise ApiError(400, f"This model is too big for this machine: {fit.reason}.")

        ids = prepare(texts, tok, cfg.block_size)  # surface data problems now, not at start
        run = store.create(
            body.name,
            {
                "kind": "pretrain",
                "source": body.source,
                "preset": body.preset,
                "tokenizer": {"kind": tok.kind, "vocab_size": tok.vocab_size},
                "model": cfg.to_dict(),
                "train": tc.to_dict(),
                "fit": fit.to_dict(),
                "clean": body.clean.model_dump(),
            },
        )
        tok.save(run.dir / "tokenizer.json")
        prepared.clear()
        prepared[run.id] = (_fingerprint(body.source), ids)
        return run.summary()

    bot_test_lock = threading.Lock()  # one skill at a time: each adds its score to the same file
    memory_lock = threading.Lock()  # two chats with the same model side by side change the same notes

    def listed(run, models: Models | None = None) -> dict:
        """A run's summary plus what the app shows about its size and the model it belongs to."""
        s = run.summary()
        models = models or Models(store)
        model = models.id_of[run.id]
        preset = PRESETS.get(s["settings"].get("preset") or "")
        try:
            params = count_params(ModelConfig.from_dict(s["settings"]["model"]))
        except (KeyError, TypeError):
            params = None
        kind = s["settings"].get("kind", "pretrain")
        out = {**s, "kind": kind, "size_name": preset.name if preset else None, "params": params}
        out |= {"model_id": model, "model_name": models.name(model), "in_use": models.in_use(model) == run.id}
        # Projects: a model trained on text is version 1 of its own project, unless it grew out of another one.
        pretrain = kind == "pretrain"
        out["project"] = s["settings"].get("project", run.id) if pretrain else None
        out["version"] = s["settings"].get("version", 1) if pretrain else None
        out["grown_from"] = s["settings"].get("grown_from")
        losses = [m["val_loss"] for m in run.metrics() if m.get("val_loss") is not None]
        out["val_loss"] = losses[-1] if losses else None
        if kind == "open":
            m = OPEN_MODELS.get(s["settings"].get("open_model") or "")
            out["size_name"], out["params"] = (m.name, m.params) if m else (None, None)
        if kind in ("chat", "practice"):
            try:
                out["parent_name"] = store.get(s["settings"]["parent"]).name
            except (KeyError, TypeError):
                out["parent_name"] = None
        return out

    @app.get("/runs")
    def list_runs():
        models = Models(store)
        return json_safe([listed(r, models) for r in models.runs])  # a diverged run's loss can be NaN

    @app.get("/runs/{run_id}")
    def run_detail(run_id: str):
        run = get_run(run_id)
        return json_safe({**listed(run), "metrics": run.metrics(), "samples": run.samples()})

    def wait_for_ending_run() -> None:
        """A run shows as paused or finished a moment before its trainer thread has freed its memory."""
        if manager.busy() and (manager.stop_event.is_set() or store.get(manager.run_id).status != "running"):
            manager.thread.join(10)

    @app.post("/runs/{run_id}/start")
    def start_run(run_id: str):
        run = get_run(run_id)
        wait_for_ending_run()
        if manager.busy():
            raise ApiError(409, "Another run is already training. Stop it first.")
        if run.status == "finished":
            raise ApiError(409, "This run has already finished.")
        s = run.settings
        kind = s.get("kind", "pretrain")
        tok = load_tokenizer(run.dir / "tokenizer.json")
        tc = TrainConfig.from_dict(s["train"])
        if kind in ("chat", "practice"):
            cfg = ModelConfig.from_dict(s["model"])
            if kind == "chat":
                convs = readable(s["dataset"], load_conversations(s["dataset"], data_dir), tok, s.get("clean"))
                examples = ChatExamples(convs, tok, cfg.block_size, tc.seed,
                                        clean=s.get("clean"), sums=_sums_read(s.get("source")) if s.get("keeps_sums") else None)
            parent = None
            if not run.checkpoint_path.exists():
                try:
                    parent = store.get(s["parent"])
                except KeyError:
                    raise ApiError(400, "The model this run starts from was deleted.") from None
        elif kind == "open":
            key = s["open_model"]
            convs = load_conversations(s["dataset"], data_dir)
            if not is_downloaded(data_dir, key):
                raise OpenModelMissing(key)
        else:
            cfg = ModelConfig.from_dict(s["model"])
            mark, ids = prepared.pop(run_id, (None, None))
            if ids is None or mark != _fingerprint(s["source"]):
                clean = CleanSpec(**s.get("clean", {})).options()
                ids = prepare([clean_text(load_text(one), clean) for one in _each(s["source"])], tok, cfg.block_size)
            train_ids, val_ids = ids
            parent = None
            if s.get("grown_from") and not run.checkpoint_path.exists():
                try:
                    parent = store.get(s["grown_from"])
                except KeyError:
                    raise ApiError(400, "The model this version grows from was deleted.") from None

        # Checking "busy" and starting must happen as one step, or two quick
        # clicks could start two trainers.
        if not manager.device_lock.acquire(blocking=False):
            raise ApiError(409, "Another run is starting or the speed test is running.")
        try:
            if manager.busy():
                raise ApiError(409, "Another run is already training. Stop it first.")
            model_cache.clear()  # give the memory of the chat model back to training
            _free_gpu_cache()
            try:
                if kind == "chat":
                    torch.manual_seed(tc.seed)
                    model = GPT(cfg)
                    if parent is not None:  # start from the parent's weights; a resume loads this run's own
                        model.load_state_dict(parent.load_checkpoint()["model"])
                    trainer = Trainer(
                        run, tc, tok, model, examples, hw().device, ckpt_meta={"model_cfg": cfg.to_dict()},
                        sample_prompts=sample_prompts(convs, tok, tc.seed, s.get("clean")),
                        sample_stop=END,
                    )
                elif kind == "practice":
                    torch.manual_seed(tc.seed)
                    model = GPT(cfg)
                    if parent is not None:  # start from the parent's weights; a resume loads this run's own
                        model.load_state_dict(parent.load_checkpoint()["model"])
                    chat = s.get("tasks") == "chat"
                    tasks = ChatTasks(tok, s.get("clean"), bool(s.get("memory"))) if chat else Sums(bool(_worked_steps(s["source"])), s.get("clean"))
                    trainer = PracticeTrainer(
                        run, tc, tok, model, hw().device, tasks=tasks, tries=CHAT_TRIES if chat else TRIES,
                        rows_at_once=s.get("rows_at_once"), ckpt_meta={"model_cfg": cfg.to_dict()},
                    )
                elif kind == "open":
                    model, _ = load_open_model(data_dir, key)
                    examples = ChatExamples(convs, tok, model.block_size, tc.seed)
                    trainer = Trainer(
                        run, tc, tok, model, examples, hw().device,
                        ckpt_meta={"open_model": key, "block_size": model.block_size},
                        sample_prompts=sample_prompts(convs, tok, tc.seed), sample_stop=END,
                    )
                else:
                    model = None
                    if parent is not None:  # an upgrade starts grown from the old version; a resume loads its own
                        torch.manual_seed(tc.seed)
                        model = GPT(cfg)
                        old = ModelConfig.from_dict(parent.settings["model"])
                        model.load_state_dict(grow_state(parent.load_checkpoint()["model"], old, cfg, tc.seed))
                    trainer = pretrain_trainer(run, cfg, tc, tok, train_ids, val_ids, hw().device, model)
            except Exception as exc:
                if _is_oom(exc):
                    _free_gpu_cache()
                    raise ApiError(409, f"Not enough memory to load this model. {OOM_SUGGESTION}") from None
                raise
            run.set_status("running")  # before the thread starts: from here on, any other status means it is ending
            manager.start(trainer)
        finally:
            manager.device_lock.release()
        return {"status": "running"}

    @app.post("/runs/{run_id}/stop")
    def stop_run(run_id: str):
        get_run(run_id)
        if not manager.stop(run_id):
            raise ApiError(409, "This run is not training.")
        return {"status": "stopping"}

    @app.post("/runs/{run_id}/finish")
    def finish_run(run_id: str):
        """End a paused run early: it keeps its last checkpoint and can no longer train."""
        run = get_run(run_id)
        if manager.busy() and manager.run_id == run_id and manager.stop_event.is_set():
            manager.thread.join(10)  # paused, but the trainer thread is still finishing up
        if manager.busy() and manager.run_id == run_id:
            raise ApiError(409, "This run is training. Pause it first.")
        if not run.checkpoint_path.exists():
            raise ApiError(400, "This run has no trained model yet. Train it first.")
        run.set_status("finished")
        return run.summary()

    def exportable(run_id: str) -> Run:
        run = get_run(run_id)
        if manager.busy() and manager.run_id == run_id and run.status != "running":
            manager.thread.join(10)  # stopped or finished, but the trainer thread is still finishing up
        if manager.busy() and manager.run_id == run_id:
            raise ApiError(409, "This run is training. Pause it first.")
        if not run.checkpoint_path.exists():
            raise ApiError(400, "This run has no trained model yet. Train it first.")
        return run

    def not_training(run: Run) -> None:
        if manager.busy() and manager.run_id == run.id and run.status != "running":
            manager.thread.join(10)  # paused or finished, but the trainer thread is still finishing up
        if manager.busy() and manager.run_id == run.id:
            raise ApiError(409, "This run is training. Pause it first.")

    @app.post("/runs/{run_id}/delete")
    def delete_run(run_id: str):
        """Delete one run: a step of a model, with its weights, curves and samples. Not while it is training."""
        run = get_run(run_id)
        not_training(run)
        model_cache.pop(run_id, None)
        with memory_lock:
            Models(store).delete(run)
        return {"deleted": run_id}

    @app.post("/runs/{run_id}/delete-model")
    def delete_model(run_id: str):
        """Delete the whole model a run belongs to: all its steps and its memory."""
        get_run(run_id)
        models = Models(store)
        members = models.members(models.id_of[run_id])
        for run in members:
            not_training(run)
        with memory_lock:
            for run in members:
                model_cache.pop(run.id, None)
                models.delete(run)
        return {"deleted": [r.id for r in members]}

    @app.post("/runs/{run_id}/use")
    def use_run(run_id: str):
        """Go back to this step of a model: Chat uses it, and the next step continues it."""
        run = exportable(run_id)
        Models(store).go_back(run)
        return json_safe(listed(run))

    @app.post("/runs/{run_id}/export")
    def export_run(run_id: str, body: PathBody):
        """Save the run as one .aiw file to share."""
        try:
            export_aiw(exportable(run_id), Path(body.path))
        except OSError as exc:
            raise ApiError(400, f"The file could not be saved: {exc.strerror or exc}") from None
        return {"path": body.path}

    @app.post("/runs/{run_id}/export-hf")
    def export_run_hf(run_id: str, body: PathBody):
        """Save the run as a standard Hugging Face model folder, ready to upload."""
        run = exportable(run_id)
        try:
            export_hf(run, Path(body.path), data_dir)
        except ValueError as exc:
            raise ApiError(400, str(exc)) from None
        except OSError as exc:
            raise ApiError(400, f"The files could not be saved: {exc.strerror or exc}") from None
        return {"path": body.path}

    @app.post("/runs/{run_id}/export-gguf")
    def export_run_gguf(run_id: str, body: PathBody):
        """Save the run as one GGUF file, for LM Studio."""
        run = exportable(run_id)
        try:
            export_gguf(run, listed(run)["model_name"], Path(body.path))
        except ValueError as exc:
            raise ApiError(400, str(exc)) from None
        except OSError as exc:
            raise ApiError(400, f"The file could not be saved: {exc.strerror or exc}") from None
        return {"path": body.path}

    @app.post("/runs/import")
    def import_run(body: PathBody):
        """Add a shared .aiw file as a new, finished run."""
        try:
            run = import_aiw(store, Path(body.path))
        except ShareError as exc:
            raise ApiError(400, str(exc)) from None
        except OSError as exc:
            raise ApiError(400, f"The model could not be added: {exc.strerror or exc}") from None
        key = run.settings.get("open_model") if run.settings.get("kind") == "open" else None
        needs = None
        if key and not is_downloaded(data_dir, key):
            needs = {"key": key, "name": OPEN_MODELS[key].name}
        return json_safe({**listed(run), "needs_model": needs})

    def load_for_generation(run: Run, device: str):
        """The run's model (kept in a one-model cache) and its tokenizer.

        Loads happen one at a time, so two bots compared side by side never load at once.
        """
        with model_load_lock:
            st = run.checkpoint_path.stat()
            sig = (st.st_mtime_ns, st.st_size)
            cached = model_cache.get(run.id)
            if cached is None or cached[0] != sig or cached[1] != device:
                model_cache.clear()
                ckpt = run.load_weights()
                if "open_model" in ckpt:
                    model, _ = load_open_model(data_dir, ckpt["open_model"], ckpt.get("block_size", 512))
                else:
                    model = GPT(ModelConfig.from_dict(ckpt["model_cfg"]))
                model.load_state_dict(ckpt["model"])
                del ckpt
                model.to(device).eval()
                cached = model_cache[run.id] = (sig, device, model)
            return cached[2], load_tokenizer(run.dir / "tokenizer.json")

    def generation_failed(exc: Exception) -> None:
        """Turn a failure while writing text into a clear 409 (the caller re-raises anything else)."""
        model_cache.clear()
        _free_gpu_cache()
        if _is_oom(exc):
            raise ApiError(409, f"Not enough memory to generate text. {OOM_SUGGESTION}") from None
        if isinstance(exc, RuntimeError):
            raise ApiError(
                409, "This model could not write text. If its training diverged, train it again with a lower learning rate."
            ) from None

    def trained(run: Run) -> None:
        if not run.checkpoint_path.exists():
            raise ApiError(400, "This run has no trained model yet. Train it first.")

    def open_model(key: str):
        if key not in OPEN_MODELS:
            raise ApiError(400, f"Unknown open model '{key}'.")
        return OPEN_MODELS[key]

    def run_block_size(run: Run) -> int:
        s = run.settings
        if s.get("kind") == "open":
            return open_block_size(data_dir, s["open_model"])
        return ModelConfig.from_dict(s["model"]).block_size

    def open_fit(m, batch_size: int):
        needed = estimate_memory(m.params, m.n_layer, m.n_embd, m.n_head, m.vocab_size, 512, batch_size, hw().device)
        return fit_for(needed, hw(), memory_fraction)

    def open_batch(m) -> tuple[int, object]:
        """The largest batch size up to 4 at which the model fits, and its fit (batch 1's if none fits)."""
        for batch in (4, 2, 1):
            fit = open_fit(m, batch)
            if fit.status != "too_big":
                return batch, fit
        return 1, fit

    @app.get("/open-models")
    def open_models(batch_size: int | None = Query(default=None, ge=1, le=4096)):
        out = []
        for m in OPEN_MODELS.values():
            batch, fit = (batch_size, open_fit(m, batch_size)) if batch_size else open_batch(m)
            out.append({
                "key": m.key, "name": m.name, "repo": m.repo, "params": m.params, "license": m.license,
                "approx_bytes": m.approx_bytes, "blurb": m.blurb, "downloaded": is_downloaded(data_dir, m.key),
                "batch_size": batch, "fit": fit.to_dict(),
                "files": [{"name": f, "url": file_url(m, f)} for f in m.files],
            })
        return out

    @app.post("/open-models/{key}/runs")
    def create_open_run(key: str, body: FinetuneBody):
        m = open_model(key)
        tok = open_tokenizer(data_dir, key)  # "Download this model first." when files are missing
        convs = load_conversations(body.dataset, data_dir)
        ChatExamples(convs, tok, open_block_size(data_dir, key))  # surface data problems now
        tc = finetune_train(body.train, len(convs), 3e-5, open_batch(m)[0])
        fit = open_fit(m, tc.batch_size)
        if fit.status == "too_big":
            raise ApiError(400, f"This model is too big for this machine: {fit.reason}.")
        run = store.create(
            body.name,
            {
                "kind": "open",
                "open_model": key,
                "dataset": body.dataset,
                "memory": body.dataset in EVERYDAY_SETS,
                "train": tc.to_dict(),
                "fit": fit.to_dict(),
                "tokenizer": {"kind": "bpe", "vocab_size": tok.vocab_size},
            },
        )
        tok.save(run.dir / "tokenizer.json")
        return listed(run)

    @app.get("/chat-datasets")
    def chat_datasets():
        return list_chat_datasets(data_dir)

    @app.post("/chat-datasets/preview")
    def chat_dataset_preview(body: ChatPreviewBody):
        convs = load_conversations(body.source, data_dir)
        clean = None
        if body.open_model is not None:
            open_model(body.open_model)
            tok = open_tokenizer(data_dir, body.open_model)
            block_size = open_block_size(data_dir, body.open_model)
        elif body.run_id is not None:
            run = get_run(body.run_id)
            tok = load_tokenizer(run.dir / "tokenizer.json")
            block_size = run_block_size(run)
            clean = run.settings.get("clean")
        else:
            raise ApiError(400, "Choose a model to preview the conversations with.")
        convs = readable(body.source, convs, tok, clean)
        examples = ChatExamples(convs, tok, block_size, clean=clean)
        shown = [
            [{"text": drop_unknown(clean_for_chat(text, clean), tok)[0], "trained": trained_} for text, trained_ in render(c)]
            for c in convs[:3]
        ]
        return {"conversations": len(convs), "examples": shown, "dropped_chars": examples.dropped_chars,
                "tokens": examples.tokens}

    def upgradable(run: Run) -> ModelConfig:
        if run.settings.get("kind", "pretrain") != "pretrain":
            raise ApiError(400, "Only models trained on text can be upgraded.")
        trained(run)
        return ModelConfig.from_dict(run.settings["model"])

    @app.get("/runs/{run_id}/upgrades")
    def upgrade_choices(run_id: str):
        old = upgradable(get_run(run_id))
        out = []
        for key, p in PRESETS.items():
            cfg = p.model_config(old.vocab_size)
            out.append({
                "key": key,
                "name": p.name,
                "params": count_params(cfg),
                "batch_size": p.batch_size,
                "fit": assess(cfg, hw(), p.batch_size, memory_fraction).to_dict(),
                "suggested_steps": suggested_steps(cfg, p.batch_size),
                "problem": growth_problem(old, cfg),
            })
        return out

    @app.post("/runs/{run_id}/upgrade")
    def upgrade_run(run_id: str, body: UpgradeBody):
        parent = get_run(run_id)
        old = upgradable(parent)
        ps = parent.settings
        preset = None
        if body.preset is not None:
            if body.preset not in PRESETS:
                raise ApiError(400, f"Unknown model size '{body.preset}'.")
            preset = PRESETS[body.preset]
            cfg = preset.model_config(old.vocab_size)
        elif body.model is not None:
            cfg = ModelConfig(vocab_size=old.vocab_size, **body.model.model_dump())
        else:
            raise ApiError(400, "Choose a model size (preset) or give custom model settings.")
        problem = growth_problem(old, cfg)
        if problem:
            raise ApiError(400, problem)

        train = body.train.model_dump(exclude_none=True)
        train.setdefault("batch_size", preset.batch_size if preset else 16)
        train.setdefault("max_steps", suggested_steps(cfg, train["batch_size"]))
        tc = TrainConfig.from_dict(train)
        fit = assess(cfg, hw(), tc.batch_size, memory_fraction)
        if fit.status == "too_big":
            raise ApiError(400, f"This model is too big for this machine: {fit.reason}.")

        project = ps.get("project", parent.id)
        models = Models(store)
        versions = [r["version"] for r in (listed(x, models) for x in models.runs) if r["project"] == project]
        run = store.create(
            body.name,
            {
                "kind": "pretrain",
                "source": ps["source"],
                "preset": body.preset,
                "tokenizer": ps["tokenizer"],
                "model": cfg.to_dict(),
                "train": tc.to_dict(),
                "fit": fit.to_dict(),
                "clean": ps.get("clean", {}),
                "project": project,
                "version": max(versions, default=1) + 1,
                "grown_from": parent.id,
            },
        )
        shutil.copyfile(parent.dir / "tokenizer.json", run.dir / "tokenizer.json")
        return listed(run)

    @app.post("/runs/{run_id}/finetune")
    def finetune(run_id: str, body: FinetuneBody):
        parent = get_run(run_id)
        trained(parent)
        ps = parent.settings
        if ps.get("kind") == "open":
            raise ApiError(400, "Fine-tune open models in the open-model track.")
        tok = load_tokenizer(parent.dir / "tokenizer.json")
        cfg = ModelConfig.from_dict(ps["model"])
        convs = readable(body.dataset, load_conversations(body.dataset, data_dir), tok, ps.get("clean"))
        ChatExamples(convs, tok, cfg.block_size, clean=ps.get("clean"))  # surface data problems now, not at start
        batch = min(int(ps["train"]["batch_size"]), 16)
        lr, most_steps = 1e-4, 2000
        if body.dataset in EVERYDAY_SETS:
            lr, most_steps = EVERYDAY_LR, EVERYDAY_STEPS
            if _knows_chat_tasks(ps):
                lr, most_steps = EVERYDAY_AGAIN_LR, round(EVERYDAY_AGAIN_EXAMPLES / (body.train.batch_size or batch))
        tc = finetune_train(body.train, len(convs), lr, batch, most_steps)
        fit = assess(cfg, hw(), tc.batch_size, memory_fraction)
        if fit.status == "too_big":
            raise ApiError(400, f"This model is too big for this machine: {fit.reason}.")
        run = store.create(
            body.name,
            {
                "kind": "chat",
                "parent": parent.id,
                "family": family(parent),
                "dataset": body.dataset,
                "source": ps.get("source"),
                "keeps_sums": _knows_sums(ps),
                "memory": body.dataset in EVERYDAY_SETS,  # its conversations teach how to use notes
                "preset": ps.get("preset"),
                "tokenizer": ps.get("tokenizer"),
                "model": ps["model"],
                "clean": ps.get("clean", {}),
                "train": tc.to_dict(),
                "fit": fit.to_dict(),
            },
        )
        shutil.copyfile(parent.dir / "tokenizer.json", run.dir / "tokenizer.json")
        return listed(run)

    @app.post("/runs/{run_id}/practice")
    def practice(run_id: str, body: PracticeBody):
        """Reward learning: a new run that practises sums or chat tasks, starting from a model that learned about them."""
        parent = get_run(run_id)
        ps = parent.settings
        chat = body.tasks == "chat"
        if chat and not _knows_chat_tasks(ps):
            raise ApiError(400, "Chat tasks work with models fine-tuned on Everyday chat.")
        if not chat and not _knows_sums(ps):
            raise ApiError(400, "Reward learning works with models trained on an arithmetic dataset.")
        trained(parent)
        cfg = ModelConfig.from_dict(ps["model"])
        t = body.train.model_dump(exclude_none=True)
        t.setdefault("learning_rate", 5e-5 if chat else 3e-6)
        t.setdefault("batch_size", 48 if chat else 8)  # chat tasks differ a lot: it takes many to see what helps
        t.setdefault("max_steps", 200)
        t.setdefault("warmup_steps", min(10, t["max_steps"] // 10))
        tc = TrainConfig.from_dict(t)
        rows, fit = rows_that_fit(cfg, hw(), tc.batch_size * (CHAT_TRIES if chat else TRIES), memory_fraction)
        if fit.status == "too_big":
            raise ApiError(400, f"This model is too big for this machine: {fit.reason}.")
        run = store.create(
            body.name,
            {
                "kind": "practice",
                "parent": parent.id,
                "family": family(parent),
                "source": ps.get("source"),
                "dataset": ps.get("dataset"),
                "tasks": body.tasks,
                "rows_at_once": rows,
                "keeps_sums": _knows_sums(ps),
                "memory": bool(ps.get("memory")),
                "preset": ps.get("preset"),
                "tokenizer": ps.get("tokenizer"),
                "model": ps["model"],
                "clean": ps.get("clean", {}),
                "train": tc.to_dict(),
                "fit": fit.to_dict(),
            },
        )
        shutil.copyfile(parent.dir / "tokenizer.json", run.dir / "tokenizer.json")
        return listed(run)

    def family(run: Run) -> str:
        """The model a run belongs to."""
        return Models(store).id_of[run.id]

    def remembered(run: Run) -> dict:
        has = bool(run.settings.get("memory"))
        return {"available": has, "notes": [n["text"] for n in notes_of(run)] if has else []}

    def notes_of(run: Run) -> list[dict]:
        models = Models(store)
        return models.notes(models.id_of[run.id])

    def save_notes(run: Run, change: Callable[[list[dict]], list[dict]]) -> None:
        with memory_lock:
            models = Models(store)
            model = models.id_of[run.id]
            models.save_notes(model, change(models.notes(model)))

    @app.get("/runs/{run_id}/memory")
    def show_memory(run_id: str):
        """What a model remembers about the user, the same in all its steps. Only bots trained on conversations with notes can use them."""
        return remembered(get_run(run_id))

    @app.post("/runs/{run_id}/memory/forget")
    def forget(run_id: str, body: ForgetBody):
        run = get_run(run_id)
        save_notes(run, lambda notes: [n for n in notes if n["text"] != body.text])
        return remembered(run)

    @app.post("/runs/{run_id}/chat")
    def chat(run_id: str, body: ChatBody):
        run = get_run(run_id)
        trained(run)
        if body.messages[-1].role != "user":
            raise ApiError(400, "The last message must be from the user.")
        device = "cpu" if manager.busy() else hw().device
        history = [m.model_dump() for m in body.messages[:-1]]
        message = body.messages[-1].content
        clean = run.settings.get("clean")
        new = memory.learn(message, history[-1]["content"] if history else "") if run.settings.get("memory") else []
        try:
            model, tok = load_for_generation(run, device)
            room = room_for_prompt(model.block_size, body.max_new_tokens)
            # What the message itself says is not a note yet, but what it corrects is no longer one.
            known = [n for n in memory.updated(notes_of(run), new) if n not in new] if run.settings.get("memory") else []
            notes = notes_for(known, message, tok, room, clean)
            history = recent(history, message, tok, room - len(tok.encode("".join(t for t, _ in render(notes)))))
            prompt = clean_for_chat(chat_prompt(notes + history, message), clean)
            reply = write_reply(model, tok, prompt,
                                body.max_new_tokens, body.temperature, body.top_k, device)
        except Exception as exc:
            generation_failed(exc)
            raise
        if new:
            save_notes(run, lambda notes: memory.updated(notes, new))
        return {"reply": reply}

    def bot_test_of(run: Run) -> tuple[Tokenizer, ChatTasks | None]:
        """The questions a bot can be asked: the kinds from the conversations it was fine-tuned on."""
        tok = load_tokenizer(run.dir / "tokenizer.json")
        if not _knows_chat_tasks(run.settings) or not run.checkpoint_path.exists():
            return tok, None
        try:
            return tok, ChatTasks(tok, run.settings.get("clean"), bool(run.settings.get("memory")))
        except ValueError:
            return tok, None

    def tested(run: Run, tasks: ChatTasks | None) -> dict:
        return {"skills": list(tasks.bot_test) if tasks else [], "questions": BOT_TEST, "right": run.bot_test() if tasks else {}}

    @app.get("/runs/{run_id}/bot-test")
    def show_bot_test(run_id: str):
        """The skills a bot can be tested on, and its scores so far. No skills: the test does not suit this model."""
        run = get_run(run_id)
        return tested(run, bot_test_of(run)[1])

    @app.post("/runs/{run_id}/bot-test")
    def test_bot(run_id: str, body: BotTestBody):
        """Ask a bot all the questions of one skill and keep its score."""
        run = get_run(run_id)
        tok, tasks = bot_test_of(run)
        if tasks is None:
            raise ApiError(400, "The test works with models fine-tuned on Everyday chat.")
        questions = tasks.bot_test.get(body.skill)
        if questions is None:
            raise ApiError(400, "This bot can't be tested on that.")
        with bot_test_lock:
            device = "cpu" if manager.busy() else hw().device
            try:
                mark = run.checkpoint_mark()
                model, _ = load_for_generation(run, device)
                rows, _ = rows_that_fit(model.cfg, hw(), len(questions), memory_fraction)
                writer = Writer(model, tok, tasks.max_test_answer, device, at_once=written_at_once(rows))
                right = sum(writer.right(a, t) for a, t in zip(writer.test(questions), questions))
            except Exception as exc:
                generation_failed(exc)
                raise
            run.save_bot_test({**run.bot_test(), body.skill: right}, mark)
        return tested(run, tasks)

    @app.post("/runs/{run_id}/generate")
    def generate(run_id: str, body: GenerateBody):
        run = get_run(run_id)
        if not run.checkpoint_path.exists():
            raise ApiError(400, "This run has no trained model yet. Train it first.")
        # While training runs, generate on the CPU so we don't take the GPU's memory.
        device = "cpu" if manager.busy() else hw().device
        try:
            model, tok = load_for_generation(run, device)
            start = tok.encode(body.prompt) or tok.encode("\n")[:1] or [0]
            idx = torch.tensor([start], dtype=torch.long, device=device)
            new = list(stream_tokens(model, idx, body.max_new_tokens, body.temperature, body.top_k))
        except Exception as exc:
            generation_failed(exc)
            raise
        return {"text": body.prompt + tok.decode(new)}

    @app.websocket("/runs/{run_id}/events")
    async def events(ws: WebSocket, run_id: str):
        await ws.accept()
        q: asyncio.Queue = asyncio.Queue()
        manager.subscribe(run_id, asyncio.get_running_loop(), q)
        # Also listen for the app hanging up: a paused run sends nothing, and a connection
        # that only notices a close when it next sends would keep the engine from exiting.
        hung_up = asyncio.ensure_future(ws.receive())
        try:
            while True:
                event = asyncio.ensure_future(q.get())
                await asyncio.wait({event, hung_up}, return_when=asyncio.FIRST_COMPLETED)
                if not event.done():
                    event.cancel()
                    break
                await ws.send_json(event.result())
        except WebSocketDisconnect:
            pass
        finally:
            hung_up.cancel()
            manager.unsubscribe(run_id, q)

    return app

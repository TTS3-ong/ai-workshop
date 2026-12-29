"""Share a trained model as one `.aiw` file, and add a shared file as a new run.

The file is a zip with exactly these parts:

    manifest.json   {"format": "aiw-model", "version": 1}; version 2 when it learned from several texts
    run.json        name and settings
    tokenizer.json
    model.pt        the model's weights and description (no optimizer state)
    metrics.jsonl   the loss curves
    samples.jsonl   text the model wrote while training

A shared file comes from someone else, so it is never trusted: only these names are
read, the model is loaded with weights_only=True (plain tensors and values, no code)
and written again by this engine.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import zipfile
from pathlib import Path

import torch

from .model import GPT, ModelConfig
from .openmodels import OPEN_MODELS
from .runs import Run, RunStore
from .tokenizers import tokenizer_from_json

FORMAT = "aiw-model"
VERSION = 2  # the newest version this engine reads
NOT_A_MODEL = "This file is not an AI Workshop model."
TOO_NEW = "This model was made with a newer version of AI Workshop. Update the app to open it."


class ShareError(Exception):
    """A shared file could not be read; the message is for the user."""


def export_aiw(run: Run, path: Path) -> None:
    """Write the run's model, tokenizer, settings, curves and samples to `path`."""
    path = Path(path)
    ckpt = {k: v for k, v in run.load_weights().items() if k != "optimizer"}
    tmp = path.with_name(path.name + ".tmp")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            # Older apps can't read a list of texts: they then say that the app needs an update.
            version = 2 if isinstance(run.settings.get("source"), list) else 1
            z.writestr("manifest.json", json.dumps({"format": FORMAT, "version": version}))
            z.writestr("run.json", json.dumps({"name": run.name, "settings": _without_paths(run.settings)}, indent=2))
            z.writestr("tokenizer.json", (run.dir / "tokenizer.json").read_bytes())
            # Weights hardly compress: store them as they are, which is much faster.
            with z.open(zipfile.ZipInfo("model.pt"), "w", force_zip64=True) as f:
                torch.save(ckpt, f)
            z.writestr("metrics.jsonl", "".join(json.dumps(r) + "\n" for r in run.metrics()))
            z.writestr("samples.jsonl", "".join(json.dumps(r) + "\n" for r in run.samples()))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _json_lines(data: bytes) -> list[dict]:
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    if not all(isinstance(r, dict) and isinstance(r.get("step"), int) for r in rows):
        raise ValueError("bad rows")
    return rows


def _file_name(path: str) -> str:
    return re.split(r"[\\/]", path)[-1]


def _without_paths(settings: dict) -> dict:
    """The settings without the folders on this computer: a file name is all a friend needs to see."""
    out = dict(settings)
    for key in ("source", "dataset"):
        if isinstance(out.get(key), str):
            out[key] = _file_name(out[key])
        elif isinstance(out.get(key), list):
            out[key] = [_file_name(one) for one in out[key]]
    return out


def _is_int(v, low: int = 1) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= low


def _check_settings(settings: dict) -> None:
    """Every setting the engine and the app read has the type they expect."""
    kind = settings.get("kind", "pretrain")
    if kind not in ("pretrain", "chat", "practice", "open"):
        raise ValueError("unknown kind")
    source = settings.get("source")
    if isinstance(source, list) and (not source or not all(isinstance(one, str) for one in source)):
        raise ValueError("source")
    if source is not None and not isinstance(source, (str, list)):
        raise ValueError("source")
    for key in ("preset", "open_model", "parent", "dataset"):
        if settings.get(key) is not None and not isinstance(settings[key], str):
            raise ValueError(key)
    tok = settings.get("tokenizer")
    if not isinstance(tok, dict) or tok.get("kind") not in ("char", "bpe"):
        raise ValueError("tokenizer")
    if tok.get("vocab_size") is not None and not _is_int(tok["vocab_size"]):
        raise ValueError("vocab_size")
    train = settings.get("train")
    if not isinstance(train, dict) or not _is_int(train.get("max_steps")) or not _is_int(train.get("batch_size")):
        raise ValueError("train")
    lr = train.get("learning_rate")
    if lr is not None and (not isinstance(lr, (int, float)) or isinstance(lr, bool)):
        raise ValueError("learning_rate")
    for key in ("clean", "fit"):
        if key in settings and not isinstance(settings[key], dict):
            raise ValueError(key)
    if kind != "open" and not isinstance(settings.get("model"), dict):
        raise ValueError("model")


def _check_model(settings: dict, ckpt: dict, tokenizer: bytes) -> None:
    """The weights and the tokenizer must fit the model the settings describe."""
    tok = tokenizer_from_json(json.loads(tokenizer))
    if settings.get("kind") == "open":
        if settings.get("open_model") not in OPEN_MODELS or ckpt.get("open_model") != settings["open_model"]:
            raise ValueError("unknown open model")
        if tok.kind != "bpe":
            raise ValueError("open models use word pieces")
        return
    cfg = ModelConfig.from_dict(settings["model"])
    if ckpt.get("model_cfg") != cfg.to_dict() or tok.vocab_size > cfg.vocab_size:
        raise ValueError("settings, tokenizer and weights differ")
    # Compare names and shapes only: on the meta device the reference model takes no memory,
    # whatever size the file claims.
    with torch.device("meta"):
        ref = GPT(cfg).state_dict()
    weights = ckpt["model"]
    if set(weights) != set(ref):
        raise ValueError("weights missing or extra")
    for k, t in ref.items():
        w = weights[k]
        if not isinstance(w, torch.Tensor) or not w.is_floating_point() or w.shape != t.shape:
            raise ValueError(f"bad weight {k}")


def import_aiw(store: RunStore, path: Path) -> Run:
    """Add the shared model in `path` as a new, finished run. Raises ShareError."""
    try:
        with zipfile.ZipFile(path) as z:
            manifest = json.loads(z.read("manifest.json"))
            if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
                raise ShareError(NOT_A_MODEL)
            if not isinstance(manifest.get("version"), int) or manifest["version"] > VERSION:
                raise ShareError(TOO_NEW)
            meta = json.loads(z.read("run.json"))
            name, settings = meta["name"], meta["settings"]
            if not isinstance(name, str) or not name.strip() or not isinstance(settings, dict):
                raise ShareError(NOT_A_MODEL)
            tokenizer = z.read("tokenizer.json")
            names = set(z.namelist())
            metrics = _json_lines(z.read("metrics.jsonl")) if "metrics.jsonl" in names else []
            samples = _json_lines(z.read("samples.jsonl")) if "samples.jsonl" in names else []
            ckpt = torch.load(io.BytesIO(z.read("model.pt")), map_location="cpu", weights_only=True)
            if not isinstance(ckpt, dict) or not isinstance(ckpt.get("model"), dict):
                raise ShareError(NOT_A_MODEL)
            _check_settings(settings)
            _check_model(settings, ckpt, tokenizer)
    except ShareError:
        raise
    except Exception:  # noqa: BLE001 - a broken or crafted file of any kind
        raise ShareError(NOT_A_MODEL) from None

    for key in ("parent", "family", "used_at"):
        settings.pop(key, None)  # a model of its own here, whatever it was on the other computer
    run = store.create(name.strip()[:200], settings)
    try:
        (run.dir / "tokenizer.json").write_bytes(tokenizer)
        run.save_checkpoint(ckpt)  # written again by this engine
        for rec in metrics:
            run.append_metric(rec)
        for rec in samples:
            run.append_sample(rec)
        run.set_status("finished")
    except BaseException:
        shutil.rmtree(run.dir, ignore_errors=True)  # no half-made run in the list
        raise
    return run

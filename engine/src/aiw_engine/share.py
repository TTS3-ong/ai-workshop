"""Share a trained model as one `.aiw` file, and add a shared file as a new run.

The file is a zip with exactly these parts:

    manifest.json   {"format": "aiw-model", "version": 1}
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
import zipfile
from pathlib import Path

import torch

from .model import GPT, ModelConfig
from .openmodels import OPEN_MODELS
from .runs import Run, RunStore

FORMAT = "aiw-model"
VERSION = 1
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
            z.writestr("manifest.json", json.dumps({"format": FORMAT, "version": VERSION}))
            z.writestr("run.json", json.dumps({"name": run.name, "settings": run.settings}, indent=2))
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


def _check_model(settings: dict, ckpt: dict) -> None:
    """The weights must fit the model the settings describe."""
    if settings.get("kind") == "open":
        if settings.get("open_model") not in OPEN_MODELS or ckpt.get("open_model") != settings["open_model"]:
            raise ValueError("unknown open model")
    else:
        cfg = ModelConfig.from_dict(settings["model"])
        if ckpt.get("model_cfg") != cfg.to_dict():
            raise ValueError("settings and weights differ")
        GPT(cfg).load_state_dict(ckpt["model"])  # strict: every weight present, every shape right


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
            json.loads(tokenizer)
            names = set(z.namelist())
            metrics = _json_lines(z.read("metrics.jsonl")) if "metrics.jsonl" in names else []
            samples = _json_lines(z.read("samples.jsonl")) if "samples.jsonl" in names else []
            ckpt = torch.load(io.BytesIO(z.read("model.pt")), map_location="cpu", weights_only=True)
            if not isinstance(ckpt, dict) or not isinstance(ckpt.get("model"), dict):
                raise ShareError(NOT_A_MODEL)
            _check_model(settings, ckpt)
    except ShareError:
        raise
    except Exception:  # noqa: BLE001 - a broken or crafted file of any kind
        raise ShareError(NOT_A_MODEL) from None

    run = store.create(name.strip()[:200], settings)
    (run.dir / "tokenizer.json").write_bytes(tokenizer)
    run.save_checkpoint(ckpt)  # written again by this engine
    for rec in metrics:
        run.append_metric(rec)
    for rec in samples:
        run.append_sample(rec)
    run.set_status("finished")
    return run

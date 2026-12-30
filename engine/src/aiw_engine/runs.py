"""Saved training runs: settings, progress curves, text samples and checkpoints.

Layout on disk, one folder per run:
    <root>/<id>/run.json        name, settings, status, created_at
    <root>/<id>/metrics.jsonl   one JSON object per evaluation
    <root>/<id>/samples.jsonl   text the model wrote during training
    <root>/<id>/checkpoint.pt   model + optimizer state to resume from
    <root>/<id>/tokenizer.json
    <root>/<id>/bot_test.json   how many questions of the bot test it got right
    <root>/<id>.memory.json     what a model with a memory knows about the user (see models.py)
"""

from __future__ import annotations

import io
import json
import os
import secrets
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path

import torch

STATUSES = ("created", "running", "paused", "finished", "error")
RETRY_DELAY = 0.1  # seconds; doubled on each retry
RETRIES = 6


def retried(action):
    """The action's result, retried: on Windows a file can't be opened, replaced or deleted
    while another program (our own reader or writer, an antivirus scanner) briefly uses it."""
    for attempt in range(RETRIES):
        try:
            return action()
        except PermissionError:
            if attempt == RETRIES - 1:
                raise
            time.sleep(RETRY_DELAY * 2**attempt)


def write_atomic(path: Path, write) -> None:
    """Write to a temp file, then rename. A crash or full disk never leaves a half file."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        write(tmp)
        retried(lambda: os.replace(tmp, path))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class Run:
    def __init__(self, dir: Path):
        self.dir = Path(dir)
        meta = json.loads(retried(lambda: (self.dir / "run.json").read_text(encoding="utf-8")))
        self.id: str = meta["id"]
        self.name: str = meta["name"]
        self.settings: dict = meta["settings"]
        self.created_at: str = meta["created_at"]
        self._status: str = meta["status"]

    # --- status -----------------------------------------------------------
    @property
    def status(self) -> str:
        return self._status

    def set_status(self, status: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"Unknown status {status!r}")
        self._status = status
        self._write_meta()

    def save_settings(self) -> None:
        self._write_meta()

    def _write_meta(self) -> None:
        meta = {
            "id": self.id,
            "name": self.name,
            "settings": self.settings,
            "created_at": self.created_at,
            "status": self._status,
        }
        write_atomic(self.dir / "run.json", lambda p: p.write_text(json.dumps(meta, indent=2), encoding="utf-8"))

    def summary(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "settings": self.settings,
            "created_at": self.created_at,
            "has_checkpoint": self.checkpoint_path.exists(),
        }

    # --- curves and samples -----------------------------------------------
    def _append(self, file: str, rec: dict) -> None:
        with retried(lambda: open(self.dir / file, "a", encoding="utf-8")) as f:
            f.write(json.dumps(rec) + "\n")

    def _read(self, file: str) -> list[dict]:
        path = self.dir / file
        if not path.exists():
            return []
        return [json.loads(line) for line in retried(lambda: path.read_text(encoding="utf-8")).splitlines() if line.strip()]

    def append_metric(self, rec: dict) -> None:
        self._append("metrics.jsonl", rec)

    def metrics(self) -> list[dict]:
        return self._read("metrics.jsonl")

    def append_sample(self, rec: dict) -> None:
        self._append("samples.jsonl", rec)

    def samples(self) -> list[dict]:
        return self._read("samples.jsonl")

    def truncate_after(self, step: int) -> None:
        """Forget curve points and samples recorded after `step`.

        Used when resuming from a checkpoint: anything logged after that
        checkpoint is about to be trained (and logged) again.
        """
        for file in ("metrics.jsonl", "samples.jsonl"):
            kept = [r for r in self._read(file) if r.get("step", 0) <= step]
            text = "".join(json.dumps(r) + "\n" for r in kept)
            write_atomic(self.dir / file, lambda p, text=text: p.write_text(text, encoding="utf-8"))

    # --- bot test ---------------------------------------------------------
    def bot_test(self) -> dict[str, int]:
        """Right answers of each skill tested so far. Training on makes them out of date."""
        path = self.dir / "bot_test.json"
        if not path.exists() or not self.checkpoint_path.exists():
            return {}
        saved = json.loads(retried(lambda: path.read_text(encoding="utf-8")))
        return saved["right"] if saved["checkpoint"] == self.checkpoint_mark() else {}

    def save_bot_test(self, right: dict[str, int], mark: list[int]) -> None:
        """`mark` is the checkpoint_mark() of the weights that were tested."""
        text = json.dumps({"checkpoint": mark, "right": right})
        write_atomic(self.dir / "bot_test.json", lambda p: p.write_text(text, encoding="utf-8"))

    # --- memory, where engine 0.4.8 kept it -----------------------------------
    def old_memory(self) -> list[dict]:
        path = self.dir / "memory.json"
        return json.loads(retried(lambda: path.read_text(encoding="utf-8"))) if path.exists() else []

    def forget_old_memory(self) -> None:
        retried(lambda: (self.dir / "memory.json").unlink(missing_ok=True))

    # --- checkpoints ------------------------------------------------------
    @property
    def checkpoint_path(self) -> Path:
        return self.dir / "checkpoint.pt"

    def checkpoint_mark(self) -> list[int]:
        """Changes when the checkpoint does."""
        st = self.checkpoint_path.stat()
        return [st.st_mtime_ns, st.st_size]

    def save_checkpoint(self, state: dict) -> None:
        write_atomic(self.checkpoint_path, lambda p: torch.save(state, p))

    def load_checkpoint(self) -> dict | None:
        if not self.checkpoint_path.exists():
            return None
        # Read the bytes in one go, so the file is open only briefly (on Windows an
        # open file blocks the trainer from replacing it).
        data = retried(self.checkpoint_path.read_bytes)
        # weights_only=False: these files are written by this app only.
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)

    def load_weights(self) -> dict:
        """The checkpoint, memory-mapped: only the parts that are used (the model) are read.

        The optimizer state, several times the model's size, stays on disk.
        """
        return retried(lambda: torch.load(self.checkpoint_path, map_location="cpu", weights_only=False, mmap=True))


class RunStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._newest: datetime | None = None

    def create(self, name: str, settings: dict) -> Run:
        now = datetime.now()
        # Windows' clock moves in steps: two runs made within one step still need an order.
        if self._newest is not None and timedelta(0) <= self._newest - now < timedelta(seconds=1):
            now = self._newest + timedelta(microseconds=1)
        self._newest = now
        run_id = f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        d = self.root / run_id
        d.mkdir()
        meta = {
            "id": run_id,
            "name": name,
            "settings": settings,
            "created_at": now.isoformat(timespec="microseconds"),
            "status": "created",
        }
        write_atomic(d / "run.json", lambda p: p.write_text(json.dumps(meta, indent=2), encoding="utf-8"))
        return Run(d)

    def get(self, run_id: str) -> Run:
        d = self.root / run_id
        if "/" in run_id or "\\" in run_id or not retried((d / "run.json").is_file):
            raise KeyError(run_id)
        return Run(d)

    def delete(self, run_id: str) -> None:
        """Remove a run and all its files."""
        d = self.get(run_id).dir
        retried(lambda: shutil.rmtree(d))

    def list(self) -> list[Run]:
        runs = [Run(p.parent) for p in self.root.glob("*/run.json")]
        return sorted(runs, key=lambda r: r.created_at, reverse=True)

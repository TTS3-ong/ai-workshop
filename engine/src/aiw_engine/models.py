"""One model through all its steps.

Training, chat fine-tuning and reward learning each make a run, with its own copy of the weights,
so a step that made the model worse can be undone. To the user these runs are one model: it has one
name and one memory, and the run in use is the newest one, or the one they went back to.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path

from . import memory
from .runs import Run, RunStore, retried, write_atomic

STEPS = ("chat", "practice")  # the kinds of runs that continue another one


def model_id(run: Run, by_id: dict[str, Run]) -> str:
    """The run a model began with. It may have been deleted since."""
    while not run.settings.get("family"):
        parent = run.settings.get("parent") if run.settings.get("kind") in STEPS else None
        if not parent:
            return run.id
        if parent not in by_id:
            return parent
        run = by_id[parent]
    return run.settings["family"]


def _last_used(run: Run) -> str:
    return max(run.settings.get("used_at") or "", run.created_at)


class Models:
    """The saved runs, sorted into models."""

    def __init__(self, store: RunStore):
        self.store = store
        self.runs = store.list()  # newest first
        by_id = {r.id: r for r in self.runs}
        self.id_of = {r.id: model_id(r, by_id) for r in self.runs}

    def members(self, model: str) -> list[Run]:
        return [r for r in self.runs if self.id_of[r.id] == model]

    def name(self, model: str) -> str:
        runs = self.members(model)
        first = next((r for r in runs if r.id == model), None)
        # Without its first run: engines before 0.4.9 called the later ones "Name (chat)" and "Name (practised)".
        return first.name if first else re.sub(r"( \((chat|practised)\))+$", "", runs[-1].name)

    def in_use(self, model: str) -> str:
        """The run that Chat uses and the next step continues."""
        runs = self.members(model)
        trained = [r for r in runs if r.checkpoint_path.exists()]
        return max(trained or runs, key=_last_used).id

    def go_back(self, run: Run) -> None:
        """Use this run from now on, until a newer step is made."""
        latest = max(datetime.fromisoformat(_last_used(r)) for r in self.members(self.id_of[run.id]))
        now = max(datetime.now(), latest + timedelta(microseconds=1))  # a clock can stand still or go back
        run.settings["used_at"] = now.isoformat(timespec="microseconds")
        run.save_settings()

    # --- memory: one for all runs of a model --------------------------------
    def _memory_path(self, model: str) -> Path:
        return self.store.root / f"{model}.memory.json"

    def notes(self, model: str) -> list[dict]:
        path = self._memory_path(model)
        if path.exists():
            return json.loads(retried(lambda: path.read_text(encoding="utf-8")))
        notes: list[dict] = []
        for run in reversed(self.members(model)):  # engine 0.4.8 kept them for each run
            notes = memory.updated(notes, run.old_memory())
        return notes

    def save_notes(self, model: str, notes: list[dict]) -> None:
        write_atomic(self._memory_path(model), lambda p: p.write_text(json.dumps(notes, indent=2), encoding="utf-8"))
        for run in self.members(model):
            run.forget_old_memory()  # or a forgotten note would live on there

    # --- deleting -------------------------------------------------------------
    def delete(self, run: Run) -> None:
        """Delete one run. The others stay one model, and the memory goes with the last of them."""
        model = self.id_of[run.id]
        others = [r for r in self.members(model) if r.id != run.id]
        if others:
            if run.old_memory():
                self.save_notes(model, self.notes(model))
            for r in others:
                if not r.settings.get("family"):
                    r.settings["family"] = model
                    r.save_settings()
        else:
            retried(lambda: self._memory_path(model).unlink(missing_ok=True))
        self.store.delete(run.id)
        self.runs = [r for r in self.runs if r.id != run.id]

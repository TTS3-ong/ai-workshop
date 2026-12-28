from pathlib import Path

import pytest
import torch

from aiw_engine.runs import RunStore


def test_create_get_list(tmp_path):
    s = RunStore(tmp_path)
    a = s.create("a", {"preset": "tiny"})
    b = s.create("b", {})
    assert s.get(a.id).settings == {"preset": "tiny"}
    assert [r.id for r in s.list()] == [b.id, a.id]
    assert s.get(a.id).name == "a" and s.get(a.id).status == "created"


def test_unknown_run_is_keyerror(tmp_path):
    with pytest.raises(KeyError):
        RunStore(tmp_path).get("nope")


def test_metrics_and_samples_persist(tmp_path):
    r = RunStore(tmp_path).create("a", {})
    r.append_metric({"step": 1, "loss": 2.0})
    r.append_sample({"step": 1, "text": "hi"})
    again = RunStore(tmp_path).get(r.id)
    assert again.metrics() == [{"step": 1, "loss": 2.0}]
    assert again.samples() == [{"step": 1, "text": "hi"}]


def test_no_checkpoint_is_none(tmp_path):
    assert RunStore(tmp_path).create("a", {}).load_checkpoint() is None


def test_failed_checkpoint_write_keeps_previous(tmp_path, monkeypatch):
    r = RunStore(tmp_path).create("a", {})
    r.save_checkpoint({"step": 1})

    def boom(*a, **k):
        raise OSError("No space left on device")

    monkeypatch.setattr(torch, "save", boom)
    with pytest.raises(OSError):
        r.save_checkpoint({"step": 2})
    assert r.load_checkpoint()["step"] == 1
    assert not (r.dir / "checkpoint.pt.tmp").exists()


def test_status_roundtrip(tmp_path):
    r = RunStore(tmp_path).create("a", {})
    r.set_status("paused")
    assert RunStore(tmp_path).get(r.id).status == "paused"


def test_checkpoint_replace_retries_on_windows_permission_error(tmp_path, monkeypatch):
    # Review #7: on Windows os.replace fails while another handle has the file open.
    import os

    import aiw_engine.runs as runs

    real_replace, calls = os.replace, []

    def flaky(src, dst):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError(5, "Access is denied")
        real_replace(src, dst)

    r = RunStore(tmp_path).create("a", {})
    monkeypatch.setattr(runs.os, "replace", flaky)
    monkeypatch.setattr(runs, "RETRY_DELAY", 0.001)
    r.save_checkpoint({"step": 7})
    assert r.load_checkpoint()["step"] == 7 and len(calls) == 3


def test_truncate_after_drops_later_rows(tmp_path):
    r = RunStore(tmp_path).create("a", {})
    for s in (0, 10, 20, 30):
        r.append_metric({"step": s})
        r.append_sample({"step": s, "text": "x"})
    r.truncate_after(20)
    assert [m["step"] for m in r.metrics()] == [0, 10, 20]
    assert [m["step"] for m in r.samples()] == [0, 10, 20]


def test_load_weights_does_not_read_the_optimizer_state(tmp_path):
    """Opening a model to chat must not pull the (much larger) optimizer state into memory."""
    import subprocess
    import sys

    import torch

    from aiw_engine.runs import RunStore

    run = RunStore(tmp_path / "runs").create("big", {})
    run.save_checkpoint({"model": {"w": torch.zeros(10)}, "optimizer": {"m": torch.zeros(400 * 2**20 // 4)}})
    script = f"""
import sys
from pathlib import Path
import psutil
import torch
from aiw_engine.runs import RunStore
run = RunStore(Path({str(tmp_path / 'runs')!r})).get({run.id!r})
def most_memory():  # the most bytes this process has used so far
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
before = most_memory()
weights = run.load_weights()["model"]
assert weights["w"].shape == (10,)
print((most_memory() - before) // 1024**2)
"""
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    grown_mb = int(out.stdout.strip().splitlines()[-1])
    assert grown_mb < 100, f"loading the weights grew memory by {grown_mb} MB"


def test_a_locked_file_is_tried_again(tmp_path, monkeypatch):
    """Windows refuses to open a file for a moment while it is replaced or scanned for viruses."""
    import builtins
    import io

    import aiw_engine.runs as runs

    store = runs.RunStore(tmp_path / "runs")
    run = store.create("locked", {})
    run.append_metric({"step": 1})
    run.save_checkpoint({"step": 1, "model": {}})
    monkeypatch.setattr(runs, "RETRY_DELAY", 0)
    real, refused = io.open, {}

    def locked_at_first(file, *a, **k):
        name = str(file)
        if name.startswith(str(tmp_path)) and refused.setdefault(name, 0) < 2:
            refused[name] += 1
            raise PermissionError(13, "Permission denied", name)
        return real(file, *a, **k)

    monkeypatch.setattr(io, "open", locked_at_first)
    monkeypatch.setattr(builtins, "open", locked_at_first)
    assert store.get(run.id).name == "locked"
    assert run.metrics() == [{"step": 1}]
    assert run.load_checkpoint()["step"] == 1
    refused.clear()
    run.append_metric({"step": 2})
    refused.clear()
    assert run.load_weights()["step"] == 1
    assert [m["step"] for m in run.metrics()] == [1, 2]


def test_a_run_can_be_read_all_the_time_while_it_is_written(tmp_path):
    import threading
    import time

    store = RunStore(tmp_path)
    run = store.create("busy", {})
    done, problems = threading.Event(), []

    def read():
        while not done.is_set():
            try:
                seen = store.get(run.id)
                seen.metrics()
                seen.samples()
                seen.load_checkpoint()
            except Exception as exc:  # noqa: BLE001 - whatever goes wrong is the finding
                problems.append(exc)
            time.sleep(0.003)

    reader = threading.Thread(target=read)
    reader.start()
    try:
        for step in range(60):
            run.set_status("running")
            run.append_metric({"step": step})
            run.append_sample({"step": step, "text": "x"})
            run.save_checkpoint({"step": step})
            run.truncate_after(step)
    finally:
        done.set()
        reader.join()
    assert problems == []
    assert len(run.metrics()) == 60


def test_runs_made_in_the_same_moment_keep_their_order(tmp_path, monkeypatch):
    import aiw_engine.runs as runs

    class StoppedClock(runs.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 2, 3, 4, 5)

    monkeypatch.setattr(runs, "datetime", StoppedClock)
    s = RunStore(tmp_path)
    made = [s.create(str(i), {}).id for i in range(8)]
    assert [r.id for r in s.list()] == made[::-1]

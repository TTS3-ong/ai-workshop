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

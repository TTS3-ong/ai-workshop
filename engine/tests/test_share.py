import io
import json
import pickle
import time
import zipfile

import pytest
import torch
from fastapi.testclient import TestClient

from aiw_engine.api import create_app
from aiw_engine.runs import RunStore
from aiw_engine.share import ShareError, export_aiw, import_aiw

BASE = "http://127.0.0.1"
FAST = {"eval_every": 5, "eval_batches": 2, "sample_every": 5, "sample_tokens": 20, "checkpoint_every": 5}


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "data"), base_url=BASE) as c:
        yield c


def wait_status(client, rid, want, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if client.get(f"/runs/{rid}").json()["status"] == want:
            return
        time.sleep(0.05)
    raise AssertionError(f"run {rid} never reached {want}")


def trained(client, steps=10):
    body = {"name": "Tiny on Shakespeare", "source": "shakespeare", "tokenizer": {"kind": "char"},
            "preset": "tiny", "train": {"max_steps": steps, "batch_size": 4, **FAST}}
    rid = client.post("/runs", json=body).json()["id"]
    assert client.post(f"/runs/{rid}/start").status_code == 200
    wait_status(client, rid, "finished")
    return rid


def test_export_then_import_gives_a_finished_copy_that_writes_text(client, tmp_path):
    rid = trained(client)
    path = tmp_path / "shared.aiw"
    assert client.post(f"/runs/{rid}/export", json={"path": str(path)}).status_code == 200
    with zipfile.ZipFile(path) as z:
        assert json.loads(z.read("manifest.json")) == {"format": "aiw-model", "version": 1}
        assert "optimizer" not in torch.load(io.BytesIO(z.read("model.pt")), weights_only=True)
    r = client.post("/runs/import", json={"path": str(path)})
    assert r.status_code == 200
    new = r.json()
    assert new["id"] != rid and new["name"] == "Tiny on Shakespeare" and new["status"] == "finished"
    assert new["needs_model"] is None
    orig, copy = client.get(f"/runs/{rid}").json(), client.get(f"/runs/{new['id']}").json()
    assert copy["settings"] == orig["settings"]
    assert copy["metrics"] == orig["metrics"] and copy["samples"] == orig["samples"]
    g = client.post(f"/runs/{new['id']}/generate", json={"prompt": "ROMEO:", "max_new_tokens": 20})
    assert g.status_code == 200


def test_importing_the_same_file_twice_gives_two_runs(client, tmp_path):
    path = tmp_path / "shared.aiw"
    client.post(f"/runs/{trained(client)}/export", json={"path": str(path)})
    a = client.post("/runs/import", json={"path": str(path)}).json()["id"]
    b = client.post("/runs/import", json={"path": str(path)}).json()["id"]
    assert a != b and {a, b} <= {x["id"] for x in client.get("/runs").json()}


def test_a_file_that_is_not_a_model_is_refused(client, tmp_path):
    path = tmp_path / "notes.aiw"
    path.write_text("hello")
    before = len(client.get("/runs").json())
    r = client.post("/runs/import", json={"path": str(path)})
    assert r.status_code == 400 and r.json()["error"] == "This file is not an AI Workshop model."
    assert len(client.get("/runs").json()) == before


def _rewrite(src, dst, **replace):
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for name in zin.namelist():
            zout.writestr(name, replace.get(name.replace(".", "_"), zin.read(name)))


def test_a_model_from_a_newer_app_is_refused(client, tmp_path):
    path, newer = tmp_path / "a.aiw", tmp_path / "newer.aiw"
    client.post(f"/runs/{trained(client)}/export", json={"path": str(path)})
    _rewrite(path, newer, manifest_json=json.dumps({"format": "aiw-model", "version": 2}))
    r = client.post("/runs/import", json={"path": str(newer)})
    assert r.status_code == 400
    assert r.json()["error"] == "This model was made with a newer version of AI Workshop. Update the app to open it."


class Boom:
    def __reduce__(self):
        return (print, ("pwned",))


def test_a_model_file_that_would_run_code_is_refused(tmp_path):
    store = RunStore(tmp_path / "runs")
    run = store.create("x", {"tokenizer": {"kind": "char"}})
    (run.dir / "tokenizer.json").write_text("{}")
    run.save_checkpoint({"model": {}, "step": 1})
    run.set_status("finished")
    path, bad = tmp_path / "a.aiw", tmp_path / "bad.aiw"
    export_aiw(run, path)
    _rewrite(path, bad, model_pt=pickle.dumps({"model": Boom()}))
    with pytest.raises(ShareError, match="not an AI Workshop model"):
        import_aiw(store, bad)
    assert len(store.list()) == 1


def test_export_needs_a_trained_model_that_is_not_training(client, tmp_path):
    body = {"name": "t", "source": "shakespeare", "tokenizer": {"kind": "char"}, "preset": "tiny",
            "train": {"max_steps": 100000, "batch_size": 4}}
    rid = client.post("/runs", json=body).json()["id"]
    r = client.post(f"/runs/{rid}/export", json={"path": str(tmp_path / "x.aiw")})
    assert r.status_code == 400 and r.json()["error"] == "This run has no trained model yet. Train it first."
    client.post(f"/runs/{rid}/start")
    wait_status(client, rid, "running")
    r = client.post(f"/runs/{rid}/export", json={"path": str(tmp_path / "x.aiw")})
    assert r.status_code == 409 and r.json()["error"] == "This run is training. Pause it first."
    client.post(f"/runs/{rid}/stop")
    wait_status(client, rid, "paused")


def test_export_right_after_training_ends_waits_for_the_trainer_to_exit(client, tmp_path):
    # "Finished" shows a moment before the training thread has finished freeing memory.
    import threading

    rid = trained(client)
    manager = client.app.state.manager
    manager.run_id = rid
    manager.thread = threading.Thread(target=time.sleep, args=(0.3,))
    manager.thread.start()
    r = client.post(f"/runs/{rid}/export", json={"path": str(tmp_path / "x.aiw")})
    assert r.status_code == 200


def _exported(client, tmp_path):
    path = tmp_path / "a.aiw"
    client.post(f"/runs/{trained(client)}/export", json={"path": str(path)})
    return path


def _settings_of(path):
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("run.json"))


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.update(preset=["x"]),  # unhashable: used to break the Runs list for good
        lambda s: s.pop("train"),
        lambda s: s.update(train={"max_steps": "lots", "batch_size": 4}),
        lambda s: s.update(kind="mystery"),
        lambda s: s.update(tokenizer=None),
        lambda s: s.update(clean=[1]),
        lambda s: s.update(source=7),
    ],
)
def test_a_file_with_broken_settings_is_refused_and_the_runs_list_still_loads(client, tmp_path, change):
    path, bad = _exported(client, tmp_path), tmp_path / "bad.aiw"
    meta = _settings_of(path)
    change(meta["settings"])
    _rewrite(path, bad, run_json=json.dumps(meta))
    before = len(client.get("/runs").json())
    r = client.post("/runs/import", json={"path": str(bad)})
    assert r.status_code == 400 and r.json()["error"] == "This file is not an AI Workshop model."
    runs = client.get("/runs")
    assert runs.status_code == 200 and len(runs.json()) == before


@pytest.mark.parametrize(
    "tokenizer",
    [
        json.dumps({}),
        json.dumps({"kind": "char", "chars": [chr(0x4E00 + i) for i in range(500)]}),  # more symbols than the model knows
        json.dumps({"kind": "bpe", "tokenizer": "not a tokenizer"}),
    ],
)
def test_a_tokenizer_that_does_not_fit_the_model_is_refused(client, tmp_path, tokenizer):
    path, bad = _exported(client, tmp_path), tmp_path / "bad.aiw"
    _rewrite(path, bad, tokenizer_json=tokenizer)
    r = client.post("/runs/import", json={"path": str(bad)})
    assert r.status_code == 400 and r.json()["error"] == "This file is not an AI Workshop model."


def test_checking_a_shared_model_never_builds_it_in_memory(client, tmp_path, monkeypatch):
    # A tiny file could otherwise ask for a model of any size just to be checked.
    import aiw_engine.share as share

    built_on = []
    real = share.GPT

    def spy(cfg):
        built_on.append(torch.empty(0).device.type)
        return real(cfg)

    monkeypatch.setattr(share, "GPT", spy)
    assert client.post("/runs/import", json={"path": str(_exported(client, tmp_path))}).status_code == 200
    assert built_on == ["meta"]


def test_an_import_that_fails_part_way_leaves_no_run_behind(tmp_path, monkeypatch):
    from aiw_engine.runs import Run

    store = RunStore(tmp_path / "runs")
    with TestClient(create_app(tmp_path / "data"), base_url=BASE) as c:
        path = _exported(c, tmp_path)

    def full(self, state):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Run, "save_checkpoint", full)
    with pytest.raises(OSError):
        import_aiw(store, path)
    assert store.list() == [] and list((tmp_path / "runs").iterdir()) == []


def test_an_exported_file_holds_no_local_folder_paths(tmp_path):
    store = RunStore(tmp_path / "runs")
    with TestClient(create_app(tmp_path / "data"), base_url=BASE) as c:
        rid = trained(c)
    run = store.get(rid) if (tmp_path / "runs" / rid).exists() else RunStore(tmp_path / "data" / "runs").get(rid)
    run.settings["source"] = "/home/alice/texts/my poems.txt"
    run.settings["dataset"] = "C:\\Users\\alice\\chats\\talks.jsonl"
    run._write_meta()
    export_aiw(run, tmp_path / "x.aiw")
    s = _settings_of(tmp_path / "x.aiw")["settings"]
    assert s["source"] == "my poems.txt" and s["dataset"] == "talks.jsonl"
    assert "alice" not in json.dumps(s)

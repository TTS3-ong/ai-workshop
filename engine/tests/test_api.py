import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import aiw_engine.__main__ as main
from aiw_engine.api import create_app


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as c:
        yield c


def run_body(**overrides):
    body = {
        "name": "t",
        "source": "shakespeare",
        "tokenizer": {"kind": "char"},
        "preset": "tiny",
        "train": {"max_steps": 10, "batch_size": 4},
    }
    body.update(overrides)
    return body


def wait_status(client, rid, want, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if client.get(f"/runs/{rid}").json()["status"] == want:
            return
        time.sleep(0.05)
    raise AssertionError(f"run {rid} never reached {want}")


def test_health_hardware_presets(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/hardware").json()["device"] in ("cuda", "mps", "cpu")
    presets = client.get("/presets?vocab_size=65").json()
    assert [p["key"] for p in presets] == ["tiny", "small", "medium", "large", "xl"]
    assert presets[0]["fit"]["status"] in ("fits", "tight", "too_big") and presets[0]["params"] > 0


def test_datasets_lists_builtin(client):
    assert {"key": "shakespeare"}.items() <= client.get("/datasets").json()[0].items()


def test_tokenizer_preview(client):
    r = client.post("/tokenizer/preview", json={"source": "shakespeare", "kind": "char", "text": "to be"}).json()
    assert "".join(r["tokens"]) == "to be" and len(r["ids"]) == 5 and r["vocab_size"] > 26


def test_create_with_bad_source_is_400(client):
    r = client.post("/runs", json=run_body(source="/nope.txt"))
    assert r.status_code == 400 and "not found" in r.json()["error"]


def test_create_too_big_preset_is_400(client, monkeypatch):
    import aiw_engine.api as api
    from aiw_engine.hardware import HardwareInfo

    tiny_machine = HardwareInfo("cpu", None, None, 1024**3, 2, 1024**3)
    monkeypatch.setattr(api, "probe", lambda data_dir: tiny_machine)
    with TestClient(create_app(Path(client.app.state.data_dir))) as c:
        r = c.post("/runs", json=run_body(preset="xl"))
    assert r.status_code == 400 and "GB" in r.json()["error"]


def test_unknown_run_is_404(client):
    assert client.get("/runs/nope").status_code == 404


def test_generate_before_training_is_400(client):
    rid = client.post("/runs", json=run_body()).json()["id"]
    r = client.post(f"/runs/{rid}/generate", json={"prompt": "a", "max_new_tokens": 5, "temperature": 1.0, "top_k": None})
    assert r.status_code == 400


def test_train_stream_and_generate(client):
    rid = client.post(
        "/runs",
        json=run_body(
            preset=None,
            model={"n_layer": 2, "n_head": 2, "n_embd": 32, "block_size": 32},
            train={"max_steps": 40, "batch_size": 8, "eval_every": 20, "sample_every": 20, "checkpoint_every": 20},
        ),
    ).json()["id"]
    with client.websocket_connect(f"/runs/{rid}/events") as ws:
        assert client.post(f"/runs/{rid}/start").status_code == 200
        types = []
        while "finished" not in types:
            types.append(ws.receive_json()["type"])
    assert {"eval", "step", "sample", "checkpoint"} <= set(types)
    wait_status(client, rid, "finished")
    detail = client.get(f"/runs/{rid}").json()
    assert detail["metrics"] and detail["samples"]
    out = client.post(
        f"/runs/{rid}/generate", json={"prompt": "ROMEO:", "max_new_tokens": 20, "temperature": 1.0, "top_k": 10}
    ).json()
    assert out["text"].startswith("ROMEO:") and len(out["text"]) > len("ROMEO:")
    assert [r["id"] for r in client.get("/runs").json()] == [rid]


def test_second_concurrent_start_is_409(client):
    body = run_body(train={"max_steps": 5000, "batch_size": 4})
    a = client.post("/runs", json=body).json()["id"]
    b = client.post("/runs", json=body).json()["id"]
    assert client.post(f"/runs/{a}/start").status_code == 200
    assert client.post(f"/runs/{b}/start").status_code == 409
    assert client.post(f"/runs/{a}/stop").json() == {"status": "stopping"}
    wait_status(client, a, "paused")


def test_server_binds_localhost_only():
    assert main.build_uvicorn_config(port=1, data_dir=Path(".")).host == "127.0.0.1"

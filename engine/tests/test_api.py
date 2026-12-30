import time
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

import aiw_engine.__main__ as main
from aiw_engine.api import create_app

BASE = "http://127.0.0.1"


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path), base_url=BASE) as c:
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
    assert [p["key"] for p in presets] == ["tiny", "small", "medium", "large", "xl", "gigantic"]
    assert presets[0]["fit"]["status"] in ("fits", "tight", "too_big") and presets[0]["params"] > 0


def test_datasets_lists_builtin(client):
    assert {"key": "shakespeare"}.items() <= client.get("/datasets").json()[0].items()


def test_datasets_lists_builtin_with_name(client):
    first = client.get("/datasets").json()[0]
    assert {"key": "shakespeare", "name": "Tiny Shakespeare", "builtin": True}.items() <= first.items()


def test_dataset_preview_cleaned(client):
    r = client.post("/datasets/preview", json={"source": "shakespeare", "clean": {"lowercase": True}}).json()
    assert r["previews"][0]["text"].startswith("first citizen")
    assert r["chars"] > 1_000_000 and r["lines"] > 1000 and r["distinct_chars"] > 20 and r["size_bytes"] >= r["chars"]
    assert len(r["previews"][0]["text"]) == 1000


def test_dataset_preview_bad_utf8_is_400(client, tmp_path):
    f = tmp_path / "latin1.txt"
    f.write_bytes("caf\xe9".encode("latin-1"))
    r = client.post("/datasets/preview", json={"source": str(f)})
    assert r.status_code == 400 and "UTF-8" in r.json()["error"]


def test_tokenizer_preview_uses_clean(client):
    body = {"source": "shakespeare", "kind": "char", "text": "To be"}
    plain = client.post("/tokenizer/preview", json=body).json()["vocab_size"]
    lower = client.post("/tokenizer/preview", json={**body, "clean": {"lowercase": True}}).json()["vocab_size"]
    assert lower < plain


def test_run_remembers_clean(client):
    run = client.post("/runs", json=run_body(clean={"lowercase": True})).json()
    assert run["settings"]["clean"]["lowercase"] is True
    assert client.post(f"/runs/{run['id']}/start").status_code == 200
    wait_status(client, run["id"], "finished", timeout=60)


def test_presets_have_suggested_steps(client):
    assert all(p["suggested_steps"] >= 500 for p in client.get("/presets?vocab_size=65").json())


def test_assess_custom_model(client):
    r = client.post("/models/assess", json={"model": {"n_layer": 2, "n_head": 2, "n_embd": 32, "block_size": 32}, "vocab_size": 65, "batch_size": 4})
    body = r.json()
    assert r.status_code == 200 and body["params"] > 0 and body["suggested_steps"] >= 500
    assert body["fit"]["status"] in ("fits", "tight", "too_big")


def test_assess_rejects_indivisible_heads(client):
    r = client.post("/models/assess", json={"model": {"n_layer": 2, "n_head": 4, "n_embd": 30, "block_size": 32}, "vocab_size": 65, "batch_size": 4})
    assert r.status_code == 400 and "divisible" in r.json()["error"]


def test_assess_huge_model_is_too_big(client):
    r = client.post("/models/assess", json={"model": {"n_layer": 96, "n_head": 64, "n_embd": 8192, "block_size": 8192}, "vocab_size": 65, "batch_size": 64})
    assert r.json()["fit"]["status"] == "too_big"


def test_finish_without_checkpoint_is_400(client):
    rid = client.post("/runs", json=run_body()).json()["id"]
    r = client.post(f"/runs/{rid}/finish")
    assert r.status_code == 400 and "Train it first" in r.json()["error"]


def test_finish_after_training(client, tmp_path):
    run = client.post("/runs", json=run_body(train={"max_steps": 100000, "batch_size": 4, "checkpoint_every": 5})).json()
    rid = run["id"]
    assert client.post(f"/runs/{rid}/start").status_code == 200
    ckpt = tmp_path / "runs" / rid / "checkpoint.pt"
    deadline = time.time() + 60
    while not ckpt.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert client.post(f"/runs/{rid}/stop").status_code == 200
    wait_status(client, rid, "paused")
    r = client.post(f"/runs/{rid}/finish")
    assert r.status_code == 200 and r.json()["status"] == "finished" and r.json()["has_checkpoint"] is True
    assert client.post(f"/runs/{rid}/start").status_code == 409


def test_finish_while_training_is_409(client):
    rid = client.post("/runs", json=run_body(train={"max_steps": 100000, "batch_size": 4})).json()["id"]
    assert client.post(f"/runs/{rid}/start").status_code == 200
    r = client.post(f"/runs/{rid}/finish")
    assert r.status_code == 409 and "Pause it first" in r.json()["error"]
    client.post(f"/runs/{rid}/stop")
    wait_status(client, rid, "paused")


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
    with TestClient(create_app(Path(client.app.state.data_dir)), base_url=BASE) as c:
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
    with client.websocket_connect(f"ws://127.0.0.1/runs/{rid}/events") as ws:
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


# ---- review fixes -------------------------------------------------------------
TINY_MODEL = {"n_layer": 2, "n_head": 2, "n_embd": 32, "block_size": 32}


def test_double_start_launches_only_one_thread(client, monkeypatch):
    # Review #2: two concurrent "start" clicks must not start two trainers.
    import threading

    import aiw_engine.api as api

    real_prepare = api.prepare

    def slow_prepare(*a, **k):
        time.sleep(0.3)
        return real_prepare(*a, **k)

    rid = client.post("/runs", json=run_body(train={"max_steps": 5000, "batch_size": 4})).json()["id"]
    monkeypatch.setattr(api, "prepare", slow_prepare)
    codes = []
    threads = [threading.Thread(target=lambda: codes.append(client.post(f"/runs/{rid}/start").status_code)) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(codes) == [200, 409]
    assert len([t for t in threading.enumerate() if t.name == f"train-{rid}"]) == 1
    client.post(f"/runs/{rid}/stop")
    wait_status(client, rid, "paused")


def test_nan_metrics_do_not_break_run_detail(client):
    # Review #3
    import aiw_engine.api as api

    rid = client.post("/runs", json=run_body()).json()["id"]
    from aiw_engine.runs import RunStore

    RunStore(Path(client.app.state.data_dir) / "runs").get(rid).append_metric({"step": 1, "val_loss": float("nan")})
    r = client.get(f"/runs/{rid}")
    assert r.status_code == 200 and r.json()["metrics"] == [{"step": 1, "val_loss": None}]
    assert api.json_safe({"a": [float("inf"), 1.0]}) == {"a": [None, 1.0]}


def test_oom_while_building_model_is_409(client, monkeypatch):
    # Review #5
    import aiw_engine.train as train

    rid = client.post("/runs", json=run_body()).json()["id"]

    def oom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(train, "GPT", oom)
    r = client.post(f"/runs/{rid}/start")
    assert r.status_code == 409 and "smaller" in r.json()["error"]
    assert client.get(f"/runs/{rid}").json()["status"] == "created"


def trained_run(client, **train):
    body = {"max_steps": 20, "batch_size": 4, "eval_every": 10, "sample_every": 10, "checkpoint_every": 10, **train}
    rid = client.post("/runs", json=run_body(preset=None, model=TINY_MODEL, train=body)).json()["id"]
    client.post(f"/runs/{rid}/start")
    wait_status(client, rid, "finished")
    return rid


GEN = {"prompt": "A", "max_new_tokens": 5, "temperature": 1.0, "top_k": None}


def test_generate_cache_holds_one_model_and_is_cleared_on_start(client):
    # Review #6
    a, b = trained_run(client), trained_run(client)
    cache = client.app.state.model_cache
    client.post(f"/runs/{a}/generate", json=GEN)
    client.post(f"/runs/{b}/generate", json=GEN)
    assert len(cache) == 1 and next(iter(cache)) == b
    c = client.post("/runs", json=run_body(train={"max_steps": 5000, "batch_size": 4})).json()["id"]
    client.post(f"/runs/{c}/start")
    assert len(cache) == 0
    client.post(f"/runs/{c}/stop")
    wait_status(client, c, "paused")


def test_generate_runtime_failure_is_409(client, monkeypatch):
    # Review #3/#6: a broken (NaN) model or OOM while generating must not be a 500.
    from aiw_engine.model import GPT

    rid = trained_run(client)

    def broken(*a, **k):
        raise RuntimeError("probability tensor contains either `inf`, `nan` or element < 0")

    monkeypatch.setattr(GPT, "stream", broken)
    r = client.post(f"/runs/{rid}/generate", json=GEN)
    assert r.status_code == 409 and "error" in r.json()


@pytest.mark.parametrize(
    "path_kind,body",
    [
        ("create", run_body(preset=None, model={**TINY_MODEL, "n_head": 0})),
        ("create", run_body(preset=None, model={**TINY_MODEL, "n_embd": -32})),
        ("create", run_body(train={"max_steps": 10, "batch_size": 0})),
        ("create", run_body(train={"max_steps": 10, "batch_size": "lots"})),
        ("create", run_body(train={"max_steps": 10, "batch_size": 4, "eval_every": 0})),
        ("create", run_body(tokenizer={"kind": "bpe", "vocab_size": -5})),
        ("create", run_body(tokenizer={"kind": "words"})),
        ("generate", {"prompt": "a", "max_new_tokens": 5, "temperature": 1.0, "top_k": 0}),
        ("generate", {"prompt": "a", "max_new_tokens": 100000, "temperature": 1.0, "top_k": None}),
        ("generate", {"prompt": "a", "max_new_tokens": 5, "temperature": 0, "top_k": None}),
    ],
)
def test_bad_inputs_are_4xx_not_500(client, path_kind, body):
    # Review #8
    if path_kind == "create":
        r = client.post("/runs", json=body)
    else:
        r = client.post(f"/runs/{trained_run(client)}/generate", json=body)
    assert 400 <= r.status_code < 500


def test_benchmark_skips_sizes_that_do_not_fit(tmp_path, monkeypatch):
    # Review #9: never run a real step for a size that would freeze the PC.
    import aiw_engine.api as api
    from aiw_engine.hardware import HardwareInfo

    monkeypatch.setattr(api, "probe", lambda data_dir: HardwareInfo("cpu", None, None, 1024**3, 2, 1024**3))

    def must_not_run(*a, **k):
        raise AssertionError("benchmark ran on a too_big model")

    monkeypatch.setattr(api, "estimate_duration", must_not_run)
    with TestClient(create_app(tmp_path), base_url=BASE) as c:
        r = c.post("/presets/xl/benchmark").json()
    assert r["seconds_per_step"] is None and r["fit"]["status"] == "too_big"


def test_stale_running_status_becomes_paused_on_restart(tmp_path):
    # Review #10a: after a crash the run.json still says "running".
    with TestClient(create_app(tmp_path), base_url=BASE) as c:
        rid = c.post("/runs", json=run_body()).json()["id"]
    from aiw_engine.runs import RunStore

    RunStore(tmp_path / "runs").get(rid).set_status("running")
    with TestClient(create_app(tmp_path), base_url=BASE) as c:
        assert c.get(f"/runs/{rid}").json()["status"] == "paused"


def test_closing_the_app_saves_progress(tmp_path):
    # Review #10c: a normal shutdown stops training through the checkpointing stop path.
    with TestClient(create_app(tmp_path), base_url=BASE) as c:
        train = {"max_steps": 100000, "batch_size": 4, "eval_every": 2, "eval_batches": 1}
        rid = c.post("/runs", json=run_body(train=train)).json()["id"]
        c.post(f"/runs/{rid}/start")
        deadline = time.time() + 60
        while not any(m["step"] > 0 for m in c.get(f"/runs/{rid}").json()["metrics"]):  # it has learned something
            assert time.time() < deadline
            time.sleep(0.05)
    from aiw_engine.runs import RunStore

    run = RunStore(tmp_path / "runs").get(rid)
    assert run.status == "paused" and run.load_checkpoint()["step"] > 0


def test_foreign_host_is_rejected(client):
    # Review #12: DNS rebinding.
    assert client.get("/health", headers={"Host": "evil.example"}).status_code == 400


def test_foreign_origin_is_rejected(client):
    # Review #12: a web page in the user's browser must not drive the engine.
    rid = client.post("/runs", json=run_body()).json()["id"]
    r = client.post(f"/runs/{rid}/start", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert client.get(f"/runs/{rid}").json()["status"] == "created"


# ---- plan 2: token, shutdown ---------------------------------------------------
def test_token_required_when_set(tmp_path):
    with TestClient(create_app(tmp_path, token="s3cret"), base_url=BASE) as c:
        assert c.get("/health").status_code == 401
        assert c.get("/health", headers={"X-AIW-Token": "wrong"}).status_code == 401
        r = c.get("/health", headers={"X-AIW-Token": "s3cret"})
        assert r.status_code == 200


def test_websocket_needs_token(tmp_path):
    from starlette.websockets import WebSocketDisconnect

    with TestClient(create_app(tmp_path, token="s3cret"), base_url=BASE) as c:
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect("ws://127.0.0.1/runs/x/events") as ws:
                ws.receive_json()
        with c.websocket_connect("ws://127.0.0.1/runs/x/events?token=s3cret"):
            pass


def test_shutdown_calls_hook(tmp_path):
    called = []
    with TestClient(create_app(tmp_path, on_shutdown=lambda: called.append(1)), base_url=BASE) as c:
        assert c.post("/shutdown").json() == {"status": "shutting_down"}
    assert called == [1]


def test_presets_show_their_shape(client):
    tiny = client.get("/presets?vocab_size=65").json()[0]
    assert {"n_layer": 4, "n_head": 4, "n_embd": 128, "block_size": 128}.items() <= tiny.items()


def test_runs_list_their_size_and_parameters(client):
    tiny = client.post("/runs", json=run_body(name="a")).json()["id"]
    custom = client.post(
        "/runs",
        json=run_body(name="b", preset=None, model={"n_layer": 1, "n_head": 2, "n_embd": 32, "block_size": 32}),
    ).json()["id"]
    by_id = {r["id"]: r for r in client.get("/runs").json()}
    assert by_id[tiny]["size_name"] == "Tiny"
    assert by_id[custom]["size_name"] is None
    assert by_id[tiny]["params"] > by_id[custom]["params"] > 0
    detail = client.get(f"/runs/{custom}").json()
    assert detail["params"] == by_id[custom]["params"] and detail["size_name"] is None


# --- chat fine-tuning (plan 4) --------------------------------------------------
FAST = {"eval_every": 5, "eval_batches": 2, "sample_every": 5, "sample_tokens": 20, "checkpoint_every": 5}


def tiny_parent(client, steps=10):
    rid = client.post("/runs", json=run_body(train={"max_steps": steps, "batch_size": 4, **FAST})).json()["id"]
    assert client.post(f"/runs/{rid}/start").status_code == 200
    wait_status(client, rid, "finished", timeout=60)
    return rid


def finetune_body(**overrides):
    body = {"name": "chat", "dataset": "chat-basics", "train": {"max_steps": 10, "batch_size": 4, **FAST}}
    body.update(overrides)
    return body


def test_finetune_needs_a_trained_parent(client):
    rid = client.post("/runs", json=run_body()).json()["id"]
    r = client.post(f"/runs/{rid}/finetune", json=finetune_body())
    assert r.status_code == 400 and r.json()["error"] == "This run has no trained model yet. Train it first."


def test_finetune_defaults_follow_the_plan(client):
    parent = tiny_parent(client)
    child = client.post(f"/runs/{parent}/finetune", json={"name": "c", "dataset": "chat-basics"}).json()
    t = child["settings"]["train"]
    # parent batch 4 (capped at 16); 150 conversations -> round(3 * 150 / 4) = 112
    assert t["learning_rate"] == 1e-4 and t["batch_size"] == 4 and t["max_steps"] == 112 and t["warmup_steps"] == 11
    # The everyday conversations teach a new skill: longer, and with bigger nudges.
    child = client.post(f"/runs/{parent}/finetune", json={"name": "e", "dataset": "everyday-chat"}).json()
    t = child["settings"]["train"]
    assert t["learning_rate"] == 6e-4 and t["max_steps"] == 4500 and t["warmup_steps"] == 100


def test_a_bot_that_can_chat_already_learns_more_with_smaller_nudges(client):
    parent = tiny_parent(client)
    chat = client.post(f"/runs/{parent}/finetune", json=finetune_body(dataset="everyday-chat")).json()["id"]
    client.post(f"/runs/{chat}/start")
    wait_status(client, chat, "finished", timeout=60)
    t = client.post(f"/runs/{chat}/finetune", json={"name": "f", "dataset": "everyday-facts"}).json()["settings"]["train"]
    assert t["learning_rate"] == 2e-4 and t["max_steps"] * t["batch_size"] == 900 * 16
    # Other conversations are as before, and what the user sets always counts.
    t = client.post(f"/runs/{chat}/finetune", json={"name": "b", "dataset": "chat-basics"}).json()["settings"]["train"]
    assert t["learning_rate"] == 1e-4
    own = {"learning_rate": 1e-3, "max_steps": 7, "batch_size": 8}
    t = client.post(f"/runs/{chat}/finetune", json={"name": "o", "dataset": "everyday-facts", "train": own}).json()["settings"]["train"]
    assert {k: t[k] for k in own} == own


def test_finetune_trains_and_chats(client):
    parent = tiny_parent(client)
    child = client.post(f"/runs/{parent}/finetune", json=finetune_body()).json()
    assert child["settings"]["kind"] == "chat" and child["settings"]["parent"] == parent
    cid = child["id"]
    assert client.post(f"/runs/{cid}/start").status_code == 200
    wait_status(client, cid, "finished", timeout=60)
    d = client.get(f"/runs/{cid}").json()
    assert d["kind"] == "chat" and d["parent_name"] == "t" and d["metrics"] and d["samples"]
    asked = [x["text"].split("\nAssistant: ")[0] for x in d["samples"]]
    assert len(asked) >= 2 and len(set(asked)) == len(asked)  # another question every time
    assert all(q.startswith("User: ") for q in asked)
    r = client.post(f"/runs/{cid}/chat", json={"messages": [{"role": "user", "content": "Hello!"}], "max_new_tokens": 30})
    assert r.status_code == 200 and isinstance(r.json()["reply"], str) and "\n\n" not in r.json()["reply"]


def test_chat_with_a_pretrained_run_and_long_history(client):
    parent = tiny_parent(client)
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"message number {i}"} for i in range(301)]
    r = client.post(f"/runs/{parent}/chat", json={"messages": history, "max_new_tokens": 20})
    assert r.status_code == 200 and isinstance(r.json()["reply"], str)


def test_chat_last_message_must_be_user(client):
    parent = tiny_parent(client)
    msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    r = client.post(f"/runs/{parent}/chat", json={"messages": msgs})
    assert r.status_code == 400 and r.json()["error"] == "The last message must be from the user."


def test_chat_preview_counts_dropped_characters(client):
    import json

    parent = tiny_parent(client)
    folder = Path(client.app.state.data_dir) / "chat"
    folder.mkdir()
    line = {"messages": [{"role": "user", "content": "Café?"}, {"role": "assistant", "content": "Yes."}]}
    (folder / "x.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
    r = client.post("/chat-datasets/preview", json={"source": "x.jsonl", "run_id": parent}).json()
    assert r["conversations"] == 1 and r["dropped_chars"] >= 1 and r["tokens"] > 0
    segments = r["examples"][0]
    assert {"text": "Yes.\n\n", "trained": True} in segments
    assert all(not s["trained"] for s in segments if s["text"].startswith("User: "))
    listed = client.get("/chat-datasets").json()
    assert [d["key"] for d in listed] == ["everyday-chat", "everyday-facts", "chat-basics", "x"] and listed[2]["conversations"] == 150


def test_old_runs_count_as_pretraining(client):
    import json

    parent = tiny_parent(client)
    meta_path = Path(client.app.state.data_dir) / "runs" / parent / "run.json"
    meta = json.loads(meta_path.read_text())
    assert meta["settings"]["kind"] == "pretrain"
    del meta["settings"]["kind"]
    meta_path.write_text(json.dumps(meta))
    assert next(r for r in client.get("/runs").json() if r["id"] == parent)["kind"] == "pretrain"
    assert client.post(f"/runs/{parent}/finetune", json=finetune_body()).status_code == 200


def test_second_finetune_start_is_409(client):
    parent = tiny_parent(client)
    cid = client.post(f"/runs/{parent}/finetune", json=finetune_body()).json()["id"]
    busy = client.post("/runs", json=run_body(train={"max_steps": 5000, "batch_size": 4})).json()["id"]
    assert client.post(f"/runs/{busy}/start").status_code == 200
    r = client.post(f"/runs/{cid}/start")
    assert r.status_code == 409 and r.json()["error"] == "Another run is already training. Stop it first."
    client.post(f"/runs/{busy}/stop")
    wait_status(client, busy, "paused")


def test_finish_right_after_pause_waits_for_the_trainer_to_exit(client):
    # The status becomes "paused" a moment before the training thread ends.
    import threading

    parent = tiny_parent(client)
    manager = client.app.state.manager
    manager.run_id = parent
    manager.stop_event.set()
    manager.thread = threading.Thread(target=time.sleep, args=(0.3,))
    manager.thread.start()
    r = client.post(f"/runs/{parent}/finish")
    assert r.status_code == 200


# --- open models (plan 4) -----------------------------------------------------------
@pytest.fixture(scope="session")
def tiny_model_files(tmp_path_factory):
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    import tiny_open_model

    folder = tmp_path_factory.mktemp("tiny-open-model")
    tiny_open_model.main(str(folder))
    return folder


@pytest.fixture
def open_client(tmp_path, tiny_model_files, monkeypatch):
    import shutil

    monkeypatch.setenv("AIW_TEST_RAM_BYTES", str(16 * 1024**3))  # the card must fit on a small test machine too
    shutil.copytree(tiny_model_files, tmp_path / "models" / "smollm2-135m")
    with TestClient(create_app(tmp_path), base_url=BASE) as c:
        yield c


def test_open_models_list_and_fit(open_client, monkeypatch):
    import aiw_engine.api as api
    from aiw_engine.hardware import HardwareInfo

    models = open_client.get("/open-models?batch_size=4").json()
    assert [m["key"] for m in models] == ["smollm2-135m", "smollm2-360m", "qwen2.5-0.5b"]
    assert [m["downloaded"] for m in models] == [True, False, False]
    assert [f["name"] for f in models[0]["files"]] == ["config.json", "model.safetensors", "tokenizer.json"]
    assert models[0]["files"][0]["url"].startswith("https://huggingface.co/HuggingFaceTB/SmolLM2-135M/")
    tiny_machine = HardwareInfo("cpu", None, None, 1024**3, 2, 1024**3)
    monkeypatch.setattr(api, "probe", lambda data_dir: tiny_machine)
    with TestClient(create_app(Path(open_client.app.state.data_dir)), base_url=BASE) as c:
        qwen = c.get("/open-models").json()[2]
    assert qwen["fit"]["status"] == "too_big" and "GB" in qwen["fit"]["reason"]


def test_open_model_run_trains_and_chats(open_client):
    body = {"name": "open", "dataset": "chat-basics", "train": {"max_steps": 10, "batch_size": 2, **FAST}}
    r = open_client.post("/open-models/smollm2-135m/runs", json=body)
    assert r.status_code == 200, r.text
    run = r.json()
    assert run["kind"] == "open" and run["settings"]["open_model"] == "smollm2-135m"
    assert run["size_name"] == "SmolLM2 135M" and run["params"] == 134_515_008
    rid = run["id"]
    assert open_client.post(f"/runs/{rid}/start").status_code == 200
    wait_status(open_client, rid, "finished", timeout=120)
    d = open_client.get(f"/runs/{rid}").json()
    asked = [x["text"].split("\nAssistant: ")[0] for x in d["samples"]]
    assert len(asked) >= 2 and len(set(asked)) == len(asked)  # another question every time
    assert all(q.startswith("User: ") for q in asked)
    msg = {"messages": [{"role": "user", "content": "Hello!"}], "max_new_tokens": 10}
    assert open_client.post(f"/runs/{rid}/chat", json=msg).status_code == 200
    assert open_client.post(f"/runs/{rid}/generate", json=GEN).status_code == 200
    preview = open_client.post("/chat-datasets/preview", json={"source": "chat-basics", "open_model": "smollm2-135m"})
    assert preview.status_code == 200 and preview.json()["dropped_chars"] == 0


def test_open_model_run_refusals(open_client, monkeypatch):
    import aiw_engine.api as api
    from aiw_engine.hardware import HardwareInfo

    body = {"name": "open", "dataset": "chat-basics"}
    r = open_client.post("/open-models/qwen2.5-0.5b/runs", json=body)
    assert r.status_code == 400 and r.json()["error"] == "Download this model first."
    r = open_client.post("/open-models/nope/runs", json=body)
    assert r.status_code == 400 and r.json()["error"] == "Unknown open model 'nope'."
    tiny_machine = HardwareInfo("cpu", None, None, 1024**3, 2, 1024**3)
    monkeypatch.setattr(api, "probe", lambda data_dir: tiny_machine)
    with TestClient(create_app(Path(open_client.app.state.data_dir)), base_url=BASE) as c:
        r = c.post("/open-models/smollm2-135m/runs", json=body)
    assert r.status_code == 400 and r.json()["error"].startswith("This model is too big for this machine: needs ~")


def test_chat_models_load_one_at_a_time(client, monkeypatch):
    """Two bots compared side by side must not both be loaded into memory at once."""
    import threading
    import time

    from aiw_engine.runs import Run

    a, b = tiny_parent(client), tiny_parent(client)
    client.app.state.model_cache.clear()
    active, most = [0], [0]
    lock = threading.Lock()
    load = Run.load_weights

    def slow_load(self):
        with lock:
            active[0] += 1
            most[0] = max(most[0], active[0])
        time.sleep(0.3)
        try:
            return load(self)
        finally:
            with lock:
                active[0] -= 1

    monkeypatch.setattr(Run, "load_weights", slow_load)
    msgs = {"messages": [{"role": "user", "content": "Hi"}], "max_new_tokens": 5}
    codes: list[int] = []
    threads = [threading.Thread(target=lambda rid=rid: codes.append(client.post(f"/runs/{rid}/chat", json=msgs).status_code)) for rid in (a, b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert codes == [200, 200] and most[0] == 1


def test_open_models_are_judged_at_the_largest_batch_that_fits(open_client, monkeypatch):
    """A 10 GB laptop without a GPU can't fine-tune SmolLM2 135M at batch 4, but can at batch 1."""
    import aiw_engine.api as api
    from aiw_engine.hardware import HardwareInfo

    laptop = HardwareInfo("cpu", None, None, 10 * 1024**3, 4, 100 * 1024**3)
    monkeypatch.setattr(api, "probe", lambda data_dir: laptop)
    with TestClient(create_app(Path(open_client.app.state.data_dir)), base_url=BASE) as c:
        smol, _, qwen = c.get("/open-models").json()
        assert smol["fit"]["status"] != "too_big" and smol["batch_size"] == 1
        assert qwen["fit"]["status"] == "too_big"
        r = c.post("/open-models/smollm2-135m/runs", json={"name": "open", "dataset": "chat-basics"})
        assert r.status_code == 200, r.text
        assert r.json()["settings"]["train"]["batch_size"] == 1


def test_a_lowercase_parent_reads_conversations_and_chats_in_lowercase(client, monkeypatch):
    import json

    import aiw_engine.api as api

    body = run_body(clean={"lowercase": True}, train={"max_steps": 10, "batch_size": 4, **FAST})
    rid = client.post("/runs", json=body).json()["id"]
    assert client.post(f"/runs/{rid}/start").status_code == 200
    wait_status(client, rid, "finished", timeout=60)
    folder = Path(client.app.state.data_dir) / "chat"
    folder.mkdir()
    line = {"messages": [{"role": "user", "content": "Hello there"}, {"role": "assistant", "content": "Yes indeed"}]}
    (folder / "x.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
    r = client.post("/chat-datasets/preview", json={"source": "x.jsonl", "run_id": rid}).json()
    assert r["dropped_chars"] == 0
    assert r["examples"][0][0]["text"].startswith("user: hello")

    prompts: list[str] = []
    monkeypatch.setattr(api, "write_reply", lambda model, tok, prompt, *a, **k: prompts.append(prompt) or "ok")
    msg = {"messages": [{"role": "user", "content": "Hello"}], "max_new_tokens": 5}
    assert client.post(f"/runs/{rid}/chat", json=msg).status_code == 200
    assert prompts == ["user: hello\nassistant: "]


def test_manager_lets_go_of_the_trainer_and_frees_memory_after_a_job(monkeypatch):
    import gc
    import weakref
    from types import SimpleNamespace

    import aiw_engine.api as api

    released = []
    monkeypatch.setattr(api, "release_device_memory", lambda: released.append(True))

    class FakeTrainer:
        run = SimpleNamespace(id="r1")

        def run_loop(self, emit, should_stop):
            emit({"type": "stopped", "step": 0})

    trainer = FakeTrainer()
    ref = weakref.ref(trainer)
    manager = api.TrainingManager()
    manager.start(trainer)
    del trainer
    manager.thread.join(5)
    gc.collect()
    assert ref() is None and released == [True]


def test_resume_right_after_pause_waits_for_the_trainer_to_exit(client):
    # "Paused" shows a moment before the training thread has finished freeing memory.
    import threading

    rid = client.post("/runs", json=run_body(train={"max_steps": 5, "batch_size": 4})).json()["id"]
    manager = client.app.state.manager
    manager.run_id = rid
    manager.stop_event.set()
    manager.thread = threading.Thread(target=time.sleep, args=(0.3,))
    manager.thread.start()
    r = client.post(f"/runs/{rid}/start")
    assert r.status_code == 200
    wait_status(client, rid, "finished")



def test_the_engine_shuts_down_while_the_app_watches_a_quiet_run(tmp_path):
    # A paused run sends no events; an open events connection must not keep the engine from exiting.
    import asyncio
    import contextlib
    import socket
    import threading

    import uvicorn
    import websockets

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    app = create_app(tmp_path)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    rid = "quiet"
    opened = threading.Event()

    async def watch():
        async with websockets.connect(f"ws://127.0.0.1:{port}/runs/{rid}/events") as ws:
            opened.set()
            with contextlib.suppress(Exception):
                async for _ in ws:
                    pass

    client_thread = threading.Thread(target=lambda: asyncio.run(watch()), daemon=True)
    client_thread.start()
    assert opened.wait(10)
    server.should_exit = True
    thread.join(10)
    assert not thread.is_alive()


def test_a_new_run_starts_with_the_ids_made_when_it_was_created(client, monkeypatch, tmp_path):
    import aiw_engine.api as api

    calls = []
    real = api.prepare
    monkeypatch.setattr(api, "prepare", lambda *a: calls.append(1) or real(*a))
    source = tmp_path / "own.txt"
    source.write_text("to be or not to be. " * 400, encoding="utf-8")
    body = run_body(source=str(source))

    rid = client.post("/runs", json=body).json()["id"]
    client.post(f"/runs/{rid}/start")
    wait_status(client, rid, "finished")
    assert len(calls) == 1 and client.app.state.prepared == {}

    # The file changed in between: it is read again.
    rid = client.post("/runs", json=body).json()["id"]
    source.write_text("to be or not to be! " * 500, encoding="utf-8")
    client.post(f"/runs/{rid}/start")
    wait_status(client, rid, "finished")
    assert len(calls) == 3


def test_the_next_run_can_start_as_soon_as_one_shows_finished(client, monkeypatch):
    # "Finished" shows a moment before the training thread has freed its memory.
    import aiw_engine.api as api

    monkeypatch.setattr(api, "release_device_memory", lambda: time.sleep(1))
    first, second, third = (
        client.post("/runs", json=run_body(train={"max_steps": 2, "batch_size": 4})).json()["id"] for _ in range(3)
    )
    assert client.post(f"/runs/{first}/start").status_code == 200
    wait_status(client, first, "finished")
    assert client.post(f"/runs/{second}/start").status_code == 200
    wait_status(client, second, "finished")
    assert client.post(f"/runs/{third}/start").status_code == 200


def test_a_started_run_shows_running_at_once_and_blocks_others(client):
    a, b = (client.post("/runs", json=run_body(train={"max_steps": 100000, "batch_size": 4})).json()["id"] for _ in range(2))
    assert client.post(f"/runs/{a}/start").status_code == 200
    assert client.get(f"/runs/{a}").json()["status"] == "running"
    began = time.time()
    assert client.post(f"/runs/{b}/start").status_code == 409
    assert time.time() - began < 5


def test_several_texts_are_previewed_and_cut_together(client):
    source = ["shakespeare", "moby-dick"]
    r = client.post("/datasets/preview", json={"source": source}).json()
    assert [p["source"] for p in r["previews"]] == source
    assert "First Citizen" in r["previews"][0]["text"] and "ETYMOLOGY" in r["previews"][1]["text"]
    alone = [client.post("/datasets/preview", json={"source": s}).json()["chars"] for s in source]
    assert r["chars"] == sum(alone) + 1  # and one line break between them
    tok = {"source": source, "kind": "char", "text": "Call me 7"}
    assert "7" in client.post("/tokenizer/preview", json=tok).json()["tokens"]  # only Moby-Dick has digits like this


def test_a_model_trains_on_several_texts_and_can_be_upgraded_and_shared(client, tmp_path):
    own = tmp_path / "own.txt"
    own.write_text("zebra crossing. " * 200, encoding="utf-8")
    source = ["shakespeare", str(own), "arithmetic"]
    r = client.post("/runs", json=run_body(source=source, train={"max_steps": 3, "batch_size": 4}))
    assert r.status_code == 200, r.text
    rid = r.json()["id"]
    assert r.json()["settings"]["source"] == source
    client.app.state.prepared.clear()  # as after a restart: the texts are read again
    assert client.post(f"/runs/{rid}/start").status_code == 200
    wait_status(client, rid, "finished")
    assert client.post(f"/runs/{rid}/generate", json=GEN).status_code == 200
    up = client.post(f"/runs/{rid}/upgrade", json={"name": "v2", "preset": "small"})
    assert up.status_code == 200 and up.json()["settings"]["source"] == source
    # Sums are among its texts, so it can practise them.
    p = client.post(f"/runs/{rid}/practice", json={"name": "p"})
    assert p.status_code == 200 and p.json()["settings"]["source"] == source
    path = str(tmp_path / "several.aiw")
    assert client.post(f"/runs/{rid}/export", json={"path": path}).status_code == 200
    shared = client.post("/runs/import", json={"path": path})
    assert shared.status_code == 200, shared.text
    assert shared.json()["settings"]["source"] == ["shakespeare", "own.txt", "arithmetic"]  # no folders of this computer


def test_a_list_with_one_text_is_that_text(client):
    r = client.post("/runs", json=run_body(source=["shakespeare", "shakespeare"])).json()
    assert r["settings"]["source"] == "shakespeare"
    assert client.post("/runs", json=run_body(source=[])).status_code in (400, 422)


def test_a_missing_text_among_several_is_named(client):
    r = client.post("/datasets/preview", json={"source": ["shakespeare", "/nope/gone.txt"]})
    assert r.status_code == 400 and "/nope/gone.txt" in r.json()["error"]

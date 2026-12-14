import threading
import time

from test_share import client, trained, wait_status  # noqa: F401 (client is a fixture)


def test_delete_removes_the_run_and_its_files(client):
    rid = trained(client)
    run_dir = client.app.state.store.get(rid).dir
    r = client.post(f"/runs/{rid}/delete")
    assert r.status_code == 200
    assert not run_dir.exists()
    assert client.get(f"/runs/{rid}").status_code == 404
    assert rid not in [x["id"] for x in client.get("/runs").json()]


def test_a_run_that_is_training_cannot_be_deleted(client):
    body = {"name": "t", "source": "shakespeare", "tokenizer": {"kind": "char"}, "preset": "tiny",
            "train": {"max_steps": 100000, "batch_size": 4}}
    rid = client.post("/runs", json=body).json()["id"]
    client.post(f"/runs/{rid}/start")
    wait_status(client, rid, "running")
    r = client.post(f"/runs/{rid}/delete")
    assert r.status_code == 409 and r.json()["error"] == "This run is training. Pause it first."
    client.post(f"/runs/{rid}/stop")
    wait_status(client, rid, "paused")
    assert client.post(f"/runs/{rid}/delete").status_code == 200


def test_deleting_an_unknown_run_is_404(client):
    assert client.post("/runs/nope/delete").status_code == 404


def test_delete_forgets_the_loaded_model(client):
    rid = trained(client)
    assert client.post(f"/runs/{rid}/generate", json={"prompt": "A", "max_new_tokens": 5}).status_code == 200
    assert rid in client.app.state.model_cache
    client.post(f"/runs/{rid}/delete")
    assert rid not in client.app.state.model_cache


def test_delete_right_after_training_ends_waits_for_the_trainer_to_exit(client):
    rid = trained(client)
    manager = client.app.state.manager
    manager.run_id = rid
    manager.thread = threading.Thread(target=time.sleep, args=(0.3,))
    manager.thread.start()
    assert client.post(f"/runs/{rid}/delete").status_code == 200

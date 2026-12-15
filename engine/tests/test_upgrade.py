from test_share import FAST, client, trained, wait_status  # noqa: F401 (client is a fixture)


def row(client, rid):
    return next(r for r in client.get("/runs").json() if r["id"] == rid)


def upgrade(client, rid, **body):
    body = {"name": "S GPT 2", "train": {"max_steps": 5, "batch_size": 4, **FAST}, **body}
    return client.post(f"/runs/{rid}/upgrade", json=body)


def first_val_loss(client, rid):
    return client.get(f"/runs/{rid}").json()["metrics"][0]["val_loss"]


def test_a_new_run_is_version_1_of_its_own_project(client):
    rid = trained(client)
    r = row(client, rid)
    assert (r["project"], r["version"], r["grown_from"]) == (rid, 1, None)


def test_the_upgrade_choices_are_the_bigger_sizes(client):
    rid = trained(client)
    sizes = {s["key"]: s for s in client.get(f"/runs/{rid}/upgrades").json()}
    assert sizes["tiny"]["problem"] == "An upgrade must be bigger than the old model."
    assert sizes["small"]["problem"] is None
    assert sizes["small"]["fit"]["status"] in ("fits", "tight", "too_big")
    assert sizes["small"]["suggested_steps"] > 0


def test_an_upgrade_is_the_next_version_and_starts_with_what_the_old_model_learned(client):
    rid = trained(client, steps=40)
    r = upgrade(client, rid, preset="small")
    assert r.status_code == 200, r.text
    new = r.json()
    assert (new["name"], new["project"], new["version"], new["grown_from"]) == ("S GPT 2", rid, 2, rid)
    assert new["size_name"] == "Small"
    old_settings = row(client, rid)["settings"]
    for key in ("source", "tokenizer", "clean"):
        assert new["settings"][key] == old_settings[key]

    assert client.post(f"/runs/{new['id']}/start").status_code == 200
    wait_status(client, new["id"], "finished")
    body = {"name": "fresh", "source": "shakespeare", "tokenizer": {"kind": "char"}, "preset": "small",
            "train": {"max_steps": 5, "batch_size": 4, **FAST}}
    fresh = client.post("/runs", json=body).json()["id"]
    client.post(f"/runs/{fresh}/start")
    wait_status(client, fresh, "finished")
    old_last = client.get(f"/runs/{rid}").json()["metrics"][-1]["val_loss"]
    grown_first = first_val_loss(client, new["id"])
    assert grown_first < first_val_loss(client, fresh) - 0.3
    assert abs(grown_first - old_last) < 0.3


def test_versions_count_on_within_the_project(client):
    rid = trained(client)
    v2 = upgrade(client, rid, preset="small").json()
    client.post(f"/runs/{v2['id']}/start")
    wait_status(client, v2["id"], "finished")
    v3 = upgrade(client, v2["id"], name="S GPT 3", model={"n_layer": 8, "n_head": 6, "n_embd": 336, "block_size": 256})
    assert v3.status_code == 200, v3.text
    assert (v3.json()["project"], v3.json()["version"], v3.json()["size_name"]) == (rid, 3, None)


def test_a_smaller_custom_size_is_refused(client):
    rid = trained(client)
    r = upgrade(client, rid, model={"n_layer": 2, "n_head": 4, "n_embd": 128, "block_size": 128})
    assert r.status_code == 400
    assert r.json()["error"] == "An upgrade can't have fewer layers (the old model has 4)."


def test_an_untrained_run_cannot_be_upgraded(client):
    body = {"name": "t", "source": "shakespeare", "tokenizer": {"kind": "char"}, "preset": "tiny"}
    rid = client.post("/runs", json=body).json()["id"]
    r = upgrade(client, rid, preset="small")
    assert r.status_code == 400 and r.json()["error"] == "This run has no trained model yet. Train it first."


def test_a_chat_fine_tune_is_not_upgraded(client):
    rid = trained(client)
    chat = client.post(f"/runs/{rid}/finetune", json={"name": "c", "dataset": "chat-basics",
                                                       "train": {"max_steps": 2, "batch_size": 2, **FAST}}).json()
    client.post(f"/runs/{chat['id']}/start")
    wait_status(client, chat["id"], "finished")
    r = upgrade(client, chat["id"], preset="small")
    assert r.status_code == 400 and r.json()["error"] == "Only models trained on text can be upgraded."


def test_an_upgrade_whose_old_model_was_deleted_cannot_start(client):
    rid = trained(client)
    new = upgrade(client, rid, preset="small").json()
    client.post(f"/runs/{rid}/delete")
    r = client.post(f"/runs/{new['id']}/start")
    assert r.status_code == 400 and r.json()["error"] == "The model this version grows from was deleted."


def test_the_list_shows_each_runs_last_validation_loss(client):
    rid = trained(client)
    metrics = client.get(f"/runs/{rid}").json()["metrics"]
    assert row(client, rid)["val_loss"] == metrics[-1]["val_loss"]
    body = {"name": "t", "source": "shakespeare", "tokenizer": {"kind": "char"}, "preset": "tiny"}
    fresh = client.post("/runs", json=body).json()["id"]
    assert row(client, fresh)["val_loss"] is None

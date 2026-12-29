import torch

from aiw_engine.practice import advantages, answer_mask
from test_share import FAST, client, wait_status  # noqa: F401 (client is a fixture)


def arithmetic_model(client, source="arithmetic", steps=10):
    body = {"name": "Sums", "source": source, "tokenizer": {"kind": "char"},
            "preset": "tiny", "train": {"max_steps": steps, "batch_size": 4, **FAST}}
    rid = client.post("/runs", json=body).json()["id"]
    assert client.post(f"/runs/{rid}/start").status_code == 200
    wait_status(client, rid, "finished")
    return rid


def practise(client, rid, **train):
    body = {"name": "Sums practised", "train": {"max_steps": 6, "batch_size": 2, **FAST, **train}}
    return client.post(f"/runs/{rid}/practice", json=body)


def test_advantages_compare_each_try_with_the_other_tries_at_the_same_sum():
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    assert advantages(rewards, tries=4).tolist() == [0.75, -0.25, -0.25, -0.25, 0.0, 0.0, 0.0, 0.0]


def test_answer_mask_keeps_the_answer_up_to_its_line_end():
    nl = 9
    ids = torch.tensor([[1, 2, nl, 3, 4], [5, 6, 7, 8, 1]])
    assert answer_mask(ids, {nl}).tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]


def test_reward_learning_runs_and_reports_how_many_sums_are_right(client):
    rid = arithmetic_model(client)
    r = practise(client, rid)
    assert r.status_code == 200, r.text
    run = r.json()
    assert (run["kind"], run["parent_name"]) == ("practice", "Sums")
    assert run["settings"]["source"] == "arithmetic" and run["settings"]["parent"] == rid
    assert client.post(f"/runs/{run['id']}/start").status_code == 200
    wait_status(client, run["id"], "finished", timeout=120)
    d = client.get(f"/runs/{run['id']}").json()
    assert [m["step"] for m in d["metrics"]] == [0, 5]
    assert all(0 <= m["accuracy"] <= 1 for m in d["metrics"])
    assert d["samples"] and d["samples"][0]["text"].count("\n") >= 2
    g = client.post(f"/runs/{run['id']}/generate", json={"prompt": "\n12+34=", "max_new_tokens": 4})
    assert g.status_code == 200


def test_reward_learning_with_worked_steps(client):
    rid = arithmetic_model(client, source="arithmetic-steps")
    run = practise(client, rid).json()
    assert client.post(f"/runs/{run['id']}/start").status_code == 200
    wait_status(client, run["id"], "finished", timeout=120)
    assert client.get(f"/runs/{run['id']}").json()["metrics"]


def test_reward_learning_needs_a_model_trained_on_arithmetic(client):
    body = {"name": "Tiny", "source": "shakespeare", "tokenizer": {"kind": "char"},
            "preset": "tiny", "train": {"max_steps": 5, "batch_size": 4, **FAST}}
    rid = client.post("/runs", json=body).json()["id"]
    assert client.post(f"/runs/{rid}/start").status_code == 200
    wait_status(client, rid, "finished")
    r = practise(client, rid)
    assert r.status_code == 400
    assert r.json()["error"] == "Reward learning works with models trained on an arithmetic dataset."


def test_reward_learning_starts_from_the_trained_model(client):
    rid = arithmetic_model(client)
    run = practise(client, rid, max_steps=1).json()
    client.post(f"/runs/{rid}/delete")
    r = client.post(f"/runs/{run['id']}/start")
    assert r.status_code == 400
    assert r.json()["error"] == "The model this run starts from was deleted."


def test_reward_learning_with_a_model_that_also_read_other_texts(client):
    rid = arithmetic_model(client, source=["shakespeare", "arithmetic", "arithmetic-steps"])
    r = practise(client, rid)
    assert r.status_code == 200, r.text
    run = r.json()
    assert client.post(f"/runs/{run['id']}/start").status_code == 200
    wait_status(client, run["id"], "finished", timeout=120)
    d = client.get(f"/runs/{run['id']}").json()
    assert d["metrics"]
    # With both kinds of sums read, it practises the ones with worked steps: "482+039:".
    first = d["samples"][0]["text"]
    assert first[3] == "+" and first[7] == ":"


def test_which_sums_a_model_practises():
    from aiw_engine.api import _worked_steps

    assert _worked_steps("arithmetic") is False and _worked_steps("arithmetic-steps") is True
    assert _worked_steps(["shakespeare", "arithmetic"]) is False
    assert _worked_steps(["arithmetic", "arithmetic-steps"]) is True
    assert _worked_steps(["shakespeare", "alice"]) is None and _worked_steps("shakespeare") is None and _worked_steps(None) is None


def chat_tuned(client, rid, dataset="chat-basics"):
    body = {"name": "Chatty", "dataset": dataset, "train": {"max_steps": 5, "batch_size": 4, **FAST}}
    run = client.post(f"/runs/{rid}/finetune", json=body).json()
    assert client.post(f"/runs/{run['id']}/start").status_code == 200
    wait_status(client, run["id"], "finished", timeout=120)
    return run


def test_a_chat_model_that_knows_sums_can_practise(client):
    chat = chat_tuned(client, arithmetic_model(client, source=["shakespeare", "arithmetic-steps"]))
    assert chat["settings"]["keeps_sums"] is True
    r = practise(client, chat["id"])
    assert r.status_code == 200, r.text
    run = r.json()
    assert run["parent_name"] == "Chatty"
    assert client.post(f"/runs/{run['id']}/start").status_code == 200
    wait_status(client, run["id"], "finished", timeout=120)
    assert client.get(f"/runs/{run['id']}").json()["metrics"]


def test_who_knows_sums():
    from aiw_engine.api import _knows_sums

    sums = {"source": ["shakespeare", "arithmetic"]}
    assert _knows_sums(sums) and _knows_sums({**sums, "kind": "practice"}) and _knows_sums({**sums, "kind": "chat", "keeps_sums": True})
    assert not _knows_sums({**sums, "kind": "chat"})  # fine-tuned before the sums were kept: it has forgotten them
    assert not _knows_sums({"source": "shakespeare"}) and not _knows_sums({"kind": "open"})

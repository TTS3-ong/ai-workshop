import random

import pytest
import torch

from aiw_engine.tokenizers import CharTokenizer
from aiw_engine.model import GPT, ModelConfig
from aiw_engine.hardware import HardwareInfo
from aiw_engine.practice import PracticeTrainer, Task, advantages, rows_that_fit
from aiw_engine.runs import RunStore
from aiw_engine.sizing import GB, PRESETS, assess
from aiw_engine.train import TrainConfig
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


class NumberTasks:
    """Prompts of very different lengths; right is whatever starts with a certain character."""
    max_answer = 12

    def __init__(self):
        r = random.Random(2)
        self.test = [self.new(r) for _ in range(12)]

    def new(self, rng):
        return Task("ab c" * rng.randint(1, 20) + "=", lambda answer: answer[:1] < "c")


def tiny_trainer(tmp_path, block_size=128, rows_at_once=None, **train):
    torch.manual_seed(5)
    tok = CharTokenizer.train("abcdef =\n")
    model = GPT(ModelConfig(vocab_size=tok.vocab_size, block_size=block_size, n_layer=1, n_head=2, n_embd=32, dropout=0.0))
    cfg = TrainConfig(**{"max_steps": 40, "batch_size": 8, "learning_rate": 3e-3, **train})
    return PracticeTrainer(RunStore(tmp_path).create("x", {}), cfg, tok, model, "cpu", tasks=NumberTasks(), rows_at_once=rows_at_once, ckpt_meta={})


@pytest.mark.parametrize("block_size", [128, 24])  # with room for everything, and with a window that has to move on
def test_answers_written_side_by_side_are_the_same_as_alone(tmp_path, block_size):
    p = tiny_trainer(tmp_path, block_size)
    prompts = [p.tok.encode(t.prompt) for t in p.tasks.test]
    together = p.writer.write(prompts, greedy=True)
    assert [a.tolist() for a in together] == [p.writer.write([q], greedy=True)[0].tolist() for q in prompts]
    for a in together:
        text = p.tok.decode(a.tolist())
        assert 1 <= len(a) <= 12 and "\n" not in text[:-1] and (text.endswith("\n") or len(a) == 12)


def test_rewarded_answers_become_more_likely(tmp_path):
    p = tiny_trainer(tmp_path)
    rewards = []
    for _ in range(40):
        rewards.append(p._train_step()[0]["reward"])
        p.step += 1
    assert sum(rewards[-5:]) / 5 > sum(rewards[:5]) / 5 + 0.3


def test_learning_in_parts_changes_the_model_the_same_way(tmp_path):
    whole, parts = tiny_trainer(tmp_path / "a"), tiny_trainer(tmp_path / "b", rows_at_once=5)
    parts.writer.at_once = None  # so that chance gives both the same answers
    sizes = []
    parts.model.register_forward_pre_hook(lambda _, args: sizes.append(len(args[0])))
    for p in (whole, parts):
        torch.manual_seed(7)
        fields, n = p._train_step()
        assert n > 0
    assert len(sizes) > 1 and max(sizes) <= 5
    for a, b in zip(whole.model.parameters(), parts.model.parameters()):
        assert torch.allclose(a, b, atol=1e-5)


def test_long_lists_of_answers_are_written_in_parts(tmp_path, monkeypatch):
    whole, parts = tiny_trainer(tmp_path / "a"), tiny_trainer(tmp_path / "b", rows_at_once=1)
    prompts = [whole.tok.encode(t.prompt) for t in whole.tasks.test]
    sizes, write = [], parts.writer._together
    monkeypatch.setattr(parts.writer, "_together", lambda some, greedy: sizes.append(len(some)) or write(some, greedy))
    assert [a.tolist() for a in parts.writer.write(prompts * 2, True)] == [a.tolist() for a in whole.writer.write(prompts * 2, True)]
    assert max(sizes) <= 4


def test_a_medium_model_can_practise_chat_on_a_home_gpu():
    medium = PRESETS["medium"].model_config(4096)
    gpu = HardwareInfo("cuda", "GPU", 16 * GB, 32 * GB, 8, 100 * GB)
    assert assess(medium, gpu, 192).status == "too_big"
    rows, fit = rows_that_fit(medium, gpu, 192)
    assert fit.status == "fits" and 16 <= rows < 192
    assert fit == assess(medium, gpu, rows)
    # Where everything fits at once nothing is split, and where one row is too much it says so.
    assert rows_that_fit(PRESETS["tiny"].model_config(100), gpu, 192)[0] == 192
    small = HardwareInfo("cpu", None, None, 1 * GB, 2, 100 * GB)
    assert rows_that_fit(PRESETS["xl"].model_config(4096), small, 192)[1].status == "too_big"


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
    assert run["settings"]["rows_at_once"] == 16  # 2 sums, 8 tries each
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
    assert not _knows_sums({**sums, "kind": "practice", "keeps_sums": False})  # practised chat after that
    assert not _knows_sums({"source": "shakespeare"}) and not _knows_sums({"kind": "open"})


def test_a_chat_model_practises_chat_tasks(client):
    chat = chat_tuned(client, arithmetic_model(client, source=["shakespeare", "arithmetic"]), dataset="everyday-chat")
    run = client.post(f"/runs/{chat['id']}/practice", json={"name": "Better", "tasks": "chat", "train": {"max_steps": 5, "batch_size": 2, **FAST}}).json()
    s = run["settings"]
    assert (s["tasks"], s["dataset"], s["memory"], s["keeps_sums"]) == ("chat", "everyday-chat", True, True)
    assert client.post(f"/runs/{run['id']}/start").status_code == 200
    wait_status(client, run["id"], "finished", timeout=120)
    d = client.get(f"/runs/{run['id']}").json()
    assert [m["step"] for m in d["metrics"]] == [0, 5]
    text = d["samples"][0]["text"]
    assert text.startswith("User: ") and text.count("Assistant: ") >= 3 and text.count("✓") + text.count("✗") >= 3
    # It can practise again, chat or sums.
    assert client.post(f"/runs/{run['id']}/practice", json={"name": "Again", "tasks": "chat"}).status_code == 200
    assert client.post(f"/runs/{run['id']}/practice", json={"name": "Sums"}).status_code == 200


def test_chat_tasks_need_the_everyday_conversations(client):
    rid = arithmetic_model(client)
    r = client.post(f"/runs/{rid}/practice", json={"name": "No", "tasks": "chat"})
    assert r.status_code == 400
    assert r.json()["error"] == "Chat tasks work with models fine-tuned on Everyday chat and instructions."
    chat = chat_tuned(client, rid)
    assert client.post(f"/runs/{chat['id']}/practice", json={"name": "No", "tasks": "chat"}).status_code == 400

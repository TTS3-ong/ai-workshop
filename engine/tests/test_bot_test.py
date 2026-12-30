"""The bot test: fixed questions, a score for each skill, kept with the step that was tested."""

import random

from aiw_engine.chat_tasks import SKILLS
from aiw_engine.facts import FACTS
from aiw_engine.practice import BOT_TEST, ChatTasks, Writer
from aiw_engine.tokenizers import CharTokenizer
from test_share import FAST, client, wait_status  # noqa: F401 (client is a fixture)

TOK = CharTokenizer.train("\n" + "".join(map(chr, range(32, 127))))
TRAIN = {"max_steps": 5, "batch_size": 4, **FAST}


def finished(client, rid):
    assert client.post(f"/runs/{rid}/start").status_code == 200
    wait_status(client, rid, "finished", timeout=120)
    return rid


def bots(client, dataset="everyday-chat"):
    body = {"name": "Tiny", "source": ["shakespeare", "arithmetic"], "tokenizer": {"kind": "char"}, "preset": "tiny", "train": TRAIN}
    base = finished(client, client.post("/runs", json=body).json()["id"])
    chat = client.post(f"/runs/{base}/finetune", json={"name": "Chatty", "dataset": dataset, "train": TRAIN}).json()["id"]
    return base, finished(client, chat)


def test_the_questions_are_always_the_same_and_never_practised():
    tasks = ChatTasks(TOK)
    assert list(tasks.bot_test) == [*SKILLS, "facts"] and all(len(q) == BOT_TEST for q in tasks.bot_test.values())
    asked = {s: [t.prompt for t in q] for s, q in tasks.bot_test.items()}
    assert asked == {s: [t.prompt for t in q] for s, q in ChatTasks(TOK).bot_test.items()}
    r = random.Random(0)
    assert not {p for q in asked.values() for p in q} & {tasks.new(r).prompt for _ in range(3000)}
    assert all("Notes: " in p for s in ("memory", "not told") for p in asked[s])


def test_a_bot_gets_a_score_for_each_skill_and_keeps_it(client, monkeypatch):
    base, chat = bots(client, dataset="everyday-facts")
    before = client.get(f"/runs/{chat}/bot-test").json()
    assert before["questions"] == BOT_TEST and before["right"] == {} and "spelling" in before["skills"]

    # A bot this small gets nothing right, so 7 of its answers are swapped for right ones.
    real, asked = Writer.right, []
    monkeypatch.setattr(Writer, "right", lambda self, a, t: asked.append(t.prompt) or real(self, a, t) or len(asked) <= 7)
    r = client.post(f"/runs/{chat}/bot-test", json={"skill": "spelling"})
    assert r.status_code == 200, r.text
    assert r.json()["right"] == {"spelling": 7} and len(asked) == BOT_TEST
    monkeypatch.setattr(Writer, "right", real)
    after = client.post(f"/runs/{chat}/bot-test", json={"skill": "opposites"}).json()
    assert after["right"] == {"spelling": 7, "opposites": 0}
    assert client.get(f"/runs/{chat}/bot-test").json() == after

    assert client.post(f"/runs/{chat}/bot-test", json={"skill": "cooking"}).status_code == 400
    # Other weights make the score out of date.
    run = client.app.state.store.get(chat)
    run.save_checkpoint(run.load_checkpoint())
    assert client.get(f"/runs/{chat}/bot-test").json()["right"] == {}


def test_facts_are_asked_in_words_the_bot_has_not_read():
    from aiw_engine import facts

    read = {m["content"].lower().rstrip("?.!") for c in facts.conversations() for m in c if m["role"] == "user"}
    asked = {t.prompt.split("\n")[0].removeprefix("User: ").lower().rstrip("?.!") for t in ChatTasks(TOK).bot_test["facts"]}
    assert len(asked) == BOT_TEST and not asked & read
    assert max(len(says) for *_, says in FACTS) < ChatTasks(TOK).max_test_answer
    # A tokenizer that can't write the facts: the bot is not asked about them.
    few = CharTokenizer.train("User: Assistant:\nplus minus is What 0123456789?.Hwmuch")
    assert "facts" not in ChatTasks(few, notes=False).bot_test


def test_only_bots_that_learned_these_skills_are_tested(client):
    base, chat = bots(client, dataset="chat-basics")
    for rid in (base, chat):
        assert client.get(f"/runs/{rid}/bot-test").json() == {"skills": [], "questions": BOT_TEST, "right": {}}
        assert client.post(f"/runs/{rid}/bot-test", json={"skill": "sums"}).status_code == 400
    assert client.get("/runs/nope/bot-test").status_code == 404

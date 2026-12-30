import json

import pytest

from aiw_engine.models import Models
from aiw_engine.runs import RunStore
from test_share import client  # noqa: F401 (client is a fixture)


def step(store, name, kind="pretrain", parent=None, trained=True, **settings):
    """A run as an engine before 0.4.9 left it: it knows its parent, not its model."""
    run = store.create(name, {"kind": kind, **({"parent": parent.id} if parent else {}), **settings})
    if trained:
        run.checkpoint_path.write_bytes(b"x")
    return run


@pytest.fixture
def five(tmp_path):
    """The runs that one model used to turn into."""
    store = RunStore(tmp_path)
    base = step(store, "Medium")
    chat = step(store, "Medium (chat)", "chat", base)
    practised = step(store, "Medium (chat) (practised)", "practice", chat)
    again = step(store, "Medium (chat) (practised) (chat)", "chat", practised)
    other = step(store, "Small")
    return store, base, chat, practised, again, other


def test_all_steps_of_a_model_are_one_model_with_one_name(five):
    store, base, chat, practised, again, other = five
    m = Models(store)
    assert [r.id for r in m.members(base.id)] == [again.id, practised.id, chat.id, base.id]
    assert m.name(base.id) == "Medium" and m.members(other.id)[0].name == "Small"
    assert m.in_use(base.id) == again.id


def test_a_step_without_weights_is_not_in_use_yet(five):
    store, base, _, _, again, _ = five
    step(store, "Medium", "practice", again, trained=False)
    assert Models(store).in_use(base.id) == again.id


def test_going_back_lasts_until_the_next_step(five):
    store, base, chat, *_ = five
    Models(store).go_back(store.get(chat.id))
    assert Models(store).in_use(base.id) == chat.id
    Models(store).go_back(store.get(base.id))
    assert Models(store).in_use(base.id) == base.id
    new = step(store, "Medium", "chat", base)
    assert Models(store).in_use(base.id) == new.id


@pytest.mark.parametrize("gone", [["base"], ["chat"], ["base", "chat"], ["chat", "base"], ["practised", "base", "chat"]])
def test_deleting_steps_keeps_the_others_together(five, gone):
    store, base, chat, practised, again, _ = five
    runs = {"base": base, "chat": chat, "practised": practised, "again": again}
    Models(store).save_notes(base.id, [{"about": "name", "text": "Your name is Tom."}])
    for name in gone:
        Models(store).delete(store.get(runs[name].id))
    m = Models(store)
    assert {r.id for r in m.members(base.id)} == {r.id for n, r in runs.items() if n not in gone}
    assert m.name(base.id) == "Medium"
    assert m.notes(base.id)[0]["text"] == "Your name is Tom."


def test_the_memory_goes_with_the_last_step(five):
    store, base, chat, practised, again, _ = five
    Models(store).save_notes(base.id, [{"about": "name", "text": "Your name is Tom."}])
    for r in (base, chat, practised, again):
        Models(store).delete(store.get(r.id))
    assert not list(store.root.glob("*.memory.json"))


def test_the_memories_of_older_versions_become_one(five):
    store, base, chat, practised, again, _ = five
    (chat.dir / "memory.json").write_text(json.dumps([{"about": "name", "text": "Your name is Tom."}, {"about": "home", "text": "You live in Rome."}]))
    (again.dir / "memory.json").write_text(json.dumps([{"about": "name", "text": "Your name is Ann."}]))
    m = Models(store)
    assert [n["text"] for n in m.notes(base.id)] == ["You live in Rome.", "Your name is Ann."]
    m.save_notes(base.id, m.notes(base.id)[:1])
    assert [n["text"] for n in Models(store).notes(base.id)] == ["You live in Rome."]
    assert not list(store.root.glob("*/memory.json"))  # what was forgotten is really gone


def test_deleting_an_old_step_keeps_what_it_remembered(five):
    store, base, chat, *_ = five
    (chat.dir / "memory.json").write_text(json.dumps([{"about": "name", "text": "Your name is Tom."}]))
    Models(store).delete(store.get(chat.id))
    assert [n["text"] for n in Models(store).notes(base.id)] == ["Your name is Tom."]


def test_the_app_sees_models_and_can_go_back_and_delete_them(client):
    store = client.app.state.store if hasattr(client.app.state, "store") else RunStore(client.app.state.data_dir / "runs")
    base = step(store, "Medium", model={}, tokenizer={"kind": "char", "vocab_size": 5})
    chat = step(store, "Medium (chat)", "chat", base, model={}, tokenizer={"kind": "char", "vocab_size": 5}, memory=True)
    other = step(store, "Small", model={}, tokenizer={"kind": "char", "vocab_size": 5})

    def seen():
        return {r["id"]: (r["model_id"], r["model_name"], r["in_use"]) for r in client.get("/runs").json()}

    assert seen() == {base.id: (base.id, "Medium", False), chat.id: (base.id, "Medium", True), other.id: (other.id, "Small", True)}
    r = client.post(f"/runs/{base.id}/use")
    assert r.status_code == 200 and r.json()["in_use"] is True
    assert seen()[chat.id][2] is False
    assert client.post("/runs/nope/use").status_code == 404
    empty = step(store, "Empty", trained=False, model={}, tokenizer={"kind": "char", "vocab_size": 5})
    assert client.post(f"/runs/{empty.id}/use").status_code == 400

    assert set(client.post(f"/runs/{chat.id}/delete-model").json()["deleted"]) == {base.id, chat.id}
    assert set(seen()) == {other.id, empty.id}

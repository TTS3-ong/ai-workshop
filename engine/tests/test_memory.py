import json
import random
import zipfile

import pytest

from aiw_engine.chat import chat_prompt, notes_for
from aiw_engine.memory import MOST_NOTES, MOST_SHOWN, learn, ranked, updated
from aiw_engine.tokenizers import CharTokenizer
from test_share import FAST, client, wait_status  # noqa: F401 (client is a fixture)


def told(message, asked=""):
    return [n["text"] for n in learn(message, asked)]


@pytest.mark.parametrize(("message", "notes"), [
    ("My name is Tom", ["Your name is Tom."]),
    ("hi, my name is tom", ["Your name is Tom."]),
    ("Hi! I'm Sarah.", ["Your name is Sarah."]),
    ("I’m Laura and I like tea", ["Your name is Laura.", "You like tea."]),
    ("My name is Ida. I love hiking!", ["Your name is Ida.", "You like hiking."]),
    ("I don't like fish.", ["You do not like fish."]),
    ("i like my dog because he is nice", ["You like your dog."]),
    ("My favourite color is blue", ["Your favorite color is blue."]),
    ("I have a cat named Momo", ["You have a cat named Momo."]),
    ("my dog's name is rex", ["You have a dog named Rex."]),
    ("My sister is called Anna", ["Your sister is called Anna."]),
    ("i live in new york with my wife", ["You live in New York."]),
    ("I'm from Poland", ["You are from Poland."]),
    ("I'm 12 years old", ["You are 12 years old."]),
    ("I am a teacher", ["You are a teacher."]),
    ("Remember that my key is under the mat", ["Your key is under the mat."]),
])
def test_facts_about_the_user_become_notes(message, notes):
    assert told(message) == notes


@pytest.mark.parametrize("message", [
    "Hello!", "I'm sad", "I am Happy", "hello, i am tired", "I'm German", "my name is not important", "call me later", "What do I like?", "Do you know my name?",
    "I love it", "I love you", "My brother is sick", "My dog is old", "I would like a story", "I can not sleep", "", "   ", "...",
])
def test_other_messages_do_not(message):
    assert told(message) == []


def test_an_answer_to_the_bots_question_is_a_fact_too():
    asked = "How nice! What is the name of your dog?"
    assert told("Rex.", asked) == told("its name is rex", asked) == ["You have a dog named Rex."]
    assert told("no", asked) == told("I don't know", asked) == told("Rex.") == []


def test_a_new_note_replaces_the_one_about_the_same_thing():
    notes = updated([], learn("My name is Tom. I like pizza. I have a dog named Rex."))
    notes = updated(notes, learn("My name is Ann. I don't like pizza. I have a dog."))
    assert [n["text"] for n in notes] == ["You have a dog named Rex.", "Your name is Ann.", "You do not like pizza."]
    for i in range(50):
        notes = updated(notes, learn(f"I like number {i}"))
    assert len(notes) == MOST_NOTES and notes[-1]["text"] == "You like number 49."


def test_the_notes_that_fit_the_message_are_shown():
    notes = updated([], learn("My name is Tom. I have a dog named Rex. I live in Rome. " + " ".join(f"I like number {i}." for i in range(20))))
    assert ranked(notes, "What is my dog called?")[0]["text"] == "You have a dog named Rex."
    assert ranked(notes, "Where do I live?")[0]["text"] == "You live in Rome."
    assert "Your name is Tom." in [n["text"] for n in ranked(notes, "Who am I?")]
    assert len(ranked(notes, "hello")) == MOST_SHOWN

    tok = CharTokenizer.train("".join(map(chr, range(32, 127))) + "\n")
    shown = notes_for(notes, "Where do I live?", tok, 300)
    assert chat_prompt(shown, "Where do I live?").startswith("Notes: ") and "You live in Rome." in shown[0]["content"]
    assert notes_for(notes, "Where do I live?", tok, 60)[0]["content"] == "You live in Rome."  # little room: only the best
    assert notes_for(notes, "x" * 500, tok, 300) == [] == notes_for([], "hi", tok, 300)
    assert notes_for(notes, "Where do I live?", CharTokenizer.train("Notes: abc"), 300) == []  # never with gaps


def test_the_bot_learns_notes_in_the_words_they_are_saved_in():
    """Told by the user, each fact becomes exactly the note the everyday conversations have."""
    from aiw_engine import everyday

    r = random.Random(3)
    for _ in range(300):
        for about in everyday.TOLD:
            p = r.choice(everyday.PETS if about == "pet" else everyday.FAMILY)
            for text in everyday.note(r, about, p).split(". "):
                text = text.rstrip(".") + "."
                says = text.replace("Your", "My").replace("your", "my").replace("You are", "I am").replace("You", "I")
                assert told(says) == [text], says


def bot(client, dataset="everyday-chat"):
    parent = client.post("/runs", json={"name": "Tiny", "source": "shakespeare", "tokenizer": {"kind": "char"},
                                        "preset": "tiny", "train": {"max_steps": 2, "batch_size": 4, **FAST}}).json()["id"]
    client.post(f"/runs/{parent}/start")
    wait_status(client, parent, "finished")
    rid = client.post(f"/runs/{parent}/finetune", json={"name": "Bot", "dataset": dataset, "train": {"max_steps": 2, "batch_size": 4, **FAST}}).json()["id"]
    client.post(f"/runs/{rid}/start")
    wait_status(client, rid, "finished")
    return rid


def say(client, rid, *turns):
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(turns)]
    r = client.post(f"/runs/{rid}/chat", json={"messages": messages, "max_new_tokens": 5})
    assert r.status_code == 200, r.text


def test_a_bot_remembers_and_forgets(client, tmp_path, monkeypatch):
    import aiw_engine.api as api

    rid = bot(client)
    path = f"/runs/{rid}/memory"
    assert client.get(path).json() == {"available": True, "notes": []}
    prompts = []
    write = api.write_reply
    monkeypatch.setattr(api, "write_reply", lambda model, tok, prompt, *a: prompts.append(prompt) or write(model, tok, prompt, *a))
    say(client, rid, "My name is Tom.")
    assert prompts[-1] == "User: My name is Tom.\nAssistant: "
    say(client, rid, "Who am I?")  # a new conversation
    assert prompts[-1] == "Notes: Your name is Tom.\nUser: Who am I?\nAssistant: "
    say(client, rid, "My name is Ann.")  # the old name is not shown any more
    assert prompts[-1] == "User: My name is Ann.\nAssistant: "
    assert client.get(path).json()["notes"] == ["Your name is Ann."]

    # A shared model leaves the notes behind.
    file = tmp_path / "bot.aiw"
    assert client.post(f"/runs/{rid}/export", json={"path": str(file)}).status_code == 200
    with zipfile.ZipFile(file) as z:
        assert "memory.json" not in z.namelist() and "Ann" not in json.dumps(json.loads(z.read("run.json")))

    # Imported, it is a model of its own, not another step of this one.
    copy = client.post("/runs/import", json={"path": str(file)}).json()
    assert copy["model_id"] == copy["id"] and copy["in_use"] is True
    assert client.get(f"/runs/{copy['id']}/memory").json() == {"available": True, "notes": []}

    r = client.post(f"{path}/forget", json={"text": "Your name is Ann."})
    assert r.status_code == 200 and r.json() == {"available": True, "notes": []}
    say(client, rid, "Who am I?")
    assert prompts[-1] == "User: Who am I?\nAssistant: "


def test_a_bot_that_never_saw_notes_has_no_memory(client):
    rid = bot(client, dataset="chat-basics")
    say(client, rid, "My name is Tom.")
    assert client.get(f"/runs/{rid}/memory").json() == {"available": False, "notes": []}
    assert client.get("/runs/nope/memory").status_code == 404


def test_a_model_keeps_its_memory_when_it_goes_on_learning(client):
    rid = bot(client)
    say(client, rid, "My name is Tom.")
    run = client.post(f"/runs/{rid}/practice", json={"name": "Bot", "tasks": "chat", "train": {"max_steps": 1, "batch_size": 1, **FAST}}).json()
    assert client.get(f"/runs/{run['id']}/memory").json() == {"available": True, "notes": ["Your name is Tom."]}
    client.post(f"/runs/{run['id']}/memory/forget", json={"text": "Your name is Tom."})
    assert client.get(f"/runs/{rid}/memory").json()["notes"] == []

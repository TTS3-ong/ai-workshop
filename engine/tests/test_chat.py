import json

import pytest
import torch

from aiw_engine.chat import (
    END,
    ChatExamples,
    chat_prompt,
    cut_reply,
    fit_prompt,
    load_conversations,
    normalize,
    render,
)
from aiw_engine.data import DataError, load_text
from aiw_engine.tokenizers import CharTokenizer


def test_render_marks_only_assistant_text_as_trained():
    conv = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
    assert render(conv) == [("User: Hi\n", False), ("Assistant: ", False), ("Hello!\n\n", True)]


def test_normalize_collapses_blank_lines():
    assert normalize("  a\n\n\nb  ") == "a\nb"


def _write(tmp_path, name, lines):
    folder = tmp_path / "chat"
    folder.mkdir(exist_ok=True)
    (folder / name).write_text("\n".join(lines), encoding="utf-8")
    return name


def test_load_messages_and_dolly_formats(tmp_path):
    name = _write(tmp_path, "x.jsonl", [
        json.dumps({"instruction": "instr", "context": "ctx", "response": "resp"}),
        json.dumps({"messages": [{"role": "user", "content": "only a question"}]}),
        json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}),
    ])
    convs = load_conversations(name, tmp_path)
    assert convs == [
        [{"role": "user", "content": "instr\nctx"}, {"role": "assistant", "content": "resp"}],
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
    ]


def test_load_bad_json_names_the_line(tmp_path):
    name = _write(tmp_path, "bad.jsonl", [
        json.dumps({"instruction": "i", "context": "", "response": "r"}),
        "{not json",
    ])
    with pytest.raises(DataError, match="Line 2 of"):
        load_conversations(name, tmp_path)


def test_load_file_outside_the_chat_folder_is_refused(tmp_path):
    with pytest.raises(DataError):
        load_conversations("../secret.jsonl", tmp_path)


def test_load_with_no_assistant_reply_is_an_error(tmp_path):
    name = _write(tmp_path, "empty.jsonl", [json.dumps({"messages": [{"role": "user", "content": "q"}]})])
    with pytest.raises(DataError, match="no conversations with an assistant reply"):
        load_conversations(name, tmp_path)


def test_builtin_set_fits_shakespeare_characters(tmp_path):
    convs = load_conversations("chat-basics", tmp_path)
    assert len(convs) == 150
    exchanges = [sum(1 for m in c if m["role"] == "assistant") for c in convs]
    assert exchanges.count(1) == 120 and exchanges.count(2) == 30
    allowed = set(load_text("shakespeare")) - {"3"}
    for conv in convs:
        for m in conv:
            assert set(m["content"]) <= allowed, m["content"]
            if m["role"] == "assistant":
                assert len(m["content"]) <= 200


def _builtin_text(tmp_path):
    convs = load_conversations("chat-basics", tmp_path)
    return convs, "".join(t for c in convs for t, _ in render(c))


def test_examples_ignore_non_assistant_positions(tmp_path):
    convs, text = _builtin_text(tmp_path)
    tok = CharTokenizer.train(text)
    ex = ChatExamples(convs, tok, block_size=256)
    x, y = ex.get("train", 8, "cpu")
    assert x.shape == y.shape == (8, 256)
    # rebuild the expected labels for a single conversation and compare
    conv = convs[0]
    ids, labels = [], []
    for seg, trained in render(conv):
        enc = tok.encode(seg)
        ids += enc
        labels += enc if trained else [-100] * len(enc)
    one = ChatExamples([conv, conv], tok, block_size=256)
    x1, y1 = one.get("train", 1, "cpu")
    n = len(ids) - 1
    assert x1[0, :n].tolist() == ids[:-1]
    assert y1[0, :n].tolist() == labels[1:]
    assert (y1[0, n:] == -100).all()
    assert (y1[0, :n] != -100).any()


def test_unknown_characters_are_dropped_and_counted():
    # "abc " plus the characters of the chat template itself
    tok = CharTokenizer.train("abc " + "User: \nAssistant: ")
    conv = [{"role": "user", "content": "abcé9"}, {"role": "assistant", "content": "abc"}]
    ex = ChatExamples([conv], tok, block_size=64)
    assert ex.dropped_chars == 2
    x, _ = ex.get("train", 1, "cpu")
    used = x[0][: len("User: abc\nAssistant: abc\n\n") - 1]
    assert 0 not in used.tolist()


def test_chat_prompt_and_cut_reply():
    assert chat_prompt([], "Hi") == "User: Hi\nAssistant: "
    assert cut_reply("Sure.\n\nUser: x") == "Sure."
    assert END == "\n\n"


def test_fit_prompt_keeps_newest_tokens():
    assert fit_prompt(list(range(10)), 4) == [6, 7, 8, 9]


class Echo(torch.nn.Module):
    """Writes "a" forever (never the end marker) and records what it was shown."""

    block_size = 16

    def __init__(self, tok):
        super().__init__()
        self.tok, self.seen = tok, []

    def generate(self, idx, n, temperature=1.0, top_k=None):
        self.seen.append(idx.shape[1])
        new = torch.tensor([self.tok.encode("a" * n)], dtype=torch.long)
        return torch.cat([idx, new], dim=1)


def test_write_reply_stops_at_the_length_limit_and_keeps_the_newest_prompt():
    from aiw_engine.chat import write_reply

    tok = CharTokenizer.train("abc User:Asint\n")
    model = Echo(tok)
    reply = write_reply(model, tok, chat_prompt([], "b" * 100), 5, 1.0, None, "cpu")
    assert reply == "aaaaa"
    assert model.seen[0] == 11  # block_size 16 - 5 new tokens


def test_conversations_are_cleaned_like_the_models_text():
    """A model trained on lowercased ASCII text still reads "User: " and "Café" (as "user: " and "cafe")."""
    from aiw_engine.chat import clean_for_chat

    tok = CharTokenizer.train("user: assistant: hello cafe yes\n")
    conv = [[{"role": "user", "content": "Hello Café"}, {"role": "assistant", "content": "Yes"}]]
    clean = {"lowercase": True, "ascii_only": True, "collapse_whitespace": True}
    assert ChatExamples(conv, tok, 64).dropped_chars > 0
    assert ChatExamples(conv, tok, 64, clean=clean).dropped_chars == 0
    assert clean_for_chat("User: Hi  there\n\nAssistant: ", clean) == "user: hi  there\n\nassistant: "
    assert clean_for_chat("Mixed Case", None) == "Mixed Case"


# --- everyday chat and instructions ---------------------------------------------
def test_everyday_conversations_are_always_the_same_and_well_formed(tmp_path):
    from aiw_engine import everyday

    convs = load_conversations("everyday-chat", tmp_path)
    everyday.conversations.cache_clear()
    assert everyday.conversations() == convs and len(convs) == everyday.CONVERSATIONS + everyday.WITH_NOTES
    assert sum(c[0]["role"] == "notes" for c in convs) == everyday.WITH_NOTES
    assert len({json.dumps(c) for c in convs}) > 0.8 * len(convs)
    for c in convs:
        talk = c[1:] if c[0]["role"] == "notes" else c
        assert [m["role"] for m in talk] == ["user", "assistant"] * (len(talk) // 2) != []
        for m in c:
            assert m["content"] == normalize(m["content"]) != "" and m["content"].isascii() and "{" not in m["content"]
    # Nearly all fit in the context of a Medium model that reads letters.
    long = sum(len("".join(t for t, _ in render(c))) > 512 for c in convs)
    assert long < 0.01 * len(convs)


def test_everyday_answers_are_right():
    import random
    import re

    from aiw_engine import everyday

    r = random.Random(1)
    for _ in range(300):
        q, says = everyday.add(r)[0]
        x, y = map(int, re.findall(r"\d+", q))
        assert says.endswith(f" is {x - y if 'minus' in q else x + y}.")
        for q, says in everyday.is_it(r):
            if says.startswith("Yes"):
                assert q[3:-1].split(" ", 1)[0].lower() in says.lower()
        q, says = everyday.bigger(r)[0]
        if says.count(" than "):
            assert ("bigger" in q) == ("bigger" in says)


def test_everyday_conversations_the_tokenizer_cannot_write_are_left_out(tmp_path):
    from aiw_engine.chat import readable

    convs = load_conversations("everyday-chat", tmp_path)
    shakespeare = CharTokenizer.train(load_text("shakespeare"))  # knows no digits but 3
    kept = readable("everyday-chat", convs, shakespeare)
    assert 10_000 < len(kept) < len(convs)
    assert ChatExamples(kept[:2000], shakespeare, 256).dropped_chars == 0
    nothing = CharTokenizer.train("xyz")
    assert readable("everyday-chat", convs, nothing) == convs
    assert readable("mine.jsonl", convs, shakespeare) == convs


def test_a_long_chat_keeps_whole_messages():
    from aiw_engine.chat import recent

    tok = CharTokenizer.train("User: Assistant: abcdefghij\n")
    history = [{"role": role, "content": c * 20} for c in "abcd" for role in ("user", "assistant")]
    whole = len(chat_prompt(history, "e"))
    assert recent(history, "e", tok, whole) == history
    assert recent(history, "e", tok, whole - 1) == history[2:]
    assert recent(history, "e", tok, len(chat_prompt(history[6:], "e"))) == history[6:]
    assert recent(history, "e" * 500, tok, 100) == []


def test_the_model_is_asked_other_questions_from_the_held_back_conversations(tmp_path):
    from aiw_engine.chat import sample_prompts

    tok = CharTokenizer.train(load_text("shakespeare"))
    asked = {}
    for source in ("everyday-chat", "chat-basics"):
        convs = load_conversations(source, tmp_path)
        prompts = asked[source] = sample_prompts(convs, tok, seed=1)
        assert len(prompts) >= 10 and len(set(prompts)) == len(prompts)
        assert not any("  " in p for p in prompts)  # no gaps where a number was
        assert prompts == sample_prompts(convs, tok, seed=1)  # a resumed run goes on with the same list
        assert all(p.startswith(("User: ", "Notes: ")) and p.endswith("\nAssistant: ") for p in prompts)
        assert all(p.count("\n") == (2 if p.startswith("Notes") else 1) for p in prompts)
    assert asked["everyday-chat"][:10] != asked["chat-basics"][:10]
    basics = load_conversations("chat-basics", tmp_path)
    held = {c[0]["content"] for c in basics[-15:]}
    byte_like = CharTokenizer.train("".join(m["content"] for c in basics for m in c) + "User: Assistant: \n")
    assert {p[len("User: "):].split("\n")[0] for p in sample_prompts(basics, byte_like, seed=1)} <= held


def test_without_a_short_question_the_model_is_asked_who_it_is():
    from aiw_engine.chat import sample_prompts

    tok = CharTokenizer.train("abc")
    long = [[{"role": "user", "content": "a" * 200}, {"role": "assistant", "content": "b"}]]
    assert sample_prompts(long, tok, seed=1) == ["User: Hello! Who are you?\nAssistant: "]


def test_a_model_that_knows_sums_goes_on_reading_a_few_of_them(tmp_path):
    import re

    tok = CharTokenizer.train(load_text("shakespeare") + "0123456789+=:.,")
    convs = load_conversations("chat-basics", tmp_path)

    def sum_rows(ex, split):
        rows = [tok.decode(x.tolist()) for _ in range(100) for x in ex.get(split, 16, "cpu")[0]]
        return [r for r in rows if not r.startswith("User")]

    both = ChatExamples(convs, tok, 256, sums=[True, False])
    rows = sum_rows(both, "train")
    assert 60 < len(rows) < 150  # 1 in 16 of 1,600
    assert any(re.match(r"\n\d{3}\+\d{3}: .*Answer \d+\n", r) for r in rows)
    assert any(re.match(r"\n\d+\+\d+=\d+\n", r) for r in rows)
    assert sum_rows(both, "val") == []  # the check stays about conversations
    assert sum_rows(ChatExamples(convs, tok, 256), "train") == []

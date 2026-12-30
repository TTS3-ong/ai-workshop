"""Everyday chat and simple facts: every fact has one answer, and the everyday conversations stay."""

import json
from collections import Counter

from aiw_engine import everyday, facts
from aiw_engine.chat import load_conversations


def test_every_question_has_one_answer():
    questions = Counter(q.lower() for ways, test, _ in facts.FACTS for q in [*ways, test])
    assert len(facts.FACTS) > 200 and set(questions.values()) == {1}
    for ways, test, says in facts.FACTS:
        assert len(ways) >= 3 and test not in ways
        assert says.endswith(".") and says.isascii() and "|" not in says
        assert all(q[0].isupper() and q[-1] in "?." and "{" not in q for q in [*ways, test])


def test_the_everyday_conversations_say_nothing_else_about_them():
    answers = {}
    for c in everyday.conversations():
        for a, b in zip(c, c[1:]):
            if a["role"] == "user":
                answers.setdefault(a["content"].lower().rstrip("?.! "), set()).add(b["content"])
    asked = {q.lower().rstrip("?.! ") for ways, test, _ in facts.FACTS for q in [*ways, test]}
    assert not asked & set(answers)


def test_the_set_has_the_everyday_conversations_and_all_facts(tmp_path):
    convs = load_conversations("everyday-facts", tmp_path)
    facts.conversations.cache_clear()
    assert facts.conversations() == convs and len(convs) == everyday.CONVERSATIONS + everyday.WITH_NOTES + facts.CONVERSATIONS
    assert not Counter(map(json.dumps, everyday.conversations())) - Counter(map(json.dumps, convs))
    said = Counter(m["content"] for c in convs for m in c if m["role"] == "assistant")
    assert min(said[says] for *_, says in facts.FACTS) > 50

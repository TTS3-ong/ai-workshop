import random

import pytest

from aiw_engine.chat_tasks import SKILLS, chat_task, is_right
from aiw_engine.practice import ChatTasks
from aiw_engine.tokenizers import CharTokenizer


@pytest.mark.parametrize("skill", SKILLS)
def test_every_task_ends_where_the_bot_starts_to_write_and_has_a_right_answer(skill):
    r = random.Random(7)
    for _ in range(300):
        prompt, answers = chat_task(r, skill)
        assert prompt.endswith("Assistant: ") and prompt.count("User: ") == 1
        assert ("Notes: " in prompt) == (skill in ("memory", "not told"))
        assert answers and all(is_right(x, answers) and len(x) <= 80 for x in answers)


def test_only_the_whole_answer_is_right():
    answers = ["The opposite of hot is cold.", "Cold"]
    assert is_right("The opposite of hot is cold.", answers) and is_right(" Cold. ", answers) and is_right("Cold", answers)
    assert not is_right("The opposite of hot is cold. The opposite of", answers)
    assert not is_right("cold cold", answers) and not is_right("", answers)


def test_the_answers_about_the_user_fit_the_notes():
    r = random.Random(3)
    for _ in range(500):
        prompt, answers = chat_task(r, "memory")
        notes = prompt.split("\n")[0]
        assert len(answers) == 1
        last = answers[0].rstrip(".").split()[-1]
        assert last in notes, (prompt, answers)
        prompt, answers = chat_task(r, "not told")
        assert len(answers) == 2 and all("yet. " in x and x.endswith("?") for x in answers)


def test_opposites_accept_the_short_answer_too():
    r = random.Random(1)
    for _ in range(300):
        prompt, (long, short) = chat_task(r, "opposites")
        x, y = long.removeprefix("The opposite of ").rstrip(".").split(" is ")
        assert x in prompt.lower() and short.lower() == y


def test_practice_never_repeats_a_test_task_and_always_has_the_same_ones():
    letters = "\n" + "".join(map(chr, range(32, 127)))
    tasks = ChatTasks(CharTokenizer.train(letters))
    tested = {t.prompt for t in tasks.test}
    assert [t.prompt for t in ChatTasks(CharTokenizer.train(letters)).test] == [t.prompt for t in tasks.test]
    r = random.Random(0)
    assert not tested & {tasks.new(r).prompt for _ in range(2000)}


def test_tasks_the_tokenizer_cannot_write_are_left_out():
    no_digits = CharTokenizer.train("\n" + "".join(chr(c) for c in range(32, 127) if not chr(c).isdigit()))
    tasks = ChatTasks(no_digits)
    assert "sums" not in tasks.skills and "counting" not in tasks.skills and "spelling" in tasks.skills
    r = random.Random(0)
    assert not any(c.isdigit() for _ in range(500) for c in tasks.new(r).prompt)
    with pytest.raises(ValueError):
        ChatTasks(CharTokenizer.train("abc\n"))


def test_only_bots_with_a_memory_practise_to_use_notes():
    tok = CharTokenizer.train("\n" + "".join(map(chr, range(32, 127))))
    r = random.Random(0)
    without = ChatTasks(tok, notes=False)
    assert len(without.skills) == 6 and not any("Notes: " in without.new(r).prompt for _ in range(500))
    tasks = ChatTasks(tok)
    about = [p for p in (tasks.new(r).prompt for _ in range(1800)) if "Notes: " in p]
    assert len(about) == pytest.approx(600, abs=90)  # three of nine: memory comes up twice as often as each other skill

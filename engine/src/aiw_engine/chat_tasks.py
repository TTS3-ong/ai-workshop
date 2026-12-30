"""Chat tasks whose answers can be checked: what a chat model practises in reward learning.

They come from the everyday conversations (see everyday.py), so a model that was fine-tuned on
those already gets some of them right. Only the right answer in full counts. If a part of it were
enough, the model would soon write whatever contains that part.
"""

from __future__ import annotations

import random

from . import everyday, facts
from .chat import chat_prompt

ASKED = everyday.TOLD  # what the user can ask about themselves
NOT_TOLD = ["You did not tell me yet. ", "I don't know that yet. "]


def _same(text: str) -> str:
    return text.strip().rstrip(".")


def _one(make):
    """A task from a part of the everyday conversations: its question, and the one right answer."""
    def task(r):
        q, says = make(r)[0]
        return [], q, [says]
    return task


def _opposite(r):
    q, says = everyday.opposite(r)[0]
    y = _same(says).split()[-1].lower()
    x = next(w for pair in everyday.OPPOSITES for w in pair.split() if y in pair.split() and w != y and w in q.rstrip("?.").split())
    return [], q, [f"The opposite of {x} is {y}.", everyday.cap(y)]


def _bigger(r):
    while True:
        q, says = everyday.bigger(r)[0]
        if q.startswith("Which is "):  # two animals of the same size make it talk about something else
            return [], q, [says]


def _about_the_user(r, told: bool):
    p = {about: r.choice(everyday.PETS if about == "pet" else everyday.FAMILY) for about in ASKED}
    some = r.sample(list(ASKED), r.randint(1, 4))
    # With "You like pizza." in the notes, "What do I like to eat?" has more than one right answer.
    unclear = {"favorite food", "like"} if {"favorite food", "like"} & set(some) else set()
    about = r.choice(some if told else [x for x in ASKED if x not in some and x not in unclear])
    notes = {x: (everyday.note(r, x, p[x]), p[x] if x in ("pet", "family") else "") for x in some}
    if not told and about not in ("pet", "family"):
        p[about] = ""
    thing = p[about] if about in ("pet", "family") else ""
    q, says = everyday.asked_about(r, notes, about, thing)
    answers = [says] if told else [no + everyday.TOLD[about][1].format(p=thing) for no in NOT_TOLD]
    text = " ".join(notes[x][0] for x in some)
    if text.count(".") > 5:  # as many as a bot is shown at most
        return _about_the_user(r, told)
    return [{"role": "notes", "content": text}], q, answers


SKILLS = {
    "sums": _one(everyday.add),
    "counting": _one(everyday.count),
    "spelling": _one(everyday.spell),
    "repeating": _one(everyday.repeat),
    "opposites": _opposite,
    "comparing": _bigger,
    "memory": lambda r: _about_the_user(r, True),
    "not told": lambda r: _about_the_user(r, False),
}

ABOUT_THE_USER = ("memory", "not told")


def chat_task(r: random.Random, skill: str) -> tuple[str, list[str]]:
    """The prompt of a new task, and every answer that is right."""
    notes, q, answers = SKILLS[skill](r)
    return chat_prompt(notes, everyday.typed(r, q)), answers


def fact_questions() -> list[tuple[str, list[str]]]:
    """For the bot test: every fact, asked in words that are not in the conversations, and its answer."""
    return [(chat_prompt([], q), [says]) for _, q, says in facts.FACTS]


def is_right(reply: str, answers: list[str]) -> bool:
    return _same(reply) in map(_same, answers)

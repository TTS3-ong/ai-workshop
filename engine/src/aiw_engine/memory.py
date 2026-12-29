"""Memory: short notes about the user that a bot is shown again in every conversation.

A model only sees the text in front of it, so it forgets a chat as soon as the next one starts.
The notes make up for that: rules pick facts out of what the user writes ("my name is Tom"),
they are saved next to the model, and the ones that fit a message are written in front of the
conversation:

    Notes: Your name is Tom. You like pizza.
    User: What is my name?
    Assistant: Your name is Tom.

The model has to learn to use them, which the everyday conversations teach (see everyday.py).
Rules, and not the model, write the notes: a small model would make up facts.
"""

from __future__ import annotations

import re

MOST_NOTES = 30  # kept for one bot; the oldest go first
MOST_SHOWN = 5  # in front of one message, as many as in training
LONGEST = 80  # characters in one note

Note = dict  # {"about": what it is about, "text": the sentence}; a new note replaces the one about the same thing

PETS = "dog cat rabbit horse mouse hen turtle bird fish hamster parrot pony snake duck cow pig".split()
FAMILY = "brother sister mother father friend son daughter wife husband uncle aunt cousin teacher boss neighbor".split()
JOBS = "teacher doctor nurse baker farmer cook driver student painter singer writer dancer pilot dentist gardener builder".split()

_GREETING = r"(?:hello|hi|hey|hi there|hello there|hey there|good (?:morning|evening|afternoon|day))"
_WORD = r"[^\W\d_][\w'-]*"
_NAME = rf"({_WORD}(?: [A-Z][\w'-]*)?)"
# What follows "I like" ends at the first of these.
_END = r"(?=$|[,;]| and i\b| but\b| because\b| so\b| when\b| very much\b| a lot\b)"
_NOT_A_NAME = set("""not a an the so very just here there from in on at my your called what who good fine okay ok happy sad tired
bored sick hungry cold hot nervous angry scared lonely sorry back home ready busy new later
tomorrow again if when please maybe german austrian swiss french italian spanish english british irish american canadian polish russian turkish greek dutch
swedish danish norwegian chinese japanese korean indian""".split())
_NOT_LIKED = set("it that this you him her them me these those how what when your".split())


def _swap(text: str) -> str:
    """The user's words, seen from the bot: 'my cat likes me' -> 'your cat likes you'."""
    swaps = {"i am": "you are", "i'm": "you are", "i was": "you were", "i": "you", "my": "your", "me": "you", "mine": "yours", "myself": "yourself"}
    return re.sub(r"\b(i am|i'm|i was|i|my|me|mine|myself)\b", lambda m: swaps[m[1].lower()], text, flags=re.I)


def _sentence(text: str) -> str:
    text = " ".join(text.split())
    return f"{text[:1].upper()}{text[1:]}."


def _name(text: str) -> str | None:
    first = text.split()[0]
    return None if first.lower() in _NOT_A_NAME else " ".join(w[:1].upper() + w[1:] for w in text.split())


def _place(text: str) -> str:
    """'new york' -> 'New York', but 'a small house' stays."""
    return _swap(text) if text.lower().startswith(("a ", "an ", "the ", "my ")) else " ".join(w[:1].upper() + w[1:] for w in text.split())


def _note(sentence: str, first: bool) -> tuple[str, str] | None:
    """What a sentence says about the user, as (about, note). `first`: the message starts with it."""
    s = sentence

    def match(pattern: str):
        return re.match(pattern, s, re.I)

    if m := re.search(rf"\b(?i:my name is|call me) {_NAME}", s):
        if name := _name(m[1]):
            return "name", f"your name is {name}"
    if (m := re.match(rf"((?i:{_GREETING}))?[,!. ]*(?i:i am|i'm) ([A-Z][\w'-]*)$", s)) and (m[1] or first):
        if name := _name(m[2]):
            return "name", f"your name is {name}"
    if m := match(r"(?:i am|i'm) (\d{1,3})(?: years old)?$"):
        return "age", f"you are {m[1]} years old"
    if m := match(rf"(?:i am|i'm) an? ({'|'.join(JOBS)})$") or match(rf"i work as an? ({_WORD}(?: {_WORD})?)$"):
        job = m[1].lower()
        return "job", f"you are {'an' if job[0] in 'aeiou' else 'a'} {job}"
    if m := match(rf"i live in (.+?)(?= with\b| near\b|{_END})"):
        return "home", f"you live in {_place(m[1])}"
    if m := match(rf"(?:i am|i'm|i come) from (.+?){_END}"):
        return "from", f"you are from {_place(m[1])}"
    if m := match(rf"my favou?rite ({_WORD}) is (.+?){_END}"):
        return f"favorite {m[1].lower()}", f"your favorite {m[1].lower()} is {_swap(m[2])}"
    if m := re.match(rf"(?i:i have an? (?:pet )?)((?i:{'|'.join(PETS)}))(?i: (?:named|called|and (?:its|his|her) name is)) {_NAME}", s):
        return f"pet {m[1].lower()}", f"you have a {m[1].lower()} named {_name(m[2]) or m[2]}"
    if m := match(rf"i have an? (?:pet )?({'|'.join(PETS)})$"):
        return f"pet {m[1].lower()}", f"you have a {m[1].lower()}"
    if m := re.match(rf"(?i:(?:the name of )?my) ((?i:{'|'.join(PETS + FAMILY)}))(?i:'s name is| is called| is named| is) {_NAME}$", s):
        who, called = m[1].lower(), m[2]
        plain = re.search(rf"(?i:{who}) is ", s) is not None  # "my dog is Rex", but not "my dog is old"
        if (not plain or called[0].isupper()) and (name := _name(called)):
            return (f"pet {who}", f"you have a {who} named {name}") if who in PETS else (f"family {who}", f"your {who} is called {name}")
    if m := match(rf"i (?:really )?(?:don't|do not|dont) like (.+?){_END}") or match(rf"i (?:really )?hate (.+?){_END}"):
        if m[1].split()[0].lower() not in _NOT_LIKED:
            return f"like {m[1].lower()}", f"you do not like {_swap(m[1])}"
    if m := match(rf"i (?:also |really )*(?:like|love|enjoy) (.+?){_END}") or match(rf"my hobby is (.+?){_END}"):
        if m[1].split()[0].lower() not in _NOT_LIKED:
            return f"like {m[1].lower()}", f"you like {_swap(m[1])}"
    return None


def _after_greeting(s: str) -> str:
    """'hi, my name is Tom' without the 'hi', unless it helps to tell that "I'm Tom" says a name."""
    if re.match(rf"{_GREETING}[,!]? (?:i am|i'm) [\w'-]+$", s, re.I):
        return s
    return re.sub(rf"^{_GREETING}[,!]? (?=my\b|i\b|i'm\b)", "", s, flags=re.I)


def learn(message: str, asked: str = "") -> list[Note]:
    """The facts about the user in a message. `asked`: what the bot said before it, which may have been a question."""
    notes: list[Note] = []

    def add(about: str, text: str) -> None:
        if len(text) < LONGEST:
            notes.append({"about": about, "text": _sentence(text)})

    if m := re.search(rf"name of your ({'|'.join(PETS)})\?", asked):
        if a := re.match(rf"(?:(?i:(?:its|his|her|the) name is|it is called|it's called|she is|he is) )?([^\W\d_][\w'-]*)[.!]?$", message.strip()):
            if (name := _name(a[1])) and a[1].lower() not in ("yes", "no", "thanks"):
                add(f"pet {m[1]}", f"you have a {m[1]} named {name}")
                return notes
    message = re.sub(rf"^({_GREETING})[!.]\s+", r"\1, ", message.strip(), flags=re.I)  # "Hi! I'm Tom." is one sentence
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", message) if s]
    for one in sentences:
        if one.endswith("?"):
            continue
        s = one.rstrip(".! ").replace("\u2019", "'")
        told = re.match(r"(?:please )?remember(?: that|:)?,? (.+)$", s, re.I)
        s = told[1] if told else s
        # "My name is Tom and I like pizza" says two things.
        parts = re.split(r",? and (?=(?:i|my)\b)", s, flags=re.I)
        found = [note for part in parts if (note := _note(_after_greeting(part), one is sentences[0] and part is parts[0]))]
        for about, text in found:
            add(about, text)
        if told and not found:
            add(s.lower(), _swap(s))
    return notes


def updated(notes: list[Note], new: list[Note]) -> list[Note]:
    """The notes with the new ones at the end, in place of older ones about the same thing."""
    for n in new:
        old = next((o for o in notes if o["about"] == n["about"]), None)
        # "I have a dog" does not make it forget the dog's name.
        if old and old["text"].startswith(n["text"].rstrip(".") + " named "):
            continue
        notes = [o for o in notes if o is not old] + [n]
    return notes[-MOST_NOTES:]


_COMMON = set("a an the is are am was do does did you your i my me what who which how to of in and have not don't can it".split())


def _words(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[\w']+", text.lower().replace("favourite", "favorite")) if w not in _COMMON}


def ranked(notes: list[Note], message: str) -> list[Note]:
    """The notes worth showing with a message, best first: those that share words with it, then the name, then the newest."""
    said = _words(message)
    order = sorted(range(len(notes)), key=lambda i: (-len(said & _words(notes[i]["text"])), notes[i]["about"] != "name", -i))
    return [notes[i] for i in order[:MOST_SHOWN]]

"""Everyday chat and instructions: conversations put together from everyday words and sentences.

A small model can only talk about what it has read, so these stay with simple words, short answers
and things that come up again and again: greetings, feelings, hobbies, animals, food, little tasks.
The parts are combined at random (always the same way), so the model has to learn what an answer
takes from the question instead of learning whole conversations by heart.
"""

from __future__ import annotations

import random
import re
from functools import lru_cache

CONVERSATIONS = 24_000
WITH_NOTES = 6_000  # more conversations, which start with notes about the user (see memory.py)
ROOM = 440  # letters in one conversation, so it fits in the context of a Medium model that reads letters

Turn = tuple[str, str]  # what the user says, what the assistant answers

# --- words --------------------------------------------------------------------
NAMES = """Anna Ben Clara David Emma Finn Grace Henry Ida Jack Kate Leo Lily Max Mia Noah Nora Oscar Paul Rosa Sam Sara
Tom Tim Lucy Zoe Alex Maya Omar Lena Jonas Ella Felix Hannah Ivan Julia Karl Laura Marco Nina Peter Ruby Simon Tara Victor
Amy Bob Daisy Eric Fred Jane John Mary Sue Adam Eva Hugo Iris Liam Olivia Sarah Michael Thomas Laura Andrew James Robert Linda
Susan Karen Nancy Lisa Betty Mark Steven George Kevin Brian Sofia Amelia Chloe Ryan Jacob Lucas Ethan Mason Logan Aria Mila
Ali Fatima Ahmed Yusuf Aisha Priya Ravi Mei Chen Yuki Kenji Carlos Diego Elena Pablo Pierre Marie Hans Greta Lukas Leon""".split()

# animal: (sound, home, food, what it can do, legs, size from 1 to 9)
ANIMALS = {
    "dog": ("woof", "in a house with people", "meat and dog food", "run fast and learn tricks", 4, 4),
    "cat": ("meow", "in a house with people", "fish and meat", "climb trees and jump high", 4, 3),
    "cow": ("moo", "on a farm", "grass", "give milk", 4, 8),
    "horse": ("neigh", "on a farm", "grass and hay", "run very fast", 4, 8),
    "pig": ("oink", "on a farm", "almost anything", "smell very well", 4, 6),
    "sheep": ("baa", "on a farm", "grass", "give us wool", 4, 5),
    "duck": ("quack", "near a pond", "plants and small bugs", "swim and fly", 2, 2),
    "hen": ("cluck", "on a farm", "seeds and worms", "lay eggs", 2, 2),
    "frog": ("ribbit", "near a pond", "flies and other bugs", "jump far and swim", 4, 1),
    "bee": ("buzz", "in a hive", "nectar from flowers", "fly and make honey", 6, 1),
    "lion": ("roar", "in the grasslands of Africa", "meat", "roar very loudly", 4, 7),
    "bear": ("growl", "in the forest", "berries, fish and honey", "climb trees and swim", 4, 8),
    "wolf": ("howl", "in the forest", "meat", "run for a long time", 4, 5),
    "owl": ("hoot", "in the forest", "mice", "fly without a sound and see at night", 2, 2),
    "mouse": ("squeak", "in a small hole", "seeds and cheese", "hide in tiny places", 4, 1),
    "snake": ("hiss", "in warm places", "mice and eggs", "move without legs", 0, 3),
    "elephant": ("trumpet", "in Africa and Asia", "leaves and grass", "pick things up with its trunk", 4, 9),
    "monkey": ("ooh ooh", "in the jungle", "fruit and leaves", "swing from tree to tree", 4, 4),
    "rabbit": (None, "in a hole in the ground", "grass and carrots", "hop fast", 4, 2),
    "fox": (None, "in the forest", "mice and berries", "hear very well", 4, 3),
    "penguin": (None, "where it is very cold", "fish", "swim very well", 2, 3),
    "fish": (None, "in the water", "plants and tiny animals", "breathe under water", 0, 1),
    "whale": (None, "in the ocean", "tiny sea animals", "hold its breath for a long time", 0, 9),
    "turtle": (None, "near the water", "plants and small animals", "hide in its shell", 4, 2),
    "giraffe": (None, "in the grasslands of Africa", "leaves from tall trees", "reach very high", 4, 9),
    "spider": (None, "in a web", "flies", "make a web", 8, 1),
    "butterfly": (None, "in gardens and fields", "nectar from flowers", "fly from flower to flower", 6, 1),
    "squirrel": (None, "in a tree", "nuts", "climb very fast", 4, 1),
}
FLIERS = {"duck", "bee", "owl", "butterfly"}
SWIMMERS = {"duck", "frog", "bear", "dog", "penguin", "fish", "whale", "turtle"}
SIZES = {1: "very small", 2: "small", 3: "quite small", 4: "medium-sized", 5: "medium-sized", 6: "quite big", 7: "big", 8: "big", 9: "huge"}

LISTS = {
    "animals": list(ANIMALS),
    "farm animals": ["cow", "horse", "pig", "sheep", "hen", "goat", "duck"],
    "fruits": "apple banana orange pear grape cherry peach plum lemon strawberry mango melon".split(),
    "vegetables": "carrot potato tomato onion pea bean cabbage pepper corn spinach".split(),
    "colors": "red blue green yellow orange purple pink black white brown gray".split(),
    "drinks": ["water", "milk", "tea", "coffee", "orange juice", "apple juice", "lemonade", "hot chocolate"],
    "sports": "football tennis swimming running basketball skiing golf hockey cycling".split(),
    "toys": ["ball", "doll", "kite", "puzzle", "toy car", "teddy bear", "train set", "yo-yo"],
    "clothes": "shirt hat coat scarf sock shoe dress sweater glove".split(),
    "things in a kitchen": "pot pan spoon fork knife plate cup oven fridge".split(),
    "things in a school": "desk chair book pencil board teacher ruler clock".split(),
    "jobs": "teacher doctor baker farmer nurse cook driver painter builder singer".split(),
    "body parts": "hand foot arm leg head nose ear eye knee".split(),
    "days of the week": "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),
    "months": "January February March April May June July August September October November December".split(),
    "musical instruments": "piano guitar drum violin flute trumpet harp".split(),
    "ways to travel": ["by car", "by train", "by bus", "by plane", "by boat", "by bike", "on foot"],
    "flowers": "rose tulip daisy sunflower lily violet".split(),
    "seasons": ["spring", "summer", "autumn", "winter"],
}
KIND_OF = {"animals": "an animal", "fruits": "a fruit", "vegetables": "a vegetable", "colors": "a color", "drinks": "a drink",
           "sports": "a sport", "toys": "a toy", "jobs": "a job", "body parts": "a part of the body",
           "days of the week": "a day of the week", "months": "a month", "musical instruments": "a musical instrument",
           "flowers": "a flower", "seasons": "a season"}
NUMBERS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]

OPPOSITES = """big small|hot cold|happy sad|fast slow|up down|day night|old new|open closed|light dark|loud quiet|hard soft|wet dry
full empty|high low|long short|rich poor|strong weak|clean dirty|early late|near far|left right|good bad|thick thin|in out|first last
easy difficult|heavy light|young old|black white|yes no|start stop|push pull|win lose|give take|come go|laugh cry|sweet sour|warm cool
inside outside|above below|brave scared|true false|begin end|buy sell|tall short|wide narrow""".replace("\n", "|").split("|")
RHYMES = """cat hat bat|dog fog log|sun fun run|tree bee see|house mouse blouse|star car far|moon spoon soon|cake lake snake
night light kite|bed red head|ball tall wall|rain train brain|book look cook|ring king sing|boat goat coat|fish dish wish|day play say
bear chair hair|sea me key|box fox socks|nose rose toes|snow go show|hand sand band|ship trip lip|bell shell tell""".replace("\n", "|").split("|")
PLURALS = """cat cats|dog dogs|child children|mouse mice|foot feet|tooth teeth|man men|woman women|box boxes|baby babies|leaf leaves
sheep sheep|bus buses|book books|apple apples|knife knives|fish fish|city cities|goose geese|tree trees|story stories|wolf wolves
house houses|key keys|potato potatoes|person people|car cars|glass glasses""".replace("\n", "|").split("|")
PASTS = """go went|eat ate|run ran|see saw|play played|sing sang|write wrote|drink drank|sleep slept|walk walked|swim swam|buy bought
make made|come came|take took|give gave|find found|think thought|jump jumped|fly flew|read read|speak spoke|begin began|win won
help helped|look looked|sit sat|bring brought|fall fell|draw drew""".replace("\n", "|").split("|")

COLOR_OF = """the sky:blue|grass:green|snow:white|a banana:yellow|a lemon:yellow|a strawberry:red|the sun:yellow|milk:white
a carrot:orange|a tomato:red|coal:black|an elephant:gray|chocolate:brown|a frog:green|the night sky:black|a leaf in summer:green
an orange:orange|a cloud:white|a cherry:red|a polar bear:white""".replace("\n", "|").split("|")
CAPITALS = """France:Paris|Germany:Berlin|Italy:Rome|Spain:Madrid|England:London|Japan:Tokyo|China:Beijing|Austria:Vienna|Greece:Athens
Russia:Moscow|Egypt:Cairo|Portugal:Lisbon|Poland:Warsaw|Sweden:Stockholm|Norway:Oslo|Ireland:Dublin|Canada:Ottawa""".replace("\n", "|").split("|")

# thing: what it is
WHAT_IS = {
    "a friend": "A friend is someone you like and trust, and who likes you too.",
    "a book": "A book is many pages with words or pictures that tell you something.",
    "rain": "Rain is water that falls from the clouds in small drops.",
    "snow": "Snow is frozen water that falls from the clouds in soft white flakes.",
    "the sun": "The sun is a star. It gives us light and keeps us warm.",
    "the moon": "The moon is a big ball of rock that goes around the Earth.",
    "a river": "A river is a long stream of water that flows to a lake or the sea.",
    "a teacher": "A teacher is a person who helps others to learn.",
    "a doctor": "A doctor is a person who helps sick people get well.",
    "a baker": "A baker is a person who makes bread and cakes.",
    "a farmer": "A farmer grows food and takes care of animals.",
    "a clock": "A clock is a thing that shows you what time it is.",
    "a key": "A key is a small thing that opens a lock.",
    "a bridge": "A bridge lets you walk or drive over water or a road.",
    "a garden": "A garden is a place where people grow flowers, fruit and vegetables.",
    "bread": "Bread is a food made from flour and water and baked in an oven.",
    "music": "Music is sound that is put together so it is nice to hear.",
    "a dream": "A dream is a story that you see in your head while you sleep.",
    "a birthday": "A birthday is the day you were born. Many people have a party every year.",
    "a computer": "A computer is a machine that can store things and work with numbers and words.",
    "ice": "Ice is water that got so cold that it became hard.",
    "a forest": "A forest is a place with very many trees.",
    "the sea": "The sea is a very big area of salt water.",
    "a map": "A map is a drawing that shows you where places are.",
    "a library": "A library is a place where you can read and borrow books.",
}
WHY = {
    "do we sleep": "We sleep so our body and our mind can rest.",
    "do we eat": "We eat because food gives our body energy.",
    "do birds fly south": "Many birds fly south because it is warmer there in winter.",
    "is the sky blue": "Sunlight has many colors, and the air spreads the blue light the most.",
    "do leaves fall": "Trees drop their leaves in autumn to save water in winter.",
    "do we brush our teeth": "We brush our teeth to keep them clean and healthy.",
    "do people laugh": "People laugh when something is funny or when they are happy.",
    "is it dark at night": "At night our side of the Earth is turned away from the sun.",
    "do we drink water": "Our body needs water to work well.",
    "do plants need sun": "Plants use sunlight to make their own food.",
    "do cats purr": "Cats often purr when they feel happy and safe.",
    "do we wear coats": "We wear coats to stay warm when it is cold.",
}
HOW_TO = {
    "make tea": "Boil some water, pour it over a tea bag, wait three minutes, and take the bag out.",
    "make a sandwich": "Take two slices of bread, put cheese or ham and some salad between them, and enjoy.",
    "boil an egg": "Put the egg in boiling water for about eight minutes, then cool it in cold water.",
    "plant a seed": "Put the seed in some soil, give it a little water, and place it in the sun.",
    "make a friend": "Smile, say hello, and ask a question. Then listen well.",
    "learn a new word": "Say it out loud, write it down, and use it in a sentence.",
    "draw a house": "Draw a square, put a triangle on top, and add a door and two windows.",
    "wash my hands": "Wet them, use soap, rub them for twenty seconds, and rinse them well.",
    "clean my room": "Pick up the clothes first, then put your things away, and sweep the floor at the end.",
    "wrap a gift": "Put the gift on the paper, fold the sides over it, and hold them with tape.",
    "fall asleep": "Turn off the screens, make the room dark, and breathe slowly.",
    "make a salad": "Wash and cut some vegetables, then add a little oil, lemon and salt.",
    "make pancakes": "Mix flour, milk and eggs, then fry a thin layer in a hot pan on both sides.",
    "learn to swim": "Start in shallow water with a teacher and practice a little every week.",
}
HOBBIES = {
    "reading": "What kind of books do you like?", "drawing": "What do you like to draw?", "cooking": "What do you like to cook?",
    "swimming": "Do you swim in a pool or in the sea?", "playing football": "Do you play in a team?",
    "playing the piano": "How long have you played?", "singing": "What songs do you like?", "dancing": "What music do you dance to?",
    "hiking": "Do you like the mountains or the forest?", "gardening": "What do you grow?", "painting": "Which colors do you like most?",
    "playing chess": "Do you play with friends?", "riding my bike": "Where do you like to ride?", "fishing": "Do you catch many fish?",
    "baking": "What do you like to bake?", "taking photos": "What do you take photos of?", "playing games": "Which game do you like best?",
    "watching movies": "What was the last good movie you saw?", "running": "Do you run in the morning or in the evening?",
}
FOODS = "pizza pasta soup rice bread cheese cake chocolate salad pancakes noodles curry burgers sushi apples cookies".split() + ["ice cream"]
PLACES = "beach park zoo museum lake forest city mountains library market cinema farm".split()

GOOD = "good great fine happy wonderful fantastic".split()
GOOD_NEWS = {
    "I got a new job": "Congratulations! What will you do there?", "I passed my test": "Well done! All that work was worth it.",
    "it is my birthday today": "Happy birthday! I hope you have a lovely day.", "I got a puppy": "How sweet! What is its name?",
    "I won a game": "Great! It feels good to win.", "I made a new friend": "That is lovely. What do you like to do together?",
    "I am going on a trip": "How exciting! Where are you going?", "I finished my work": "Well done! Now you can take a break.",
    "I learned to swim": "That is great! It takes courage to learn that.", "we had a baby": "Congratulations! That is wonderful news.",
    "I baked a cake": "Yum! What kind of cake is it?", "I moved to a new house": "How exciting! Do you like it there?",
}
BAD_NEWS = {
    "I am sad": "I am sorry to hear that. Do you want to tell me what happened?", "I am tired": "Then a little rest might help. Did you sleep well?",
    "I am bored": "You could read a book, go for a walk, or draw something.", "I am sick": "I am sorry. Rest, drink a lot of water, and get well soon.",
    "I feel lonely": "I am sorry. Maybe you could call a friend or someone in your family.",
    "I am nervous": "That is normal. Take a few slow breaths. You can do this.", "I am angry": "I understand. A short walk can help you calm down.",
    "I am scared": "I am sorry. It can help to talk to someone you trust.", "I lost my keys": "Oh no! Look in your pockets and your bag first.",
    "I had a bad day": "I am sorry. I hope tomorrow is better. What went wrong?", "I am hungry": "Then it is time to eat! What do you feel like having?",
    "I am cold": "Put on a warm sweater and have some hot tea.", "my head hurts": "I am sorry. Drink some water and rest. If it stays, see a doctor.",
    "I can not sleep": "Try to turn off the screens and breathe slowly.", "I failed my test": "I am sorry. You can learn from it and try again.",
    "I had a fight with my friend": "I am sorry. Maybe you can talk about it when you are both calm.",
    "I have too much work": "Make a list and start with one small thing.", "I miss my family": "I am sorry. Maybe you can call them today.",
}
REPLIES_TO_COMFORT = {
    "Thank you.": "You're welcome. I am here if you want to talk.", "That is a good idea.": "I am glad. Tell me how it goes!",
    "I will try that.": "Great. I hope it helps.", "Maybe.": "Take your time. There is no hurry.", "Okay.": "Good. Take care of yourself.",
}
SHORT_ANSWERS = {
    "All kinds.": "Great! It is good to try many things.", "I am not sure.": "That is okay. There is no wrong answer.",
    "It depends.": "That makes sense. It can change from day to day.", "I just started.": "Good for you! It gets easier every week.",
    "Not very often.": "That is okay. A little is better than nothing.", "With my friends.": "That sounds like fun!",
}
ABOUT_ME = [
    (["Who are you?", "What are you?", "Tell me about yourself.", "Who am I talking to?", "Introduce yourself.", "Hello! Who are you?"],
     ["I am a small language model. I can chat with you and do little tasks.", "I am a small chat program. I learned to talk by reading text.",
      "I am your assistant, a small language model that runs on this computer."]),
    (["What is your name?", "What's your name?", "Do you have a name?", "What should I call you?"],
     ["I don't have a real name. You can call me Assistant.", "You can call me Assistant. What is your name?"]),
    (["Are you a person?", "Are you human?", "Are you real?", "Are you a robot?"],
     ["No, I am a computer program, not a person.", "I am a language model. I only live in this computer."]),
    (["What can you do?", "What can you help me with?", "How can you help me?", "What do you know?"],
     ["I can chat, make lists, tell short stories and answer easy questions.",
      "I can talk with you, tell a story, make a list or find an opposite. Try me!"]),
    (["How old are you?", "When were you born?"], ["I am a program, so I don't have an age.", "I don't have a birthday. I was trained not long ago."]),
    (["Where do you live?", "Where are you from?"], ["I live in this computer.", "I don't live in a house. I run on this computer."]),
    (["Do you have feelings?", "Can you feel things?", "Are you happy?"], ["No, I am a program. But I like to be useful!", "I don't have feelings, but I am glad to chat with you."]),
    (["Do you sleep?", "Do you eat?", "Are you tired?"], ["No, I am a program, so I don't need food or sleep."]),
    (["Who made you?", "How did you learn to talk?"], ["I was trained in the AI Workshop. I read a lot of text and then many conversations."]),
    (["Are you smart?", "Do you know everything?"], ["I am a small model, so I know a little, and I make mistakes.", "No, I am small. Please check important things."]),
]
DONT_KNOW = [
    "Who will win the game tomorrow?", "What is the weather today?", "What time is it?", "What is the date today?", "How does a rocket engine work?",
    "Who is the president?", "What is in the news?", "How many people live in the world?", "What did I eat yesterday?", "Where is my phone?",
    "What are the best stocks to buy?", "Can you explain physics?", "How much does a house cost?", "Can you call my mom?", "Can you open a website?",
    "Who won the last election?", "What is my address?", "How do I fix my car?", "What does my friend think?", "Can you order a pizza for me?",
]
I_DONT_KNOW = [
    "I'm sorry, I don't know that. I am only a small model.", "I don't know. Can I help you with something else?",
    "That is too hard for me. Ask me something easier!", "I can't do that, but I can chat, make a list or tell you a story.",
]
JOKES = [
    "Why did the cow cross the road? To get to the udder side!", "What do you call a bear with no teeth? A gummy bear!",
    "Why is six afraid of seven? Because seven ate nine!", "What has hands but can't clap? A clock!",
    "What do you call a sleeping dinosaur? A dino-snore!", "Why did the bike fall over? It was two-tired!",
    "What do cats like to read? A cat-alogue!", "Why was the math book sad? It had too many problems!",
]


def a(word: str) -> str:
    return ("an " if word[0] in "aeiou" else "a ") + word


def invented(r: random.Random) -> str:
    """A word nobody has read before, so it can only be copied from the question."""
    return "".join(r.choice("bcdfghjklmnprstvwz") + r.choice("aeiou") for _ in range(r.randint(1, 3))) + r.choice(["", "n", "s", "r", "l", "x"])


def a_name(r: random.Random) -> str:
    return r.choice(NAMES) if r.random() < 0.6 else cap(invented(r))


def cap(text: str) -> str:
    return text[0].upper() + text[1:]


def listed(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# --- stories ------------------------------------------------------------------
KINDS = "little brave friendly shy clever funny lazy kind curious hungry".split()
FOUND = ["a shiny key", "a red ball", "an old map", "a lost kitten", "a small boat", "a golden leaf", "a tiny door", "a big box", "a blue stone", "a broken kite"]
WHERE = ["in the forest", "near the river", "in the garden", "on the hill", "by the sea", "behind the house", "under a big tree", "in the snow"]
ENDINGS = ["From that day on, they were best friends.", "They laughed and went home together.", "Everyone was happy, and they had a big party.",
           "That night {n} slept very well.", "And {n} never forgot that day.", "In the end, {n} learned that it is good to share."]


def story(r: random.Random, who: str, kind: str | None = None) -> str:
    """A story of a few sentences about an animal or a person's job."""
    kind, n, friend = kind or r.choice(KINDS), r.choice(NAMES), r.choice(NAMES)
    found, where = r.choice(FOUND), r.choice(WHERE)
    middle = r.choice([
        f"One day {n} found {found} {where}. {n} showed it to a friend named {friend}.",
        f"One day {n} got lost {where}. A friend named {friend} came to help.",
        f"One morning {n} met {friend} {where}. They played all day and found {found}.",
        f"{n} wanted to find {found}. {friend} said, \"I will help you.\" They looked {where} and found it.",
    ])
    return f"Once upon a time there was {a(kind)} {who} named {n}. {middle} {r.choice(ENDINGS).format(n=n)}"


# --- instructions: each returns one or more turns ---------------------------------
def list_things(r):
    kind = r.choice(list(LISTS))
    n = r.randint(2, min(5, len(LISTS[kind])))
    items = r.sample(LISTS[kind], n)
    number = r.choice([NUMBERS[n], str(n)])
    ask = r.choice(["Name {n} {k}.", "List {n} {k}.", "Give me {n} {k}.", "Tell me {n} {k}.", "Can you name {n} {k}?", "I need {n} {k}.", "Write a list of {n} {k}."])
    turns = [(ask.format(n=number, k=kind), r.choice(["{}.", "{}.", "Sure! {}.", "Here you go: {}."]).format(cap(listed(items))))]
    rest = [x for x in LISTS[kind] if x not in items]
    if rest and r.random() < 0.35:
        turns.append((r.choice(["One more.", "Another one, please.", "Can you add one more?", "Give me one more."]), f"{cap(r.choice(rest))}."))
    return turns


def is_it(r):
    kind = r.choice(list(KIND_OF))
    other = r.choice([k for k in KIND_OF if k != kind])
    right = r.random() < 0.5
    word = r.choice(LISTS[kind])
    if not right and word in LISTS[other]:
        right, other = True, kind
    asked = KIND_OF[kind if right else other]
    named = word if word[0].isupper() or kind in ("colors", "drinks", "sports", "seasons") else a(word)
    if r.random() < 0.4:
        return [(f"What is {named}?", f"{cap(named)} is {KIND_OF[kind]}.")]
    return [(f"Is {named} {asked}?", f"Yes, {named} is {asked}." if right else f"No, {named} is {KIND_OF[kind]}.")]


def opposite(r):
    x, y = r.choice(OPPOSITES).split()
    if x not in ("light", "old", "short") and r.random() < 0.5 and y not in ("light", "old", "short"):
        x, y = y, x
    ask = r.choice(["What is the opposite of {}?", "Tell me the opposite of {}.", "Give me the opposite of {}.", "Opposite of {}?"])
    return [(ask.format(x), r.choice([f"The opposite of {x} is {y}.", f"{cap(y)}."]))]


def rhyme(r):
    words = r.sample(r.choice(RHYMES).split(), 3)
    ask = r.choice(["What rhymes with {}?", "Give me a word that rhymes with {}.", "Find a rhyme for {}."])
    turns = [(ask.format(words[0]), f"{cap(words[1])} rhymes with {words[0]}.")]
    if r.random() < 0.3:
        turns.append(("Another one?", f"{cap(words[2])} rhymes with {words[0]} too."))
    return turns


def grammar(r):
    if r.random() < 0.5:
        x, y = r.choice(PLURALS).split()
        return [(r.choice([f"What is the plural of {x}?", f"Plural of {x}?", f"One {x}, two what?"]), r.choice([f"The plural of {x} is {y}.", f"One {x}, two {y}."]))]
    x, y = r.choice(PASTS).split()
    return [(r.choice([f"What is the past tense of {x}?", f"Put {x} in the past tense.", f"Past tense of {x}?"]), f"The past tense of {x} is {y}.")]


def some_word(r):
    if r.random() < 0.35:
        return invented(r)
    return r.choice(r.choice([v for k, v in LISTS.items() if k not in ("ways to travel", "drinks", "toys")])).lower()


def spell(r):
    w = some_word(r)
    how = r.randrange(4)
    if how == 0:
        return [(r.choice([f"Spell {w}.", f"How do you spell {w}?", f"Can you spell {w}?"]), "-".join(w.upper()) + ".")]
    if how == 1:
        return [(r.choice([f"Write {w} in capital letters.", f"Make this uppercase: {w}", f"Write {w} in uppercase."]), w.upper())]
    if how == 2:
        return [(r.choice([f"What is the first letter of {w}?", f"Which letter does {w} start with?"]), f"{cap(w)} starts with {w[0].upper()}.")]
    return [(f"What is the last letter of {w}?", f"{cap(w)} ends with {w[-1].upper()}.")]


def repeat(r):
    if r.random() < 0.5:
        w, n = some_word(r), r.randint(2, 5)
        return [(r.choice([f"Say {w} {NUMBERS[n]} times.", f"Write {w} {NUMBERS[n]} times.", f"Repeat the word {w} {NUMBERS[n]} times."]), " ".join([w] * n))]
    s = sentence(r) if r.random() < 0.6 else cap(" ".join(some_word(r) for _ in range(r.randint(2, 5)))) + "."
    return [(r.choice([f"Repeat after me: {s}", f"Say this: {s}", f"Repeat this: {s}"]), s)]


def sentence(r):
    n, animal, food = a_name(r), r.choice(list(ANIMALS)), r.choice(FOODS)
    return r.choice([f"{n} likes {food}.", f"The {animal} is {SIZES[ANIMALS[animal][5]]}.", f"{n} goes to the {r.choice(PLACES)}.",
                     f"{n} has {a(animal)}.", f"I like {food}.", f"The {animal} is sleeping.", f"{n} and {r.choice(NAMES)} are friends."])


def use_in_sentence(r):
    w = r.choice(list(ANIMALS) + PLACES + ["friend", "book", "house", "sun", "rain", "music", "tree", "flower", "car", "school"])
    n = a_name(r)
    made = r.choice([f"The {w} is very nice", f"I saw the {w} this morning", f"{n} likes the {w}", f"We looked at the {w} for a long time"])
    turns = [(r.choice([f"Make a sentence with the word {w}.", f"Use {w} in a sentence.", f"Write a sentence with {w}.", f"Write a sentence about the {w}."]), made + ".")]
    if r.random() < 0.3:
        more = r.choice(["and it made me very happy", "because it is so pretty", "and then we all went home", f"and I told {a_name(r)} about it"])
        turns.append((r.choice(["Make it longer.", "Can you make it longer?", "A longer one, please."]), f"{made}, {more}."))
    return turns


def fix_sentence(r):
    s = sentence(r)
    return [(r.choice(["Fix this sentence: ", "Correct this: ", "Write this correctly: "]) + s[:-1].lower(), s)]


def count(r):
    lo, n = r.randint(1, 15), r.randint(3, 7)
    if r.random() < 0.7:
        return [(r.choice([f"Count from {lo} to {lo + n}.", f"Can you count from {lo} to {lo + n}?"]), ", ".join(map(str, range(lo, lo + n + 1))) + ".")]
    return [(f"Count down from {n + 2}.", ", ".join(map(str, range(n + 2, 0, -1))) + ".")]


def add(r):
    x, y = r.randint(1, 10), r.randint(1, 10)
    if r.random() < 0.7:
        return [(r.choice([f"What is {x} plus {y}?", f"What's {x} plus {y}?", f"Add {x} and {y}.", f"How much is {x} plus {y}?"]), f"{x} plus {y} is {x + y}.")]
    x, y = max(x, y), min(x, y)
    return [(r.choice([f"What is {x} minus {y}?", f"How much is {x} minus {y}?"]), f"{x} minus {y} is {x - y}.")]


def after(r):
    kind = r.choice(["days of the week", "months"])
    words = LISTS[kind]
    i = r.randrange(len(words))
    if r.random() < 0.5:
        return [(f"What comes after {words[i]}?", f"After {words[i]} comes {words[(i + 1) % len(words)]}.")]
    return [(f"What comes before {words[i]}?", f"Before {words[i]} comes {words[i - 1]}.")]


def animal_fact(r):
    x = r.choice(list(ANIMALS))
    sound, home, food, can, legs, size = ANIMALS[x]
    qa = [
        (r.choice([f"Where does {a(x)} live?", f"Where do you find {a(x)}?"]), f"{cap(a(x))} lives {home}."),
        (f"What does {a(x)} eat?", f"{cap(a(x))} eats {food}."),
        (f"What can {a(x)} do?", f"{cap(a(x))} can {can}."),
        (f"How many legs does {a(x)} have?", f"{cap(a(x))} has {NUMBERS[legs]} legs." if legs else f"{cap(a(x))} has no legs."),
        (f"Can {a(x)} fly?", f"Yes, {a(x)} can fly." if x in FLIERS else f"No, {a(x)} can't fly."),
        (f"How big is {a(x)}?", f"{cap(a(x))} is {SIZES[size]}."),
        (r.choice([f"Tell me about the {x}.", f"What do you know about {a(x)}?", f"Describe {a(x)}."]),
         f"The {x} is {SIZES[size]}. It lives {home} and eats {food}. It can {can}."),
    ]
    if sound:
        qa.append((r.choice([f"What sound does {a(x)} make?", f"What does {a(x)} say?"]), f"{cap(a(x))} says {sound}."))
    if x in SWIMMERS:
        qa.append((f"Can {a(x)} swim?", f"Yes, {a(x)} can swim."))
    turns = r.sample(qa, r.choice([1, 1, 2]))
    if len(turns) == 2 and r.random() < 0.6:  # "it" stands for the animal of the question before
        q, ans = turns[1]
        turns[1] = (q.replace(f" {a(x)} ", " it ").replace(f" {a(x)}?", " it?").replace(f"the {x}.", "it."), ans)
    return turns


def bigger(r):
    x, y = r.sample(list(ANIMALS), 2)
    if ANIMALS[x][5] == ANIMALS[y][5]:
        return animal_fact(r)
    big, small = (x, y) if ANIMALS[x][5] > ANIMALS[y][5] else (y, x)
    if r.random() < 0.6:
        return [(f"Which is bigger, {a(x)} or {a(y)}?", f"{cap(a(big))} is bigger than {a(small)}.")]
    return [(f"Which is smaller, {a(x)} or {a(y)}?", f"{cap(a(small))} is smaller than {a(big)}.")]


def fact(r):
    how = r.randrange(5)
    if how == 0:
        thing, color = r.choice(COLOR_OF).split(":")
        return [(r.choice([f"What color is {thing}?", f"Which color does {thing} have?"]), f"{cap(thing)} is {color}.")]
    if how == 1:
        land, city = r.choice(CAPITALS).split(":")
        return [(r.choice([f"What is the capital of {land}?", f"Capital of {land}?"]), f"The capital of {land} is {city}.")]
    if how == 2:
        thing, says = r.choice(list(WHAT_IS.items()))
        return [(r.choice([f"What is {thing}?", f"Can you explain what {thing} is?", f"What does {thing.split()[-1]} mean?"]), says)]
    if how == 3:
        q, says = r.choice(list(WHY.items()))
        return [(f"Why {q}?", says)]
    q, says = r.choice(list(HOW_TO.items()))
    return [(r.choice([f"How do I {q}?", f"How can I {q}?", f"Tell me how to {q}."]), says)]


def tell_story(r):
    who = r.choice(list(ANIMALS) + ["boy", "girl", "king", "princess", "robot", "dragon", "farmer", "baker", "teacher", "pirate"])
    kind = r.choice(KINDS) if r.random() < 0.4 else None
    about = a(f"{kind} {who}") if kind else a(who)
    ask = r.choice(["Tell me a story about {}.", "Write a short story about {}.", "Can you tell me a story about {}?", "I want a story about {}.", "Make up a story about {}."])
    if r.random() < 0.15:
        return [(r.choice(["Tell me a story.", "Can you tell me a story?", "Write a short story."]), story(r, who))]
    return [(ask.format(about), story(r, who, kind))]


def poem(r):
    x = r.choice(["cat", "sun", "tree", "star", "moon", "rain", "sea", "snow", "bear", "day"])
    end = next(g for g in RHYMES if x in g.split()).split()
    y = r.choice([w for w in end if w != x])
    lines = {"hat": "It sat down on my hat", "bat": "It played with a small bat", "fun": "We went outside for fun", "run": "It made me want to run",
             "bee": "I saw a little bee", "see": "There is so much to see", "car": "I saw you from my car", "far": "You shine from very far",
             "spoon": "I ate soup with a spoon", "soon": "The night will be here soon", "train": "I watched it from the train", "brain": "It cleaned my sleepy brain",
             "me": "The waves all sang to me", "key": "I found a silver key", "go": "Now out the door we go", "show": "It put on such a show",
             "chair": "It sat down on a chair", "hair": "It had such fluffy hair", "play": "It is so nice to play", "say": "That is what people say"}
    return [(r.choice([f"Write a poem about the {x}.", f"Make a short rhyme about the {x}.", f"Can you write a little poem about the {x}?"]),
             f"I looked up at the {x}.\n{lines[y]}." if x in ("sun", "tree", "star", "moon") else f"{'What a lovely' if x == 'day' else 'I really like the'} {x}.\n{lines[y]}.")]


def joke(r):
    return [(r.choice(["Tell me a joke.", "Do you know a joke?", "Make me laugh.", "Say something funny.", "Can you tell me a joke?"]), r.choice(JOKES))]


def choose(r):
    kind = r.choice(["fruits", "colors", "drinks", "sports", "animals"])
    x, y = r.sample(LISTS[kind], 2)
    pick = r.choice([x, y])
    return [(r.choice([f"{cap(x)} or {y}?", f"Choose one: {x} or {y}.", f"Pick {x} or {y}."]), r.choice([f"I pick {pick}.", f"{cap(pick)}."]))]


# --- conversation -------------------------------------------------------------
def about_me(r):
    asks, answers = r.choice(ABOUT_ME)
    return [(r.choice(asks), r.choice(answers))]


def dont_know(r):
    return [(r.choice(DONT_KNOW), r.choice(I_DONT_KNOW))]


def hobby(r):
    x, ask = r.choice(list(HOBBIES.items()))
    if r.random() < 0.3:
        return [(r.choice(["What should I do today?", "What can I do this weekend?", "Give me an idea for today.", "What is a good hobby?"]),
                 f"How about {x.replace('my', 'your')}?")]
    turns = [(r.choice([f"I like {x}.", f"I love {x}.", f"My hobby is {x}.", f"I enjoy {x}."]),
              r.choice([f"{cap(x.replace('my', 'your'))} is fun! ", "That sounds nice! ", "How nice! "]) + ask)]
    if r.random() < 0.4:
        turns.append(r.choice(list(SHORT_ANSWERS.items())))
    if r.random() < 0.3:
        turns.append((r.choice(["What do I like?", "Do you remember what I like?"]), f"You like {x.replace('my', 'your')}."))
    return turns


def food_talk(r):
    x = r.choice(FOODS)
    y = r.choice([f for f in FOODS if f != x])
    return [r.choice([
        (r.choice([f"I like {x}.", f"I love {x}."]), r.choice([f"Good choice! Do you make {x} yourself?", f"Yum! Do you like {y} too?"])),
        (r.choice(["What should I eat?", "What should I cook tonight?", "What can I have for dinner?", "I don't know what to eat."]), r.choice([f"How about {x}?", f"You could have {x} or {y}."])),
        (f"Do you like {x}?", f"I can't eat, but many people love {x}. Do you like {x}?"),
        (f"My favorite food is {x}.", f"I hear that {x} can be very good! How often do you have {x}?"),
    ])]


def plans(r):
    x = r.choice(PLACES)
    turns = [(r.choice([f"I am going to the {x} today.", f"Tomorrow I will go to the {x}.", f"I went to the {x}.", f"I want to go to the {x}."]),
              r.choice([f"The {x} sounds nice! Who is going with you?", f"How nice! What do you like about the {x}?", "That sounds like fun!"]))]
    if turns[0][1].endswith("you?"):
        n = a_name(r)
        turns.append((r.choice([f"My friend {n}.", f"{n} is.", f"With {n}."]), f"Have a great time with {n}!"))
    return turns


def pet(r):
    x, n = r.choice(["dog", "cat", "rabbit", "horse", "mouse", "hen", "turtle"]), a_name(r)
    turns = [(r.choice([f"I have {a(x)}.", f"I have a pet {x}."]), f"How nice! What is the name of your {x}?"),
             (r.choice([f"{n}.", f"Its name is {n}.", f"The name is {n}."]), f"{n} is a lovely name for {a(x)}!")]
    if r.random() < 0.4:
        turns.append((f"What is the name of my {x}?", f"Your {x} is called {n}."))
    return turns


def news(r):
    good = r.random() < 0.4
    said, answer = r.choice(list((GOOD_NEWS if good else BAD_NEWS).items()))
    turns = [(cap(said) + ("!" if good and r.random() < 0.5 else "."), answer)]
    if not good and not answer.endswith("?") and r.random() < 0.5:
        turns.append(r.choice(list(REPLIES_TO_COMFORT.items())))
    return turns


PEOPLE = "boss teacher friend brother sister neighbor mother father uncle aunt cousin".split()
TROUBLE = {
    "was mean to me": "I am sorry. Nobody should be mean to you. Do you want to talk about it?", "is angry with me": "I am sorry. Maybe you can ask what is wrong and listen.",
    "is sick": "I am sorry to hear that. I hope your {p} feels better soon.", "does not listen to me": "That is not easy. Try to say it again in a calm way.",
    "forgot my birthday": "Oh no, I am sorry. Maybe your {p} was very busy.", "yelled at me": "I am sorry. That must have felt bad. Are you okay?",
    "moved away": "I am sorry. You can still call or write to your {p}.", "is always late": "That can be hard. Tell your {p} how you feel about it.",
}
KINDNESS = {
    "helped me": "That was kind! It is good to have a {p} like that.", "gave me a gift": "How nice! What did you get from your {p}?",
    "made me laugh": "That is lovely. Laughing is good for you.", "is very nice": "I am glad! You are lucky to have a {p} like that.",
}
ADVICE = ["Take a deep breath and talk to someone you trust.", "Take a short break first. Then do one small step.", "Go for a walk and think about it. It often helps."]


def people(r):
    p, good = r.choice(PEOPLE), r.random() < 0.3
    did, answer = r.choice(list((KINDNESS if good else TROUBLE).items()))
    turns = [(f"My {p} {did}.", answer.format(p=p))]
    if not good and r.random() < 0.5:
        turns.append((r.choice(["What should I do?", "What can I do?", "Can you give me some advice?"]), r.choice(ADVICE)))
    return turns


def day(r):
    place = r.choice(["at work", "at school", "today", "at home"])
    if r.random() < 0.6:
        bad = r.choice(["bad", "hard", "long", "terrible", "really bad", "sad", "very bad"])
        turns = [(r.choice([f"I had a {bad} day {place}.", f"It was a {bad} day {place}."]), r.choice(["I am sorry to hear that. What went wrong?", "I am sorry. I hope tomorrow is better. What happened?"]))]
        if r.random() < 0.6:
            p, (did, answer) = r.choice(PEOPLE), r.choice(list(TROUBLE.items()))
            turns.append((f"My {p} {did}.", answer.format(p=p)))
        if r.random() < 0.5:
            turns.append(("What should I do?", r.choice(ADVICE)))
        return turns
    return [(f"I had a {r.choice(['good', 'great', 'nice', 'lovely', 'really good'])} day {place}.", r.choice(["That is great! What was the best part?", "I am glad to hear that! What did you do?"]))]


PARTS = [(people, 4), (day, 3), (list_things, 9), (is_it, 4), (opposite, 5), (rhyme, 3), (grammar, 4), (spell, 6), (repeat, 5), (use_in_sentence, 4), (fix_sentence, 3),
         (count, 3), (add, 4), (after, 3), (animal_fact, 9), (bigger, 3), (fact, 9), (tell_story, 9), (poem, 2), (joke, 2), (choose, 2),
         (about_me, 7), (dont_know, 3), (hobby, 5), (food_talk, 4), (plans, 4), (pet, 3), (news, 7)]
MAKERS, WEIGHTS = zip(*PARTS)


def opening(r) -> tuple[list[Turn], str | None]:
    """Hello and how are you, sometimes with the user's name (which may be asked for later)."""
    hello = r.choice(["Hello!", "Hello.", "Hi!", "Hi.", "Hey!", "Hi there!", "Good morning!", "Good evening!", "Hello there!", "Hey there."])
    name = a_name(r) if r.random() < 0.45 else None
    back = hello.rstrip(".!") if hello.startswith("Good") else r.choice(["Hello", "Hi"])
    if name:
        me = r.choice([f"I am {name}.", f"My name is {name}.", f"I'm {name}."])
        return [(f"{hello} {me}" if r.random() < 0.7 else me, r.choice([f"{back}, {name}! How can I help you?", f"Nice to meet you, {name}! How are you?", f"{back}, {name}! What would you like to do?"]))], name
    if r.random() < 0.5:
        return [(r.choice([f"{hello} How are you?", "How are you?", "How are you today?", "How is it going?", "What's up?"]),
                 r.choice(["I am fine, thank you! How are you?", "I am doing well, thanks. And you?"])),
                r.choice([(cap(r.choice([f"I am {g}.", f"I am {g}, thanks.", f"{g}."])), r.choice(["That is good to hear! What would you like to talk about?", "I am glad! How can I help you?"])) for g in GOOD]
                         + [("Not so good.", "I am sorry to hear that. What is wrong?"), ("I am okay.", "Good. Would you like to chat or hear a story?")] * 2)], None
    return [(hello, r.choice([f"{back}! How can I help you?", f"{back}! How are you today?", f"{back}! What would you like to talk about?"]))], None


CLOSINGS = [("Thank you!", "You're welcome!"), ("Thanks!", "You're welcome! Anything else?"), ("Thanks.", "Happy to help!"), ("Bye!", "Goodbye! Have a nice day."),
            ("Goodbye.", "Goodbye! See you soon."), ("Good night.", "Good night! Sleep well."), ("See you later.", "See you later! Take care."),
            ("That was good.", "Thank you! Shall we do another one?"), ("Good job!", "Thank you! I am glad you like it."), ("I have to go.", "Okay, goodbye! It was nice to chat.")]


def typed(r, text: str) -> str:
    """People don't always type capital letters and full stops."""
    if ":" in text:
        return text
    if text.startswith(("Name ", "List ", "Give ", "Tell ", "Write ", "Make ", "Spell ", "Use ", "Count ", "Can you ")) and r.random() < 0.15:
        text = f"{text[:-1]}, please{text[-1]}" if r.random() < 0.6 else f"Please {text[0].lower()}{text[1:]}"
    if r.random() < 0.6:
        return text
    if r.random() < 0.7:
        text = text.lower()
    return text.rstrip(".!?") or text


def conversation(r: random.Random) -> list[Turn]:
    turns: list[Turn] = []
    name = None
    if r.random() < 0.3:
        turns, name = opening(r)
    parts = r.choice([0, 1, 1, 2]) if turns else r.choice([1, 1, 1, 2, 3])
    for _ in range(parts):
        more = r.choices(MAKERS, WEIGHTS)[0](r)
        if turns and sum(len(q) + len(x) + 20 for q, x in turns + more) > ROOM:
            break
        turns += more
    if name and r.random() < 0.5:
        turns.append((r.choice(["What is my name?", "What's my name?", "Do you know my name?", "Who am I?"]), f"Your name is {name}."))
    if len(turns) == 0 or r.random() < 0.15:
        turns.append(r.choice(CLOSINGS))
    return [(typed(r, q), x) for q, x in turns]


# --- with notes ---------------------------------------------------------------
TOLD = {  # what the user can ask about: how, and what the assistant says when no note tells it
    "name": (["What is my name?", "What's my name?", "Do you know my name?", "Who am I?", "Do you remember my name?", "Do you still know my name?"], "What is your name?"),
    "home": (["Where do I live?", "Do you know where I live?", "Which city do I live in?"], "Where do you live?"),
    "from": (["Where am I from?", "Do you know where I am from?", "Where do I come from?"], "Where are you from?"),
    "age": (["How old am I?", "Do you know how old I am?", "What is my age?"], "How old are you?"),
    "job": (["What is my job?", "What do I do for work?", "Do you know my job?"], "What do you do?"),
    "like": (["What do I like?", "Do you remember what I like?", "Do you know what I like?", "What are my hobbies?"], "What do you like?"),
    "favorite color": (["What is my favorite color?", "Do you know my favorite color?", "Which color do I like most?"], "Which color do you like most?"),
    "favorite food": (["What is my favorite food?", "Do you know my favorite food?", "What do I like to eat?"], "What do you like to eat?"),
    "favorite animal": (["What is my favorite animal?", "Do you know my favorite animal?"], "Which animal do you like most?"),
    "pet": (["What is the name of my {p}?", "What is my {p} called?", "What's my {p}'s name?", "Do you remember the name of my {p}?"], "What is the name of your {p}?"),
    "family": (["What is the name of my {p}?", "What is my {p} called?", "What's my {p}'s name?"], "What is the name of your {p}?"),
}
PETS = ["dog", "cat", "rabbit", "horse", "mouse", "hen", "turtle", "bird", "hamster"]
FAMILY = ["brother", "sister", "mother", "father", "friend"]
LIKED = [x.replace("my", "your") for x in HOBBIES] + FOODS + "dogs cats horses birds rabbits flowers music books snow tea coffee trains cars".split()


def note(r, about: str, p: str) -> str:
    """A note about the user, in the words memory.py uses."""
    city = r.choice(CAPITALS).split(":")[1] if r.random() < 0.6 else cap(invented(r))
    return {
        "name": lambda: f"Your name is {a_name(r)}.",
        "home": lambda: f"You live in {city}.",
        "from": lambda: f"You are from {r.choice([city, r.choice(CAPITALS).split(':')[0]])}.",
        "age": lambda: f"You are {r.randint(5, 90)} years old.",
        "job": lambda: f"You are {a(r.choice(LISTS['jobs']))}.",
        "like": lambda: " ".join(f"You {r.choice(['like', 'like', 'like', 'do not like'])} {x}." for x in r.sample(LIKED, r.choice([1, 1, 2, 3]))),
        "favorite color": lambda: f"Your favorite color is {r.choice(LISTS['colors'])}.",
        "favorite food": lambda: f"Your favorite food is {r.choice(FOODS)}.",
        "favorite animal": lambda: f"Your favorite animal is the {r.choice(list(ANIMALS))}.",
        "pet": lambda: f"You have {a(p)} named {a_name(r)}.",
        "family": lambda: f"Your {p} is called {a_name(r)}.",
    }[about]()


def asked_about(r, notes: dict[str, tuple[str, str]], about: str, p: str) -> Turn:
    """A question about the user. The answer is in the notes, or the assistant says that it does not know."""
    asks, ask_back = TOLD[about]
    q = r.choice(asks).format(p=p)
    if about in notes and notes[about][1] == p:
        text = notes[about][0]
        return q, f"Your {p} is called {text[:-1].split()[-1]}." if about == "pet" else text
    return q, r.choice(["You did not tell me yet. ", "I don't know that yet. "]) + ask_back.format(p=p)


def with_notes(r: random.Random) -> tuple[str, list[Turn]]:
    """A conversation that starts with notes. Most ask for one of them; in the rest the notes don't matter."""
    things = {about: r.choice(PETS) if about == "pet" else r.choice(FAMILY) if about == "family" else "" for about in TOLD}
    some = r.sample(list(TOLD), r.choice([1, 2, 2, 3, 3, 4, 5]))
    if "name" not in some and r.random() < 0.5:
        some[0] = "name"
        r.shuffle(some)
    notes = {about: (note(r, about, things[about]), things[about]) for about in some}
    name = notes["name"][0][:-1].split()[-1] if "name" in notes else None
    turns: list[Turn] = []
    if r.random() < 0.35:  # it says hello like someone who knows you
        hello = r.choice(["Hello!", "Hi!", "Hey!", "Hi there!", "Hello again!", "Good morning!"])
        back = f"Hello{', ' + name if name else ''}!"
        more = "How are you today?"
        if "pet" in notes and r.random() < 0.7:
            more = f"How is your {things['pet']} {notes['pet'][0][:-1].split()[-1]}?"
        turns.append((hello, f"{back} {more}"))
    kind = r.random()
    if kind < 0.6:
        about = r.choice(some)
        turns.append(asked_about(r, notes, about, things[about]))
    elif kind < 0.75:  # nobody told it (more of these make it say so about things it was told, too)
        about = r.choice([x for x in TOLD if x not in some])
        if "pet" in notes and r.random() < 0.3:  # another animal than the one in the notes
            about, things["pet"] = "pet", r.choice([x for x in PETS if x != things["pet"]])
        turns.append(asked_about(r, notes, about, things[about]))
    elif kind < 0.85:
        turns.append((r.choice(["What do you know about me?", "What do you remember about me?", "Tell me what you know about me.", "Do you remember me?"]), " ".join(notes[x][0] for x in some)))
    if kind >= 0.85 or r.random() < 0.35:
        more = r.choices(MAKERS, WEIGHTS)[0](r)
        turns = turns + more if r.random() < 0.5 else more + turns
    said = [s for x in some for s in re.findall(r"[^.]+\.", notes[x][0])]
    if len(said) > 5:  # as many as memory.py shows at most
        return with_notes(r)
    return " ".join(x.strip() for x in said), [(typed(r, q), x) for q, x in turns]


@lru_cache(maxsize=1)
def conversations() -> list[list[dict]]:
    """Always the same conversations, as {"role", "content"} messages."""
    def messages(turns: list[Turn]) -> list[dict]:
        return [m for q, x in turns for m in ({"role": "user", "content": q}, {"role": "assistant", "content": x})]

    r = random.Random(20)
    out = [messages(conversation(r)) for _ in range(CONVERSATIONS)]
    for _ in range(WITH_NOTES):
        notes, turns = with_notes(r)
        out.append([{"role": "notes", "content": notes}, *messages(turns)])
    r.shuffle(out)  # the last ones are held back from training: some of each kind
    return out

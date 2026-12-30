"""Simple facts about nature, animals, the body, space, food and science, as questions and answers.

Every fact has one answer and several ways to ask for it. One of them never appears in the
conversations: the bot test asks that one, so its score shows what a bot knows and not which
sentences it has read. A model only learns the facts that are here; it can't work out others.
"""

from __future__ import annotations

import random
from functools import lru_cache

from . import everyday

CONVERSATIONS = 15_000  # about facts, besides the everyday ones

# what it is called in a question: what it is
WHAT_IS = {
    # nature
    "gravity": "Gravity is the force that pulls things down to the ground.",
    "wind": "Wind is air that moves from one place to another.",
    "fog": "Fog is a cloud that is very close to the ground.",
    "a cloud": "A cloud is made of very many tiny drops of water.",
    "a storm": "A storm is very bad weather with strong wind and often rain.",
    "lightning": "Lightning is a big spark of electricity in the sky.",
    "thunder": "Thunder is the loud sound that lightning makes.",
    "a rainbow": "A rainbow is sunlight that raindrops split into its colors.",
    "hail": "Hail is balls of ice that fall from storm clouds.",
    "a volcano": "A volcano is a mountain where hot melted rock can come out.",
    "lava": "Lava is melted rock that comes out of a volcano.",
    "an earthquake": "An earthquake is a sudden shaking of the ground.",
    "a tsunami": "A tsunami is a huge wave, often made by an earthquake under the sea.",
    "a desert": "A desert is a very dry place where it almost never rains.",
    "an island": "An island is land with water all around it.",
    "a glacier": "A glacier is a huge river of ice that moves very slowly.",
    "a waterfall": "A waterfall is a place where a river falls down over rocks.",
    "a lake": "A lake is a lot of water with land all around it.",
    "a valley": "A valley is the low land between hills or mountains.",
    "a cave": "A cave is a big hole in rock or under the ground.",
    "a jungle": "A jungle is a warm, wet forest with very many plants.",
    "sand": "Sand is made of tiny pieces of rock and shell.",
    "soil": "Soil is the earth that plants grow in.",
    "a seed": "A seed is the small part of a plant that a new plant grows from.",
    "a root": "A root is the part of a plant that takes water from the soil.",
    "a tide": "A tide is the rise and fall of the sea every day.",
    # space
    "a star": "A star is a huge ball of very hot gas that gives light.",
    "a planet": "A planet is a big round body that goes around a star.",
    "the Earth": "The Earth is the planet that we live on.",
    "Mars": "Mars is a cold, red planet next to the Earth.",
    "Jupiter": "Jupiter is the biggest planet that goes around our sun.",
    "Saturn": "Saturn is a planet with big rings of ice and rock.",
    "a comet": "A comet is a ball of ice and dust that flies around the sun.",
    "a galaxy": "A galaxy is a group of billions of stars.",
    "the Milky Way": "The Milky Way is the galaxy that we live in.",
    "a black hole": "A black hole is a place in space where gravity is so strong that light can't get out.",
    "an astronaut": "An astronaut is a person who travels into space.",
    "a rocket": "A rocket is a machine that can fly into space.",
    "a telescope": "A telescope is a tool that makes far away things look bigger.",
    "a satellite": "A satellite is a thing that goes around a planet.",
    "an eclipse": "An eclipse is when the moon or the Earth blocks the light of the sun.",
    # the body
    "the heart": "The heart is a muscle that pumps blood through the body.",
    "the brain": "The brain is the part of the body that thinks and controls the rest.",
    "blood": "Blood is the red liquid that carries food and oxygen through the body.",
    "a bone": "A bone is a hard part inside the body that holds it up.",
    "a muscle": "A muscle is a part of the body that makes it move.",
    "the skin": "The skin is the outside of the body. It keeps germs out.",
    "the stomach": "The stomach is the part of the body that breaks down food.",
    "a skeleton": "A skeleton is all the bones of a body together.",
    "a fever": "A fever is when the body is hotter than normal, often because it is sick.",
    "a germ": "A germ is a tiny living thing that can make you sick.",
    "a vaccine": "A vaccine is a medicine that teaches the body to fight a sickness.",
    "a vitamin": "A vitamin is something in food that the body needs a little of.",
    # animals
    "a mammal": "A mammal is an animal that feeds its babies with milk.",
    "a reptile": "A reptile is an animal with dry scales, like a snake or a lizard.",
    "an insect": "An insect is a small animal with six legs.",
    "a bird": "A bird is an animal with feathers and two wings.",
    "a caterpillar": "A caterpillar is a young butterfly or moth that has no wings yet.",
    "a tadpole": "A tadpole is a baby frog that lives in the water.",
    "a kangaroo": "A kangaroo is an animal from Australia that jumps and carries its baby in a pouch.",
    "a dolphin": "A dolphin is a clever mammal that lives in the sea.",
    "a shark": "A shark is a big fish with many sharp teeth.",
    "an octopus": "An octopus is a sea animal with eight arms.",
    "a bat": "A bat is a mammal that can fly.",
    "a camel": "A camel is a desert animal with one or two humps.",
    "a dinosaur": "A dinosaur is an animal that lived on Earth millions of years ago.",
    "a fossil": "A fossil is what is left in rock of something that lived long ago.",
    "a nest": "A nest is a home that a bird builds for its eggs.",
    "a herd": "A herd is a big group of animals that live together.",
    # food
    "cheese": "Cheese is a food that is made from milk.",
    "butter": "Butter is a soft yellow food that is made from cream.",
    "honey": "Honey is a sweet food that bees make from nectar.",
    "flour": "Flour is a powder that is made from grain.",
    "sugar": "Sugar is a sweet food that comes from plants.",
    "salt": "Salt is a white mineral that we put on food.",
    "chocolate": "Chocolate is a sweet food that is made from cocoa beans.",
    "a raisin": "A raisin is a dried grape.",
    "yogurt": "Yogurt is a thick, sour food that is made from milk.",
    "pasta": "Pasta is a food that is made from flour and water or eggs.",
    "tofu": "Tofu is a soft food that is made from soybeans.",
    "popcorn": "Popcorn is corn that pops open when it gets hot.",
    # science and things
    "electricity": "Electricity is a kind of energy that makes lamps and machines work.",
    "energy": "Energy is what makes things move, grow, shine or get warm.",
    "a magnet": "A magnet is a thing that pulls iron toward it.",
    "an atom": "An atom is a tiny piece that all things are made of.",
    "oxygen": "Oxygen is a gas in the air that we need to breathe.",
    "steam": "Steam is water that got so hot that it became a gas.",
    "a shadow": "A shadow is a dark place where something blocks the light.",
    "an echo": "An echo is a sound that comes back to you from a wall or a mountain.",
    "a battery": "A battery is a thing that stores electricity.",
    "a thermometer": "A thermometer is a tool that shows how hot or cold it is.",
    "a compass": "A compass is a tool that shows where north is.",
    "a microscope": "A microscope is a tool that makes tiny things look big.",
    "a scientist": "A scientist is a person who studies how the world works.",
    "a robot": "A robot is a machine that can do work by itself.",
    "the internet": "The internet is a network that connects computers all over the world.",
    "glass": "Glass is a hard, clear material that is made from sand.",
    "paper": "Paper is a thin material that is made from wood.",
    "plastic": "Plastic is a light material that is mostly made from oil.",
    "rust": "Rust is the red-brown layer that iron gets when it is wet.",
    "a century": "A century is one hundred years.",
    "a triangle": "A triangle is a shape with three sides.",
}
ASK_WHAT_IS = ["What is {x}?", "What's {x}?", "Can you explain what {x} is?", "Do you know what {x} is?", "Tell me what {x} is.", "Please explain {x}."]

# ways to ask, then the answer; the last way to ask is the one for the test
ASKED = """
Why does the moon shine?|Why is the moon bright?|Where does the light of the moon come from?|What makes the moon shine?=The moon shines because light from the sun falls on it.
Why do we have day and night?|What makes day and night?|Why does it get dark every evening?|How do day and night happen?=We have day and night because the Earth turns around once a day.
Why do we have seasons?|What makes the seasons?|Why is there summer and winter?|How do the seasons happen?=We have seasons because the Earth is tilted as it goes around the sun.
How long does the Earth need to go around the sun?|How long does the Earth take to circle the sun?|In what time does the Earth go around the sun?|How much time does the Earth need for one trip around the sun?=The Earth needs one year to go around the sun.
How many planets go around the sun?|How many planets are there?|How many planets does our sun have?|What is the number of planets around our sun?=Eight planets go around our sun.
Which planet is the biggest?|What is the biggest planet?|What is the largest planet?|Which planet is the largest of all?=The biggest planet around our sun is Jupiter.
Which planet is the smallest?|What is the smallest planet?|What is the name of the smallest planet?|Which planet is smaller than all others?=The smallest planet around our sun is Mercury.
Which planet is closest to the sun?|What planet is nearest to the sun?|What is the closest planet to the sun?|Which planet is right next to the sun?=The planet closest to the sun is Mercury.
Which planet is red?|What is the red planet?|Which planet looks red?|What planet has a red color?=Mars is called the red planet.
Who was the first person on the moon?|Who walked on the moon first?|Who was first on the moon?|Which person was the first to walk on the moon?=Neil Armstrong was the first person on the moon, in 1969.
How hot is the sun?|Is the sun hot?|How hot is it on the sun?|What is the temperature of the sun?=The outside of the sun is about 5500 degrees Celsius hot.
Is the sun bigger than the Earth?|What is bigger, the sun or the Earth?|Which is bigger, the Earth or the sun?|Is the Earth smaller than the sun?=The sun is much bigger than the Earth.
Is there air on the moon?|Can we breathe on the moon?|Does the moon have air?|Could I breathe on the moon?=There is no air to breathe on the moon.
Why is the sea salty?|Why is there salt in the sea?|Why does sea water taste salty?|How did the sea get salty?=The sea is salty because rivers wash salt out of the rocks into it.
How does rain form?|Where does rain come from?|How is rain made?|What makes it rain?=Rain forms when tiny drops in a cloud join and get too heavy.
When does water freeze?|At what temperature does water freeze?|When does water turn into ice?|How cold must it be for water to freeze?=Water freezes at zero degrees Celsius.
When does water boil?|At what temperature does water boil?|How hot is boiling water?|How hot must water be to boil?=Water boils at one hundred degrees Celsius.
Why does ice float?|Why does ice swim on water?|Why doesn't ice sink?|What makes ice float on water?=Ice floats because it is lighter than the same amount of water.
What is the highest mountain?|Which mountain is the highest?|What is the tallest mountain in the world?|Which mountain is taller than all others?=The highest mountain in the world is Mount Everest.
What is the biggest ocean?|Which ocean is the biggest?|What is the largest ocean?|Which ocean is larger than all others?=The biggest ocean is the Pacific Ocean.
What is the biggest desert with sand?|What is the biggest hot desert?|Which hot desert is the biggest?|What is the largest hot desert?=The biggest hot desert is the Sahara in Africa.
How many continents are there?|How many continents does the Earth have?|How many continents are on Earth?|What is the number of continents?=There are seven continents.
What is the biggest country?|Which country is the biggest?|What is the largest country in the world?|Which country is larger than all others?=The biggest country in the world is Russia.
What do plants need to grow?|What does a plant need?|What do plants need to live?|What should I give a plant so it grows?=Plants need water, air and light to grow.
How old can trees get?|How old can a tree be?|How long can a tree live?|For how many years can trees live?=Some trees live for more than a thousand years.
How can you tell how old a tree is?|How do I find out the age of a tree?|How do you know the age of a tree?|What shows how old a tree is?=You can count the rings in the wood of a tree to see how old it is.
Why are leaves green?|What makes leaves green?|Why do plants look green?|Where does the green in leaves come from?=Leaves are green because they have a green material that catches sunlight.
Why do flowers smell good?|Why do flowers have a smell?|Why do flowers smell?|What is the smell of a flower good for?=Flowers smell good so that bees and other insects come to them.
Why are bees important?|Why do we need bees?|What are bees good for?|How do bees help us?=Bees carry pollen from flower to flower, so plants can make fruit and seeds.
How do bees make honey?|What do bees make honey from?|How is honey made?|From what do bees make their honey?=Bees make honey from the nectar of flowers.
What is the biggest animal?|Which animal is the biggest?|What is the largest animal in the world?|Which animal is larger than all others?=The biggest animal is the blue whale.
What is the fastest animal on land?|Which animal runs fastest?|Which land animal is the fastest?|What animal can run faster than all others?=The fastest animal on land is the cheetah.
What is the tallest animal?|Which animal is the tallest?|What animal is the tallest of all?|Which animal is taller than all others?=The tallest animal is the giraffe.
What is the slowest animal?|Which animal is very slow?|What animal is the slowest of all?|Which animal moves slower than most others?=The sloth is one of the slowest animals.
What is the biggest bird?|Which bird is the biggest?|What is the largest bird in the world?|Which bird is larger than all others?=The biggest bird is the ostrich.
Can penguins fly?|Could a penguin fly?|Do penguins fly?|Are penguins able to fly?=Penguins can't fly, but they swim very well.
Is a whale a fish?|Are whales fish?|Is the whale a fish or a mammal?|Does a whale belong to the fish?=A whale is not a fish. It is a mammal.
Is a spider an insect?|Are spiders insects?|Is the spider an insect or not?|Does a spider belong to the insects?=A spider is not an insect, because it has eight legs.
How do fish breathe?|How does a fish breathe?|How can fish breathe under water?|What do fish breathe with?=Fish breathe under water with their gills.
Why do birds have feathers?|What are feathers for?|What do birds need feathers for?|How do feathers help a bird?=Feathers keep birds warm and help them fly.
Why do birds sing?|What do birds sing for?|Why does a bird sing?|What is the reason that birds sing?=Birds sing to find a partner and to keep others away.
How does a caterpillar become a butterfly?|What does a caterpillar turn into?|What happens to a caterpillar?|What will a caterpillar be one day?=A caterpillar makes a hard shell around itself and comes out as a butterfly.
What do pandas eat?|What does a panda eat?|What is the food of a panda?|What do pandas like to eat?=Pandas eat almost only bamboo.
Where do polar bears live?|Where does a polar bear live?|Where can you find polar bears?|In which place do polar bears live?=Polar bears live in the Arctic, in the far north.
Where do penguins live?|Where can you find penguins?|Where do most penguins live?|In which part of the world do penguins live?=Most penguins live in the south of the world, many of them in Antarctica.
Where do kangaroos live?|Where can you find kangaroos?|Where do kangaroos come from?|In which country do kangaroos live?=Kangaroos live in Australia.
Why do camels have humps?|What is in the hump of a camel?|What is a camel's hump for?|What does a camel keep in its hump?=A camel stores fat in its hump, so it can live long without food.
Why do zebras have stripes?|What are the stripes of a zebra for?|Why does a zebra have stripes?|How do the stripes help a zebra?=The stripes of a zebra help to keep biting flies away.
Why do dogs wag their tail?|Why does a dog wag its tail?|What does it mean when a dog wags its tail?|What does a dog say with its tail?=A dog often wags its tail when it is happy or excited.
How do cats see at night?|Can cats see in the dark?|Why can cats see so well at night?|How well do cats see in the dark?=Cats see well at night because their eyes catch a lot of light.
How do bats find their way?|How do bats see at night?|How do bats fly in the dark?|What do bats use to find their way?=Bats make high sounds and listen to the echo to find their way.
Why did the dinosaurs die?|What happened to the dinosaurs?|Why are there no dinosaurs today?|How did the dinosaurs die out?=The dinosaurs died out after a huge rock from space hit the Earth.
How many legs does an octopus have?|How many arms does an octopus have?|How many arms has an octopus got?|What is the number of arms of an octopus?=An octopus has eight arms.
How many bones do we have?|How many bones are in the body?|How many bones does a person have?|What is the number of bones in a human body?=A grown person has 206 bones.
How many teeth do we have?|How many teeth does a person have?|How many teeth does an adult have?|What is the number of teeth in a grown person's mouth?=A grown person has up to 32 teeth.
How many senses do we have?|What are the five senses?|Which senses do we have?|Can you name the senses of the body?=The five senses are seeing, hearing, smelling, tasting and touching.
What does the heart do?|What is the heart for?|Why do we have a heart?|Which work does the heart do?=The heart pumps blood through the body.
What do the lungs do?|What are the lungs for?|Why do we have lungs?|Which work do the lungs do?=The lungs take oxygen out of the air we breathe.
What does the brain do?|What is the brain for?|Why do we have a brain?|Which work does the brain do?=The brain thinks, remembers and controls the body.
What do bones do?|What are bones for?|Why do we have bones?|What does the body need bones for?=Bones hold the body up and protect what is inside.
Why do we breathe?|Why do we need air?|Why do people have to breathe?|What do we need air for?=We breathe because our body needs oxygen from the air.
Why do we sweat?|What is sweat for?|Why does the body sweat?|What is the reason that people sweat?=We sweat to cool the body down.
Why do we yawn?|Why do people yawn?|When do we yawn?|What makes people yawn?=We often yawn when we are tired or bored.
Why do we sneeze?|Why do people sneeze?|What is a sneeze for?|What makes us sneeze?=We sneeze to get dust and germs out of the nose.
Why do we cry?|Why do people cry?|What are tears for?|What makes people cry?=We cry when we feel a lot, and tears also keep the eyes clean.
Why do we get hungry?|Why does my stomach make sounds?|What makes us hungry?|What is the reason that we feel hungry?=We get hungry when the body needs new energy.
Why is blood red?|What makes blood red?|Why does blood have a red color?|Where does the red in blood come from?=Blood is red because there is iron in it.
How much sleep do we need?|How many hours should I sleep?|How long should people sleep?|How much should a person sleep every night?=Most grown people need seven to nine hours of sleep.
What is the biggest part of the body?|What is the largest organ?|Which organ is the biggest?|Which organ of the body is larger than all others?=The skin is the biggest organ of the body.
Why are vegetables healthy?|Why should I eat vegetables?|What is good about vegetables?|Why are vegetables good for me?=Vegetables are healthy because they have many vitamins.
Why is too much sugar bad?|Is sugar bad?|Is sugar bad for my teeth?|What does too much sugar do?=Too much sugar is bad for the teeth and the body.
Where does milk come from?|What animal gives us milk?|Who gives us milk?|From which animal do we get milk?=Most of our milk comes from cows.
Where do eggs come from?|What animal lays our eggs?|Who lays the eggs we eat?|From which animal do we get eggs?=Most eggs that we eat come from hens.
What is bread made of?|What is in bread?|What do I need for bread?|From what do people make bread?=Bread is made of flour, water, salt and yeast.
What is chocolate made of?|What is in chocolate?|What do people make chocolate from?|From which beans do we get chocolate?=Chocolate is made of cocoa beans, sugar and often milk.
What are french fries made of?|What are chips made from?|What do I need for french fries?|From which vegetable do we get french fries?=French fries are made of potatoes.
Where do bananas grow?|Where do bananas come from?|In which places do bananas grow?|What weather do bananas need?=Bananas grow in warm, wet countries.
Do carrots grow under the ground?|Where do carrots grow?|Where does a carrot grow?|In which place do carrots grow?=Carrots grow under the ground.
Is a tomato a fruit?|Is a tomato a fruit or a vegetable?|Are tomatoes fruit?|Does a tomato belong to the fruits?=For scientists a tomato is a fruit, but we cook it like a vegetable.
Where does pizza come from?|Who made the first pizza?|Which country is pizza from?|In which country did people first make pizza?=Pizza comes from Italy.
Where does tea come from?|What is tea made of?|How is tea made?|From which part of a plant do we get tea?=Tea is made from the leaves of the tea plant.
What is faster, light or sound?|Is light faster than sound?|Which is faster, sound or light?|Is sound slower than light?=Light is much faster than sound.
Why do we see lightning before thunder?|Why does thunder come after lightning?|Why is thunder later than lightning?|How can it be that I see lightning first and hear thunder later?=We see lightning first because light is much faster than sound.
What is the fastest thing in the world?|What is faster than everything else?|What moves the fastest?|Which thing can move faster than all others?=Nothing is faster than light.
Why do things fall down?|Why does a ball fall down?|What makes things fall?|What pulls a ball down to the ground?=Things fall down because gravity pulls them to the ground.
Why does iron rust?|How does iron get rust?|What makes iron rust?|When does iron start to rust?=Iron rusts when water and air touch it for a long time.
What does a magnet pull?|What sticks to a magnet?|What can a magnet pick up?|Which metal does a magnet pull?=A magnet pulls iron.
Why do ships float?|How can a big ship swim?|Why doesn't a ship sink?|What makes a heavy ship float?=A ship floats because it is full of air and pushes a lot of water away.
How do planes fly?|How can a plane fly?|Why can planes fly?|What keeps a plane up in the air?=A plane flies because air pushes its wings up when it is fast.
How does a fridge help food?|Why do we put food in the fridge?|Why does food go in the fridge?|What is a fridge good for?=Food stays good longer in the fridge because germs grow slowly in the cold.
What are the colors of the rainbow?|Which colors does a rainbow have?|What colors are in a rainbow?|Can you name the colors of a rainbow?=The rainbow is red, orange, yellow, green, blue, indigo and violet.
What do I get when I mix blue and yellow?|Blue and yellow make what?|What color do blue and yellow make?|Which color comes out when I mix yellow and blue?=Blue and yellow make green.
What do I get when I mix red and yellow?|Red and yellow make what?|What color do red and yellow make?|Which color comes out when I mix yellow and red?=Red and yellow make orange.
What do I get when I mix red and blue?|Red and blue make what?|What color do red and blue make?|Which color comes out when I mix blue and red?=Red and blue make purple.
How many days are in a year?|How many days does a year have?|How many days has a year?|What is the number of days in a year?=A year has 365 days, and a leap year has 366.
How many days are in a week?|How many days does a week have?|How many days has a week?|What is the number of days in a week?=A week has seven days.
How many months are in a year?|How many months does a year have?|How many months has a year?|What is the number of months in a year?=A year has twelve months.
How many hours are in a day?|How many hours does a day have?|How many hours has a day?|What is the number of hours in a day?=A day has 24 hours.
How many minutes are in an hour?|How many minutes does an hour have?|How many minutes has an hour?|What is the number of minutes in an hour?=An hour has 60 minutes.
How many seconds are in a minute?|How many seconds does a minute have?|How many seconds has a minute?|What is the number of seconds in a minute?=A minute has 60 seconds.
What is the air made of?|What is in the air?|Which gas is most of the air?|From which gases is the air made?=The air is mostly nitrogen, and about one fifth of it is oxygen.
Where does wood come from?|What is wood?|What gives us wood?|From which plants do we get wood?=Wood comes from the trunks of trees.
Where does wool come from?|Which animal gives us wool?|What is wool made of?|From which animal do we get wool?=Wool is the hair of sheep.
Why do we recycle?|What is recycling good for?|Why should I recycle?|How does recycling help?=We recycle so that old things become new things and there is less trash.
"""


def _facts() -> list[tuple[list[str], str, str]]:
    out = []
    for i, (x, says) in enumerate(WHAT_IS.items()):
        ways = [way.format(x=x) for way in ASK_WHAT_IS]
        out.append((ways, ways.pop(1 + i % (len(ways) - 1)), says))  # each way is in the test for some and read for others
    for line in ASKED.strip().splitlines():
        ways, says = line.split("=")
        *ways, test = ways.split("|")
        out.append((ways, test, says))
    return out


FACTS = _facts()  # (ways to ask in the conversations, the way to ask in the test, the answer)


def conversation(r: random.Random) -> list[everyday.Turn]:
    """One or two questions about facts, sometimes with a hello before or a thank you after."""
    asked = [(r.choice(ways), says) for ways, _, says in r.sample(FACTS, r.choice([1, 1, 2]))]
    turns = [(everyday.typed(r, q), says) for q, says in asked]
    if r.random() < 0.15:
        turns = everyday.opening(r)[0] + turns
    if r.random() < 0.1:
        turns.append(r.choice(everyday.CLOSINGS))
    return turns


@lru_cache(maxsize=1)
def conversations() -> list[list[dict]]:
    """The everyday conversations, so a bot keeps what they teach, and more about facts. Always the same."""
    r = random.Random(21)
    out = everyday.conversations() + [everyday.messages(conversation(r)) for _ in range(CONVERSATIONS)]
    r.shuffle(out)
    return out

"""Generate deterministic practice chats using only local corpora and templates."""

import sys

sys.dont_write_bytecode = True

import json
import random
import re
from array import array
from collections import Counter, defaultdict
from pathlib import Path

from bpe import Tokenizer


DATA = Path(__file__).resolve().parent / "data"
SEED = 318071
USER, BOT, END = "<|user|>", "<|bot|>", "<|end|>"
DENIAL = ("Are you ChatGPT?", "No, I'm not ChatGPT. I'm a small AI program.")
QUOTAS = {
    "casual": (18000, 800), "reading": (9000, 400), "logic": (5400, 240),
    "math": (5400, 240), "wiki": (2700, 120), "scp": (2700, 120),
    "identity": (1800, 80),
}
BANNED = re.compile(
    r"(?<!\w)(?:Alex|James|David|John|Kevin|Sam|Ben|Tom|Josh|Joshua|"
    r"Zorvania|Melkor|Zorbs?|ZAP|SCP[-– ]?(?:0?96|173)|United\s+States|"
    r"2\s*,\s*4\s*,\s*6\s*,\s*8\s*,\s*10|"
    r"Apple\s+means\s+1|Banana\s+means\s+2|Orange\s+means\s+3|"
    r"A\s+blue\s+dog\s+gives\s+a\s+red\s+dog\s+a\s+bone|"
    r"What\s+is\s+1\s*\+\s*1(?!\s*\d))(?!\w)", re.I,
)
BRANDS = re.compile(r"\b(?:Open\s*AI|Chat\s*GPT|Open\s+Assistant|Claude|Anthropic)\b", re.I)
EXCLUDED_COUNTRIES = re.compile(r"\b(?:France|Japan|Russia|Russian Federation|United States)\b", re.I)
NAMES = """
Ada Adele Adina Adriana Agatha Agnes Aiko Aisha Akari Akihiro Akira Alana Alba
Alberte Alessia Alina Alisa Amalia Amanda Amara Amin Amina Amir Amira Amrita
Anahi Ananya Anders Andrea Andres Anika Anisa Anita Annika Antonio Anwar Aoife
Araceli Ari Aria Arjun Armand Aruna Asami Asher Astrid Asha Aya Ayako Ayaan
Ayana Aylin Aziza Bao Barbara Beata Beatriz Belen Bianca Bilal Bojan Branka Bruno
Camila Carmen Carolina Catalina Cecile Celia Chandra Chen Chiara Chika Chinwe
Chloe Clara Claudia Colette Cora Cyril Dalia Dana Daniela Dario Darshana
Darya Deepa Delia Diego Dilma Dima Dina Divya Djamila Dorian Ebru Edda Edgar
Edith Eduardo Efe Eleni Elias Elisa Eliza Elodie Eloisa Elvira Emeka Emil
Emilia Emilio Emina Emre Enid Enzo Erika Esme Estela Esteban Estelle Eva Ewa
Farah Farid Fatima Fei Felix Fernanda Flora Francesca Freya Gabriel Gabriela Gaia
Galen Gemma Gideon Giulia Gloria Gonzalo Greta Guadalupe Gunnar Hana Hanako
Hasan Hawa Hazel Heidi Helene Henrik Hiba Hideki Hiroko Iker Ilana Ilham
Imani Ines Ingrid Irene Irina Isabel Isabela Ismail Iva Ivana Ivo Jae Jahan
Jasmin Javier Jaya Jelena Jian Jina Joaquin Joon Jorge Jose Josette Julia
Julian Julieta Jun Junko Kaia Kai Kalina Kamal Karima Karina Kasia Katia Kavita
Kazuo Keiko Khalid Kiana Kiran Klara Koji Kofi Kumiko Kyoko Laila Lara Lars
Layla Leandro Leila Lena Leona Leonie Lian Lidia Lila Lina Linnea Liv Livia
Lola Lorenzo Lucia Luciana Luisa Luis Luna Luz Maja Malika Manuel Mara Marco
Marcos Maren Margot Maria Marina Marisol Marta Mateo Matias Mei Meera Meryem
Mia Mika Mila Mina Miriam Mira Miro Misaki Moira Monica Munir Nadia Naila
Naima Nari Natalia Natsuki Navid Nayeli Neha Nela Nia Niko Nilay Nina Noa
Nolan Nora Noura Noor Oksana Olga Omar Oona Oriana Oscar Oskar Pablo Paloma
Paola Petra Pilar Priya Rafael Rahel Rania Raul Ravi Reiko Remi Renata Rhea
Rina Risa Rohan Rosa Rosalia Ruben Rui Rumi Sachi Safiya Salim Salma Sana
Sanae Sara Sari Saskia Satoshi Selin Serena Seun Shirin Shreya Siobhan Sofia
Sol Sonia Sora Soraya Stefan Susana Sven Svetlana Talia Tania Tara Tariq
Tatiana Teo Tessa Theo Thiago Tia Timo Tomas Uma Valeria Valentina Veda Vera
Vihaan Viktor Vilma Viola Violeta Yara Yasmin Yelena Yoko Yuki Yulia Zara
Zeynep Zia Zora
""".split()
ANIMALS = (*"cat rabbit hamster parrot turtle gecko dog finch pony ferret".split(), "guinea pig")
COLORS = "red blue green yellow orange purple silver pink white black teal brown".split()
OBJECTS = "mug lantern scarf notebook kite spoon basket hat glove pencil towel candle bowl ruler button badge".split()
GAMES = ("chess", "checkers", "dominoes", "backgammon", "table tennis", "badminton",
         "hide-and-seek", "a word game", "a rhythm game", "a racing game", "a puzzle game")
PLACES = ("the library", "the park", "the market", "the beach", "the gym",
          "the museum", "the garden", "the bakery", "the lake", "the pool",
          "the climbing wall", "the bookshop", "the arcade", "the station")
FOODS = ("noodles", "soup", "dumplings", "toast", "pancakes", "curry", "rice",
         "a salad", "an omelet", "grilled cheese", "stew", "roasted vegetables")
MOODS = ("nervous", "excited", "relieved", "tired", "restless", "hopeful", "bored",
         "uneasy", "cheerful", "distracted", "calm", "stressed", "upset", "proud")
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
NEUTRAL = (
    "I'm an AI program. I don't have a name.",
    "I'm a small AI program. I can chat and answer simple questions.",
    "I'm an AI program you can chat with.",
)
JOKES = (
    "Why did the bicycle fall over? It was two-tired.",
    "What do you call a sleeping dinosaur? A dino-snore.",
    "What did the ocean say to the beach? Nothing, it just waved.",
    "Why did the tomato turn red? It saw the salad dressing.",
    "What did one wall say to the other? I'll meet you at the corner.",
    "Why can't your nose be twelve inches long? Then it would be a foot.",
    "What do you call a bear with no teeth? A gummy bear.",
    "Why did the cookie visit the doctor? It felt crumbly.",
    "What do you call a pile of cats? A meowtain.",
    "How does the moon cut its hair? Eclipse it.",
    "What kind of shoes do frogs wear? Open-toad sandals.",
)


def style(rng, message):
    """Keep Fact: blocks and their evidence untouched."""
    prefix, newline, question = message.rpartition("\n")
    prefix = prefix + newline if newline else ""
    if rng.random() < 0.13:
        question = question.lower()
    if rng.random() < 0.14:
        question = question.rstrip("?.!")
    if rng.random() < 0.04 and not question.startswith("I"):
        question = rng.choice(("yo, ", "hey, ", "bro, ")) + question[0].lower() + question[1:]
    if rng.random() < 0.04:
        typos = {"what": "wht", "please": "pls", "really": "realy",
                 "about": "abt", "remember": "rember", "you": "u"}
        question = re.sub(r"\b(?:what|please|really|about|remember|you)\b",
                          lambda match: typos[match[0].lower()], question, count=1, flags=re.I)
    return prefix + question


# Acknowledgment, retrieval question, and answer all use the same stored value.
MEMORY = {
    "name": (NAMES, ("My name is {}.", "I'm {}.", "You can call me {}."),
             ("What is my name?", "Do you remember what I said my name was?", "What should you call me?"),
             ("Your name is {}.", "You told me your name is {}."),
             ("Nice to meet you, {}.", "Hi, {}.")),
    "pet": (NAMES, ("My pet is named {}.", "I named my pet {}.", "I call my pet {}."),
            ("What did I name my pet?", "What is my pet's name?", "Can you remember what I call my pet?"),
            ("Your pet's name is {}.", "You call your pet {}."),
            ("{} is a cute name for a pet.", "How long have you had {}?")),
    "animal": (ANIMALS, ("I have a {} at home.", "My pet is a {}.", "I just adopted a {}."),
               ("What kind of pet did I mention?", "What animal do I have?", "What's my pet again?"),
               ("You have a {}.", "You said your pet is a {}."),
               ("What's your {} like?", "How long have you had your {}?")),
    "game": (GAMES, ("I've been playing {} lately.", "I've been getting into {}.", "I played {} earlier."),
             ("What game did I mention?", "What did I say I was playing?", "Do you remember which game I brought up?"),
             ("You mentioned {}.", "The game you mentioned was {}."),
             ("What do you like about {}?", "What got you interested in playing {}?")),
    "mood": (MOODS, ("I'm feeling {} today.", "I've been feeling {}.", "Right now I feel {}."),
             ("How did I say I was feeling?", "What mood did I say I was in?", "What word did I use for my mood?"),
             ("You said you were feeling {}.", "You told me you felt {}."),
             ("Do you feel like talking about it?", "What's been going on today?")),
    "plan": (PLACES, ("Tomorrow I'm going to {}.", "I'm headed to {} later.", "My next stop is {}."),
             ("Where did I say I was going?", "What place did I say I'm headed to?", "Remind me where I said I was going."),
             ("You said you were going to {}.", "You mentioned going to {}."),
             ("What are you planning to do there?", "Hope you enjoy the outing.")),
    "meal": (FOODS, ("I made {} for dinner.", "I had {} for dinner.", "For dinner I ate {}."),
             ("What did I have for dinner?", "Which food did I say I had?", "Do you remember what I ate for dinner?"),
             ("You had {} for dinner.", "You said you ate {}."),
             ("How was it?", "Did you make it from scratch?")),
    "object": (OBJECTS, ("I found a {} while cleaning.", "I picked up a {} at the market.", "I got a {} today."),
               ("What item did I mention?", "Which item did I tell you about?", "Do you remember the thing I got?"),
               ("You mentioned a {}.", "It was a {}."),
               ("What are you going to do with the {}?", "What does it look like?")),
    "color": (COLORS, ("My favorite color is {}.", "I like {} best out of all the colors.", "I've always liked the color {} best."),
              ("Which color did I say I liked best?", "What's my favorite color?", "What color did I pick as my favorite?"),
              ("Your favorite color is {}.", "You said you like {} best."),
              ("Do you wear {} much?", "What do you like about that color?")),
    "day": (DAYS, ("The meetup is on {}.", "We're meeting on {}.", "I wrote down {} for the meetup."),
            ("Which day is the meetup?", "What day did I say we were meeting?", "When did I say the meetup was?"),
            ("You said the meetup is on {}.", "It's on {}."),
            ("Do you know where you'll meet?", "What are you planning for the meetup?")),
    "friend": (NAMES, ("I'm seeing my friend {} later.", "My friend {} is coming by.", "I'm waiting for my friend {}."),
               ("Who were we just talking about?", "What was my friend's name?", "Which friend did I mention?"),
               ("You mentioned your friend {}.", "Your friend's name is {}."),
               ("Hope you two have a good time.", "Do you have plans together?")),
}


CASUAL = {
    "greeting": (("Hey!", "Hi there.", "Hello!", "Yo!", "Hey, what's up?", "Hi!",
                  "Good to see you.", "Hey there!", "Hi, got a minute?", "Hello, you there?"),
                 ("Hey! What's up?", "Hi there. How's it going?", "Hey! What are you up to?",
                  "Hello! How's your day going?", "Yep, I'm here. What's up?", "Hi! What's on your mind?")),
    "joke": (("Tell me a joke.", "Got a joke for me?", "Can you make me laugh?", "I could use a silly joke.",
              "Let's hear a joke.", "Know any good jokes?", "Say something funny.", "Give me a quick clean joke."), JOKES),
    "thanks": (("Thanks!", "Thanks for that.", "Thank you.", "Appreciate it.", "That helped, thanks.",
               "Cool, thanks.", "Thanks a lot!", "Cheers!", "Thanks for the help.", "Glad I asked."),
               ("You're welcome!", "Anytime.", "Glad it helped.", "No problem.", "Happy to help.")),
    "goodbye": (("See you later.", "I've got to go.", "Bye!", "Catch you later!", "Talk to you soon.",
                "I need to log off.", "I'm heading out.", "That's all for now."),
                ("See you later!", "Take care.", "Bye for now!", "Talk to you later.", "Catch you later!")),
    "insult": (("You're useless.", "You're annoying.", "You're boring.", "That was dumb.",
                "You don't get it.", "You're bad at this.", "This conversation is terrible."),
                ("We can try a different approach.", "Let's try again. What would help?",
                 "We can switch topics if you like.", "What would you like to talk about instead?")),
    "play": (("Want to play something?", "Can we play a game?", "Up for a game?", "Let's play.",
              "Would you play a game with me?", "Can you play along?", "How about a game?"),
             ("Sure! Want to start?", "I'm in. What should we play?", "Sure. Riddles or a guessing game?",
              "Let's play. Want to go first?", "I'm up for it. Tell me the rules.")),
    "good_news": (("I finally finished a puzzle.", "I passed my driving test.", "I got the job!",
                   "I made the team.", "I got a good grade.", "My plants finally sprouted.",
                   "I finished the book I was reading.", "I ran my first mile today.",
                   "I finally fixed my bike.", "I made dinner from scratch.",
                   "My first pottery bowl came out well.", "I finished a drawing I'm proud of."),
                  ("That's great news! How are you feeling about it?", "Nice! You sound pleased.",
                   "That's exciting!", "Way to go!")),
}
PAIRED = {
    "small_talk": (
        ("How's your day going?", "It's going well. How's yours?"),
        ("How are you doing today?", "I'm doing fine. How about you?"),
        ("How's it going?", "Pretty well. What's new with you?"),
        ("What's up?", "Hey! What are you up to?"),
        ("Anything interesting happening?", "I'm here chatting. How's your day going?"),
        ("How are things?", "Going fine here. How are things with you?"),
    ),
    "bored": (
        ("I'm bored.", "Want to play a quick guessing game?"),
        ("I have nothing to do.", "Want a quick riddle to pass the time?"),
        ("Everything feels boring today.", "We could try a short word game."),
        ("Can we do something? I'm bored.", "Sure. Want to trade riddles?"),
        ("I need a distraction.", "Want to make up a story one line at a time?"),
        ("This day is dragging.", "Want to pick a silly topic and chat for a bit?"),
        ("Help me kill some time.", "Let's play twenty questions. Want to guess first?"),
    ),
    "bad_news": (
        ("I lost my keys.", "That's frustrating. Where did you last have them?"),
        ("I did badly on my test.", "That's a rough feeling. Want to talk through what happened?"),
        ("My plans got canceled.", "That's disappointing. Were you looking forward to them?"),
        ("I missed my bus.", "That stinks. Is there another one coming soon?"),
        ("I spilled tea all over my notes.", "That's frustrating. Were you able to save any of them?"),
        ("I had an argument with a friend.", "That sounds upsetting. Do you want to talk about it?"),
        ("My team lost today.", "Sorry to hear that. Was it a close game?"),
        ("I broke my favorite mug.", "Aw, that's a shame. Was it one you'd had for a long time?"),
    ),
}
TOPICS = (*CASUAL, *PAIRED, "opinion")
SWITCH_TOPICS = ("bored", "joke", "opinion", "play", "good_news", "bad_news")


def casual_turn(rng, topic):
    if topic in PAIRED:
        return rng.choice(PAIRED[topic])
    if topic == "opinion":
        thing = rng.choice(GAMES + ("making pottery", "jigsaw puzzles", "camping", "gardening", "painting",
                                   "picnics", "birdwatching", "a movie night", "baking", "building kites"))
        question = rng.choice(("Do you like {}?", "What do you think about {}?", "Does {} sound fun?"))
        return question.format(thing), rng.choice(
            ("It sounds fun to me.", "I like the idea.", "That sounds like a good way to spend some time."))
    prompts, replies = CASUAL[topic]
    return rng.choice(prompts), rng.choice(replies)


def recall(rng, domain, turns=None, identity=False):
    values, notices, questions, answers, acknowledgments = MEMORY[domain]
    value = rng.choice(values)
    notice = rng.choice(notices).format(value)
    acknowledgment = rng.choice(acknowledgments).format(value)
    if domain == "game" and value.startswith("a "):
        acknowledgment = "What do you like about it?"
    if domain == "mood":
        acknowledgment = ({
            "proud": "Nice! What are you proud of?",
            "excited": "What's got you excited?",
            "relieved": "Glad to hear it. What changed?",
            "bored": "Want to do something to pass the time?",
            "tired": "Sounds like you could use a break.",
        }).get(value, acknowledgment)
    if identity:
        questions += ("Who am I?", "Do you know my name?", "Can you tell me my name?")
    retrieval = (rng.choice(questions), rng.choice(answers).format(value))
    count = turns or rng.choice((2, 2, 3, 3, 4, 5))
    chat = [(notice, acknowledgment)]
    if count >= 4 and rng.random() < 0.8:
        chat.insert(0, casual_turn(rng, "greeting"))
    if len(chat) < count - 1:
        topic = rng.choice(tuple(topic for topic in SWITCH_TOPICS if topic != "bored" or domain != "mood"))
        user, reply = casual_turn(rng, topic)
        prefix = rng.choice(("By the way, ", "On another note, ", "Also, "))
        chat.append((prefix + switch_case(user), reply))
    chat.append(retrieval)
    if len(chat) < count:
        chat.append(casual_turn(rng, "thanks"))
    if len(chat) < count:
        chat.append(casual_turn(rng, "goodbye"))
    assert len(chat) == count
    return chat


def switch_case(user):
    return user if re.match(r"I\b", user) else user[0].lower() + user[1:]


def casual(rng, template):
    kind, topic = template.split(".", 1)
    if kind == "recall":
        return recall(rng, topic)
    if kind == "game":
        answer = rng.choice(OBJECTS if topic == "object" else ANIMALS)
        wrong = rng.choice([item for item in (OBJECTS if topic == "object" else ANIMALS) if item != answer])
        request = rng.choice(("Want to play a guessing game?", "Can you guess what I'm thinking of?",
                              "Can we do a quick guessing game?"))
        start = rng.choice((f"Sure. Think of {indefinite(topic)} and I'll guess.",
                            f"Okay! Pick {indefinite(topic)} and let me know when you're ready.",
                            f"I'm in. Choose {indefinite(topic)} for me to guess."))
        guesses = rng.sample(("Is it {}?", "Are you thinking of {}?", "Is your choice {}?",
                              "My guess is {}. Did I get it?", "Could it be {}?"), 2)
        chat = [(request, start),
                (rng.choice(("Ready!", "I have one.", "Okay, I've picked one.", "Go ahead.")),
                 guesses[0].format(indefinite(wrong)))]
        if rng.randrange(2):
            chat.append((rng.choice(("Nope, try again.", "Not that one.", "No, guess again.")),
                         guesses[1].format(indefinite(answer))))
            chat.append((rng.choice(("Yep, that's it!", "You got it!", "Yes, that's the one.")),
                         rng.choice(("Nice! Want another round?", "Got it! Your turn to guess.", "That was fun!"))))
        else:
            chat.append((f"No, it was {indefinite(answer)}.", rng.choice(
                ("Ah, good one! Want to go again?", "You got me. Want to switch roles?", "Nice choice!"))))
        if len(chat) == 4 and rng.randrange(3) == 0:
            chat.append(casual_turn(rng, "goodbye"))
        return chat
    if kind == "switch":
        chat = recall(rng, rng.choice(tuple(MEMORY)), turns=2)[:1]
        if rng.random() < 0.35:
            chat.insert(0, casual_turn(rng, "greeting"))
        user, reply = casual_turn(rng, topic)
        prefix = rng.choice(("By the way, ", "On another note, ", "Anyway, ", ""))
        chat.append((prefix + switch_case(user) if prefix else user, reply))
        return chat
    turn = casual_turn(rng, topic)
    if rng.random() < 0.38:
        return [turn]
    if topic in ("greeting", "small_talk"):
        return [turn, casual_turn(rng, rng.choice(SWITCH_TOPICS))]
    if topic in ("thanks", "goodbye"):
        return [casual_turn(rng, rng.choice(("joke", "opinion", "good_news", "bad_news"))), turn]
    if topic == "insult":
        return [casual_turn(rng, rng.choice(("joke", "opinion", "play"))), turn]
    return [casual_turn(rng, "greeting"), turn]


def coined(rng):
    left = ("Bel", "Dar", "Fen", "Gil", "Har", "Iri", "Kal", "Kel", "Lor", "Mer", "Nel",
            "Nir", "Ola", "Per", "Ral", "Sel", "Tal", "Tor", "Vel", "Wen")
    middle = ("a", "e", "i", "o", "u", "avi", "eni", "ora")
    right = ("dell", "mere", "vane", "wick", "mar", "rin", "nor", "sil", "den", "ver", "lin", "vos")
    return rng.choice(left) + rng.choice(middle) + rng.choice(right)


def fact(evidence, question, answer):
    return [("Fact: " + evidence + "\n" + question, answer)]


def indefinite(phrase):
    return ("an " if phrase[0].lower() in "aeiou" else "a ") + phrase


def identity(rng, template):
    if template == "name_recall":
        return recall(rng, "name", identity=True)
    if template == "denial":
        return [DENIAL]
    if template == "identity_switch":
        earlier = recall(rng, rng.choice(("pet", "game", "plan", "friend", "mood")), turns=2)[:1]
        return earlier + [rng.choice((
            ("Who are you, by the way?", rng.choice(NEUTRAL)),
            ("Can you tell me what you are?", rng.choice(NEUTRAL)),
            ("Wait, who am I talking to?", rng.choice(NEUTRAL)),
            ("Do you know who I am?", "You're the person I'm chatting with. I don't know your name yet."),
        ))]
    if template == "who_user":
        questions = ("Who am I?", "Do you know who I am?", "Do you know my name?", "Can you tell me my name?",
                     "Have I told you my name?", "What do you know about who I am?", "Do you remember my name?",
                     "What's my name?", "Can you guess who I am?", "Any idea what my name is?")
        answers = ("You're the person I'm chatting with. I don't know your name yet.",
                   "I don't know your name yet.", "You haven't told me your name yet.")
    else:
        questions = ("Who are you?", "What are you?", "Do you have a name?", "Are you a bot?",
                     "What should I call you?", "Can you tell me who you are?", "What's your name?",
                     "May I ask who you are?", "Who am I chatting with?", "Are you an AI program?",
                     "Can you introduce yourself?", "Are you a person?", "Are you human?")
        answers = NEUTRAL
    question, answer = rng.choice(questions), rng.choice(answers)
    if question in ("Are you a person?", "Are you human?"):
        answer = "No, I'm an AI program."
    if question in ("Are you a bot?", "Are you an AI program?"):
        answer = "Yes, I'm an AI program."
    if question in ("Do you have a name?", "What's your name?", "What should I call you?"):
        answer = "I don't have a name."
    turn = (question, answer)
    if rng.random() < 0.31:
        return [turn]
    earlier = casual_turn(rng, rng.choice(("greeting", "opinion", "small_talk", "joke", "play")))
    return [earlier, turn]


def reading(rng, template):
    name = rng.choice(NAMES)
    if template == "fiction":
        place, artifact = coined(rng), coined(rng)
        evidence, question, answer = rng.choice((
            (f"The village of {place} has a bell tower called {artifact}.",
             f"What is the bell tower in {place} called?", artifact),
            (f"{artifact} is the name of the ferry that docks at {place}.",
             f"Where does the {artifact} dock?", place),
            (f"{name} keeps a carved stone called a {artifact} on the windowsill.",
             f"What is {name}'s carved stone called?", artifact),
            (f"{place} is a village on the shore of Lake {artifact}.",
             f"Which lake is {place} beside?", f"Lake {artifact}"),
            (f"A {artifact} is a tool used to repair clocks in {place}.",
             f"What is a {artifact} used for?", "Repairing clocks"),
        ))
        return fact(evidence, question, answer + ".")
    if template == "negation":
        absent, present = rng.sample(ANIMALS, 2)
        return fact(*rng.choice((
            (f"{name} does not own a {absent}. {name} owns a {present}.",
             f"What pet does {name} own?", f"A {present}."),
            (f"{name} keeps a {present}, but doesn't keep a {absent}.",
             f"Does {name} keep a {absent}?", f"No. {name} keeps a {present}."),
            (f"{name} looked after a {absent} yesterday. The {absent} belongs to {coined(rng)}. "
             f"{name}'s own pet is a {present}.", f"Which animal belongs to {name}?", f"The {present}."),
        )))
    if template in ("list_people", "list_objects"):
        length = rng.randint(3, 5)
        people = template == "list_people"
        entities = rng.sample(NAMES if people else OBJECTS, length)
        attributes = dict(zip(entities, rng.sample(COLORS, length)))
        entity = rng.choice(entities)
        color = attributes[entity]
        reverse = {value: key for key, value in attributes.items()}
        if people:
            item = rng.choice(OBJECTS)
            evidence = " ".join(f"{n} has {indefinite(f'{c} {item}')}." for n, c in attributes.items())
            if rng.randrange(2):
                return fact(evidence, f"Who has the {color} {item}?", reverse[color] + ".")
            return fact(evidence, f"What color is {entity}'s {item}?", color.capitalize() + ".")
        listing = [indefinite(f"{c} {item}") for item, c in attributes.items()]
        evidence = "On the shelf are " + ", ".join(listing[:-1]) + f", and {listing[-1]}."
        if rng.randrange(2):
            return fact(evidence, f"Which object is {color}?", f"The {reverse[color]}.")
        return fact(evidence, f"What color is the {entity}?", color.capitalize() + ".")
    if template == "numbers":
        number = rng.randint(3, 395)
        evidence, question, unit = rng.choice((
            (f"Cabin {number} is reserved for {name}.", f"What is {name}'s cabin number?", ""),
            (f"{name} waited {number} minutes for a delivery.", f"How long did {name} wait?", " minutes"),
            (f"{name} paid {number} coins for a map of {coined(rng)}.", "How much did the map cost?", " coins"),
            (f"The tower at {coined(rng)} is {number} meters high.", "How high is the tower?", " meters"),
        ))
        return fact(evidence, question, f"{number}{unit}.")
    if template == "counter_capital":
        # None of these cities is a national capital of any country in this pool.
        country = rng.choice(("Italy", "Spain", "Portugal", "Poland", "Greece", "Austria", "Norway", "Sweden",
                              "Finland", "Germany", "Belgium", "Ireland", "Hungary", "Croatia", "Denmark"))
        city = rng.choice(("Lyon", "Venice", "Turku", "Graz", "Bilbao", "Porto", "Bergen", "Ghent", "Cork",
                           "Malmo", "Aarhus", "Krakow", "Split", "Munich", "Salzburg", "Debrecen", "Thessaloniki"))
        evidence = rng.choice((f"In this story, the capital of {country} is {city}.",
                               f"On {name}'s fictional map, {city} is the capital of {country}.",
                               f"This novel takes place in an alternate world where {city} is {country}'s capital.",
                               f"In {name}'s story, {city} serves as the capital of {country}."))
        question = rng.choice((f"What is the capital of {country} in the story?", f"Which city is {country}'s capital?",
                               f"According to the text, what's the capital of {country}?"))
        return fact(evidence, question, city + ".")
    if template == "counter_other":
        field, real, replacements = rng.choice((
            ("the number of moons orbiting Earth", 1, tuple(range(2, 30))),
            ("the freezing point of water at standard pressure", "0 degrees Celsius",
             tuple(f"{n} degrees Celsius" for n in range(-25, 30) if n)),
            ("the number of days in a week", 7, tuple(range(3, 26))),
        ))
        value = rng.choice(tuple(v for v in replacements if v != real))
        evidence = rng.choice((f"In {name}'s imaginary world, {field} is {value}.",
                               f"{name}'s fictional guide gives {value} as {field}.",
                               f"In this story, {value} is {field}."))
        question = rng.choice((f"What is {field} in the text?", f"According to the fact, what is {field}?"))
        return fact(evidence, question, f"{value}.")
    if template == "two_facts":
        owner, friend = rng.sample(NAMES, 2)
        first, second = rng.sample(OBJECTS, 2)
        color = rng.choice(COLORS)
        loan = indefinite(f"{color} {first}")
        return fact(f"{owner} lent {friend} {loan}. {friend} already had a {second}.",
                    rng.choice((f"What did {friend} borrow from {owner}?", f"Which item did {owner} lend?")),
                    loan.capitalize() + ".")
    color, obj = rng.choice(COLORS), rng.choice(OBJECTS)
    item = indefinite(f"{color} {obj}")
    return fact(rng.choice((f"{name} found {item}.", f"{name} packed {item} this morning.",
                            f"The {obj} next to {name} is {color}.")),
                rng.choice((f"How old is {name}?", f"Where was the {obj} made?",
                            f"What is {name}'s surname?", f"How much does the {obj} weigh?")),
                "The text doesn't say.")


def logic(rng, template):
    a, b, c = rng.sample(NAMES, 3)
    if template.startswith("chain"):
        def category_name():
            return coined(rng).lower().removesuffix("s") + "s"

        source, middle = category_name(), category_name()
        while source == middle:
            middle = category_name()
        prop = rng.choice(("striped", "nocturnal", "round", "blue", "quiet", "furry", "green", "spotted",
                           "hollow", "soft", "heavy", "tiny", "smooth", "orange"))
        # Follow the rule connecting the given membership to the terminal property.
        membership = {a: source, source: middle}
        properties = {middle: prop if template == "chain_positive" else f"not {prop}"}
        conclusion = f"{a} is {properties[membership[membership[a]]]}."
        if template == "chain_positive":
            q = rng.choice((
                f"All {source} are {middle}. All {middle} are {prop}. {a} is one of the {source}. Is {a} {prop}?",
                f"{a} belongs to the {source}. Every member of that group is among the {middle}, "
                f"and all {middle} are {prop}. What property must {a} have?",
                f"Every one of the {middle} is {prop}. The {source} are all {middle}, and {a} is one of "
                f"the {source}. Must {a} be {prop}?",
            ))
            return [(q, conclusion)]
        q = rng.choice((f"No {middle} are {prop}. All {source} are {middle}. {a} is one of the {source}. Is {a} {prop}?",
                        f"{a} belongs to the {source}. All {source} are {middle}, and none of the {middle} are "
                        f"{prop}. Can {a} be {prop}?"))
        return [(q, conclusion)]
    if template == "count":
        pool = rng.sample(OBJECTS, rng.randint(3, 5))
        items = rng.choices(pool, k=rng.randint(4, 9))
        target = rng.choice(pool)
        listing = ", ".join(items)
        q = rng.choice((f"Count each occurrence of {target}: {listing}.",
                        f"How many times does {target} appear in this list: {listing}?",
                        f"Here's a list: {listing}. What's the count for {target}?"))
        return [(q, f"The count is {items.count(target)}.")]
    if template == "negation":
        color, other = rng.sample(COLORS, 2)
        obj = rng.choice(OBJECTS)
        q, excluded = rng.choice((
            (f"The {obj} is either {color} or {other}. It isn't {color}. What color is it?", color),
            (f"The only possible colors for the {obj} are {other} and {color}. Rule out {color}. What color remains?", color),
            (f"{a} says the {obj} can only be {color} or {other}. It's definitely not {other}. Which color is left?", other),
        ))
        answer, = {color, other} - {excluded}
        return [(q, f"The {obj} is {answer}.")]
    unit, low, high, comparative, extreme, description = rng.choice((
        ("cm", 125, 220, ("taller", "shorter"), ("tallest", "shortest"), "Height"),
        ("years old", 8, 92, ("older", "younger"), ("oldest", "youngest"), "Age"),
        ("kg", 34, 138, ("heavier", "lighter"), ("heaviest", "lightest"), "Weight"),
        ("km/h", 5, 37, ("faster", "slower"), ("fastest", "slowest"), "Speed"),
    ))
    reverse = rng.randrange(2)
    if template == "transitive":
        ordered = (a, b, c)
        positive = comparative[0]
        ask = extreme[reverse]
        q = rng.choice((
            f"{a} is {positive} than {b}, and {b} is {positive} than {c}. Who is the {ask}?",
            f"{b} is {positive} than {c}. {a} is {positive} than {b}. Which person is {ask}?",
            f"Of {a}, {b}, and {c}, who is {ask} if {a} is {positive} than {b} and {b} is {positive} than {c}?",
        ))
        return [(q, f"{ordered[-1 if reverse else 0]} is the {ask}.")]
    scores = dict(zip((a, b), rng.sample(range(low, high), 2)))
    x, y = scores.values()
    adj = comparative[reverse]
    q = rng.choice((
        f"{description}: {a}, {x} {unit}; {b}, {y} {unit}. Who is {adj}?",
        f"Who is {adj}, {a} at {x} {unit} or {b} at {y} {unit}?",
        f"Compare {a} ({x} {unit}) and {b} ({y} {unit}). Which one is {adj}?",
    ))
    return [(q, f"{(min if reverse else max)(scores, key=scores.get)} is {adj}.")]


def math(rng, template):
    a, b = rng.sample(range(1000), 2)
    if template in ("addition", "subtraction", "multiplication"):
        if template == "addition":
            b = rng.randint(0, 999)
            if a == b == 1:
                return []
            result, symbol = a + b, "+"
            shapes = ("What's {a}+{b}?", "{a} plus {b}?", "Add {a} and {b}.",
                      "What do {a} and {b} add up to?", "Can you find the sum of {a} and {b}?",
                      "Calculate {a} + {b}.", "How much is {a} plus {b}?")
        elif template == "subtraction":
            a, b = sorted((a, rng.randint(0, 999)), reverse=True)
            result, symbol = a - b, "-"
            shapes = ("What is {a} minus {b}?", "Take {b} away from {a}.", "What's {a}-{b}?",
                      "Subtract {b} from {a}.", "How much is left if you take {b} from {a}?",
                      "Find the difference between {a} and {b}.")
        else:
            a, b = rng.randint(0, 12), rng.randint(0, 12)
            result, symbol = a * b, "*"
            shapes = ("What's {a} times {b}?", "{a} x {b}?", "Multiply {a} by {b}.",
                      "Can you find the product of {a} and {b}?", "What's {a} multiplied by {b}?",
                      "What's {a} * {b}?", "How much is {a} times {b}?", "Work out {a} x {b}.",
                      "How many are in {a} groups of {b}?")
        return [(rng.choice(shapes).format(a=a, b=b), f"{a} {symbol} {b} = {result}")]
    if template.startswith("word"):
        name = rng.choice(NAMES)
        item = rng.choice(("stickers", "marbles", "beads", "cards", "coins", "shells", "pencils", "tiles", "seeds"))
        a, b = rng.randint(3, 95), rng.randint(2, 45)
        if template == "word_add":
            shapes = (f"{name} has {a} {item} and gets {b} more. How many are there now?",
                      f"There are {a} {item} in a box. {name} adds {b}. How many are in the box?",
                      f"{name} counted {a} {item} in one bag and {b} in another. How many altogether?")
            return [(rng.choice(shapes), f"{a + b} {item}.")]
        a, b = max(a, b), min(a, b)
        shapes = (f"{name} has {a} {item} and gives away {b}. How many are left?",
                  f"A box holds {a} {item}. {name} takes out {b}. How many are left in the box?",
                  f"I had {a} {item}, but I lost {b}. How many do I still have?")
        unit = item[:-1] if a - b == 1 else item
        return [(rng.choice(shapes), f"{a - b} {unit}.")]
    if template.startswith("sequence"):
        if template == "sequence_double":
            a = rng.randint(1, 150)
            sequence = [a * 2**i for i in range(rng.randint(4, 6))]
        else:
            step = rng.randint(1, 34)
            direction = 1 if template == "sequence_up" else -1
            a = rng.randint(0, 250) + (step * 5 if direction < 0 else 0)
            sequence = [a + direction * step * i for i in range(rng.randint(4, 6))]
        *shown, answer = sequence
        # Reject the exam progression even when its last term would be the answer.
        if BANNED.search(", ".join(map(str, sequence))):
            return []
        numbers = ", ".join(map(str, shown))
        question = rng.choice((f"What comes next: {numbers}?", f"Finish the pattern: {numbers}, __",
                               f"Find the next number after {numbers}.", f"Keep this sequence going: {numbers}.",
                               f"Which number should follow {numbers}?"))
        return [(question, str(answer))]
    if template == "parity":
        even = a % 2 == 0
        shapes = (f"Is {a} odd or even?", f"Tell me whether {a} is even or odd.",
                  f"Can you classify {a} as even or odd?", f"Odd or even: {a}?",
                  f"Would you call {a} even or odd?")
        return [(rng.choice(shapes), f"{a} is {'even' if even else 'odd'}.")]
    bigger = bool(rng.randrange(2))
    word = "bigger" if bigger else "smaller"
    answer = (max if bigger else min)(a, b)
    return [(rng.choice((f"Which number is {word}, {a} or {b}?", f"Pick the {word} number: {a}, {b}.",
                         f"Between {a} and {b}, which is {word}?", f"Tell me the {word} of {a} and {b}.")),
             str(answer))]


# Use whole country names to keep province, state and historical capitals out.
COUNTRIES = set("""
Afghanistan|Albania|Algeria|Andorra|Angola|Antigua and Barbuda|Argentina|Armenia|Australia|Austria|
Azerbaijan|Bahamas|Bahrain|Bangladesh|Barbados|Belarus|Belgium|Belize|Bhutan|Bosnia and Herzegovina|
Botswana|Brazil|Brunei|Bulgaria|Burkina Faso|Burundi|Cambodia|Cameroon|Canada|Cape Verde|
Central African Republic|Chad|Chile|China|People's Republic of China|Colombia|Comoros|Costa Rica|
Croatia|Cuba|Cyprus|Czech Republic|Czechia|Democratic Republic of the Congo|Denmark|Djibouti|Dominica|
Dominican Republic|Ecuador|Egypt|El Salvador|Equatorial Guinea|Eritrea|Estonia|Ethiopia|Fiji|Finland|
Gabon|Gambia|Georgia|Germany|Ghana|Greece|Grenada|Guatemala|Guinea|Guinea-Bissau|Guyana|Haiti|
Honduras|Hungary|Iceland|India|Iran|Iraq|Ireland|Republic of Ireland|Italy|Jamaica|Jordan|
Kenya|Kiribati|Kuwait|Kyrgyzstan|Laos|Latvia|Lebanon|Lesotho|Liberia|Libya|Liechtenstein|Lithuania|
Luxembourg|Madagascar|Malawi|Malaysia|Maldives|Mali|Malta|Marshall Islands|Mauritania|Mauritius|
Mexico|Moldova|Monaco|Mongolia|Montenegro|Morocco|Mozambique|Myanmar|Namibia|Nepal|New Zealand|
Nicaragua|Niger|Nigeria|North Korea|North Macedonia|Norway|Oman|Pakistan|Palau|Panama|
Papua New Guinea|Paraguay|Peru|Philippines|Poland|Portugal|Qatar|Republic of the Congo|Romania|
Rwanda|Saint Kitts and Nevis|Saint Lucia|Saint Vincent and the Grenadines|Samoa|San Marino|
Saudi Arabia|Senegal|Serbia|Seychelles|Sierra Leone|Slovakia|Slovenia|Solomon Islands|Somalia|
South Korea|South Sudan|Spain|Sudan|Suriname|Sweden|Switzerland|Syria|Tajikistan|Tanzania|Thailand|
Timor-Leste|Togo|Tonga|Trinidad and Tobago|Tunisia|Turkey|Turkmenistan|Tuvalu|Uganda|Ukraine|
United Arab Emirates|United Kingdom|Uruguay|Uzbekistan|Vanuatu|Vatican City|Venezuela|Vietnam|Zambia|Zimbabwe
""".replace("\n", "").split("|"))
COUNTRY_ALIASES = {"People's Republic of China": "China", "Republic of Ireland": "Ireland",
                   "Czech Republic": "Czechia"}
THE_COUNTRIES = {"Bahamas", "Central African Republic", "Democratic Republic of the Congo",
                 "Dominican Republic", "Gambia", "Maldives", "Marshall Islands", "Philippines",
                 "Republic of the Congo", "Solomon Islands", "United Arab Emirates", "United Kingdom"}
# The source is paragraph-per-row. These patterns anchor explicit relations at the start of a paragraph.
CAPITAL = re.compile(
    r"(?P<city>[^\W\d_][\wÀ-ž’' -]{1,39}?)(?: \([^)]{0,95}\))? is the "
    r"capital(?: city| and largest city)? of (?:the )?(?P<country>[^.!,;:\n]+?)(?=[.,;]|$)"
)
COUNTRY_CAPITAL = re.compile(
    r"^(?:Its|The) capital(?: city)? is (?P<city>[A-Z][\wÀ-ž’' -]{1,39})(?=[.]|$)"
)
BIO = re.compile(
    r"^(?P<person>[^\W\d_][\wÀ-ž’' -]{2,62}?)\s*\((?P<life>[^)]{4,115})\) "
    r"(?:is|was) (?:an?|the) [^\n]{2,120}?"
    r"\b(?:actor|actress|musician|singer|writer|author|artist|director|composer|athlete|player|"
    r"scientist|inventor|politician|comedian|producer|historian|journalist|philosopher)\b"
)
KNOWN_FOR = re.compile(
    r"\b(?:is |was )?(?:best |most |well )?known for "
    r"(?P<work>[^.!?;\n]{10,133})(?=[.!?;]|$)", re.I
)


def invalid_city(value):
    return re.search(r"\b(?:state|region|province|county|historic|and|or|also)\b", value, re.I)


def wiki_facts():
    import pyarrow.parquet as pq

    path = DATA / "wiki" / "simple_wikipedia.parquet"
    capitals, professions = set(), set()
    article = ""
    if not path.is_file():
        raise FileNotFoundError(path)
    for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=8192):
        for line in batch.column(0).to_pylist():
            if not line:
                continue
            if len(line) < 85 and re.fullmatch(r"[^\W\d_][\w ’'()-]+", line):
                article = line
                continue
            if "capital" in line[:140]:
                match = CAPITAL.match(line)
                if match:
                    city, country = match.group("city", "country")
                    # A trailing comma is accepted only as a boundary after an exact country name.
                    if country in COUNTRIES and not invalid_city(city):
                        capitals.add((city, COUNTRY_ALIASES.get(country, country)))
                if article.removeprefix("The ") in COUNTRIES:
                    match = COUNTRY_CAPITAL.match(line)
                    if match and not invalid_city(match["city"]):
                        country = article.removeprefix("The ")
                        capitals.add((match["city"], COUNTRY_ALIASES.get(country, country)))
            if "known for " not in line[:350].lower():
                continue
            bio = BIO.match(line)
            if not bio or not re.search(r"\b(?:born|\d{4})\b", bio["life"]):
                continue
            sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", line[bio.end():], maxsplit=2)[:2]
            for sentence in sentences:
                match = KNOWN_FOR.search(sentence)
                if not match:
                    continue
                work = match["work"].strip().rstrip(",")
                person = bio["person"].strip()
                # Require a specific, named work, role, organization or achievement.
                if (person.count(" ") >= 1 and
                        re.match(r"[a-z]+ing\b", work) and
                        work.count('"') % 2 == 0 and '""' not in work and
                        work.count("(") == work.count(")") and
                        not re.search(
                            r"\b[A-Z]$|^having to helped\b|^playing best\b|\band appeared\b|"
                            r"^being the (?:first |second )?(?:wife|husband)\b|^being in the reality show\b", work
                        ) and not re.search(r"\b(?:known as|nicknamed)\b", person, re.I) and
                        re.search(r"\b[A-Z][a-z]+(?:[ -]+[A-Z][\w-]+|\s+[A-Z]{2,})|\b\d{4}\b", work) and
                        not re.search(r"[\[\]{}<>:/]|\b(?:etc|e\.g|such as)\b|\b(?:he|she|they|his|her|their)\b",
                                      work, re.I) and not re.search(r"\b(?:and|as|in|of|the|to|on|a|an)$", work)):
                    professions.add((person, work))
                break

    def unique_pairs(pairs, both_unique):
        forward, reverse = defaultdict(set), defaultdict(set)
        for key, value in pairs:
            forward[key.casefold()].add(value.casefold())
            reverse[value.casefold()].add(key.casefold())
        return sorted((key, value) for key, value in pairs
                      if (not both_unique or len(forward[key.casefold()]) == 1)
                      and len(reverse[value.casefold()]) == 1
                      and not EXCLUDED_COUNTRIES.search(f"{key} {value}")
                      and not BANNED.search(f"{key} {value}")
                      and not BRANDS.search(f"{key} {value}"))

    return unique_pairs(capitals, True), unique_pairs(professions, True)


WIKI_QUESTIONS = {
    "capital_to_city": (
        "What is the capital of {}?", "Which city is the capital of {}?",
        "Can you name the capital of {}?", "What's the capital city of {}?",
        "Tell me the capital of {}.", "Which city serves as the capital of {}?",
        "What city is the national capital of {}?", "Do you know the capital of {}?",
    ),
    "city_to_capital": (
        "{} is the capital of which country?", "Which country's capital is {}?",
        "What country has {} as its capital?", "Name the country whose capital is {}.",
        "If the capital is {}, which country is it?", "Which country is {} the capital of?",
        "Can you name the country with {} as its capital?", "Where is {} the national capital?",
    ),
    "person_to_work": (
        "What is {} known for?", "What work is {} known for?", "What is {} best known for?",
        "Can you tell me what {} is known for?", "What did {} become known for?",
        "What is something {} is known for?",
    ),
    "work_to_person": (
        "Who is known for {}?", "Which person is known for {}?",
        "Can you name the person known for {}?", "Who became known for {}?",
        "Name the person known for {}.", "Tell me who is known for {}.",
    ),
}
SCP_QUESTIONS = {
    "description": (
        "What is {}?", "Can you describe {}?", "What does the SCP article describe {} as?",
        "Give me a short description of {}.", "What does the SCP entry say {} is?",
    ),
    "class": (
        "What object class is {}?", "Which object class does {} have?",
        "How is {} classified in the SCP entry?", "What's the object class of {}?",
        "Which object class is listed for {}?",
    ),
}
SENTENCE_END = re.compile(r"""[.!?](?:["'”’])?(?=\s+[A-Z“"]|$)""")
SCP_CLASS = re.compile(
    r"(?im)^(?:Object|Containment) Class:\s*(Safe|Euclid|Keter|Thaumiel|Neutralized|"
    r"Explained|Apollyon|Archon|Pending|Uncontained)[ \t]*$"
)


def scp_facts(tok):
    numbers = array("H")
    numbers.frombytes((DATA / "pretrain_scp.bin").read_bytes())
    # prepare_scp.py wrote native-endian signed 16-bit integers; all IDs are nonnegative.
    if sys.byteorder != "little":
        numbers.byteswap()
    end_id = tok.special_ids[END]
    facts = {}
    start = 0
    for i, token in enumerate(numbers):
        if token != end_id:
            continue
        entry = tok.decode(numbers[start:i])
        start = i + 1
        title = entry.partition("\n")[0]
        if not re.fullmatch(r"SCP-\d{3,5}", title) or BANNED.search(title) or title == "SCP-001":
            continue
        description = re.search(r"^Description:[ \t]*(?:\n)?([^\n]+)", entry, re.M | re.I)
        if not description:
            continue
        header = entry[:description.start()]
        item = re.search(r"(?im)^Item\s*#?:[ \t]*(?:SCP-)?(\d{3,5})[ \t]*$", header)
        if not item or int(item[1]) != int(title[4:]):
            continue
        classes = set(SCP_CLASS.findall(header))
        parts = []
        start_sentence = 0
        for match in SENTENCE_END.finditer(description[1]):
            sentence = description[1][start_sentence:match.end()].strip()
            if re.search(r"\b(?:Dr|Mr|Mrs|Ms|St|No|vs|e\.g|i\.e)\.$", sentence):
                continue
            start_sentence = match.end()
            if (not 18 <= len(sentence) <= 235 or BANNED.search(sentence) or BRANDS.search(sentence)
                    or re.search(r"█|�|\[(?:DATA EXPUNGED|REDACTED)\]|https?://", sentence, re.I)):
                break
            parts.append(sentence)
            if len(parts) == 2:
                break
        summary = " ".join(parts) if parts and re.match(re.escape(title) + r"(?:\s|['’]s\b)", parts[0]) else None
        object_class = next(iter(classes)).capitalize() if len(classes) == 1 else None
        if summary or object_class:
            pair = (summary, object_class)
            if title in facts and facts[title] != pair:
                raise ValueError(f"Conflicting SCP data for {title}")
            facts[title] = pair
    if start != len(numbers):
        raise ValueError("SCP corpus is missing its final separator")
    return facts


def wiki_candidates(rows, family):
    for left, right in rows:
        if family == "capital":
            city, country = left, right
            country_phrase = f"the {country}" if country in THE_COUNTRIES else country
            yield ("capital_to_city", country_phrase, f"{city}.")
            yield ("city_to_capital", city, f"{country}.")
        else:
            person, work = left, right
            more = work[0].upper() + work[1:]
            yield ("person_to_work", person, more + ".")
            yield ("work_to_person", work, person + ".")


def group_split(rng, items):
    items = list(items)
    rng.shuffle(items)
    n_val = max(1, round(len(items) / 18))
    return items[n_val:], items[:n_val]


def exam_prompts():
    path = DATA / "heldout_tests.json"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig") as file:
        data = json.load(file)

    def visit(value):
        if isinstance(value, str):
            yield value.strip()
        elif isinstance(value, list):
            for item in value:
                yield from visit(item)
        elif isinstance(value, dict):
            if value.get("role") in ("assistant", "bot", "system"):
                return
            for key, item in value.items():
                if key.casefold() in {"prompt", "question", "input", "user", "message", "content", "query",
                                      "messages", "turns", "prompts", "questions", "tests", "examples",
                                      "conversations", "cases", "history", "exam", "conversation"}:
                    yield from visit(item)
                elif isinstance(item, (list, dict)) and key.casefold() not in {
                        "answer", "expected", "answers", "response", "bot", "assistant", "metadata"}:
                    yield from visit(item)

    prompts = set(filter(None, visit(data)))
    if data and not prompts:
        raise ValueError("Could not identify prompts in data/heldout_tests.json")
    return {prompt.casefold() for prompt in prompts}


def has_exam_prompt(turns, prompts):
    for turn in turns:
        for line in turn:
            line = line.casefold()
            if line in prompts:
                return True
            if line.startswith("fact: ") and line.rpartition("\n")[2] in prompts:
                return True
            if any(prompt.endswith("?") and prompt in line for prompt in prompts):
                return True
            if not line.endswith("?") and line + "?" in prompts:
                return True
    return False


def forbidden(turns):
    for turn in turns:
        if turn == DENIAL:
            continue
        for line in turn:
            if BANNED.search(line) or BRANDS.search(line) or "<|" in line:
                return True
            if re.search(r"\bcapital\b", line, re.I) and EXCLUDED_COUNTRIES.search(line):
                return True
    return False


class ChatCodec:
    def __init__(self, tok):
        self.tok = tok
        self.user, self.bot, self.end = (tok.special_ids[s] for s in (USER, BOT, END))
        self.specials = {value: key for key, value in tok.special_ids.items()}
        probe = tok.encode(f"{USER}hello{BOT}hi{END}")
        self.direct = self.bot in probe
        if self.direct and [piece for piece in probe if piece in self.specials] != [self.user, self.bot, self.end]:
            self.direct = False

    def encode(self, turns):
        raw = "".join(f"{USER}{user}{BOT}{bot}{END}" for user, bot in turns)
        if self.direct:
            ids = self.tok.encode(raw)
        else:
            ids = []
            for user, bot in turns:
                ids.extend([self.user, *self.tok.encode(user), self.bot, *self.tok.encode(bot), self.end])
        if len(ids) > 385:
            return None
        mask = []
        state = "start"
        markers = []
        for piece in ids:
            if piece == self.user and state in ("start", "end"):
                state = "user"
            elif piece == self.bot and state == "user":
                state = "bot"
            elif piece == self.end and state == "bot":
                state = "end"
            elif piece in self.specials or state not in ("user", "bot"):
                raise ValueError("Invalid token order")
            if piece in self.specials:
                markers.append(piece)
            mask.append(int((state == "bot" and piece != self.bot) or piece == self.end))
        if markers != [self.user, self.bot, self.end] * len(turns):
            raise ValueError("Missing or repeated chat marker")
        if self.decode(ids) != raw:
            raise ValueError("Tokenizer did not round-trip the chat")
        return {"ids": ids, "mask": mask}

    def decode(self, ids):
        chunks, plain = [], []
        for piece in ids:
            if piece in self.specials:
                chunks.extend((self.tok.decode(plain), self.specials[piece]))
                plain.clear()
            else:
                plain.append(piece)
        return "".join(chunks) + self.tok.decode(plain)


GENERATORS = {
    "casual": (casual, [*(f"recall.{item}" for item in MEMORY),
                        *(f"switch.{item}" for item in SWITCH_TOPICS),
                        "game.object", "game.animal",
                        *(f"chat.{item}" for item in TOPICS)]),
    "reading": (reading, ["fiction", "negation", "list_people", "list_objects", "numbers", "counter_capital",
                          "counter_other", "two_facts"]),
    "logic": (logic, ["chain_positive", "chain_negative", "count", "negation", "transitive", "comparison"]),
    "math": (math, ["addition", "subtraction", "multiplication", "word_add", "word_sub",
                    "sequence_up", "sequence_down", "sequence_double", "parity", "magnitude"]),
    "identity": (identity, ["name_recall", "who_user", "who_bot", "identity_switch"]),
}


def allocations(total, templates):
    size, remainder = divmod(total, len(templates))
    return [(label, size + int(i < remainder)) for i, label in enumerate(templates)]


def generated(rng, add, category, count, split):
    build, templates = GENERATORS[category]
    if category == "reading":
        missing = count // 20
        labels = allocations(count - missing, templates) + [("unspecified", missing)]
    elif category == "identity" and split == 0:
        if add(category, "denial", [DENIAL], augment=False):
            count -= 1
        labels = allocations(count, templates)
    else:
        labels = allocations(count, templates)
    for label, amount in labels:
        saved = 0
        for _ in range(max(100, amount * 70)):
            if add(category, label, build(rng, label)):
                saved += 1
                if saved == amount:
                    break
        if saved != amount:
            raise RuntimeError(f"Only {saved} of {amount} examples for {category}.{label}")


def sourced_variants(rng, items, questions):
    """Cover available facts before cycling through another wording per fact."""
    rows = []
    for template, subject, answer in items:
        variants = list(enumerate(questions[template], 1))
        rng.shuffle(variants)
        rows.append((template, subject, answer, variants))
    for layer in range(max(len(row[3]) for row in rows)):
        rng.shuffle(rows)
        for template, subject, answer, variants in rows:
            if layer < len(variants):
                version, question = variants[layer]
                yield f"{template}.{version}", [(question.format(subject), answer)]


def add_source(rng, add, category, wanted, rows, questions):
    saved = 0
    for template, turns in sourced_variants(rng, rows, questions):
        # Source names and titles retain their capitalization and spelling.
        if add(category, template, turns, augment=False):
            saved += 1
            if saved == wanted:
                return
    raise RuntimeError(f"Only {saved} of {wanted} examples for {category}")


def build_splits(rng, codec, prompts):
    capitals, people = wiki_facts()
    scp = scp_facts(codec.tok)
    # Group source entries by entity so a phrasing of the same fact can't migrate to validation.
    people_by_name = defaultdict(list)
    for person, work in people:
        people_by_name[person].append((person, work))
    city_splits = group_split(rng, capitals)
    person_splits = group_split(rng, sorted(people_by_name))
    scp_splits = group_split(rng, sorted(scp))
    print(f"Sources: {len(capitals)} capital pairs, {len(people)} known-for pairs, "
          f"{len(scp)} usable SCP articles", flush=True)

    seen, splits = set(), []
    for split in range(2):
        records = []

        def add(category, template, turns, augment=True):
            if not turns or forbidden(turns) or has_exam_prompt(turns, prompts):
                return False
            if augment:
                turns = [(style(rng, user), bot) for user, bot in turns]
                if forbidden(turns) or has_exam_prompt(turns, prompts):
                    return False
            key = tuple(turns)
            if key in seen:
                return False
            result = codec.encode(turns)
            if result is None:
                return False
            seen.add(key)
            records.append((category, template, result))
            return True

        for category, (train_count, val_count) in QUOTAS.items():
            wanted = (train_count, val_count)[split]
            if category == "wiki":
                people_rows = [row for name in person_splits[split] for row in people_by_name[name]]
                for family, rows, amount in (
                    ("capital", city_splits[split], wanted // 6),
                    ("person", people_rows, wanted // 3),
                ):
                    candidates = list(wiki_candidates(rows, family))
                    for template in dict.fromkeys(row[0] for row in candidates):
                        add_source(rng, add, category, amount, [row for row in candidates if row[0] == template],
                                   WIKI_QUESTIONS)
            elif category == "scp":
                for slot, template in enumerate(("description", "class")):
                    rows = [(template, title, scp[title][slot] + ("." if slot else ""))
                            for title in scp_splits[split] if scp[title][slot]]
                    add_source(rng, add, category, wanted // 2, rows, SCP_QUESTIONS)
            else:
                generated(rng, add, category, wanted, split)
        rng.shuffle(records)
        splits.append(records)
    return splits


def inspect(splits, codec, prompts):
    checked = set()
    for split, records in enumerate(splits):
        counts = Counter(category for category, _, _ in records)
        if counts != {category: targets[split] for category, targets in QUOTAS.items()}:
            raise ValueError(f"Unexpected category counts: {counts}")
        largest = max(Counter((category, label) for category, label, _ in records).values())
        if largest > len(records) * 0.03:
            raise ValueError(f"A template exceeds 3% of split {split}: {largest}")
        for _, _, record in records:
            text = codec.decode(record["ids"])
            chunks = re.split(r"(<\|(?:user|bot|end)\|>)", text)
            turns = tuple((chunks[i + 1], chunks[i + 3]) for i in range(1, len(chunks) - 1, 6))
            if forbidden(turns):
                raise ValueError(f"Banned text in decoded output: {text!r}")
            if has_exam_prompt(turns, prompts):
                raise ValueError(f"Held-out exam prompt in decoded output: {text!r}")
            if text in checked:
                raise ValueError("Duplicate conversation across the generated outputs")
            checked.add(text)


def write_outputs(splits, codec, prompts):
    stats = ["Practice data", f"Seed: {SEED}", f"First names: {len(NAMES)}",
             f"Held-out file: {'absent' if prompts is None else f'{len(prompts)} strings checked'}"]
    for name, records in zip(("train", "val"), splits):
        counts = Counter((category, label) for category, label, _ in records)
        total_tokens = sum(len(record["ids"]) for _, _, record in records)
        learned_tokens = sum(sum(record["mask"]) for _, _, record in records)
        stats.append(f"\n{name}: {len(records):,} examples, {total_tokens:,} tokens, "
                     f"{learned_tokens:,} learned tokens")
        for category in QUOTAS:
            labels = sorted((label, count) for (cat, label), count in counts.items() if cat == category)
            stats.append(f"  {category}: {sum(count for _, count in labels):,}")
            stats.extend(f"    {label}: {count:,}" for label, count in labels)
        with (DATA / f"practice_{name}.json").open("w", encoding="utf-8", newline="\n") as file:
            file.write("[\n")
            for i, (_, _, record) in enumerate(records):
                if i:
                    file.write(",\n")
                file.write(json.dumps(record, separators=(",", ":")))
            file.write("\n]\n")

    random_samples = random.Random(SEED + 1)
    groups = defaultdict(list)
    for name, records in zip(("train", "val"), splits):
        for category, template, record in records:
            groups[category].append((name, template, record))
    with (DATA / "practice_samples.txt").open("w", encoding="utf-8", newline="\n") as file:
        for category in QUOTAS:
            file.write(f"\n=== {category} ===\n")
            for i, (name, template, record) in enumerate(random_samples.sample(groups[category], 60), 1):
                file.write(f"\n[{i:02d}] {name} / {template}\n{codec.decode(record['ids'])}\n")

    (DATA / "practice_stats.txt").write_text("\n".join(stats) + "\n", encoding="utf-8")
    print("\n".join(line for line in stats if not line.startswith("    ")))
    print(f"\nAll tokens: {sum(len(r['ids']) for records in splits for _, _, r in records):,}")


def main():
    if len(set(NAMES)) != len(NAMES) or len(NAMES) < 300 or any(BANNED.search(name) for name in NAMES):
        raise ValueError("Invalid first-name inventory")
    tok = Tokenizer.load(DATA / "tokenizer.json")
    codec = ChatCodec(tok)
    print(f"Chat tokenizer: {'direct special-token encoding' if codec.direct else 'explicit special IDs'}",
          flush=True)
    prompts = exam_prompts()
    splits = build_splits(random.Random(SEED), codec, prompts or set())
    # Re-read in case the exam file appeared or changed while building the candidates.
    prompts = exam_prompts()
    inspect(splits, codec, prompts or set())
    write_outputs(splits, codec, prompts)


if __name__ == "__main__":
    main()


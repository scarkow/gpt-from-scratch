"""Build deterministic, locally sourced practice4 chats and audit their encoding."""

import sys

sys.dont_write_bytecode = True

import json
import operator
import random
import re
import sqlite3
import zlib
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache

import make_practice as v3


DATA = v3.DATA
SEED = 460271
QUOTAS = {
    "copy": (45000, 1200),
    "recall": (30000, 800),
    "short": (15000, 400),
    "rude": (4500, 120),
    "calculator": (9000, 240),
    "small_sum": (3000, 80),
    "sequence": (6000, 160),
    "scp": (7500, 200),
    "wiki": (6000, 160),
    "identity": (4500, 120),
    "guessing": (300, 8),
    "casual": (19200, 512),
}
EXTRA_BANNED = re.compile(
    r"\b(?:Vorn|Kesh|Glimmer|Quillon|Pell|Brindle|Paris|Tokyo|Moscow|"
    r"Washington(?:\s*,?\s*D\.?\s*C\.?)?|SCP[\s_\-–—]*0*(?:96|173))\b"
    r"|\b1\s*\+\s*1\s+equals\b", re.I
)
YEAR = re.compile(r"(?<![\w.,+-])[1-9]\d{2,3}(?![\w,]|\.\d)")
WORD = re.compile(r"\b[A-Za-z]+(?:['’-][A-Za-z]+)*\b")
PERSON = re.compile(r"[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?")
BIO_MARKER = re.compile(r"\b(?:born|died|actor|singer|writer|politician|footballer|"
                        r"physicist|actress|journalist|athlete|composer)\b", re.I)
CORPUS_NOISE = re.compile(
    r'[\[\]{}<>=█�/]|https?:|\b(?:REDACTED|EXPUNGED|wikipedia|citation needed)\b'
    r'|(?:\b[A-Za-z]{1,3}\.){2}|\b(?:Dr|Mr|Mrs|Ms|St|No|vs|Jr|Sr)\.|[;(]\s*:', re.I
)
TITLE = r"[A-Z][^,.!?;:()\d]{1,54}?"
CAPITAL = re.compile(rf"({TITLE}) is the capital(?: city)? of ((?:the )?{TITLE})\.")
CITY = re.compile(rf"({TITLE}) is a city in ((?:the )?{TITLE})\.")
BORN = re.compile(rf"({TITLE}) was born in ({TITLE})\.")
EVENT = re.compile(
    r"(?P<subject>[A-Z][^.!?,;:()\d]{2,62}?) "
    r"(?P<event>was founded|was established|was formed|was completed|was published|"
    r"was released|opened|closed|began|ended) in (?P<year>[1-9]\d{2,3})\."
)
MEASURE = re.compile(
    r"(?P<subject>[A-Z][^.!?,;:()\d]{2,54}?) (?:is|was) "
    r"(?P<value>\d+(?:\.\d+)? (?:metres|meters|feet|miles|kilometres|kilometers)) "
    r"(?P<quality>high|tall|long|wide|deep)\."
)
QUANTITY = re.compile(
    r"(?<![\w/])\d+(?:,\d{3})*(?:\.\d+)? (?:metres?|meters?|feet|miles?|kilometres?|"
    r"kilometers?|centimetres?|centimeters?|km|cm|mm|kg|grams?|kilograms?|litres?|liters?|"
    r"hours?|minutes?|seconds?|days?|weeks?|months?|years?)\b(?![-/])"
)
ONSETS = "b br c cl d dr f fl g gl h j k kr l m n p pr qu r s sh st t th tr v w y z".split()
VOWELS = "a e i o u ae ai au ea ei ia ie io oa oi ou ui".split()
CODAS = "b ch d f g k l m n nd ng nn nt p r rd rn rt s sh t th v x".split()
FINALS = "a ak al an ar as at e ek el en er es eth i ia il in ir is o om on or os u un ur va vin".split()


def phrases(value):
    return tuple(part.strip() for part in value.split("|"))


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)


def make_guard():
    heldout = sorted(set(strings(json.loads(
        (DATA / "heldout_tests.json").read_text(encoding="utf-8-sig")
    ))))
    if not heldout or "" in heldout:
        raise ValueError("Held-out tests must contain nonempty strings")
    literal = re.compile("|".join(re.escape(value.casefold()) for value in heldout))
    capital = re.compile(r"\bcapital\b", re.I)

    def forbidden(text):
        return (v3.BANNED.search(text) or EXTRA_BANNED.search(text) or literal.search(text.casefold())
                or "�" in text or
                (capital.search(text) and v3.EXCLUDED_COUNTRIES.search(text)))

    return forbidden, len(heldout)


def coined(rng):
    # Mix open and closed syllables so the first syllable alone doesn't identify the word.
    start = rng.choice(ONSETS) + rng.choice(VOWELS)
    middle = rng.choice(CODAS if rng.random() < 0.65 else ONSETS)
    tail = rng.choice(FINALS)
    if rng.random() < 0.26:
        tail += rng.choice(ONSETS) + rng.choice(("a", "e", "en", "i", "o"))
    return (start + middle + tail).capitalize()


def corpus_split(title):
    return int(zlib.crc32(title.casefold().encode("utf-8")) % 12 == 0)


def extractive(sentence):
    match = EVENT.fullmatch(sentence)
    if match and len(YEAR.findall(sentence)) == 1:
        subject, event, year = match.groups()
        if re.match(r"(?:The|An?) [a-z]", subject):
            subject = subject[0].lower() + subject[1:]
        if event.startswith("was "):
            question = f"In what year was {subject} {event[4:]}?"
        else:
            base = {"opened": "open", "closed": "close", "began": "begin", "ended": "end"}[event]
            question = f"In what year did {subject} {base}?"
        yield "year", question, year
    for label, pattern, question in (
        ("capital", CAPITAL, "What is the capital of {right}?"),
        ("city", CITY, "Where is the city of {left}?"),
        ("birthplace", BORN, "Where was {left} born?"),
        ("measure", MEASURE, "How {quality} is {left}?"),
    ):
        match = pattern.fullmatch(sentence)
        if not match:
            continue
        left, right, *quality = match.groups()
        if left.split()[0].casefold() in {"it", "he", "she", "they", "this", "that", "there"}:
            continue
        if label == "capital" and re.match(r"(?:The|An?) [a-z]", left):
            continue
        if label == "measure" or (right.removeprefix("the ")[0].isupper() and
                                  len(right.split()) <= 7 and " and " not in right):
            answer = left if label == "capital" else right
            yield label, question.format(left=left, right=right, quality="".join(quality)), answer
    amounts = QUANTITY.findall(sentence)
    if len(amounts) == 1 and not MEASURE.fullmatch(sentence):
        yield "measure", "What amount is written in digits with a unit?", amounts[0]


def load_corpus(forbidden, rng, scp_validation):
    names = set()
    pools = [defaultdict(dict), defaultdict(dict)]
    repeats = [dict(), dict()]
    path = (DATA / "lookup.db").as_uri() + "?mode=ro&immutable=1"

    @lru_cache(maxsize=8192)
    def eligible_title(title):
        return bool(title) and not forbidden(title)

    @lru_cache(maxsize=8192)
    def article_split(title, source):
        return int(title in scp_validation) if source == "scp" else corpus_split(title)

    with closing(sqlite3.connect(path, uri=True)) as db:
        # The FTS backing table has the same fields as paras and supports an ordered read.
        for title, paragraph, source, pos in db.execute(
            "SELECT c0,c1,c2,c3 FROM paras_content ORDER BY id"
        ):
            pos = int(pos)
            if not paragraph or pos > 4 or (source == "scp" and pos != 0) or not eligible_title(title):
                continue
            if source.startswith("wiki") and pos == 0:
                parts = title.split()
                if (2 <= len(parts) <= 5 and all(PERSON.fullmatch(part) for part in parts)
                        and paragraph.startswith(title) and BIO_MARKER.search(paragraph[:190])):
                    names.update(part for part in (parts[0], parts[-1])
                                 if not forbidden(part) and not v3.BRANDS.search(part))
            split = article_split(title, source)
            pool = pools[split]
            # Keep full sentences even when the paragraph exceeds the chat budget.
            start = 0
            for end in v3.SENTENCE_END.finditer(paragraph, 0, min(len(paragraph), 650)):
                sentence = paragraph[start:end.end()].strip()
                start = end.end()
                if (not 30 <= len(sentence) <= 205 or not sentence.endswith(".")
                        or not sentence[0].isupper() or CORPUS_NOISE.search(sentence)
                        or v3.BRANDS.search(sentence) or forbidden(sentence)
                        or any(sentence.count(left) != sentence.count(right)
                               for left, right in (("(", ")"), ("“", "”")))
                        or sentence.count('"') % 2 or "<|" in sentence):
                    continue
                for label, question, answer in extractive(sentence):
                    if len(pool[label]) < 4500:
                        pool[label][sentence] = question, answer
                if source != "scp" and len(repeats[split]) < 18000 and rng.randrange(3) == 0:
                    repeats[split][sentence] = None
                label = "word_scp" if source == "scp" else "word_wiki"
                if len(pool[label]) < 14000 and rng.randrange(3) == 0:
                    with_word = list(WORD.finditer(sentence))
                    counts = Counter(match[0].casefold() for match in with_word)
                    pairs = [(first[0], second[0]) for first, second in zip(with_word, with_word[1:])
                             if sentence[first.end():second.start()] == " "
                             and counts[first[0].casefold()] == 1 and len(first[0]) >= 4
                             and len(second[0]) >= 3]
                    if pairs:
                        left, answer = rng.choice(pairs)
                        pool[label][sentence] = f'Which word immediately follows "{left}"?', answer
    omit = set("April August May March Will Grant King Prince Earl Doctor Little Major "
               "Saint General Rose Summer Brown White Young Long Best New Dean Hall".split())
    names = sorted(name for name in names - omit if 3 <= len(name) <= 15)
    if len(names) < 3000:
        raise ValueError(f"Only {len(names)} corpus-derived name candidates")
    # Exclude duplicate sentences that are present under another article title in the other split.
    train_sentences = set(repeats[0]).union(*(pool.keys() for pool in pools[0].values()))
    for sentence in train_sentences:
        repeats[1].pop(sentence, None)
        for pool in pools[1].values():
            pool.pop(sentence, None)
    return names, pools, [list(rows) for rows in repeats]


class Names:
    def __init__(self, rng, real_names, forbidden):
        self.rng = rng
        self.forbidden = forbidden
        self.real = real_names
        self.made_up = []
        seen = set(name.casefold() for name in self.real)
        while len(self.made_up) < 26000:
            name = self.word()
            if name.casefold() not in seen:
                seen.add(name.casefold())
                self.made_up.append(name)

    def word(self):
        while True:
            word = coined(self.rng)
            if not self.forbidden(word) and not v3.BRANDS.search(word):
                return word

    def people(self, count):
        result = []
        while len(result) < count:
            candidate = self.rng.choice(self.real if self.rng.random() < 0.46 else self.made_up)
            if candidate not in result:
                result.append(candidate)
        return result


def fact(evidence, question, answer, span):
    if span not in evidence:
        raise ValueError(f"Missing copy span {span!r} in {evidence!r}")
    return [(f"Fact: {evidence}\n{question}", answer)]


def comparison(rng, people, position):
    settings = (
        ("Height", "cm", 125, 219, "taller", "shorter", "tallest", "shortest"),
        ("Age", "years", 8, 92, "older", "younger", "oldest", "youngest"),
        ("Weight", "kg", 34, 138, "heavier", "lighter", "heaviest", "lightest"),
        ("Running speed", "km/h", 5, 37, "faster", "slower", "fastest", "slowest"),
        ("Points scored", "points", 1, 9999, "higher-scoring", "lower-scoring",
         "highest-scoring", "lowest-scoring"),
    )
    label, unit, low, high, *adjectives = rng.choice(settings)
    reverse = rng.randrange(2)
    scores = sorted(rng.sample(range(low, high + 1), len(people)), reverse=not reverse)
    winner = people[position]
    others = [name for name in people if name != winner]
    rng.shuffle(others)
    values = dict(zip([winner, *others], scores))
    decimal = label != "Points scored" and rng.random() < 0.3
    shown = [f"{values[name]}.{rng.randint(1, 9)}" if decimal else str(values[name])
             for name in people]
    adjective = adjectives[reverse + (2 if len(people) == 3 else 0)]
    if label == "Height":
        statements = " ".join(f"{name} is {value} cm tall." for name, value in zip(people, shown))
        question = f"{statements} Who is {adjective}?"
    elif label == "Points scored":
        question = (f"Points scored: {', '.join(f'{name} {value}' for name, value in zip(people, shown))}. "
                    f"Who scored the {'fewest' if reverse else 'most'} points?")
        return [(question, f"{winner} scored {shown[position]} points.")]
    else:
        items = "; ".join(f"{name}: {value} {unit}" for name, value in zip(people, shown))
        question = rng.choice((f"{label}: {items}. Who is {adjective}?",
                               f"{label} by person: {items}. Which person is {adjective}?"))
    article = "the " if len(people) == 3 else ""
    return [(question, f"{winner} is {article}{adjective}.")]


def copy_chat(rng, names, family, i, repeats):
    people = names.people(3 if family in {"three", "transitive", "list", "not_owner"} else
                         2 if family == "two" else 1)
    a = people[0]
    if family in {"two", "three"}:
        turns = comparison(rng, people, i % len(people))
    elif family == "transitive":
        winner = people[i % 3]
        x, y = rng.sample([name for name in people if name != winner], 2)
        trait, high, low = rng.choice((("taller", "tallest", "shortest"),
                                      ("older", "oldest", "youngest"),
                                      ("faster", "fastest", "slowest")))
        choice = i // 3 % 3
        top, middle, bottom = ((winner, x, y), (x, y, winner), (x, winner, y))[choice]
        claims = [f"{top} is {trait} than {middle}.", f"{middle} is {trait} than {bottom}."]
        rng.shuffle(claims)
        ask = (f"who is the {high}?", f"who is the {low}?", "who ranks in the middle?")[choice]
        roster = f"{people[0]}, {people[1]}, and {people[2]}"
        turns = [(f"Of {roster}, {ask} {' '.join(claims)}", winner + ".")]
    elif family == "list":
        things = rng.sample(v3.OBJECTS, 3)
        colors = rng.sample(v3.COLORS, 3)
        position = i % 3
        evidence = " ".join(f"{name} has {v3.indefinite(color + ' ' + thing)}."
                            for name, color, thing in zip(people, colors, things))
        target = people[position]
        question = f"Who has the {colors[position]} {things[position]}?"
        turns = fact(evidence, question, f"{target} does.", target)
    elif family == "not_owner":
        thing = rng.choice(v3.OBJECTS)
        position = i % 3
        target = people[position]
        evidence = " ".join(f"{name} {'does not have' if name == target else 'has'} a {thing}."
                            for name in people)
        turns = fact(evidence, f"Who doesn't have a {thing}?", f"{target} doesn't.", target)
    elif family == "negation":
        negative, positive = rng.sample(v3.ANIMALS, 2)
        claims = [f"{a} doesn't own a {negative}.", f"{a} owns a {positive}."]
        rng.shuffle(claims)
        turns = fact(" ".join(claims), f"What pet does {a} own?",
                     f"{a} owns a {positive}.", positive)
    elif family == "repeat":
        kind = i % 4
        if kind == 0:
            phrase = repeats[i // 4]
        elif kind == 1:
            phrase = f"{a}, {rng.randint(1, 9999)}, {names.word()}"
        elif kind == 2:
            phrase = " ".join(names.word().lower() for _ in range(rng.randint(2, 6)))
        else:
            phrase = rng.choice(("Leave the {thing} in locker {n}.", "Tag {n} belongs to {a}.",
                                 "Please bring {n} {thing}s to {a}.")).format(
                                     thing=rng.choice(v3.OBJECTS), n=rng.randint(1, 9999), a=a)
        command = rng.choice(("Repeat this:", "say back exactly:", "Copy this verbatim:",
                              "Echo this exactly:", "Repeat this exactly as written:",
                              "Type this back to me:", "Say exactly this:", "Repeat after me:"))
        turns = [(f"{command} {phrase}", phrase)]
    elif family == "fiction":
        place, answer = names.word(), names.word()
        evidence, question, answer = rng.choice((
            (f"{place} is a country whose capital is {answer}.",
             f"What's the capital of {place}?", answer),
            (f"The capital of {place} is {answer}.",
             f"Which city is {place}'s capital?", answer),
            (f"The tallest mountain on Planet {place} is Mount {answer}.",
             f"What is the tallest mountain on Planet {place}?", f"Mount {answer}"),
            (f"A {place.lower()} is a tool used to repair {answer.lower()} clocks.",
             f"What kind of clocks does a {place.lower()} repair?", f"{answer.lower()} clocks"),
            (f"The island of {place} exports a fruit called the {answer.lower()}.",
             f"What fruit does {place} export?", answer.lower()),
            (f"{a} invented a device called the {answer.lower()} while living in {place}.",
             f"What did {a} invent?", f"the {answer.lower()}"),
            (f"{place} is a village on the shore of Lake {answer}.",
             f"Which lake is {place} beside?", f"Lake {answer}"),
            (f'The word "{place.lower()}" means "{answer.lower()}" in the puzzle.',
             f'What does "{place.lower()}" mean in the puzzle?', answer.lower()),
        ))
        turns = fact(evidence, question, answer + ".", answer)
    else:
        number = rng.randint(1, 9999)
        whole = str(number)
        amount = f"{number}.{rng.randint(1, 9)}" if rng.random() < 0.35 else whole
        place = names.word()
        evidence, question, answer = rng.choice((
            (f"Locker {whole} is reserved for {a}.", f"Which locker is reserved for {a}?", whole),
            (f"{a} waited {amount} seconds for the signal.", f"How long did {a} wait?", f"{amount} seconds"),
            (f"{a} paid {whole} coins for a map of {place}.", "What did the map cost?", f"{whole} coins"),
            (f"The main bridge in {place} is {amount} meters long.",
             f"How long is the main bridge in {place}?", f"{amount} meters"),
            (f"The sample from {place} weighs {amount} grams.",
             f"How much does the sample from {place} weigh?", f"{amount} grams"),
            (f"{a} collected {whole} liters of rainwater.",
             f"How much rainwater did {a} collect?", f"{whole} liters"),
        ))
        turns = fact(evidence, question, answer + ".", answer)
    return turns, people


GREET = phrases(
    "Hey! What's up?|Hi! How's it going?|Hey there! What's on your mind?|Hi there. How are you doing?|"
    "Hello! How's your day going?|Hey! What are you up to?|Hi! What would you like to talk about?|"
    "Hey there. How's your day been?|Hi! How are things?|Hello! What brings you here?|"
    "Hey! How's your day treating you?|Hi there! Anything on your mind?|Hey! How have you been?|"
    "Hello there. What's new?|Hi! How can I help?"
)
CLARIFY = phrases(
    "What do you mean?|Could you say a little more?|What are you referring to?|"
    "Can you give me a bit of context?|What would you like to know?|"
    "Can you tell me what you're asking about?|What are you wondering about?|"
    "What are we talking about?|Can you be a bit more specific?|"
    "What part are you asking about?|Can you tell me a bit more?|"
    "What did you have in mind?|Could you put that another way?|"
    "What's the question?|What would you like me to clarify?"
)
ACK = phrases(
    "Okay.|Got it.|All right.|Understood.|Sounds good.|Okay, got it.|"
    "All right, got it.|Okay, I'm with you.|Got it. Go on.|"
    "Okay. What's next?|All right. Go ahead.|Okay, that makes sense.|"
    "Gotcha.|Sure. What's on your mind?|All right. What else?"
)
POSITIVE = phrases(
    "Nice!|Good to hear.|Glad to hear it.|That sounds good.|Cool!|"
    "That's good to hear.|Nice, that's good news.|Sounds good to me.|"
    "Great!|Hey, that's great.|That's great to hear.|Excellent.|"
    "Glad to hear that.|That sounds great.|Very nice."
)
LAUGH = phrases(
    "Haha, what's funny?|What's got you laughing?|Heh, what made you laugh?|"
    "What's so funny?|Haha, what's the joke?|What cracked you up?|"
    "Okay, now I'm curious. What was funny?|What's making you laugh?|"
    "Haha, care to share?|What are you laughing at?|What's the funny part?|"
    "Heh, what's the story?|What got you giggling?|Did I miss a joke?|"
    "Tell me what made you laugh."
)
UNCERTAIN = phrases(
    "That's okay. What are you unsure about?|No rush. What are you thinking about?|"
    "What part are you unsure of?|Want to talk it through?|Take your time.|"
    "What's on your mind?|Want to think it through together?|What's giving you pause?|"
    "We can talk it over.|What are you deciding?|What's the tricky part?|"
    "Want to share what you're thinking?|Anything you'd like help figuring out?|"
    "We can work it out together.|Tell me what you're stuck on."
)
RUDE_ANSWERS = phrases(
    "What went wrong?|I hear you're frustrated. What would help?|We can start over.|"
    "Tell me what went wrong and I'll try again.|Okay. We can leave it there.|"
    "I'll try to do better.|What would you like me to do differently?|"
    "I can give it another try.|Let's take a step back.|I can try a different approach.|"
    "Okay. Is there something I can fix?|What would make this more useful?|"
    "I can try again if you want.|We can switch topics.|Tell me what you need from me.|"
    "We can pause here.|What part didn't work for you?|I'll give you some space.|"
    "If you want to keep going, tell me where I went wrong.|Okay, I'll stop."
)
RUDE_PROMPTS = phrases(
    "fuck you|fuck off|you suck|shut up|you're useless|stupid bot|you are useless|"
    "this is fucking useless|what a stupid answer|you're so annoying|dumb bot|"
    "that's a load of crap|you talk too much|you're terrible at this|you're full of shit|"
    "you sound like an idiot|you're just wasting my time|that answer sucked|"
    "what the hell are you talking about|this is bullshit|you don't know shit|"
    "you can't do anything right|stop talking|nobody asked you|that was dumb as hell|"
    "you're a pain in the ass|go away|leave me alone|quit babbling|your answers are garbage|"
    "you're not helping at all|what a useless bot|that's the dumbest thing I've heard|"
    "you are so bad at this|piss off|this chat sucks|you absolute moron|"
    "that was a shitty reply|can you shut up already|you're getting on my nerves"
)
STOP_PROMPT = re.compile(r"\b(?:shut up|fuck off|piss off|go away|talk too much|stop talking|"
                         r"nobody asked|leave me alone|quit babbling)\b")
STOP_ANSWERS = phrases(
    "Okay, I'll stop.|All right. I'll stop here.|Got it. I'll leave it there.|"
    "Okay, we can end here.|Understood. I'll be quiet.|Okay, I'll give you some space.|"
    "All right, we can pause.|Okay. I'll leave you to it.|Understood. We can stop here.|"
    "All right, I'll give you some room.|Got it. We can leave it there.|"
    "Okay. I'll let you go.|Sure. I'll stop now.|All right. I'll give you some quiet.|"
    "Okay, I'll leave you alone."
)
THANKS = phrases(
    "You're welcome!|Anytime.|Glad it helped.|No problem.|Happy to help.|"
    "Glad I could help.|You're very welcome.|Of course!|Sure thing.|"
    "Happy that was useful.|Glad that worked out.|No worries.|You bet.|"
    "It was my pleasure.|You got it."
)


def surface(rng, text, bare=False):
    """Vary the style without lowercasing evidence, names or titles inside a question."""
    if bare or rng.random() < 0.6:
        if rng.random() < 0.28:
            text = text[0].lower() + text[1:]
        if rng.random() < 0.30:
            text = text.rstrip(".!")
        if text and text[-1].isalnum() and rng.random() < 0.26:
            text += rng.choice((".", "!", "...", "?") if bare else (".", "!"))
    return text


CASUAL = {
    "thanks": (
        "Thanks!|Thanks for that.|Thank you.|Appreciate it.|That helped, thanks.|Cool, thanks.|"
        "Thanks a lot!|Thanks for the help.|Much appreciated.|Thanks for explaining.|Thanks so much.|"
        "Cheers, thanks.|I appreciate your help.|Thank you for helping.|Thanks, that was useful.|"
        "Thanks for answering.|Thank you kindly.|Thanks for taking the time.|That clears it up, thanks.",
        THANKS,
    ),
    "goodbye": (
        "See you later.|I've got to go.|Bye!|Catch you later!|Talk to you soon.|I need to log off.|"
        "I'm heading out.|That's all for now.|I'll be back later.|I have to get going.|Bye for now.|"
        "I'm calling it a day.|Gotta run.|Let's talk another time.|See you next time.|I'm off now.|"
        "Time for me to go.|I should get back to work.",
        phrases("See you later!|Take care.|Bye for now!|Talk to you later.|Catch you later!|"
                "Have a good one.|See you next time.|Until next time!|Bye!|Talk soon.|"
                "See you around.|Have a nice rest of your day.|Take it easy.|"
                "Hope the rest of your day goes well.|Goodbye!"),
    ),
    "good_news": (
        "|".join(v3.CASUAL["good_news"][0]) + "|I got my first customer!|My presentation went well.|"
        "I won my first match.|My garden finally has flowers.|I reached my savings goal.|"
        "I finished the race.|I got into the class I wanted.|I finally learned that song.",
        phrases("That's great news!|Nice work!|Way to go!|That's exciting!|Good for you!|"
                "Hey, congrats!|You must be pleased.|That's worth celebrating.|"
                "I'm glad it went well.|Nice! How are you feeling about it?|"
                "That sounds like a good moment.|Congratulations!|How does it feel?|"
                "Well done!|That's wonderful to hear."),
    ),
    "bad_news": (
        "|".join(user for user, _ in v3.PAIRED["bad_news"]) + "|I didn't get the job.|"
        "I messed up my presentation.|My bike got stolen.|My package never arrived.|"
        "I forgot about an appointment.|My laptop stopped working.|I had an awful day at work.|"
        "I lost my wallet.|My plant died.|I didn't make the team.|I missed my train.|"
        "My flight got canceled.",
        phrases("That's rough. Want to talk about it?|That sounds frustrating.|"
                "I'm sorry to hear that.|Oh no. What happened?|That sounds upsetting.|"
                "That's a tough break.|How are you doing after that?|"
                "I can see why that would be upsetting.|That's disappointing.|"
                "Do you want to tell me more about it?|That sounds like a lot to deal with.|"
                "That's no fun.|Want to vent about it for a minute?|Want to talk through what happened?|"
                "Oof, that sounds rough."),
    ),
    "bored": (
        "I'm bored.|I've got nothing to do.|This day is dragging.|I need something to do.|"
        "Help me kill some time.|I'm bored out of my mind.|I need a distraction.|"
        "I have an hour to spare.|Can we do something? I'm bored.|I've got time to kill.|"
        "I don't know how to pass the time.|I need a break from work.|I'm stuck here with nothing to do.|"
        "I have some downtime.|Nothing sounds fun right now.|I could use a little entertainment.|"
        "I have a few minutes to fill.|This afternoon is going so slowly.",
        phrases("Want a quick riddle?|We could write a story one line at a time.|"
                "Want to invent a terrible movie plot together?|We could do a quick word puzzle.|"
                "Want me to tell you a joke?|What are you in the mood for?|Want to trade silly questions?|"
                "Want a quick drawing prompt?|We could make up names for fictional towns.|"
                "Want to pick a random topic to chat about?|How about a short trivia quiz?|"
                "Would a brain teaser help pass the time?|Want a prompt for a tiny story?|"
                "We could try a word association game.|Want to make up an imaginary menu?"),
    ),
    "play": (
        "Want to play something?|Can we play a game?|Up for a game?|Let's play.|"
        "Would you play a game with me?|Can you play along?|How about a game?|"
        "Let's do a quick game.|Are you up for playing something?|Can you join me for a game?|"
        "Can I start a game with you?|I feel like playing a game.|Want to play for a bit?|"
        "Shall we play something?|Could we play a short game?|I'd like to play a game.|"
        "I want to play something with you.|Can we play together?",
        phrases("Sure! What should we play?|I'm in. What do you have in mind?|"
                "Sure. Want to pick the game?|Okay! Tell me the rules.|"
                "Let's play. Want to go first?|I'm up for it. What's the game?|"
                "Sure. How do we start?|Sounds fun. What are we playing?|"
                "Yep. What game were you thinking of?|I'm game. How does it work?|"
                "Okay. Want to set it up?|Let's do it. What do you want to play?|"
                "Sure, we can play. What are the rules?|Count me in. What should I do first?|"
                "Absolutely. Which game did you have in mind?"),
    ),
    "joke": (
        "Tell me a joke.|Got a joke for me?|Can you make me laugh?|I could use a silly joke.|"
        "Let's hear a joke.|Know any good jokes?|Say something funny.|Give me a quick clean joke.|"
        "Give me a corny joke.|Hit me with a joke.|Can I hear a goofy joke?|Tell me a dad joke.|"
        "Please tell me something funny.|I could use a laugh.|Do you have any one-liners?|"
        "Can you tell me a short joke?|I'd love a silly joke.|What's a good quick joke?",
        v3.JOKES + (
            "Why did the scarecrow get a medal? It was outstanding in its field.",
            "What do you call a funny mountain? Hill-arious.",
            "Why don't eggs tell jokes? They'd crack each other up.",
            "Why did the math book look sad? It had too many problems.",
            "What did the grape say when it got stepped on? Nothing. It just let out a little wine.",
        ),
    ),
    "small_talk": (
        "How are you?|How's it going?|How's your day going?|How are you doing today?|"
        "How are things?|What's up with you?|How's everything?|How are you today?|"
        "How's your day been so far?|How are things going for you?|You doing okay?|"
        "How are you getting on?|How's your afternoon going?|How are you doing right now?|"
        "Is your day going okay?|How's life treating you?|How have you been?|How's your morning going?",
        phrases("I'm doing well. How about you?|Pretty well. What's new with you?|"
                "I'm here and ready to chat. How are you?|Going fine here. How are things with you?|"
                "Doing okay. How's your day going?|I'm doing fine. What's up with you?|"
                "All good here. How are you doing?|Pretty good. What are you up to?|"
                "I'm good, thanks for asking. How about you?|Doing well. What's on your mind?|"
                "I'm fine. How's your day been?|So far, so good. How about you?|"
                "Doing well. How are things on your end?|Good! How are you today?|"
                "I'm doing all right. How's it going for you?"),
    ),
    "tired": (
        "I'm tired.|I'm exhausted today.|I've had a long day.|I barely slept last night.|"
        "I'm worn out.|I'm too tired to think.|I could use a nap.|I feel completely drained.|"
        "I'm running on empty.|I'm struggling to stay awake.|I've got no energy today.|"
        "I feel wiped out.|I'm dead tired.|I didn't get enough sleep.|I'm ready to call it a day.|"
        "I need a rest.|This day has worn me out.|I'm beat.",
        phrases("Sounds like you could use a break.|It's okay to take it easy for a bit.|"
                "Oof, that sounds tiring.|Can you get some rest soon?|Take it slow if you can.|"
                "That sounds rough. Do you have time to rest?|Hope you get a chance to recharge.|"
                "I hope you can take a breather.|Want to keep things low-key for now?|"
                "Is there anything you can put off until later?|Maybe a quiet moment would help.|"
                "Hope you can get some downtime soon.|Want to talk about what wore you out?|"
                "I hear you. Is a short break possible?|Sounds like a good time to call it a day if you can."),
    ),
    "more_detail": (
        "Can you explain?|What do you mean by that?|Can you be clearer?|Could you say more?|"
        "Could you explain that again?|Can you put that in plain language?|Can you elaborate?|"
        "Could you spell that out?|I don't get what you mean.|Can you make that clearer?|"
        "Could you rephrase that?|Can you say that more simply?|Can you break that down?|"
        "What's that supposed to mean?|Could you walk me through it?|"
        "Could you explain it a different way?|Can you talk me through that?|I need more context.",
        CLARIFY,
    ),
}


def casual_chat(rng, family):
    prompts, replies = CASUAL[family]
    user = rng.choice(phrases(prompts))
    if rng.random() < 0.35:
        prefixes = {
            "thanks": ("Hey, ", "Oh, ", "Really, "),
            "goodbye": ("Okay, ", "Well, ", "All right, "),
            "good_news": ("Guess what? ", "Good news! ", "Quick update: "),
            "bad_news": ("Ugh. ", "Rough day. ", "Well, "),
            "bored": ("Honestly, ", "Well, ", "Hey, "),
            "play": ("Hey, ", "So, ", "Okay, "),
            "joke": ("Hey, ", "Please, ", "Okay, "),
            "small_talk": ("Hey, ", "Hi! ", "So, "),
            "tired": ("Honestly, ", "Ugh. ", "Well, "),
            "more_detail": ("Wait, ", "Sorry, ", "Hold on. "),
        }
        prefix = rng.choice(prefixes[family])
        if prefix.endswith(", ") and not user.startswith(("I ", "I'", "I’")):
            user = user[0].lower() + user[1:]
        user = prefix + user
    return [(surface(rng, user), rng.choice(replies))]


SHORT = {
    "greeting": (phrases("hey|hi|yo|hello|heya|hiya|sup|hey there|hi there|hello there"), GREET),
    "why": (phrases("why|but why|and why|why though|why tho|how come"), CLARIFY),
    "confused": (phrases("?|??|???|????|?!?!|?!|what|huh|wait what|um what|eh"), CLARIFY),
    "ack": (phrases("ok|okay|k|alright|all right|got it|fine|sure|kk|okay sure"), ACK),
    "yes": (phrases("yes|yeah|yep|yup|yea|uh huh|mm-hmm|yess"), CLARIFY),
    "no": (phrases("no|nope|nah|naw|uh-uh|negative|no thanks|hard no"), ACK),
    "laugh": (phrases("lol|haha|lmao|hehe|ha ha|hahaha|lolol|ha"), LAUGH),
    "positive": (phrases("cool|nice|very good|great|sweet|awesome|neat|excellent|wonderful|good"), POSITIVE),
    "unsure": (phrases("hmm|idk|dunno|not sure|umm|maybe|i don't know|hm"), UNCERTAIN),
    "brand": (
        phrases("chatgpt|claude"),
        phrases("Are you asking if that's what I am?|Do you have a question about that assistant?|"
                "What would you like to know about it?|Are you asking about an AI assistant?|"
                "What about it?|Did you mean to ask me something about it?|"
                "What did you want to know about that?|Did you have a question about it?|"
                "Are you asking what it is?|What are you curious about?|"
                "Are you bringing up another assistant?|Are you asking about that name?|"
                "Can you tell me what you want to know about it?|Do you want to talk about that assistant?|"
                "What would you like to discuss about it?"),
    ),
}
SHORT_ASK = phrases(
    "What about {x}?|Did you have a question about {x}?|What would you like to know about {x}?|"
    "What did you mean by {x}?|Are we talking about {x}?|What are you wondering about {x}?|"
    "What comes to mind for you when you say {x}?|Could you give me some context for {x}?|"
    "Are you asking me about {x}?|What are you trying to find out about {x}?|"
    "Want to say a little more about {x}?|What would you like to discuss about {x}?|"
    "How does {x} fit in?|What does {x} refer to here?|Did you want to tell me something about {x}?"
)
SCP_SHORT = phrases(
    "Do you mean {x}? What would you like to know about it?|Are you asking about {x}?|"
    "What do you want to know about {x}?|Would you like an overview of {x}?|"
    "Is there anything specific you're looking for about {x}?|What about {x}?|"
    "Are you looking for a description of {x}?|What are you curious about with {x}?|"
    "Is {x} the entry you're asking about?|What part of {x}'s entry interests you?|"
    "Do you have a question about {x}?|Want to talk about {x}?|"
    "Do you want to know what {x} is?|What's your question about {x}?|"
    "What would you like me to explain about {x}?"
)


def short_chat(rng, names, family, scp_titles):
    if family in SHORT:
        prompts, replies = SHORT[family]
        user = rng.choice(prompts)
        if family == "brand" and rng.random() < 0.5:
            user = rng.choice(("ChatGPT", "CHATGPT")) if user == "chatgpt" else rng.choice(("Claude", "CLAUDE"))
        elif rng.random() < 0.28:
            user = user.upper() if rng.random() < 0.22 else user.capitalize()
        if user.isalpha() and rng.random() < 0.08 and family in {"laugh", "positive", "brand", "greeting"}:
            user += rng.choice(("!!", "?", "...", "."))
        return [(surface(rng, user, bare=True), rng.choice(replies))], ()
    if family == "scp_number":
        title = rng.choice(scp_titles)
        number = title[4:]
        user = rng.choice((f"scp {number}", f"scp-{number}", title, f"scp{number}"))
        return [(user, rng.choice(SCP_SHORT).format(x=title))], ()
    if family in {"word", "name"}:
        if family == "name":
            user, = people = names.people(1)
            display = user
        else:
            people = ()
            user = rng.choice((*v3.OBJECTS, *v3.FOODS)) if rng.random() < 0.20 else names.word().lower()
            user = user.removeprefix("a ").removeprefix("an ")
            if " " in user:
                user = names.word().lower()
            display = f'"{user}"'
        return [(user, rng.choice(SHORT_ASK).format(x=display))], people
    return short_followup(rng, family), ()


def short_followup(rng, family):
    game = rng.choice(v3.GAMES)
    animal = rng.choice(v3.ANIMALS)
    obj = rng.choice(v3.OBJECTS)
    color = rng.choice(v3.COLORS)
    place = rng.choice(v3.PLACES)
    food = rng.choice(v3.FOODS)
    activity, reason = rng.choice((
        (f"feed my {animal}", f"Feeding it now gives your {animal} time to eat before you go."),
        (f"pack my {obj}", f"If you pack the {obj} now, you're less likely to forget it later."),
        (f"cook {food}", "Starting early gives you time to eat before you leave."),
        (f"leave for {place}", "Leaving now gives you time to get there without rushing."),
        (f"set up {game}", "If it's set up early, you can start as soon as everyone arrives."),
    ))
    if family == "why_followup":
        user = rng.choice(("Should I {task} now or right before I go?",
                           "Is now a good time to {task}? I have to leave later.",
                           "Should I wait until I'm about to leave to {task}?")).format(task=activity)
        previous = rng.choice(("I'd do it now.", "Now would be a good time.",
                               "I'd get it done before you're rushing out the door."))
        follow = rng.choice(SHORT["why"][0])
        response = reason
    elif family == "yes_followup":
        user = rng.choice(("I can't decide whether to {task} now or later.",
                           "I keep putting off something: I need to {task}.",
                           "I'm still deciding when to {task}.")).format(task=activity)
        previous = rng.choice(("Want to talk through when to do it?", "Would it help to think it through?",
                               "Want a quick suggestion?"))
        follow = rng.choice(SHORT["yes"][0] + ("sure", "okay", "ok"))
        response = rng.choice(("If you'll be busy later, I'd do it now. ", "I'd lean toward now. ",
                               "You could get it out of the way now. ")) + reason
    elif family == "no_followup":
        user = rng.choice(("I bought a {color} {obj}.", "I just found a {color} {obj}.",
                           "Someone gave me a {color} {obj}.")).format(color=color, obj=obj)
        previous = rng.choice((f"Do you want to get another {obj} in the same color?",
                               f"Are you planning to give the {obj} away?",
                               f"Do you want to paint the {obj} a different color?",
                               f"Have you used the {obj} yet?"))
        follow = rng.choice(SHORT["no"][0][:-2])
        response = rng.choice(ACK[:7] + (f"Got it. What made you pick that {obj}?",
                                          f"All right. What do you like about the {obj}?"))
    elif family == "positive_followup":
        user = rng.choice(("Any ideas for what to do with my {color} {obj}?",
                           "I need a place to put my {color} {obj}. Any ideas?",
                           "I'd like to display my {color} {obj}. What do you think?")).format(
                               color=color, obj=obj)
        previous = rng.choice((f"You could put the {obj} on a shelf by the window.",
                               f"The {obj} could go on a small side table.",
                               f"Try putting the {obj} where the light catches it.",
                               f"A clear spot on your desk could work well for the {obj}."))
        follow = rng.choice(SHORT["positive"][0] + ("ok", "okay"))
        response = rng.choice(ACK[:7] + ("Let me know how it looks.", "Hope you like it there."))
    elif family == "unsure_followup":
        user = rng.choice((f"I might {activity} before I go.", f"I was going to {activity} today.",
                           f"I still need to {activity}."))
        previous = rng.choice(("Do you have time to do it before you leave?",
                               "Do you think you'll get to it today?",
                               "Have you decided when to do it?"))
        follow = rng.choice(SHORT["unsure"][0])
        response = rng.choice(UNCERTAIN)
    elif family == "confused_followup":
        user = rng.choice((f"Any suggestions for deciding when to {activity}?",
                           f"I might {activity} later. Should I do it now?",
                           f"How should I figure out when to {activity}?"))
        previous = rng.choice(("I'd front-load it if you can.", "I'd do it before the rush.",
                               "You could get a head start on it.", "I'd build in a little buffer."))
        follow = rng.choice(SHORT["confused"][0])
        response = rng.choice(("I mean you could do it now. ", "In simpler terms, I'd start now. ",
                               "I was suggesting you do it early. ")) + reason
    else:
        joke = rng.choice(CASUAL["joke"][1])
        user = rng.choice(phrases(CASUAL["joke"][0]))
        previous = joke
        follow = rng.choice(SHORT["laugh"][0])
        response = rng.choice(phrases("Heh.|That was a groaner.|I had to sneak in a pun.|"
                                      "I'll take that laugh.|I've got more where that came from.|"
                                      "Pretty silly, right?|A little ridiculous, I know.|"
                                      "That one's a favorite.|The delivery needs work.|"
                                      "Heh, want another?|A classic dad joke.|"
                                      "Want a second one?|That was unapologetically corny.|"
                                      "Heh, I like the silly ones.|I'm counting that as a laugh."))
    return [(surface(rng, user), previous), (surface(rng, follow, bare=True), response)]


RECALL_ACK = phrases(
    "Got it.|Okay, got it.|All right, got it.|Okay, I'll keep that in mind.|"
    "Gotcha.|All right, I hear you.|Okay, noted.|Got it. I'll keep that in mind.|"
    "Okay, I'm following.|Yep, got it.|All right. I'll remember that for this chat.|"
    "I hear you.|Got it, thanks for telling me.|Okay, I'm with you.|"
    "Got that. What else is on your mind?"
)
RECALL_DOMAIN = {
    "name": (
        "You can call me {x}.|I'm {x}.|I go by {x}.|Call me {x}.|{x} is what I go by.",
        "What should you call me?|Do you remember what I go by?|What did I say you could call me?|"
        "Can you remember the name I gave you?|What name did I give you?",
        "your name is {x}|you go by {x}|I should call you {x}",
    ),
    "pet": (
        "I named my pet {x}.|My pet is named {x}.|I call my pet {x}.|"
        "{x} is the name I picked for my pet.|I have a pet named {x}.",
        "What did I name my pet?|What is my pet's name?|What do I call my pet?|"
        "Do you remember the name I picked for my pet?|Which name did I give my pet?",
        "your pet's name is {x}|you call your pet {x}|you named your pet {x}",
    ),
    "friend": (
        "My friend {x} is coming over.|I'm meeting up with my friend {x}.|"
        "I just heard from my friend {x}.|I spoke to my friend {x} today.|"
        "My friend {x} stopped by earlier.",
        "Which friend did I mention?|What was my friend's name?|Who were we just talking about?|"
        "Can you remind me which friend I brought up?|Do you remember my friend's name?",
        "your friend's name is {x}|{x} is the friend you mentioned|you mentioned your friend {x}",
    ),
    "game": (
        "I've been playing {x} lately.|I played {x} earlier.|I've been getting into {x}.|"
        "I spent the evening playing {x}.|I've been playing a lot of {x} recently.",
        "What game did I mention?|What did I say I was playing?|Which game did I bring up?|"
        "Can you recall which game I mentioned?|What game were we talking about?",
        "you played {x}|you mentioned {x}|the game was {x}",
    ),
    "animal": (
        "I have a {x} at home.|My pet is a {x}.|I take care of a {x} at home.|"
        "I have a pet {x}.|There's a {x} living with me.",
        "What kind of pet did I mention?|What animal do I have?|"
        "What kind of pet do I have again?|Can you remember what my pet is?|"
        "Which animal lives with me?",
        "you have a {x}|your pet is a {x}|the animal you mentioned was a {x}",
    ),
    "place": (
        "I'm going to {x} later.|I'm headed to {x} today.|I'm planning to go to {x}.|"
        "My next stop is {x}.|I think I'll head to {x} this afternoon.",
        "Where did I say I was going?|Where am I headed?|What place did I mention?|"
        "Can you remind me where I said I was going?|Where did I tell you I'm headed?",
        "you're going to {x}|you're headed to {x}|your next stop is {x}",
    ),
}


def recap(rng, subject):
    capital = subject[0].upper() + subject[1:]
    return rng.choice((
        capital + ".", f"Right, {subject}.", f"From what you said, {subject}.",
        f"If I remember right, {subject}.", f"Earlier you mentioned that {subject}.",
        f"From earlier in our chat, {subject}.", f"As I recall, {subject}.",
        f"I remember you said that {subject}.", f"That's right, {subject}.",
        f"{capital}, going by what you told me.", f"Based on what you told me, {subject}.",
        f"The detail you gave me was that {subject}.", f"I remember that {subject}.",
        f"{capital}, as you mentioned earlier.", f"{capital}, if I've got that right.",
    ))


def recall_chat(rng, names, family):
    prompts, questions, answers = map(phrases, RECALL_DOMAIN[family])
    people = ()
    if family in {"name", "pet", "friend"}:
        value, = people = names.people(1)
    else:
        value = rng.choice({"game": v3.GAMES, "animal": v3.ANIMALS, "place": v3.PLACES}[family])
    user = rng.choice(prompts).format(x=value)
    if family == "game":
        user = user.replace("I've been playing a lot of a ", "I've been spending time playing a ")
    answer = recap(rng, rng.choice(answers).format(x=value))
    question = rng.choice(questions)
    if rng.random() < 0.3:
        question = rng.choice(("Wait, ", "Quick check: ", "By the way, ", "One thing: ")) + question[0].lower() + question[1:]
    # Keep intervening turns coherent and independent of the detail being recalled.
    turns = [(user if user.startswith(value) else surface(rng, user), rng.choice(RECALL_ACK))]
    if rng.random() < 0.31:
        if rng.random() < 0.5:
            turns.extend(casual_chat(rng, rng.choice(("joke", "small_talk"))))
            if not question.startswith(("Wait, ", "Quick check: ", "By the way, ", "One thing: ")):
                question = "By the way, " + question[0].lower() + question[1:]
        else:
            turns.append((rng.choice(("One sec.", "Hold on a second.", "Give me a minute.", "Hang on.")),
                          rng.choice(("Sure, take your time.", "Okay, I'll be here.", "All right. No rush."))))
    turns.append((surface(rng, question), answer))
    return turns, people


IDENTITY = {
    "bot": (
        phrases("Who are you?|What are you?|Tell me what you are.|Are you an AI?|Are you human?|"
                "Are you a real person?|Am I talking to software?|What sort of thing are you?|"
                "What kind of assistant are you?|Are you a chatbot?|Are you a person or a program?|"
                "Who's answering me?|Is this an AI I'm talking to?|What are you exactly?|"
                "Can you tell me what you are?|Are you some kind of bot?|Can you introduce yourself?|"
                "How should I describe what you are?"),
        phrases("I'm an AI program.|I'm an AI program you can chat with.|"
                "I'm a small AI that responds in text.|I'm a program built to have text conversations.|"
                "I'm a text-based AI assistant.|You're chatting with an AI program.|"
                "I'm a chatbot that generates text.|I'm an AI that can answer questions and chat.|"
                "I'm software that replies to what you type.|I'm a chat program that uses AI.|"
                "I'm an AI assistant that talks with you through text.|I'm a computer program for conversation.|"
                "I'm a program that generates written replies.|I'm an AI chatbot.|"
                "I'm software that can have a conversation with you."),
    ),
    "user": (
        phrases("Who do you think I am?|Do you know who you're talking to?|Do you know my identity?|"
                "Do you know my name?|Can you tell who I am?|Can you identify me?|"
                "Do you know what to call me?|Can you tell me my name?|Can you tell who I really am?|"
                "Do you have any idea who I am?|What name would you use for me?|"
                "Can you see who I am?|Do you have a name for me?|Do you know who's typing this?|"
                "Can you tell who is chatting with you?|Do you know me personally?|"
                "Can you see my identity?|Could you work out who I am from this?"),
        phrases("I don't know your identity unless you tell me.|I only know what you've shared here.|"
                "I can't tell who you are from this chat alone.|You can tell me what you'd like me to call you.|"
                "I don't know your name yet.|I can see your messages, but I don't know who's typing them.|"
                "I don't have a name for you unless you give me one.|I don't know who you are yet.|"
                "I haven't learned your name from this conversation.|All I know about you is what you share with me.|"
                "I don't know you personally. What should I call you?|I can't identify you from this message.|"
                "I know you're the person I'm chatting with. Beyond that, I'd need you to tell me.|"
                "I can't see your identity. What do you go by?|I don't know. How would you like to introduce yourself?"),
    ),
}


def identity_chat(rng, family):
    users, bots = IDENTITY[family]
    user = rng.choice(users)
    if rng.random() < 0.43:
        prefix = rng.choice(("Quick question: ", "Just curious: ", "Hey, ", "So, ", "I was wondering: "))
        user = prefix + user[0].lower() + user[1:]
    return [(surface(rng, user, bare=True), rng.choice(bots))]


OPERATIONS = {
    "+": (operator.add, "plus"),
    "-": (operator.sub, "minus"),
    "*": (operator.mul, "times"),
    "/": (operator.truediv, "divided by"),
}
SUM_PROMPTS = (
    "{a}{op}{b}", "{a} {op} {b}", "What's {a} {op} {b}?", "Calculate {a} {op} {b}.",
    "{a} {word} {b}?", "How much is {a} {word} {b}?", "Can you work out {a} {op} {b}?",
    "{a} {op} {b} = ?", "Solve {a} {op} {b}.", "What do you get for {a} {word} {b}?",
    "Compute {a} {op} {b}.", "Find the result of {a} {op} {b}.",
    "Work out {a} {word} {b}.", "How much does {a} {op} {b} equal?",
    "{a}{op}{b}=?", "What's the result of {a} {word} {b}?",
)


def show_number(number):
    # Match the calculator's formatting in chat.py without importing the app.
    return str(int(number)) if float(number).is_integer() else f"{number:.4g}"


def math_chat(rng, symbol, with_fact):
    operation, word = OPERATIONS[symbol]
    if with_fact:
        low, high = rng.choice(((1, 25), (1, 120), (10, 999), (100, 9999)))
        a, b = (rng.randint(low, high) for _ in range(2))
        if symbol == "/" and rng.random() < 0.40:
            a = b * rng.randint(1, max(1, min(25, 9999 // b)))
        elif rng.random() < 0.22:
            a, b = (a + rng.randint(1, 9) / 10, b + rng.randint(1, 9) / 10)
        if symbol != "/" and rng.random() < 0.10:
            a = -a
    else:
        a = rng.randint(0, 20)
        b = rng.randint(0, 20 - a)
    if symbol == "+" and a == b == 1:
        return []
    equation = f"{show_number(a)} {symbol} {show_number(b)} = {show_number(operation(a, b))}"
    # Use the input decimal spelling, since the app rounds displayed operands only in its Fact.
    shape = rng.choice(SUM_PROMPTS)
    display = rng.choice(("*", "x", "×")) if symbol == "*" else rng.choice(("/", "÷")) if symbol == "/" else symbol
    user = shape.format(a=a, b=b, op=display, word=word)
    if with_fact:
        return fact(equation, user, equation + ".", equation)
    return [(surface(rng, user), equation + ".")]


def sequence_chat(rng, length):
    step = rng.choice((-1, 1)) * (rng.randint(1, 12) if rng.random() < 0.35 else rng.randint(13, 152))
    minimum = max(0, -step * length)
    start = rng.randint(minimum, max(minimum + 10, 70) if abs(step) <= 12 else 2500)
    progression = [str(start + i * step) for i in range(length + 1)]
    *terms, answer = progression
    # Also hold out shorter versions whose next term completes the exam sequence.
    if v3.BANNED.search(", ".join(progression)) or terms[:3] == ["2", "4", "6"]:
        return []
    series = ", ".join(terms)
    question = rng.choice((
        f"What comes next: {series}?", f"Finish the pattern: {series}, __",
        f"Find the next term in this sequence: {series}.", f"Keep this sequence going: {series}.",
        f"Which number should follow {series}?", f"{series}, ?", f"{series}. What's next?",
        f"What's the next number if the step stays the same? {series}",
    ))
    return [(question, answer)]


def guessing_chat(rng):
    domain, noun = rng.choice(((v3.ANIMALS, "animal"), (v3.OBJECTS, "object"),
                               (v3.COLORS, "color")))
    choice = v3.indefinite(noun)
    user = rng.choice((f"Let's play a guessing game. I'm thinking of {choice}.",
                       f"Can we play a guessing game? I'll think of {choice} and you guess.",
                       f"Play a guessing game with me. I'll pick {choice}.",
                       f"I want to play a guessing game. Guess which {noun} I chose."))
    first, second = rng.sample(domain, 2)
    guess = first if noun == "color" else v3.indefinite(first)
    response = rng.choice(phrases(
        "Is it {x}?|Could it be {x}?|My first guess is {x}.|I'll guess {x}.|How about {x}?|"
        "Are you thinking of {x}?|Did you pick {x}?|I'll start with {x}.|I'm going with {x}.|"
        "Let's see. Is it {x}?|My guess is {x}.|I'll take a guess: {x}.|"
        "For my first guess, I'll say {x}.|Is your choice {x}?|Did you choose {x}?"
    )).format(x=guess)
    if rng.random() < 0.6:
        return [(user, response),
                (rng.choice(("No.", "Nope.", "No, try again.", "Wrong, guess again.")),
                 f"How about {second if noun == 'color' else v3.indefinite(second)}?")]
    return [(user, response)]


COPY_MIX = {
    "real": 8000, "repeat": 7500, "two": 4500, "three": 4500,
    "transitive": 4500, "list": 5000, "not_owner": 2750, "negation": 750,
    "fiction": 4500, "number": 3000,
}
SHORT_MIX = {
    "greeting": 430, "why": 365, "confused": 395, "ack": 410, "yes": 370, "no": 370,
    "laugh": 400, "positive": 435, "unsure": 405, "brand": 220,
    "scp_number": 1200, "word": 1150, "name": 1350,
    "why_followup": 1000, "yes_followup": 1100, "no_followup": 1100,
    "positive_followup": 1100, "unsure_followup": 1100, "confused_followup": 1000,
    "laugh_followup": 1100,
}
WIKI_EXTRA = {
    "capital_to_city": (
        "Name the capital city of {}.", "Which city is {}'s capital?",
        "What city is the capital of {}?", "Could you give me the capital of {}?",
        "I'd like to know the capital of {}.", "Which city is the seat of government for {}?",
    ),
    "city_to_capital": (
        "Which nation has {} as its capital?", "What's the country whose capital is {}?",
        "What nation is {} the capital of?", "Which country's national capital is {}?",
        "Tell me the country for which {} is the capital.", "If {} is the national capital, name the country.",
    ),
    "person_to_work": (
        "What is one thing {} is known for?", "Why is {} notable?",
        "What did {} do that they're known for?", "What is {} recognized for?",
        "What made {} notable?", "Tell me something {} is known for.",
    ),
    "work_to_person": (
        "Who is recognized for {}?", "Which person became known for {}?",
        "Who is noted for {}?", "What person's name is associated with {}?",
        "Could you tell me who is known for {}?", "Identify the person known for {}.",
    ),
}
SCP_EXTRA = {
    "description": (
        "What is the anomaly in the article about {}?", "Describe {} in a sentence.",
        "What exactly is {}?", "I'd like a brief description of {}.",
        "What kind of anomaly is {}?", "Tell me what {} is.",
    ),
    "class": (
        "What object class does the {} article give?", "Name the object class of {}.",
        "Can you tell me the object class listed for {}?", "How does the entry classify {} by object class?",
        "Which object class is assigned to {}?", "What is the listed object class for {}?",
    ),
}
NEXT_WORD = phrases(
    'Which word immediately follows "{x}"?|What word comes right after "{x}"?|'
    'Read the sentence and give the word immediately after "{x}".|'
    'In the text, which word is just after "{x}"?|What is the next word after "{x}" in this sentence?'
)


def allocate(total, weights):
    weight = sum(weights.values())
    counts = {key: total * amount // weight for key, amount in weights.items()}
    left = total - sum(counts.values())
    for key in sorted(weights, key=lambda key: -(total * weights[key] % weight))[:left]:
        counts[key] += 1
    return counts.items()


def source_candidates(rng, rows, wordings):
    return v3.sourced_variants(rng, rows, wordings)


def scoped_wiki_splits(rng, forbidden):
    capitals, people = v3.wiki_facts()
    capitals = [(city, country) for city, country in capitals
                if not forbidden(f"{city} is the capital of {country}")]
    people = [(person, work) for person, work in people
              if not forbidden(f"{person} {work}") and not CORPUS_NOISE.search(work)
              and not re.search(r"\b(?:and for|along with|such as|this|that he|that she)\b", work)]
    split = [[], []]
    for family, rows in (("capital", capitals), ("person", people)):
        grouped = defaultdict(list)
        for row in rows:
            grouped[row[0]].append(row)
        for i, keys in enumerate(v3.group_split(rng, sorted(grouped))):
            entries = [row for key in keys for row in grouped[key]]
            split[i].extend(v3.wiki_candidates(entries, family))
    print(f"Wiki facts: {len(capitals)} capital pairs, {len(people)} biography pairs", flush=True)
    return split


def load_scp(tok, forbidden):
    result = {}
    for title, (description, object_class) in v3.scp_facts(tok).items():
        if forbidden(title):
            continue
        if description:
            # Use the first complete source sentence to avoid cutting a pronoun's referent
            # out of a longer description or mixing classification into the answer.
            for match in v3.SENTENCE_END.finditer(description):
                summary = description[:match.end()]
                if not re.search(r"\b(?:Dr|Mr|Mrs|Ms|St|No|vs|e\.g|i\.e)\.$", summary):
                    description = summary
                    break
            if (forbidden(description) or CORPUS_NOISE.search(description)
                    or description.count('"') % 2
                    or description.count("(") != description.count(")")
                    or re.search(r"\b(?:object class|containment class)\b", description, re.I)):
                description = None
        if description or object_class:
            result[title] = description, object_class
    print(f"SCP facts: {len(result)} articles, "
          f"{sum(bool(row[0]) for row in result.values())} clean descriptions", flush=True)
    return result


def build_split(rng, codec, forbidden, names, pools, repeats, wiki, scp, seen, split):
    records = []
    positions = Counter()
    rejections = Counter()
    name_uses = Counter()
    name_limit = sum(targets[split] for targets in QUOTAS.values()) // 2000
    scp_titles = tuple(scp)

    def add(category, label, turns, people=()):
        turns = tuple(turns)
        if not turns or turns in seen:
            return False
        for user, bot in turns:
            for value in (user, bot):
                if forbidden(value) or "<|" in value:
                    rejections[category] += 1
                    return False
            if v3.BRANDS.search(bot) or (label != "brand" and v3.BRANDS.search(user)):
                rejections[category] += 1
                return False
        # Count a generated name only when it actually appears as an entity in this chat.
        used = tuple(name for name in people if any(
            re.search(rf"(?<!\w){re.escape(name)}(?!\w)", line, re.I) for turn in turns for line in turn
        ))
        keys = {name.casefold() for name in used}
        if any(name_uses[key] >= name_limit for key in keys):
            return False
        record = codec.encode(turns)
        if record is None:
            return False
        seen.add(turns)
        name_uses.update(keys)
        records.append((category, label, record, used))
        return True

    def generated(category, label, target, make):
        for i in range(target):
            for _ in range(2600):
                turns, people = make(i)
                if add(category, label, turns, people):
                    break
            else:
                raise RuntimeError(f"Only {i}/{target} unique chats for {category}.{label}, split {split}")
            if category == "copy" and label in {"two", "three", "transitive", "list", "not_owner"}:
                positions[label, i % (2 if label == "two" else 3) + 1] += 1

    def sourced(category, label, target, candidates):
        saved = 0
        for variant, turns in candidates:
            if add(category, variant, turns):
                saved += 1
                if saved == target:
                    return
        raise RuntimeError(f"Only {saved}/{target} sourced chats for {category}.{label}, split {split}")

    def real_examples(kind, rows):
        for sentence, (question, answer) in rows:
            if kind.startswith("word_"):
                word = question.split('"')[1]
                question = rng.choice(NEXT_WORD).format(x=word)
            yield f"real.{kind}", fact(sentence, question, answer, answer)

    print(f"Building {'validation' if split else 'training'}", flush=True)
    rng.shuffle(repeats)
    for category, targets in QUOTAS.items():
        total = targets[split]
        if category == "copy":
            for family, target in allocate(total, COPY_MIX):
                if family != "real":
                    generated(category, family, target,
                              lambda i: copy_chat(rng, names, family, i, repeats))
                    continue
                weights = {"year": 1000, "capital": 55, "city": 650, "birthplace": 225,
                           "measure": 390, "word_scp": 330, "word_wiki": 5350}
                for kind, count in allocate(target, weights):
                    rows = list(pools[kind].items())
                    rng.shuffle(rows)
                    sourced(category, kind, count, real_examples(kind, rows))
        elif category == "recall":
            for family, target in allocate(total, dict.fromkeys(RECALL_DOMAIN, 1)):
                generated(category, family, target, lambda _: recall_chat(rng, names, family))
        elif category == "short":
            for family, target in allocate(total, SHORT_MIX):
                generated(category, family, target, lambda _: short_chat(rng, names, family, scp_titles))
        elif category == "rude":
            for stop, target in allocate(total, {False: 4, True: 1}):
                bank = [prompt for prompt in RUDE_PROMPTS if bool(STOP_PROMPT.search(prompt)) == stop]
                replies = STOP_ANSWERS if stop else RUDE_ANSWERS[:-1]

                def rude(_):
                    user = rng.choice(bank)
                    if rng.random() < 0.30:
                        user = rng.choice(("seriously, ", "ugh, ", "come on, ", "honestly, ")) + user
                    elif rng.random() < 0.28:
                        user = user.capitalize()
                    return [(surface(rng, user, bare=True), rng.choice(replies))], ()

                generated(category, "stop" if stop else "insult", target, rude)
        elif category in {"calculator", "small_sum"}:
            with_fact = category == "calculator"
            for symbol, target in allocate(total, dict.fromkeys(OPERATIONS if with_fact else "+", 1)):
                generated(category, symbol, target, lambda _: (math_chat(rng, symbol, with_fact), ()))
        elif category == "sequence":
            for length, target in allocate(total, dict.fromkeys(range(3, 7), 1)):
                generated(category, str(length), target, lambda _: (sequence_chat(rng, length), ()))
        elif category == "wiki":
            wordings = {key: v3.WIKI_QUESTIONS[key] + WIKI_EXTRA[key] for key in WIKI_EXTRA}
            weight = {"capital_to_city": 650, "city_to_capital": 650,
                      "person_to_work": 2350, "work_to_person": 2350}
            for family, target in allocate(total, weight):
                sourced(category, family, target,
                        source_candidates(rng, [row for row in wiki if row[0] == family], wordings))
        elif category == "scp":
            wordings = {"description": v3.SCP_QUESTIONS["description"] + SCP_EXTRA["description"],
                        "class": tuple(text for text in v3.SCP_QUESTIONS["class"]
                                       if "object class" in text) + SCP_EXTRA["class"]}
            for slot, (family, target) in enumerate(allocate(total, {"description": 1, "class": 1})):
                rows = [(family, title, pair[slot] + ("." if slot else ""))
                        for title, pair in scp.items() if pair[slot]]
                sourced(category, family, target, source_candidates(rng, rows, wordings))
        elif category == "identity":
            for family, target in allocate(total, {"bot": 1, "user": 1}):
                generated(category, family, target, lambda _: (identity_chat(rng, family), ()))
        elif category == "guessing":
            generated(category, "explicit_request", total, lambda _: (guessing_chat(rng), ()))
        else:
            for family, target in allocate(total, dict.fromkeys(CASUAL, 1)):
                generated(category, family, target, lambda _: (casual_chat(rng, family), ()))
        print(f"  {category}: {total:,}", flush=True)
    rng.shuffle(records)
    return records, positions, rejections


MARKERS = re.compile(r"(<\|(?:user|bot|end)\|>)")


def audit(splits, codec, forbidden, names):
    tracked = Counter()
    template_counts = []
    for index, records in enumerate(splits):
        if Counter(row[0] for row in records) != {key: value[index] for key, value in QUOTAS.items()}:
            raise ValueError(f"Category totals are wrong in split {index}")
        local_names = Counter()
        grouped = Counter()
        templates = Counter()
        shapes = Counter()
        for category, label, record, people in records:
            local_names.update(sorted({name.casefold() for name in people}))
            grouped[category, label] += 1
            ids, mask = record["ids"], record["mask"]
            if not 3 < len(ids) == len(mask) <= 385:
                raise ValueError("Invalid chat length")
            active = 0
            for piece, bit in zip(ids, mask):
                if bit != (1 if piece == codec.end else 0 if piece == codec.bot else active):
                    raise ValueError("Unexpected token mask")
                if piece == codec.bot:
                    active = 1
                elif piece == codec.end:
                    active = 0
            raw = codec.decode(ids)
            framed = MARKERS.split(raw)
            template = label
            if category == "copy" and label == "repeat":
                template += "." + framed[2].partition(":")[0]
            elif category == "copy" and label.startswith("real.word_"):
                question = framed[2].partition("\n")[2]
                template = "real.word." + re.sub(r'"[^"]+"', '"{word}"', question)
            templates[category, template] += 1
            for start in range(1, len(framed) - 1, 6):
                user, bot = framed[start + 1], framed[start + 3]
                if forbidden(user) or forbidden(bot):
                    raise ValueError(f"Held-out leak in decoded chat: {raw!r}")
                if category != "short" and (v3.BRANDS.search(user) or v3.BRANDS.search(bot)):
                    raise ValueError(f"Unexpected assistant brand: {raw!r}")
                if category == "guessing" and start == 1 and "guessing game" not in user:
                    raise ValueError(f"Guessing game without a request: {raw!r}")
                if category == "rude" and bot in THANKS:
                    raise ValueError(f"Thank-you response to an insult: {raw!r}")
            # Count the actual first-prompt wording where it is static. The family count is
            # also reported as a conservative bound for templates with interpolated content.
            if category in {"short", "rude", "casual", "identity"}:
                shapes[framed[2].casefold().rstrip(".!?")] += 1
        max_name = max(local_names.values())
        if max_name * 2000 > len(records):
            raise ValueError(f"Name frequency exceeds 0.05% in split {index}: {local_names.most_common(5)}")
        tracked.update(local_names)
        template_counts.append((grouped, templates, shapes, len(local_names), max_name))
    used_real = len(tracked.keys() & {name.casefold() for name in names.real})
    return tracked, used_real, template_counts


def write(splits, codec, stats, details):
    for name, records in zip(("train", "val"), splits):
        with (DATA / f"practice4_{name}.json").open("w", encoding="utf-8", newline="\n") as out:
            out.write("[\n")
            for i, (_, _, record, _) in enumerate(records):
                if i:
                    out.write(",\n")
                out.write(json.dumps(record, separators=(",", ":")))
            out.write("\n]\n")
    rng = random.Random(SEED + 20)
    with (DATA / "practice4_samples.txt").open("w", encoding="utf-8", newline="\n") as out:
        for category in QUOTAS:
            out.write(f"\n=== {category} ===\n")
            # Rotate through families before drawing more from any one family.
            strata = defaultdict(list)
            for (split, records) in zip(("train", "val"), splits):
                for cat, template, record, _ in records:
                    if cat == category:
                        family = template.rsplit(".", 1)[0] if category in {"scp", "wiki"} else template
                        strata[family].append((split, template, record))
            for group in strata.values():
                rng.shuffle(group)
            for i in range(60):
                group = list(strata.values())[i % len(strata)]
                split, template, record = group.pop()
                out.write(f"\n[{i + 1:02d}] {split} / {template}\n{codec.decode(record['ids'])}\n")
    (DATA / "practice4_stats.txt").write_text("\n".join(stats + details) + "\n", encoding="utf-8")


def main():
    rng = random.Random(SEED)
    forbidden, heldout_count = make_guard()
    codec = v3.ChatCodec(v3.Tokenizer.load(DATA / "tokenizer.json"))
    scp = load_scp(codec.tok, forbidden)
    scp_val = {title for title in scp if corpus_split(title)}
    real_names, pools, repeats = load_corpus(forbidden, rng, scp_val)
    names = Names(rng, real_names, forbidden)
    wiki = scoped_wiki_splits(rng, forbidden)
    print(f"Names: {len(real_names):,} from Wikipedia and {len(names.made_up):,} procedural", flush=True)
    print(f"Extractive pools: {[{key: len(rows) for key, rows in pool.items()} for pool in pools]}", flush=True)
    seen = set()
    splits, balance, rejected = [], [], []
    for split in range(2):
        scp_subset = {title: pair for title, pair in scp.items() if (title in scp_val) == bool(split)}
        records, positions, rejections = build_split(rng, codec, forbidden, names, pools[split],
                                                    repeats[split], wiki[split], scp_subset, seen, split)
        splits.append(records)
        balance.append(positions)
        rejected.append(rejections)
    del seen
    print("Auditing decoded chats and masks", flush=True)
    tracked, used_real, template_counts = audit(splits, codec, forbidden, names)
    stats = [
        "Practice v4",
        f"Seed: {SEED}",
        f"Distinct sampled names used: {len(tracked):,} ({used_real:,} corpus-derived, "
        f"{len(tracked) - used_real:,} procedural)",
        f"Most used sampled name across both splits: {tracked.most_common(1)[0]}",
        f"Leak audit: {heldout_count} literal held-out strings and banned patterns checked after decoding",
        "All records round-tripped through the training tokenizer and passed the length and mask audit.",
        "Conversation deduplication: train and validation are disjoint.",
        f"At 17,000 × 24 practice draws: {17000 * 24 / len(splits[0]):.2f} training-set equivalents",
    ]
    details = []
    for index, (split, records) in enumerate(zip(("train", "val"), splits)):
        counts, templates, wording, n_names, max_name = template_counts[index]
        longest = max(len(row[2]["ids"]) for row in records)
        tokens = sum(len(row[2]["ids"]) for row in records)
        learned = sum(sum(row[2]["mask"]) for row in records)
        key, amount = counts.most_common(1)[0]
        ranked = templates.most_common(1)[0][1]
        stats += ["", f"{split}: {len(records):,} chats, {tokens:,} tokens, "
                  f"{learned:,} masked-in tokens, maximum {longest} IDs",
                  f"  Largest template family (upper bound for an individual wording): {'.'.join(key)} "
                  f"{amount:,} ({amount / len(records):.3%})",
                  f"  Maximum tracked single-template share: {ranked:,} ({ranked / len(records):.3%})",
                  f"  Largest literal casual/short/rude/identity first-prompt wording share: "
                  f"{wording.most_common(1)[0][1] / len(records):.3%}",
                  f"  Sampled person/pet names: {n_names:,} distinct; maximum {max_name} "
                  f"({max_name / len(records):.3%}) in one split"]
        details.append(f"\n=== {split} template counts ===")
        for category in QUOTAS:
            labels = sorted((label, count) for (cat, label), count in counts.items() if cat == category)
            stats.append(f"  {category}: {sum(count for _, count in labels):,}")
            details.extend(f"  {category}.{label}: {count:,}" for label, count in labels)
        details.append(f"  Banned candidates discarded before encoding: {dict(rejected[index])}")
        for label in sorted({label for label, _ in balance[index]}):
            details.append(f"  {label} answer positions: "
                           f"{[count for (kind, _), count in sorted(balance[index].items()) if kind == label]}")
    write(splits, codec, stats, details)
    print("\n".join(stats), flush=True)


if __name__ == "__main__":
    main()

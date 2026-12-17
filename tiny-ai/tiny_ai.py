"""
TINY AI - a talking AI built from scratch in plain Python.

No libraries. No downloaded AI. No internet.
Everything it knows comes from knowledge.txt.

How to use (in a terminal, inside this folder):
    python tiny_ai.py train            learn from knowledge.txt, save the brain to brain.json
    python tiny_ai.py chat             talk to the trained AI
    python tiny_ai.py random           talk to an UNTRAINED AI (brain = random numbers)
    python tiny_ai.py ask "question"   ask one question and exit

It has the same 4 parts as a real AI like Claude or ChatGPT, just tiny:
    1. TOKENIZER   words -> ID numbers                     (the "vocab" list)
    2. EMBEDDINGS  each ID -> its own row of numbers       (table "E")
    3. LAYERS      math that turns those numbers into the
                   chance of every word being next         ("W1", "b1", "W2", "b2")
    4. TALK LOOP   pick the most likely word, add it, repeat
"""

import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_FILE = os.path.join(HERE, "knowledge.txt")
BRAIN_FILE = os.path.join(HERE, "brain.json")

# ---- settings (real AIs: same idea, numbers in the thousands or billions) ----
CONTEXT = 8            # how many previous words it looks at to guess the next one
EMB = 12               # how many numbers describe each word
HIDDEN = 64            # how many "neurons" in the middle layer
EPOCHS = 60            # how many times training reads the whole knowledge file
LEARNING_RATE = 0.05   # how big each little nudge is

PAD, UNK, END = "<pad>", "<unk>", "<end>"   # special words: empty, unknown word, stop talking


# =====================================================================
# 1. TOKENIZER: text <-> words <-> ID numbers
# =====================================================================

def split_words(text):
    text = text.lower()
    for mark in "?.,!":
        text = text.replace(mark, " " + mark + " ")
    return text.split()


def join_words(words):
    text = " ".join(words)
    for mark in "?.,!":
        text = text.replace(" " + mark, mark)
    return text


def load_knowledge():
    """Read knowledge.txt -> list of (question words, answer words)."""
    pairs = []
    with open(KNOWLEDGE_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "?" not in line:
                continue
            question, answer_text = line.split("?", 1)
            pairs.append((split_words(question + "?"), split_words(answer_text) + [END]))
    return pairs


def build_vocab(pairs):
    """The dictionary: every different word gets a fixed ID (its position in this list)."""
    words = set()
    for question, answer_words in pairs:
        words.update(question)
        words.update(answer_words)
    words.discard(END)
    return [PAD, UNK, END] + sorted(words)


# =====================================================================
# 2 + 3. THE BRAIN: nothing but lists of numbers
# =====================================================================

def new_random_brain(vocab):
    """A brand new brain. Every number is random, so it knows NOTHING yet."""
    size_in = CONTEXT * EMB

    def random_numbers(count, scale):
        return [random.uniform(-scale, scale) for _ in range(count)]

    return {
        "context": CONTEXT,
        "vocab": vocab,
        "E":  [random_numbers(EMB, 0.5) for _ in vocab],          # one row of numbers per word
        "W1": [random_numbers(size_in, 1 / math.sqrt(size_in)) for _ in range(HIDDEN)],
        "b1": [0.0] * HIDDEN,
        "W2": [random_numbers(HIDDEN, 1 / math.sqrt(HIDDEN)) for _ in vocab],
        "b2": [0.0] * len(vocab),
    }


def count_numbers(brain):
    total = 0
    for key in ("E", "W1", "W2"):
        total += sum(len(row) for row in brain[key])
    return total + len(brain["b1"]) + len(brain["b2"])


def think(brain, context_ids):
    """The math. In: IDs of the last few words. Out: the chance of EVERY word being next."""
    # look up each word's row in the embedding table and glue them together
    x = []
    for word_id in context_ids:
        x += brain["E"][word_id]

    # middle layer: each neuron = multiply-and-add over all the input numbers, then squash
    h = [math.tanh(b + sum(w * xi for w, xi in zip(row, x)))
         for row, b in zip(brain["W1"], brain["b1"])]

    # last layer: one score per word in the vocab
    scores = [b + sum(w * hi for w, hi in zip(row, h))
              for row, b in zip(brain["W2"], brain["b2"])]

    # turn scores into chances that add up to 100%  (this is called "softmax")
    top = max(scores)
    exps = [math.exp(s - top) for s in scores]
    total = sum(exps)
    chances = [e / total for e in exps]
    return x, h, chances


def learn(brain, context_ids, target_id, lr):
    """One training step: guess the next word, see how wrong it was, nudge every number a tiny bit."""
    x, h, chances = think(brain, context_ids)
    error = -math.log(chances[target_id] + 1e-12)   # 0 = perfect guess, big = very wrong

    # what we wanted: 100% on the right word, 0% on all the others
    d_scores = chances[:]
    d_scores[target_id] -= 1.0

    # nudge the last layer, and work out how each middle neuron should have been different
    d_h = [0.0] * len(h)
    W2, b2 = brain["W2"], brain["b2"]
    for v, g in enumerate(d_scores):
        row = W2[v]
        d_h = [dh + w * g for dh, w in zip(d_h, row)]
        step = lr * g
        W2[v] = [w - step * hi for w, hi in zip(row, h)]
        b2[v] -= step

    # back through the squash (tanh)
    d_pre = [dh * (1 - hi * hi) for dh, hi in zip(d_h, h)]

    # nudge the middle layer, and work out how the word rows should have been different
    d_x = [0.0] * len(x)
    W1, b1 = brain["W1"], brain["b1"]
    for j, g in enumerate(d_pre):
        row = W1[j]
        d_x = [dx + w * g for dx, w in zip(d_x, row)]
        step = lr * g
        W1[j] = [w - step * xi for w, xi in zip(row, x)]
        b1[j] -= step

    # nudge the rows of the words that were in the context
    E = brain["E"]
    for c, word_id in enumerate(context_ids):
        part = d_x[c * EMB:(c + 1) * EMB]
        E[word_id] = [e - lr * d for e, d in zip(E[word_id], part)]

    return error


# =====================================================================
# 4. TALK LOOP: guess a word, add it, repeat
# =====================================================================

def answer(brain, question, show_thinking=False):
    vocab = brain["vocab"]
    context = brain["context"]
    index = {w: i for i, w in enumerate(vocab)}

    words = split_words(question)
    if not words or words[-1] != "?":
        words.append("?")
    unknown = [w for w in words if w not in index]

    seq = [index[PAD]] * context + [index.get(w, index[UNK]) for w in words]
    out = []
    sure = 1.0     # how sure it was about its LEAST sure word (1.0 = 100%)
    for _ in range(40):                                   # never say more than 40 words
        _, _, chances = think(brain, seq[-context:])
        best = max(range(len(chances)), key=chances.__getitem__)
        sure = min(sure, chances[best])
        if show_thinking:
            top3 = sorted(range(len(chances)), key=chances.__getitem__, reverse=True)[:3]
            print("      guesses: " + ",  ".join(f"{vocab[i]} {chances[i] * 100:.0f}%" for i in top3))
        if vocab[best] == END:
            break
        out.append(vocab[best])
        seq.append(best)
    return join_words(out), unknown, sure


# =====================================================================
# TRAINING
# =====================================================================

def make_examples(pairs, vocab):
    """Turn every answer into 'next word' quizzes: (last few words) -> (word that comes next)."""
    index = {w: i for i, w in enumerate(vocab)}
    examples = []
    for question, answer_words in pairs:
        seq = [index[PAD]] * CONTEXT + [index[w] for w in question]
        for w in answer_words:
            examples.append((seq[-CONTEXT:], index[w]))
            seq = seq + [index[w]]
    return examples


def train():
    random.seed(1)
    pairs = load_knowledge()
    vocab = build_vocab(pairs)
    examples = make_examples(pairs, vocab)
    brain = new_random_brain(vocab)
    test_question = join_words(pairs[0][0])

    print(f"knowledge.txt: {len(pairs)} questions, {len(vocab)} different words, "
          f"{len(examples)} next-word quizzes")
    print(f"brain: {count_numbers(brain)} numbers, all RANDOM right now\n")
    print(f"test question: {test_question}")
    print(f"before training -> {answer(brain, test_question)[0]}\n")

    for epoch in range(1, EPOCHS + 1):
        random.shuffle(examples)
        total_error = sum(learn(brain, ctx, target, LEARNING_RATE) for ctx, target in examples)
        if epoch in (1, 2, 3, 5) or epoch % 10 == 0:
            print(f"round {epoch:3d}   error {total_error / len(examples):6.3f}   "
                  f"-> {answer(brain, test_question)[0]}")

    save_brain(brain)
    print(f"\nsaved the trained numbers to brain.json. Now run:  python tiny_ai.py chat")


def save_brain(brain):
    for key in ("E", "W1", "W2"):
        brain[key] = [[round(n, 5) for n in row] for row in brain[key]]
    for key in ("b1", "b2"):
        brain[key] = [round(n, 5) for n in brain[key]]
    with open(BRAIN_FILE, "w", encoding="utf-8") as f:
        json.dump(brain, f)


# =====================================================================
# LIVE LEARNING: learn new things while chatting (the brain is NOT frozen)
# =====================================================================

def grow_brain(brain, pairs):
    """New words get added to the END of the vocab (old IDs never change),
    and each new word gets a fresh random row: it knows nothing about it yet."""
    vocab = brain["vocab"]
    known = set(vocab)
    for question, answer_words in pairs:
        for w in question + answer_words:
            if w not in known:
                known.add(w)
                vocab.append(w)
                brain["E"].append([random.uniform(-0.5, 0.5) for _ in range(EMB)])
                scale = 1 / math.sqrt(HIDDEN)
                brain["W2"].append([random.uniform(-scale, scale) for _ in range(HIDDEN)])
                brain["b2"].append(0.0)


def teach(brain, question, answer_text):
    """Save the new fact, then train on it (mixed with all the old facts so it doesn't forget them)."""
    q_words = [w for w in split_words(question) if w != "?"] + ["?"]
    a_words = split_words(answer_text)
    if not a_words:
        return

    # 1. write it into the knowledge file, so it's kept forever
    #    (if that exact question was already there, the new answer replaces the old one)
    with open(KNOWLEDGE_FILE, encoding="utf-8") as f:
        lines = f.read().splitlines()
    kept = [line for line in lines
            if line.strip().startswith("#") or "?" not in line
            or split_words(line.split("?", 1)[0] + "?") != q_words]
    kept.append(join_words(q_words) + " " + join_words(a_words))
    with open(KNOWLEDGE_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(kept) + "\n")

    # 2. make room in the brain for any new words
    pairs = load_knowledge()
    grow_brain(brain, pairs)
    vocab = brain["vocab"]
    old_examples = make_examples(pairs, vocab)
    new_examples = make_examples([(q_words, a_words + [END])], vocab)

    # 3. practice until it gets the new answer right AND is sure about it
    #    (old facts are mixed in, called "replay", so it doesn't forget them)
    target = join_words(a_words)
    q_text = join_words(q_words)
    print("   learning", end="", flush=True)
    for round_no in range(1, 41):
        batch = old_examples + new_examples * 3
        random.shuffle(batch)
        for ctx, t in batch:
            learn(brain, ctx, t, LEARNING_RATE)
        print(".", end="", flush=True)
        text, _, sure = answer(brain, q_text)
        if round_no >= 3 and text == target and sure >= SURE_ENOUGH:
            break
    save_brain(brain)

    # 4. check: does it still remember everything else?
    remembered = sum(answer(brain, join_words(q))[0] == join_words(a[:-1]) for q, a in pairs)
    text, _, sure = answer(brain, q_text)
    learned = text == target and sure >= SURE_ENOUGH
    print(f" done!")
    print(f"   {'learned it' if learned else 'still a bit confused, teach me again later'}"
          f" | still remembers {remembered}/{len(pairs)} things | brain is now "
          f"{count_numbers(brain)} numbers\n")


# =====================================================================
# CHAT
# =====================================================================

def load_brain():
    if not os.path.exists(BRAIN_FILE):
        print("No brain yet. Train it first:  python tiny_ai.py train")
        sys.exit(1)
    with open(BRAIN_FILE, encoding="utf-8") as f:
        return json.load(f)


SURE_ENOUGH = 0.8   # if any word it picks had less than an 80% chance, it knows it's guessing
YES_WORDS = {"yes", "y", "ye", "yea", "yeah", "yep", "yup", "right", "correct", "true"}
WRONG_WORDS = {"no", "wrong", "nope", "thats wrong", "that's wrong", "/wrong", "/teach"}


def ask_user(prompt):
    try:
        return input(prompt).replace("﻿", "").strip()
    except (EOFError, KeyboardInterrupt):
        return ""


def chat(brain, can_learn=True):
    print("Tiny AI is ready. Ask a question.")
    if can_learn:
        print("If it doesn't know something, it will ask you and learn it on the spot.")
        print('If it answers wrong, type "no" to teach it the right answer.')
    print("Type /think to see its guesses for every word, /quit to leave.\n")
    show = False
    last_question = None
    while True:
        try:
            question = input("you: ").replace("﻿", "").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question == "/quit":
            break
        if question == "/think":
            show = not show
            print(f"   (showing guesses: {'on' if show else 'off'})\n")
            continue

        # you said its last answer was wrong -> teach it
        if can_learn and question.lower().strip(" .!") in WRONG_WORDS and last_question:
            correct = ask_user(f'   ok! what should I answer to "{last_question}"? ')
            if correct:
                teach(brain, last_question, correct)
            continue

        text, unknown, sure = answer(brain, question, show)
        last_question = question

        if can_learn and (unknown or sure < SURE_ENOUGH):
            # it KNOWS it doesn't know -> ask instead of making stuff up
            if unknown:
                print(f"tiny ai: I never learned: {', '.join(unknown)}. I don't know this.")
            else:
                print(f"tiny ai: I'm not sure about this one (only {sure * 100:.0f}% sure).")
            print(f'         my best guess would be: "{text}"')
            correct = ask_user('         is that right? type "yes", or type the right answer (Enter = skip) ')
            if correct.lower().strip(" .!") in YES_WORDS:
                print("         nice, I'll remember my guess was right.")
                teach(brain, question, text)
            elif correct:
                teach(brain, question, correct)
            else:
                print()
        else:
            print(f"tiny ai: {text}   ({sure * 100:.0f}% sure)\n")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "chat"
    if mode == "train":
        train()
    elif mode == "random":
        print("This brain is 100% random numbers. It has learned nothing.\n")
        chat(new_random_brain(build_vocab(load_knowledge())), can_learn=False)
    elif mode == "ask" and len(sys.argv) > 2:
        text, unknown, sure = answer(load_brain(), " ".join(sys.argv[2:]))
        if unknown:
            print(f"   (never seen these words: {', '.join(unknown)})")
        print(f"tiny ai: {text}   ({sure * 100:.0f}% sure)")
    else:
        chat(load_brain())

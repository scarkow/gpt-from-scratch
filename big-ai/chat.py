"""
chat.py - talk to your AI. It writes its own answers, different every time,
and it LEARNS from you while you chat.

    python chat.py
    python chat.py --v2
    python chat.py --v3
    python chat.py --v4
    python chat.py --v5

Commands while chatting:
    no                 its last answer was wrong -> tell it the idea, it learns it
    /teach <idea>      teach it something any time, e.g.  /teach the ps4 is a console made by sony
    /pick              pick mode on/off: it writes 3 answers, you choose the best, it learns from your choice
    /temp 0.65         creativity: 0 = always its best guess, 0.3 = safe, 1.2 = wild
    /norepeat 5        it can't repeat the same 5 pieces twice in one answer (/norepeat off to allow)
    /lookup            look facts up in Wikipedia/SCP before answering: on/off
    /calc              calculator on/off: "12 + 25" gets computed by code and shown to it as a Fact
    /think             show how sure it is
    /reset             forget this conversation (keeps everything it learned)
    /quit              leave
"""

import json
import os
import random
import re
import sys

import torch

from bpe import Tokenizer
from model import GPT, generate

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
BRAIN_FILE = os.path.join(HERE, "brain.pt")             # what training made
LIVE_FILE = os.path.join(HERE, "brain_live.pt")         # same brain + everything it learned from you
MEMORY_FILE = os.path.join(HERE, "memory.json")         # the ideas you taught it, in words
DEVICE = "cuda" if torch.cuda.is_available() and not os.environ.get("AI_CPU") else "cpu"

NOT_SURE = 0.35          # below this average sureness, it admits it's guessing
REPEAT_PENALTY = 1.3     # >1 = less "the the the" repeating
NO_REPEAT = 5            # can't write the same 5 pieces twice in one answer (0 = off)
TEMPERATURE = 0.65       # default creativity
HISTORY_TURNS = 2        # how many earlier back-and-forths it rereads (fewer = less old stuff leaking in)
LESSON_STEPS = 10        # practice rounds when you teach it something (was 30: it copied lessons word for word)
NO_WORDS = {"no", "nope", "wrong", "thats wrong", "that's wrong", "not true", "false"}
SMALL_WORDS = set("a an the is are was were be to of in on at for and or what who whats what's how "
                  "why when where which do does did can could you u i me my your it this that".split())


MATH = re.compile(r"(-?\d+(?:\.\d+)?)\s*(\+|-|\*|x|×|/|÷|plus|minus|times|multiplied by|divided by)\s*(-?\d+(?:\.\d+)?)", re.I)
OPS = {"+": "+", "plus": "+", "-": "-", "minus": "-", "*": "*", "x": "*", "×": "*", "times": "*",
       "multiplied by": "*", "/": "/", "÷": "/", "divided by": "/"}


def calculator(message):
    """A tiny calculator (plain code, not AI): '12 + 25' -> 'Fact: 12 + 25 = 37'. The AI then reads the
    answer from the Fact line, the same way it reads looked-up facts. Returns "" if there's no sum."""
    m = MATH.search(message)
    if not m:
        return ""
    a, op, b = float(m.group(1)), OPS[m.group(2).lower()], float(m.group(3))
    if op == "/" and b == 0:
        return ""
    r = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else 0}[op]
    show = lambda n: str(int(n)) if float(n).is_integer() else f"{n:.4g}"
    return f"{show(a)} {op} {show(b)} = {show(r)}"


def words_of(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in SMALL_WORDS}


class Brain:
    def __init__(self, use_file=None, *, v2=False, version=None):
        version = version or ("v2" if v2 else None)      # None = the original brain.pt
        self.tok = Tokenizer.load(os.path.join(DATA, "tokenizer.json"))
        if version:
            self.live_file = os.path.join(HERE, f"brain_{version}_live.pt")
            self.memory_file = os.path.join(HERE, f"memory_{version}.json")
            base = os.path.join(HERE, f"brain_{version}.pt")
        else:
            self.live_file, self.memory_file, base = LIVE_FILE, MEMORY_FILE, BRAIN_FILE
        path = use_file or (self.live_file if os.path.exists(self.live_file) else base)
        if not os.path.exists(path):
            if version:
                sys.exit(f"brain_{version}.pt doesn't exist yet (still training?).")
            sys.exit("No trained brain yet. Run:  python train.py pretrain   then   python train.py chat")
        ck = torch.load(path, map_location=DEVICE)
        finished_stage = {"v2": "chat2", "v3": "chat3", "v4": "chat4", "v5": "chat5"}.get(version)
        if finished_stage and path == base and (ck.get("stage") != finished_stage
                                                 or ck.get("step") != ck.get("total_steps")):
            sys.exit(f"brain_{version}.pt is still training. Check its log for EXIT 0.")
        self.model = GPT(ck["config"]).to(DEVICE)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.user, self.bot, self.end = (self.tok.special_ids[s] for s in ("<|user|>", "<|bot|>", "<|end|>"))
        self.memory = json.load(open(self.memory_file, encoding="utf-8")) if os.path.exists(self.memory_file) else []
        self.history = []               # this conversation: a list of turns (piece IDs), only the last few are reread
        self.temperature = TEMPERATURE
        self.no_repeat = NO_REPEAT
        self.use_lookup = True
        self.use_calculator = True
        self.last_fact = ""             # what it looked up / remembered for the last answer (shown with /think)
        self._replay = None
        self._lookup = None

    # ---------- answering ----------
    def relevant_memories(self, text):
        """Pick taught ideas that share words with what you said (best 2, needs a real overlap)."""
        mine = words_of(text)
        scored = [(len(mine & words_of(m["question"] + " " + m["idea"])), m) for m in self.memory]
        need = 1 if len(mine) <= 2 else 2
        return [m for score, m in sorted(scored, key=lambda s: -s[0]) if score >= need][:2]

    def looked_up(self, message):
        """Find a matching Wikipedia/SCP paragraph for a fact question ("" if none / lookup off)."""
        if not self.use_lookup or message.lower().startswith("fact:"):
            return ""
        if self._lookup is None:
            try:
                import lookup
                self._lookup = lookup
            except Exception:
                self._lookup = False
        if not self._lookup:
            return ""
        try:
            return self._lookup.find(message) if self._lookup.needs_lookup(message) else ""
        except Exception:
            return ""

    def build_prompt(self, message):
        # Facts go INSIDE your message as "Fact: ...", the format it reads facts in (v3 practiced this).
        facts = [m["idea"].strip() for m in self.relevant_memories(message)]
        sums = calculator(message) if self.use_calculator else ""
        found = "" if sums else self.looked_up(message)
        for extra in (sums, found):
            if extra:
                facts.append(extra)
        self.last_fact = " ".join(facts)
        shown = f"Fact: {self.last_fact}\n{message}" if facts else message
        ids = [i for turn in self.history[-HISTORY_TURNS:] for i in turn]
        ids += [self.user] + self.tok.encode(shown) + [self.bot]
        room = self.model.cfg["block_size"] - 150      # keep space for the answer
        return ids[-room:]

    def draft(self, message):
        """Write one answer without adding it to the conversation yet."""
        prompt = self.build_prompt(message)
        new, sure = generate(self.model, prompt, max_new=150, temperature=self.temperature,
                             top_k=40, stop_ids={self.end, self.user}, repeat_penalty=REPEAT_PENALTY,
                             no_repeat=self.no_repeat)
        return new, sure

    def remember_turn(self, message, new):
        self.history.append([self.user] + self.tok.encode(message) + [self.bot] + list(new) + [self.end])
        self.history = self.history[-HISTORY_TURNS:]

    def reply(self, message):
        new, sure = self.draft(message)
        self.remember_turn(message, new)
        return self.tok.decode(new).strip(), sure

    # ---------- learning live ----------
    def replay_examples(self):
        if self._replay is None:
            path = os.path.join(DATA, "chat_val.json")
            self._replay = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else []
        return self._replay

    def learn(self, question, idea, report=print):
        """You taught it an idea: save it in memory, then practice it."""
        self.memory = [m for m in self.memory if m["question"].lower() != question.lower()]
        self.memory.append({"question": question, "idea": idea})
        with open(self.memory_file, "w", encoding="utf-8") as f:
            json.dump(self.memory, f, indent=1)

        topic = " ".join(w for w in re.findall(r"[A-Za-z0-9']+", question) if w.lower() not in SMALL_WORDS)
        lessons = []
        for q in {question, f"tell me about {topic}", f"what do you know about {topic}"}:
            a = [self.user] + self.tok.encode(q) + [self.bot]
            b = self.tok.encode(idea) + [self.end]
            lessons.append((a + b, [0] * len(a) + [1] * len(b)))
        plain = self.tok.encode(idea + "\n")
        lessons.append((plain, [1] * len(plain)))
        self.practice(lessons, steps=LESSON_STEPS, report=report)

    def learn_choice(self, message, chosen_ids, report=print):
        """You picked the best of its answers: practice giving answers like that one (like RLHF)."""
        a = [self.user] + self.tok.encode(message) + [self.bot]
        b = list(chosen_ids) + [self.end]
        self.practice([(a + b, [0] * len(a) + [1] * len(b))], steps=12, report=report)

    def practice(self, lessons, steps, report=print):
        """A few seconds of training on the lessons, mixed with old chats so it doesn't forget."""
        block = self.model.cfg["block_size"]
        opt = torch.optim.AdamW(self.model.parameters(), lr=3e-5, weight_decay=0.0)
        self.model.train()
        report("   learning", end="", flush=True)
        for step in range(steps):
            batch = [random.choice(lessons) for _ in range(6)]
            old = random.sample(self.replay_examples(), min(10, len(self.replay_examples())))
            batch += [(e["ids"], e["mask"]) for e in old]
            xs, ys = [], []
            for ids, mask in batch:
                ids, mask = ids[:block + 1], mask[:block + 1]
                x = ids[:-1]
                y = [t if m else -1 for t, m in zip(ids[1:], mask[1:])]
                pad = block - len(x)
                xs.append(x + [self.end] * pad)
                ys.append(y + [-1] * pad)
            _, loss = self.model(torch.tensor(xs, device=DEVICE), torch.tensor(ys, device=DEVICE))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            if step % 5 == 4:
                report(".", end="", flush=True)
        self.model.eval()
        torch.save({"config": self.model.cfg, "model": self.model.state_dict(), "stage": "live"}, self.live_file)
        report(f" learned it! (saved to {os.path.basename(self.live_file)})\n")


def main():
    use_file = None
    if "--stage1" in sys.argv:          # talk to the half-trained brain (before chat training)
        use_file = os.path.join(HERE, "brain_stage1.pt")
    version = next((v for v in ("v5", "v4", "v3", "v2") if f"--{v}" in sys.argv), None)
    if version and use_file:
        sys.exit("Choose either --v2/--v3 or --stage1.")
    brain = Brain(use_file, version=version)
    print(f"AI ready ({brain.model.count_numbers() / 1e6:.0f} million numbers, "
          f"{len(brain.memory)} things you taught it).")
    print('Talk normally. If it\'s wrong, type "no" and tell it the idea.')
    print("Commands: /pick (choose the best of 3 answers), /teach, /temp, /norepeat, /lookup, /calc, /think, /reset, /quit")
    print(f"   (creativity {brain.temperature}, no-repeat {brain.no_repeat or 'off'}, "
          f"lookup {'on' if brain.use_lookup else 'off'})\n")

    show_sure = False
    pick_mode = False
    last_message = None
    while True:
        try:
            message = input("you: ").replace("﻿", "").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not message:
            continue
        low = message.lower().strip(" .!")
        if low == "/quit":
            break
        if low == "/think":
            show_sure = not show_sure
            print(f"   (showing sureness: {'on' if show_sure else 'off'})\n")
            continue
        if low == "/pick":
            pick_mode = not pick_mode
            print(f"   (pick mode: {'on - I will write 3 answers, you choose the best' if pick_mode else 'off'})\n")
            continue
        if low == "/reset":
            brain.history = []
            print("   (conversation forgotten, learned stuff kept)\n")
            continue
        if low.startswith("/temp"):
            try:
                brain.temperature = float(message.split()[1])
            except (IndexError, ValueError):
                pass
            print(f"   (creativity = {brain.temperature})\n")
            continue
        if low.startswith("/norepeat"):
            arg = (message.split() + [""])[1].lower()
            brain.no_repeat = 0 if arg in ("off", "0") else int(arg) if arg.isdigit() else (0 if brain.no_repeat else NO_REPEAT)
            print(f"   (no-repeat = {brain.no_repeat or 'off'})\n")
            continue
        if low == "/calc":
            brain.use_calculator = not brain.use_calculator
            print(f"   (calculator: {'on' if brain.use_calculator else 'off'})\n")
            continue
        if low == "/lookup":
            brain.use_lookup = not brain.use_lookup
            print(f"   (lookup: {'on' if brain.use_lookup else 'off'})\n")
            continue
        if low.startswith("/teach "):
            idea = message[7:].strip()
            brain.learn(idea, idea)
            continue
        if low in NO_WORDS and last_message:
            idea = input("   ok, what's right? (just the idea, I'll say it my own way): ").strip()
            if idea:
                brain.learn(last_message, idea)
            continue

        last_message = message
        if pick_mode:
            drafts = [brain.draft(message) for _ in range(3)]
            for i, (new, s) in enumerate(drafts, 1):
                print(f"ai {i}: {brain.tok.decode(new).strip()}")
                if show_sure:
                    print(f"      (sureness: {s * 100:.0f}%)")
            choice = input("   which is best? 1, 2 or 3 (Enter = none of them): ").strip()
            if choice in ("1", "2", "3"):
                chosen = drafts[int(choice) - 1][0]
                brain.remember_turn(message, chosen)
                brain.learn_choice(message, chosen)
            else:
                print('   ok, none. (type "no" to teach it the right idea)\n')
            continue

        text, sure = brain.reply(message)
        if show_sure and brain.last_fact:
            print(f"   (fact it was given: {brain.last_fact[:150]})")
        print(f"ai: {text}")
        if show_sure:
            print(f"   (sureness: {sure * 100:.0f}%)")
        if sure < NOT_SURE:
            print('   (not sure about this one. if it\'s wrong, type "no" and tell me what it is)')
        print()


if __name__ == "__main__":
    main()

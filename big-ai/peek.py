"""
peek.py - talk to the brain WHILE it is still training.

    python peek.py

It runs on your CPU (so it doesn't slow down training on the GPU) and loads
the newest saved brain every time training saves one (every 1000 steps).
It hasn't learned to chat yet (that's stage 2), so type the START of a
sentence and it will continue it. Ask the same thing again later and see it improve.
"""

import os
import sys
import time

import torch

from bpe import Tokenizer
from model import GPT, generate

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE1_FILE = os.path.join(HERE, "brain_stage1.pt")
STAGE1B_FILE = os.path.join(HERE, "brain_stage1b.pt")
BRAIN_FILE = os.path.join(HERE, "brain.pt")

torch.set_num_threads(4)   # leave CPU room for the training and your PC


class LatestBrain:
    def __init__(self):
        self.tok = Tokenizer.load(os.path.join(HERE, "data", "tokenizer.json"))
        self.model, self.loaded_time, self.info = None, None, ""

    def refresh(self):
        found = [p for p in (BRAIN_FILE, STAGE1B_FILE, STAGE1_FILE) if os.path.exists(p)]
        if not found:
            return False
        path = max(found, key=os.path.getmtime)        # the newest brain (2026 update while it trains)
        mtime = os.path.getmtime(path)
        if mtime == self.loaded_time:
            return True
        if time.time() - mtime < 3:          # training is writing it right now, wait a moment
            time.sleep(3)
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            return self.model is not None    # half-written file: keep using the old brain
        model = GPT(ck["config"])
        model.load_state_dict(ck["model"])
        model.eval()
        self.model, self.loaded_time = model, mtime
        stage = {"chat": "stage 2 (chat)", "refresh": "stage 1b (2026 Wikipedia)"}.get(ck.get("stage"), "stage 1 (English)")
        self.info = f"{stage}, step {ck['step']}"
        print(f"   [loaded newest brain: {self.info}]")
        return True


def ask_once(text):
    """python peek.py --ask "some text"  -> one question, 3 answers, saved to history."""
    brain = LatestBrain()
    if not brain.refresh():
        print("no saved brain yet")
        return
    end_id = brain.tok.special_ids["<|end|>"]
    lines = []
    for i in range(3):
        new, _ = generate(brain.model, brain.tok.encode(text), max_new=40, temperature=0.8, stop_ids={end_id})
        lines.append(f"   {i + 1}) {text}{brain.tok.decode(new)}".replace("\n", " "))
        print(lines[-1])
    save_to_history(brain.info, text, lines)


def live():
    """python peek.py --live  -> shows questions Claude sends (through live_inbox.txt), typed out live."""
    inbox = os.path.join(HERE, "live_inbox.txt")
    open(inbox, "w", encoding="utf-8").close()
    brain = LatestBrain()
    print("LIVE: Claude is talking to your AI. Watch!\n")
    seen = 0
    while True:
        with open(inbox, encoding="utf-8") as f:
            questions = [q.strip() for q in f.read().splitlines() if q.strip()]
        for text in questions[seen:]:
            seen += 1
            if text == "/quit":
                print("\nLIVE session over.")
                return
            print("claude: ", end="", flush=True)
            for ch in text:                                  # type it out like a person
                print(ch, end="", flush=True)
                time.sleep(0.04)
            print()
            if not brain.refresh():
                print("   no saved brain yet\n")
                continue
            end_id = brain.tok.special_ids["<|end|>"]
            lines = []
            for i in range(3):
                new, _ = generate(brain.model, brain.tok.encode(text), max_new=40, temperature=0.8, stop_ids={end_id})
                lines.append(f"   {i + 1}) {text}{brain.tok.decode(new)}".replace("\n", " "))
                print(lines[-1], flush=True)
            print(flush=True)
            save_to_history(brain.info, text, lines)
        time.sleep(0.5)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--ask":
        ask_once(" ".join(sys.argv[2:]))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "--live":
        live()
        return
    brain = LatestBrain()
    print("PEEK: talk to the brain while it trains. Type the start of a sentence.")
    print("It shows 3 different continuations. /quit to leave.\n")
    while True:
        try:
            text = input("start: ").replace("﻿", "").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text == "/quit":
            break
        if not text:
            continue
        if not brain.refresh():
            print("   no saved brain yet, training saves the first one at step 1000 (~10 min after start)\n")
            continue
        end_id = brain.tok.special_ids["<|end|>"]
        lines = []
        for i in range(3):
            new, _ = generate(brain.model, brain.tok.encode(text), max_new=40,
                              temperature=0.8, stop_ids={end_id})
            lines.append(f"   {i + 1}) {text}{brain.tok.decode(new)}".replace("\n", " "))
            print(lines[-1])
        print()
        save_to_history(brain.info, text, lines)


HISTORY_FILE = os.path.join(HERE, "peek_history.txt")


def save_to_history(info, text, lines):
    """Write every question + answers into peek_history.txt, grouped by brain step."""
    header = f"======================== {info.split(', ')[-1]} ========================"
    if info.startswith("stage 2"):
        header = header.replace("step", "chat step")
    old = open(HISTORY_FILE, encoding="utf-8").read() if os.path.exists(HISTORY_FILE) else ""
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        if header not in old:
            f.write(f"\n{header}\n\n")
        f.write(f"start: {text}\n" + "\n".join(lines) + "\n\n")


if __name__ == "__main__":
    main()

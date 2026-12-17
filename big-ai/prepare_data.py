"""
prepare_data.py - turn the downloaded human text into word-piece numbers for training.

    python prepare_data.py

1. reads Simple English Wikipedia (paragraphs written by people)
2. reads OpenAssistant (chats written by ~13,000 human volunteers), English only
3. LEARNS the word pieces (tokenizer) from that text
4. turns all the text into piece IDs and saves them
"""

import array
import json
import os
import random
import time
from collections import defaultdict

import pyarrow.parquet as pq   # only used to open the downloaded .parquet files

from bpe import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
VOCAB_SIZE = 8192


def load_wikipedia():
    column = pq.read_table(os.path.join(DATA, "wiki", "simple_wikipedia.parquet"), columns=["text"]).column("text")
    parts = []
    for value in column:
        para = (value.as_py() or "").strip()
        if not para:
            continue
        is_title = len(para) < 80 and not para.endswith((".", "!", "?", ":", '"'))
        if is_title:
            parts.append("<|end|>" + para + "\n")     # a new article starts
        else:
            parts.append(para + "\n")
    return "".join(parts)


def load_conversations(filename):
    """Rebuild chats from the message trees. Returns list of (text before answer, answer)."""
    rows = pq.read_table(os.path.join(DATA, "oasst", filename),
                         columns=["message_id", "parent_id", "text", "role", "lang", "deleted", "rank"]).to_pylist()
    by_id = {r["message_id"]: r for r in rows if r["lang"] == "en" and not r["deleted"]}
    chats = []
    for r in by_id.values():
        if r["role"] != "assistant" or r["rank"] not in (0, 1, None):
            continue                                  # keep only the answers people rated best and 2nd best
        chain, cur = [], r
        while cur is not None:
            chain.append(cur)
            cur = by_id.get(cur["parent_id"]) if cur["parent_id"] else None
        if chain[-1]["parent_id"]:                    # broken chain (missing message)
            continue
        chain.reverse()
        before = ""
        for m in chain[:-1]:
            tag = "<|user|>" if m["role"] == "prompter" else "<|bot|>"
            before += tag + m["text"].strip() + ("<|end|>" if tag == "<|bot|>" else "")
        chats.append((before + "<|bot|>", r["text"].strip() + "<|end|>"))
    return chats


def encode_chats(tok, chats):
    """Each chat -> piece IDs + a mask saying which pieces are the answer (1) vs the question (0)."""
    out = []
    for before, answer in chats:
        a = tok.encode(before)
        b = tok.encode(answer)
        out.append({"ids": a + b, "mask": [0] * len(a) + [1] * len(b)})
    return out


def main():
    t0 = time.time()
    print("1. reading Wikipedia...")
    wiki = load_wikipedia()
    print(f"   {len(wiki) / 1e6:.0f} million characters")

    print("2. reading OpenAssistant conversations (English)...")
    chats_train = load_conversations("train.parquet")
    chats_val = load_conversations("validation.parquet")
    print(f"   {len(chats_train):,} training chats, {len(chats_val):,} test chats")
    chat_text = "".join(before + answer for before, answer in chats_train)

    print("3. learning word pieces...")
    random.seed(0)
    sample = wiki[:25_000_000] + chat_text[:15_000_000]
    tok = Tokenizer.train(sample, VOCAB_SIZE)
    tok.save(os.path.join(DATA, "tokenizer.json"))
    print(f"   {tok.vocab_size} pieces. Example: 'yoooooo whats up' ->",
          [tok.piece_text(i) for i in tok.encode("yoooooo whats up")])

    print("4. turning all text into piece IDs (takes a few minutes)...")
    arr = array.array("h")                          # 2 bytes per piece
    for text in (wiki, chat_text):
        start = 0
        while start < len(text):
            end = text.find("\n", start + 2_000_000)  # cut at a line break, never mid-word
            end = len(text) if end == -1 else end + 1
            arr.extend(tok.encode(text[start:end]))
            start = end
            print(f"   {len(arr) / 1e6:.1f} million pieces so far", flush=True)
    with open(os.path.join(DATA, "pretrain.bin"), "wb") as f:
        arr.tofile(f)
    print(f"   {len(arr) / 1e6:.1f} million pieces saved to data/pretrain.bin")

    with open(os.path.join(DATA, "chat_train.json"), "w", encoding="utf-8") as f:
        json.dump(encode_chats(tok, chats_train), f)
    with open(os.path.join(DATA, "chat_val.json"), "w", encoding="utf-8") as f:
        json.dump(encode_chats(tok, chats_val), f)
    print(f"done in {(time.time() - t0) / 60:.1f} minutes")


if __name__ == "__main__":
    main()

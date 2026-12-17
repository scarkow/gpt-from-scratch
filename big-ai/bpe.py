"""
bpe.py - our own WORD-PIECE tokenizer (called "BPE": byte pair encoding).

Real AIs like Claude and ChatGPT don't see whole words, they see PIECES.
This file LEARNS which pieces are common by reading text:
    start: every letter is its own piece          y o o o o o
    then:  glue together the pair seen most often  yo o o o o
    again: and again, thousands of times           yo oo oo
So "yooooo" and "yo" end up sharing pieces, and any new word can still be
written with smaller pieces. Nothing is ever "unknown" anymore.

No libraries. Only Python's built-in "re" (text splitting) and "heapq" (fast max-finding).
"""

import heapq
import json
import re
from collections import Counter

# special tokens: they mark who is talking
SPECIALS = ["<|end|>", "<|user|>", "<|bot|>", "<|fact|>"]

# split text into rough chunks first (words with their leading space, numbers, symbols)
SPLIT = re.compile(r"'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")


class Tokenizer:
    def __init__(self, merges=None):
        self.merges = merges or []                     # list of (piece_a, piece_b), in learned order
        self.rank = {pair: i for i, pair in enumerate(self.merges)}
        # piece id -> bytes
        self.pieces = [bytes([b]) for b in range(256)]
        for a, b in self.merges:
            self.pieces.append(self.pieces[a] + self.pieces[b])
        self.special_ids = {s: len(self.pieces) + i for i, s in enumerate(SPECIALS)}
        self.vocab_size = len(self.pieces) + len(SPECIALS)
        self.cache = {}
        self._special_split = re.compile("(" + "|".join(re.escape(s) for s in SPECIALS) + ")")

    # ---------- learning the pieces ----------
    @staticmethod
    def train(text, vocab_size, report=print):
        word_counts = Counter(SPLIT.findall(text))
        words = [list(w.encode("utf-8")) for w in word_counts]
        freqs = list(word_counts.values())
        report(f"   {len(words):,} different chunks to learn pieces from")

        pair_counts = Counter()
        pair_words = {}
        for idx, (w, f) in enumerate(zip(words, freqs)):
            for pair in zip(w, w[1:]):
                pair_counts[pair] += f
                pair_words.setdefault(pair, set()).add(idx)

        heap = [(-c, pair) for pair, c in pair_counts.items()]
        heapq.heapify(heap)
        merges = []
        n_merges = vocab_size - 256 - len(SPECIALS)
        while len(merges) < n_merges and heap:
            neg, pair = heapq.heappop(heap)
            if pair_counts.get(pair, 0) != -neg:       # outdated entry, skip
                continue
            if -neg < 2:
                break
            new_id = 256 + len(merges)
            merges.append(pair)
            changed = Counter()
            for idx in pair_words.pop(pair, ()):
                w, f = words[idx], freqs[idx]
                for p in zip(w, w[1:]):                # remove this word's old pairs
                    pair_counts[p] -= f
                    changed[p] += 0
                out, i = [], 0
                while i < len(w):                      # glue the pair together
                    if i + 1 < len(w) and w[i] == pair[0] and w[i + 1] == pair[1]:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(w[i])
                        i += 1
                words[idx] = out
                for p in zip(out, out[1:]):            # add its new pairs
                    pair_counts[p] += f
                    pair_words.setdefault(p, set()).add(idx)
                    changed[p] += 0
            pair_counts.pop(pair, None)
            for p in changed:
                c = pair_counts.get(p, 0)
                if c > 0:
                    heapq.heappush(heap, (-c, p))
            if len(merges) % 1000 == 0:
                report(f"   learned {len(merges):,} pieces")
        return Tokenizer(merges)

    # ---------- using the pieces ----------
    def _encode_chunk(self, chunk):
        ids = self.cache.get(chunk)
        if ids is not None:
            return ids
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            best, best_rank = None, None
            for pair in zip(ids, ids[1:]):
                r = self.rank.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = pair, r
            if best is None:
                break
            new_id, out, i = 256 + best_rank, [], 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == best[0] and ids[i + 1] == best[1]:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        if len(self.cache) < 2_000_000:
            self.cache[chunk] = ids
        return ids

    def encode(self, text):
        out = []
        for part in self._special_split.split(text):
            if part in self.special_ids:
                out.append(self.special_ids[part])
            elif part:
                for chunk in SPLIT.findall(part):
                    out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids):
        n = len(self.pieces)
        data = b"".join(self.pieces[i] for i in ids if i < n)
        return data.decode("utf-8", errors="replace")

    def piece_text(self, i):
        if i < len(self.pieces):
            return self.pieces[i].decode("utf-8", errors="replace")
        return SPECIALS[i - len(self.pieces)]

    # ---------- save / load ----------
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": self.merges, "specials": SPECIALS}, f)

    @staticmethod
    def load(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return Tokenizer([tuple(m) for m in data["merges"]])

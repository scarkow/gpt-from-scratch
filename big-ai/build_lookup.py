"""
build_lookup.py - build data/lookup.db, a searchable index of paragraphs (SQLite FTS5).

    python build_lookup.py

Sources (2026 Simple Wikipedia wins over 2021 for the same title; SCP articles come from
data/pretrain_scp.bin token ids). Used at chat time by lookup.py.
"""
import array
import os
import re
import sqlite3
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
DB = os.path.join(DATA, "lookup.db")
MAX_PARAS = 15        # paragraphs kept per article
MIN_CHARS = 40
MAX_CHARS = 1500


def norm_key(title):
    return re.sub(r"\s+", " ", title.strip().lower())


def trim_para(p):
    p = re.sub(r"\s+", " ", p).strip()
    if len(p) <= MAX_CHARS:
        return p
    cut = p[:MAX_CHARS]
    i = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return cut[:i + 1] if i > 200 else cut


class Writer:
    def __init__(self):
        if os.path.exists(DB):
            os.remove(DB)
        self.db = sqlite3.connect(DB)
        self.db.executescript("""
            PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;
            CREATE VIRTUAL TABLE paras USING fts5(title, text, source UNINDEXED, pos UNINDEXED,
                                                  tokenize='porter unicode61');
            CREATE TABLE titles(key TEXT, title TEXT, source TEXT, first INTEGER, n INTEGER, plain INTEGER);
        """)
        self.next_id = 1
        self.seen = set()          # normalized titles already stored
        self.counts = {}

    def add(self, title, paragraphs, source):
        key = norm_key(title)
        if not key or key in self.seen:
            return False
        paragraphs = [trim_para(p) for p in paragraphs]
        paragraphs = [p for p in paragraphs if len(p) >= MIN_CHARS][:MAX_PARAS]
        if not paragraphs:
            return False
        self.seen.add(key)
        first = self.next_id
        rows = [(first + i, title, p, source, i) for i, p in enumerate(paragraphs)]
        self.db.executemany("INSERT INTO paras(rowid,title,text,source,pos) VALUES(?,?,?,?,?)", rows)
        self.next_id += len(rows)
        plain = 0 if "(" in title else 1
        self.db.execute("INSERT INTO titles VALUES(?,?,?,?,?,?)", (key, title, source, first, len(rows), plain))
        stripped = norm_key(re.sub(r"\s*\(.*?\)\s*$", "", title))
        if stripped and stripped != key:
            self.db.execute("INSERT INTO titles VALUES(?,?,?,?,?,0)", (stripped, title, source, first, len(rows)))
        self.counts[source] = self.counts.get(source, 0) + 1
        return True


def add_wiki2026(w):
    from wiki2026 import clean, iter_articles, DUMP     # importing does not run its main()
    n = 0
    for title, raw in iter_articles(DUMP):
        body = clean(raw)
        if len(body) < 80:
            continue
        if w.add(title, body.split("\n"), "wiki2026"):
            n += 1
            if n % 20000 == 0:
                print(f"   wiki2026: {n:,} articles", flush=True)
    print(f"   wiki2026: {n:,} articles", flush=True)


def add_wiki2021(w):
    import pyarrow.parquet as pq
    col = pq.read_table(os.path.join(DATA, "wiki", "simple_wikipedia.parquet"), columns=["text"]).column("text")
    title, paras, n = None, [], 0

    def flush():
        nonlocal n
        if title and paras and w.add(title, paras, "wiki2021"):
            n += 1
            if n % 20000 == 0:
                print(f"   wiki2021: {n:,} new articles", flush=True)

    for v in col:
        para = (v.as_py() or "").strip()
        if not para:
            continue
        if len(para) < 80 and not para.endswith((".", "!", "?", ":", '"')):     # same rule as prepare_data
            flush()
            title, paras = para, []
        else:
            paras.append(para)
    flush()
    print(f"   wiki2021: {n:,} new articles (not in 2026)", flush=True)


def scp_paragraphs(body):
    lines = [l.strip() for l in body.split("\n") if l.strip()]
    title, lines = lines[0], lines[1:]
    # Put the "Description:" paragraph first - it is the real definition of the object.
    for i, l in enumerate(lines):
        if re.match(r"description\s*:", l, re.I) and len(l) > 60:
            lines = [re.sub(r"^description\s*:\s*", "", l, flags=re.I)] + lines[:i] + lines[i + 1:]
            break
    else:
        for i, l in enumerate(lines):
            if len(l) > 80 and not re.match(r"(item #|object class|special containment)", l, re.I):
                lines = [l] + lines[:i] + lines[i + 1:]
                break
    return title, lines


def add_scp(w):
    from bpe import Tokenizer
    tok = Tokenizer.load(os.path.join(DATA, "tokenizer.json"))
    end = tok.special_ids["<|end|>"]
    ids = array.array("h")
    with open(os.path.join(DATA, "pretrain_scp.bin"), "rb") as f:
        ids.frombytes(f.read())
    ids = ids.tolist()
    n, start = 0, 0
    for i, t in enumerate(ids):
        if t == end:
            chunk = ids[start:i]
            start = i + 1
            if not chunk:
                continue
            title, paras = scp_paragraphs(tok.decode(chunk))
            if w.add(title, paras, "scp"):
                n += 1
    print(f"   scp: {n:,} articles", flush=True)


def main():
    t0 = time.time()
    w = Writer()
    print("1. SCP articles"); add_scp(w)
    print("2. Simple Wikipedia, December 2026"); add_wiki2026(w)
    print("3. Simple Wikipedia 2021 (only titles missing from 2026)"); add_wiki2021(w)
    print("4. indexing titles...")
    w.db.execute("CREATE INDEX titles_key ON titles(key)")
    w.db.commit()
    w.db.execute("INSERT INTO paras(paras) VALUES('optimize')")
    w.db.commit()
    w.db.close()
    print(f"done: {w.next_id - 1:,} passages, {sum(w.counts.values()):,} articles {w.counts}, "
          f"{os.path.getsize(DB) / 1e6:.0f} MB, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

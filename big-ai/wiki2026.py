"""
wiki2026.py - turn the OFFICIAL Wikipedia download (December 2026) into clean text,
then into word-piece IDs with the SAME tokenizer the brain already uses.

    python wiki2026.py

Raw Wikipedia looks like this:   '''Paris''' is the [[capital city|capital]] of [[France]].{{cite web|...}}
After cleaning:                  Paris is the capital of France.

Output: data/pretrain_2026.bin   (used by:  python train.py refresh)
No extra libraries: bz2, xml and re all come with Python.
"""

import array
import bz2
import html
import os
import re
import time
import xml.etree.ElementTree as ET

from bpe import Tokenizer
from prepare_data import load_conversations

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
DUMP = os.path.join(DATA, "wiki2026", "simplewiki-20261202-pages-articles.xml.bz2")
OUT = os.path.join(DATA, "pretrain_2026.bin")

STOP_SECTIONS = {"see also", "references", "other websites", "related pages", "notes", "sources",
                 "further reading", "external links", "bibliography", "footnotes", "gallery"}

TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
TABLE = re.compile(r"\{\|[^{}]*?\|\}", re.S)
LINK = re.compile(r"\[\[([^\[\]|]*)(?:\|([^\[\]]*))?\]\]")
EXT_LINK = re.compile(r"\[https?://[^\s\]]+(?: ([^\]]*))?\]")
REF = re.compile(r"<ref[^>/]*?/>|<ref[^>]*?>.*?</ref>", re.S | re.I)
COMMENT = re.compile(r"<!--.*?-->", re.S)
TAG = re.compile(r"</?[a-zA-Z][^>]*>")
HEADING = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$")
GALLERY = re.compile(r"<(gallery|imagemap|math|score|syntaxhighlight|timeline)[^>]*>.*?</\1>", re.S | re.I)
NON_ARTICLE_PREFIXES = ("file:", "image:", "category:", "media:", "wikipedia:", "wp:", "template:",
                        "help:", "portal:", "user:", "talk:", "wikt:", "wiktionary:", "commons:", "special:")


def strip_nested(pattern, text, rounds=8):
    for _ in range(rounds):
        new = pattern.sub("", text)
        if new == text:
            break
        text = new
    return text


def replace_link(m):
    target, label = m.group(1), m.group(2)
    low = target.strip().lower()
    if low.startswith(NON_ARTICLE_PREFIXES) or re.match(r"^[a-z]{2,3}(-[a-z]+)?:", low):
        return ""                            # files, categories, other-language links (not "Star Trek: Voyager")
    return label if label is not None else target


def clean(wikitext):
    t = COMMENT.sub("", wikitext or "")
    t = GALLERY.sub("", t)
    t = REF.sub("", t)
    t = strip_nested(TEMPLATE, t)           # {{...}} boxes, citations (inside-out, handles nesting)
    t = strip_nested(TABLE, t)              # {| tables |}
    for _ in range(4):                      # [[links]] -> their text (files/categories removed)
        new = LINK.sub(replace_link, t)
        if new == t:
            break
        t = new
    t = EXT_LINK.sub(lambda m: m.group(1) or "", t)
    t = t.replace("'''", "").replace("''", "")
    t = TAG.sub("", t)
    t = html.unescape(t).replace(" ", " ")

    out = []
    for line in t.splitlines():
        line = line.strip()
        h = HEADING.match(line)
        if h:
            if h.group(2).strip().lower() in STOP_SECTIONS:
                break                        # the rest is links and references
            continue
        if not line or line[0] in "|!{}:;" or line.startswith(("__", "[[", "]]")):
            continue
        line = line.lstrip("*# ").strip()
        line = re.sub(r"\(\s*[,;]?\s*\)", "", line)          # empty brackets left by removed templates
        line = re.sub(r"\s{2,}", " ", line).replace(" ,", ",").replace(" .", ".")
        if len(line) < 25 and not line.endswith((".", "!", "?")):
            continue                         # leftover scraps
        out.append(line)
    return "\n".join(out)


def iter_articles(path):
    with bz2.open(path, "rb") as f:
        title, ns, text, redirect = None, None, None, False
        for event, elem in ET.iterparse(f, events=("end",)):
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag == "title":
                title = elem.text
            elif tag == "ns":
                ns = elem.text
            elif tag == "redirect":
                redirect = True
            elif tag == "text":
                text = elem.text or ""
            elif tag == "page":
                low = (text or "")[:3000].lower()
                if ns == "0" and not redirect and title and "{{disambig" not in low and "{{disambiguation" not in low:
                    yield title, text
                title, ns, text, redirect = None, None, None, False
                elem.clear()


def main():
    t0 = time.time()
    tok = Tokenizer.load(os.path.join(DATA, "tokenizer.json"))
    arr = array.array("h")
    buffer, n_articles, n_chars = [], 0, 0
    print("1. cleaning the December 2026 Wikipedia...")
    for title, raw in iter_articles(DUMP):
        body = clean(raw)
        if len(body) < 80:
            continue
        buffer.append("<|end|>" + title + "\n" + body + "\n")
        n_articles += 1
        n_chars += len(body)
        if len(buffer) >= 2000:
            arr.extend(tok.encode("".join(buffer)))
            buffer = []
            print(f"   {n_articles:,} articles, {len(arr) / 1e6:.1f} million pieces", flush=True)
    if buffer:
        arr.extend(tok.encode("".join(buffer)))

    print("2. adding the human chats again (so it keeps the chat style)...")
    chats = load_conversations("train.parquet")
    arr.extend(tok.encode("".join(b + a for b, a in chats)))

    with open(OUT, "wb") as f:
        arr.tofile(f)
    print(f"done: {n_articles:,} articles, {n_chars / 1e6:.0f} million characters, "
          f"{len(arr) / 1e6:.1f} million pieces -> data/pretrain_2026.bin "
          f"({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()

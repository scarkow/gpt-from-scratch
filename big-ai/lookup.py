"""
lookup.py - find one short passage that answers a question (uses data/lookup.db from build_lookup.py).

    from lookup import find, needs_lookup
    if needs_lookup(msg): passage = find(msg)      # "" when nothing relevant

    python lookup.py "What is the capital of France?"
"""
import os
import re
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "data", "lookup.db")
_conn = None

QUESTION_WORDS = {"what", "whats", "who", "whos", "whom", "whose", "where", "wheres", "when", "which",
                  "why", "how", "hows", "is", "are", "was", "were", "am", "be", "been", "being", "do", "does",
                  "did", "can", "could", "would", "should", "will", "shall", "may", "might", "tell", "me",
                  "about", "explain", "describe", "define", "definition", "mean", "means", "meaning", "name",
                  "called", "known", "please", "know", "give", "show", "find", "information", "info", "facts",
                  "fact", "something", "anything", "let", "lets", "us", "want", "need", "like", "wondering",
                  "curious", "question", "many", "much"}
STOPWORDS = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "from", "by", "with", "and", "or", "but",
             "as", "it", "its", "this", "that", "these", "those", "there", "their", "his", "her", "he", "she",
             "they", "them", "i", "you", "your", "my", "we", "our", "if", "so", "than", "then", "into", "up",
             "out", "over", "has", "have", "had", "s", "t", "any", "some", "very", "just", "also", "not", "no",
             "yes", "ok", "okay"}
CHITCHAT = {"hey", "hi", "hello", "yo", "sup", "heya", "hiya", "howdy", "greetings", "thanks", "thank", "thx",
            "bye", "goodbye", "cool", "nice", "wow", "lol", "good", "morning", "evening", "night", "afternoon",
            "great", "fine", "well", "doing", "today", "going", "new", "up", "hmm", "haha", "sorry", "welcome",
            "again", "back", "right", "sure", "oh", "ah", "um", "uh"}
ANSWER_TYPE = {"country", "city", "person", "place", "year", "thing", "people", "man", "woman", "animal"}
IGNORE = QUESTION_WORDS | STOPWORDS | CHITCHAT

TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-'’][A-Za-z0-9]+)*")


def _db():
    global _conn
    if _conn is None:
        if not os.path.exists(DB):
            raise FileNotFoundError("data/lookup.db not found - run: python build_lookup.py")
        _conn = sqlite3.connect(DB, check_same_thread=False)
        _conn.execute("PRAGMA query_only=ON")
    return _conn


_IRREGULAR = {"wrote": "write", "written": "write", "born": "bear", "built": "build", "led": "lead", "founded": "found",
              "invented": "invent", "discovered": "discover", "died": "die", "ran": "run", "ate": "eat",
              "men": "man", "women": "woman", "children": "child", "people": "person", "mice": "mouse"}


def _stem(w):
    if w in _IRREGULAR:
        return _IRREGULAR[w]
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def _tokens(text):
    """[(lowercase word, original word)], possessives removed (Einstein's -> einstein)."""
    out = []
    for m in TOKEN.finditer(text):
        orig = m.group(0)
        w = re.sub(r"['’]s$", "", orig.lower()).replace("'", "").replace("’", "")
        out.append((w, orig))
    return out


def _content(text):
    return [(w, o) for w, o in _tokens(text) if w not in IGNORE]


def _split_sentences(p):
    parts = re.split(r"(?<=[.!?])\s+(?=[\"'(A-Z0-9])", p)
    out = []
    for s in parts:                       # glue back things like "U.S." / "St." fragments
        if out and len(out[-1]) < 4:
            out[-1] += " " + s
        else:
            out.append(s)
    return out


def _trim(paragraph, max_chars, words, from_start, title="", source=""):
    sents = _split_sentences(paragraph)
    start = 0
    if from_start and source == "scp" and title:      # SCP leads open with admin notes; start at the definition
        for i, s in enumerate(sents):
            if title.lower() in s.lower():
                start = i
                break
    elif from_start:
        # lead paragraph: keep the first sentence, but if the asked-about words only show up in a later
        # sentence that would be cut off, append that sentence too.
        tstems = {_stem(w) for w, _ in _tokens(title)}
        stems = {_stem(w) for w in words} - tstems
        window, total = 0, 0
        for s in sents:
            if window and total + 1 + len(s) > max_chars:
                break
            total += len(s) + 1
            window += 1
        if stems and window < len(sents) and not any(stems & {_stem(w) for w, _ in _tokens(s)} for s in sents[:window]):
            for i in range(window, len(sents)):
                if stems & {_stem(w) for w, _ in _tokens(sents[i])}:
                    first = sents[0]
                    out = first
                    for s in sents[i:]:
                        if len(out) + 1 + len(s) > max_chars:
                            break
                        out += " " + s
                    if len(out) <= max_chars or out == first:
                        return out if len(out) <= max_chars else out[:max_chars].rsplit(" ", 1)[0] + "..."
                    break
    if not from_start:                    # begin at the sentence that matches the question best
        stems = {_stem(w) for w in words}
        best = -1
        for i, s in enumerate(sents):
            sc = len(stems & {_stem(w) for w, _ in _tokens(s)})
            if sc > best:
                best, start = sc, i
    out = ""
    for s in sents[start:]:
        if out and len(out) + 1 + len(s) > max_chars:
            break
        out = (out + " " + s).strip()
        if len(out) >= max_chars:
            break
    if len(out) > max_chars:              # one giant sentence: cut at a word
        out = out[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    return out


def _fts_phrase(word):
    return '"' + re.sub(r'["\']', " ", word).replace("-", " ").strip() + '"'


def _title_candidates(db, content):
    """Find titles equal to a word or run of adjacent words of the question (longest first)."""
    words = [w for w, _ in content]
    origs = [o for _, o in content]
    found, used = [], set()
    n = len(words)
    for size in range(min(4, n), 0, -1):
        for i in range(n - size + 1):
            if any(j in used for j in range(i, i + size)):
                continue
            keys = {" ".join(words[i:i + size]), " ".join(words[i:i + size]).replace("-", " ")}
            if size == 1:
                keys.add(_stem(words[i]) if words[i].endswith("s") else words[i])
            keys = sorted(keys)
            row = db.execute(f"SELECT title, first, n, plain FROM titles WHERE key IN ({','.join('?' * len(keys))}) "
                             "ORDER BY plain DESC, n DESC LIMIT 1", keys).fetchone()
            if row:
                caps = all(o[:1].isupper() or o[:1].isdigit() for o in origs[i:i + size])
                found.append((row, size, caps, set(range(i, i + size))))
                if size > 1:
                    used |= set(range(i, i + size))
    return found


def find(question, max_chars=400):
    content = _content(question)
    if not content:
        return ""
    db = _db()
    if len(content) >= 3:                 # answer-type words ("which country", "what year") don't help the search
        kept = [c for c in content if c[0] not in ANSWER_TYPE]
        content = kept or content
    words = [w for w, _ in content]
    uniq = list(dict.fromkeys(words))
    stems = {_stem(w) for w in uniq}
    cands = {}      # rowid -> (score, title, text, pos)

    order = [_stem(w) for w in words]            # question content words in order (stemmed)

    def score_para(title, text, pos, title_size, caps):
        toks = [_stem(w) for w, _ in _tokens(title + " " + text)]
        ptoks = set(toks)
        full = sum(1 for s in stems if s in ptoks) / len(stems)
        # proximity: neighbouring question words ("capital of France") close together in the passage
        prox = 0.0
        pairs = [(x, y) for x, y in zip(order, order[1:]) if x != y]
        if pairs and full > 0:
            where = {}
            for i, t in enumerate(toks):
                where.setdefault(t, []).append(i)
            ok = sum(1 for x, y in pairs if x in where and y in where
                     and any(abs(i - j) <= 3 for i in where[x] for j in where[y]))
            prox = ok / len(pairs)
        sc = 3.0 * title_size + 6.0 * full + 3.0 * prox + ((3.5 * full if title_size else 1.0) if pos == 0 else 0.0) + (1.5 if caps else 0.0)
        tt = {_stem(w) for w, _ in _tokens(title)}
        if pos == 0 and title_size and stems <= tt:
            sc += 3.0                     # "what is X" -> the lead of X
        return sc

    # 1. articles whose title appears in the question
    for (title, first, n, plain), size, caps, idx in _title_candidates(db, content)[:4]:
        if size == 1 and len(uniq) > 1 and not caps:
            size = 0.8                    # a lowercase single word ("capital") is a weaker title hit
        rows = db.execute("SELECT rowid, title, text, pos, source FROM paras WHERE rowid BETWEEN ? AND ?",
                          (first, first + n - 1)).fetchall()
        for rid, t, text, pos, src in rows:
            cands[rid] = (score_para(t, text, pos, size, caps), t, text, pos, src, True)

    # 2. full-text search over all paragraphs (title column weighted higher)
    phrases = [_fts_phrase(w) for w in uniq]
    for joiner in (" AND ", " OR "):
        q = joiner.join(phrases)
        try:
            rows = db.execute("SELECT rowid, title, text, pos, source FROM paras WHERE paras MATCH ? "
                              "ORDER BY bm25(paras, 10.0, 1.0) LIMIT 12", (q,)).fetchall()
        except sqlite3.OperationalError:
            rows = []
        if rows:
            for rank, (rid, t, text, pos, src) in enumerate(rows):
                if rid not in cands:
                    sc = score_para(t, text, pos, 0, False) + 0.5 - 0.05 * rank
                    tt = {_stem(w) for w, _ in _tokens(t)}
                    if tt and tt <= stems:
                        sc += 2.0         # the article title is made of question words
                    cands[rid] = (sc, t, text, pos, src, False)
            break
    if not cands:
        return ""
    if os.environ.get("LOOKUP_DEBUG"):
        for r_, v_ in sorted(cands.items(), key=lambda kv: -kv[1][0])[:5]: print(round(v_[0], 2), v_[1], v_[3], v_[2][:60])
    rid, (sc, title, text, pos, src, from_title) = max(cands.items(), key=lambda kv: kv[1][0])
    # relevance: enough of the question's words must show up in the passage
    ptoks = {_stem(w) for w, _ in _tokens(title + " " + text)}
    hit = sum(1 for s in stems if s in ptoks) / len(stems)
    if not from_title:
        if hit < 0.5 and not (title and _stem(title.lower()) in stems):
            return ""
        if len(stems) >= 3 and hit < 0.67:
            return ""
    return _trim(text, max_chars, words, from_start=(pos == 0), title=title, source=src)


_MATH = re.compile(r"\d\s*[-+*/x×^÷%]\s*\d|\d+\s*(plus|minus|times|divided by|multiplied by)\s*\d+", re.I)
_PERSONAL = re.compile(r"^(my name is|i am|i'm|im|i have|i feel|i like|i love|i hate|i want|i think|i was|"
                       r"i will|i'll|call me|nice to meet|we are|we're|this is|it's|its|thank|thanks|good (morning|"
                       r"evening|night|afternoon)|how are you|how's it going|hows it going|what's up|whats up|"
                       r"how do you do|who are you|what are you|what is your|what's your|whats your|"
                       r"what do you|what can you|do you|are you|can you (help|do|speak|talk|hear|see)|"
                       r"hey|hi\b|hello|bye)", re.I)
_WH = re.compile(r"\b(what|whats|what's|who|whos|who's|whom|where|when|which|why|how (many|much|old|big|far|long|tall|"
                 r"large|does|do|did|is|are|was|were))\b", re.I)
_TELL = re.compile(r"^(please\s+)?(tell me|explain|describe|define|give me (some )?(info|information|facts)|"
                   r"what do you know about|i want to know|i'd like to know|i would like to know|"
                   r"information (about|on)|info (about|on))", re.I)


def needs_lookup(message):
    m = (message or "").strip()
    if not m or m.lower().startswith("fact:"):
        return False
    low = re.sub(r"^(hey|hi|hello|yo|ok|okay|so|um|please)[,!.\s]+", "", m.lower()).strip()
    low = re.sub(r"^(can|could|would|will) you (please )?(?=tell|explain|describe|define|give)", "", low).strip()
    if _MATH.search(low) or re.fullmatch(r"[\d\s+\-*/x×^÷().=%?]+", low):
        return False
    if _PERSONAL.match(low):
        return False
    content = _content(m)
    if not content:
        return False
    if re.search(r"\b(you|your|yourself)\b", low) and not _TELL.match(low):
        return False
    if re.search(r"\b(i|my|me)\b", low) and not _TELL.match(low) and not _WH.search(low):
        return False
    if _TELL.match(low) or _WH.search(low):
        return True
    if low.endswith("?"):
        return True
    return bool(re.match(r"^(is|are|was|were|does|do|did) ", low))


if __name__ == "__main__":
    import time
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    q = " ".join(sys.argv[1:]) or "What is the capital of France?"
    t = time.time()
    r = find(q)
    print(f"needs_lookup={needs_lookup(q)}  ({(time.time() - t) * 1000:.0f} ms)")
    print(r or "(nothing)")

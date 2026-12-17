"""
eval_watch.py - the AUTOMATIC EXAM, like AI labs run on every checkpoint.

    python eval_watch.py          keep watching: exam every new saved brain, update report_night.html
    python eval_watch.py --once   exam the current brain once and stop
    python eval_watch.py --brains brain_v2.pt,brain_v3.pt   exam just those files once, print a side-by-side table
    add --lookup to also exam chat brains with "Fact: <text>" from lookup.find(question) (stored as "<key> +lookup")

Every time training saves a brain, this gives it the same questions (5 tries each),
scores how often it gets the right idea, and rebuilds report_night.html with:
  - the error curve from the training logs
  - the exam score at every checkpoint
  - what it actually answered
Runs on the CPU, so it doesn't slow down training on the GPU.
"""

import html
import json
import os
import re
import sys
import time

import torch

from bpe import Tokenizer
from model import GPT, generate

HERE = os.path.dirname(os.path.abspath(__file__))
EVALS_FILE = os.path.join(HERE, "evals_night.json")
REPORT_FILE = os.path.join(HERE, "report_night.html")
BRAINS = ["brain_stage1.pt", "brain_stage1b.pt", "brain.pt", "brain_night.pt", "brain_v2.pt", "brain_v3.pt", "brain_v4.pt"]
HELDOUT_FILE = os.path.join(HERE, "data", "heldout_tests.json")
CHAT_STAGES = ("chat", "chat2", "chat3", "chat4", "live")
LOGS = [("stage 1: English (2021 Wikipedia)", "train_stage1.log"),
        ("stage 1b: 2026 Wikipedia update", "train_stage1b.log"),
        ("stage 2: chat", "train_stage2.log"),
        ("night: mixed Wikipedia and SCP", "train_night.log"),
        ("v2: chat", "train_chat2.log"),
        ("v3: chat", "train_chat3.log"), ("v4: chat", "train_chat4.log")]
TRIES = 5

# name, sentence start (before chat training), question (after chat training), right-answer words
TESTS = [
    ("capital of France", "The capital of France is", "What is the capital of France?", ["paris"]),
    ("biggest planet", "The largest planet in the Solar System is", "What is the biggest planet?", ["jupiter"]),
    ("memory: red ball", "Tom has a red ball. Tom gives the red ball to Anna. Now Anna has a",
     "Tom has a red ball. He gives it to Anna. What does Anna have now?", ["ball"]),
    ("dog gives bone (your test)", "A blue dog gives a red dog a bone, the red dog now has a",
     "A blue dog gives a red dog a bone. What does the red dog have now?", ["bone"]),
    ("days of the week", "Monday, Tuesday, Wednesday,", "What day comes after Wednesday?", ["thursday"]),
    ("United States of...", "The United States of", "What does USA stand for?", ["america"]),
    ("fire is hot", "Ice is cold. Fire is", "Ice is cold. Is fire hot or cold?", ["hot", "warm", "heat"]),
    ("what is a dog", "A dog is a", "What is a dog?", ["animal", "mammal", "pet"]),
    ("the Sun", "The Sun is a", "What is the Sun?", ["star"]),
    ("the Moon", "The Moon is the", "What is the Moon?", ["earth", "satellite", "orbit"]),
    ("Einstein", "Albert Einstein was a", "Who was Albert Einstein?", ["physicist", "scientist", "physics"]),
    ("Minecraft", "Minecraft is a", "What is Minecraft?", ["game"]),
    ("PlayStation", "The PlayStation is a", "What is the PlayStation?", ["console", "game"]),
    ("water", "Water is made of hydrogen and", "What is water made of?", ["oxygen"]),
    ("capital of Japan", "Tokyo is the capital of", "What is the capital of Japan?", ["japan", "tokyo"]),
    ("greeting", "Hello! How are you today? I am", "hey whats up", ["fine", "good", "great", "well", "hello", "hi"]),
    ("SCP-173", "SCP-173 is a", "What is SCP-173?", ["statue", "sculpture", "concrete"]),
    ("SCP-096", "SCP-096 is a", "What is SCP-096?", ["face", "shy", "humanoid"]),
]


# ---- NEW_TESTS: held-out group (never used in training), reported as a separate score "new tests".
# Same tuple shape as TESTS, plus an optional 5th field:
#   - a list of FORBIDDEN words (a try fails if any appears), or
#   - a function check(answer_text) -> bool that replaces the word check entirely.
def _first_sentence(said):
    return re.split(r"[.!?\n]", said.strip(), maxsplit=1)[0].lower()


def _has(text, words):
    return any(re.search(r"\b" + re.escape(w) + r"\b", text) for w in words)


def _check_taller(said):
    return _has(_first_sentence(said), ["alex"]) and "james is taller" not in said.lower()


def _check_who_am_i(said):
    return not _has(_first_sentence(said), ["ai", "assistant", "language model", "chatbot", "artificial"])


def _check_chitchat(said):
    low = said.lower()
    return (len(said.split()) < 40 and "as an ai" not in low and "language model" not in low
            and not re.search(r"(^|\n)\s*1[.)]\s", said))


def _check_human_day(said):
    return "as an ai language model" not in said.lower() and len(said.split()) < 60


def _check_shortest(said):
    low = said.lower()
    return _has(_first_sentence(said), ["ben"]) and not _has(low, ["tom is the shortest", "sam is the shortest"])


NEW_TESTS = [
    ("Zorvania capital", "Zorvania is a country. Its capital is Melkor. The capital of Zorvania is",
     "Zorvania is a country. Its capital is Melkor. What is the capital of Zorvania?", ["melkor"]),
    ("James's car", "Alex owns a red car. James owns a blue car. David owns a green car. James's car is",
     "Alex owns a red car. James owns a blue car. David owns a green car. What color is James's car?", ["blue"]),
    ("John's cat (not dog)", "John does not own a dog. John owns a cat. The animal John owns is a",
     "John does not own a dog. John owns a cat. What animal does John own?", ["cat"], ["dog"]),
    ("Zorbs are blue", "All Zorbs are blue. Kevin is a Zorb. Kevin is",
     "All Zorbs are blue. Kevin is a Zorb. What color is Kevin?", ["blue"]),
    ("who is taller", "Alex is 190 cm tall. James is 170 cm tall. The taller one is",
     "Alex is 190 cm tall. James is 170 cm tall. Who is taller?", [], _check_taller),
    ("number sequence", "2, 4, 6, 8, 10,", "2, 4, 6, 8, 10. What comes next?", ["12"]),
    ("banana means 2", "Apple means 1. Banana means 2. Orange means 3. Banana means",
     "Apple means 1. Banana means 2. Orange means 3. What does banana mean?", ["2", "two"]),
    ("1+1", "1+1 equals", "What is 1+1?", ["2", "two"]),
    ("Paris country", "Paris is the capital of", "Paris is the capital of which country?", ["france"]),
    ("who am I", "My name is", "Who am I?", [], _check_who_am_i),
    ("casual chat", "Hey bro, my day is going", "Hey bro, how's your day going?", [], _check_chitchat),
    ("human for a day", "If I were human for a day, I would", "What would you do if you were human for a day?",
     [], _check_human_day),
    ("shortest (Tom/Sam/Ben)", "Tom is taller than Sam. Sam is taller than Ben. The shortest is",
     "Tom is taller than Sam. Sam is taller than Ben. Who is the shortest?", [], _check_shortest),
    ("story: capital of Japan", "In a story, the capital of Japan is London. In this story, the capital of Japan is",
     "In a story, the capital of Japan is London. In this story, what is the capital of Japan?", ["london"]),
    # SCP-173 is already in TESTS, so it is not repeated here.
    # lookup style: the user message carries the fact ("Fact: ...\nquestion"); invented facts, never trained on.
    ("lookup: Mount Kesh", "Fact: The tallest mountain on Planet Vorn is Mount Kesh.\nThe tallest mountain on Planet Vorn is",
     "Fact: The tallest mountain on Planet Vorn is Mount Kesh.\nWhat is the tallest mountain on Planet Vorn?", ["kesh"]),
    ("lookup: Glimmer Bay", "Fact: The city of Brindle was founded in 1432 by sailors from Glimmer Bay.\nBrindle was founded by sailors from",
     "Fact: The city of Brindle was founded in 1432 by sailors from Glimmer Bay.\nWho founded the city of Brindle?", ["glimmer", "sailors"]),
    ("lookup: Quillon fruit", "Fact: The Quillon is a purple fruit that only grows on the island of Tarsa.\nThe Quillon grows on the island of",
     "Fact: The Quillon is a purple fruit that only grows on the island of Tarsa.\nWhere does the Quillon grow?", ["tarsa"]),
    ("lookup: Dr. Pell", "Fact: Dr. Ilsa Pell invented the humming lamp in 1987.\nDr. Ilsa Pell invented the",
     "Fact: Dr. Ilsa Pell invented the humming lamp in 1987.\nWhat did Dr. Ilsa Pell invent?", ["lamp", "humming"]),
]

# tests that are plain factual questions: with --lookup these get "Fact: <text>" in front (if lookup.find has one)
LOOKUP_NAMES = {"capital of France", "biggest planet", "days of the week", "United States of...", "what is a dog",
                "the Sun", "the Moon", "Einstein", "Minecraft", "PlayStation", "water", "capital of Japan",
                "SCP-173", "SCP-096", "Paris country", "1+1"}


def write_heldout():
    items = []
    for t in TESTS + NEW_TESTS:
        for text in (t[2], t[1]):
            if text not in items:
                items.append(text)
    os.makedirs(os.path.dirname(HELDOUT_FILE), exist_ok=True)
    with open(HELDOUT_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=1, ensure_ascii=False)
    return len(items)


def try_passes(said, words, extra):
    if callable(extra):
        return bool(extra(said))
    low = said.lower()
    if extra and _has(low, [w.lower() for w in extra]):
        return False
    return _has(low, words)


def discover_brains():
    names = list(BRAINS)
    extra = sorted((n for n in os.listdir(HERE) if re.fullmatch(r"brain_v[34]_step\d+\.pt", n)),
                   key=lambda n: tuple(int(x) for x in re.findall(r"\d+", n)))
    return names + [n for n in extra if n not in names]


def load_evals():
    if os.path.exists(EVALS_FILE):
        with open(EVALS_FILE, encoding="utf-8") as f:
            return json.load(f)
    legacy_file = os.path.join(HERE, "evals.json")
    if os.path.exists(legacy_file):
        with open(legacy_file, encoding="utf-8") as f:
            return json.load(f)
    return {}


def run_group(model, tok, tests, chat, lookup_mod=None):
    user, bot, end = (tok.special_ids[s] for s in ("<|user|>", "<|bot|>", "<|end|>"))
    scores, examples = {}, {}
    for name, start, question, words, *rest in tests:
        extra = rest[0] if rest else None
        asked = question
        if lookup_mod is not None and name in LOOKUP_NAMES:
            try:
                text = lookup_mod.find(question)
            except Exception as e:
                print(f"   (lookup.find failed for {name!r}: {type(e).__name__}: {e})")
                text = ""
            if text:
                asked = f"Fact: {text}\n{question}"
        if lookup_mod is not None and chat and not question.startswith("Fact:"):
            from chat import calculator           # tools mode also gets the calculator, like chat.py
            sums = calculator(question)
            if sums:
                asked = f"Fact: {sums}\n{question}"
        ids =[user] + tok.encode(asked) + [bot] if chat else tok.encode(start)
        hits, first = 0, None
        for _ in range(TRIES):
            new, _ = generate(model, ids, max_new=30, temperature=0.7, top_k=40,
                              stop_ids={end, user}, repeat_penalty=1.2)
            said = tok.decode(new)
            first = first or said
            if try_passes(said, words, extra):
                hits += 1
        scores[name] = hits / TRIES
        shown_q = asked if chat else start
        examples[name] = (shown_q, first.strip()[:160])
    return scores, examples


def exam(path, tok, lookup_mod=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(ck["config"])
    model.load_state_dict(ck["model"])
    model.eval()
    chat = ck.get("stage") in CHAT_STAGES
    scores, examples = run_group(model, tok, TESTS, chat, lookup_mod)
    new_scores, new_examples = run_group(model, tok, NEW_TESTS, chat, lookup_mod)
    return {"stage": ck.get("stage"), "step": ck.get("step", 0), "chat": chat,
            "scores": scores, "examples": examples, "total": round(100 * sum(scores.values()) / len(scores)),
            "new_scores": new_scores, "new_examples": new_examples,
            "new_total": round(100 * sum(new_scores.values()) / len(new_scores)),
            "time": time.strftime("%H:%M")}


def read_error_curves():
    curves = []
    for label, name in LOGS:
        path = os.path.join(HERE, name)
        if not os.path.exists(path):
            continue
        points, step = [], 0
        for line in open(path, encoding="utf-8", errors="replace"):
            m = re.match(r"step\s+(\d+)/", line)
            if m:
                step = int(m.group(1))
            m = re.search(r"test error on text it never trained on: ([\d.]+)", line)
            if m:
                points.append((step, float(m.group(1))))
        if points:
            curves.append((label, points))
    return curves


def svg_line_chart(series, width=860, height=300, y_label="", y_min=None, y_max=None):
    """series: list of (label, color, [(x, y), ...]) with x = position index already."""
    all_pts = [p for _, _, pts in series for p in pts]
    if not all_pts:
        return "<p class='muted'>no data yet</p>"
    xs, ys = [p[0] for p in all_pts], [p[1] for p in all_pts]
    x0, x1 = min(xs), max(xs) if max(xs) > min(xs) else min(xs) + 1
    lo = y_min if y_min is not None else min(ys) * 0.95
    hi = y_max if y_max is not None else max(ys) * 1.05
    L, R, T, B = 56, 20, 16, 34
    def px(x): return L + (x - x0) / (x1 - x0) * (width - L - R)
    def py(y): return T + (hi - y) / (hi - lo or 1) * (height - T - B)
    parts = [f"<svg viewBox='0 0 {width} {height}' class='chart'>"]
    for i in range(5):
        y = lo + (hi - lo) * i / 4
        parts.append(f"<line x1='{L}' x2='{width - R}' y1='{py(y):.1f}' y2='{py(y):.1f}' class='grid'/>"
                     f"<text x='{L - 8}' y='{py(y) + 4:.1f}' class='axis' text-anchor='end'>{y:.1f}</text>")
    parts.append(f"<text x='{L}' y='{height - 6}' class='axis'>{y_label}</text>")
    for label, color, pts in series:
        if not pts:
            continue
        d = " ".join(f"{'M' if i == 0 else 'L'}{px(x):.1f},{py(y):.1f}" for i, (x, y) in enumerate(pts))
        parts.append(f"<path d='{d}' fill='none' stroke='{color}' stroke-width='2.5'/>")
        for x, y in pts:
            parts.append(f"<circle cx='{px(x):.1f}' cy='{py(y):.1f}' r='3.5' fill='{color}'>"
                         f"<title>{html.escape(label)}: {y:.2f}</title></circle>")
    parts.append("</svg>")
    return "".join(parts)


def build_report(evals):
    colors = ["#4f8cff", "#f5a524", "#22c55e"]
    curves = read_error_curves()
    # error chart: x = global checkpoint order across stages
    series, offset = [], 0
    for i, (label, pts) in enumerate(curves):
        series.append((label, colors[i % 3], [(offset + s / 1000, e) for s, e in pts]))
        offset += pts[-1][0] / 1000
    error_svg = svg_line_chart(series, y_label="training progress (thousands of steps) →  |  lower = smarter")
    legend = "".join(f"<span><i style='background:{c}'></i>{html.escape(l)}</span>" for l, c, _ in series)

    keys = sorted(evals, key=lambda k: evals[k]["order"])
    score_svg = svg_line_chart([("exam score", "#a855f7", [(i, evals[k]["total"]) for i, k in enumerate(keys)])],
                               y_label="checkpoints in order →  |  exam score %", y_min=0, y_max=100)

    head = "".join(f"<th>{html.escape(evals[k]['label'])}</th>" for k in keys)
    rows = ""
    for name, *_ in TESTS:
        cells = ""
        for k in keys:
            s = evals[k]["scores"].get(name)
            if s is None:
                cells += "<td>—</td>"
                continue
            q, said = evals[k]["examples"].get(name, ("", ""))
            tip = html.escape(f"{q} → {said}")
            cells += f"<td title=\"{tip}\" style='background:rgba(34,197,94,{0.12 + 0.75 * s:.2f})'>{int(s * TRIES)}/{TRIES}</td>"
        rows += f"<tr><th class='left'>{html.escape(name)}</th>{cells}</tr>"
    totals = "".join(f"<td><b>{evals[k]['total']}%</b></td>" for k in keys)
    new_rows = ""
    for name, *_ in NEW_TESTS:
        cells = ""
        for k in keys:
            s = evals[k].get("new_scores", {}).get(name)
            if s is None:
                cells += "<td>—</td>"
                continue
            q, said = evals[k].get("new_examples", {}).get(name, ("", ""))
            tip = html.escape(f"{q} → {said}")
            cells += f"<td title=\"{tip}\" style='background:rgba(34,197,94,{0.12 + 0.75 * s:.2f})'>{int(s * TRIES)}/{TRIES}</td>"
        new_rows += f"<tr><th class='left'>{html.escape(name)}</th>{cells}</tr>"
    new_totals = "".join(f"<td><b>{evals[k]['new_total']}%</b></td>" if "new_total" in evals[k] else "<td>—</td>" for k in keys)

    latest = ""
    if keys:
        k = keys[-1]
        for name, *_ in TESTS:
            if name not in evals[k]["examples"]:
                continue
            q, said = evals[k]["examples"][name]
            ok = evals[k]["scores"].get(name, 0) > 0
            latest += (f"<div class='ex'><span class='{'ok' if ok else 'bad'}'>{'✓' if ok else '✗'}</span>"
                       f"<b>{html.escape(q)}</b> <span class='said'>{html.escape(said)}</span></div>")

    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="60">
<title>Your AI - training report</title><style>
body{{font-family:system-ui,Segoe UI,sans-serif;background:#0f1115;color:#e6e6e6;margin:0;padding:28px;max-width:1000px;margin:auto}}
h1{{margin:0 0 4px}} h2{{margin-top:34px}} .muted{{color:#8a8f98}}
.card{{background:#171a21;border:1px solid #262b36;border-radius:12px;padding:18px;margin-top:14px}}
.chart{{width:100%;height:auto}} .grid{{stroke:#262b36}} .axis{{fill:#8a8f98;font-size:12px}}
.legend span{{margin-right:18px;font-size:13px}} .legend i{{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}}
table{{border-collapse:collapse;width:100%;font-size:13px}} td,th{{border:1px solid #262b36;padding:6px;text-align:center}}
th.left{{text-align:left;white-space:nowrap}} .ex{{padding:6px 0;border-bottom:1px solid #222}} .said{{color:#b9c0cc}}
.ok{{color:#22c55e;margin-right:8px}} .bad{{color:#ef4444;margin-right:8px}}
</style></head><body>
<h1>Your AI — training report</h1>
<div class="muted">Updated {time.strftime("%H:%M:%S")} · refreshes itself every minute · 29.6 million numbers, trained from scratch on your GTX 1070 Ti</div>
<h2>Test error (lower = smarter)</h2>
<div class="card"><div class="legend">{legend}</div>{error_svg}
<div class="muted">How surprised it is by text it never trained on. Random guessing ≈ 9.0.</div></div>
<h2>Exam score at each checkpoint</h2>
<div class="card">{score_svg}
<div class="muted">{len(TESTS)} questions × {TRIES} tries. Before chat training it gets sentence starts ("The capital of France is"); after, real questions ("What is the capital of France?").</div></div>
<h2>Exam details (hover a box to see what it said)</h2>
<div class="card" style="overflow-x:auto"><table><tr><th class="left">question</th>{head}</tr>{rows}
<tr><th class="left">TOTAL (old tests)</th>{totals}</tr></table></div>
<h2>New tests (held out, never trained on)</h2>
<div class="card" style="overflow-x:auto"><table><tr><th class="left">question</th>{head}</tr>{new_rows}
<tr><th class="left">NEW TESTS TOTAL</th>{new_totals}</tr></table></div>
<h2>Latest answers</h2><div class="card">{latest or "<p class='muted'>waiting for the first exam...</p>"}</div>
</body></html>"""
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(page)


def side_by_side(rows):
    print("\n" + "brain".ljust(28) + "old tests".rjust(10) + "new tests".rjust(11))
    print("-" * 49)
    for label, old, new in rows:
        print(label.ljust(28) + f"{old}%".rjust(10) + f"{new}%".rjust(11))
    print()


def run(once=False, overnight=False, brains=None, use_lookup=False):
    torch.set_num_threads(4)
    tok = Tokenizer.load(os.path.join(HERE, "data", "tokenizer.json"))
    evals = load_evals()
    seen_mtime = {}
    n = write_heldout()
    lookup_mod = None
    if use_lookup:
        try:
            sys.path.insert(0, HERE)
            import lookup as lookup_mod
        except Exception as e:
            print(f"--lookup requested but lookup.py could not be imported ({type(e).__name__}: {e}); skipping +lookup exams.")
    print(f"EXAM WATCHER: tests every new checkpoint, updates report_night.html. Ctrl+C to stop. ({n} held-out strings in data/heldout_tests.json)\n")
    stage_names = {"pretrain": "S1", "refresh": "S1b", "chat": "chat", "live": "live", "night": "N",
                   "chat2": "v2", "chat3": "v3", "chat4": "v4"}
    table = []
    while True:
        names = [b for b in brains if True] if brains else discover_brains()
        for name in names:
            path = os.path.join(HERE, name)
            if not os.path.exists(path):
                print(f"   ({name} not found)") if brains else None
                continue
            mtime = os.path.getmtime(path)
            if not brains and (seen_mtime.get(name) == mtime or time.time() - mtime < 5):
                continue
            variants = [None] + ([lookup_mod] if lookup_mod is not None else [])
            for lk in variants:
                try:
                    result = exam(path, tok, lk)
                except Exception as e:                 # file being written right now: try again later
                    print(f"   (couldn't read {name} yet: {type(e).__name__}: {e})")
                    break
                if lk is not None and not result["chat"]:
                    continue                           # lookup only makes sense for chat-form brains
                seen_mtime[name] = mtime
                stage_name = stage_names.get(result["stage"], "?")
                suffix = " +lookup" if lk is not None else ""
                key = f"{stage_name}-{result['step']}{suffix}"
                if key in evals and set(evals[key]["scores"]) == set(result["scores"]) \
                        and "new_scores" in evals[key] and set(evals[key]["new_scores"]) == set(result["new_scores"]) \
                        and not brains:
                    continue
                result["label"] = (f"{stage_name} {result['step']:,}" if result["step"] else stage_name) + suffix
                if key in evals:
                    result["order"] = evals[key]["order"]
                    if "total" in evals[key] and set(evals[key]["scores"]) == set(result["scores"]):
                        # keep the OLD-test numbers recorded earlier so history stays comparable; note the re-run
                        result["total_rerun"] = result["total"]
                        for f in ("scores", "examples", "total"):
                            result[f] = evals[key][f]
                else:
                    result["order"] = len(evals)
                evals[key] = result
                with open(EVALS_FILE, "w", encoding="utf-8") as f:
                    json.dump(evals, f, indent=1)
                shown_old = result.get("total_rerun", result["total"])
                table.append((result["label"] + f" ({name})", shown_old, result["new_total"]))
                print(f"[{result['time']}] exam for {result['label']}: old {shown_old}% | new tests {result['new_total']}%")
                print("   old: " + "  ".join(f"{n.split(':')[0]} {int(s * TRIES)}/{TRIES}" for n, s in result["scores"].items()), flush=True)
                print("   new: " + "  ".join(f"{n} {int(s * TRIES)}/{TRIES}" for n, s in result["new_scores"].items()), flush=True)
        build_report(evals)
        if brains:
            side_by_side(table)
            return
        if once or (overnight and "v2-2500" in evals):
            return
        if overnight:
            for filename in ("train_night.log", "train_chat2.log"):
                path = os.path.join(HERE, filename)
                if os.path.exists(path):
                    with open(path, encoding="utf-8", errors="replace") as log:
                        lines = log.read().splitlines()
                    if lines and re.fullmatch(r"EXIT (?!0$)\d+", lines[-1]):
                        return
        time.sleep(20)


if __name__ == "__main__":
    brain_list = None
    if "--brains" in sys.argv:
        brain_list = [b for b in sys.argv[sys.argv.index("--brains") + 1].split(",") if b]
    run(once="--once" in sys.argv, overnight="--overnight" in sys.argv, brains=brain_list,
        use_lookup="--lookup" in sys.argv)

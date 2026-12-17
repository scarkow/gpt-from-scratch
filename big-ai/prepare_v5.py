"""
prepare_v5.py - turn v5's downloads (data/raw_v5/) into word-piece numbers, using many CPU cores.

    python prepare_v5.py

Makes data/pretrain_v5_fineweb.bin and data/pretrain_v5_wiki.bin (same format as pretrain.bin:
2 bytes per piece, every article starts with <|end|>). Same tokenizer as v1-v4 (data/tokenizer.json).
Exam safety: any page containing one of the exam's made-up things (Zorvania, Mount Kesh, ...) or a full
exam question is skipped, so the exam stays fair.
"""
import json, os, re, sys, time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

from bpe import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RAW = os.path.join(DATA, "raw_v5")
JOBS = (("fineweb", [f"fineweb_{i}.parquet" for i in range(2)]),
        ("wiki", [f"wiki_{i}.parquet" for i in range(4)]))

MADE_UP = ["zorvania", "zorbs are blue", "planet vorn", "mount kesh", "glimmer bay", "quillon",
           "ilsa pell", "humming lamp"]

_tok = _end = _leak = None


def _start():
    global _tok, _end, _leak
    _tok = Tokenizer.load(os.path.join(DATA, "tokenizer.json"))
    _end = _tok.special_ids["<|end|>"]
    exam = json.load(open(os.path.join(DATA, "heldout_tests.json"), encoding="utf-8"))
    pieces = MADE_UP + [s.lower() for s in exam if len(s) >= 30]
    _leak = re.compile("|".join(re.escape(p) for p in pieces))


def encode_group(task):
    path, group, kind = task
    texts = pq.ParquetFile(path).read_row_group(group, columns=["text"]).column("text").to_pylist()
    out, kept, skipped = [], 0, 0
    for text in texts:
        text = (text or "").strip()
        if len(text) < 200:                    # tiny pages (stubs, lists) teach little
            continue
        if _leak.search(text.lower()):
            skipped += 1
            continue
        out.append(_end)
        out.extend(_tok.encode(text + "\n"))
        kept += 1
    return np.array(out, dtype=np.int16).tobytes(), kept, skipped


def main():
    t0 = time.time()
    for name, files in JOBS:
        target = os.path.join(DATA, f"pretrain_v5_{name}.bin")
        if os.path.exists(target):
            print(f"{os.path.basename(target)} already exists, skipping"); continue
        tasks = []
        for f in files:
            path = os.path.join(RAW, f)
            tasks += [(path, g, name) for g in range(pq.ParquetFile(path).num_row_groups)]
        print(f"{name}: {len(tasks)} parts to convert", flush=True)
        pending = target + ".part"
        total = kept = skipped = 0
        with open(pending, "wb") as fout, Pool(14, initializer=_start) as pool:
            for i, (data, k, s) in enumerate(pool.imap(encode_group, tasks, chunksize=1), 1):
                fout.write(data)
                total += len(data) // 2; kept += k; skipped += s
                if i % 20 == 0 or i == len(tasks):
                    mins = (time.time() - t0) / 60
                    print(f"   {name}: part {i}/{len(tasks)} | {total/1e6:,.0f} million pieces | "
                          f"{kept:,} pages kept, {skipped} skipped (exam safety) | {mins:.1f} min", flush=True)
        os.replace(pending, target)
        print(f"{name}: done, {total/1e6:,.0f} million pieces -> {os.path.basename(target)}", flush=True)
    print(f"ALL DONE in {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()

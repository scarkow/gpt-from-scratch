"""
train_v5.py - v5: a NEW, bigger brain (~92 million numbers) that reads ~1.5 billion pieces from zero.

    python train_v5.py speedtest           how fast is it on this GPU (and how many days)
    python train_v5.py pretrain            start (or continue!) the big read. Ctrl+C saves and stops.

Same building blocks as v1-v4 (model.py), just bigger: 12 layers, 768 numbers per piece,
and it reads 1024 pieces at once (v4: 384), so it remembers ~3x more of a chat.
Saves:
    brain_v5_pretrain.pt            full save (brain + optimizer), every 100 steps (~40 min) -> resume from here
    brain_v5_pre_stepN.pt           small brain-only copies every 1000 steps (~7 h) (keep every stage)
Nothing from v1-v4 is touched.
"""
import math, os, sys, tempfile, time

import numpy as np
import torch

from bpe import Tokenizer
from model import GPT, generate, lr_at

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
DEVICE = "cuda"
OUT = os.path.join(HERE, "brain_v5_pretrain.pt")

CONFIG = {"vocab_size": 8192, "block_size": 1024, "n_layer": 12, "n_head": 12, "n_embd": 768, "dropout": 0.0}
# (label, file, share of reading). Shares keep every source under ~1 full read except tiny SCP (~5 reads).
CORPORA = (("FineWeb-Edu", "pretrain_v5_fineweb.bin", 0.60),
           ("English Wikipedia", "pretrain_v5_wiki.bin", 0.31),
           ("Wikipedia 2026", "pretrain_2026.bin", 0.05),
           ("Simple Wikipedia + chats", "pretrain.bin", 0.03),
           ("SCP Wiki", "pretrain_scp.bin", 0.01))
MICRO = int(os.environ.get("V5_MICRO", 4))      # rows per GPU pass (4 = most that fits the 1070 Ti)
ACCUM = int(os.environ.get("V5_ACCUM", 32))     # passes per step -> 4 x 32 x 1024 = 131k pieces per step
PIECES = int(os.environ.get("V5_PIECES", 1_500_000_000))   # total reading budget
SAVE_EVERY, STAGE_EVERY = 100, 1000             # full save ~every 40 min, stage copy ~every 7 h
if os.environ.get("V5_SMOKE"):                  # dry run: tiny, saves into a test folder
    OUT = os.path.join(os.environ["V5_SMOKE"], "brain_v5_pretrain.pt"); SAVE_EVERY, STAGE_EVERY = 2, 4
SETTINGS = {"lr": 6e-4, "warmup": 600}
SAMPLES = ["The capital of Italy is", "SCP-682 is", "A computer is a machine that", "Once upon a time,"]


def load_corpora():
    train, val = [], []
    for label, name, share in CORPORA:
        mm = np.memmap(os.path.join(DATA, name), dtype=np.int16, mode="r")
        cut = int(len(mm) * 0.99)
        train.append(mm[:cut]); val.append(mm[cut:])
        print(f"   {label}: {share:.0%} of reading | {len(mm)/1e6:,.0f} million pieces")
    return train, val


def batch(sources, weights, rows, block, rng):
    picks = rng.choice(len(sources), size=rows, p=weights)
    out = np.empty((rows, block + 1), dtype=np.int64)
    for r, s in enumerate(picks):
        data = sources[s]
        start = rng.integers(0, len(data) - block - 1)
        out[r] = data[start:start + block + 1]
    t = torch.from_numpy(out).pin_memory().to(DEVICE, non_blocking=True)
    return t[:, :-1], t[:, 1:]


def make_optimizer(model):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                             lr=SETTINGS["lr"], betas=(0.9, 0.95), fused=True)


def atomic_save(path, obj):
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), delete=False) as f:
        pending = f.name
    try:
        torch.save(obj, pending)
        for attempt in range(10):
            try:
                os.replace(pending, path); break
            except PermissionError:
                if attempt == 9: raise
                time.sleep(0.25)
    finally:
        if os.path.exists(pending):
            os.unlink(pending)


def speedtest():
    model = GPT(CONFIG).to(DEVICE)
    opt = make_optimizer(model)
    print(f"v5 brain: {model.count_numbers()/1e6:.1f} million numbers")
    rng = np.random.default_rng(0)
    fake = [np.random.default_rng(1).integers(0, 8192, 5_000_000).astype(np.int16)]
    for micro in (4, 8, 12, 16):
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            for i in range(8):
                if i == 3:
                    torch.cuda.synchronize(); t = time.perf_counter()
                x, y = batch(fake, [1.0], micro, CONFIG["block_size"], rng)
                _, loss = model(x, y); loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            per = (time.perf_counter() - t) / 5
            speed = micro * CONFIG["block_size"] / per
            print(f"   {micro} rows: {speed:,.0f} pieces/s, memory {torch.cuda.max_memory_allocated()/2**30:.1f} GB"
                  f" -> {PIECES/speed/86400:.1f} days for {PIECES/1e9:.1f} billion pieces", flush=True)
        except torch.OutOfMemoryError:
            print(f"   {micro} rows: too big for the GPU"); break


def pretrain():
    tok = Tokenizer.load(os.path.join(DATA, "tokenizer.json"))
    end_id = tok.special_ids["<|end|>"]
    per_step = MICRO * ACCUM * CONFIG["block_size"]
    total = PIECES // per_step
    model = GPT(CONFIG).to(DEVICE)
    opt = make_optimizer(model)
    step, best = 0, float("inf")
    if os.path.exists(OUT):
        ck = torch.load(OUT, map_location="cpu", weights_only=True)
        if ck.get("stage") != "pretrain5":
            sys.exit(f"{OUT} is not a v5 pretraining save")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        step, total = ck["step"], ck["total_steps"]
        del ck
        print(f"resuming at step {step:,}")
    if step >= total:
        print("v5 pretraining already finished"); return
    print(f"v5 brain: {model.count_numbers()/1e6:.1f} million numbers | reads {CONFIG['block_size']} pieces at once")
    train, val = load_corpora()
    weights = np.array([s for _, _, s in CORPORA]); weights /= weights.sum()
    print(f"{total:,} steps x {per_step:,} pieces = {total*per_step/1e9:.2f} billion pieces")
    rng = np.random.default_rng(5000 + step)        # different windows after a resume

    def validate():
        vr = np.random.default_rng(2026)                # same test windows every time = fair comparison
        model.eval(); losses = []
        with torch.no_grad():
            for (label, _, share), data in zip(CORPORA, val):
                n = 6 if share >= 0.05 else 2
                l = sum(model(*batch([data], [1.0], MICRO, CONFIG["block_size"], vr))[1].item() for _ in range(n)) / n
                losses.append(l); print(f"   {label} test error: {l:.3f}")
        model.train()
        main = sum(l * s for l, (_, _, s) in zip(losses, CORPORA)) / weights.sum()
        return main

    def samples():
        for p in SAMPLES:
            new, _ = generate(model, tok.encode(p), max_new=40, temperature=0.8, stop_ids={end_id}, repeat_penalty=1.2)
            print(f"      {p}{tok.decode(new)}".replace("\n", " "))

    def save_full():
        atomic_save(OUT, {"config": model.cfg, "model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                          "total_steps": total, "stage": "pretrain5"})

    model.train()
    t0, s0 = time.perf_counter(), step
    try:
        while step < total:
            lr = lr_at(step, total, SETTINGS["lr"], SETTINGS["warmup"])
            for g in opt.param_groups:
                g["lr"] = lr
            loss_sum = 0.0
            for _ in range(ACCUM):
                x, y = batch(train, weights, MICRO, CONFIG["block_size"], rng)
                _, loss = model(x, y)
                (loss / ACCUM).backward()
                loss_sum += loss.item() / ACCUM
            if not math.isfinite(loss_sum):
                raise RuntimeError(f"error became non-finite at step {step}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 5 == 0 or step == total or step <= 3:
                sec = (time.perf_counter() - t0) / (step - s0)
                left = (total - step) * sec
                print(f"step {step:6,}/{total:,}  error {loss_sum:.3f}  lr {lr:.1e}  read {step*per_step/1e9:.2f}B  "
                      f"({sec:.1f}s/step, ~{left/3600:.1f} h left = {left/86400:.1f} days)", flush=True)
            if step % SAVE_EVERY == 0 or step == total:
                v = validate()
                print(f"   --- test error (all reading): {v:.3f}")
                samples()
                save_full()
                print(f"   --- saved {os.path.basename(OUT)}", flush=True)
                if step % STAGE_EVERY == 0 or step == total:
                    small = os.path.join(os.path.dirname(OUT), f"brain_v5_pre_step{step}.pt")
                    atomic_save(small, {"config": model.cfg, "model": model.state_dict(), "step": step,
                                        "total_steps": total, "stage": "pretrain5", "val_loss": v})
                    print(f"   --- stage copy: {os.path.basename(small)}", flush=True)
    except KeyboardInterrupt:
        save_full()
        print(f"Stopped and saved at step {step:,}. Run the same command to continue.", flush=True)
        sys.exit(130)
    print(f"\nfinished v5 pretraining! ({(time.perf_counter() - t0)/3600:.1f} h)")


if __name__ == "__main__":
    {"speedtest": speedtest, "pretrain": pretrain}[sys.argv[1] if len(sys.argv) > 1 else "speedtest"]()

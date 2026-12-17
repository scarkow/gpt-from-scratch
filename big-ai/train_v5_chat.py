"""
train_v5_chat.py - teach the finished v5 reader to ANSWER (chat stage "chat5").

    python train_v5_chat.py            start (or continue!). Ctrl+C saves and stops.

Starts from brain_v5_pre_step11444.pt (the finished pretraining, only read, never changed).
Each step = 16 real human chats (data/chat_train.json, minus every chat that mentions
"Open Assistant" / LAION, so it stays RAW with no name) + 16 practice chats (practice4_train.json).
It only learns the ANSWER pieces (the mask), like v1-v4.
Saves:
    brain_v5_chat.pt           full save (brain + optimizer) every 250 steps -> resume from here
    brain_v5_chat_stepN.pt     brain-only copy every 500 steps (keep every stage)
    brain_v5.pt                the finished chat brain (what chat.py --v5 talks to)
Nothing from v1-v4 or the pretraining files is touched.
"""
import json, math, os, random, sys, time

import numpy as np
import torch

from bpe import Tokenizer
from model import GPT, generate, lr_at
from train_v5 import atomic_save

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
DEVICE = "cuda"
START = os.path.join(HERE, "brain_v5_pre_step11444.pt")
OUT = os.path.join(HERE, "brain_v5_chat.pt")
FINAL = os.path.join(HERE, "brain_v5.pt")
STAGE = "chat5"

STEPS = int(os.environ.get("V5_CHAT_STEPS", 4000))
CHATS_PER_STEP, PRACTICE_PER_STEP = 16, 16
LR, WARMUP = 1e-4, 100
TOKENS_PER_PASS = 4 * 1024            # what fits the 1070 Ti in one GPU pass (same as pretraining)
SAVE_EVERY, STAGE_EVERY = 250, 500
BANNED = ("open assistant", "openassistant", "open-assistant", "laion")
SAMPLES = ["hey whats up", "What is the capital of Italy?", "Can you explain what a computer is?",
           "Who are you?", "What is SCP-173?", "Write a short poem about the sea."]
if os.environ.get("V5_SMOKE"):        # dry run: a few steps, saves into a test folder
    d = os.environ["V5_SMOKE"]
    OUT, FINAL = os.path.join(d, "brain_v5_chat.pt"), os.path.join(d, "brain_v5.pt")
    STEPS, SAVE_EVERY, STAGE_EVERY = 4, 2, 4


def load(name, tok, block):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        chats = json.load(f)
    kept = [c for c in chats if not any(b in tok.decode(c["ids"]).lower() for b in BANNED)]
    for c in kept:                    # cut long chats to what it can read at once
        c["ids"], c["mask"] = c["ids"][:block + 1], c["mask"][:block + 1]
    kept = [c for c in kept if any(c["mask"][1:])]      # needs at least one answer piece left
    return kept, len(chats) - len(kept)


def passes(examples, pad_id):
    """Group a step's examples into GPU passes of similar length (short practice chats don't get
    padded to 1024). Yields (x, y, answer pieces)."""
    examples = sorted(examples, key=lambda e: len(e["ids"]))
    group = []
    def make(group):
        width = max(len(e["ids"]) for e in group) - 1
        xs, ys = [], []
        for e in group:
            ids, mask = e["ids"], e["mask"]
            x = ids[:-1]
            y = [t if m else -1 for t, m in zip(ids[1:], mask[1:])]
            pad = width - len(x)
            xs.append(x + [pad_id] * pad); ys.append(y + [-1] * pad)
        y = torch.tensor(ys, device=DEVICE)
        return torch.tensor(xs, device=DEVICE), y, int((y >= 0).sum())
    for e in examples:
        width = max([len(g["ids"]) for g in group] + [len(e["ids"])]) - 1
        if group and width * (len(group) + 1) > TOKENS_PER_PASS:
            yield make(group); group = []
        group.append(e)
    if group:
        yield make(group)


def step_loss(model, examples, pad_id, backward):
    """Average error over all answer pieces of the step (each pass weighted by its answer pieces)."""
    groups = list(passes(examples, pad_id))
    total = sum(n for _, _, n in groups)
    loss_sum = 0.0
    for x, y, n in groups:
        _, loss = model(x, y)
        if backward:
            (loss * n / total).backward()
        loss_sum += loss.item() * n / total
    return loss_sum


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # answers can contain any character
    tok = Tokenizer.load(os.path.join(DATA, "tokenizer.json"))
    end_id, user_id, bot_id = (tok.special_ids[s] for s in ("<|end|>", "<|user|>", "<|bot|>"))
    resume = os.path.exists(OUT)
    ck = torch.load(OUT if resume else START, map_location="cpu", weights_only=False)   # our own files
    if resume and ck.get("stage") != STAGE:
        sys.exit(f"{OUT} is not a v5 chat save")
    if not resume and (ck.get("stage") != "pretrain5" or ck.get("step") != ck.get("total_steps")):
        sys.exit(f"{START} is not the finished v5 pretraining")
    model = GPT(ck["config"]).to(DEVICE)
    model.load_state_dict(ck["model"])
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=LR, betas=(0.9, 0.95), fused=True)
    step, total = 0, STEPS
    if resume:
        opt.load_state_dict(ck["opt"]); step, total = ck["step"], ck["total_steps"]
    del ck
    if step >= total:
        print("v5 chat training already finished"); return
    block = model.cfg["block_size"]
    chats, dropped = load("chat_train.json", tok, block)
    chats_val, _ = load("chat_val.json", tok, block)
    practice, _ = load("practice4_train.json", tok, block)
    practice_val, _ = load("practice4_val.json", tok, block)
    print(f"v5 chat stage: {'resuming at step ' + format(step, ',') if step else 'starting from ' + os.path.basename(START)}")
    print(f"brain: {model.count_numbers()/1e6:.1f} million numbers | {total:,} steps | "
          f"each step = {CHATS_PER_STEP} human chats + {PRACTICE_PER_STEP} practice chats")
    print(f"human chats: {len(chats):,} (removed {dropped:,} that mention Open Assistant/LAION) | "
          f"practice chats: {len(practice):,}")
    rng = random.Random(55 + step)

    def validate():
        vr = random.Random(2026)        # same held-out chats every time -> comparable numbers
        model.eval()
        with torch.no_grad():
            c = sum(step_loss(model, vr.sample(chats_val, 32), end_id, False) for _ in range(5)) / 5
            p = sum(step_loss(model, vr.sample(practice_val, 32), end_id, False) for _ in range(5)) / 5
        model.train()
        print(f"   human chats test error: {c:.3f} | practice test error: {p:.3f}")
        return 0.5 * c + 0.5 * p

    def samples():
        model.eval()
        for q in SAMPLES:
            prompt = [user_id] + tok.encode(q) + [bot_id]
            new, _ = generate(model, prompt, max_new=60, temperature=0.0, stop_ids={end_id, user_id},
                              repeat_penalty=1.3, no_repeat=5)
            print(f"      you: {q}   ai: {tok.decode(new).strip()}".replace("\n", " "))
        model.train()

    def save_full():
        atomic_save(OUT, {"config": model.cfg, "model": model.state_dict(), "opt": opt.state_dict(),
                          "step": step, "total_steps": total, "stage": STAGE})

    model.train()
    t0, s0 = time.perf_counter(), step
    try:
        while step < total:
            lr = lr_at(step, total, LR, WARMUP)
            for g in opt.param_groups:
                g["lr"] = lr
            loss = step_loss(model, rng.sample(chats, CHATS_PER_STEP) + rng.sample(practice, PRACTICE_PER_STEP),
                             end_id, True)
            if not math.isfinite(loss):
                raise RuntimeError(f"error became non-finite at step {step}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == total or step <= 3:
                sec = (time.perf_counter() - t0) / (step - s0)
                print(f"step {step:5,}/{total:,}  error {loss:.3f}  lr {lr:.1e}  "
                      f"({sec:.2f}s/step, ~{(total - step) * sec / 3600:.1f} h left)", flush=True)
            if step % SAVE_EVERY == 0 or step == total:
                v = validate()
                print(f"   --- test error on chats it never trained on: {v:.3f}")
                samples()
                save_full()
                print(f"   --- saved {os.path.basename(OUT)}", flush=True)
                if step % STAGE_EVERY == 0 or step == total:
                    small = os.path.join(os.path.dirname(OUT), f"brain_v5_chat_step{step}.pt")
                    atomic_save(small, {"config": model.cfg, "model": model.state_dict(), "step": step,
                                        "total_steps": total, "stage": STAGE, "val_loss": float(v)})
                    print(f"   --- stage copy: {os.path.basename(small)}", flush=True)
    except KeyboardInterrupt:
        save_full()
        print(f"Stopped and saved at step {step:,}. Run the same command to continue.", flush=True)
        sys.exit(130)
    atomic_save(FINAL, {"config": model.cfg, "model": model.state_dict(), "step": step,
                        "total_steps": total, "stage": STAGE})
    print(f"\nfinished v5 chat training! ({(time.perf_counter() - t0)/3600:.1f} h) -> {os.path.basename(FINAL)}")


if __name__ == "__main__":
    main()

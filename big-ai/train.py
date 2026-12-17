"""
train.py - teach the brain, on your graphics card.

    python train.py pretrain     stage 1: read Wikipedia + chats, learn English and facts
    python train.py refresh      stage 1b: continue stage 1 on the December 2026 Wikipedia (newer facts)
    python train.py chat         stage 2: learn to answer like an assistant
    python train.py night --steps N  mixed Wikipedia + SCP training
    python train.py chat2             train the new brain to chat
    python train.py speedtest    measure how fast your GPU trains (30 seconds)

Press Ctrl+C any time: progress is saved. Run the same command again to continue.
"""

import argparse
import json
import math
import os
import random
import sys
import tempfile
import time

import torch

from bpe import Tokenizer
from model import DEFAULT_CONFIG, GPT, generate, lr_at

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
STAGE1_FILE = os.path.join(HERE, "brain_stage1.pt")
STAGE1B_FILE = os.path.join(HERE, "brain_stage1b.pt")
BRAIN_FILE = os.path.join(HERE, "brain.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SETTINGS = {
    "pretrain": {"steps": 14000, "batch": 32, "lr": 6e-4, "warmup": 500},
    "refresh":  {"steps": 7000,  "batch": 32, "lr": 3e-4, "warmup": 200},   # ~1 full read of the 2026 text
    "chat":     {"steps": 2500,  "batch": 32, "lr": 1e-4, "warmup": 100},
}

TEST_PROMPTS = {
    "pretrain": ["The capital of France is", "A dog is", "The PlayStation is"],
    "refresh": ["The capital of France is", "ChatGPT is", "The PlayStation 5 is a"],
    "chat": ["<|user|>hey whats up<|bot|>",
             "<|user|>What is the capital of France?<|bot|>",
             "<|user|>Can you explain what a computer is?<|bot|>"],
}


def load_pretrain_tokens(filename="pretrain.bin"):
    with open(os.path.join(DATA, filename), "rb") as f:
        raw = bytearray(f.read())
    data = torch.frombuffer(raw, dtype=torch.int16).to(DEVICE)
    split = int(len(data) * 0.99)
    return data[:split], data[split:]


def pretrain_batch(data, batch, block, generator=None):
    starts = torch.randint(0, len(data) - block - 1, (batch,), device=DEVICE, generator=generator)
    offsets = starts[:, None] + torch.arange(block + 1, device=DEVICE)
    chunk = data[offsets].long()
    return chunk[:, :-1], chunk[:, 1:]


def load_chats(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


def chat_batch(chats, batch, block, pad_id):
    xs, ys = [], []
    for ex in random.sample(chats, batch):
        ids, mask = ex["ids"][:block + 1], ex["mask"][:block + 1]
        x = ids[:-1]
        y = [t if m else -1 for t, m in zip(ids[1:], mask[1:])]   # only learn the ANSWER pieces
        pad = block - len(x)
        xs.append(x + [pad_id] * pad)
        ys.append(y + [-1] * pad)
    return (torch.tensor(xs, device=DEVICE), torch.tensor(ys, device=DEVICE))


def show_samples(model, tok, stage):
    end_id = tok.special_ids["<|end|>"]
    for prompt in TEST_PROMPTS[stage]:
        new, _ = generate(model, tok.encode(prompt), max_new=50, temperature=0.8, stop_ids={end_id})
        shown = prompt.replace("<|user|>", "you: ").replace("<|bot|>", "  ai: ")
        said = tok.decode(new)
        print(f"      {shown}{said.strip() if stage in ('chat', 'chat2') else said}".replace("\n", " "))


def save(path, model, opt, step, stage):
    torch.save({"config": model.cfg, "model": model.state_dict(), "opt": opt.state_dict(),
                "step": step, "stage": stage}, path)


def train(stage):
    tok = Tokenizer.load(os.path.join(DATA, "tokenizer.json"))
    s = SETTINGS[stage]
    out_file = {"pretrain": STAGE1_FILE, "refresh": STAGE1B_FILE, "chat": BRAIN_FILE}[stage]
    step = 0

    if stage == "pretrain":
        cfg = dict(DEFAULT_CONFIG, vocab_size=tok.vocab_size)
        model = GPT(cfg).to(DEVICE)
        train_data, val_data = load_pretrain_tokens()
        print(f"stage 1: {len(train_data) / 1e6:.0f} million pieces of human text to learn from")
    elif stage == "refresh":
        if not os.path.exists(STAGE1_FILE):
            sys.exit("Do stage 1 first:  python train.py pretrain")
        ck = torch.load(STAGE1_FILE, map_location=DEVICE)
        model = GPT(ck["config"]).to(DEVICE)
        model.load_state_dict(ck["model"])            # keeps everything it learned in stage 1
        train_data, val_data = load_pretrain_tokens("pretrain_2026.bin")
        print(f"stage 1b: {len(train_data) / 1e6:.0f} million pieces of the December 2026 Wikipedia")
    else:
        start_file = STAGE1B_FILE if os.path.exists(STAGE1B_FILE) else STAGE1_FILE
        if not os.path.exists(start_file):
            sys.exit("Do stage 1 first:  python train.py pretrain")
        ck = torch.load(start_file, map_location=DEVICE)
        model = GPT(ck["config"]).to(DEVICE)
        model.load_state_dict(ck["model"])
        train_chats, val_chats = load_chats("chat_train.json"), load_chats("chat_val.json")
        print(f"stage 2: starting from {os.path.basename(start_file)}, "
              f"{len(train_chats):,} human-written chats to learn from")

    opt = torch.optim.AdamW(model.parameters(), lr=s["lr"], betas=(0.9, 0.95), weight_decay=0.1)
    if os.path.exists(out_file):
        ck = torch.load(out_file, map_location=DEVICE)
        if ck.get("stage") == stage and ck["step"] < s["steps"]:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            step = ck["step"]
            print(f"continuing from step {step}")
        elif ck.get("stage") == stage:
            print(f"{os.path.basename(out_file)} is already fully trained. Delete it to train again.")
            return

    block = model.cfg["block_size"]
    end_id = tok.special_ids["<|end|>"]

    def get_batch(val=False):
        if stage in ("pretrain", "refresh"):
            return pretrain_batch(val_data if val else train_data, s["batch"], block)
        return chat_batch(val_chats if val else train_chats, s["batch"], block, end_id)

    print(f"brain: {model.count_numbers() / 1e6:.1f} million numbers | {s['steps']} steps | GPU: {DEVICE}\n")
    model.train()
    t0, t_last = time.time(), time.time()
    start_step = step
    try:
        while step < s["steps"]:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, s["steps"], s["lr"], s["warmup"])
            x, y = get_batch()
            _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1

            if step % 50 == 0:
                done = step - start_step
                per_step = (time.time() - t0) / done
                left = (s["steps"] - step) * per_step / 60
                print(f"step {step:6d}/{s['steps']}  error {loss.item():.3f}  "
                      f"({per_step:.2f}s/step, ~{left:.0f} min left)", flush=True)

            if step % 1000 == 0 or step == s["steps"]:
                model.eval()
                with torch.no_grad():
                    val = sum(model(*get_batch(val=True))[1].item() for _ in range(20)) / 20
                model.train()
                print(f"   --- test error on text it never trained on: {val:.3f}")
                show_samples(model, tok, stage)
                save(out_file, model, opt, step, stage)
                print(f"   --- saved to {os.path.basename(out_file)}", flush=True)
    except KeyboardInterrupt:
        print("\nstopped. saving progress...")
        save(out_file, model, opt, step, stage)
        print(f"saved at step {step}. Run the same command again to continue.")
        return
    print(f"\nfinished {stage}! ({(time.time() - t_last) / 60:.0f} min)")


def speedtest():
    tok = Tokenizer.load(os.path.join(DATA, "tokenizer.json"))
    cfg = dict(DEFAULT_CONFIG, vocab_size=tok.vocab_size)
    model = GPT(cfg).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    train_data, _ = load_pretrain_tokens()
    print(f"brain: {model.count_numbers() / 1e6:.1f} million numbers")
    for i in range(25):
        if i == 5:
            torch.cuda.synchronize()
            t0 = time.time()
        x, y = pretrain_batch(train_data, SETTINGS["pretrain"]["batch"], cfg["block_size"])
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    per_step = (time.time() - t0) / 20
    print(f"{per_step:.3f} s per step | GPU memory used: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    for stage, s in SETTINGS.items():
        print(f"{stage}: {s['steps']} steps = about {s['steps'] * per_step / 60:.0f} minutes")



NIGHT_FILE = os.path.join(HERE, "brain_night.pt")
NIGHT_BEST_FILE = os.path.join(HERE, "brain_night_best.pt")
V2_FILE = os.path.join(HERE, "brain_v2.pt")
NIGHT_CORPORA = (("Wikipedia 2021", "pretrain.bin", 0.40),
                 ("Wikipedia 2026", "pretrain_2026.bin", 0.45),
                 ("SCP Wiki", "pretrain_scp.bin", 0.15))
NIGHT_SETTINGS = {"batch": 32, "lr": 2e-4, "warmup": 500}
TEST_PROMPTS["night"] = ["The capital of France is", "ChatGPT is", "SCP-173 is"]
TEST_PROMPTS["chat2"] = TEST_PROMPTS["chat"]


def save_night_checkpoint(path, model, opt, stage, step, total, val_loss):
    # Publish a complete checkpoint so the exam watcher can read it while training continues.
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), delete=False) as file:
        pending = file.name
    try:
        torch.save({"config": model.cfg, "model": model.state_dict(), "opt": opt.state_dict(),
                    "step": step, "stage": stage, "total_steps": total, "val_loss": val_loss}, pending)
        for attempt in range(10):
            try:
                os.replace(pending, path)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.25)
    finally:
        if os.path.exists(pending):
            os.unlink(pending)


def load_night_checkpoint(path, stage):
    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("stage") != stage or "total_steps" not in ck:
        raise ValueError(f"{path} is not a checkpoint from the {stage} run")
    return ck


def train_night_version(stage, steps=None, smoke_dir=None):
    if DEVICE != "cuda":
        raise RuntimeError("The overnight stages require CUDA")
    night = stage == "night"
    s = NIGHT_SETTINGS if night else SETTINGS["chat"]
    if smoke_dir:
        if os.listdir(smoke_dir):
            raise ValueError("The smoke-test directory must be empty")
        out_file = os.path.join(smoke_dir, os.path.basename(NIGHT_FILE))
        best_file = os.path.join(smoke_dir, os.path.basename(NIGHT_BEST_FILE))
    else:
        out_file = NIGHT_FILE if night else V2_FILE
        best_file = NIGHT_BEST_FILE

    best_ck = load_night_checkpoint(best_file, "night") if night else None
    resume = load_night_checkpoint(out_file, stage)
    if best_ck and (resume is None or best_ck["step"] > resume["step"]):
        # A crash can land after publishing the best checkpoint and before publishing the latest.
        resume = best_ck
        # The best file is immutable until a new validation score beats it.
        # Link to a temporary name, then publish the recovered latest checkpoint.
        with tempfile.TemporaryDirectory(dir=os.path.dirname(out_file)) as directory:
            recovered = os.path.join(directory, "recovered.pt")
            os.link(best_file, recovered)
            os.replace(recovered, out_file)
    total = resume["total_steps"] if resume else steps if night else s["steps"]
    if not total or (steps is not None and steps != total):
        raise ValueError("Use --steps for a new night run, or resume with its original step count")
    step = resume["step"] if resume else 0
    if step >= total:
        print(f"{os.path.basename(out_file)} already finished at step {step}")
        return
    config_file = STAGE1B_FILE if night else NIGHT_BEST_FILE
    best_loss = best_ck["val_loss"] if best_ck else float("inf")
    del best_ck

    ck = resume or torch.load(config_file, map_location="cpu", weights_only=True)
    expected_seed_stage = "refresh" if night else "night"
    if not resume and ck.get("stage") != expected_seed_stage:
        raise ValueError(f"Unexpected seed checkpoint stage in {config_file}")
    model = GPT(ck["config"]).to(DEVICE)
    model.load_state_dict(ck["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=s["lr"], betas=(0.9, 0.95), weight_decay=0.1)
    if resume:
        opt.load_state_dict(ck["opt"])
    del ck, resume
    block = model.cfg["block_size"]
    tok = Tokenizer.load(os.path.join(DATA, "tokenizer.json"))
    end_id = tok.special_ids["<|end|>"]

    if night:
        weights = [weight for _, _, weight in NIGHT_CORPORA]
        training, held_out = [], []
        for label, file, weight in NIGHT_CORPORA:
            train_data, val_data = load_pretrain_tokens(file)
            if len(val_data) <= block + 1:
                raise ValueError(f"{file} is too small for 1% validation with this model")
            training.append(train_data)
            held_out.append(val_data)
            print(f"{label}: {weight:.0%} of batches | {len(train_data):,} training "
                  f"and {len(val_data):,} held-out pieces (1%)")

        def get_batch():
            return pretrain_batch(random.choices(training, weights=weights, k=1)[0], s["batch"], block)

        def validate():
            # Reuse the same held-out windows at every checkpoint for comparable scores.
            generator = torch.Generator(device=DEVICE).manual_seed(2026)
            losses = []
            for (label, _, weight), data in zip(NIGHT_CORPORA, held_out):
                count = round(20 * weight)
                mean = sum(model(*pretrain_batch(data, s["batch"], block, generator))[1].item()
                           for _ in range(count)) / count
                print(f"   {label} validation error: {mean:.3f}")
                losses.append(weight * mean)
            return sum(losses)
    else:
        train_chats, val_chats = load_chats("chat_train.json"), load_chats("chat_val.json")

        def get_batch():
            return chat_batch(train_chats, s["batch"], block, end_id)

        def validate():
            return sum(model(*chat_batch(val_chats, s["batch"], block, end_id))[1].item()
                       for _ in range(20)) / 20

    print(f"{stage}: {'resuming at step ' + str(step) if step else 'starting from ' + os.path.basename(config_file)}")
    print(f"brain: {model.count_numbers() / 1e6:.1f} million numbers | {total:,} steps | GPU: {DEVICE}")
    start_step = step
    start_time = time.perf_counter()
    model.train()
    try:
        while step < total:
            if smoke_dir and step == 5:
                torch.cuda.synchronize()
                measured_start = time.perf_counter()
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total, s["lr"], s["warmup"])
            x, y = get_batch()
            _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1

            if smoke_dir and step == 25:
                torch.cuda.synchronize()
                seconds = (time.perf_counter() - measured_start) / 20
                print(f"20-step speed test: {seconds:.6f} seconds per step; "
                      f"suggested night steps = {round(6 * 3600 / seconds)}", flush=True)
            if step % 50 == 0 or step == total:
                error = loss.item()
                if not math.isfinite(error):
                    raise RuntimeError(f"Training error became non-finite at step {step}")
                per_step = (time.perf_counter() - start_time) / (step - start_step)
                print(f"step {step:6d}/{total}  error {error:.3f}  "
                      f"({per_step:.2f}s/step, ~{(total - step) * per_step / 60:.0f} min left)", flush=True)

            if step % 1000 == 0 or step == total:
                model.eval()
                with torch.no_grad():
                    val = validate()
                if not math.isfinite(val):
                    raise RuntimeError(f"Validation error became non-finite at step {step}")
                model.train()
                print(f"   --- test error on text it never trained on: {val:.3f}")
                show_samples(model, tok, stage)
                if night and val < best_loss:
                    save_night_checkpoint(best_file, model, opt, stage, step, total, val)
                    best_loss = val
                    print(f"   --- new best: {os.path.basename(best_file)}")
                save_night_checkpoint(out_file, model, opt, stage, step, total, val)
                print(f"   --- saved to {os.path.basename(out_file)}", flush=True)
    except KeyboardInterrupt:
        if step < total:
            save_night_checkpoint(out_file, model, opt, stage, step, total, None)
            print(f"Stopped at step {step}. Run the same command to continue.", flush=True)
        sys.exit(130)
    print(f"\nfinished {stage}! ({(time.perf_counter() - start_time) / 60:.0f} min)")


# ---------------- v3: practice chats (made by make_practice.py) on top of brain_v2.pt ----------------
V3_FILE = os.path.join(HERE, "brain_v3.pt")
V4_FILE = os.path.join(HERE, "brain_v4.pt")
FINETUNES = {   # stage: start brain -> out brain, on which practice data
    "chat3": {"start": V2_FILE, "start_stage": "chat2", "out": V3_FILE, "tag": "v3", "data": "practice",
              "steps": 5000, "batch": 32, "lr": 1e-4, "warmup": 100, "practice_share": 0.75, "save_every": 500},
    "chat4": {"start": V3_FILE, "start_stage": "chat3", "out": V4_FILE, "tag": "v4", "data": "practice4",
              "steps": 17000, "batch": 32, "lr": 1e-4, "warmup": 200, "practice_share": 0.7, "save_every": 1000},
}
TEST_PROMPTS["chat3"] = TEST_PROMPTS["chat"]
TEST_PROMPTS["chat4"] = TEST_PROMPTS["chat"]


def train_v3(steps=None, stage="chat3"):
    """Practice-chat fine-tune: chat3 = brain_v2.pt -> brain_v3.pt, chat4 = brain_v3.pt -> brain_v4.pt.
    Part of each batch = practice chats, the rest = old human chats (so it doesn't forget).
    Saves a small copy every few hundred steps (brain_v3_step500.pt ...) so the best one can be kept.
    The start brain is only read, never changed."""
    s = FINETUNES[stage]
    V3_FILE, V2_FILE = s["out"], s["start"]          # (local names: out brain, start brain)
    resume = load_night_checkpoint(V3_FILE, stage)
    total = resume["total_steps"] if resume else (steps or s["steps"])
    step = resume["step"] if resume else 0
    if step >= total:
        print(f"brain_v3.pt already finished at step {step}")
        return
    ck = resume or torch.load(V2_FILE, map_location="cpu", weights_only=True)
    if not resume and ck.get("stage") != s["start_stage"]:
        raise ValueError(f"{os.path.basename(V2_FILE)} is not the finished {s['start_stage']} brain")
    model = GPT(ck["config"]).to(DEVICE)
    model.load_state_dict(ck["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=s["lr"], betas=(0.9, 0.95), weight_decay=0.1)
    if resume:
        opt.load_state_dict(ck["opt"])
    del ck, resume
    block = model.cfg["block_size"]
    tok = Tokenizer.load(os.path.join(DATA, "tokenizer.json"))
    end_id = tok.special_ids["<|end|>"]
    practice, practice_val = load_chats(s["data"] + "_train.json"), load_chats(s["data"] + "_val.json")
    old, old_val = load_chats("chat_train.json"), load_chats("chat_val.json")
    n_new = round(s["batch"] * s["practice_share"])
    print(f"practice chats: {len(practice):,} | old chats: {len(old):,} | "
          f"each batch = {n_new} practice + {s['batch'] - n_new} old")

    def mixed_batch(a, b):
        x1, y1 = chat_batch(a, n_new, block, end_id)
        x2, y2 = chat_batch(b, s["batch"] - n_new, block, end_id)
        return torch.cat([x1, x2]), torch.cat([y1, y2])

    def validate():
        random.seed(2026)                       # same held-out chats every time -> comparable numbers
        p = sum(model(*chat_batch(practice_val, s["batch"], block, end_id))[1].item() for _ in range(10)) / 10
        o = sum(model(*chat_batch(old_val, s["batch"], block, end_id))[1].item() for _ in range(10)) / 10
        random.seed()
        print(f"   practice validation error: {p:.3f} | old chats validation error: {o:.3f}")
        return 0.5 * p + 0.5 * o

    print(f"{stage}: {'resuming at step ' + str(step) if step else 'starting from ' + os.path.basename(V2_FILE)}")
    print(f"brain: {model.count_numbers() / 1e6:.1f} million numbers | {total:,} steps | GPU: {DEVICE}")
    start_step, start_time = step, time.perf_counter()
    model.train()
    try:
        while step < total:
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total, s["lr"], s["warmup"])
            _, loss = model(*mixed_batch(practice, old))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 50 == 0 or step == total:
                error = loss.item()
                if not math.isfinite(error):
                    raise RuntimeError(f"Training error became non-finite at step {step}")
                per_step = (time.perf_counter() - start_time) / (step - start_step)
                print(f"step {step:6d}/{total}  error {error:.3f}  "
                      f"({per_step:.2f}s/step, ~{(total - step) * per_step / 60:.0f} min left)", flush=True)
            if step % s["save_every"] == 0 or step == total:
                model.eval()
                with torch.no_grad():
                    val = validate()
                model.train()
                print(f"   --- test error on chats it never trained on: {val:.3f}")
                show_samples(model, tok, stage)
                small = os.path.join(HERE, f"brain_{s['tag']}_step{step}.pt")
                torch.save({"config": model.cfg, "model": model.state_dict(), "stage": stage,
                            "step": step, "total_steps": total, "val_loss": val}, small)
                save_night_checkpoint(V3_FILE, model, opt, stage, step, total, val)
                print(f"   --- saved to {os.path.basename(V3_FILE)} and {os.path.basename(small)}", flush=True)
    except KeyboardInterrupt:
        if step < total:
            save_night_checkpoint(V3_FILE, model, opt, stage, step, total, None)
            print(f"Stopped at step {step}. Run the same command to continue.", flush=True)
        sys.exit(130)
    print(f"\nfinished {stage}! ({(time.perf_counter() - start_time) / 60:.0f} min)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in FINETUNES:
        p = argparse.ArgumentParser()
        p.add_argument("--steps", type=int)
        train_v3(p.parse_args(sys.argv[2:]).steps, stage=sys.argv[1])
        sys.exit(0)
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode in ("pretrain", "refresh", "chat"):
        train(mode)
    elif mode in ("night", "chat2"):
        parser = argparse.ArgumentParser()
        if mode == "night":
            parser.add_argument("--steps", type=int)
            parser.add_argument("--smoke-dir")
        args = parser.parse_args(sys.argv[2:])
        if mode == "night":
            if args.steps is not None and args.steps < 1:
                parser.error("--steps must be positive")
            if args.smoke_dir and args.steps != 30:
                parser.error("Use --steps 30 with --smoke-dir")
            train_night_version(mode, args.steps, args.smoke_dir)
        else:
            train_night_version(mode)
    elif mode == "speedtest":
        speedtest()
    else:
        print(__doc__)

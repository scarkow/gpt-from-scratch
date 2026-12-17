"""
model.py - the brain design: a small TRANSFORMER (the "T" in GPT).

Same building blocks as ChatGPT and Claude, just much smaller:
    1. token embeddings     each word-piece ID -> a row of numbers   (like tiny AI's table E)
    2. position embeddings  "this piece is 1st, 2nd, 3rd..."
    3. N blocks, each with:
         attention  -> every piece looks back at earlier pieces and pulls in what matters
         MLP        -> thinks about what it gathered (where most facts get stored)
    4. output layer -> a score for every possible next piece

PyTorch here is only the math tool (multiply big tables fast on the graphics card).
It comes with NO knowledge: every number starts random.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_CONFIG = {
    "vocab_size": 8192,
    "block_size": 384,   # how many pieces it can look at at once (its "context window")
    "n_layer": 8,        # how many blocks stacked
    "n_head": 8,         # attention heads per block (each looks for different things)
    "n_embd": 512,       # numbers per piece inside the brain
    "dropout": 0.1,
}


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg["n_head"]
        self.qkv = nn.Linear(cfg["n_embd"], 3 * cfg["n_embd"])
        self.proj = nn.Linear(cfg["n_embd"], cfg["n_embd"])
        self.dropout = cfg["dropout"]

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        # each piece can only look at pieces BEFORE it (it can't peek at the future)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg["n_embd"])
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg["n_embd"])
        self.mlp = nn.Sequential(
            nn.Linear(cfg["n_embd"], 4 * cfg["n_embd"]),
            nn.GELU(),
            nn.Linear(4 * cfg["n_embd"], cfg["n_embd"]),
            nn.Dropout(cfg["dropout"]),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["n_embd"])
        self.pos_emb = nn.Embedding(cfg["block_size"], cfg["n_embd"])
        self.drop = nn.Dropout(cfg["dropout"])
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg["n_layer"])])
        self.ln_f = nn.LayerNorm(cfg["n_embd"])
        self.head = nn.Linear(cfg["n_embd"], cfg["vocab_size"], bias=False)
        self.head.weight = self.tok_emb.weight   # input and output share the same word table
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def count_numbers(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            # targets of -1 = "don't learn from this position"
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
        return logits, loss

    @torch.no_grad()
    def next_chances(self, ids, temperature=1.0):
        """Chances for the next piece, given a list of piece IDs."""
        ids = ids[-self.cfg["block_size"]:]
        x = torch.tensor([ids], dtype=torch.long, device=self.head.weight.device)
        logits, _ = self(x)
        return F.softmax(logits[0, -1] / max(temperature, 1e-5), dim=-1)


@torch.no_grad()
def generate(model, prompt_ids, max_new=120, temperature=0.8, top_k=40, stop_ids=(), repeat_penalty=1.0,
             no_repeat=0):
    """The talk loop: get chances, pick a piece (with some randomness), add it, repeat.
    repeat_penalty > 1 makes pieces it used recently less likely (stops "the the the" loops).
    no_repeat = N > 0: it may not write the same N pieces in a row twice in its own answer
    (stops "James is 170 cm tall. James is 170 cm tall..."). Copying from YOUR message is still allowed.
    Returns (new piece IDs, how sure it was on average)."""
    was_training = model.training
    model.eval()
    ids = list(prompt_ids)
    new, sure = [], []
    for _ in range(max_new):
        raw = model.next_chances(ids, 1.0)                     # its real chances
        if repeat_penalty != 1.0 and new:
            recent = torch.tensor(sorted(set(new[-60:])), device=raw.device)
            raw = raw.clone()
            raw[recent] = raw[recent] / repeat_penalty         # already said it? less likely now
            raw = raw / raw.sum()
        if no_repeat > 0 and len(new) >= no_repeat:
            tail = tuple(new[-(no_repeat - 1):]) if no_repeat > 1 else ()
            banned = {new[i + no_repeat - 1] for i in range(len(new) - no_repeat + 1)
                      if tuple(new[i:i + no_repeat - 1]) == tail}
            banned -= set(stop_ids)                            # always allowed to stop
            if banned:
                raw = raw.clone()
                raw[torch.tensor(sorted(banned), device=raw.device)] = 0.0
                if raw.sum() <= 0:
                    break
                raw = raw / raw.sum()
        top_raw, top_ids = torch.topk(raw, top_k)              # only consider the top_k best guesses
        if temperature <= 0:                                   # temp 0 = always its single best guess
            pick = 0                                           # (topk is sorted, so 0 is the best)
        else:                                                  # temperature: <1 = safer, >1 = wilder
            spiced = torch.softmax(torch.log(top_raw) / temperature, dim=-1)  # done in log space so tiny
            pick = torch.multinomial(spiced, 1).item()                        # chances never become 0/0
        next_id = top_ids[pick].item()
        sure.append(top_raw[pick].item())
        if next_id in stop_ids:
            break
        ids.append(next_id)
        new.append(next_id)
    if was_training:
        model.train()
    return new, (sum(sure) / len(sure) if sure else 0.0)


def lr_at(step, max_steps, peak, warmup):
    """Learning speed: warm up, then slowly cool down (cosine)."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

"""transformer_bench.py -- PyTorch reference for goosenn.metl.

Trains the same small causal language model as goosenn's
benchmarks/transformer_bench.py and as goosenn.metl:
embedding, one causal pre-norm TransformerBlock (tanh GELU), tied output
projection, causal LM loss, Adam.

To compare the two implementations step by step, both start from the same
deterministic weights: a shared LCG (state = state*1664525 + 1013904223 mod
2^32) drives Xavier-uniform Linear weights, zero biases, LayerNorm gamma 1 /
beta 0, and embedding uniform in [-0.02, 0.02].

Run in the same Linux ARM64 VM as the Metal binary:
  python3 transformer_bench.py
"""
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

V = 32
D = 32
F_DIM = 64
H = 2
B = 4
T = 16
STEPS = 100
LR = 0.003


class CausalAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.wq = nn.Linear(D, D)
        self.wk = nn.Linear(D, D)
        self.wv = nn.Linear(D, D)
        self.wo = nn.Linear(D, D)
        self.dh = D // H

    def forward(self, x):
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, H, self.dh).transpose(1, 2)
        k = self.wk(x).view(b, t, H, self.dh).transpose(1, 2)
        v = self.wv(x).view(b, t, H, self.dh).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, -1.0e9)
        probs = torch.softmax(scores, dim=-1)
        out = probs @ v
        out = out.transpose(1, 2).contiguous().view(b, t, D)
        return self.wo(out)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D, eps=1e-5)
        self.att = CausalAttention()
        self.ln2 = nn.LayerNorm(D, eps=1e-5)
        self.fc1 = nn.Linear(D, F_DIM)
        self.fc2 = nn.Linear(F_DIM, D)

    def forward(self, x):
        h = x + self.att(self.ln1(x))
        return h + self.fc2(F.gelu(self.fc1(self.ln2(h)), approximate="tanh"))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.block = Block()
        self.bias = nn.Parameter(torch.zeros(V))

    def forward(self, ids):
        h = self.block(self.emb(ids))
        return h @ self.emb.weight.t() + self.bias


class LCG:
    def __init__(self):
        self.state = 1

    def uniform(self, shape, lo, hi):
        out = []
        for _ in range(math.prod(shape)):
            self.state = (self.state * 1664525 + 1013904223) & 0xFFFFFFFF
            u = torch.tensor(self.state, dtype=torch.float32) / 4294967296.0
            out.append(lo + (hi - lo) * u)
        return torch.stack(out).view(shape).clone()

    def const(self, shape, v):
        return torch.full(shape, v, dtype=torch.float32)


def init_matching(model):
    # Same order and bounds as goosenn.metl init_model().
    r = LCG()
    with torch.no_grad():
        model.emb.weight.copy_(r.uniform((V, D), -0.02, 0.02))
        model.bias.copy_(r.const((V,), 0.0))
        b = model.block
        b.ln1.weight.copy_(r.const((D,), 1.0))
        b.ln1.bias.copy_(r.const((D,), 0.0))
        for lin in (b.att.wq, b.att.wk, b.att.wv, b.att.wo):
            lim = math.sqrt(6.0 / (D + D))
            lin.weight.copy_(r.uniform((D, D), -lim, lim))
            lin.bias.copy_(r.const((D,), 0.0))
        b.ln2.weight.copy_(r.const((D,), 1.0))
        b.ln2.bias.copy_(r.const((D,), 0.0))
        for lin, fan in ((b.fc1, D + F_DIM), (b.fc2, F_DIM + D)):
            lim = math.sqrt(6.0 / fan)
            lin.weight.copy_(r.uniform((lin.weight.shape), -lim, lim))
            lin.bias.copy_(r.const((lin.bias.shape), 0.0))


def main():
    torch.manual_seed(1)
    torch.set_num_threads(1)

    ids = torch.tensor(
        [[(b * 7 + t * 3) % V for t in range(T)] for b in range(B)],
        dtype=torch.long,
    )

    model = Net()
    init_matching(model)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    nparams = sum(p.numel() for p in model.parameters())

    first_loss = 0.0
    mid_loss = 0.0
    last_loss = 0.0
    t0 = time.perf_counter()
    for step in range(STEPS):
        logits = model(ids)
        loss = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, V),
            ids[:, 1:].reshape(-1),
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        last_loss = loss.item()
        if step == 0:
            first_loss = last_loss
        if step == 50:
            mid_loss = last_loss
    ms = (time.perf_counter() - t0) * 1000.0

    print("pytorch transformer_bench")
    print(f"parameters: {nparams}")
    print(f"steps: {STEPS}")
    print(f"loss first micro: {round(first_loss * 1e6)}")
    print(f"loss step50 micro: {round(mid_loss * 1e6)}")
    print(f"loss last micro: {round(last_loss * 1e6)}")
    print(f"time ns: {round(ms * 1e6)}")
    print(f"ms per step micro: {round(ms / STEPS * 1000)}")


if __name__ == "__main__":
    main()

import json
from collections import Counter
from time import perf_counter

import numpy as np

from .data import CACHE, records
from .features import normalize
from .quiz import labels

OUT = CACHE / "controlled"
NAMES = labels()


def dev(source):
    return [r for r in records(source) if r["split"] in ("train", "validation")]


def assignments():
    rows = dev("cmd") + dev("saraga")
    leads = sorted({r["artist"] for r in rows})
    key = "mbid"
    if len({r[key] for r in rows}) != len(
        {(r[key], r["artist"], r["raga"]) for r in rows}
    ):
        raise ValueError("Conflicting recording credits")
    design = np.zeros((len(leads), 42))
    for r in dev("cmd"):
        design[leads.index(r["artist"]), NAMES.index(r["raga"])] += 1
    for r in dev("saraga"):
        i = leads.index(r["artist"])
        design[i, 40] += 1
        design[i, 41] += r["mbid"] in {s["mbid"] for s in dev("cmd")}
    rng = np.random.default_rng(274)
    folds = rng.integers(3, size=(12000, len(leads)))
    count = np.stack([(folds == k) @ design for k in range(3)], axis=1)
    cost = count[:, :, :40].var(1).mean(1) + count[:, :, 40:].var(1).sum(1)
    cost += 1e5 * (count[:, :, :40] == design.sum(0)[:40]).any(axis=(1, 2))
    best = folds[cost.argmin()]
    return dict(zip(leads, map(int, best)))


def contours(rows):
    for row in rows:
        with np.load(CACHE / "cmd" / (row["mbid"] + ".npz")) as d:
            yield normalize(d["hz"], float(d["tonic"])).astype("f")


def train(fold, rows, phrase, steps=4800, suffix=""):
    import torch
    from torch import nn

    from .temporal import forward, network

    torch.manual_seed(671 + fold)
    torch.set_float32_matmul_precision("high")
    net = network(True)
    if phrase:
        net = nn.ModuleList(
            [
                *net[:-3],
                nn.Conv1d(160, 160, 5, padding=4, dilation=2),
                nn.BatchNorm1d(160),
                nn.GELU(),
                nn.Conv1d(160, 192, 5, padding=8, dilation=4),
                nn.BatchNorm1d(192),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(192, 41),
            ]
        )
    net = net.cuda()
    data = list(contours(rows))
    sizes = torch.tensor(list(map(len, data)), device="cuda")
    offsets = sizes.cumsum(0) - sizes
    pitches = torch.tensor(np.concatenate(data), device="cuda")
    y = torch.tensor([NAMES.index(r["raga"]) for r in rows], device="cuda")
    shifts = torch.tensor([-500, 500, -500, 500, 200, -200, -300, 300], device="cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, steps, pct_start=0.12)
    pos = torch.arange(768, device="cuda")
    gen = torch.Generator("cuda").manual_seed(6752 + fold)

    def rand(*shape):
        return torch.rand(*shape, device="cuda", generator=gen)

    for step in range(steps):
        ids = (rand(96) * len(rows)).long()
        rate = 2.5 + 1.25 * rand(96, 1)
        start = rand(96, 1) * (sizes[ids, None] - 768 * rate).clamp_min(0)
        ix = torch.minimum((start + pos * rate).long(), sizes[ids, None] - 1)
        w = pitches[offsets[ids, None] + ix]
        w = (
            w
            + torch.randn(96, 1, device="cuda", generator=gen) * 10
            + torch.randn(96, 768, device="cuda", generator=gen) * 5
        )
        moved = rand(96) < 0.2
        target = torch.where(moved, 40, y[ids])
        w = w + (moved * shifts[(rand(96) * 8).long()])[:, None]
        seq = torch.where(w.isfinite(), torch.round(w / 25).long() % 48, 48)
        opt.zero_grad(set_to_none=True)
        logits = forward(net, seq)
        loss = nn.functional.cross_entropy(logits, target, label_smoothing=0.03)
        loss.backward()
        opt.step()
        sched.step()
        if step % 1200 == 1199:
            print(fold, phrase, step + 1, float(loss.detach()), flush=True)
    net.eval()
    torch.jit.trace(net_for_export(net), seq[:2]).save(
        str(OUT / f"net-{fold}-{int(phrase)}{suffix}.pt")
    )


def net_for_export(net):
    from torch import nn

    from .temporal import forward

    class Wrapped(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = net

        def forward(self, x):
            return forward(self.layers, x)

    return Wrapped().eval()


def main():
    OUT.mkdir(exist_ok=True)
    assignment = assignments()
    (OUT / "folds.json").write_text(json.dumps(assignment, indent=2) + "\n")
    for s in ["cmd", "saraga"]:
        print(s, Counter(assignment[r["artist"]] for r in dev(s)), flush=True)
    for phrase in [False, True]:
        for fold in range(3):
            rows = [r for r in dev("cmd") if assignment[r["artist"]] != fold]
            if len({r["raga"] for r in rows}) != 40:
                raise ValueError("Missing label")
            start = perf_counter()
            train(fold, rows, phrase)
            print("seconds", perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()

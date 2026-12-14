import argparse
import json

import numpy as np
import torch
from torch import nn

from .data import CACHE, CONFIG, FPS, records
from .features import normalize
from .quiz import labels
from .search import report
from .windows import cmd_windows


def network(joint=False):
    blocks = [nn.Embedding(49, 48, padding_idx=48)]
    for i, (cin, cout, stride) in enumerate(
        [(48, 64, 2), (64, 96, 2), (96, 128, 2), (128, 160, 2)]
    ):
        blocks.extend(
            [
                nn.Conv1d(cin, cout, 5, stride, padding=2, bias=False),
                nn.BatchNorm1d(cout),
                nn.GELU(),
                nn.Dropout(0.12),
            ]
        )
    blocks.extend(
        [nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(160, 41 if joint else 40)]
    )
    return nn.ModuleList(blocks)


def forward(net, indices):
    x = net[0](indices).transpose(1, 2)
    for layer in list(net)[1:]:
        x = layer(x)
    return x


def encode(c):
    return np.where(np.isfinite(c), np.rint(c / 25) % 48, 48).astype("int64")


def corpus():
    pitches = []
    y = []
    names = labels()
    for row in records("cmd"):
        if row["split"] != "train":
            continue
        with np.load(CACHE / "cmd" / (row["mbid"] + ".npz")) as d:
            pitches.append(normalize(d["hz"], float(d["tonic"])).astype("f"))
        y.append(names.index(row["raga"]))
    return np.concatenate(pitches), np.array(list(map(len, pitches))), np.array(y)


def batches(state, rng, count, joint=False):
    pitch, lengths, y = state
    indices = rng.integers(0, len(y), count)
    step = rng.uniform(2.5, 3.75, (count, 1))
    start = rng.random((count, 1)) * (lengths[indices, None] - 768 * step)
    offsets = np.cumsum(lengths) - lengths
    pos = offsets[indices, None] + start + np.arange(768) * step
    windows = (
        pitch[pos.astype(int)]
        + rng.normal(0, 10, (count, 1))
        + rng.normal(0, 5, pos.shape)
    )
    target = y[indices]
    if joint:
        moved = rng.random(count) < 0.2
        target[moved] = 40
        windows[moved] += rng.choice(
            [-500, 500, -500, 500, 200, -200, -300, 300], size=(moved.sum(), 1)
        )
    return encode(windows), target


@torch.no_grad()
def predict(net, seq, device):
    net.eval()
    parts = []
    for a in range(0, len(seq), 64):
        x = torch.as_tensor(seq[a : a + 64], device=device)
        parts.append(forward(net, x).cpu().numpy())
    return np.vstack(parts)


def dev():
    x = []
    y = []
    k = []
    g = []
    names = labels()
    for row in records("cmd"):
        if row["split"] != "validation":
            continue
        for kind, c in cmd_windows(row):
            if kind == "full":
                c = c[: round(FPS * 180)]
            x.append(encode(c[::3]))
            k.append(kind)
            y.append(names.index(row["raga"]))
            g.append(row["mbid"])
    return x, np.array(y), np.array(k), np.array(g)


def devscores(net, validation, device):
    x, _y, _k, _g = validation
    z = np.zeros((len(x), net[-1].out_features))
    for length in set(map(len, x)):
        idx = [i for i, q in enumerate(x) if len(q) == length]
        if len(idx) < 10:
            continue
        z[idx] = predict(net, np.stack([x[i] for i in idx]), device)
    for i in np.flatnonzero(~z.any(axis=1)):
        z[i] = predict(net, x[i][None], device)[0]
    return z


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--joint", action="store_true")
    joint = parser.parse_args().joint
    name = "joint" if joint else "temporal"
    torch.set_num_threads(4)
    torch.manual_seed(646)
    rng = np.random.default_rng(646)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    net = network(joint).to(device)
    state = corpus()
    validation = dev()
    print(device, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    steps = 4800 if joint else 2400
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, steps, pct_start=0.12)
    ledger = {}
    for it in range(1, steps + 1):
        net.train()
        x, y = batches(state, rng, 96, joint)
        opt.zero_grad()
        z = forward(net, torch.as_tensor(x, device=device))
        loss = nn.functional.cross_entropy(
            z, torch.as_tensor(y, device=device), label_smoothing=0.03
        )
        loss.backward()
        opt.step()
        sched.step()
        if it % 100 == 0:
            print(it, float(loss.detach().cpu()), flush=True)
        if it % 600 == 0:
            z = devscores(net, validation, device)
            ledger[it] = report(z[:, :40], *validation[1:])
            ledger[it]["first180"] = ledger[it].pop("full")
            print(ledger[it], flush=True)
            torch.save(net.state_dict(), CACHE / f"{name}-{it}.pt")
            np.save(CACHE / f"{name}-dev-{it}.npy", z)
            (CONFIG / f"{name}.json").write_text(json.dumps(ledger, indent=2) + "\n")


if __name__ == "__main__":
    main()

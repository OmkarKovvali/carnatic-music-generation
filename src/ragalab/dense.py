import json

import numpy as np
import torch
from torch import nn

from .data import CACHE, CONFIG
from .search import report, transform
from .windows import arrays


def fit(family, power, width, seed, data):
    x, y, v, w, a, b = data
    torch.manual_seed(seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    u = transform(x, power, family)
    p = transform(v, power, family)
    center = u.mean(0)
    scale = np.maximum(u.std(0), 0.0004) ** (-0.45)
    train = torch.as_tensor((u - center) * scale, device=device)
    valid = torch.as_tensor((p - center) * scale, device=device)
    target = torch.as_tensor(y, device=device)
    model = nn.Sequential(
        nn.Dropout(0.25),
        nn.Linear(train.shape[-1], width, bias=False),
        nn.BatchNorm1d(width),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(width, 40),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, 1000, pct_start=0.15)
    ledger = []
    for it in range(1, 1001):
        model.train()
        idx = torch.randint(len(u), (192,), device=device)
        z = model(train[idx])
        loss = nn.functional.cross_entropy(z, target[idx], label_smoothing=0.03)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it in (250, 500, 1000):
            model.eval()
            with torch.no_grad():
                logits = model(valid).cpu().numpy()
            result = dict(
                family=family,
                power=power,
                width=width,
                steps=it,
                **report(logits, w, a, b),
            )
            print(*result.values(), flush=True)
            ledger.append(result)
            fc, norm, out = model[1], model[2], model[-1]
            with torch.no_grad():
                multiplier = norm.weight / torch.sqrt(norm.running_var + norm.eps)
                weights = (multiplier[:, None] * fc.weight).T.cpu().numpy() * scale[
                    :, None
                ]
                bias = (
                    norm.bias - multiplier * norm.running_mean
                ).cpu().numpy() - center @ weights
                np.savez(
                    CACHE / f"mlp-{family}-{power}-{width}-{it}.npz",
                    weights=weights,
                    bias=bias,
                    out=out.weight.T.cpu().numpy(),
                    intercept=out.bias.cpu().numpy(),
                    logits=logits,
                )
    return ledger


def main():
    torch.set_num_threads(4)
    x, y, _, _ = arrays("train")
    v, w, a, b = arrays("validation")
    table = []
    for family, power, width in [
        ("shapes", 1.0, 256),
        ("context", 0.6, 256),
        ("shapes", 0.6, 512),
    ]:
        table += fit(family, power, width, 177, (x, y, v, w, a, b))
        (CONFIG / "dense.json").write_text(json.dumps(table, indent=2) + "\n")


if __name__ == "__main__":
    main()

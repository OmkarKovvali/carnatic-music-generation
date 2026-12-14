import json

import numpy as np
import torch

from .controlled import NAMES, OUT, assignments, contours, dev
from .data import CACHE, CONFIG, FPS
from .features import features
from .listener import encode
from .newclass import halves
from .project import unit
from .search import transform


def embedding(net, c):
    x = torch.as_tensor(encode(c[::3])[None], device="cuda")
    for name, layer in net.layers.named_children():
        if name == "26":
            break
        x = layer(x)
        if name == "0":
            x = x.transpose(1, 2)
    return x[0].cpu().numpy()


def similarity(a, b, choices):
    center = a[choices].mean((1, 2))
    prototypes = unit(a[choices].mean(2) - center[:, None])
    queries = unit(b[None] - center[:, None])
    return queries @ prototypes.transpose(0, 2, 1)


@torch.inference_mode()
def main():
    rows = dev("cmd")
    y = np.array([NAMES.index(r["raga"]) for r in rows])
    assignment = assignments()
    fold = np.array([assignment[r["artist"]] for r in rows])
    regions = halves()
    group = regions[y]
    bank = list(contours(rows))

    def shape(c):
        return (
            features(c) if np.isfinite(c).sum() >= 1.5 * FPS else np.zeros(10800, "f")
        )

    hard = {
        s: unit(
            transform(
                np.stack([shape(c[: round(s * FPS)]) for c in bank]), 1.0, "shapes"
            )
        )
        for s in (30, 90)
    }
    full = unit(
        transform(
            np.stack(
                [
                    np.load(CACHE / "windows" / (r["mbid"] + ".npz"))["x"][0]
                    for r in rows
                ]
            ),
            1.0,
            "shapes",
        )
    )
    scores = {}
    rng = np.random.default_rng(472)
    for f in range(3):
        for side in (0, 1):
            net = torch.jit.load(str(OUT / f"net-{f}-1-reserve{side}.pt")).eval()
            test = np.flatnonzero((fold == f) & (group == side))
            train = np.flatnonzero((fold != f) & (group == side))
            classes = np.flatnonzero(regions == side)
            embed = np.stack([embedding(net, bank[i]) for i in train])
            draws = {}
            for size in [1, 3]:
                draws[size] = np.stack(
                    [
                        np.stack(
                            [
                                rng.choice(
                                    np.flatnonzero(y[train] == c), size, replace=False
                                )
                                for _ in range(25)
                            ]
                        )
                        for c in classes
                    ],
                    axis=1,
                )
            for sec in (30, 90):
                v = np.stack(
                    [embedding(net, bank[i][: round(sec * FPS)]) for i in test]
                )
                for size, choices in draws.items():
                    motion = similarity(full[train], hard[sec][test], choices)
                    neural = similarity(embed, v, choices)
                    for name, g in [
                        ("motion", motion),
                        ("encoder", neural),
                        ("combined", motion + neural),
                    ]:
                        key = f"{name}/{sec}/{size}"
                        pred = scores.setdefault(key, np.full((25, len(y)), -1))
                        pred[:, test] = classes[g.argmax(2)]
            print("finished", f, side, flush=True)
    result = {}
    for key, p in scores.items():
        assert (p >= 0).all()
        acc = (p == y).mean(1)
        f1 = [
            np.mean(
                [
                    2
                    * np.sum((row == k) & (y == k))
                    / (np.sum(row == k) + np.sum(y == k))
                    for k in range(40)
                ]
            )
            for row in p
        ]
        result[key] = {
            "accuracy": float(acc.mean()),
            "draw_sd": float(acc.std()),
            "macro_f1": float(np.mean(f1)),
        }
    (CONFIG / "transfer.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

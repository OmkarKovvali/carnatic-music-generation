import json

import numpy as np
import torch

from .controlled import NAMES, OUT, assignments, contours, dev
from .ctrlscore import raw
from .data import CACHE, CONFIG
from .drone import GRID, learn
from .features import features, normalize
from .newclass import halves
from .project import unit
from .search import transform
from .transfer import embedding, similarity


@torch.inference_mode()
def main():
    cmd, queries = dev("cmd"), dev("saraga")
    bank = list(contours(cmd))
    groups = assignments()
    split = halves()
    y = np.array([NAMES.index(r["raga"]) for r in queries])
    source = np.array([NAMES.index(r["raga"]) for r in cmd])
    held = np.array([groups[r["artist"]] for r in queries])
    fold = np.array([groups[r["artist"]] for r in cmd])
    support = unit(
        transform(
            np.stack(
                [np.load(CACHE / "windows" / (r["mbid"] + ".npz"))["x"][0] for r in cmd]
            ),
            1.0,
            "shapes",
        )
    )
    rng = np.random.default_rng(472)
    scores = {}
    for f in range(3):
        for side in (0, 1):
            net = torch.jit.load(str(OUT / f"net-{f}-1-reserve{side}.pt")).eval()
            test = np.flatnonzero((held == f) & (split[y] == side))
            train = np.flatnonzero((fold != f) & (split[source] == side))
            fit = [
                (raw(queries[i], sec)["drone"], float(queries[i]["tonic"]))
                for i in np.flatnonzero((held != f) & (split[y] != side))
                for sec in [30, 90]
            ]
            tonic = learn(
                np.stack([x for x, t in fit]), np.array([t for x, t in fit]), 20
            )
            classes = np.flatnonzero(split == side)
            embed = np.stack([embedding(net, bank[i]) for i in train])
            draws = {}
            for size in [1, 3]:
                draws[size] = np.stack(
                    [
                        np.stack(
                            [
                                rng.choice(
                                    np.flatnonzero(source[train] == c),
                                    size,
                                    replace=False,
                                )
                                for _ in range(25)
                            ]
                        )
                        for c in classes
                    ],
                    axis=1,
                )
            if not len(test):
                continue
            for sec in (30, 90):
                d = [raw(queries[i], sec) for i in test]
                for policy in ["initial", "acoustic", "annotated"]:

                    def key(item, ref, method=policy, weights=tonic):
                        if method == "initial":
                            return float(item["sa"])
                        if method == "annotated":
                            return float(ref)
                        return GRID[(item["drone"] @ weights).argmax()]

                    tracks = [
                        normalize(item["hz"], key(item, queries[i]["tonic"]))
                        for item, i in zip(d, test, strict=True)
                    ]
                    contours_test = np.stack([embedding(net, c) for c in tracks])
                    shape = unit(
                        transform(
                            np.stack([features(c) for c in tracks]), 1.0, "shapes"
                        )
                    )
                    for size, choices in draws.items():
                        motion = similarity(support[train], shape, choices)
                        neural = similarity(embed, contours_test, choices)
                        for name, g in [
                            ("motion", motion),
                            ("encoder", neural),
                            ("combined", motion + neural),
                        ]:
                            tag = f"{policy}/{name}/{sec}/{size}"
                            scores.setdefault(tag, np.full((25, len(y)), -1))[
                                :, test
                            ] = classes[g.argmax(2)]
    result = {}
    for tag, p in scores.items():
        if np.any(p < 0):
            raise ValueError(tag)
        acc = (p == y).mean(1)
        f1 = [
            np.mean(
                [
                    2
                    * np.sum((row == k) & (y == k))
                    / (np.sum(row == k) + np.sum(y == k))
                    for k in np.unique(y)
                ]
            )
            for row in p
        ]
        result[tag] = {
            "accuracy": float(acc.mean()),
            "draw_sd": float(acc.std()),
            "macro_f1": float(np.mean(f1)),
        }
    (CONFIG / "raw-transfer.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

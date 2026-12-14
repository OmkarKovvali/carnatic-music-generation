import json

import numpy as np

from .controlled import NAMES, assignments, contours, dev
from .data import CACHE, CONFIG, FPS
from .features import features
from .project import unit
from .search import transform


def evaluate():
    rows = dev("cmd")
    y = np.array([NAMES.index(r["raga"]) for r in rows])
    by_artist = assignments()
    folds = np.array([by_artist[r["artist"]] for r in rows])
    train = np.stack(
        [np.load(CACHE / "windows" / (r["mbid"] + ".npz"))["x"][0] for r in rows]
    )

    def reps(x):
        return [
            unit(x[:, :240]),
            unit(x[:, 2112:4992]),
            unit(transform(x, 1.0, "shapes")),
        ]

    reference = reps(train)
    rng = np.random.default_rng(6209)
    banks = {}
    for fold in range(3):
        for size in [1, 3]:
            indices = []
            for label in range(40):
                candidates = np.flatnonzero((folds != fold) & (y == label))
                if len(candidates) < size:
                    raise ValueError((fold, label, len(candidates)))
                indices.append(
                    np.stack(
                        [rng.choice(candidates, size, replace=False) for _ in range(25)]
                    )
                )
            banks[fold, size] = np.stack(indices, axis=1)
    stats = {}
    for sec in [30, 90]:
        test = []
        for c in contours(rows):
            try:
                test.append(features(c[: round(sec * FPS)]))
            except ValueError:
                test.append(np.zeros(10800, "f"))
        for name, probe, anchor in zip(
            ["histogram", "delayed", "motion"], reps(np.stack(test)), reference
        ):
            for count in (1, 3):
                pred = np.full((25, len(y)), -1)
                for fold in range(3):
                    scores = probe[folds == fold] @ anchor.T
                    pred[:, folds == fold] = (
                        scores[:, banks[fold, count]].mean(-1).argmax(2).T
                    )
                pred[:, ~probe.any(1)] = -1
                hits = (pred == y).sum(1) / len(y)
                scores = []
                for p in pred:
                    scores.append(
                        np.mean(
                            [
                                2
                                * np.sum((p == c) & (y == c))
                                / (np.sum(y == c) + np.sum(p == c))
                                for c in range(40)
                            ]
                        )
                    )
                stats[f"{name}/{sec}/{count}"] = {
                    "accuracy": float(hits.mean()),
                    "draw_sd": float(hits.std()),
                    "macro_f1": float(np.mean(scores)),
                }
    (CONFIG / "fewshot.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    evaluate()

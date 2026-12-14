import json
from collections import Counter

import numpy as np

from .controlled import NAMES, OUT, assignments
from .data import CONFIG


def interval(values):
    return np.quantile(values, [0.025, 0.975]).round(5).tolist()


def measure(rows, names):
    y = np.array([r["y"] for r in rows])
    classes = np.unique(y)
    artists, ids = np.unique([r["artist"] for r in rows], return_inverse=True)
    rng = np.random.default_rng(633)
    count = len(artists)
    draws = rng.integers(count, size=(10000, count))
    n = np.bincount(ids)[draws].sum(1)
    base = np.array([r["p"]["base"][0] for r in rows]) == y
    metrics = {}
    for name in names:
        p = np.array([r["p"][name][0] for r in rows])
        confidence = np.array([r["p"][name][1] for r in rows])
        bins = np.minimum((confidence * 5).astype(int), 4)
        good = p == y
        matrix = Counter((NAMES[a], NAMES[b]) for a, b in zip(y, p) if a != b)
        correct = np.bincount(ids, weights=good)[draws].sum(1) / n
        delta = np.bincount(ids, weights=good.astype(int) - base)[draws].sum(1) / n
        metrics[name] = {
            "correct": int(good.sum()),
            "accuracy": float(good.mean()),
            "interval": interval(correct),
            "paired_delta": interval(delta),
            "wins": int((good & ~base).sum()),
            "losses": int((base & ~good).sum()),
            "f1": float(
                np.mean(
                    [
                        2
                        * np.sum((y == j) & (p == j))
                        / (np.sum(y == j) + np.sum(p == j))
                        for j in classes
                    ]
                )
            ),
            "ece": float(
                sum(
                    abs((confidence[bins == i] - good[bins == i]).sum())
                    for i in range(5)
                )
                / len(y)
            ),
            "confusions": [[a, b, v] for (a, b), v in matrix.most_common()],
        }
    return {
        "n": len(rows),
        "leads": len(artists),
        "classes": len(classes),
        "methods": metrics,
        "support": {NAMES[j]: int((y == j).sum()) for j in classes},
        "median_ms": np.round(
            np.median(np.array([r["times"] for r in rows]), axis=0) * 1000, 2
        ).tolist(),
    }


def main():
    results = json.loads((OUT / "results.json").read_text())
    summary = {}
    for sec in [30, 90]:
        for corpus, expected in [("raw", 53), ("cmd", 398), ("paired", 25)]:
            rows = [
                r
                for r in results["cmd" if corpus == "cmd" else "raw"]
                if r["duration"] == sec
                and (corpus != "paired" or "published" in r["p"])
            ]
            if len(rows) != expected or len({r["id"] for r in rows}) != expected:
                raise ValueError("Unexpected roster")
            methods = sorted(set.intersection(*(set(r["p"]) for r in rows)))
            data = measure(rows, methods)
            if corpus != "cmd":
                data["tonic_within_50"] = (
                    (abs(np.array([r["tonic_cents"] for r in rows])) < 50)
                    .sum(0)
                    .tolist()
                )
            print(
                sec,
                corpus,
                [
                    (m, v["correct"], round(v["f1"], 3))
                    for m, v in data["methods"].items()
                ],
            )
            summary[f"{corpus}{sec}"] = data
    for filename, content in [
        ("controlled", summary),
        ("development-predictions", results),
        ("development-folds", assignments()),
    ]:
        (CONFIG / (filename + ".json")).write_text(
            json.dumps(
                content,
                ensure_ascii=False,
                separators=(",", ":")
                if filename == "development-predictions"
                else None,
                indent=None if filename == "development-predictions" else 2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()

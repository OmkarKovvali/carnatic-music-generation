import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from .data import CONFIG, read_audio, track
from .features import features, normalize
from .listener import encode
from .project import unit
from .search import transform


def embedding(weights, c):
    x = weights["layers.0.weight"][encode(c[::3])]
    for i, stride, dilation in [
        (1, 2, 1),
        (5, 2, 1),
        (9, 2, 1),
        (13, 2, 1),
        (17, 1, 2),
        (20, 1, 4),
    ]:
        conv = f"layers.{i}."
        bn = f"layers.{i + 1}."
        width = 4 * dilation + 1
        padded = np.pad(x, ((width // 2, width // 2), (0, 0)))
        patches = np.lib.stride_tricks.sliding_window_view(padded, width, axis=0)[
            ::stride, :, ::dilation
        ]
        w = weights[conv + "weight"]
        x = patches.reshape(len(patches), -1) @ w.reshape(len(w), -1).T
        if conv + "bias" in weights:
            x += weights[conv + "bias"]
        scale = weights[bn + "weight"] / np.sqrt(weights[bn + "running_var"] + 1e-5)
        x = (x - weights[bn + "running_mean"]) * scale + weights[bn + "bias"]
        x *= ndtr(x)
    return x.mean(0)


def describe(path, weights, seconds):
    hz, sa = track(read_audio(path, seconds))
    c = normalize(hz, sa)
    motion = unit(transform(features(c)[None], 1.0, "shapes"))[0]
    return embedding(weights, c), motion


def compare(bank, query, groups):
    centers = np.stack([bank[ids].mean(0) for ids in groups])
    mean = centers.mean(0)
    return unit(centers - mean) @ unit(query - mean)


def rank(support, query, seconds=90):
    with support.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    names = sorted({r["raga"].strip() for r in rows})
    if len(names) < 2 or not names[0]:
        raise ValueError("Use at least two named classes")
    files = [(support.parent / r["audio"]).resolve(strict=True) for r in rows]
    if len(set(files)) != len(rows) or query.resolve(strict=True) in files:
        raise ValueError("Use distinct support and query recordings")
    groups = [
        [i for i, r in enumerate(rows) if r["raga"].strip() == name] for name in names
    ]
    with np.load(CONFIG / "phrase-encoder.npz", allow_pickle=False) as archive:
        weights = dict(archive)
    support_vectors = [describe(p, weights, 180) for p in files]
    target = describe(query, weights, seconds)
    scores = np.mean(
        [
            compare(np.stack(block), q, groups)
            for block, q in zip(zip(*support_vectors), target, strict=True)
        ],
        axis=0,
    )
    return [
        {
            "raga": names[i],
            "similarity": round(float(scores[i]), 6),
            "examples": len(groups[i]),
        }
        for i in np.argsort(-scores, kind="stable")
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("support", type=Path)
    parser.add_argument("query", type=Path)
    parser.add_argument("--seconds", type=int, choices=[30, 90], default=90)
    args = parser.parse_args()
    print(
        json.dumps(
            rank(args.support, args.query, args.seconds), ensure_ascii=False, indent=2
        )
    )

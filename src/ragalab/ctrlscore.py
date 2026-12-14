import json
from time import perf_counter

import numpy as np
import torch
from scipy.special import softmax

from .controlled import NAMES, OUT, assignments, contours, dev
from .ctrlfit import direct, pitch_view
from .data import FPS
from .drone import GRID, candidates, distance, learn
from .features import features, normalize
from .listener import encode
from .quadratic import apply


def raw(row, sec):
    return np.load(OUT / f"{row['mbid']}-{sec}.npz")


def models(train, fold):
    items = [(raw(r, s)["drone"], float(r["tonic"])) for r in train for s in (30, 90)]
    drone = learn(np.stack([x for x, _ in items]), np.array([t for _, t in items]), 20)
    nets = [
        torch.jit.load(str(OUT / f"net-{fold}-{i}.pt"), map_location="cpu").eval()
        for i in (0, 1)
    ]
    return (
        drone,
        nets,
        dict(np.load(OUT / f"poly-{fold}.npz")),
        dict(np.load(OUT / f"direct-{fold}.npz")),
    )


def classify(model, cs, offset, spec=None, sa=None):
    _, nets, poly, d = model
    t = perf_counter()
    X = np.stack(
        [
            features(c) if np.isfinite(c).sum() > 1.5 * FPS else np.zeros(10800, "f")
            for c in cs
        ]
    )
    a = apply(poly, X) * 8.13336
    t1 = perf_counter()
    seq = torch.tensor(encode(cs[:, ::3]))
    b = nets[0](seq).numpy()
    t2 = perf_counter()
    g = nets[1](seq).numpy()
    t3 = perf_counter()
    u = (
        np.stack([pitch_view(c) for c in cs])
        if spec is None
        else np.stack([direct(spec, v) for v in sa])
    )
    k = u @ d["anchors"].T
    h = ((k + k * k) @ d["dual"] + d["bias"]) * 8.0
    t4 = perf_counter()

    def center(m):
        return m - m.mean(1, keepdims=True)

    def fixed(v):
        return center(v) + offset[:, None]

    j = b[:, :40] * 0.54115
    p = g[:, :40] * 0.54115

    def joint(z):
        return fixed(z) - b[:, 40, None]

    return {
        "base": joint(a + j),
        "poly": fixed(a),
        "cnn": joint(j),
        "phrase": fixed(p) - g[:, 40, None],
        "longer": fixed(a + p) - g[:, 40, None],
        "mix": joint(a + 0.5 * j + 0.5 * p),
        "spectral": fixed(h),
        "fused": joint(0.8 * (a + j) + 0.4 * h),
        "all": joint(0.8 * (a + 0.5 * j + 0.5 * p) + 0.4 * h),
    }, np.diff([t, t1, t2, t3, t4])


def details(z):
    v = z.max(0)
    probs = softmax(v)
    return [int(v.argmax()), float(probs.max()), int(z[:, v.argmax()].argmax())]


def item(row, seconds, fold):
    return {
        "id": row["mbid"],
        "artist": row["artist"],
        "y": NAMES.index(row["raga"]),
        "duration": seconds,
        "fold": fold,
    }


def predict_contour(hz, est, model, sa, curve, ids, d):
    c = normalize(hz, est)
    return classify(
        model,
        c[None] - 1200 * np.log2(sa[:, None] / est),
        curve[ids] - curve.max(),
        d["spec"],
        sa,
    )


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(1)
    folds = assignments()
    output = {"cmd": [], "raw": []}
    for fold in range(3):
        model = models([r for r in dev("saraga") if folds[r["artist"]] != fold], fold)
        cmdrows = [r for r in dev("cmd") if folds[r["artist"]] == fold]
        pairs = {r["mbid"]: c for r, c in zip(cmdrows, contours(cmdrows), strict=True)}
        for r in dev("saraga"):
            if folds[r["artist"]] != fold:
                continue
            for sec in (30, 90):
                d = raw(r, sec)
                x = item(r, sec, fold)
                ref = float(r["tonic"])
                est = float(d["sa"])
                curve = d["drone"] @ model[0]
                ids = candidates(curve)
                sa = GRID[ids]

                outputs, times = predict_contour(d["hz"], est, model, sa, curve, ids, d)
                x["times"] = np.r_[d["times"], times].tolist()
                x["seconds"] = float(d["duration"])
                x["p"] = {name: details(z) for name, z in outputs.items()}
                chosen = sa[x["p"]["base"][2]]
                x["tonic_cents"] = [
                    round(float(distance(v, ref)), 1) for v in (est, chosen)
                ]
                x["p"]["filtered"] = details(
                    predict_contour(d["alt"], est, model, sa, curve, ids, d)[0]["base"]
                )
                for name, hz, t in [
                    ("given", d["hz"], ref),
                    ("initial", d["hz"], est),
                    ("given_filtered", d["alt"], ref),
                ]:
                    z, _ = classify(model, normalize(hz, t)[None], np.zeros(1))
                    x["p"][name] = details(z["base"])
                if r["mbid"] in pairs:
                    c = pairs[r["mbid"]][: round(float(d["duration"]) * FPS)]
                    z, _ = classify(model, c[None], np.zeros(1))
                    x["p"]["published"] = details(z["base"])
                output["raw"].append(x)
        print("raw fold", fold, flush=True)
        for r in cmdrows:
            for sec in (30, 90):
                c = pairs[r["mbid"]][: round(sec * FPS)]
                x = item(r, sec, fold)
                z, times = classify(model, c[None], np.zeros(1))
                x["times"] = times.tolist()
                x["p"] = {name: details(m) for name, m in z.items()}
                output["cmd"].append(x)
        (OUT / "results.json").write_text(json.dumps(output))
        print("cmd fold", fold, flush=True)


if __name__ == "__main__":
    evaluate()

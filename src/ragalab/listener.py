import numpy as np
from scipy.special import ndtr, softmax

from .data import CONFIG
from .drone import GRID, candidates, evidence
from .features import features, normalize
from .quadratic import apply
from .search import transform

WEIGHTS = CONFIG / "listener.npz"


def load(path=WEIGHTS):
    with np.load(path, allow_pickle=False) as d:
        model = {}
        for k in d.files:
            group, field = k.split("/", 1)
            value = d[k]
            if value.dtype == np.float16:
                value = value.astype("f")
            model.setdefault(group, {})[field] = value
    return model


def cnn(model, seq):
    x = model["embed"][seq]
    for i in range(4):
        x = np.pad(x, ((0, 0), (2, 2), (0, 0)))
        patches = np.lib.stride_tricks.sliding_window_view(x, 5, axis=1)[:, ::2]
        x = patches.reshape(*patches.shape[:2], -1) @ model[f"w{i}"] + model[f"b{i}"]
        x = x * ndtr(x)
    return x.mean(1) @ model["out"] + model["bias"]


def encode(c):
    return np.where(np.isfinite(c), np.rint(c / 25) % 48, 48).astype("int64")


def branches(model, cs):
    out = {}
    if any(m in model for m in ["poly", "small", "dense"]):
        x = np.stack([features(c) for c in cs])
        for name in ["poly", "small"]:
            if name in model:
                out[name] = apply(model[name], x)
        if "dense" in model:
            m = model["dense"]
            h = transform(x, 0.6, "shapes") @ m["weights"] + m["bias"]
            out["dense"] = (h * ndtr(h)) @ m["out"] + m["intercept"]
    seq = encode(cs[:, ::3])
    for name in ["cnn", "joint"]:
        if name in model:
            out[name] = cnn(model[name], seq)
    return out


def infer(model, hz, est, drone=None):
    config = model["config"]
    if drone is None:
        tonics = np.array([est])
        acoustic = np.array([0.0])
    else:
        curve = drone @ config["sa"]
        idx = candidates(curve)
        tonics = GRID[idx]
        acoustic = curve[idx] - curve.max()
    c = normalize(hz, est)
    scores = branches(model, c[None, :] - 1200 * np.log2(tonics[:, None] / est))
    return scores, tonics, acoustic


def choose(config, scores, tonics, acoustic):
    z = sum(
        weight * scores[name][:, :40]
        for name, weight in zip(config["names"], config["scales"])
    )
    z -= z.mean(1, keepdims=True)
    costs = acoustic * config["acoustic"]
    if "joint" in scores:
        costs = costs - config["wrong"] * scores["joint"][:, 40]
    combined = z + costs[:, None]
    ti, _answer = np.unravel_index(combined.argmax(), combined.shape)
    logits = combined.max(0)
    return softmax(logits / config["temperature"]), float(tonics[ti])


def listen(model, x, sa=None):
    from .data import track

    hz, t = track(x, sa)
    data = infer(model, hz, t, None if sa else evidence(x, t))
    p, chosen = choose(model["config"], *data)
    return p, chosen, float(np.mean(hz > 0))

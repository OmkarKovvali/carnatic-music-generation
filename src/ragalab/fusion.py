import json
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from .data import CACHE, CONFIG
from .search import report
from .windows import arrays

MODELS = {
    "poly": "poly-512.npz",
    "small": "poly-256.npz",
    "dense": "mlp-shapes-0.6-512-1000.npz",
    "cnn": "temporal-dev-2400.npy",
    "joint": "joint-dev-4800.npy",
}


def combine(x, y, weights):
    def objective(coef):
        logits = log_softmax(x @ coef, axis=1)
        err = np.exp(logits)
        err[np.arange(len(y)), y] -= 1
        nll = -(weights * logits[np.arange(len(y)), y]).sum()
        grad = np.einsum("i,ij,ijk->k", weights, err, x)
        return nll, grad

    return minimize(
        objective,
        np.ones(x.shape[-1]),
        bounds=[(0, 100)] * x.shape[-1],
        jac=True,
        method="L-BFGS-B",
    ).x


def stack(names):
    values = []
    for name in names:
        path = CACHE / MODELS[name]
        raw = np.load(path)
        if path.suffix == ".npz":
            raw = raw["logits"]
        values.append(raw[:, :40])
    return np.stack(values, axis=-1).astype(float)


def fit(names, y, k, g):
    x = stack(names)
    key = np.where(k == "stress", "stress", np.char.replace(k, "extra", ""))
    mask = key != "full"
    _, idx, counts = np.unique(
        np.char.add(g, key), return_inverse=True, return_counts=True
    )
    weights = np.where(key == "stress", 0.25, 1.0) / counts[idx]
    coef = combine(x[mask], y[mask], weights[mask])
    return coef, x @ coef


def trials():
    _, y, k, g = arrays("validation")
    ledger = []
    for count in range(1, len(MODELS) + 1):
        for names in combinations(MODELS, count):
            if "poly" in names and "small" in names:
                continue
            coef, z = fit(names, y, k, g)
            result = report(z, y, k, g)
            result.pop("full")
            ledger.append(
                dict(models=list(names), scales=coef.round(5).tolist(), **result)
            )
    ledger.sort(key=lambda r: -r["mean"])
    (CONFIG / "fusion.json").write_text(json.dumps(ledger, indent=2) + "\n")
    for r in ledger:
        print(*r.values())


if __name__ == "__main__":
    trials()

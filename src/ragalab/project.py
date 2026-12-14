import json

import numpy as np
from scipy.linalg import eigh, solve

from .data import CACHE, CONFIG
from .search import report, transform
from .windows import arrays


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-7)


def projection(x, count=512):
    gram = x @ x.T
    val, v = eigh(gram, subset_by_index=[len(x) - count, len(x) - 1])
    return (x.T @ v / np.sqrt(val))[:, ::-1].copy()


def compress(x, basis):
    mean = x.mean(0)
    return (x - mean) @ basis, mean


def solve_kernel(gram, y, reg):
    avg = gram.mean(0)
    g = gram - avg[None] - avg[:, None] + avg.mean()
    g.flat[:: len(g) + 1] += reg
    dual = solve(g, np.eye(40, dtype="f")[y], assume_a="pos")
    dual -= dual.mean(0)
    return dual, -avg @ dual


def fit_projected(x, y, v, width, gamma, reg, whiten):
    x = x[:, :width]
    v = v[:, :width]
    scale = x.std(axis=0) ** (-whiten)
    x = unit(x * scale)
    v = unit(v * scale)
    gram = np.exp(gamma * (x @ x.T - 1))
    query = np.exp(gamma * (v @ x.T - 1))
    dual, bias = solve_kernel(gram, y, reg)
    return query @ dual + bias, {
        "landmarks": x,
        "dual": dual,
        "bias": bias,
        "scale": scale,
        "gamma": gamma,
    }


def experiment():
    x, y, _, _ = arrays("train")
    v, w, a, b = arrays("validation")
    table = []
    for family, power in [("shapes", 1.0), ("context", 0.6)]:
        t = unit(transform(x, power, family))
        q = unit(transform(v, power, family))
        basis = projection(t - t.mean(0))
        p, m = compress(t, basis)
        f = (q - m) @ basis
        np.savez(CACHE / f"{family}.npz", p=p, m=m, f=f, basis=basis)
        for width, whiten in [(96, 0.0), (256, 0.0), (512, 0.0), (256, 0.35)]:
            for gamma, reg in [(0.65, 0.05), (1.5, 0.15), (3.0, 0.1)]:
                z, _ = fit_projected(p, y, f, width, gamma, reg, whiten)
                result = dict(
                    family=family,
                    power=power,
                    width=width,
                    whiten=whiten,
                    gamma=gamma,
                    reg=reg,
                    **report(z, w, a, b),
                )
                table.append(result)
                print(*result.values(), flush=True)
    (CONFIG / "projection.json").write_text(
        json.dumps(sorted(table, key=lambda r: -r["mean"]), indent=2) + "\n"
    )


if __name__ == "__main__":
    experiment()

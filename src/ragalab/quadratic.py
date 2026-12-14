import json

import numpy as np

from .data import CACHE, CONFIG
from .project import solve_kernel, unit
from .search import report, transform
from .windows import arrays


def fit(d, y, width, whiten, weight, reg):
    scale = d["p"][:, :width].std(0) ** (-whiten)
    u = unit(d["p"][:, :width] * scale)
    v = unit(d["f"][:, :width] * scale)
    gram = u @ u.T
    query = v @ u.T
    dual, intercept = solve_kernel(gram + weight * gram**2, y, reg)
    z = (query + weight * query**2) @ dual + intercept
    return z, (u, dual, intercept, scale)


def build(d, y, width, whiten, weight, reg):
    z, (u, dual, intercept, scale) = fit(d, y, width, whiten, weight, reg)
    basis = d["basis"][:, :width] * scale
    offset = -d["m"] @ basis
    linear = u.T @ dual
    quad = np.stack([u.T @ (col[:, None] * u) for col in dual.T]) * weight
    return z, {
        "basis": basis,
        "offset": offset,
        "linear": linear,
        "quad": quad,
        "intercept": intercept,
    }


def apply(model, x):
    u = unit(transform(x, 1.0, "shapes"))
    p = unit(u @ model["basis"] + model["offset"])
    return (
        p @ model["linear"]
        + np.einsum("ij,kjl,il->ik", p, model["quad"], p, optimize=True)
        + model["intercept"]
    )


def experiment():
    _, y, _, _ = arrays("train")
    v, w, a, b = arrays("validation")
    table = []
    d = dict(np.load(CACHE / "shapes.npz"))
    for width in [256, 512]:
        for whiten in [0.2, 0.45, 0.65]:
            for weight, reg in [(0.5, 0.1), (1.5, 0.15), (3.0, 0.3)]:
                z, _ = fit(d, y, width, whiten, weight, reg)
                result = dict(
                    width=width,
                    whiten=whiten,
                    weight=weight,
                    reg=reg,
                    **report(z, w, a, b),
                )
                table.append(result)
                print(*result.values(), flush=True)
    table.sort(key=lambda r: -r["mean"])
    (CONFIG / "quadratic.json").write_text(json.dumps(table, indent=2) + "\n")
    for width in [256, 512]:
        best = next(r for r in table if r["width"] == width)
        z, m = build(d, y, width, best["whiten"], best["weight"], best["reg"])
        np.testing.assert_allclose(z[:10], apply(m, v[:10]), atol=0.0001)
        np.savez(CACHE / f"poly-{width}.npz", **m, logits=z)


if __name__ == "__main__":
    experiment()

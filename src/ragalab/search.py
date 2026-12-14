import json

import numpy as np
from scipy.linalg import solve

from .data import CONFIG
from .model import WEIGHTS, scales
from .windows import arrays

SETS = {
    "original": ["full", "30"],
    "long": ["full", "90", "extra90"],
    "mixed": ["full", "30", "90", "extra90", "extra30"],
    "augmented": ["full", "30", "90", "extra90", "extra30", "stress"],
}
FAMILIES = {
    "context": WEIGHTS["context"],
    "shapes": (0.25, 0.25, 2, 3, 1, 6, 4),
    "routes": (0, 0, 0, 1, 3, 5, 1),
}


def transform(x, power, family):
    return np.power(x, power) * scales(FAMILIES[family])


def kernel(train, query, method, reg):
    if method == "centroid":
        return query
    if method == "rbf":
        train = np.exp((train - 1) * 2)
        query = np.exp((query - 1) * 2)
    if method == "quadratic":
        train = train**2
        query = query**2
    if method == "svm":
        from sklearn.svm import SVC

        def score(y):
            m = SVC(C=reg, kernel="precomputed").fit(train, y)
            return m.decision_function(query)

        return score

    def score(y):
        mean = train.mean(0)

        def center(g):
            return g - mean - g.mean(1, keepdims=True) + mean.mean()

        system = center(train)
        system.flat[:: len(train) + 1] += reg
        dual = solve(system, np.eye(40, dtype="f")[y], assume_a="pos")
        return center(query) @ dual

    return score


def report(z, y, k, g):
    hit = z.argmax(1) == y
    result = {}
    for name, group in [
        ("30", ["30", "extra30"]),
        ("90", ["90", "extra90"]),
        ("full", ["full"]),
        ("stress", ["stress"]),
    ]:
        use = np.isin(k, group)
        _, idx = np.unique(g[use], return_inverse=True)
        result[name] = round(
            float(np.mean(np.bincount(idx, weights=hit[use]) / np.bincount(idx))), 5
        )
    result["mean"] = round((result["30"] + result["90"]) / 2, 5)
    return result


def search():
    x, y, k, _ = arrays("train")
    v, w, a, b = arrays("validation")
    rows = []
    for family, power in [
        ("context", 1.0),
        ("context", 0.6),
        ("context", 1.5),
        ("shapes", 1.0),
        ("routes", 1.0),
    ]:
        u = transform(x, power, family)
        q = transform(v, power, family)
        u /= np.linalg.norm(u, axis=1, keepdims=True).clip(1e-8)
        q /= np.linalg.norm(q, axis=1, keepdims=True).clip(1e-8)
        gram = u @ u.T
        test = q @ u.T
        for subset, keep in SETS.items():
            if (family, power) != ("context", 1.0) and subset not in ("long", "mixed"):
                continue
            mask = np.isin(k, keep)
            train = gram[np.ix_(mask, mask)]
            query = test[:, mask]
            for method, reg in [
                ("centroid", 0.0),
                ("linear", 0.04),
                ("linear", 0.4),
                ("quadratic", 0.2),
                ("rbf", 0.15),
                ("svm", 5.0),
            ]:
                if method == "centroid":
                    target = np.eye(40, dtype="f")[y[mask]]
                    z = query @ (target / target.sum(0))
                else:
                    if method == "svm" and (
                        subset == "augmented" or family != "context" or power != 1.0
                    ):
                        continue
                    z = kernel(train, query, method, reg)(y[mask])
                result = dict(
                    family=family,
                    power=power,
                    subset=subset,
                    n=int(mask.sum()),
                    method=method,
                    reg=reg,
                    **report(z, w, a, b),
                )
                rows.append(result)
                print(*result.values(), flush=True)
    (CONFIG / "search.json").write_text(
        json.dumps(sorted(rows, key=lambda r: -r["mean"]), indent=2) + "\n"
    )


if __name__ == "__main__":
    search()

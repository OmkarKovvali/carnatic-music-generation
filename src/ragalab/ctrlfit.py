from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax

from .controlled import NAMES, OUT, assignments, contours, dev
from .data import CACHE, FPS
from .project import compress, projection, solve_kernel, unit
from .quadratic import build
from .search import transform


def sketch(x):
    a = gaussian_filter1d(x, 0.6, axis=1, mode="wrap")
    parts = [np.sqrt(a.mean(0).clip(0))]
    for lag in (3, 9, 20, 40, 80):
        gram = a[:-lag].T @ a[lag:]
        parts.append(np.sqrt(gram.ravel() / max(1, gram.sum())))
    return unit(np.concatenate(parts))


def direct(spec, sa):
    scores = softmax(8 * spec, axis=1)
    index = np.rint((np.arange(216) / 48 + np.log2(55 / sa)) * 24).astype(int) % 24
    return sketch(scores @ np.eye(24, dtype="f")[index])


def pitch_view(c):
    c = c[::3]
    k = np.where(np.isfinite(c), np.round(c / 50) % 24, 24).astype(int)
    return sketch(np.eye(25, dtype="f")[k, :24])


def bank(rows):
    samples = []
    for r, c in zip(rows, contours(rows), strict=True):
        windows = []
        for sec in (30, 90):
            size = round(FPS * sec)
            for start in np.linspace(0, max(0, len(c) - size), 5, dtype=int):
                windows.append(pitch_view(c[start : start + size]))
        samples.append(windows)
    return np.array(samples)


def main():
    folds = assignments()
    rows = dev("cmd")
    direct_train = bank(rows)
    full = np.vstack(
        [np.load(CACHE / "windows" / (r["mbid"] + ".npz"))["x"] for r in rows]
    )
    sizes = np.array(
        [len(np.load(CACHE / "windows" / (r["mbid"] + ".npz"))["x"]) for r in rows]
    )
    y = np.array([NAMES.index(r["raga"]) for r in rows])
    for fold in range(3):
        start = perf_counter()
        mask = np.array([folds[r["artist"]] != fold for r in rows])
        x = unit(transform(full[np.repeat(mask, sizes)], 1.0, "shapes"))
        basis = projection(x - x.mean(0))
        p, m = compress(x, basis)
        d = {"p": p, "m": m, "basis": basis, "f": p[:1]}
        _, model = build(d, np.repeat(y[mask], sizes[mask]), 512, 0.2, 0.5, 0.1)
        np.savez(OUT / f"poly-{fold}.npz", **model)
        a = np.vstack(direct_train[mask])
        kernel = a @ a.T
        dual, bias = solve_kernel(kernel + kernel**2, np.repeat(y[mask], 10), 0.15)
        np.savez(OUT / f"direct-{fold}.npz", anchors=a, dual=dual, bias=bias)
        print(fold, len(x), perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter

from .data import FPS

LAGS = (0.08, 0.23, 0.52, 1.05, 2.2)
DIMS = {
    "pitch": 240,
    "rest": 240,
    "motion": 48 * 17 * 2,
    "short": 24 * 24 * 2,
    "long": 24 * 24 * 3,
    "turns": 12**3 * 2,
    "approach": 24 * 7 * 7 * 2,
}


def normalize(hz, tonic):
    if not np.isfinite(tonic) or tonic <= 0:
        raise ValueError("Sa must be positive")
    valid = np.isfinite(hz) & (hz >= 65) & (hz <= 1450)
    c = 1200 * np.log2(np.where(valid, hz, tonic).astype(float) / tonic)
    c = median_filter(c, 3)
    c[~valid] = np.nan
    return c


def density(indices, shape, sigma, mode="wrap", weights=None):
    counts = np.bincount(
        np.ravel_multi_index(indices, shape),
        weights=weights,
        minlength=int(np.prod(shape)),
    ).reshape(shape)
    smoothed = gaussian_filter(counts.astype(float), sigma, mode=mode)
    return np.sqrt(smoothed.ravel() / max(smoothed.sum(), 1e-12))


def bin_pitch(c, bins):
    return np.floor(c * bins / 1200 + 0.5).astype(int) % bins


def context(c):
    out = []
    for lag in (10, 34):
        a, m, b = c[: -2 * lag], c[lag:-lag], c[2 * lag :]
        valid = np.isfinite(a) & np.isfinite(m) & np.isfinite(b)
        a, m, b = a[valid], m[valid], b[valid]
        before = np.rint(3 * np.tanh((m - a) / 168)).astype(int) + 3
        after = np.rint(3 * np.tanh((b - m) / 168)).astype(int) + 3
        out.append(
            density(
                [bin_pitch(m, 24), before, after],
                (24, 7, 7),
                (0.48, 0.5, 0.5),
                ("wrap", "nearest", "nearest"),
            )
        )
    return np.concatenate(out).astype("f")


def features(c):
    finite = np.isfinite(c)
    if finite.sum() < FPS * 1.5:
        raise ValueError("Too little pitched material")
    parts = []
    parts.append(density([bin_pitch(c[finite], 240)], (240,), 3.4))
    left, mid, right = c[:-10], c[5:-5], c[10:]
    ok = np.isfinite(left) & np.isfinite(mid) & np.isfinite(right)
    left, mid, right = left[ok], mid[ok], right[ok]
    velocity = (right - left) * FPS / 10
    acceleration = (right - 2 * mid + left) * (FPS / 5) ** 2
    weight = np.exp(-((mid - left) ** 2 + (right - mid) ** 2) / (2 * 28**2))
    parts.append(density([bin_pitch(mid, 240)], (240,), 3.3, weights=weight))
    for values, scale in [(velocity, 1100), (acceleration, 27000)]:
        bins = np.rint(8 * np.tanh(values / scale)).astype(int) + 8
        parts.append(
            density(
                [bin_pitch(mid, 48), bins], (48, 17), (0.8, 0.85), ("wrap", "nearest")
            )
        )
    for lag in LAGS:
        d = round(lag * FPS)
        ok = finite[:-d] & finite[d:]
        x, y = c[:-d][ok], c[d:][ok]
        parts.append(density([bin_pitch(x, 24), bin_pitch(y, 24)], (24, 24), 0.58))
    for d in (14, 42):
        mask = finite[: -2 * d] & finite[d:-d] & finite[2 * d :]
        parts.append(
            density(
                [bin_pitch(x[mask], 12) for x in (c[: -2 * d], c[d:-d], c[2 * d :])],
                (12, 12, 12),
                0.36,
            )
        )
    parts.append(context(c))
    return np.concatenate(parts).astype("f")


def sections():
    start = 0
    for name, size in DIMS.items():
        yield name, slice(start, start + size)
        start += size


def examples(hz, tonic):
    c = normalize(hz, tonic)
    n = round(30 * FPS)
    start = min(round(25 * FPS), max(0, (len(c) - n) // 2))
    excerpt = c[start : start + n]
    return np.stack(
        [
            features(c),
            features(excerpt)
            if np.isfinite(excerpt).sum() >= 1.5 * FPS
            else np.zeros(sum(DIMS.values()), "f"),
        ]
    )

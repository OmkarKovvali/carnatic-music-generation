import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import minimize
from scipy.special import log_softmax

from .data import CACHE, RATE, read_audio, records

GRID = 110 * 2 ** (np.arange(240) / 240)
HARMONICS = np.array(
    [0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 4.5, 5, 6, 7, 8, 9, 10, 12]
)


def distance(t, ref):
    return (1200 * np.log2(t / ref) + 600) % 1200 - 600


def evidence(x, estimate):
    size = 32768
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::8192]
    spect = abs(rfft(frames * np.hanning(size).astype("f"), axis=-1)[:, :4100])
    spect = spect / spect.max(1, keepdims=True).clip(0.001)
    q = np.quantile(spect, [0.15, 0.5, 0.9], axis=0)
    bins = np.rint(GRID[:, None] * HARMONICS * size / RATE).astype(int)
    floor = gaussian_filter1d(q, 18, axis=-1)
    peaks = maximum_filter1d(q, 3, axis=-1)
    local = np.log((peaks + 0.0003) / (floor + 0.0003))[:, bins]
    absolute = np.sqrt(peaks[:, bins])
    offset = distance(GRID, estimate)
    priors = np.stack(
        [
            np.exp(-0.5 * (offset / 20) ** 2),
            np.exp(-0.5 * ((abs(offset) - 498) / 20) ** 2),
        ]
    )
    f = np.concatenate(
        [
            local.transpose(1, 2, 0).reshape(len(GRID), -1),
            absolute.transpose(1, 2, 0).reshape(len(GRID), -1) * 5,
            priors.T,
        ],
        axis=1,
    )
    return (f - f.mean(0)).astype("f")


def examples(split):
    rows = [r for r in records("saraga") if r["split"] == split]
    for duration, folder, prefix, ext in [
        (30, "audio", "clips", ".wav"),
        (90, "raw", "sarmp3", ".mp3"),
    ]:
        for r in rows:
            base = r["mbid"]
            path = CACHE / f"drone{duration}" / (base + ".npy")
            with np.load(CACHE / folder / (base + ".npz")) as d:
                est = float(d["tonic"])
                if not path.exists():
                    path.parent.mkdir(exist_ok=True)
                    x = read_audio(CACHE / prefix / (base + ext), duration)
                    np.save(path, evidence(x, est))
                yield np.load(path), float(r["tonic"]), est, r["artist"], duration


def learn(X, tonics, reg):
    x = X.astype(float)
    target = np.exp(-0.5 * (distance(GRID, tonics[:, None]) / 10) ** 2)
    target /= target.sum(1, keepdims=True)

    def objective(weights):
        scores = log_softmax(x @ weights, axis=1)
        loss = -(scores * target).sum() + 0.5 * reg * (weights @ weights)
        grad = np.einsum("ij,ijk->k", np.exp(scores) - target, x) + reg * weights
        return loss, grad

    return minimize(objective, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B").x


def candidates(curve, n=3):
    keep = curve.copy()
    result = []
    for i in range(n):
        j = keep.argmax()
        result.append(j)
        keep[abs(distance(GRID, GRID[j])) < 85] = -np.inf
    return np.array(result)


def trials():
    x, t, est, artist, _duration = map(np.array, zip(*examples("train")))
    v, vt, ve, _va, _vd = map(np.array, zip(*examples("validation")))
    print(
        "initial",
        np.sum(abs(distance(t, est)) < 50),
        np.sum(abs(distance(vt, ve)) < 50),
    )
    for prior in [False, True]:
        if not prior:
            X = x[:, :, :-2]
            V = v[:, :, :-2]
        else:
            X, V = x, v
        for reg in [0.5, 5.0, 20.0]:
            dev = np.zeros(len(t))
            for a in np.unique(artist):
                mask = artist != a
                dev[~mask] = GRID[(X[~mask] @ learn(X[mask], t[mask], reg)).argmax(1)]
            curve = V @ learn(X, t, reg)
            pred = GRID[curve.argmax(1)]
            print(
                prior,
                reg,
                "artist CV",
                int(np.sum(abs(distance(t, dev)) < 50)),
                "validation",
                int(np.sum(abs(distance(vt, pred)) < 50)),
                np.rint(distance(pred, vt)).astype(int).tolist(),
            )


if __name__ == "__main__":
    trials()

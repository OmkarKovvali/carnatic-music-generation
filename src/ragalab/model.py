import numpy as np

from .data import RATE
from .features import features, normalize, sections

WEIGHTS = {
    "pitch": (1, 0, 0, 0, 0, 0, 0),
    "dwell": (1, 1, 0, 0, 0, 0, 0),
    "motion": (1, 1, 2, 0, 0, 0, 0),
    "phrases": (1, 1, 1, 4, 4, 4, 0),
    "context": (1, 1, 1, 4, 4, 4, 15 / 9),
}
OFFSETS = (0, -498, 498)
PRIOR = 0.10


def scales(weights):
    result = []
    for (_, part), weight, blocks in zip(sections(), weights, [1, 1, 2, 2, 3, 2, 2]):
        result.extend(
            [np.sqrt(weight / (blocks * sum(weights)))] * (part.stop - part.start)
        )
    return np.asarray(result, dtype="f")


def fit(x, y, labels, weights, reg=0.04):
    scale = scales(weights)
    train = (x * scale).astype(float)
    target = np.eye(len(labels))[y]
    mean = train.mean(axis=0)
    centered = train - mean
    dual = np.linalg.solve(centered @ centered.T + reg * np.eye(len(train)), target)
    coef = centered.T @ dual
    return {
        "labels": np.array(labels),
        "coef": (coef * scale[:, None]).astype("f"),
        "bias": (-mean @ coef).astype("f"),
    }


def scores(model, x):
    return x @ model["coef"] + model["bias"]


def hypotheses(hz, tonic):
    c = normalize(hz, tonic)
    return np.stack([features(c - offset) for offset in OFFSETS])


def spectrum(x, t):
    from numpy.lib.stride_tricks import sliding_window_view

    w = 8192
    frames = sliding_window_view(x, w)[::2048][:1200] * np.hanning(w)
    spect = abs(np.fft.rfft(frames, n=w))[:, :1300]
    spect /= spect.max(axis=1, keepdims=True).clip(0.01)
    centers = np.array([0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8]) * t
    f = (centers * w / RATE).round().astype(int)
    p = np.maximum.reduce([spect[:, f + s] for s in [-1, 0, 1]])
    return np.sqrt(np.quantile(p, [0.16, 0.55, 0.88], axis=0)).ravel()


def cues(x, t):
    values = np.stack(
        [
            spectrum(x, 110 * 2 ** (np.log2(t / 110) % 1))
            for t in t * 2 ** (np.array(OFFSETS) / 1200)
        ]
    )
    return values - values.mean(axis=0)


def fit_tonic(inputs, targets):
    x = np.vstack(inputs)
    return np.linalg.solve(x.T @ x + 0.25 * np.eye(x.shape[1]), x.T @ np.ravel(targets))


def rank(model, hz, tonic, audio=None):
    if audio is None:
        return scores(model, features(normalize(hz, tonic))), tonic
    evidence = cues(audio, tonic) @ model["sa_coef"]
    evidence[0] += float(model["prior"])
    alternatives = scores(model, hypotheses(hz, tonic)) + evidence[:, None]
    step = OFFSETS[alternatives.max(axis=1).argmax()]
    chosen = tonic * 2 ** (step / 1200)
    return alternatives.max(axis=0), 110 * 2 ** (np.log2(chosen / 110) % 1)

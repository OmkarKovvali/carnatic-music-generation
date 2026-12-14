import json
import sys

import numpy as np
from scipy.signal import correlate, correlation_lags, resample_poly, stft

from .data import CACHE, CONFIG, read_audio


def agreement(a, b, overlap):
    dots = sum(correlate(x, y, method="fft") for x, y in zip(a, b, strict=True))
    lags = correlation_lags(a.shape[1], b.shape[1])
    left = np.maximum(lags, 0)
    right = np.maximum(-lags, 0)
    size = np.minimum(a.shape[1] - left, b.shape[1] - right)

    def energy(x, index):
        cumulative = np.r_[0, np.cumsum((x.astype(float) ** 2).sum(0))]
        return cumulative[index + size] - cumulative[index]

    norm = np.sqrt(energy(a, left) * energy(b, right))
    mask = (size >= overlap) & (norm > 1e-6)
    values = np.where(mask, np.abs(dots) / norm.clip(1e-6), -1)
    best = values.argmax()
    return [float(values[best]), int(lags[best])]


def bands(x):
    f, _, s = stft(x, fs=4000, nperseg=320, noverlap=240)
    power = abs(s) ** 2
    levels = np.stack(
        [
            np.log(power[(f >= lo) & (f < hi)].sum(0) + 1e-9)
            for lo, hi in zip([70, 180, 330, 600, 1000], [180, 330, 600, 1000, 1900])
        ]
    )
    return np.diff(levels, axis=-1)


def review(path):
    report = json.loads((path / "crosscheck.json").read_text())
    flags = []
    for group, prior, probe, score in report["flags"]:
        if group == "av":
            source = CACHE / "av" / (prior + ".wav")
        elif group == "saraga":
            source = CACHE / "sarmp3" / (prior + ".mp3")
        else:
            source = CACHE / (prior + ".mp3")
        a = resample_poly(
            read_audio(CACHE / "challenge" / (probe + ".mp3"), 90), 80, 441
        )
        b = resample_poly(read_audio(source, 180), 80, 441)
        shifted = a[8000:]
        flags.append(
            {
                "corpus": group,
                "prior": prior,
                "id": probe,
                "agreement": score,
                "waveform": agreement(a[None], b[None], 96000),
                "changes": agreement(bands(a), bands(b), 1200),
                "control": agreement(a[None], shifted[None], 96000),
            }
        )
    (path / "overlap-review.json").write_text(json.dumps(flags, indent=2) + "\n")
    print(flags)


if __name__ == "__main__":
    review(CONFIG / sys.argv[1])

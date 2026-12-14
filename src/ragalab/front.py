import hashlib
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from .controlled import OUT, dev
from .data import CACHE, RATE, read_audio, track
from .drone import evidence


def spectrum(audio):
    hop = 588
    fft = 8192
    frames = np.lib.stride_tricks.sliding_window_view(audio, 4096)[::hop]
    from scipy.fft import rfft

    mag = np.abs(rfft(frames * np.hanning(4096).astype("f"), n=fft))[:, :2400]
    mag /= mag.max(1, keepdims=True).clip(1e-5)
    grid = 55 * 2 ** (np.arange(216) / 48)
    idx = np.rint(grid[:, None] * np.arange(1, 6) * fft / RATE).astype(int)
    salience = np.zeros((len(mag), len(grid)))
    background = np.quantile(mag, 0.4, axis=0)
    contrast = mag / (background + 0.035) ** 0.7
    contrast = np.maximum(0, contrast - gaussian_filter1d(contrast, 6, axis=1))
    for j in range(5):
        salience += contrast[:, idx[:, j]] ** 0.7 / (1 + j) ** 0.65
    return (salience / salience.max(1, keepdims=True).clip(0.001)).astype("f")


def clean(x):
    freq, _, z = signal.stft(x, fs=RATE, nperseg=2048, noverlap=1536)
    floor = np.quantile(abs(z), 0.6, axis=1, keepdims=True)
    ratio = abs(z) / (floor + 1e-7)
    mask = np.clip((ratio - 0.6) / 2, 0.15, 1)
    mask[freq < 70] = 0
    return signal.istft(z * mask.astype("f"), fs=RATE, nperseg=2048, noverlap=1536)[1][
        : len(x)
    ]


def record(row):
    m = row["mbid"]
    path = CACHE / "sarmp3" / (m + ".mp3")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("Unexpected audio")
    for sec in (30, 90):
        dest = OUT / f"{m}-{sec}.npz"
        if dest.exists():
            continue
        begin = perf_counter()
        x = read_audio(path, sec)
        decoded = perf_counter()
        hz, sa = track(x)
        drone = evidence(x, sa)
        tracking = perf_counter()
        alt = track(clean(x), sa)[0]
        filtered = perf_counter()
        spec = spectrum(x)
        end = perf_counter()
        np.savez(
            dest,
            hz=hz,
            sa=sa,
            alt=alt,
            drone=drone,
            spec=spec,
            duration=len(x) / RATE,
            times=np.diff([begin, decoded, tracking, filtered, end]),
        )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        print(len(list(pool.map(record, dev("saraga")))))

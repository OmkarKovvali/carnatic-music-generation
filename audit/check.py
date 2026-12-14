import argparse
import hashlib
import subprocess
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows
from scipy import fft, ndimage, signal

SR = 8000
FPS = 40
HOP = SR // FPS
WINDOW = 6 * FPS
RATIOS = np.arange(36, 45) / 40
MIN_COVERAGE = 0.75
MIN_SD = 1.2
MIN_CORR = 0.94
MAX_ERROR = 0.55


def pitch(samples):
    filt = signal.butter(3, [90, 3100], "bandpass", fs=SR, output="sos")
    audio = signal.sosfilt(filt, samples).astype("f")
    frames = windows(np.pad(audio, (0, HOP)), HOP * 2)[::HOP]
    result = []
    for i in range(0, len(frames), 2048):
        x = frames[i:i + 2048]
        power = np.pad(np.cumsum(x * x, axis=1), ((0, 0), (1, 0)))
        lags = np.arange(5, 105)
        spectrum = fft.rfft(x, 512)
        cross = fft.irfft(abs(spectrum) ** 2)[:, lags]
        energy = power[:, -1:] - power[:, lags] + power[:, -1 - lags]
        score = 2 * cross / (energy + 1e-10)
        a, b, c = score[:, :-2], score[:, 1:-1], score[:, 2:]
        peaks = (b > a) & (b >= c) & (b >= np.maximum(0.62, 0.87 * b.max(1, keepdims=True)))
        row = np.arange(len(x))
        col = peaks.argmax(1)
        l, m, r = a[row, col], b[row, col], c[row, col]
        offset = (r - l) / np.maximum(2 * (2 * m - l - r), 1e-9)
        hz = SR / (lags[1:-1][col] + offset.clip(-0.5, 0.5))
        result.append(np.where(peaks.any(1), 12 * np.log2(hz / 330), np.nan))
    y = np.concatenate(result)
    good = np.flatnonzero(np.isfinite(y))
    if len(good):
        filled = np.interp(np.arange(len(y)), good, y[good])
        y[good] = ndimage.median_filter(filled, size=3)[good]
    return y


def decode(path):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path.resolve(strict=True)),
           "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    x = np.frombuffer(subprocess.check_output(cmd), dtype="<f4")
    print(path.name, f"{len(x) / SR:.2f}s", hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    return pitch(x)


def terms(frame):
    mask = np.isfinite(frame).astype("f")
    x = np.nan_to_num(frame.astype("f"))
    return mask, x, x * x


def compare(a, b):
    wa, xa, aa = a
    wb, xb, bb = b
    count = wa @ wb.T
    inv = 1 / count.clip(min=1)
    x, y = (xa @ wb.T) * inv, (wa @ xb.T) * inv
    vx = (aa @ wb.T) * inv - x * x
    vy = (wa @ bb.T) * inv - y * y
    cov = (xa @ xb.T) * inv - x * y
    valid = (count >= MIN_COVERAGE * wa.shape[1]) & (vx >= MIN_SD**2) & (vy >= MIN_SD**2)
    corr = cov / np.sqrt((vx * vy).clip(min=1e-6))
    error = np.sqrt((vx + vy - 2 * cov).clip(min=0))
    distance = np.maximum((1 - corr) / (1 - MIN_CORR), error / MAX_ERROR)
    distance[~valid] = np.inf
    return distance, corr, error, valid


def search(queries, reference):
    segments = [windows(q, WINDOW)[::FPS // 4] for q in queries]
    bounds = np.cumsum([0] + [len(x) for x in segments])
    query = np.concatenate(segments)
    best = [None] * len(queries)
    counts = np.zeros((len(queries), 3), dtype=np.int64)
    for ratio in RATIOS:
        n = round(WINDOW * ratio)
        grid = np.linspace(0, WINDOW - 1, n)
        resampled = [np.interp(grid, np.arange(WINDOW), x) for x in query]
        a = terms(np.array(resampled))
        refs = windows(reference, n)
        for j in range(0, len(refs), 4096):
            b = terms(refs[j:j + 4096])
            distance, corr, error, valid = compare(a, b)
            for i, (start, end) in enumerate(zip(bounds, bounds[1:])):
                d = distance[start:end]
                counts[i] += d.size, valid[start:end].sum(), (d <= 1).sum()
                row, col = np.unravel_index(d.argmin(), d.shape)
                rank = d[row, col]
                if np.isfinite(rank) and (best[i] is None or rank < best[i][0]):
                    cell = (row + start, col)
                    best[i] = (rank, corr[cell], error[cell], row / 4, (col + j) / FPS, ratio)
    return counts, best


def control():
    rng = np.random.default_rng(102)
    notes = rng.uniform(-8, 8, 28)

    def tone(seconds, shift):
        t = np.arange(round(seconds * SR)) / SR
        semitones = np.interp(t / seconds, np.linspace(0, 1, len(notes)), notes)
        phase = 2 * np.pi * np.cumsum(330 * 2 ** ((semitones + shift) / 12)) / SR
        return np.sin(phase) + 0.6 * np.sin(2 * phase) + rng.normal(0, 0.025, len(t))

    query = pitch(tone(10, 0))
    ref = pitch(np.r_[np.zeros(14560), tone(10.6, 3.75), np.zeros(8000)])
    counts, best = search([query, query[::-1]], ref)
    if not counts[0, 2] or counts[1, 2] or not best[1]:
        raise RuntimeError("Control failed", counts, best)
    _, corr, error, q, r, ratio = best[0]
    if abs(r - 1.82 - q * 1.06) >= 0.15 or abs(ratio - 1.06) >= 0.02:
        raise RuntimeError("Control mislocalized", best[0])
    print(f"Control detected, r={corr:.4f}, RMSE={error:.3f} st. Reversed control clear.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--renders", type=Path, nargs="+")
    parser.add_argument("--references", type=Path, nargs="+")
    args = parser.parse_args()
    if bool(args.renders) != bool(args.references):
        parser.error("Supply both --renders and --references or neither.")
    control()
    if not args.renders:
        return
    queries = [decode(path) for path in args.renders]
    failed = False
    for path in args.references:
        counts, best = search(queries, decode(path))
        for render, (total, eligible, hits), match in zip(args.renders, counts, best):
            failed |= not eligible or hits > 0
            print(render.name, path.name, f"eligible={eligible}/{total}, flags={hits}", end=" ")
            if match:
                _, corr, error, q, r, ratio = match
                print(f"best r={corr:.4f} RMSE={error:.3f} st", flush=True)
                if hits:
                    print(f"REVIEW render={q:.3f}s reference={r:.3f}s duration ratio={ratio:.3f}")
            else:
                print("INCONCLUSIVE", flush=True)
    if failed:
        raise SystemExit("Review required")


if __name__ == "__main__":
    main()

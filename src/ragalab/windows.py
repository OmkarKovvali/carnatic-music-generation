from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .data import CACHE, FPS, read_audio, records, track
from .features import features, normalize
from .quiz import labels


def cmd_windows(row):
    with np.load(CACHE / "cmd" / (row["mbid"] + ".npz")) as d:
        pitch = normalize(d["hz"], float(d["tonic"]))
    random = np.random.default_rng(int(row["mbid"][:8], 16))
    yield "full", pitch
    for seconds in (30, 90):
        size = round(seconds * FPS)
        span = max(0, len(pitch) - size)
        starts = [min(round(25 * FPS), span // 2) if seconds == 30 else 0]
        starts.extend(np.linspace(0, span, 9, dtype=int)[1:-1])
        for i, start in enumerate(dict.fromkeys(starts)):
            x = pitch[start : start + size]
            if np.isfinite(x).sum() < FPS * 4:
                continue
            yield str(seconds) if i == 0 else f"extra{seconds}", x
            if seconds == 30 and i in (1, 3, 5, 7):
                yield "stress", disturb(x, random)


def disturb(x, random):
    rate = random.uniform(0.8, 1.23)
    indices = np.arange(0, len(x), rate).astype(int)
    y = x[indices] + random.normal(0, 12) + random.normal(0, 6, len(indices))
    for start in random.integers(0, len(y), size=7):
        y[start : start + random.integers(4, 65)] = random.choice([np.nan, 0.0, 702.0])
    return y


def extract(row):
    dest = CACHE / "windows" / (row["mbid"] + ".npz")
    kinds, x = zip(*[(kind, features(c)) for kind, c in cmd_windows(row)])
    np.savez(dest, kinds=kinds, x=x)


def prepare(split):
    (CACHE / "windows").mkdir(exist_ok=True)
    (CACHE / "raw").mkdir(exist_ok=True)
    rows = [r for r in records("cmd") if r["split"] == split]
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(extract, rows))
    for row in records("saraga"):
        if row["split"] != split:
            continue
        name = row["mbid"]
        path = CACHE / "raw" / (name + ".npz")
        if not path.exists():
            x = read_audio(CACHE / "sarmp3" / (name + ".mp3"), 90)
            hz, t = track(x)
            np.savez(path, hz=hz, tonic=t)


def arrays(split):
    names = labels()
    x, y, k, groups = [], [], [], []
    for row in records("cmd"):
        if row["split"] != split:
            continue
        with np.load(CACHE / "windows" / (row["mbid"] + ".npz")) as d:
            x.append(d["x"])
            k.extend(d["kinds"])
            y.extend([names.index(row["raga"])] * len(d["kinds"]))
            groups.extend([row["mbid"]] * len(d["kinds"]))
    return np.vstack(x), np.array(y), np.array(k), np.array(groups)


if __name__ == "__main__":
    for split in ("train", "validation"):
        prepare(split)
        print(split, np.unique(arrays(split)[2], return_counts=True), flush=True)

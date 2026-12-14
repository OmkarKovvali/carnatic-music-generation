import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.io import wavfile

from . import concert, saraga, varnam
from .data import CACHE, CONFIG, RATE, ROOT, read_audio, records
from .screen import get

MIN_WORDS = 200
THRESHOLD = 0.74


def prior_audio():
    (CACHE / "sarmp3").mkdir(exist_ok=True)
    for path in saraga.sources():
        yield "saraga", path
    (CACHE / "av").mkdir(exist_ok=True)
    hashes = {
        r["id"]: r["sha256"]
        for r in json.loads((CONFIG / "av-predictions.json").read_text())
    }
    for row in records("av"):
        if concert.fetch(row) != hashes[row["id"]]:
            raise ValueError("AV content mismatch")
        yield "av", CACHE / "av" / (row["id"] + ".wav")
    for code, _, _ in varnam.manifest():
        yield "varnam", CACHE / (code + ".mp3")
    for item in json.loads((ROOT / "audit" / "sources.json").read_text()):
        path = CACHE / item["file"]
        if not path.exists():
            args = ["curl", "-fsSL", "--retry", "3", "--max-time", "300"]
            if "http_range" in item:
                args += ["--range", item["http_range"].removeprefix("bytes=")]
            body = subprocess.check_output(args + [item["url"]])
            if hashlib.sha256(body).hexdigest() != item["sha256"]:
                raise ValueError("Reference content mismatch")
            path.write_bytes(body)
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Wrong reference")
        yield "reference", path


def signature(path, limit):
    pcm = read_audio(path, limit)
    temp = CACHE / ("fp-" + path.stem + ".wav")
    wavfile.write(temp, RATE, (pcm.clip(-1, 1) * 32767).astype("<i2"))
    try:
        result = subprocess.run(
            ["fpcalc", "-length", str(limit), "-json", "-raw", str(temp)],
            capture_output=True,
            check=False,
        )
        if result.returncode and b"End of file" not in result.stderr:
            result.check_returncode()
        sig = json.loads(result.stdout)["fingerprint"]
    finally:
        temp.unlink(missing_ok=True)
    if isinstance(sig, str):
        sig = sig.split(",")
    if len(sig) < MIN_WORDS:
        raise ValueError("Not enough audio for comparison " + path.name)
    return np.asarray(sig, dtype=np.int64).astype(np.uint32)


def spectrum(words, n):
    bits = np.unpackbits(words.view("u1").reshape(-1, 4), axis=1)
    return rfft(2 * bits.astype("f") - 1, n=n, axis=0)


def agreement(probes, history):
    lengths = np.array([len(p) for p in probes])[:, None]
    n = next_fast_len(int(lengths.max()) + max(map(len, history)) - 1, real=True)
    batch = np.stack([spectrum(p, n) for p in probes])
    for h in history:
        lags = np.arange(MIN_WORDS - len(h), int(lengths.max()) - MIN_WORDS + 1)
        overlap = np.minimum(lengths, lags + len(h)) - np.maximum(lags, 0)
        cross = np.einsum("ijk,jk->ij", batch, spectrum(h, n).conj())
        dots = irfft(cross, n=n, axis=1)[:, lags]
        similarity = (1 + dots / (32 * overlap.clip(min=1))) / 2
        yield np.where(overlap >= MIN_WORDS, similarity, 0).max(1)


def probe(row):
    path = get(row)
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(row["id"])
    return signature(path, 90)


def main(strict=True):
    rows = records("blind")
    with ThreadPoolExecutor(2) as pool:
        probes = list(pool.map(probe, rows))
    report = {
        "roster_sha256": hashlib.sha256(
            (CONFIG / "blind.csv").read_bytes()
        ).hexdigest(),
        "recordings": len(rows),
        "history_limit_seconds": 180,
        "minimum_words": MIN_WORDS,
        "threshold": THRESHOLD,
        "groups": {},
        "flags": [],
    }
    sources = list(prior_audio())
    for name in sorted({s for s, _ in sources}):
        paths = [p for s, p in sources if s == name]
        history = [signature(p, 180) for p in paths]
        values = np.asarray(list(agreement(probes, history)))
        report["groups"][name] = {
            "files": len(paths),
            "pairs": int(values.size),
            "shortest_words": min(map(len, history)),
            "max_agreement": round(float(values.max()), 6),
        }
        for i, j in zip(*np.where(values > THRESHOLD)):
            report["flags"].append(
                [name, paths[i].stem, rows[j]["id"], float(values[i, j])]
            )
        print(name, report["groups"][name], flush=True)
    (CONFIG / "crosscheck.json").write_text(json.dumps(report, indent=2) + "\n")
    if strict and report["flags"]:
        raise ValueError("Possible overlaps require review")


if __name__ == "__main__":
    import sys

    main("--report-only" not in sys.argv)

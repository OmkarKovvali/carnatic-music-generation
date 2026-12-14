import csv
import hashlib
import json
import subprocess
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .data import CACHE, CONFIG, RATE, read_audio, records

ROOT = CACHE / "challenge"
SAMPLES = 90 * RATE
MAX_BYTES = 5_000_000


def url(row):
    return "https://archive.org/download/" + "/".join(
        urllib.parse.quote(row[field], safe="/") for field in ("archive", "member")
    )


def get(row):
    path = ROOT / (row["id"] + ".mp3")
    if path.exists():
        return path
    for delay in (1, 4, 8):
        request = urllib.request.Request(url(row), headers={
            "Range": f"bytes=0-{min(int(row['size']), MAX_BYTES)-1}",
            "User-Agent": "RagalabResearch/1.0 (https://github.com/OmkarKovvali/carnatic-music-generation)",
        })
        try:
            with urllib.request.urlopen(request, timeout=55) as response:
                body = response.read(MAX_BYTES)
            if len(body) != min(int(row["size"]), MAX_BYTES):
                raise ValueError("prefix length")
            if len(body) == int(row["size"]) and hashlib.sha1(body).hexdigest() != row["sha1"]:
                raise ValueError("file mismatch")
            path.write_bytes(body)
            time.sleep(.5)
            return path
        except (ValueError, OSError) as exc:
            message = str(exc)
            time.sleep(delay)
    raise ValueError(message)


def fingerprint(wav):
    result = subprocess.run(
        ["fpcalc", "-length", "88", "-json", "-raw", str(wav)],
        capture_output=True,
        check=True,
    )
    data = json.loads(result.stdout)["fingerprint"]
    if isinstance(data,str):
        data = data.split(",")
    return np.asarray(data, dtype=np.int64).astype(np.uint32)


def inspect(row):
    from scipy.io import wavfile
    try:
        path = get(row)
        signal = read_audio(path, 90)
        if len(signal) != SAMPLES:
            return "short", None
        wav = path.with_suffix(".wav")
        wavfile.write(wav, RATE, (signal.clip(-1, 1)*32767).astype("<i2"))
        try:
            sig = fingerprint(wav)
        finally:
            wav.unlink(missing_ok=True)
        if len(sig) < 600:
            return "fingerprint", None
        return hashlib.sha256(path.read_bytes()).hexdigest(), sig[:600]
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        return type(exc).__name__, None


def duplicates(signatures):
    if len(signatures)<2:
        return {}
    from scipy.fft import rfft, irfft
    signatures = np.stack(signatures)
    bits = np.unpackbits(signatures.view("u1").reshape(len(signatures),600,4),axis=2)
    data = 2*bits.astype("f") - 1
    freq = rfft(data, n=1200, axis=1)
    pairs = {}
    for i in range(1,len(freq)):
        dots = np.einsum("jk,ijk->ij",freq[i].conj(),freq[:i])
        agreement = irfft(dots, n=1200, axis=1)
        lags = np.arange(-400,401)
        peak = (agreement[:,lags]/(32*(600-abs(lags)))).max(1)
        for j in np.flatnonzero(peak>.48):
            pairs[i] = int(j)
            break
    return pairs


def assemble(rows):
    ROOT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(3) as pool:
        checks = list(pool.map(inspect,rows))
    counts = Counter()
    clean = []
    sigs = []
    for row, (key,sig) in zip(rows,checks,strict=True):
        if sig is None:
            counts[key]+=1
            continue
        clean.append(dict(row,sha256=key))
        sigs.append(sig)
    matches = duplicates(sigs)
    counts["matched_audio"] = len(matches)
    accepted = [r for i,r in enumerate(clean) if i not in matches]
    selected = []
    for label in sorted({r["raga"] for r in accepted}):
        pool = [r for r in accepted if r["raga"]==label]
        used = Counter()
        for _ in range(min(len(pool),25)):
            next_row = min(pool,key=lambda r:(used[r["artist"]],r["id"]))
            pool.remove(next_row)
            used[next_row["artist"]]+=1
            selected.append(next_row)
        counts["over_quota"]+=len(pool)
    if not selected:
        raise ValueError("No qualifying recordings")
    with (CONFIG/"blind.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(selected[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)
    ledger={"candidates":len(rows),"admitted":len(selected),"excluded":dict(counts),
            "matches":[[clean[i]["id"],clean[j]["id"]] for i,j in matches.items()]}
    (CONFIG/"screening.json").write_text(json.dumps(ledger,indent=2)+"\n")


if __name__ == "__main__":
    assemble(records("screen"))


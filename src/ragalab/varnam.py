import hashlib
import json
import re
import subprocess
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from .data import CACHE, CONFIG, RATE, read_audio
from .listener import load, listen
from .quiz import labels

URL = "https://zenodo.org/records/7726167/files/carnatic_varnam_1.1.zip"
MD5 = "87afaf907e1fbfa5928ef4e93ead1fba"
ARCHIVE = CACHE / "carnatic_varnam_1.1.zip"
VOCABULARY = {
    "abhogi": None,
    "begada": "Bēgaḍa",
    "kalyani": "Kalyāṇi",
    "mohanam": "Mōhanaṁ",
    "sahana": "Sahānā",
    "saveri": "Sāvēri",
    "sri": "Śrī",
}


def manifest():
    CACHE.mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        tmp = ARCHIVE.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "600", "-o", str(tmp), URL], check=True)
        tmp.replace(ARCHIVE)
    with ARCHIVE.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != MD5:
            raise ValueError("Archive checksum mismatch")
    rows = []
    with zipfile.ZipFile(ARCHIVE) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".mp3") or "/Audio/" not in name:
                continue
            match = re.fullmatch(r".*/(\d+)__gopalkoduri__carnatic-varnam-by-(.+)-in-(.+)-raaga\.mp3", name)
            if not match:
                raise ValueError(name)
            code, artist, raga = match.groups()
            path = CACHE / (code + ".mp3")
            path.write_bytes(z.read(name))
            rows.append((code, artist, raga))
    if len({r[0] for r in rows}) != 28 or len(rows) != 28 or {r[2] for r in rows} != set(VOCABULARY):
        raise ValueError("Expected all 28 solo renditions")
    return rows


@lru_cache(maxsize=1)
def checkpoint():
    return load()


def predict(code):
    model = checkpoint()
    names = model["config"]["labels"]
    x = read_audio(CACHE / (code + ".mp3"), 180)
    result = {}
    for duration in [30, 90, 180]:
        clip = x[:duration*RATE]
        try:
            p, sa, voiced = listen(model, clip)
        except (RuntimeError, ValueError):
            result[str(duration)] = {"top3": [], "confidence": 0.0}
            continue
        result[str(duration)] = {
            "top3": names[np.argsort(-p)[:3]].tolist(),
            "confidence": float(p.max()),
            "estimated_sa": round(sa, 2),
            "voiced": round(voiced, 3),
        }
    return result


def main():
    rows = manifest()
    with ProcessPoolExecutor(3) as pool:
        predictions = list(pool.map(predict, [r[0] for r in rows]))
    known = [i for i, r in enumerate(rows) if VOCABULARY[r[2]] is not None]
    unknown = [i for i, r in enumerate(rows) if VOCABULARY[r[2]] is None]
    report = {"in_vocabulary": len(known), "outside": len(unknown)}
    for key in ("30", "90", "180"):
        p = [r[key] for r in predictions]
        high = [i for i, r in enumerate(p) if r["confidence"] >= 0.90]
        report[key] = {
            "top1": sum(VOCABULARY[rows[i][2]] in p[i]["top3"][:1] for i in known),
            "top3": sum(VOCABULARY[rows[i][2]] in p[i]["top3"] for i in known),
            "known_high": len(set(known) & set(high)),
            "outside_high": len(set(unknown) & set(high)),
            "failures": sum(not r["top3"] for r in p),
        }
    report["recordings"] = [
        {"id": row[0], "artist": row[1], "label": row[2], **p}
        for row, p in zip(rows, predictions, strict=True)
    ]
    (CONFIG / "varnam-results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()


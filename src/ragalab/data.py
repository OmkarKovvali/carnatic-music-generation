import csv
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "classifier"
CACHE = ROOT / ".raga"
RATE = 22050
HOP = 196
FPS = RATE / HOP


def records(name):
    with (CONFIG / f"{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def read_audio(path, limit=180):
    result = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-t",
            str(limit),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    x = np.frombuffer(result.stdout, dtype="<f4")
    if len(x) < RATE * 2 or np.max(np.abs(x)) < 1e-6:
        raise ValueError("Need at least two seconds of audible music")
    return x


def track(x, tonic=None):
    import essentia.standard as es

    if tonic is None:
        tonic = es.TonicIndianArtMusic(sampleRate=RATE, frameSize=2048, hopSize=256)(x)
    hz, _ = es.PredominantPitchMelodia(
        sampleRate=RATE, frameSize=2048, hopSize=HOP, minFrequency=75, maxFrequency=1200
    )(x)
    return hz, float(tonic)


def prepare_audio(path):
    dest = CACHE / "clips" / (path.stem + ".wav")
    feat = CACHE / "audio" / (path.stem + ".npz")
    if feat.exists() and dest.exists():
        return
    x = read_audio(path, 65)
    start = min(25 * RATE, max(0, (len(x) - 30 * RATE) // 2))
    x = x[start : start + 30 * RATE]
    if len(x) < RATE * 29:
        raise ValueError(f"Insufficient audio in {path}")
    pcm = np.rint(np.clip(x, -1, 1) * 32767).astype(np.int16)
    wavfile.write(dest, RATE, pcm)
    hz, tonic = track(pcm.astype("f") / 32768)
    np.savez(feat, hz=hz, tonic=tonic, start_s=start / RATE)


def cmd_index(archive):
    with zipfile.ZipFile(archive) as z:
        info = "RagaDataset/Carnatic/_info_/"
        mapping = json.loads(z.read(info + "path_mbid_ragaid.json"))
        names = json.loads(z.read(info + "ragaId_to_ragaName_mapping.json"))
    index = {}
    for row in records("cmd"):
        m = row["mbid"]
        entry = mapping[m]
        if names[entry["ragaid"]] != row["raga"]:
            raise ValueError(m)
        index[m] = entry["path"].replace("/audio/", "/features/")
    return index


def prepare_cmd(args):
    archive, m, prefix = args
    dest = CACHE / "cmd" / (m + ".npz")
    if dest.exists():
        return
    with zipfile.ZipFile(archive) as z:
        tonic = float(z.read(prefix + ".tonicFine"))
        raw = np.fromstring(z.read(prefix + ".pitch"), dtype=float, sep=" ").reshape(
            -1, 2
        )
    if not (0 < tonic < 1000 and abs(raw[2, 0] - 1 / FPS) < 1e-5):
        raise ValueError(m)
    np.savez(dest, hz=raw[::2, 1].astype("f"), tonic=tonic)

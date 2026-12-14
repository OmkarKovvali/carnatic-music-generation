import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from scipy.special import softmax

from .data import CACHE, CONFIG, HOP, RATE, prepare_audio, read_audio, records, track
from .drone import evidence, distance
from .listener import choose, infer, load
from .quiz import labels
from .saraga import remote_prefix
from .train import metric


@lru_cache(maxsize=1)
def checkpoint():
    return load()


def source(row):
    path = CACHE / "sarmp3" / (row["mbid"] + ".mp3")
    body = path.read_bytes() if path.exists() else remote_prefix(row)
    if hashlib.sha256(body).hexdigest() != row["sha256"]:
        raise ValueError(row["mbid"])
    if not path.exists():
        path.write_bytes(body)
    return path


def views(model, x, development):
    import essentia.standard as es

    hz, est = track(x)
    grid = evidence(x, est)
    cfg = model["config"]
    outputs = {}
    inputs = infer(model, hz, est, grid)
    outputs["frozen"] = choose(cfg, *inputs)
    if not development:
        return outputs
    outputs["no_penalty"] = choose(dict(cfg, wrong=0), *inputs)
    for name, options in (
        ("narrow", dict(minFrequency=95, maxFrequency=900)),
        ("strict", dict(voicingTolerance=-0.5)),
        ("permissive", dict(voicingTolerance=0.8)),
    ):
        settings = dict(sampleRate=RATE, frameSize=2048, hopSize=HOP, minFrequency=75, maxFrequency=1200)
        alt, _ = es.PredominantPitchMelodia(**(settings | options))(x)
        try:
            candidates = infer(model, alt, est, grid)
        except ValueError:
            outputs[name] = outputs["frozen"]
        else:
            outputs[name] = choose(cfg, *candidates)

    for name, group in (
        ("consensus", ["frozen", "strict", "permissive", "narrow"]),
        ("soft", ["no_penalty", "permissive"]),
    ):
        parts = [outputs[k][0] for k in group]
        p = softmax(np.mean(np.log(np.maximum(parts, 1e-14)), axis=0))
        best = max(group, key=lambda k: outputs[k][0][p.argmax()])
        outputs[name] = p, outputs[best][1]
    return outputs


def score_one(row):
    model = checkpoint()
    path = source(row)
    prepare_audio(path)
    original = read_audio(CACHE / "clips" / (row["mbid"] + ".wav"))
    long = read_audio(path, 90)
    development = row["split"] == "validation"
    clips = {"original30": original, "first90": long}
    if development:
        clips.update(first30=long[:30*RATE], last30=long[-30*RATE:])
    return {k: views(model, x, development) for k, x in clips.items()}


def run(split):
    rows = [r for r in records("saraga") if r["split"] == split]
    y = np.array([labels().index(r["raga"]) for r in rows])
    sa = np.array([float(r["tonic"]) for r in rows])
    with ProcessPoolExecutor(3) as pool:
        scores = list(pool.map(score_one, rows))
    report = {}
    for excerpt, branches in scores[0].items():
        report[excerpt] = {}
        for branch in branches:
            p, t = map(np.array, zip(*(s[excerpt][branch] for s in scores)))
            item = metric(y, p)
            item["tonic"] = int((abs(distance(t, sa)) <= 50).sum())
            item["nll"] = round(float(-np.log(p[np.arange(len(y)), y].clip(1e-15)).mean()), 5)
            item["brier"] = round(float(np.mean(np.sum((p-np.eye(40)[y])**2,axis=1))),5)
            report[excerpt][branch] = item
    return report


def main():
    for folder in ("sarmp3", "clips", "audio"):
        (CACHE / folder).mkdir(parents=True, exist_ok=True)
    report = {s:run(s) for s in ("validation","test")}
    (CONFIG/"saraga-replay.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()


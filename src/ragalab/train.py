import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .data import CACHE, CONFIG, read_audio, records
from .features import examples, features, normalize
from .model import OFFSETS, PRIOR, WEIGHTS, cues, fit, fit_tonic, rank, scores
from .quiz import labels

MODEL = CONFIG / "raga40.npz"


def load_row(row):
    with np.load(CACHE / "cmd" / (row["mbid"] + ".npz")) as data:
        return examples(data["hz"], float(data["tonic"]))


def dataset(split):
    rows = [r for r in records("cmd") if r["split"] == split]
    with ThreadPoolExecutor(4) as pool:
        x = np.stack(list(pool.map(load_row, rows)))
    names = labels()
    return x, np.array([names.index(r["raga"]) for r in rows])


def metric(y, p):
    order = np.argsort(-p, axis=1, kind="stable")
    hit = order[:, 0] == y
    top3 = (order[:, :3] == y[:, None]).any(axis=1)
    return {
        "n": len(y),
        "classes": len(set(y)),
        "top1": int(hit.sum()),
        "top3": int(top3.sum()),
        "macro_recall": round(float(np.mean([hit[y == i].mean() for i in set(y)])), 4),
    }


def tonic_training():
    inputs = []
    targets = []
    for row in records("saraga"):
        if row["split"] != "train":
            continue
        with np.load(CACHE / "audio" / (row["mbid"] + ".npz")) as d:
            t = float(d["tonic"])
        inputs.append(cues(read_audio(CACHE / "clips" / (row["mbid"] + ".wav")), t))
        delta = 1200 * np.log2(t / float(row["tonic"])) + np.array(OFFSETS)
        targets.append(np.abs((delta + 600) % 1200 - 600) < 50)
    return fit_tonic(inputs, targets)


def train():
    x, y = dataset("train")
    v, w = dataset("validation")
    X = x.reshape(-1, x.shape[-1])
    keep = X.any(axis=1)
    Y = y.repeat(2)[keep]
    table = {}
    for name, weights in WEIGHTS.items():
        model = fit(X[keep], Y, labels(), weights)
        table[name] = {
            "full": metric(w, scores(model, v[:, 0])),
            "excerpt": metric(w, scores(model, v[:, 1])),
        }
        if name == "context":
            np.savez_compressed(MODEL, **model, prior=PRIOR, sa_coef=tonic_training())
    result = {"train_recordings": len(y), "fit_examples": len(Y), "validation": table}
    (CONFIG / "validation.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    return result


def evaluate(split):
    with np.load(MODEL, allow_pickle=False) as saved:
        model = dict(saved)
    x, y = dataset(split)
    pred = scores(model, x)
    names = list(model["labels"])
    rows = [r for r in records("saraga") if r["split"] == split]
    correct = []
    estimated = []
    sa_ok = []
    initial_ok = []
    for row in rows:
        with np.load(CACHE / "audio" / (row["mbid"] + ".npz")) as d:
            ref = float(row["tonic"])
            initial_ok.append(
                abs((1200 * np.log2(float(d["tonic"]) / ref) + 600) % 1200 - 600) <= 50
            )
            known = scores(model, features(normalize(d["hz"], ref)))
            wav = read_audio(CACHE / "clips" / (row["mbid"] + ".wav"))
            auto, sa = rank(model, d["hz"], float(d["tonic"]), wav)
        correct.append(known)
        estimated.append(auto)
        sa_ok.append(abs((1200 * np.log2(sa / ref) + 600) % 1200 - 600) <= 50)

    target = np.array([names.index(r["raga"]) for r in rows])
    summary = {
        "cmd_full": metric(y, pred[:, 0]),
        "cmd_30s": metric(y, pred[:, 1]),
        "saraga_given_sa": metric(target, np.array(correct)),
        "saraga_auto": metric(target, np.array(estimated)),
        "sa_within_50c": int(sum(sa_ok)),
        "initial_sa_within_50c": int(sum(initial_ok)),
    }
    if split == "test":
        report = []
        for kind, truth, logits in [
            ("full", y, pred[:, 0]),
            ("30s", y, pred[:, 1]),
            ("audio", target, np.array(estimated)),
        ]:
            for j, label in enumerate(names):
                mask = truth == j
                if mask.any():
                    report.append(
                        dict(
                            track=kind, raga=label, **metric(truth[mask], logits[mask])
                        )
                    )
        (CONFIG / "per-raga.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        )
    (CONFIG / (split + "-scores.json")).write_text(json.dumps(summary, indent=2) + "\n")
    return summary

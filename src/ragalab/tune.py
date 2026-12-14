import json
import numpy as np
from .data import CACHE, CONFIG, records
from .drone import distance
from .listener import choose, infer, load
from .quiz import labels
from .train import metric


def validation(model):
    for folder, duration in [("audio", 30), ("raw", 90)]:
        for r in records("saraga"):
            if r["split"] != "validation":
                continue
            file = r["mbid"] + ".npz"
            with np.load(CACHE / folder / file) as d:
                hz = d["hz"]
                est = float(d["tonic"])
            ref = float(r["tonic"])
            drone = np.load(CACHE / f"drone{duration}" / (r["mbid"] + ".npy"))
            yield (
                duration,
                r,
                infer(model, hz, est, drone),
                infer(model, hz, est),
                infer(model, hz, ref),
            )


def summarize(model, items, index, acoustic=1.0, wrong=1.0, verbose=False):
    config = dict(model["config"], acoustic=acoustic, wrong=wrong)
    names = labels()
    y, p, t = [], [], []
    for item in items:
        duration, r = item[:2]
        prob, sa = choose(config, *item[index])
        y.append(names.index(r["raga"]))
        p.append(prob)
        t.append(abs(distance(sa, float(r["tonic"]))) < 50)
        if verbose:
            print(
                duration,
                r["mbid"][:8],
                r["raga"],
                names[prob.argmax()],
                round(prob.max(), 2),
                round(distance(sa, float(r["tonic"]))),
            )
    y = np.array(y)
    p = np.array(p)
    n = len(y) // 2
    return dict(
        top1_30=metric(y[:n], p[:n])["top1"],
        top1_90=metric(y[n:], p[n:])["top1"],
        sa=int(sum(t)),
        nll=round(float(-np.log(p[np.arange(len(y)), y]).mean()), 4),
    )


def main():
    model = load(CACHE / "listener.npz")
    items = list(validation(model))
    ledger = {}
    for i, name in [(3, "initial"), (4, "given")]:
        ledger[name] = summarize(model, items, i)
        print(name, ledger[name])
    for acoustic in (0.0, 0.5, 1.0, 2.0, 10.0):
        for wrong in (0.0, 0.5, 1.0):
            key = f"drone={acoustic},wrong={wrong}"
            ledger[key] = summarize(model, items, 2, acoustic, wrong)
            print(key, ledger[key])
    summarize(model, items, 2, 1.0, 0.5, True)
    (CONFIG / "raw-validation.json").write_text(json.dumps(ledger, indent=2) + "\n")


if __name__ == "__main__":
    main()

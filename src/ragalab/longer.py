import json

import numpy as np

from .data import CACHE, CONFIG, RATE, read_audio, records, track
from .model import rank
from .train import MODEL, metric


def main():
    with np.load(MODEL, allow_pickle=False) as saved:
        model = dict(saved)
    names = list(model["labels"])
    durations = []
    predictions = []
    targets = []
    for row in records("saraga"):
        if row["split"] != "test":
            continue
        x = read_audio(CACHE / "sarmp3" / (row["mbid"] + ".mp3"), 90)
        hz, t = track(x)
        logits, _ = rank(model, hz, t, x)
        durations.append(len(x) / RATE)
        targets.append(names.index(row["raga"]))
        predictions.append(logits)
    summary = metric(np.array(targets), np.stack(predictions))
    summary["shorter_seconds"] = [round(d, 2) for d in durations if d < 90]
    (CONFIG / "extended-test.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()

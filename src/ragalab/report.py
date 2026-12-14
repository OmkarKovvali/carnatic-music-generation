import json
from collections import Counter

import numpy as np

from .data import CONFIG, records
from .quiz import labels


def pct(value):
    return f"{100*value:.1f}%"


def report():
    rows = records("blind")
    data = json.loads((CONFIG/"blind-results.json").read_text())
    pred = json.loads((CONFIG/"blind-predictions.json").read_text())
    if [r["id"] for r in rows] != [r["id"] for r in pred]:
        raise ValueError("Roster order changed")
    names = labels()
    scores = np.asarray([r["scores"] for r in pred])
    target = np.asarray([names.index(r["raga"]) for r in rows])
    artists = np.asarray([r["artist"] for r in rows])
    guess = scores.argmax(1)
    valid = scores.max(1)>0
    correct = (guess==target) & valid
    n = len(rows)
    if int(correct.sum())!=data["top1"] or n!=data["n"]:
        raise ValueError("Prediction counts changed")
    lo,hi = data["artist_interval"]
    recalls = [correct[artists==a].mean() for a in sorted(set(artists))]
    lines = [
        "# Independent audio results",
        "",
        "[Protocol](BLIND.md) · [Accepted sources](blind.csv) · [Coverage CSV](blind-coverage.csv) · [All ranks](blind-predictions.json) · [Metrics](blind-results.json)",
        "",
        f"**{data['top1']}/{n} correct ({pct(data['accuracy'])})** on the first 90 seconds. The top three included the credited label on {data['top3']}/{n} ({pct(data['top3']/n)}). Processing failures count as misses ({data['failures']}). The 95% interval from 10,000 resamples of whole leads is {pct(lo)} to {pct(hi)}.",
        "",
        f"This partial benchmark covers {data['classes']}/40 classes, {data['artists']} leads and {n}/1,000 target recordings. The shortfall is {1000-n}. Ragas and performers contribute unequal numbers of items. Equal weighting by represented raga gives {pct(data['macro_recall'])} recall. Equal weighting by lead gives {pct(np.mean(recalls))} accuracy. Neither can substitute for the missing recordings.",
        "",
        "The listener received only mono audio. We locked the model and scoring rule before selection and pinned the roster before scoring. Archive labels can be noisy, particularly when an opening contains tuning or a different passage. We did not remove mistakes after listening. Source identifiers refer to public Internet Archive items. Exact corpus provenance and the limits of duplicate detection are in the protocol.",
        "",
        "## Confidence on this sample",
        "",
        f"Expected calibration error across five equal-width bins was {data['ece5']:.3f}. Higher values indicate a larger average discrepancy between confidence and observed accuracy. The last bin includes 100%.",
        "",
        "| Confidence | Count | Mean estimate | Observed accuracy |",
        "|---|---:|---:|---:|",
    ]
    for b in data["calibration"]:
        lower = round(100*b["lower"])
        avg = pct(b["mean"]) if b["n"] else "—"
        acc = pct(b["correct"]/b["n"]) if b["n"] else "—"
        lines.append(f"| {lower}–{lower+20}% | {b['n']} | {avg} | {acc} |")
    lines += [
        "",
        "## Coverage and errors by raga",
        "",
        "One or two performances provide very little evidence. The last column shows the most common wrong first choice, with ties broken alphabetically.",
        "",
        "| Credited raga | Leads | Recordings | Missing to 25 | First | Top three | Most frequent error |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for j,name in enumerate(names):
        item=data["per_raga"][name]
        counts=Counter(names[i] for i in guess[valid & ~correct & (target==j)])
        error="—"
        if counts:
            key=min(counts,key=lambda k:(-counts[k],k))
            error=f"{key} ({counts[key]})"
        lines.append(f"| {name} | {item['artists']} | {item['n']} | {item['gap']} | {item['first']} | {item['top3']} | {error} |")
    lines += [
        "",
        "## Sampling by credited lead",
        "",
        "These counts describe the sample. Differences in audio quality, era, instrument and repertoire confound comparisons among artists.",
        "",
        "| Lead | Ragas | Recordings | First |",
        "|---|---:|---:|---:|",
    ]
    for name in sorted(set(artists)):
        mask=artists==name
        lines.append(f"| {name} | {len(set(target[mask]))} | {mask.sum()} | {correct[mask].sum()} |")
    (CONFIG/"RESULTS.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report()


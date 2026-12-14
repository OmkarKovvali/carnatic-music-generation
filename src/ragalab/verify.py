import hashlib
import json
from collections import Counter

from .data import CONFIG, records
from .listener import WEIGHTS
from .quiz import labels


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_concert(report, predictions, rows, names):
    lookup = {r["id"]:r for r in rows}
    require(len(set(p["sha256"] for p in predictions)) == len(rows), "Repeated mix")
    require(Counter(p["id"] for p in predictions) == Counter(lookup.keys()), "Unexpected predictions")
    successes = Counter()
    observed = Counter()
    duration = 0.0
    for p in predictions:
        target = names.index(lookup[p["id"]]["raga"])
        successes["old90"] += int(p["old"] == target)
        require(p["listen"] in ("30", "90", "180"), "Invalid policy stop")
        duration += p["seconds" + p["listen"]]
        for key in ("30", "90", "180", "adaptive"):
            stop = p["listen"] if key == "adaptive" else key
            top = p["top"+stop]
            ids = [k for k, prob in top]
            probs = [prob for k, prob in top]
            require(len(top) <= 3 and len(set(ids)) == len(ids), "Repeated rank")
            require(all(0 <= k < len(names) for k in ids), "Invalid class index")
            require(probs == sorted(probs, reverse=True) and all(0 <= q <= 1 for q in probs), "Invalid ranks")
            require(bool(ids) or "error"+stop in p, "Missing prediction")
            hit = target in ids[:1]
            prior = p["old"] == target
            for field, flag in (
                ("top1", hit), ("top3", target in ids), ("wins", hit and not prior),
                ("losses", prior and not hit), ("failures", not ids),
            ):
                observed[key, field] += int(flag)
            if key != "adaptive":
                require(0 <= p["seconds"+key] <= int(key), "Excess listening time")
                if probs and int(key) < int(p["listen"]):
                    require(probs[0] <= .900005, "Listened after confident answer")
        stop = p["listen"]
        if stop != "180" and p["seconds"+stop] == int(stop):
            require(p["top"+stop] and p["top"+stop][0][1] >= .899995, "Early policy stop")
    require(successes["old90"] == report["old90"], "Incorrect baseline")
    require(round(duration/len(rows),2) == report["adaptive"]["mean_seconds"], "Incorrect duration")
    for (key,field), total in observed.items():
        require(report[key][field] == total, f"Inconsistent {field} on {key}")
        require(report[key]["n"] == len(rows), "Incorrect recording count")
        require(report[key]["accuracy"] == round(report[key]["top1"]/len(rows),4), "Incorrect accuracy")


def main():
    report = json.loads((CONFIG/"av-results.json").read_text())
    predictions = json.loads((CONFIG/"av-predictions.json").read_text())
    require(report["model_sha256"] == hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(), "Wrong checkpoint")
    require(report["manifest_sha256"] == hashlib.sha256((CONFIG/"av.csv").read_bytes()).hexdigest(), "Wrong roster")
    check_concert(report, predictions, records("av"), labels())
    print("Recounted all four policies and verified concert provenance")


if __name__ == "__main__":
    main()


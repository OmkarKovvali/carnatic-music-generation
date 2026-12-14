import csv
import json

from .data import CONFIG, records
from .quiz import labels
from .recount import recount


def main():
    rows = records("blind")
    data = json.loads((CONFIG / "blind-results.json").read_text())
    preds = json.loads((CONFIG / "blind-predictions.json").read_text())
    recount(rows, preds, data)
    names = labels()
    with (CONFIG / "blind-ranks.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "id",
                "artist",
                "credited",
                "rank",
                "first",
                "second",
                "third",
                "confidence",
                "source",
            ]
        )
        for row, prediction in zip(rows, preds, strict=True):
            p = prediction["scores"]
            ranking = sorted(range(len(names)), key=lambda i: -p[i])
            if any(p):
                rank = 1 + ranking.index(names.index(row["raga"]))
                guesses = [names[i] for i in ranking[:3]]
            else:
                rank, guesses = "", ["", "", ""]
            writer.writerow(
                [
                    row["id"],
                    row["artist"],
                    row["raga"],
                    rank,
                    *guesses,
                    f"{max(p):.6f}",
                    "https://archive.org/details/" + row["archive"],
                ]
            )


if __name__ == "__main__":
    main()

import csv
import json
from concurrent.futures import ThreadPoolExecutor


from .blind import summarize, validate
from .data import CONFIG, records
from .quiz import labels
from .screen import ROOT, duplicates, inspect


def preflight(rows):
    validate(rows)
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        results=list(pool.map(inspect,rows))
    retries = [i for i,(digest,_) in enumerate(results) if digest!=rows[i]["sha256"]]
    for i in retries:
        results[i]=inspect(rows[i])
    for row,(digest,sig) in zip(rows,results,strict=True):
        if digest!=row["sha256"] or sig is None:
            raise ValueError(f"Waveform integrity failed for {row['id']}: {digest}")
    matched = duplicates([sig for _,sig in results])
    if matched:
        raise ValueError([(rows[i]["id"],rows[j]["id"]) for i,j in matched.items()])
    print(f"Verified {len(rows)} distinct sources")


def recount(rows,predictions,report):
    validate(rows)
    if report != summarize(rows,predictions):
        raise ValueError("Report did not reproduce")
    names = labels()
    counts={name:[0,0,0] for name in names}
    for row,prediction in zip(rows,predictions,strict=True):
        values=prediction["scores"]
        if len(values)!=40 or not all(0<=x<=1 for x in values):
            raise ValueError("Malformed scores")
        order=sorted(range(len(names)),key=lambda i:-values[i])
        group=counts[row["raga"]]
        group[0]+=1
        if not any(values):
            continue
        if abs(sum(values)-1)>1e-5:
            raise ValueError("Scores do not sum to one")
        target=names.index(row["raga"])
        group[1]+=int(target==order[0])
        group[2]+=int(target in order[:3])
    totals=[sum(col) for col in zip(*counts.values())]
    if totals != [report["n"],report["top1"],report["top3"]]:
        raise ValueError("Independent count differs")
    with (CONFIG/"blind-coverage.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["raga","recordings","gap","leads","top1","top3"])
        for name,(n,one,three) in counts.items():
            info=report["per_raga"][name]
            if (n,one,three)!=(info["n"],info["first"],info["top3"]):
                raise ValueError(name)
            writer.writerow([name,n,25-n,info["artists"],one,three])


def main():
    import sys
    rows=records("blind")
    if sys.argv[1:] == ["before"]:
        preflight(rows)
    elif sys.argv[1:] == ["after"]:
        recount(rows,json.loads((CONFIG/"blind-predictions.json").read_text()),
            json.loads((CONFIG/"blind-results.json").read_text()))
    else:
        raise ValueError("Use before or after")


if __name__=="__main__":
    main()


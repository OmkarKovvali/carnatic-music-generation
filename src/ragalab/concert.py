import argparse
import hashlib
import json
import os
import subprocess
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from .data import CACHE, CONFIG, RATE, read_audio, records, track
from .drone import evidence
from .listener import WEIGHTS, choose, infer, load
from .model import rank
from .saraga import remote_prefix
from .train import MODEL, metric

URL = "https://zenodo.org/records/15102483/files/saraga%20audio.zip"
DURATIONS = (30, 90, 180)


def verify(rows):
    def normalize(s):
        return "".join(c for c in s.lower() if c.isalpha())

    prior = {
        normalize(r["artist"])
        for source in ("cmd", "saraga")
        for r in records(source)
    }
    artists = {normalize(r["artist"]) for r in rows}
    if len(rows) != 107 or len(artists) != 35 or artists & prior:
        raise ValueError("Unexpected roster or known lead artist")
    if len({r["raga"] for r in rows}) != 35 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected coverage or repeated track")
    for r in rows:
        if hashlib.sha256(r["member"].encode()).hexdigest()[:16] != r["id"]:
            raise ValueError("Invalid AV identifier")


def fetch(row):
    path = CACHE / "av" / (row["id"] + ".wav")
    if not path.exists():
        data = remote_prefix(row, URL)
        if data[:4] != b"RIFF" or len(data) != int(row["prefix_bytes"]):
            raise ValueError(row["id"])
        path.write_bytes(data)
    if path.stat().st_size != int(row["prefix_bytes"]):
        raise ValueError("Incomplete cached mix")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(y, p, artists, base):
    if not np.isfinite(p).all() or (p<0).any() or not np.all(np.isclose(p.sum(1),1) | (p.sum(1)==0)):
        raise ValueError("Malformed probability vector")
    result = metric(y, p)
    good = (p.argmax(1) == y) & (p.max(1) > 0)
    failed = p.max(1) == 0
    result["failures"] = int(failed.sum())
    result["top1"] = int(good.sum())
    order = np.argsort(-p, axis=1, kind="stable")
    result["top3"] = int(((order[:, :3] == y[:, None]).any(1) & ~failed).sum())
    result["macro_recall"] = round(float(np.mean([good[y == i].mean() for i in set(y)])), 4)
    result["accuracy"] = round(float(good.mean()), 4)
    result["wins"] = int((good & ~base).sum())
    result["losses"] = int((~good & base).sum())
    rng = np.random.default_rng(953)
    _, idx = np.unique(artists, return_inverse=True)
    draws = rng.integers(idx.max()+1, size=(10000,idx.max()+1))
    counts = np.bincount(idx)[draws].sum(1)
    for key, values in (("accuracy_ci", good), ("gain_ci", good.astype(int)-base)):
        stats = np.bincount(idx, weights=values)[draws].sum(1) / counts
        result[key] = np.quantile(stats,[.025,.975]).round(4).tolist()
    if (~failed).any():
        target = y[~failed]
        pred = p[~failed]
        conf = pred.max(1)
        hit = good[~failed]
        bins = np.minimum((conf*5).astype(int),4)
        result["ece5"] = round(float(sum(abs((conf[ bins==j]-hit[bins==j]).sum()) for j in range(5))/len(conf)),4)
        result["brier"] = round(float(np.mean(((np.eye(40)[target]-pred)**2).sum(1))),4)
        result["nll"] = round(float(-np.log(pred[np.arange(len(pred)),target].clip(1e-15)).mean()),4)
        result["high_confidence"] = {"n":int((conf>=.9).sum()),"correct":int(hit[conf>=.9].sum())}
    return result


@lru_cache(maxsize=1)
def checkpoints():
    model = load()
    old = dict(np.load(MODEL,allow_pickle=False))
    names = model["config"]["labels"].tolist()
    if names != old["labels"].tolist():
        raise ValueError("Class order changed")
    return model,old,names


def predict_mix(r):
    model,old,_ = checkpoints()
    path = CACHE / "av" / (r["id"]+".wav")
    digest = fetch(r)
    item = {"id":r["id"],"sha256":digest}
    for sec in DURATIONS:
        key = str(sec)
        item["seconds"+key] = 0.0
        try:
            x = read_audio(path,sec)
            item["seconds"+key] = round(len(x)/RATE,3)
            hz, t = track(x)
        except (RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
            item["error"+key] = str(exc)
            item[key] = [0.]*40
            if sec==90:
                item["old"] = -1
            continue
        if sec == 90:
            try:
                item["old"] = int(rank(old,hz,t,x)[0].argmax())
            except (ValueError,RuntimeError):
                item["old"] = -1
        try:
            scores = infer(model,hz,t,evidence(x,t))
            p, sa = choose(model["config"],*scores)
            item["sa"+key] = round(sa,3)
            item[key] = p.tolist()
        except (ValueError,RuntimeError) as exc:
            item["error"+key] = str(exc)
            item[key] = [0.]*40
    item["listen"] = next((k for k in ("30","90") if max(item[k])>=.90 or 0 < item["seconds"+k] < int(k)),"180")
    return item


def evaluate(rows):
    _,_,names = checkpoints()
    results = []
    with ProcessPoolExecutor(int(os.environ.get("RAGA_WORKERS","2"))) as pool:
        for item in pool.map(predict_mix,rows):
            results.append(item)
            print(len(results),flush=True)
    if len({r["sha256"] for r in results}) != len(rows):
        raise ValueError("Duplicate audio prefixes")
    y = np.array([names.index(r["raga"]) for r in rows])
    artists = np.array([r["artist"] for r in rows])
    base = np.array([r["old"] for r in results]) == y
    report = {"manifest_sha256":hashlib.sha256((CONFIG/"av.csv").read_bytes()).hexdigest(),"old90":int(base.sum()),"model_sha256":hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()}
    for k in ["30","90","180","adaptive"]:
        p = np.array([r[r["listen"] if k=="adaptive" else k] for r in results])
        report[k] = summarize(y,p,artists,base)
    report["adaptive"]["mean_seconds"] = round(float(np.mean([r["seconds"+r["listen"]] for r in results])),2)
    for row in results:
        for sec in DURATIONS:
            key = str(sec)
            p = np.array(row.pop(key))
            row["top"+key] = [[int(i),round(float(p[i]),5)] for i in np.argsort(-p)[:3] if p[i]>0]
    (CONFIG/"av-results.json").write_text(json.dumps(report,indent=2)+"\n")
    (CONFIG/"av-predictions.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(report,indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command",choices=["fetch","evaluate"])
    args=parser.parse_args()
    rows=records("av")
    verify(rows)
    (CACHE/"av").mkdir(parents=True,exist_ok=True)
    if args.command == "fetch":
        with ThreadPoolExecutor(4) as pool:
            for i,_ in enumerate(pool.map(fetch,rows)):
                print(i+1,flush=True)
    else:
        evaluate(rows)


if __name__ == "__main__":
    main()


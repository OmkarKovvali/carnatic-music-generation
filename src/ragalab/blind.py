import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from .data import CONFIG, read_audio, records
from .listener import WEIGHTS, listen, load
from .quiz import labels
from .screen import ROOT, SAMPLES, get


@lru_cache(maxsize=1)
def checkpoint():
    return load()


def predict(item):
    signal = read_audio(get(item),90)
    if len(signal) != SAMPLES:
        raise ValueError("Duration changed")
    if hashlib.sha256(get(item).read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError("Mix differs from preflight")
    try:
        probs, sa, voiced = listen(checkpoint(), signal)
    except (ValueError,RuntimeError):
        return {"id":item["id"], "scores":[0.0]*40}
    if not np.isfinite(probs).all() or not np.isclose(probs.sum(),1):
        raise ValueError("Malformed scores")
    return {"id":item["id"], "scores":probs.tolist(), "sa_hz":round(sa,2), "voiced":round(voiced,4)}


def summarize(rows,predictions):
    names = labels()
    if [r["id"] for r in rows] != [r["id"] for r in predictions]:
        raise ValueError("Mismatched item order")
    y = np.array([names.index(r["raga"]) for r in rows])
    p = np.array([r["scores"] for r in predictions])
    ranks = np.argsort(-p,axis=1,kind="stable")
    valid = p.max(1)>0
    first = valid & (ranks[:,0]==y)
    third = valid & (ranks[:,:3]==y[:,None]).any(1)
    artists,ids = np.unique([r["artist"] for r in rows],return_inverse=True)
    rng = np.random.default_rng(953)
    boot = rng.integers(len(artists),size=(10000,len(artists)))
    sample_sizes = np.bincount(ids)[boot].sum(1)
    values = np.bincount(ids,weights=first)[boot].sum(1)/sample_sizes
    table={}
    for j,name in enumerate(names):
        m = y==j
        table[name] = {"n":int(m.sum()), "gap":25-int(m.sum()), "first":int(first[m].sum()), 
                       "top3":int(third[m].sum()),"artists":len(set(ids[m]))}
    avg = np.mean([r["first"]/r["n"] for r in table.values() if r["n"]])
    calibration=[]
    confidence = p.max(1)
    bins = np.minimum(np.floor(5*confidence),4)
    for i in range(5):
        m = valid & (bins==i)
        calibration.append({"lower":i/5,"n":int(m.sum()),"correct":int(first[m].sum()),
                            "mean":float(confidence[m].mean()) if m.any() else None})
    gap = sum(abs(r["correct"]-r["n"]*r["mean"]) for r in calibration if r["n"])
    return {
        "target":1000,"n":len(rows),"gap":1000-len(rows),"classes":len(set(y)),
        "artists":len(artists),"top1":int(first.sum()),"top3":int(third.sum()),
        "accuracy":float(first.mean()),"artist_interval":np.quantile(values,[.025,.975]).tolist(),
        "macro_recall":float(avg),"failures":int((~valid).sum()),
        "calibration":calibration,"ece5":gap/int(valid.sum()) if valid.any() else None,
        "per_raga":table,
        "manifest_sha256":hashlib.sha256((CONFIG/"blind.csv").read_bytes()).hexdigest(),
        "model_sha256":hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
    }


def validate(rows):
    past = {r["artist"].lower().replace(" ","") for corpus in ("cmd","saraga","av") for r in records(corpus)}
    if not rows or max(Counter(r["raga"] for r in rows).values())>25:
        raise ValueError("Check class quotas")
    for key in ["id","sha1","sha256"]:
        if len({r[key] for r in rows})!=len(rows):
            raise ValueError("Repeated recording")
    for pair in (("archive","raga"),("artist","composition","raga")):
        if len({tuple(r[k] for k in pair) for r in rows})!=len(rows):
            raise ValueError("Repeated performance group")
    for r in rows:
        if r["artist"].lower().replace(" ","") in past or r["raga"] not in labels():
            raise ValueError("Seen lead or unknown class")


def main():
    rows=records("blind")
    validate(rows)
    ROOT.mkdir(exist_ok=True, parents=True)
    inputs=[{k:r[k] for k in ("id","archive","member","size","sha1","sha256")} for r in rows]
    with ProcessPoolExecutor(3) as pool:
        predictions=list(pool.map(predict,inputs))
    report=summarize(rows,predictions)
    (CONFIG/"blind-results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    (CONFIG/"blind-predictions.json").write_text(json.dumps(predictions,indent=2)+"\n")


if __name__=="__main__":
    main()


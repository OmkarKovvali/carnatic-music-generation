import json
from time import perf_counter

import numpy as np
import torch
from scipy.special import log_softmax, logsumexp

from .controlled import OUT, assignments, dev
from .ctrlscore import details, item, models, raw
from .data import CACHE, CONFIG, FPS
from .drone import GRID, candidates
from .features import features, normalize
from .listener import encode
from .measure import measure
from .quadratic import apply


def votes(model, hz, sa, prior, wide):
    poly, nets = model[2], model[1]
    cs = normalize(hz, sa[0])[None] - 1200 * np.log2(sa[:, None] / sa[0])
    z = apply(poly, np.stack([features(c) for c in cs])) * 8.13336
    z = z - z.mean(axis=1, keepdims=True)
    variants = []
    for step in [3.0, 2.5, 3.6] if wide else [3.0]:
        q = cs[:, np.arange(0, len(hz), step).astype(int)]
        idx = encode(
            (q[:, None, :] + np.array([0.0, -10.0, 10.0])[None, :, None]).reshape(
                -1, q.shape[-1]
            )
        )
        x = torch.as_tensor(idx)
        variants.append(
            np.array([net(x).numpy().reshape(len(cs), 3, -1) for net in nets])
        )
    v = np.stack(variants)

    def fusion(g):
        a = g[:, :40] * 0.54115
        return z + a - a.mean(1, keepdims=True) + prior[:, None] - g[:, 40, None]

    def blend(g):
        return fusion(g[0]) * 0.5 + fusion(g[1]) * 0.5

    center = fusion(v[0, 0, :, 0])
    joint = blend(v.mean((0, 3)))
    return {
        "base": center,
        "vote": fusion(v[:, 0].mean((0, 2))),
        "both": joint,
        "marginal": logsumexp(joint, axis=0)[None],
        "pooled": logsumexp(
            log_softmax(joint, axis=1) + log_softmax(prior)[:, None], axis=0
        )[None],
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    assignment = assignments()
    known = {r["mbid"] for r in dev("cmd")}
    items = []
    for fold in range(3):
        model = models(
            [r for r in dev("saraga") if assignment[r["artist"]] != fold], fold
        )
        for r in dev("saraga"):
            if assignment[r["artist"]] != fold:
                continue
            for sec in (30, 90):
                data = raw(r, sec)
                row = item(r, sec, fold)
                curve = data["drone"] @ model[0]
                ids = candidates(curve)
                t = perf_counter()
                scores = votes(
                    model, data["hz"], GRID[ids], curve[ids] - curve.max(), True
                )
                row["times"] = [perf_counter() - t]
                row["p"] = {k: details(v) for k, v in scores.items()}
                if r["mbid"] in known:
                    ref = np.array([float(r["tonic"])])
                    with np.load(CACHE / "cmd" / (r["mbid"] + ".npz")) as d:
                        field = d["hz"][: round(float(data["duration"]) * FPS)]
                        row["ref_cents"] = float(
                            1200 * np.log2(float(d["tonic"]) / ref[0])
                        )
                    for key, hz in [("fixed", data["hz"]), ("fixed_published", field)]:
                        out = votes(model, hz, ref, np.zeros(1), False)
                        row["p"][key] = details(out["base"])
                items.append(row)
    baseline = json.loads((OUT / "results.json").read_text())["raw"]
    for left, right in zip(items, baseline, strict=True):
        if left["id"] != right["id"] or left["p"]["base"][0] != right["p"]["base"][0]:
            raise ValueError("Baseline discrepancy")
    result = {}
    for sec in (30, 90):
        sample = [r for r in items if r["duration"] == sec]
        pairs = [r for r in sample if "fixed" in r["p"]]
        result[f"raw{sec}"] = measure(
            sample, ["base", "vote", "both", "marginal", "pooled"]
        )
        result[f"matched{sec}"] = measure(pairs, ["base", "fixed", "fixed_published"])
    for key, value in result.items():
        print(key, {m: d["correct"] for m, d in value["methods"].items()})
    (CONFIG / "robustness.json").write_text(
        json.dumps({"summary": result, "items": items}, ensure_ascii=False, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()

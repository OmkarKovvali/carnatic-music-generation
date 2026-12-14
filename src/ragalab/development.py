import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .controlled import OUT, assignments, dev, train
from .data import CACHE, CONFIG, cmd_index, prepare_cmd
from .saraga import remote_prefix
from .windows import extract


def prepare(archive):
    with archive.open("rb") as fh:
        if (
            hashlib.file_digest(fh, "md5").hexdigest()
            != "5dfc26dd1c2652ab75a62faec7f45f08"
        ):
            raise ValueError("Unexpected feature release")
    for name in ("cmd", "windows", "sarmp3", "controlled"):
        (CACHE / name).mkdir(parents=True, exist_ok=True)
    rows = dev("cmd")
    index = cmd_index(archive)
    with ProcessPoolExecutor(6) as pool:
        list(
            pool.map(
                prepare_cmd, [(archive, r["mbid"], index[r["mbid"]]) for r in rows]
            )
        )
        list(pool.map(extract, rows))
    for row in dev("saraga"):
        path = CACHE / "sarmp3" / (row["mbid"] + ".mp3")
        body = path.read_bytes() if path.exists() else remote_prefix(row)
        if hashlib.sha256(body).hexdigest() != row["sha256"]:
            raise ValueError(row["mbid"])
        if not path.exists():
            path.write_bytes(body)


def export():
    import torch

    from .controlled import contours
    from .listener import encode
    from .support import embedding

    rows = [r for r in dev("cmd") if r["split"] == "train"]
    train(3, rows, True)
    model = torch.jit.load(str(OUT / "net-3-1.pt"), map_location="cpu").eval()
    weights = {
        k: v.numpy() for k, v in model.state_dict().items() if int(k.split(".")[1]) < 26
    }
    with torch.inference_mode():
        for c in contours(rows[:3]):
            c = c[:10000]
            x = torch.as_tensor(encode(c[::3])[None])
            for name, layer in model.layers.named_children():
                if name == "26":
                    break
                x = layer(x)
                if name == "0":
                    x = x.transpose(1, 2)
            np.testing.assert_allclose(embedding(weights, c), x.numpy()[0], atol=0.0001)
    np.savez_compressed(OUT / "phrase-encoder.npz", **weights)


def verify():
    from .measure import measure

    folds = assignments()
    if folds != json.loads((CONFIG / "development-folds.json").read_text()):
        raise ValueError("Grouping changed")
    predictions = json.loads((CONFIG / "development-predictions.json").read_text())
    metrics = json.loads((CONFIG / "controlled.json").read_text())
    for name, group in [("cmd", "cmd"), ("raw", "saraga")]:
        rows = {r["mbid"]: r for r in dev(group)}
        for duration in (30, 90):
            items = [r for r in predictions[name] if r["duration"] == duration]
            if len(items) != len(rows) or {r["id"] for r in items} != set(rows):
                raise ValueError("Incomplete recording IDs")
            for item in items:
                row = rows[item["id"]]
                if (row["artist"], folds[row["artist"]]) != (
                    item["artist"],
                    item["fold"],
                ):
                    raise ValueError("Artist overlap")
            parts = {name: items}
            if name == "raw":
                parts["paired"] = [r for r in items if "published" in r["p"]]
            for key, part in parts.items():
                saved = metrics[f"{key}{duration}"]
                computed = measure(part, sorted(saved["methods"]))
                if any(saved[k] != v for k, v in computed.items()):
                    raise ValueError("Score mismatch")
    print("Verified grouped development rosters and metrics")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path)
    action.add_argument("--export", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
    elif args.export:
        export()
    else:
        verify()

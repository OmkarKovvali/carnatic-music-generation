import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .data import CACHE, cmd_index, prepare_audio, prepare_cmd, read_audio, track
from .model import rank
from .quiz import load_answers, make_quiz, score
from .train import MODEL, evaluate, train


def predict(path, sa, seconds):
    x = read_audio(path, seconds)
    hz, tonic = track(x, sa)
    with np.load(MODEL, allow_pickle=False) as model:
        raw, chosen = rank(model, hz, tonic, x if sa is None else None)
        result = [str(model["labels"][j]) for j in np.argsort(-raw)[:3]]
    return {
        "top3": result,
        "sa_hz": round(chosen, 2),
        "sa_source": "given" if sa else "estimated",
        "voiced_fraction": round(float(np.mean(hz > 0)), 3),
    }


def main():
    parser = argparse.ArgumentParser(prog="python -m ragalab")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("file", type=Path)
    p.add_argument("--sa", type=float)
    p.add_argument("--seconds", type=int, default=180)
    p = sub.add_parser("prepare")
    p.add_argument("--cmd-zip", type=Path)
    p.add_argument("--saraga-zip", type=Path)
    p.add_argument("--fetch-clips", action="store_true")
    sub.add_parser("train")
    p = sub.add_parser("evaluate")
    p.add_argument("split", choices=["test", "validation"])
    p = sub.add_parser("quiz")
    p.add_argument("out", type=Path)
    p.add_argument("--lesson", action="store_true")
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--split", choices=["test", "validation"], default="test")
    p = sub.add_parser("score")
    p.add_argument("key", type=Path)
    p.add_argument("--lesson", action="store_true")
    p.add_argument("answers", type=Path)
    p.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.cmd == "prepare":
        if not (args.cmd_zip or args.saraga_zip or args.fetch_clips):
            parser.error("Specify a dataset")
        for name in ["cmd", "clips", "audio", "sarmp3"]:
            (CACHE / name).mkdir(exist_ok=True, parents=True)
        if args.cmd_zip:
            index = cmd_index(args.cmd_zip)
            with ThreadPoolExecutor(4) as pool:
                list(
                    pool.map(
                        prepare_cmd, ((args.cmd_zip, m, p) for m, p in index.items())
                    )
                )
        if args.saraga_zip or args.fetch_clips:
            from .saraga import sources

            for path in sources(args.saraga_zip):
                prepare_audio(path)
        return
    if args.cmd == "predict":
        if args.seconds < 2 or (
            args.sa is not None and (args.sa <= 0 or not np.isfinite(args.sa))
        ):
            parser.error("Use a positive tonic and at least two seconds")
        result = predict(args.file, args.sa, args.seconds)
    if args.cmd == "train":
        result = train()
    if args.cmd == "evaluate":
        result = evaluate(args.split)
    if args.cmd == "quiz":
        make_quiz(args.out, args.seed, args.split, args.lesson)
        return
    if args.cmd == "score":
        result = score(
            load_answers(args.key), load_answers(args.answers), args.limit, args.lesson
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

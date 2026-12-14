import argparse
import json
from pathlib import Path

import numpy as np

from .data import read_audio, track
from .model import rank
from .quiz import LESSON
from .train import MODEL


def respond(folder, lesson):
    responses = {}
    with np.load(MODEL, allow_pickle=False) as saved:
        model = dict(saved)
    for path in sorted(folder.glob("q*.wav")):
        x = read_audio(path, 30)
        hz, sa = track(x)
        raw, _ = rank(model, hz, sa, x)
        ids = [int(i) + 1 for i in np.argsort(-raw)]
        responses[path.stem] = [i for i in ids if not lesson or i in LESSON][:3]
    return responses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("blind", type=Path)
    parser.add_argument("--lesson", action="store_true")
    args = parser.parse_args()
    print(json.dumps(respond(args.blind, args.lesson), indent=2))


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .score import compose
from .sound import SR, render


def main():
    parser = argparse.ArgumentParser(description="A miniature violin alapana in Begada")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", type=Path, default=Path("renders"))
    args = parser.parse_args()
    score = compose(args.seed)
    samples = render(score)
    args.out.mkdir(parents=True, exist_ok=True)
    base = args.out / f"begada-{args.seed}"
    wavfile.write(
        base.with_suffix(".wav"), SR, np.rint(samples * 32767).astype(np.int16)
    )
    base.with_suffix(".json").write_text(json.dumps(score, indent=2) + "\n")


if __name__ == "__main__":
    main()

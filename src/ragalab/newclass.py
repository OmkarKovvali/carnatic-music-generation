import numpy as np

from .controlled import NAMES, assignments, dev, train


def halves():
    return np.random.default_rng(921).permutation(40) % 2


def main():
    by_artist = assignments()
    split = halves()
    for fold in range(3):
        for reserved in (0, 1):
            base = [
                r
                for r in dev("cmd")
                if by_artist[r["artist"]] != fold
                and split[NAMES.index(r["raga"])] != reserved
            ]
            assert len({r["raga"] for r in base}) == 20
            train(fold, base, True, 2400, f"-reserve{reserved}")


if __name__ == "__main__":
    main()

import numpy as np

from .data import CONFIG
from .features import sections
from .quiz import labels
from .train import dataset

INTRO = """# Listening cards for 40 Carnatic ragas

These are empirical listening cues derived from the training set alone. Each row averages complete performances equally. Use the numbers to narrow alternatives and then compare the sound and direction of phrases. Do not treat a bin as a mandatory swara or a pair as a transcribed prayoga.

1. Find Sa by listening for a repeated point of resolution against the drone. Each 100 cents roughly equals one keyboard semitone. The pitch at the next octave is 1,200 cents. These cards fold octaves together.
2. **Dwell** lists four regions with the most low-motion pitch mass, excluding the usually strong Sa and Pa. The fourth can be weak. Region labels round to 100 cents solely for readability. 100 is near R₁, 200 R₂/G₁, 300 G₂/R₃, 400 G₃, 500 M₁, 600 M₂, 800 D₁, 900 D₂/N₁, 1000 N₂/D₃ and 1100 N₃. A bend crossing a region does not imply a distinct scale degree.
3. **Check against** is the closest other training centroid in the two short-lag distributions. The pair in the next column is more prominent in this class than in that neighbor, and the last column favors the neighbor. Each pair samples the line about 230 ms apart. A return, an octave crossing or an intervening note can all occur within the interval.
4. Compare several independent phrases. A quick ornament may explain a pair better than a step between two stable notes. If the evidence is ambiguous, keep the neighbor among your three choices.

| ID | Raga | Training tracks | Dwell in cents | Check against | Favors this raga | Favors neighbor |
|---:|---|---:|---|---|---|---|
"""


def contrast(p, q):
    diff = (np.sqrt(p) - np.sqrt(q)) * np.sqrt(p)
    np.fill_diagonal(diff, -np.inf)
    i, j = np.unravel_index(np.argmax(diff), diff.shape)
    return f"{100 * i} → {100 * j}"


def cards():
    data, y = dataset("train")
    names = labels()
    m = np.stack([np.mean(data[y == i, 0] ** 2, axis=0) for i in range(len(names))])
    parts = dict(sections())
    short = m[:, parts["short"]]
    d = np.sqrt(short) @ np.sqrt(short).T
    np.fill_diagonal(d, -np.inf)
    pairs = short.reshape(-1, 2, 24, 24)[:, 1]
    weights = (
        np.eye(12)[((np.arange(24) + 1) // 2) % 12] * 0.5
        + np.eye(12)[np.arange(24) // 2] * 0.5
    )
    coarse = weights.T @ pairs @ weights
    rests = np.roll(m[:, parts["rest"]], 10, axis=1).reshape(-1, 12, 20).sum(2)
    rests[:, [0, 7]] = 0
    lines = []
    for i, name in enumerate(names):
        j = np.argmax(d[i])
        a, b = coarse[i], coarse[j]
        peaks = ", ".join(str(k * 100) for k in np.argsort(-rests[i])[:4])
        lines.append(
            f"| {i + 1} | {name} | {int(sum(y == i))} | {peaks} | {names[j]} | {contrast(a, b)} | {contrast(b, a)} |"
        )
    return INTRO + "\n".join(lines) + "\n"


if __name__ == "__main__":
    (CONFIG / "CARDS.md").write_text(cards(), encoding="utf8")

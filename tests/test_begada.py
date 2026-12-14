import json
import unittest
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from begada.score import compose
from begada.sound import SR, render

RENDERS = Path(__file__).resolve().parents[1] / "renders"


def notes(phrase):
    return [n for b in phrase["bows"] for n in b["notes"]]


def melody(score):
    return tuple("".join(n["swara"] for n in notes(p)) for p in score["phrases"])


class GrammarTests(unittest.TestCase):
    def test_continuous_bends_and_free_time(self):
        for seed in range(-32, 480):
            with self.subTest(seed=seed):
                score = compose(seed)
                self.assertEqual(score, compose(seed))
                lines = score["phrases"]
                self.assertEqual(melody(score)[-1][-1], "S")
                self.assertIn("s", "".join(melody(score)))
                previous = 0
                for line in lines:
                    self.assertGreater(line["start_s"], previous)
                    start = line["start_s"]
                    last = None
                    for note in notes(line):
                        self.assertAlmostEqual(start, note["start_s"], places=5)
                        points = note["knots_s_cents"]
                        self.assertEqual(points[0][0], 0)
                        if last is not None:
                            self.assertEqual(last, points[0][1])
                        self.assertTrue(all(a[0] < b[0] for a, b in pairwise(points)))
                        start += points[-1][0]
                        last = points[-1][1]
                    self.assertAlmostEqual(line["end_s"], start, places=5)
                    previous = line["end_s"]
                self.assertAlmostEqual(previous, 29.08, places=4)

    def test_different_melodic_paths(self):
        self.assertGreater(len({melody(compose(i)) for i in range(128)}), 120)
        scores = [compose(i) for i in (55, 44, 108)]
        for a, b in combinations(scores, 2):
            self.assertNotEqual(melody(a)[0], melody(b)[0])
            self.assertGreaterEqual(
                sum(x != y for x, y in zip(melody(a), melody(b))), 4
            )
        for score in scores:
            gestures = {n["gamaka"] for p in score["phrases"] for n in notes(p)}
            self.assertTrue({"Begada Ma", "Begada Ni"} <= gestures)


class AudioTests(unittest.TestCase):
    def test_render_from_symbolic_trace(self):
        score = json.loads(json.dumps(compose(-73)))
        x = render(score)
        self.assertEqual(x.shape, (30 * SR, 2))
        self.assertTrue(np.isfinite(x).all())
        self.assertAlmostEqual(float(np.max(np.abs(x))), 0.88)
        self.assertTrue(np.all(np.abs(x[[0, -1]]) < 1e-5))

    def test_release_files(self):
        for seed in (55, 44, 108):
            base = RENDERS / f"begada-{seed}"
            trace = json.loads(base.with_suffix(".json").read_text())
            self.assertEqual(trace, compose(seed))
            rate, x = wavfile.read(base.with_suffix(".wav"))
            self.assertEqual(rate, 48000)
            self.assertEqual(x.shape, (1440000, 2))
            self.assertEqual(x.dtype, np.int16)
            self.assertLess(np.max(np.abs(x.astype(float))), 32767)
            self.assertTrue(np.all(np.std(x.reshape(30, -1), axis=1) > 100))


if __name__ == "__main__":
    unittest.main()

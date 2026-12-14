import unittest
from unittest.mock import patch

import numpy as np

from ragalab.classify import classify
from ragalab.concert import summarize, verify
from ragalab.data import RATE, records
from ragalab.drone import GRID, candidates, distance
from ragalab.listener import choose, infer, load
from ragalab.quiz import labels


class ListenerTests(unittest.TestCase):
    def test_roster(self):
        rows = records("av")
        verify(rows)
        with self.assertRaises(ValueError):
            verify(rows[:-1] + [rows[0]])

    def test_octave_and_peak_separation(self):
        np.testing.assert_allclose(distance(2 * GRID, GRID), 0, atol=1e-6)
        curve = np.zeros(len(GRID))
        curve[[239, 0, 100, 200]] = [8, 7, 6, 5]
        self.assertEqual(candidates(curve).tolist(), [239, 100, 200])

    def test_checkpoint(self):
        model = load()
        self.assertEqual(model["config"]["labels"].tolist(), labels())
        hz = 145 * 2 ** (np.sin(np.arange(3500) / 18) / 6)
        predictions = []
        for multiplier in (1.0, 1.32):
            args = infer(model, hz * multiplier, 145 * multiplier)
            p, sa = choose(model["config"], *args)
            self.assertAlmostEqual(sa, 145 * multiplier)
            self.assertAlmostEqual(float(p.sum()), 1.0, places=5)
            predictions.append(p)
        np.testing.assert_allclose(*predictions, atol=1e-4)

    def test_failures_are_misses(self):
        y = np.array([0, 0, 2])
        p = np.zeros((3, 40))
        p[0, 0] = 1
        p[2, 2] = 1
        result = summarize(y, p, np.array(["a", "a", "b"]), np.zeros(3, bool))
        self.assertEqual(result["failures"], 1)
        self.assertEqual(result["top1"], 2)
        self.assertEqual(result["top3"], 2)
        self.assertEqual(result["macro_recall"], 0.75)

    def test_adaptive(self):
        model = {"config": {"labels": labels()}}
        uncertain = np.full(40, 1 / 40)
        sure = np.eye(40)[3]
        with patch("ragalab.classify.listen", side_effect=[
            (uncertain, 130.0, 0.6), (sure, 130.0, 0.8)
        ]) as listen:
            result = classify(model, np.zeros(RATE * 100), adaptive=True)
            self.assertEqual(listen.call_count, 2)
            self.assertEqual(result["decision"]["seconds"], 90)
            self.assertFalse(result["uncertain"])

import tempfile
import unittest
from pathlib import Path

import numpy as np

from ragalab.controlled import NAMES, assignments, dev
from ragalab.data import CONFIG
from ragalab.development import verify
from ragalab.intakes import check_predictions
from ragalab.support import compare, embedding, rank


class ControlledTests(unittest.TestCase):
    def test_disjoint_assignments(self):
        groups = assignments()
        cmd = dev("cmd")
        raw = dev("saraga")
        self.assertEqual(len({r["mbid"] for r in cmd + raw}), 426)
        for fold in range(3):
            training = [r for r in cmd if groups[r["artist"]] != fold]
            evaluation = [r for r in cmd + raw if groups[r["artist"]] == fold]
            self.assertEqual({r["raga"] for r in training}, set(NAMES))
            for k in ["mbid", "artist"]:
                self.assertFalse({r[k] for r in training} & {r[k] for r in evaluation})

    def test_saved_metrics(self):
        verify()
        check_predictions()

    def test_encoder_octaves(self):
        c = 10.0 * np.arange(2200)
        c[200:400] = np.nan
        with np.load(CONFIG / "phrase-encoder.npz", allow_pickle=False) as d:
            weights = dict(d)
        a = embedding(weights, c)
        self.assertEqual(a.shape, (192,))
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_allclose(a, embedding(weights, c + 1200))

    def test_prototypes(self):
        x = np.array([[0.0, 1.0], [0.0, 2.0], [1.0, 1.0]])
        scores = compare(x, np.array([0.0, 1.5]), [[0, 1], [2]])
        np.testing.assert_allclose(scores, [1.0, -1.0])

    def test_query_not_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "manifest.csv"
            path.write_text("raga,audio\nA,a.wav\nB,b.wav\n")
            for name in ("a.wav", "b.wav"):
                (root / name).touch()
            with self.assertRaisesRegex(ValueError, "distinct"):
                rank(path, root / "a.wav")

import unittest

import numpy as np

from ragalab.data import records
from ragalab.quiz import labels
from ragalab.screen import duplicates


class ScreenTests(unittest.TestCase):
    def test_shifted_copy(self):
        rng = np.random.default_rng(5841)
        a, b = rng.integers(0, 2**32, (2, 600), dtype=np.uint32)
        c = np.roll(b, 170) ^ np.uint32(0x01020408)
        d = np.roll(a, -112)
        self.assertEqual(duplicates([a,b,c,d]), {2:1, 3:0})

    def test_candidate_groups(self):
        left, right = records("screen"), records("extra")
        self.assertFalse({r["artist"] for r in left} & {r["artist"] for r in right})
        self.assertEqual({r["raga"] for r in left+right}, set(labels()))
        self.assertEqual(len({r["sha1"] for r in left+right}), len(left+right))


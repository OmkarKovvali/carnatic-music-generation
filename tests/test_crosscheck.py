import unittest

import numpy as np

from ragalab.crosscheck import agreement


class ArchiveCheck(unittest.TestCase):
    def test_shifts_and_partial_overlap(self):
        rng = np.random.default_rng(156)
        a, b = rng.integers(0, 2**32, (2, 1500), dtype=np.uint32)
        probes = [a[719:1400] ^ 15, a[40:680], b[:650]]
        prior = [a, a[240:472], b[451:]]
        scores = np.array(list(agreement(probes, prior)))
        self.assertAlmostEqual(scores[0, 0], 0.875, places=5)
        self.assertAlmostEqual(scores[0, 1], 1.0, places=5)
        self.assertAlmostEqual(scores[1, 1], 1.0, places=5)
        self.assertLess(scores[0, 2], 0.60)
        self.assertLess(scores[2, 2], 0.60)

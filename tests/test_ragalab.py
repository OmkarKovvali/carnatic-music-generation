import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ragalab.data import CONFIG, records
from ragalab.features import DIMS, features, normalize
from ragalab.model import scores
from ragalab.quiz import LESSON, labels, load_answers, make_quiz, score
from ragalab.train import MODEL


class CorpusTests(unittest.TestCase):
    def test_grouped_split(self):
        artists = {}
        recordings = {}
        for name, counts in (("cmd", (323, 75, 82)), ("saraga", (36, 17, 37))):
            rows = records(name)
            self.assertEqual(len({r["mbid"] for r in rows}), sum(counts))
            self.assertEqual(
                Counter(r["split"] for r in rows),
                dict(zip(["train", "validation", "test"], counts)),
            )
            for r in rows:
                self.assertEqual(
                    artists.setdefault(r["artist"], r["split"]), r["split"]
                )
                item = (r["split"], r["artist"], r["raga"])
                self.assertEqual(recordings.setdefault(r["mbid"], item), item)
            if name == "cmd":
                for split in ("train", "validation", "test"):
                    self.assertEqual(
                        {r["raga"] for r in rows if r["split"] == split}, set(labels())
                    )
        self.assertEqual(len(recordings), 533)
        self.assertEqual(len(labels()), 40)

    def test_model(self):
        with np.load(MODEL, allow_pickle=False) as m:
            self.assertEqual(m["labels"].tolist(), labels())
            self.assertEqual(m["coef"].shape, (sum(DIMS.values()), 40))
            self.assertEqual(m["sa_coef"].shape, (39,))
            self.assertTrue(np.isfinite(scores(m, np.ones(sum(DIMS.values())))).all())

    def test_transposition_and_direction(self):
        hz = np.tile(np.r_[np.linspace(135, 180, 99), np.linspace(180, 210, 35)], 5)
        a = features(normalize(hz, 135))
        b = features(normalize(hz * 1.37, 135 * 1.37))
        np.testing.assert_allclose(a, b, atol=1e-5)
        self.assertGreater(np.linalg.norm(a - features(normalize(hz[::-1], 135))), 0.4)
        with self.assertRaises(ValueError):
            features(normalize(np.zeros(500), 130))
        with self.assertRaises(ValueError):
            normalize(hz, 0)


class QuizTests(unittest.TestCase):
    def test_exact_ids_and_distinct_answers(self):
        key = {"q001": 5, "q002": 11}
        self.assertEqual(
            score(key, {"q001": [5, 9, 11], "q002": [2, 11, 9]}, lesson=True),
            {"n": 2, "top1": 1, "top3": 2},
        )
        for bad in ([5, 5, 2], [5, 11, False], [9, 33, 40], [3, 9]):
            with self.assertRaises(ValueError):
                score(key, {"q001": bad}, 1, True)
        with self.assertRaises(ValueError):
            score(key, {"q001": [2, 3, 5]})

    def test_blind_pack(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("ragalab.quiz.CACHE", Path(tmp)),
        ):
            base = Path(tmp)
            (base / "clips").mkdir()
            for r in records("saraga"):
                (base / "clips" / (r["mbid"] + ".wav")).write_bytes(r["split"].encode())
            for lesson, size in ((True, 13), (False, 37)):
                out = base / str(lesson)
                make_quiz(out, 42, "test", lesson)
                self.assertEqual(len(list((out / "blind").iterdir())), size + 1)
                self.assertTrue(
                    all(
                        p.read_bytes() == b"test" for p in (out / "blind").glob("*.wav")
                    )
                )
                self.assertTrue(
                    all(
                        p.read_bytes() == b"train"
                        for p in (out / "examples").glob("*.wav")
                    )
                )
                self.assertFalse(list((out / "blind").glob("*.json")))
                if lesson:
                    self.assertEqual(
                        set(load_answers(out / "key.json").values()), set(LESSON)
                    )
                with self.assertRaises(FileExistsError):
                    make_quiz(out, 42, "test", lesson)
            (base / "duplicate.json").write_text('{"q001":1,"q001":2}')
            with self.assertRaises(ValueError):
                load_answers(base / "duplicate.json")

    def test_pilot_score(self):
        import random

        rows = [r for r in records("saraga") if r["split"] == "test"]
        random.Random(20261213).shuffle(rows)
        key = {
            f"q{i:03d}": labels().index(r["raga"]) + 1 for i, r in enumerate(rows, 1)
        }
        reported = json.loads((CONFIG / "listening-scores.json").read_text())
        self.assertEqual(
            score(key, reported["classifier_answers"]), reported["classifier_full"]
        )
        self.assertEqual(
            score(key, load_answers(CONFIG / "native-pilot.json"), 8),
            reported["native_pilot"],
        )

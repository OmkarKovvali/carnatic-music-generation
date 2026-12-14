import json
import random
import shutil
from pathlib import Path

from .data import CACHE, records


def labels():
    return sorted({r["raga"] for r in records("cmd")})


LESSON = (2, 3, 5, 9, 11, 33)


def make_quiz(out: Path, seed: int, split: str, lesson=False):
    if split not in ("validation", "test"):
        raise ValueError(split)
    pool = records("saraga")
    examples = [r for r in pool if r["split"] == "train"]
    items = sorted([r for r in pool if r["split"] == split], key=lambda r: r["mbid"])
    names = labels()
    choices = LESSON if lesson else range(1, len(names) + 1)
    if lesson:
        if split != "test":
            raise ValueError("The six-raga exercise uses the fixed test set")
        examples = [
            next(r for r in examples if r["raga"] == names[i - 1]) for i in choices
        ]
        items = [r for r in items if names.index(r["raga"]) + 1 in choices]
    random.Random(seed).shuffle(items)
    if out.exists():
        raise FileExistsError(f"Use a fresh quiz directory: {out}")
    for row in examples + items:
        if not (CACHE / "clips" / (row["mbid"] + ".wav")).exists():
            raise FileNotFoundError("Prepare the Saraga clips first")
    blind = out / "blind"
    training = out / "examples"
    blind.mkdir(parents=True)
    training.mkdir()
    for group, folder in ((items, blind), (examples, training)):
        key = {}
        for index, row in enumerate(group, 1):
            code = f"q{index:03d}" if folder == blind else f"example{index:03d}"
            shutil.copyfile(
                CACHE / "clips" / (row["mbid"] + ".wav"), folder / (code + ".wav")
            )
            key[code] = names.index(row["raga"]) + 1
        (out / "key.json" if folder == blind else training / "labels.json").write_text(
            json.dumps(key, indent=2) + "\n"
        )
    guide = """Identify the Carnatic raga by ear. Each anonymized WAV is one question.
Use the same 40 choices for every item. Listen for Sa, stable pitch centers,
directions of approach and departure, oscillations and phrase endings.
Return one JSON object mapping each question ID (without .wav) to a ranked
list of three different integer choices. For example, {"q001":[4,17,2]}.
Use only the supplied listening materials. Do not look up recordings,
use tools for pitch analysis, or read answer keys or metadata.

"""
    if lesson:
        guide = guide.replace("40 choices", "six choices").replace(
            "[4,17,2]", "[5,11,9]"
        )
        guide += "Listen to the six labeled examples first. Multiple items can share a label.\n"
    guide += "\n".join(f"{i}. {names[i - 1]}" for i in choices)
    (blind / "TASK.md").write_text(guide + "\n")


def load_answers(path):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate question")
        return dict(pairs)

    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def score(key, answers, limit=None, lesson=False):
    choices = LESSON if lesson else range(1, 41)
    if limit is not None:
        if not 1 <= limit <= len(key):
            raise ValueError("Invalid pilot length")
        key = dict(sorted(key.items())[:limit])
    if not isinstance(answers, dict) or set(answers) != set(key):
        raise ValueError("Submit exactly the requested question IDs")
    for v in answers.values():
        if (
            not isinstance(v, list)
            or len(v) != 3
            or not all(type(k) is int and k in choices for k in v)
            or len(set(v)) != 3
        ):
            raise ValueError(
                "Each answer must rank three distinct class numbers from the allowed choices"
            )
    return {
        "n": len(key),
        "top1": sum(answers[q][0] == v for q, v in key.items()),
        "top3": sum(v in answers[q] for q, v in key.items()),
    }

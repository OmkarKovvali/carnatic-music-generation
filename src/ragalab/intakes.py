import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .blind import validate
from .data import CONFIG, ROOT


def read(folder, name):
    path = folder / name
    if path.suffix == ".csv":
        with path.open(newline="") as f:
            return list(csv.DictReader(f))
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_rosters():
    first = read(CONFIG, "blind.csv")
    second = read(CONFIG / "additional", "blind.csv")
    combined = read(CONFIG / "combined", "blind.csv")
    validate(combined)
    if combined != first + second:
        raise ValueError("Roster order or content changed")
    if {r["artist"] for r in first} & {r["artist"] for r in second}:
        raise ValueError("Artist spans both intakes")
    if len({r["raga"] for r in combined}) != 40:
        raise ValueError("Class coverage changed")
    return first, second


def check_predictions():
    first, second = check_rosters()
    parts = []
    for folder, rows in [
        (CONFIG, first),
        (CONFIG / "additional", second),
        (CONFIG / "combined", first + second),
    ]:
        predictions = read(folder, "blind-predictions.json")
        report = read(folder, "blind-results.json")
        if report["model_sha256"] != digest(CONFIG / "listener.npz"):
            raise ValueError("Different checkpoint")
        if report["manifest_sha256"] != digest(folder / "blind.csv"):
            raise ValueError("Different roster")
        if [r["id"] for r in rows] != [p["id"] for p in predictions]:
            raise ValueError("Unmatched predictions")
        parts.append(predictions)
    if parts[0] + parts[1] != parts[2]:
        raise ValueError("Predictions differ across reports")


def run(command):
    check_rosters()
    if command == "verify":
        check_predictions()
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        shutil.copytree(
            ROOT / "src", dest / "src", ignore=shutil.ignore_patterns("__pycache__")
        )
        config = dest / "classifier"
        config.mkdir()
        (dest / ".raga").symlink_to(ROOT / ".raga", target_is_directory=True)
        (dest / "audit").symlink_to(ROOT / "audit", target_is_directory=True)
        for filename in (
            "cmd.csv",
            "saraga.csv",
            "av.csv",
            "listener.npz",
            "av-predictions.json",
        ):
            shutil.copyfile(CONFIG / filename, config / filename)

        def call(*args):
            subprocess.run(
                [sys.executable, "-m", "ragalab." + args[0], *args[1:]],
                cwd=dest,
                env=dict(os.environ, PYTHONPATH=str(dest / "src")),
                check=True,
            )

        if command == "verify":
            for directory in (CONFIG, CONFIG / "additional", CONFIG / "combined"):
                for filename in (
                    "blind.csv",
                    "blind-results.json",
                    "blind-predictions.json",
                ):
                    shutil.copyfile(directory / filename, config / filename)
                call("ranks")
                for filename in ("blind-coverage.csv", "blind-ranks.csv"):
                    if digest(directory / filename) != digest(config / filename):
                        raise ValueError(f"Stale table in {directory / filename}")
                print(f"Verified {directory}", flush=True)
            return
        shutil.copyfile(CONFIG / "combined" / "blind.csv", config / "blind.csv")
        (ROOT / ".raga").mkdir(exist_ok=True)
        output = ROOT / ".raga" / "replay"
        output.mkdir(exist_ok=True)
        call("recount", "before")
        if command == "overlap":
            call("crosscheck", "--report-only")
            call("flags", ".")
            for name in ("crosscheck.json", "overlap-review.json"):
                shutil.copyfile(config / name, output / name)
            print("Pairs requiring review", len(read(output, "overlap-review.json")))
            return
        call("blind")
        call("ranks")
        for filename in (
            "blind-results.json",
            "blind-predictions.json",
            "blind-coverage.csv",
            "blind-ranks.csv",
        ):
            shutil.copyfile(config / filename, output / filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("verify", "replay", "overlap"))
    run(parser.parse_args().command)

import gzip
import hashlib
import json
import subprocess
from collections import Counter

from .data import CACHE, CONFIG, ROOT, records


def fingerprint(path):
    result = subprocess.run(
        ["fpcalc", "-length", "90", "-json", str(path)],
        capture_output=True,
        check=False,
    )
    if not result.stdout:
        raise ValueError(f"Cannot fingerprint {path.name}")
    return json.loads(result.stdout)["fingerprint"]


def main():
    result = []
    uses = {
        ("cmd", "train"): "classifier_training",
        ("cmd", "validation"): "selection_and_fusion_calibration",
        ("saraga", "train"): "tonic_training",
        ("saraga", "validation"): "tracking_and_tonic_selection",
    }

    def append(group, role, code, lead, path=None, expected=None, **fields):
        row = dict(corpus=group, role=role, id=code, lead=lead, **fields)
        if (group, role) in uses:
            row["use"] = [uses[group, role], "grouped_development"]
        if path:
            row["sha256_cached_bytes"] = hashlib.sha256(path.read_bytes()).hexdigest()
            if expected and expected != row["sha256_cached_bytes"]:
                raise ValueError(code)
            folder = CACHE / "exclusion_fps"
            folder.mkdir(exist_ok=True)
            fp = folder / row["sha256_cached_bytes"]
            if not fp.exists():
                fp.write_text(fingerprint(path))
            row["chromaprint_90s"] = fp.read_text()
        result.append(row)

    for r in records("saraga"):
        m = r["mbid"]
        append(
            "saraga",
            r["split"],
            m,
            r["artist"],
            CACHE / "sarmp3" / (m + ".mp3"),
            r["sha256"],
            member=r["member"],
        )
    saraga = {r["id"]: r for r in result}
    for r in records("cmd"):
        m = r["mbid"]
        append("cmd", r["split"], m, r["artist"])
        if m in saraga:
            result[-1]["chromaprint_90s"] = saraga[m]["chromaprint_90s"]
            result[-1]["proxy"] = "saraga_same_mbid"
    hashes = {
        p["id"]: p["sha256"]
        for p in json.loads((CONFIG / "av-predictions.json").read_text())
    }
    for r in records("av"):
        m = r["id"]
        append(
            "av",
            "prior_test",
            m,
            r["artist"],
            CACHE / "av" / (m + ".wav"),
            hashes[m],
            member=r["member"],
        )
    for r in json.loads((CONFIG / "varnam-results.json").read_text())["recordings"]:
        append(
            "varnam", "prior_probe", r["id"], r["artist"], CACHE / (r["id"] + ".mp3")
        )
    approved = {r["id"]: r["sha256"] for r in records("combined/blind")}
    for table in ("screen", "extra", "followup", "series"):
        for r in records(table):
            m = r["id"]
            role = "frozen_493" if m in approved else "screened_short"
            append(
                "archive",
                role,
                m,
                r["artist"],
                CACHE / "challenge" / (m + ".mp3") if m in approved else None,
                approved.get(m),
                archive=r["archive"],
                member=r["member"],
                sha1_file=r["sha1"],
            )
    for r in json.loads((ROOT / "audit" / "sources.json").read_text()):
        append(
            "synthesis",
            "reference",
            r["file"],
            r["credit"],
            CACHE / r["file"],
            r["sha256"],
            url=r["url"],
        )
    for code in ("Va7kZP434LE", "i19e4zPtADs", "6jMvw76Zprw", "iaZJSah3NyE"):
        append(
            "lecture",
            "reading_or_caption_reference",
            code,
            "T M Krishna",
            url="https://www.youtube.com/watch?v=" + code,
        )
    for seed in (44, 55, 108):
        path = ROOT / "renders" / f"begada-{seed}.wav"
        append("synthesis", "synthetic_probe", path.name, "generated", path)
    if len(approved) != sum(r["role"] == "frozen_493" for r in result):
        raise ValueError("Unmatched ids")
    output = CACHE / "exclusions.jsonl.gz"
    data = "".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in result
    )
    output.write_bytes(gzip.compress(data.encode(), mtime=0))
    print(Counter((r["role"], r["corpus"]) for r in result))
    print(
        len(result),
        sum("chromaprint_90s" in r for r in result),
        output.stat().st_size,
        hashlib.sha256(output.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()

import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "classifier"


def item(code):
    if not re.fullmatch(r"[\w.-]+", code):
        raise ValueError(code)
    for delay in [1, 4, 12]:
        try:
            req = urllib.request.Request(
                "https://archive.org/metadata/" + code,
                headers={"User-Agent": "RagalabResearch/1.0 (https://github.com/OmkarKovvali/carnatic-music-generation)"},
            )
            with urllib.request.urlopen(req, timeout=25) as response:
                record = json.load(response)
            break
        except (ValueError, OSError) as exc:
            reason = str(exc)
            time.sleep(delay)
    else:
        return {"error": reason}
    time.sleep(.55)
    if record.get("is_dark") or record.get("metadata", {}).get("access-restricted-item"):
        return {"error": "unavailable"}
    m = record.get("metadata", {})
    desc = unescape(re.sub("<[^>]*>", " ", str(m.get("description", ""))))
    files = []
    for f in record.get("files", []):
        if f.get("private") or not f.get("name","").lower().endswith(".mp3"):
            continue
        files.append({k:f.get(k) for k in ("name","length","size","sha1","title")})
    return {"title": m.get("title"), "credit": " ".join(desc.split())[:110],
            "license": m.get("licenseurl"), "files": files}


def main():
    ids = (ROOT / "prospects.txt").read_text().splitlines()
    with ThreadPoolExecutor(3) as pool:
        data = dict(zip(ids, pool.map(item,ids), strict=True))
    (ROOT / "candidates.json").write_text(json.dumps(data, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()

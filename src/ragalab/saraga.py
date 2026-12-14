import hashlib
import struct
import subprocess
import zipfile
import zlib

from .data import CACHE, records

URL = "https://zenodo.org/records/4301737/files/saraga1.5_carnatic.zip"


def remote_prefix(row, url=URL):
    start = int(row["offset"])
    size = int(row["span"])
    packet = subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "3",
            "--max-time",
            "120",
            "--max-filesize",
            str(size),
            "-r",
            f"{start}-{start + size - 1}",
            url,
        ]
    )
    if len(packet) != size or packet[:4] != b"PK\x03\x04":
        raise ValueError("Expected the pinned Saraga archive with HTTP range support")
    name, extra = struct.unpack_from("<HH", packet, 26)
    if packet[30 : 30 + name].decode() != row["member"]:
        raise ValueError("Unexpected ZIP entry")
    compressed = packet[30 + name + extra :]
    method = struct.unpack_from("<H", packet, 8)[0]
    if method == zipfile.ZIP_STORED:
        return compressed[: int(row["prefix_bytes"])]
    if method != zipfile.ZIP_DEFLATED:
        raise ValueError("Unsupported compression method")
    return zlib.decompressobj(-15).decompress(compressed, int(row["prefix_bytes"]))


def sources(archive=None):
    for row in records("saraga"):
        path = CACHE / "sarmp3" / (row["mbid"] + ".mp3")
        if path.exists():
            body = path.read_bytes()
        elif archive:
            with zipfile.ZipFile(archive) as z, z.open(row["member"]) as f:
                body = f.read(int(row["prefix_bytes"]))
        else:
            body = remote_prefix(row)
        if hashlib.sha256(body).hexdigest() != row["sha256"]:
            raise ValueError(f"Audio prefix mismatch for {row['mbid']}")
        if not path.exists():
            path.write_bytes(body)
        yield path

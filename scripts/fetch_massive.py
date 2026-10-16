"""Download MASSIVE 1.1 (Amazon, CC BY 4.0) and extract only the hi-IN file. Both files are checked by SHA-256.

    python scripts/fetch_massive.py            # -> data/raw/massive/hi-IN.jsonl

Source: https://github.com/alexa/massive (the Hugging Face repo has only a loading script, which is not run).
"""

from __future__ import annotations

import argparse
import hashlib
import tarfile
import urllib.request
from pathlib import Path

URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
ARCHIVE_SHA256 = "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577"
MEMBER = "1.1/data/hi-IN.jsonl"
MEMBER_SHA256 = "5ec38fdc3a424ba4ce85de7f8c2ac0a3a8838417f1df60a4a8cc5ea4fd1e700c"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/massive")
    args = ap.parse_args()
    out = Path(args.out)
    target = out / "hi-IN.jsonl"
    if target.exists() and sha256(target) == MEMBER_SHA256:
        print(f"{target}: present, SHA-256 OK")
        return
    out.mkdir(parents=True, exist_ok=True)
    archive = out / URL.rsplit("/", 1)[1]
    if not archive.exists() or sha256(archive) != ARCHIVE_SHA256:
        print(f"download {URL}", flush=True)
        urllib.request.urlretrieve(URL, archive)
    if sha256(archive) != ARCHIVE_SHA256:
        raise SystemExit(f"{archive}: wrong SHA-256")
    with tarfile.open(archive) as tar:
        member = tar.getmember(MEMBER)
        member.name = target.name
        tar.extract(member, out, filter="data")
    if sha256(target) != MEMBER_SHA256:
        raise SystemExit(f"{target}: wrong SHA-256")
    print(f"{target}: extracted, SHA-256 OK")


if __name__ == "__main__":
    main()

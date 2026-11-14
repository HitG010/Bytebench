"""Put a Hugging Face token in a private Kaggle dataset, for kernels that load gated repositories.

    python scripts/kaggle_token.py --user <kaggle user>                # create the dataset, or replace the token
    python scripts/kaggle_token.py --user <kaggle user> --delete       # delete the dataset after the runs

The token is read from a file outside the repository (default ~/.config/bytebench/hf_token.txt). The script checks
that the token can read meta-llama/Meta-Llama-3-8B, and it never prints the token. The dataset is private; all
persons who can use the Kaggle account can read it. Use a read-only token made for this purpose, and revoke it on
Hugging Face after the runs. Kernels get the dataset with ``kaggle/strings/prepare.py --token-dataset``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download

KAGGLE = str(Path(sys.executable).with_name("kaggle"))
GATED = "meta-llama/Meta-Llama-3-8B"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--slug", default="bytebench-hf-token")
    ap.add_argument("--file", default="~/.config/bytebench/hf_token.txt")
    ap.add_argument("--delete", action="store_true", help="delete the dataset from Kaggle")
    args = ap.parse_args()
    dataset_id = f"{args.user}/{args.slug}"

    if args.delete:
        return subprocess.run([KAGGLE, "datasets", "delete", dataset_id, "--yes"]).returncode

    path = Path(args.file).expanduser()
    if not path.exists():
        sys.exit(f"no token file: {path}")
    token = path.read_text().strip()
    if not token.startswith("hf_") or len(token.split()) != 1:
        sys.exit(f"{path} does not hold one Hugging Face token")
    try:
        hf_hub_download(GATED, "config.json", token=token)
    except Exception as e:
        sys.exit(f"the token cannot read {GATED}: {type(e).__name__}")

    exists = subprocess.run([KAGGLE, "datasets", "status", dataset_id], capture_output=True, text=True).returncode == 0
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "hf_token.txt").write_text(token + "\n")
        (Path(tmp) / "dataset-metadata.json").write_text(
            json.dumps({"title": args.slug, "id": dataset_id, "licenses": [{"name": "other"}]}))
        if exists:   # -d deletes the old versions, so that an old token does not stay on Kaggle
            cmd = [KAGGLE, "datasets", "version", "-p", tmp, "-m", "new token", "-q", "-d"]
        else:        # private by default (no --public)
            cmd = [KAGGLE, "datasets", "create", "-p", tmp, "-q"]
        code = subprocess.run(cmd).returncode
    print(f"{'updated' if exists else 'created'} private dataset {dataset_id}" if code == 0 else "upload failed")
    return code


if __name__ == "__main__":
    sys.exit(main())

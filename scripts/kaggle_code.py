"""Upload the project code to a private Kaggle dataset, so that Kaggle kernels can use it.

    python scripts/kaggle_code.py            # create the dataset, or add a new version

The dataset holds bytebench.tar.gz (src, scripts, configs, pyproject.toml, README.md; Kaggle
unpacks it) and a marker file build-<hash>.txt. A new dataset version takes some time to process,
so the script waits until the marker is listed; kernels print the marker to show the code version.
Data and results are not uploaded: kernels make their own data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["src", "scripts", "configs", "pyproject.toml", "README.md"]
KAGGLE = str(Path(sys.executable).with_name("kaggle"))


def _exclude(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = Path(info.name).parts
    if "__pycache__" in parts or any(p.endswith(".egg-info") for p in parts):
        return None
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="hiteshfigureout")
    ap.add_argument("--slug", default="bytebench-code")
    ap.add_argument("--message", default="update code")
    ap.add_argument("--wait", type=int, default=900, help="seconds to wait for Kaggle to process the version")
    args = ap.parse_args()

    out = ROOT / "build" / "kaggle_dataset"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("build-*.txt"):
        old.unlink()
    with tarfile.open(out / "bytebench.tar.gz", "w:gz") as tar:
        for name in INCLUDE:
            tar.add(ROOT / name, arcname=name, filter=_exclude)
    digest = hashlib.sha256((out / "bytebench.tar.gz").read_bytes()).hexdigest()[:12]
    marker = f"build-{digest}.txt"
    (out / marker).write_text(f"{digest}\n")
    dataset_id = f"{args.user}/{args.slug}"
    (out / "dataset-metadata.json").write_text(
        json.dumps({"title": args.slug, "id": dataset_id, "licenses": [{"name": "other"}]}, indent=2)
    )

    exists = subprocess.run([KAGGLE, "datasets", "status", dataset_id], capture_output=True, text=True).returncode == 0
    if exists:
        cmd = [KAGGLE, "datasets", "version", "-p", str(out), "-m", args.message, "-q"]
    else:
        cmd = [KAGGLE, "datasets", "create", "-p", str(out), "-q"]  # private by default
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout + r.stderr, end="", flush=True)
    if r.returncode != 0 or "error" in (r.stdout + r.stderr).lower():  # the CLI can print an error and exit 0
        return 1
    return _wait_for(dataset_id, marker, timeout_s=args.wait)


def _wait_for(dataset_id: str, marker: str, timeout_s: int) -> int:
    """Wait until the new version is processed (its marker file is listed)."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = subprocess.run([KAGGLE, "datasets", "files", dataset_id], capture_output=True, text=True)
        if marker in r.stdout:
            print(f"ready: {marker}", flush=True)
            return 0
        time.sleep(15)
    print(f"timeout: {marker} not listed after {timeout_s} s", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())

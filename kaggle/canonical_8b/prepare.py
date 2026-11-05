"""Write one Kaggle kernel folder per model of the canonical run at 8B (docs/preregistration_canonical_8b.md).

    python kaggle/canonical_8b/prepare.py --user hiteshfigureout --role parent
    kaggle kernels push -p build/kaggle_canonical_8b/parent
    python kaggle/canonical_8b/prepare.py --user hiteshfigureout --role final --resume hiteshfigureout/bytebench-canonical-8b-final

``--resume`` attaches the output of an earlier kernel, so that the new kernel (slug with "-resume")
continues from its records.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="the Kaggle account of the active token")
    ap.add_argument("--role", required=True, choices=["parent", "final"])
    ap.add_argument("--resume", default=None, help="<user>/<kernel slug> whose output holds earlier records")
    args = ap.parse_args()

    src = (ROOT / "kaggle" / "canonical_8b" / "run_canonical_8b.py").read_text()
    old = 'ROLE = "parent"'
    if src.count(old) != 1:
        raise SystemExit("ROLE line not found in run_canonical_8b.py")
    out = ROOT / "build" / "kaggle_canonical_8b" / args.role
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_canonical_8b.py").write_text(src.replace(old, f"ROLE = {args.role!r}"))
    slug = f"bytebench-canonical-8b-{args.role}" + ("-resume" if args.resume else "")  # a kernel cannot be its own input
    meta = {
        "id": f"{args.user}/{slug}", "title": slug, "code_file": "run_canonical_8b.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True, "keywords": ["gpu"], "dataset_sources": [f"{args.user}/bytebench-code"],
        "kernel_sources": [args.resume] if args.resume else [], "competition_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out} ({meta['id']}, role {args.role})")


if __name__ == "__main__":
    main()

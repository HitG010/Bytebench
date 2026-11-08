"""Write one Kaggle kernel folder per job list of the Bolmo-7B main runs (docs/preregistration_7b.md).

    python kaggle/main_7b/prepare.py --user hiteshfigureout --kernel parent
    kaggle kernels push -p build/kaggle_7b/parent
    python kaggle/main_7b/prepare.py --user hiteshfigureout --kernel final --resume hiteshfigureout/bytebench-7b-final

Each kernel stays below Kaggle's 12-hour limit (estimates from docs/smoke_7b.md). ``--resume`` attaches the
output of an earlier kernel, so that the new kernel (slug with "-resume") continues from its records.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KERNELS = {  # name -> jobs (task, role); estimated hours
    "parent": [("t2", "parent"), ("t1", "parent")],  # 1.4 + 1.8
    "final": [("t2", "final"), ("t1", "final")],  # 3.2 + 4.0
    "t2-stage1": [("t2", "stage1")],  # 4.7
    "t1-stage1": [("t1", "stage1")],  # 5.4
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="the Kaggle account of the active token")
    ap.add_argument("--kernel", required=True, choices=sorted(KERNELS))
    ap.add_argument("--resume", default=None, help="<user>/<kernel slug> whose output holds earlier records")
    args = ap.parse_args()

    src = (ROOT / "kaggle" / "main_7b" / "run_main_7b.py").read_text()
    old = 'JOBS = [("t2", "parent"), ("t1", "parent")]'
    if src.count(old) != 1:
        raise SystemExit("JOBS line not found in run_main_7b.py")
    out = ROOT / "build" / "kaggle_7b" / args.kernel
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_main_7b.py").write_text(src.replace(old, f"JOBS = {KERNELS[args.kernel]!r}"))
    slug = f"bytebench-7b-{args.kernel}" + ("-resume" if args.resume else "")  # a kernel cannot be its own input
    meta = {
        "id": f"{args.user}/{slug}", "title": slug, "code_file": "run_main_7b.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True, "keywords": ["gpu"], "dataset_sources": [f"{args.user}/bytebench-code"],
        "kernel_sources": [args.resume] if args.resume else [], "competition_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out} ({meta['id']}, jobs {KERNELS[args.kernel]})")


if __name__ == "__main__":
    main()

"""Write the Kaggle kernel folder for the first check of the TFree-HAT models (no preregistration yet).

    python kaggle/hat_smoke/prepare.py --user <active account>
    kaggle kernels push -p build/kaggle_hat_smoke

The kernel runs TFree-HAT 8B (retrofit from Llama 3.1 8B) and TFree-HAT 7B (trained from scratch), each split over
two T4s in bfloat16: the model-card example and 10 smoke prompts through HAT's cached and uncached generation, then
the 150 smoke items of the string probe. The parent Llama 3.1 8B does not run (gated). The code dataset
<user>/bytebench-code must hold the current code (scripts/kaggle_code.py --user <user>).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ["--limit", "150", "--no-score-gold", "--check", "10"]  # the smoke items tp-00000..tp-00149
JOBS = [{"name": f"hat-smoke-{t}", "args": [*SMOKE, "--triplets", t, "--roles", "final", "--device", "split",
                                            "--dtype", "bfloat16"]} for t in ("hat8b", "hat7b")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="the Kaggle account of the active token")
    args = ap.parse_args()

    src = (ROOT / "kaggle" / "hat_smoke" / "run_hat_smoke.py").read_text()
    old = "JOBS = []  # set by prepare.py"
    if src.count(old) != 1:
        raise SystemExit("JOBS line not found in run_hat_smoke.py")
    out = ROOT / "build" / "kaggle_hat_smoke"
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_hat_smoke.py").write_text(src.replace(old, f"JOBS = {JOBS!r}  # set by prepare.py"))
    slug = "bytebench-hat-smoke"
    meta = {
        "id": f"{args.user}/{slug}", "title": slug, "code_file": "run_hat_smoke.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True, "keywords": ["gpu"], "dataset_sources": [f"{args.user}/bytebench-code"],
        "kernel_sources": [], "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4",
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out} ({meta['id']}, {len(JOBS)} jobs)")


if __name__ == "__main__":
    main()

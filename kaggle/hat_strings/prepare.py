"""Write the Kaggle kernel folder of the string probe on the TFree-HAT models (docs/preregistration_hat.md).

    python kaggle/hat_strings/prepare.py --user <active account> --token-dataset <user>/bytebench-hf-token
    kaggle kernels push -p build/kaggle_hat_strings
    python kaggle/hat_strings/prepare.py --user <user> --token-dataset <...> --resume <user>/bytebench-strings-hat

The kernel runs Llama 3.1 8B (parent), TFree-HAT 8B and TFree-HAT 7B on the 900 main items, each split over two T4s
in bfloat16, with the cache check before each HAT model. The parent is gated: the kernel reads a Hugging Face token
from the Kaggle secret HF_TOKEN or from hf_token.txt in the dataset of --token-dataset (scripts/kaggle_token.py).
The code dataset <user>/bytebench-code must hold the code of the freeze (scripts/kaggle_code.py --user <user>).
``--resume`` attaches the output of an earlier kernel, so that the new kernel (slug with "-resume") continues from its
records.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROBE = ["--offset", "150", "--no-score-gold", "--device", "split", "--dtype", "bfloat16"]  # the main items
JOBS = [  # the order of docs/preregistration_hat.md, section 4
    {"name": "probe-hat8b-parent", "args": [*PROBE, "--triplets", "hat8b", "--roles", "parent"]},
    {"name": "probe-hat8b-final", "args": [*PROBE, "--triplets", "hat8b", "--roles", "final", "--check", "10"]},
    {"name": "probe-hat7b-final", "args": [*PROBE, "--triplets", "hat7b", "--roles", "final", "--check", "10"]},
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="the Kaggle account of the active token")
    ap.add_argument("--token-dataset", default=None,
                    help="<user>/<private dataset> with a file hf_token.txt (only if the Kaggle secret HF_TOKEN is not used)")
    ap.add_argument("--resume", default=None, help="<user>/<kernel slug> whose output holds earlier records")
    args = ap.parse_args()

    src = (ROOT / "kaggle" / "hat_strings" / "run_hat_strings.py").read_text()
    old = "JOBS = []  # set by prepare.py"
    if src.count(old) != 1:
        raise SystemExit("JOBS line not found in run_hat_strings.py")
    out = ROOT / "build" / "kaggle_hat_strings"
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_hat_strings.py").write_text(src.replace(old, f"JOBS = {JOBS!r}  # set by prepare.py"))
    slug = "bytebench-strings-hat" + ("-resume" if args.resume else "")  # a kernel cannot be its own input
    meta = {
        "id": f"{args.user}/{slug}", "title": slug, "code_file": "run_hat_strings.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True, "keywords": ["gpu"],
        "dataset_sources": [f"{args.user}/bytebench-code"] + ([args.token_dataset] if args.token_dataset else []),
        "kernel_sources": [args.resume] if args.resume else [], "competition_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out} ({meta['id']}, {len(JOBS)} jobs)")


if __name__ == "__main__":
    main()

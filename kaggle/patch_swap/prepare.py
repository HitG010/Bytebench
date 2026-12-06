"""Write one Kaggle kernel folder per set for the patch-vector swap on digit strings
(docs/preregistration_patch_swap.md).

    python kaggle/patch_swap/prepare.py --user <active account> --kernel 1b
    kaggle kernels push -p build/kaggle_patch_swap/1b

Kernels ``1b``, ``7b`` and ``blama`` run the Stage-1 and the final model of one set on the 300 plain digit strings
of the main items, each in the four conditions own, swap_in, swap_out and swap_io. The parents do not run. The
kernel reads the parent's embedding matrix from its safetensors file. ``--resume`` attaches the output of an
earlier kernel, so that the new kernel (slug with "-resume") continues from its records. The Blama-8B set needs a
Hugging Face token with access to meta-llama/Meta-Llama-3-8B: the Kaggle secret ``HF_TOKEN``, or ``hf_token.txt``
in the dataset of ``--token-dataset``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ITEMS = ["--offset", "150", "--where", "format=digits", "--no-score-gold"]  # the 300 plain digit strings of the main items
CONDITIONS = ["own", "swap_in", "swap_out", "swap_io"]


def jobs(triplet: str, dtype: str, device: list[str]) -> list[dict]:
    return [{"name": f"swap-{triplet}-{role}", "config": "configs/strings_main.yaml", "out": "patch_swap",
             "args": [*ITEMS, "--triplets", triplet, "--roles", role, "--dtype", dtype, *device,
                      "--patch-swap", *CONDITIONS]} for role in ("stage1", "final")]


SPLIT = ["--device", "split"]
KERNELS = {  # name -> jobs; estimated hours without the time to load the models
    "1b": jobs("bolmo1b", "float32", ["--device", "cuda:0"]),  # about 0.8
    "7b": jobs("bolmo7b", "float16", SPLIT),  # about 2.5
    "blama": jobs("blama8b", "float16", SPLIT),  # about 2.5
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="the Kaggle account of the active token")
    ap.add_argument("--kernel", required=True, choices=sorted(KERNELS))
    ap.add_argument("--resume", default=None, help="<user>/<kernel slug> whose output holds earlier records")
    ap.add_argument("--token-dataset", default=None,
                    help="<user>/<private dataset> with a file hf_token.txt (only if the Kaggle secret HF_TOKEN is not used)")
    args = ap.parse_args()

    src = (ROOT / "kaggle" / "patch_swap" / "run_swap.py").read_text()
    old = "JOBS = []  # set by prepare.py"
    if src.count(old) != 1:
        raise SystemExit("JOBS line not found in run_swap.py")
    out = ROOT / "build" / "kaggle_patch_swap" / args.kernel
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_swap.py").write_text(src.replace(old, f"JOBS = {KERNELS[args.kernel]!r}  # set by prepare.py"))
    slug = f"bytebench-swap-{args.kernel}" + ("-resume" if args.resume else "")  # a kernel cannot be its own input
    meta = {
        "id": f"{args.user}/{slug}", "title": slug, "code_file": "run_swap.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True, "keywords": ["gpu"], "dataset_sources": [f"{args.user}/bytebench-code"] + ([args.token_dataset] if args.token_dataset else []),
        "kernel_sources": [args.resume] if args.resume else [], "competition_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out} ({meta['id']}, {len(KERNELS[args.kernel])} jobs)")


if __name__ == "__main__":
    main()

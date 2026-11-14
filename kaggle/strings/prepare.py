"""Write one Kaggle kernel folder per job list of the string probe and the 7B bfloat16 check
(docs/preregistration_digits.md).

    python kaggle/strings/prepare.py --user hiteshfigureout --kernel 1b
    kaggle kernels push -p build/kaggle_strings/1b
    python kaggle/strings/prepare.py --user hiteshfigureout --kernel 7b-bf16 --resume hiteshfigureout/bytebench-strings-7b-bf16

Kernels: ``1b``, ``7b`` and ``8b`` run the probe (900 main items per model); ``7b-bf16`` runs the dtype check of the
Bolmo-7B set in bfloat16 (the T1 repeat cell of 300 items, the T2 nukta_precompose cell, and the plain digit strings
of the probe). ``--resume`` attaches the output of an earlier kernel, so that the new kernel (slug with "-resume")
continues from its records.

Kernels ``blama-smoke``, ``blama`` and ``blama-bf16`` run the Blama-8B set (docs/preregistration_blama.md). Its
parent and its tokenizer are gated: the kernel reads a Hugging Face token from the Kaggle secret ``HF_TOKEN`` or
from ``hf_token.txt`` in the dataset of ``--token-dataset``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROLES = ["parent", "final", "stage1"]
PROBE = ["--offset", "150"]  # items tp-00000..tp-00149 are smoke items
SPLIT = ["--device", "split"]
SMOKE = ["--limit", "150", "--where", "length=6,10"]  # the short strings of the smoke items: 60 prompts per model


def probe(triplet: str, dtype: str, device: list[str], out: str = "strings_main", items: list[str] = PROBE,
          tag: str = "probe") -> list[dict]:
    return [{"name": f"{tag}-{triplet}-{role}", "config": "configs/strings_main.yaml", "out": out,
             "args": [*items, "--triplets", triplet, "--roles", role, "--dtype", dtype, *device]} for role in ROLES]


def bf16_check() -> list[dict]:
    """The same prompts as the float16 runs, in bfloat16 (the dtype of the released models)."""
    cells = [
        ("t1-repeat", "configs/t1_main.yaml", ["--offset", "100", "--limit", "300", "--perturbations", "repeat", "--only-changed"]),
        ("t2-nukta", "configs/t2_main.yaml", ["--offset", "100", "--perturbations", "nukta_precompose", "--only-changed"]),
        ("probe-digits", "configs/strings_main.yaml", [*PROBE, "--where", "format=digits"]),
    ]
    return [{"name": f"bf16-{name}-{role}", "config": config, "out": "dtype_7b",
             "args": [*args, "--triplets", "bolmo7b", "--roles", role, "--dtype", "bfloat16", *SPLIT]}
            for role in ROLES for name, config, args in cells]


KERNELS = {  # name -> jobs; estimated hours without the time to load the models
    "1b": probe("bolmo1b", "float32", ["--device", "cuda:0"]),  # about 0.7
    "7b": probe("bolmo7b", "float16", SPLIT),  # about 1.6
    "8b": probe("bwen8b", "float16", SPLIT),  # about 2.2
    "7b-bf16": bf16_check(),  # about 4.5
    # The Blama-8B set (docs/preregistration_blama.md). It needs a Hugging Face token with access to
    # meta-llama/Meta-Llama-3-8B: the Kaggle secret HF_TOKEN, or --token-dataset.
    "blama-smoke": probe("blama8b", "float16", SPLIT, out="strings_blama_smoke", items=SMOKE, tag="smoke"),  # about 0.2
    "blama": probe("blama8b", "float16", SPLIT, out="strings_blama"),  # about 2.2
    "blama-bf16": probe("blama8b", "bfloat16", SPLIT, out="dtype_blama", items=[*PROBE, "--where", "format=digits"],
                        tag="bf16-digits"),  # about 1.7
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="the Kaggle account of the active token")
    ap.add_argument("--kernel", required=True, choices=sorted(KERNELS))
    ap.add_argument("--resume", default=None, help="<user>/<kernel slug> whose output holds earlier records")
    ap.add_argument("--token-dataset", default=None,
                    help="<user>/<private dataset> with a file hf_token.txt (only if the Kaggle secret HF_TOKEN is not used)")
    args = ap.parse_args()

    src = (ROOT / "kaggle" / "strings" / "run_strings.py").read_text()
    old = "JOBS = []  # set by prepare.py"
    if src.count(old) != 1:
        raise SystemExit("JOBS line not found in run_strings.py")
    out = ROOT / "build" / "kaggle_strings" / args.kernel
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_strings.py").write_text(src.replace(old, f"JOBS = {KERNELS[args.kernel]!r}  # set by prepare.py"))
    slug = f"bytebench-strings-{args.kernel}" + ("-resume" if args.resume else "")  # a kernel cannot be its own input
    meta = {
        "id": f"{args.user}/{slug}", "title": slug, "code_file": "run_strings.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True, "keywords": ["gpu"], "dataset_sources": [f"{args.user}/bytebench-code"] + ([args.token_dataset] if args.token_dataset else []),
        "kernel_sources": [args.resume] if args.resume else [], "competition_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out} ({meta['id']}, {len(KERNELS[args.kernel])} jobs)")


if __name__ == "__main__":
    main()

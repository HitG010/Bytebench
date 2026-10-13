"""Step 3: does the Bolmo-1B triplet run on this GPU (e.g. a Colab/Kaggle T4)?

For each model of the triplet it loads the model, runs three greedy copy prompts, and times them.
For byte models it tries the Triton xLSTM kernels and the pure-PyTorch ("native") kernels, checks
that both give the same output, and checks that batched output equals one-by-one output.

    python scripts/smoke_test.py --triplet bolmo1b
    python scripts/smoke_test.py --triplet bolmo1b --backends native   # if Triton fails

Triton officially supports NVIDIA compute capability >= 8.0; the T4 is 7.5. Setting
TRITON_F32_DEFAULT=ieee before the run can avoid TF32 code paths that Turing GPUs lack.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import statistics
import sys
import traceback
from pathlib import Path

import torch

from bytebench.models import default_device, load_model, load_specs
from bytebench.metrics import clean_prediction

PROMPTS = [
    # (prompt, expected answer)
    (
        "Copy the order ID from the text exactly as it is written.\n\n"
        "Text: My order OD4127730091827364551 was delivered damaged.\nAnswer: OD4127730091827364551\n\n"
        "Text: Mera order OD5530019283746650123 abhi tak deliver nahi hua.\nAnswer:",
        "OD5530019283746650123",
    ),
    (
        "Copy the model number from the text exactly as it is written.\n\n"
        "Text: Is the charger with model number KT-4821PX3 in stock?\nAnswer: KT-4821PX3\n\n"
        "Text: Mujhe W H - 1 0 0 0 X M 5 model wala headphones chahiye.\nAnswer:",
        "W H - 1 0 0 0 X M 5",
    ),
    (
        "Copy the name of the city from the text exactly as it is written.\n\n"
        "Text: मेरा ऑर्डर पुणे में अटका है।\nAnswer: पुणे\n\n"
        "Text: पार्सल लखनऊ से कब निकलेगा?\nAnswer:",
        "लखनऊ",
    ),
]
MAX_NEW_BYTES = 48


def _version(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def environment() -> dict:
    env = {
        "python": platform.python_version(),
        **{p: _version(p) for p in ["torch", "transformers", "xlstm", "mlstm_kernels", "triton", "accelerate"]},
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
    }
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        env.update(
            gpu=torch.cuda.get_device_name(),
            compute_capability=f"{major}.{minor}",
            triton_officially_supported=major >= 8,
            bf16_supported=torch.cuda.is_bf16_supported(),
            gpu_memory_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
        )
    return env


def run_prompts(lm) -> dict:
    outputs, seconds = [], []
    for prompt, gold in PROMPTS:
        out = lm.generate([prompt], max_new_bytes=MAX_NEW_BYTES)
        outputs.append(clean_prediction(out.texts[0], max_bytes=MAX_NEW_BYTES))
        seconds.append(out.seconds)
    # second pass for timing after warm-up (Triton compiles kernels on first use)
    for prompt, _ in PROMPTS:
        seconds.append(lm.generate([prompt], max_new_bytes=MAX_NEW_BYTES).seconds)
    batched = lm.generate([p for p, _ in PROMPTS], max_new_bytes=MAX_NEW_BYTES)
    batched_preds = [clean_prediction(t, max_bytes=MAX_NEW_BYTES) for t in batched.texts]
    result = {
        "outputs": outputs,
        "exact_match": [o == g for o, (_, g) in zip(outputs, PROMPTS)],
        "batch_equals_single": batched_preds == outputs,
        "batched_outputs": batched_preds,
        "median_generate_s_after_warmup": statistics.median(seconds[len(PROMPTS):]),
        "peak_memory_gb": _memory_gb(lm.device),
    }
    try:  # a timing failure must not hide the generation results
        result["median_prefill_s"] = statistics.median(lm.time_prefill(PROMPTS[0][0]))
    except Exception as e:
        result["prefill_error"] = f"{type(e).__name__}: {e}"
    return result


def _memory_gb(device: str) -> float | None:
    if device.startswith("cuda"):
        return round(torch.cuda.max_memory_allocated() / 1e9, 2)
    if device.startswith("mps"):
        return round(torch.mps.driver_allocated_memory() / 1e9, 2)  # current, not peak
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--triplet", default="bolmo1b")
    ap.add_argument("--roles", nargs="+", default=["parent", "stage1", "final"])
    ap.add_argument("--backends", nargs="+", default=None,
                    help="xLSTM kernels to try on byte models (default: triton and native on CUDA, native elsewhere)")
    ap.add_argument("--dtype", default="auto", help="auto = bfloat16 on CC>=8.0, else float32")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.backends is None:
        args.backends = ["triton", "native"] if args.device.startswith("cuda") else ["native"]
    env = environment()
    print(json.dumps(env, indent=2))
    report = {"environment": env, "runs": []}

    for spec in load_specs(triplets=[args.triplet], roles=args.roles):
        for backend in args.backends if spec.kind == "byte" else [None]:
            run = {"model": spec.name, "repo": spec.repo, "backend": backend}
            print(f"\n=== {spec.name} ({spec.repo}) backend={backend} ===", flush=True)
            lm = None
            try:
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                lm = load_model(spec, device=args.device, dtype=args.dtype, mlstm_backend=backend or "auto")
                run["dtype"] = str(lm.dtype)
                run.update(run_prompts(lm))
                run["status"] = "ok"
            except Exception as e:  # report and continue with the next model/backend
                run["status"] = "error"
                run["error"] = f"{type(e).__name__}: {e}"
                run["traceback"] = traceback.format_exc(limit=8)
            finally:
                if lm is not None:
                    lm.unload()
            print(json.dumps({k: v for k, v in run.items() if k != "traceback"}, ensure_ascii=False, indent=2), flush=True)
            report["runs"].append(run)

    # Verdicts
    print("\n=== VERDICT ===")
    by_backend: dict[str, list[dict]] = {}
    for run in report["runs"]:
        by_backend.setdefault(str(run["backend"]), []).append(run)
    for backend, runs in by_backend.items():
        status = "OK" if all(r["status"] == "ok" for r in runs) else "FAILED"
        print(f"backend={backend}: {status} ({', '.join(r['model'] + ':' + r['status'] for r in runs)})")
    byte_ok = [r for r in report["runs"] if r["backend"] and r["status"] == "ok"]
    for model in sorted({r["model"] for r in byte_ok}):
        outs = {r["backend"]: r["outputs"] for r in byte_ok if r["model"] == model}
        if len(outs) > 1:
            same = len({json.dumps(v) for v in outs.values()}) == 1
            print(f"{model}: triton and native outputs {'MATCH' if same else 'DIFFER'}")
    for r in report["runs"]:
        if r["status"] == "ok" and not r["batch_equals_single"]:
            print(f"{r['model']} backend={r['backend']}: batched output DIFFERS from single -> keep batch_size=1")

    gpu = env.get("gpu", args.device).replace(" ", "_")
    out = Path(args.out or f"results/smoke_{args.triplet}_{gpu}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nwrote {out}")
    return 0 if any(r["status"] == "ok" for r in report["runs"]) else 1


if __name__ == "__main__":
    sys.exit(main())

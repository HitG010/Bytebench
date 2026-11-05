"""Dtype check for the Bolmo-7B byte models on Kaggle 2 x T4 (Phase B, run 3).

    python scripts/smoke_7b_dtype.py --out /kaggle/working/results/smoke_7b_dtype

In the 7B smoke test, float16 and bfloat16 gave different answers for the byte models on some prompts
(Stage 1: 16 of 20 the same; final: 18 of 20). This check shows which of them to trust. Each model runs
the same pilot prompts as the smoke test (T1 first 5 items, T2 first 10 items, gold scoring), split over
both GPUs and loaded shard by shard:

- float16, with the largest activation and the count of inf/NaN after each layer (is there an overflow?);
- float32, the reference, if it fits: the weights alone need about 30.5 GB of the 32.2 GB of two T4s.

Output: <out>/<dtype>/<task folder>/<model>.jsonl and <out>/summary.json (rewritten after each step).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from smoke_8b import ActivationMonitor, compare, free_gpu, gpu_memory

from bytebench.models import load_model, load_specs
from bytebench.runner import output_path, run_model
from bytebench.schema import load_examples

TASKS = {"t1": ("configs/t1_main.yaml", 5), "t2": ("configs/t2_main.yaml", 10)}  # pilot items, as in the smoke test


def run_task(lm, config: str, limit: int, out_dir: Path) -> Path:
    cfg = yaml.safe_load(open(config))
    clean = load_examples(cfg["data"]["clean"])
    keep = {ex.id for ex in clean[:limit]}
    examples = [ex for ex in clean if ex.id in keep] + [ex for ex in load_examples(cfg["data"]["perturbed"]) if ex.id in keep]
    dec, prm = cfg["decoding"], cfg["prompt"]
    path = output_path(out_dir, lm.spec.name, examples[0].task)
    run_model(lm, examples, shot_pool=clean, out_path=path, modes=prm["modes"], n_shots=prm["n_shots"],
              shot_seed=cfg["seed"], batch_size=1, stop=dec["stop"], budget_factor=dec["max_new_bytes_factor"],
              budget_extra=dec["max_new_bytes_extra"], score_gold=True)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/smoke_7b_dtype")
    ap.add_argument("--shards", default="/kaggle/working/shards")
    ap.add_argument("--roles", nargs="+", default=["final", "stage1"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                     "torch": torch.__version__, "models": {}}

    def save() -> None:
        (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")

    for spec in load_specs(triplets=["bolmo7b"], roles=args.roles):
        info = summary["models"].setdefault(spec.role, {})
        paths: dict = {}
        for dtype in ("float16", "float32"):
            step = info.setdefault(dtype, {})
            lm, monitor = None, None
            t0 = time.perf_counter()
            try:
                lm = load_model(spec, device="split", dtype=dtype, shard_dir=args.shards)
                step["load_s"] = round(time.perf_counter() - t0, 1)
                step["memory_after_load"] = gpu_memory()
                monitor = ActivationMonitor(lm.model) if dtype == "float16" else None
                for task, (config, limit) in TASKS.items():
                    t1 = time.perf_counter()
                    paths[(dtype, task)] = run_task(lm, config, limit, out / dtype)
                    step[f"{task}_s"] = round(time.perf_counter() - t1, 1)
                    save()
                if monitor:
                    step["activations"] = monitor.report()
                step["memory_peak"] = gpu_memory()
                step["status"] = "ok"
            except RuntimeError as e:  # torch.cuda.OutOfMemoryError is a RuntimeError
                step["status"] = f"failed: {type(e).__name__}: {str(e)[:300]}"
            finally:
                if monitor:
                    monitor.remove()
                free_gpu(lm)
            print(f"[{spec.name}] {dtype}: {step['status']}", flush=True)
            save()
        for task in TASKS:
            if ("float16", task) in paths and ("float32", task) in paths:
                info[f"compare_{task}"] = compare(paths[("float16", task)], paths[("float32", task)])
        save()
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

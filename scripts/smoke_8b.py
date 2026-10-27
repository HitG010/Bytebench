"""Smoke test for the Bwen-8B set on Kaggle 2 x T4: one model split over both GPUs, float16.

    python scripts/smoke_8b.py --out /kaggle/working/results/smoke_8b

Part A (Bolmo-1B, checks the split): the parent and the final model, each split over the GPUs, in
float32 and in float16, on the first T2 main-run items. Float32 must give the same outputs as the
T2 main run (one GPU per model); float16 shows the effect of the lower precision on these models.

Part B (Bwen-8B set): for each model, load in float16 over both GPUs (time, memory per GPU), run
the first T2 and T1 main-run items with gold scoring (time per prompt) and track the largest
absolute activation and any inf/NaN after each decoder layer (float16 overflow). Then reload in
bfloat16 (emulated on a T4) and rerun the first prompts for comparison.

All models load shard by shard (``load_streamed``): the disk holds one shard at a time. In run 1,
/tmp became read-only during the second large download. Byte models in float16 use the xLSTM
float32 fix (``float32_xlstm``); in run 1, Bolmo-1B failed in plain float16.

Output: <out>/<part>/<dtype>/<task>/<model>.jsonl and <out>/summary.json (rewritten after each step).
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
import traceback
from pathlib import Path

import torch
import yaml

from bytebench.models import load_model, load_specs
from bytebench.runner import output_path, run_model
from bytebench.schema import load_examples

TASKS = {"t2": "configs/t2_main.yaml", "t1": "configs/t1_main.yaml"}
OFFSET = 100  # the main runs use the items after the 100 pilot items


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)] if path.exists() else []


def task_examples(config: str, limit: int):
    cfg = yaml.safe_load(open(config))
    clean = load_examples(cfg["data"]["clean"])
    keep = {ex.id for ex in clean[OFFSET : OFFSET + limit]}
    perturbed = [ex for ex in load_examples(cfg["data"]["perturbed"]) if ex.id in keep]
    return cfg, clean, [ex for ex in clean if ex.id in keep] + perturbed


def run_task(lm, task: str, limit: int, out_dir: Path, minutes: float | None = None) -> dict:
    """The first ``limit`` main-run items of one task (clean and noisy draws), copy mode, gold scoring."""
    cfg, pool, examples = task_examples(TASKS[task], limit)
    dec, prm = cfg["decoding"], cfg["prompt"]
    path = output_path(out_dir, lm.spec.name, examples[0].task)
    t0, n = time.perf_counter(), 0
    for ex in examples:  # one at a time, so that the time limit can stop the loop
        n += run_model(lm, [ex], shot_pool=pool, out_path=path, modes=prm["modes"], n_shots=prm["n_shots"],
                       shot_seed=cfg["seed"], batch_size=1, stop=dec["stop"],
                       budget_factor=dec["max_new_bytes_factor"], budget_extra=dec["max_new_bytes_extra"],
                       score_gold=True, log_every=10**9, shots=prm.get("shots", "clean"))
        if minutes and time.perf_counter() - t0 > 60 * minutes:
            break
    wall = time.perf_counter() - t0
    rows = read_rows(path)
    return {
        "task": task, "prompts": n, "wall_s": round(wall, 1), "s_per_prompt": round(wall / max(1, n), 2),
        "gen_s_per_prompt": round(sum(r["batch_seconds"] for r in rows) / max(1, len(rows)), 2),
        "em_strict": round(sum(r["em_strict"] for r in rows) / max(1, len(rows)), 3),
        "nonfinite_gold_nll": sum(not (r["gold_nll"] == r["gold_nll"] and abs(r["gold_nll"]) < float("inf")) for r in rows),
        "path": str(path),
    }


def compare(path_a: Path, path_b: Path) -> dict:
    """Same prompts, two runs: share of identical predictions and the largest gold-NLL difference."""
    a, b = ({r["key"]: r for r in read_rows(p)} for p in (path_a, path_b))
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"n": 0}
    return {
        "n": len(keys),
        "same_pred": round(sum(a[k]["pred"] == b[k]["pred"] for k in keys) / len(keys), 3),
        "same_em": round(sum(a[k]["em_strict"] == b[k]["em_strict"] for k in keys) / len(keys), 3),
        "max_abs_d_gold_nll": round(max(abs(a[k]["gold_nll"] - b[k]["gold_nll"]) for k in keys), 4),
        "different": [{"key": k, "a": a[k]["pred"], "b": b[k]["pred"]} for k in keys if a[k]["pred"] != b[k]["pred"]][:10],
    }


class ActivationMonitor:
    """Largest finite |value| and count of inf/NaN after each decoder layer and the LM head.

    Kept on the GPU (no synchronisation per layer); read once at the end."""

    def __init__(self, model):
        mods = [(f"global.{i}", m) for i, m in enumerate(model.model.layers)]
        if hasattr(model.model, "local_encoder"):
            mods += [(f"local_enc.{i}", m) for i, m in enumerate(model.model.local_encoder.layers)]
            mods += [(f"local_dec.{i}", m) for i, m in enumerate(model.model.local_decoder.layers)]
        mods.append(("lm_head", model.lm_head))
        self.max: dict[str, torch.Tensor] = {}
        self.bad: dict[str, torch.Tensor] = {}
        self.handles = [m.register_forward_hook(self._hook(name)) for name, m in mods]

    def _hook(self, name: str):
        def hook(module, inputs, output):
            t = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.is_tensor(t) or t.numel() == 0 or not t.is_floating_point():
                return
            t = t.detach()
            finite = torch.isfinite(t)
            m = torch.where(finite, t.abs(), torch.zeros((), dtype=t.dtype, device=t.device)).amax().float()
            bad = (~finite).sum()
            if name in self.max:
                self.max[name] = torch.maximum(self.max[name], m.to(self.max[name].device))
                self.bad[name] = self.bad[name] + bad.to(self.bad[name].device)
            else:
                self.max[name], self.bad[name] = m, bad
        return hook

    def report(self) -> dict:
        per = {n: {"max_abs": round(float(self.max[n]), 1), "nonfinite": int(self.bad[n])} for n in self.max}
        top = sorted(per.items(), key=lambda kv: -kv[1]["max_abs"])[:5]
        return {"largest": dict(top), "nonfinite_total": sum(v["nonfinite"] for v in per.values()),
                "float16_max": 65504.0}

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def gpu_memory() -> list[dict]:
    return [{"gpu": i, "alloc_gb": round(torch.cuda.memory_allocated(i) / 1e9, 2),
             "peak_gb": round(torch.cuda.max_memory_allocated(i) / 1e9, 2),
             "total_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 2)}
            for i in range(torch.cuda.device_count())]


def free_gpu(lm) -> None:
    if lm is not None:
        lm.unload()
    gc.collect()
    torch.cuda.empty_cache()
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


def disk() -> str:
    return subprocess.run(["df", "-h"], capture_output=True, text=True).stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/smoke_8b")
    ap.add_argument("--shards", default="/kaggle/working/shards", help="folder for one checkpoint shard at a time")
    ap.add_argument("--skip-1b", action="store_true")
    ap.add_argument("--roles-8b", nargs="+", default=["final", "stage1"], help="run 1 tested the parent")
    ap.add_argument("--t2-limit", type=int, default=10, help="T2 main-run items (about 3.4 prompts per item)")
    ap.add_argument("--t1-limit", type=int, default=5, help="T1 main-run items (about 7.4 prompts per item)")
    ap.add_argument("--bf16-t2-limit", type=int, default=3)
    ap.add_argument("--bf16-t1-limit", type=int, default=2)
    ap.add_argument("--bf16-minutes", type=float, default=12, help="time limit per task for the bfloat16 rerun")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "torch": torch.__version__, "bf16_supported": torch.cuda.is_bf16_supported(),
        "disk_start": disk(), "part_a": {}, "part_b": {},
    }

    def load(spec, dtype):
        t0 = time.perf_counter()
        lm = load_model(spec, device="split", dtype=dtype, shard_dir=args.shards)
        info = {"load_s": round(time.perf_counter() - t0, 1), "memory_after_load": gpu_memory(),
                "layers_per_gpu": _layers_per_gpu(lm.model), "attn": lm.model.config._attn_implementation,
                "xlstm_float32": sum(type(m).__name__ == "_Float32Kernel" for m in lm.model.modules())}
        return lm, info

    def save():
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(json.dumps(summary, ensure_ascii=False)[-3000:], flush=True)

    save()
    if not args.skip_1b:
        for spec in load_specs(triplets=["bolmo1b"], roles=["parent", "final"]):
            entry = summary["part_a"][spec.name] = {}
            for dtype in ("float32", "float16"):
                lm = None
                try:
                    lm, entry[dtype] = load(spec, dtype)
                    entry[dtype]["t2"] = run_task(lm, "t2", args.t2_limit, out / "part_a" / dtype)
                    entry[dtype]["memory_peak"] = gpu_memory()
                except Exception:
                    entry[dtype] = {**entry.get(dtype, {}), "error": traceback.format_exc()[-3000:]}
                finally:
                    free_gpu(lm)
                save()
            a, b = (out / "part_a" / d / "t2_devanagari" / f"{spec.name}.jsonl" for d in ("float32", "float16"))
            entry["float16_vs_float32"] = compare(a, b)
            save()

    for spec in load_specs(triplets=["bwen8b"], roles=args.roles_8b):
        entry = summary["part_b"][spec.name] = {}
        lm = None
        try:
            lm, entry["float16"] = load(spec, "float16")
            save()
            monitor = ActivationMonitor(lm.model)
            for task, limit in (("t2", args.t2_limit), ("t1", args.t1_limit)):
                entry["float16"][task] = run_task(lm, task, limit, out / "part_b" / "float16")
                save()
            entry["float16"]["activations"] = monitor.report()
            entry["float16"]["memory_peak"] = gpu_memory()
            monitor.remove()
            free_gpu(lm)
            lm = None
            save()

            lm, entry["bfloat16"] = load(spec, "bfloat16")
            for task, limit in (("t2", args.bf16_t2_limit), ("t1", args.bf16_t1_limit)):
                entry["bfloat16"][task] = run_task(lm, task, limit, out / "part_b" / "bfloat16", minutes=args.bf16_minutes)
                name = {"t2": "t2_devanagari", "t1": "t1_identifiers"}[task]
                entry["bfloat16"][f"{task}_vs_float16"] = compare(
                    out / "part_b" / "float16" / name / f"{spec.name}.jsonl",
                    out / "part_b" / "bfloat16" / name / f"{spec.name}.jsonl")
                save()
        except Exception:
            entry["error"] = traceback.format_exc()[-3000:]
        finally:
            free_gpu(lm)
            entry["disk_after"] = disk()
            save()


def _layers_per_gpu(model) -> dict:
    counts: dict[str, int] = {}
    for layer in model.model.layers:
        dev = str(next(layer.parameters()).device)
        counts[dev] = counts.get(dev, 0) + 1
    return counts


if __name__ == "__main__":
    main()

"""Trace how each model copies runs of one repeated character (repeat mechanism, T1 main run).

    python scripts/trace_runs.py --roles final stage1 parent   # all items (Mac MPS: about 1 hour)
    python scripts/trace_runs.py --roles final --limit 20      # quick check

Items: the repeat cell of the main run (copy mode, seed 0, items t1-00100..t1-00999) and, as a
control, the clean items whose ID has a run of 2 or more bytes. The prompts are the same as in the
main run. For each item it writes the forced-decoding trace of the gold (per byte or token: greedy
hit, greedy unit, patch end) and the unit ends over the ID in the input text (byte models:
Bolmo's prefill patch boundaries; subword models: token ends).
Output: results/runs/<model>.jsonl (resumes by key). Summary: scripts/analyze_runs.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

from bytebench.models import default_device, load_model, load_specs
from bytebench.prompts import build_prompt, select_shots
from bytebench.repeats import byte_runs
from bytebench.schema import Example, load_examples


def span_offset(prompt: str, ex: Example) -> int:
    """UTF-8 byte offset of the item's span in the last "Text:" line of the prompt."""
    i = prompt.rfind("Text: " + ex.context)
    if i < 0:
        raise ValueError(f"{ex.key}: context not found in the prompt")
    return len(prompt[: i + len("Text: ") + len(ex.left)].encode("utf-8"))


def input_unit_ends(lm, prompt: str, start: int, n: int) -> list[bool]:
    """One flag per byte of prompt[start : start + n] (byte offsets): True if a unit ends there."""
    if lm.is_byte:
        return lm.prefill_patch_ends(prompt, add_bos=True)[start : start + n]
    enc = lm.tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    to_byte = [0]
    for ch in prompt:
        to_byte.append(to_byte[-1] + len(ch.encode("utf-8")))
    ends = {to_byte[e] - 1 for _, e in enc["offset_mapping"]}
    return [start + i in ends for i in range(n)]


def select_items(cfg: dict, offset: int) -> list[Example]:
    clean = load_examples(cfg["data"]["clean"])
    keep = {ex.id for ex in clean[offset:]}
    repeat = [ex for ex in load_examples(cfg["data"]["perturbed"])
              if ex.id in keep and ex.perturbation == "repeat" and ex.seed == 0]
    control = [ex for ex in clean[offset:] if byte_runs(ex.span, min_len=2)]
    return repeat + control


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/t1_main.yaml")
    ap.add_argument("--roles", nargs="+", default=["final", "stage1", "parent"])
    ap.add_argument("--triplet", default="bolmo1b")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--offset", type=int, default=100, help="skip the pilot items, as in the main run")
    ap.add_argument("--limit", type=int, default=None, help="trace at most N items (for a quick check)")
    ap.add_argument("--output-dir", default="results/runs")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    shot_pool = load_examples(cfg["data"]["clean"])
    items = select_items(cfg, args.offset)[: args.limit]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for spec in load_specs(triplets=[args.triplet], roles=args.roles):
        path = out_dir / f"{spec.name}.jsonl"
        done = {json.loads(line)["key"] for line in open(path)} if path.exists() else set()
        todo = [ex for ex in items if ex.key not in done]
        print(f"[{spec.name}] {len(todo)} items to trace, {len(done)} already done -> {path}", file=sys.stderr)
        if not todo:
            continue
        lm = load_model(spec, device=args.device)
        t0 = time.perf_counter()
        try:
            with open(path, "a") as f:
                for k, ex in enumerate(todo, 1):
                    prompt = build_prompt(ex, select_shots(shot_pool, ex, cfg["prompt"]["n_shots"], cfg["seed"]), "copy")
                    gold = ex.gold("copy")
                    start = span_offset(prompt, ex)
                    record = {
                        "model": spec.name,
                        "revision": spec.revision,
                        "key": ex.key,
                        "id": ex.id,
                        "slot": ex.slot,
                        "perturbation": ex.perturbation,
                        "gold": gold,
                        "continuation": " " + gold,  # as in the main run's gold scoring
                        "trace": lm.trace_gold(prompt, " " + gold),
                        "input_unit_ends": input_unit_ends(lm, prompt, start, len(gold.encode("utf-8"))),
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    if k % 50 == 0:
                        rate = (time.perf_counter() - t0) / k
                        print(f"[{spec.name}] {k}/{len(todo)} ({rate:.2f} s/item)", file=sys.stderr)
        finally:
            lm.unload()


if __name__ == "__main__":
    main()

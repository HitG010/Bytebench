"""Trace how each model copies runs of one repeated character (repeat mechanism, T1 main run).

    python scripts/trace_runs.py --roles final stage1 parent   # all items (Mac MPS: about 1 hour)
    python scripts/trace_runs.py --roles final --limit 20      # quick check
    python scripts/trace_runs.py --roles final stage1 --boundaries parent_runs   # intervention

Items: the repeat cell of the main run (copy mode, seed 0, items t1-00100..t1-00999) and, as a
control, the clean items whose ID has a run of 2 or more bytes. The prompts are the same as in the
main run. For each item it writes the forced-decoding trace of the gold (per byte or token: greedy
hit, greedy unit, patch end) and the unit ends over the ID in the input text (byte models:
Bolmo's prefill patch boundaries; subword models: token ends).
Output: results/runs/<model>.jsonl (resumes by key). Summary: scripts/analyze_runs.py.

Intervention (byte models only): ``--boundaries`` forces Bolmo's patch ends in the prefill and in
decoding (see ``bytebench.repeats.forced_ends``): ``parent`` uses the parent's token ends
everywhere, ``parent_runs`` only at the runs of the ID, ``flip_runs`` as ``parent_runs`` with one
boundary inverted inside each run. Output: results/runs/<model>.<boundaries>.jsonl. Before the
first ``--check`` items, the script tests that forcing the model's own choices gives the same trace.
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
from bytebench.repeats import BOUNDARY_CONDITIONS, byte_runs, forced_ends, token_ends
from bytebench.schema import Example, load_examples


def span_offset(prompt: str, ex: Example) -> int:
    """UTF-8 byte offset of the item's span in the last "Text:" line of the prompt."""
    i = prompt.rfind("Text: " + ex.context)
    if i < 0:
        raise ValueError(f"{ex.key}: context not found in the prompt")
    return len(prompt[: i + len("Text: ") + len(ex.left)].encode("utf-8"))


def input_unit_ends(lm, prompt: str, start: int, n: int, forced: list[bool | None] | None = None) -> list[bool]:
    """One flag per byte of prompt[start : start + n] (byte offsets): True if a unit ends there.

    Byte models: the prefill patch ends, with the ``forced`` flags (one per prompt byte) in place.
    """
    if lm.is_byte:
        ends = lm.prefill_patch_ends(prompt, add_bos=True)
        if forced is not None:
            ends = [own if f is None else f for own, f in zip(ends, forced)]
        return ends[start : start + n]
    return token_ends(lm.tokenizer, prompt)[start : start + n]


def check_forcing(lm, prompt: str, continuation: str) -> None:
    """Forcing the model's own boundary choices must give the same trace; forcing others must not."""
    free = lm.trace_gold(prompt, continuation)
    own = lm.prefill_patch_ends(prompt, add_bos=True)[:-1] + [None]
    same = lm.trace_gold(prompt, continuation, ends=own + free["patch_end"])
    diff = max(abs(a - b) for a, b in zip(same["logp"], free["logp"]))
    if any(same[k] != free[k] for k in ("hit", "greedy", "patch_end", "after")) or diff > 1e-4:
        raise RuntimeError(f"forcing the model's own boundaries changed the trace (max logp change {diff:.2g})")
    single = lm.trace_gold(prompt, continuation, ends=[True] * (len(own) - 1) + [None] * (len(free["hit"]) + 1))
    if max(abs(a - b) for a, b in zip(single["logp"], free["logp"])) < 1e-6:
        raise RuntimeError("one-byte prefill patches did not change the trace: the prefill override has no effect")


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
    ap.add_argument("--boundaries", choices=BOUNDARY_CONDITIONS, default="own",
                    help="patch ends to force on byte models (own: none)")
    ap.add_argument("--check", type=int, default=20, help="test the forcing on the first N items first")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    shot_pool = load_examples(cfg["data"]["clean"])
    items = select_items(cfg, args.offset)[: args.limit]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = load_specs(triplets=[args.triplet], roles=args.roles)
    parent_tok = None
    if args.boundaries != "own":
        from transformers import AutoTokenizer

        if any(spec.kind != "byte" for spec in specs):
            sys.exit("--boundaries is only for byte models")
        (parent,) = load_specs(triplets=[args.triplet], roles=["parent"])
        parent_tok = AutoTokenizer.from_pretrained(parent.repo, revision=parent.revision)

    for spec in specs:
        suffix = "" if args.boundaries == "own" else f".{args.boundaries}"
        path = out_dir / f"{spec.name}{suffix}.jsonl"
        done = {json.loads(line)["key"] for line in open(path)} if path.exists() else set()
        todo = [ex for ex in items if ex.key not in done]
        print(f"[{spec.name}] {len(todo)} items to trace, {len(done)} already done -> {path}", file=sys.stderr)
        if not todo:
            continue
        lm = load_model(spec, device=args.device)
        if lm.is_byte and args.check:
            for ex in todo[: args.check]:
                prompt = build_prompt(ex, select_shots(shot_pool, ex, cfg["prompt"]["n_shots"], cfg["seed"]), "copy")
                check_forcing(lm, prompt, " " + ex.gold("copy"))
            print(f"[{spec.name}] forcing check passed on {min(args.check, len(todo))} items", file=sys.stderr)
        t0 = time.perf_counter()
        try:
            with open(path, "a") as f:
                for k, ex in enumerate(todo, 1):
                    prompt = build_prompt(ex, select_shots(shot_pool, ex, cfg["prompt"]["n_shots"], cfg["seed"]), "copy")
                    gold = ex.gold("copy")
                    start = span_offset(prompt, ex)
                    ends = None
                    if parent_tok is not None:
                        n = len(prompt.encode("utf-8"))
                        parent_ends = token_ends(parent_tok, prompt) + token_ends(parent_tok, " " + gold)
                        ends = forced_ends(args.boundaries, parent_ends, start, n, gold, ex.key)
                    record = {
                        "model": spec.name,
                        "revision": spec.revision,
                        "key": ex.key,
                        "id": ex.id,
                        "slot": ex.slot,
                        "perturbation": ex.perturbation,
                        "boundaries": args.boundaries,
                        "gold": gold,
                        "continuation": " " + gold,  # as in the main run's gold scoring
                        "trace": lm.trace_gold(prompt, " " + gold, ends),
                        "input_unit_ends": input_unit_ends(lm, prompt, start, len(gold.encode("utf-8")),
                                                           ends[: len(prompt.encode("utf-8"))] if ends else None),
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

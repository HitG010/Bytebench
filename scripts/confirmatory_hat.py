"""Preregistered tests of the string probe on the TFree-HAT models, as in docs/preregistration_hat.md.

    python scripts/confirmatory_hat.py
    python scripts/confirmatory_hat.py --results results/hat_smoke --smoke --out /tmp/c.md   # design check

The models: Llama 3.1 8B (parent), TFree-HAT 8B (Llama 3.1 8B converted to HAT) and TFree-HAT 7B (HAT from the
start, no parent), all in bfloat16 on two GPUs, on the items of the string probe (docs/preregistration_digits.md).
The comparison set is Blama-8B with its parent Meta-Llama-3-8B, in the bfloat16 records of the Blama precision check
(results/dtype_blama: the 300 plain digit strings of the main items).

Primary tests (paired bootstrap, 10,000 resamples, strict EM, copy mode, clean shots), on the long plain digit
strings (14, 18 and 22 digits; 180 items):

  G1  equivalence: the 95% interval of TFree-HAT 8B - Llama 3.1 8B is inside [-0.05, +0.05];
  G2  recipe contrast: (TFree-HAT 8B - Llama 3.1 8B) - (Blama-8B - Meta-Llama-3-8B) > 0, two-sided p < 0.05
      (one test of a direction, so no Holm correction);
  G3  level: the lower bound of the 95% interval of TFree-HAT 7B exact match is 0.95 or more.

Secondary (no predictions): exact match per format and length; TFree-HAT 8B - parent per cell; the plain digit
strings per length next to the Blama-8B set; the kinds of wrong answers and the position of the first wrong digit;
the cache check of the HAT models; the time per prompt. Writes confirmatory_hat.md in --results (or to --out).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from confirmatory_blama import first_wrong
from confirmatory_digits import (ALPHA, LONG, MAIN_PER_MODEL, MARGIN, _fmt, _p, answer_kind, cell_ids, gap,
                                 is_smoke, table, tables, with_meta)

from bytebench.analysis import load
from bytebench.data.strings import FORMATS, LENGTHS, TASK
from bytebench.specs import load_specs
from bytebench.stats import paired_bootstrap

SETS = ("hat8b", "hat7b")
MODELS = [("hat8b", "parent"), ("hat8b", "final"), ("hat7b", "final")]
KINDS = {"parent": "subword", "final": "hat"}
BLAMA = "blama8b"
BLAMA_PER_MODEL = 300  # the plain digit strings of the main items
DTYPE, GPUS = "bfloat16", 2
FLOOR = 1 - MARGIN  # G3: the four earlier parents copy all 180 strings
NAMES = {("hat8b", "parent"): "Llama 3.1 8B", ("hat8b", "final"): "TFree-HAT 8B", ("hat7b", "final"): "TFree-HAT 7B",
         (BLAMA, "parent"): "Meta-Llama-3-8B", (BLAMA, "final"): "Blama-8B"}


def _have(em: dict, *models) -> bool:
    return all(m in em for m in models)


def primary(em: dict, item: dict) -> list[dict]:
    """G1 to G3 with verdicts. A test whose records are missing is left out."""
    ids = cell_ids(item, "digits", LONG)
    out = []
    if _have(em, ("hat8b", "parent"), ("hat8b", "final")):
        e = paired_bootstrap(gap(em, "hat8b", ids))
        out.append({"name": "G1", "text": "TFree-HAT 8B − Llama 3.1 8B", "predicted": "95% CI inside [−0.05, +0.05]",
                    "est": e, "p": None,
                    "verdict": "supported" if e.lo >= -MARGIN and e.hi <= MARGIN else "not supported"})
        if _have(em, (BLAMA, "parent"), (BLAMA, "final")):
            e = paired_bootstrap(gap(em, "hat8b", ids) - gap(em, BLAMA, ids))
            verdict = ("supported" if e.value > 0 else "opposite") if e.p < ALPHA else "not supported"
            out.append({"name": "G2", "text": "(TFree-HAT 8B − Llama 3.1 8B) − (Blama-8B − Meta-Llama-3-8B), bfloat16",
                        "predicted": "> 0", "est": e, "p": e.p, "verdict": verdict})
    if _have(em, ("hat7b", "final")):
        e = paired_bootstrap(np.array([em[("hat7b", "final")][i] for i in ids]))
        out.append({"name": "G3", "text": "TFree-HAT 7B exact match", "predicted": f"95% CI lower bound ≥ {FLOOR:.2f}",
                    "est": e, "p": None, "verdict": "supported" if e.lo >= FLOOR else "not supported"})
    return out


def _settings(model: str, sub: list[dict], pinned: dict) -> list[str]:
    problems = []
    if any(pinned.get(model) != r.get("revision") for r in sub):
        problems.append(f"{model}: revision is not the pinned one")
    if {r.get("dtype") for r in sub} != {DTYPE} or {r.get("n_gpus") for r in sub} != {GPUS}:
        problems.append(f"{model}: dtype or number of GPUs is not {DTYPE} on {GPUS}")
    if any(r["mode"] != "copy" or r.get("shots", "clean") != "clean" or r["perturbation"] != "clean" for r in sub):
        problems.append(f"{model}: records outside copy mode with clean shots and no noise")
    if any(r["task"] != TASK for r in sub):
        problems.append(f"{model}: records of another task")
    return problems


def check_design(rows: list[dict], smoke: bool) -> tuple[list[str], list[str]]:
    """Problems and notes of the HAT records. On the smoke items, a model without records is a note."""
    problems, notes = [], []
    pinned = {s.name: s.revision for s in load_specs(triplets=list(SETS))}
    if any(r["triplet"] not in SETS or (r["triplet"], r["role"]) not in MODELS for r in rows):
        problems.append("records of another set or role")
    for t, role in MODELS:
        model = f"{t}-{role}"
        sub = [r for r in rows if r["triplet"] == t and r["role"] == role]
        if not sub:
            (notes if smoke else problems).append(f"{model}: no records")
            continue
        if not smoke and len(sub) != MAIN_PER_MODEL:
            problems.append(f"{model}: {len(sub)} records, expected {MAIN_PER_MODEL}")
        if len({r["id"] for r in sub}) != len(sub):
            problems.append(f"{model}: an item has more than one record")
        if {r.get("kind") for r in sub} != {KINDS[role]}:
            problems.append(f"{model}: kind is not {KINDS[role]}")
        problems += _settings(model, sub, pinned)
    if any(is_smoke(r["id"]) != smoke for r in rows):
        problems.append("smoke items in the main records" if not smoke else "main items in the smoke records")
    return problems, notes


def check_blama(rows: list[dict], long_ids: list[str]) -> list[str]:
    """Problems of the Blama-8B bfloat16 records that G2 uses."""
    problems = []
    pinned = {s.name: s.revision for s in load_specs(triplets=[BLAMA])}
    for role in ("parent", "final"):
        model = f"{BLAMA}-{role}"
        sub = [r for r in rows if r["triplet"] == BLAMA and r["role"] == role]
        if len(sub) != BLAMA_PER_MODEL:
            problems.append(f"{model}: {len(sub)} bfloat16 records, expected {BLAMA_PER_MODEL}")
        if any(r["format"] != "digits" or is_smoke(r["id"]) for r in sub):
            problems.append(f"{model}: records outside the plain digit strings of the main items")
        missing = set(long_ids) - {r["id"] for r in sub}
        if missing:
            problems.append(f"{model}: no record for {len(missing)} long plain digit strings")
        problems += _settings(model, sub, pinned)
    return problems


def cache_checks(results: Path) -> list[list]:
    """Per HAT model: prompts where cached and uncached output agree, the model-card answer, the largest logit
    difference."""
    lines = []
    for t, role in MODELS:
        path = results / "checks" / f"{t}-{role}.jsonl"
        if role != "final" or not path.exists():
            continue
        rows = [json.loads(line) for line in path.open()]
        card = [r for r in rows if r["key"] == "model-card"]
        probe = [r for r in rows if r["key"] != "model-card"]
        lines.append([NAMES[(t, role)], f"{sum(r['same'] for r in probe)} of {len(probe)}",
                      ("same" if card[0]["same"] else "different") if card else "–",
                      f"{max(r['max_logit_diff'] for r in probe):.3f}" if probe else "–"])
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/strings_hat")
    ap.add_argument("--blama", default="results/dtype_blama", help="the bfloat16 records of the Blama-8B set")
    ap.add_argument("--data", default="data/processed/tp_strings.jsonl")
    ap.add_argument("--smoke", action="store_true", help="design check on the smoke items; no verdicts")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = with_meta(load(Path(args.results) / TASK), Path(args.data))
    problems, notes = check_design(rows, args.smoke)
    blama = []
    if not args.smoke:
        path = Path(args.blama) / TASK
        blama = [r for r in with_meta(load(path), Path(args.data)) if r["triplet"] == BLAMA] if path.exists() else []
    em, item = tables(rows + blama)
    hat_ids = {r["id"] for r in rows}
    item = {i: v for i, v in item.items() if i in hat_ids}
    long_ids = cell_ids(item, "digits", LONG)
    if not args.smoke:
        problems += check_blama(blama, long_ids)

    md = ["# String probe, TFree-HAT models: preregistered tests" + (" (SMOKE ITEMS: not a result)" if args.smoke else ""),
          "", f"Records: {len(rows)} (TFree-HAT sets), {len(blama)} (Blama-8B set, bfloat16). "
          + ("Design check: no problems." if not problems else "**Design problems:** " + "; ".join(problems))
          + ("" if not notes else " Notes: " + "; ".join(notes) + "."), ""]

    if not args.smoke:
        md += ["## 1. Primary tests (long plain digit strings)", ""]
        md += table(["Test", "Contrast", "Predicted", "Estimate [95% CI]", "n", "p", "Verdict"],
                    [[h["name"], h["text"], h["predicted"], _fmt(h["est"]), h["est"].n,
                      _p(h["p"]) if h["p"] is not None else "–", h["verdict"]] for h in primary(em, item)])

    md += ["## 2. Exact match per cell (secondary)", ""]
    lines = []
    for fmt in FORMATS:
        for n in LENGTHS:
            ids = cell_ids(item, fmt, (n,))
            if not ids:
                continue
            acc = [f"{np.mean([em[m][i] for i in ids]):.3f}" if m in em else "–" for m in MODELS]
            diff = (_fmt(paired_bootstrap(gap(em, "hat8b", ids)))
                    if _have(em, ("hat8b", "parent"), ("hat8b", "final")) and len(ids) >= 2 else "–")
            lines.append([fmt, n, len(ids)] + acc + [diff])
    md += table(["Format", "Length", "n"] + [NAMES[m] for m in MODELS] + ["TFree-HAT 8B − parent [95% CI]"], lines)

    if not args.smoke:
        sets = [m for m in MODELS + [(BLAMA, "parent"), (BLAMA, "final")] if m in em]
        md += ["## 3. Plain digit strings per length, with the Blama-8B set in bfloat16 (secondary)", ""]
        lines = []
        for n in LENGTHS:
            ids = cell_ids(item, "digits", (n,))
            lines.append([n, len(ids)] + [f"{np.mean([em[m][i] for i in ids]):.3f}" for m in sets])
        md += table(["Length", "n"] + [NAMES[m] for m in sets], lines)

        md += ["## 4. Wrong answers on the long plain digit strings (secondary)", ""]
        all_rows = rows + blama
        kinds = Counter(((r["triplet"], r["role"]), answer_kind(r["gold"], r["pred"]))
                        for r in all_rows if r["id"] in set(long_ids))
        md += table(["Model", "Correct", "Shorter", "Longer", "Same length"],
                    [[NAMES[m]] + [kinds[(m, k)] for k in ("correct", "shorter", "longer", "same length")] for m in sets])
        md += ["Index of the first wrong digit (0-based) and the number of answers:", ""]
        for m in sets:
            pos = Counter(first_wrong(r["gold"], r["pred"]) for r in all_rows
                          if r["id"] in set(long_ids) and (r["triplet"], r["role"]) == m and r["pred"] != r["gold"])
            md += [f"- {NAMES[m]}: " + (", ".join(f"{i}: {k}" for i, k in sorted(pos.items())) or "no wrong answer")]
        md += [""]

    md += ["## 5. Cache check of the HAT models (secondary)", ""]
    md += table(["Model", "Cached and uncached agree", "Model-card example", "Largest logit difference"],
                cache_checks(Path(args.results)))

    md += ["## 6. Time per prompt (secondary)", ""]
    md += table(["Model", "Prompts", "Median s", "Mean s"],
                [[NAMES[m], len(s), f"{np.median(s):.2f}", f"{np.mean(s):.2f}"] for m in MODELS
                 if (s := [r["batch_seconds"] for r in rows if (r["triplet"], r["role"]) == m])])

    text = "\n".join(md) + "\n"
    path = Path(args.out) if args.out else Path(args.results) / "confirmatory_hat.md"
    path.write_text(text)
    print(text)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

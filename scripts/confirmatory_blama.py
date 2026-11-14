"""Preregistered tests of the string probe on the Blama-8B set, as in docs/preregistration_blama.md.

    python scripts/confirmatory_blama.py
    python scripts/confirmatory_blama.py --results results/strings_blama_smoke --smoke --out /tmp/c.md   # design check

The Blama-8B set (Meta-Llama-3-8B, Llama-3-Blama-8B-Stage1, Llama-3-Blama-8B) runs the items of the string probe
(docs/preregistration_digits.md). Its parent tokenizer groups digits, as the OLMo tokenizers do, but the parent
is from another family. The Bwen-8B records of the first probe (results/strings_main) are the comparison set.

Primary family (Holm over three tests, alpha = 0.05; paired bootstrap, 10,000 resamples, strict EM, copy mode,
clean shots), on the long plain digit strings (14, 18 and 22 digits; 180 items):

  B1  final - parent < 0 in the Blama-8B set;
  B2  separators help: (final - parent, grouped) - (final - parent, digits) > 0, over the pairs with the same digits;
  B3  set contrast: (final - parent, Blama-8B set) - (final - parent, Bwen-8B set) < 0, over the same items.

Secondary (no predictions): exact match per format and length; final - parent per cell; Stage 1; letter strings;
the kinds of wrong answers; the position of the first wrong digit. Writes confirmatory_blama.md in --results
(or to --out).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from confirmatory_digits import (ALPHA, LONG, MAIN_PER_MODEL, METRIC, ROLES, _fmt, _p, answer_kind, cell_ids, gap,
                                 hypothesis_values, is_smoke, table, tables, with_meta)

from bytebench.analysis import load
from bytebench.data.strings import FORMATS, LENGTHS, TASK
from bytebench.specs import load_specs
from bytebench.stats import holm, paired_bootstrap

SET, OTHER = "blama8b", "bwen8b"
DTYPE, GPUS = "float16", 2
# (name, kind, predicted sign)
HYPOTHESES = [("B1", "deficit", -1), ("B2", "separators", +1), ("B3", "set contrast", -1)]
TEXT = {
    "deficit": "final − parent, long plain digits",
    "separators": "(final − parent, grouped) − (final − parent, digits), long pairs",
    "set contrast": "(final − parent) − (final − parent in the Bwen-8B set), long plain digits",
}


def primary(em: dict, item: dict) -> list[dict]:
    """The three tests with Holm-adjusted p-values and verdicts. B3 is left out without the Bwen-8B records."""
    out = []
    for name, kind, sign in HYPOTHESES:
        need = [SET] + ([OTHER] if kind == "set contrast" else [])
        if any((t, role) not in em for t in need for role in ("parent", "final")):
            continue
        e = paired_bootstrap(hypothesis_values(em, item, kind, SET))
        out.append({"name": name, "kind": kind, "sign": sign, "est": e})
    for h, p in zip(out, holm([h["est"].p for h in out])):
        h["holm"] = p
        ok = p < ALPHA and np.sign(h["est"].value) == h["sign"]
        h["verdict"] = "supported" if ok else ("opposite" if p < ALPHA else "not supported")
    return out


def first_wrong(gold: str, pred: str) -> int:
    """0-based index of the first character of the answer that is not the gold character."""
    i = 0
    while i < min(len(gold), len(pred)) and gold[i] == pred[i]:
        i += 1
    return i


def check_design(rows: list[dict], smoke: bool) -> list[str]:
    """Problems of the Blama-8B records (the Bwen-8B records were checked by confirmatory_digits.py)."""
    problems = []
    pinned = {s.name: s.revision for s in load_specs(triplets=[SET])}
    for model, n in sorted(Counter(r["model"] for r in rows).items()):
        sub = [r for r in rows if r["model"] == model]
        if not smoke and n != MAIN_PER_MODEL:
            problems.append(f"{model}: {n} records, expected {MAIN_PER_MODEL}")
        if any(pinned.get(model) != r.get("revision") for r in sub):
            problems.append(f"{model}: revision is not the pinned one")
        if {r.get("dtype") for r in sub} != {DTYPE} or {r.get("n_gpus") for r in sub} != {GPUS}:
            problems.append(f"{model}: dtype or number of GPUs is not {DTYPE} on {GPUS}")
    if {r["role"] for r in rows} != set(ROLES):
        problems.append("not all three models have records")
    if any(r["mode"] != "copy" or r.get("shots", "clean") != "clean" or r["perturbation"] != "clean" for r in rows):
        problems.append("records outside copy mode with clean shots and no noise")
    if any(r["task"] != TASK or r["triplet"] != SET for r in rows):
        problems.append("records of another task or set")
    if any(is_smoke(r["id"]) != smoke for r in rows):
        problems.append("smoke items in the main records" if not smoke else "main items in the smoke records")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/strings_blama")
    ap.add_argument("--other", default="results/strings_main", help="records of the first probe (the Bwen-8B set)")
    ap.add_argument("--data", default="data/processed/tp_strings.jsonl")
    ap.add_argument("--smoke", action="store_true", help="design check on the smoke items; no verdicts")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = with_meta(load(Path(args.results) / TASK), Path(args.data))
    problems = check_design(rows, args.smoke)
    other = []
    if not args.smoke and (Path(args.other) / TASK).exists():
        other = [r for r in with_meta(load(Path(args.other) / TASK), Path(args.data)) if r["triplet"] == OTHER]
    em, item = tables(rows + other)

    md = ["# String probe, Blama-8B set: preregistered tests" + (" (SMOKE ITEMS: not a result)" if args.smoke else ""), "",
          f"Records: {len(rows)} (Blama-8B set), {len(other)} (Bwen-8B set). "
          + ("Design check: no problems." if not problems else "**Design problems:** " + "; ".join(problems)), ""]

    if not args.smoke:
        md += ["## 1. Primary tests (Holm over the three tests)", ""]
        md += table(["Test", "Contrast", "Predicted", "Estimate [95% CI]", "n", "p", "Holm p", "Verdict"],
                    [[h["name"], TEXT[h["kind"]], "< 0" if h["sign"] < 0 else "> 0", _fmt(h["est"]), h["est"].n,
                      _p(h["est"].p), _p(h["holm"]), h["verdict"]] for h in primary(em, item)])

    md += ["## 2. Exact match per cell (secondary)", ""]
    lines = []
    for fmt in FORMATS:
        for n in LENGTHS:
            ids = [i for i in cell_ids(item, fmt, (n,)) if i in em.get((SET, "parent"), {})]
            if not ids:
                continue
            acc = [f"{np.mean([em[(SET, role)][i] for i in ids]):.3f}" if (SET, role) in em else "–" for role in ROLES]
            diff = _fmt(paired_bootstrap(gap(em, SET, ids))) if (SET, "final") in em and len(ids) >= 2 else "–"
            lines.append([fmt, n, len(ids)] + acc + [diff])
    md += table(["Format", "Length", "n", "Parent", "Stage 1", "Final", "Final − parent [95% CI]"], lines)

    if not args.smoke:
        md += ["## 3. Final − parent by format, long and short strings (secondary)", ""]
        lines = []
        for fmt in FORMATS:
            for label, lengths in (("6, 10", (6, 10)), ("14–22", LONG)):
                lines.append([fmt, label, len(cell_ids(item, fmt, lengths)),
                              _fmt(paired_bootstrap(gap(em, SET, cell_ids(item, fmt, lengths))))])
        md += table(["Format", "Lengths", "n", "Final − parent [95% CI]"], lines)

        long_ids = set(cell_ids(item, "digits", LONG))
        md += ["## 4. Wrong answers on the long plain digit strings (secondary)", ""]
        kinds = Counter((r["role"], answer_kind(r["gold"], r["pred"])) for r in rows if r["id"] in long_ids)
        md += table(["Model", "Correct", "Shorter", "Longer", "Same length"],
                    [[role] + [kinds[(role, k)] for k in ("correct", "shorter", "longer", "same length")] for role in ROLES])
        md += ["Index of the first wrong digit (0-based) and the number of answers:", ""]
        for role in ROLES:
            pos = Counter(first_wrong(r["gold"], r["pred"]) for r in rows
                          if r["id"] in long_ids and r["role"] == role and r["pred"] != r["gold"])
            md += [f"- {role}: " + (", ".join(f"{i}: {n}" for i, n in sorted(pos.items())) or "no wrong answer")]
        md += [""]

    text = "\n".join(md) + "\n"
    path = Path(args.out) if args.out else Path(args.results) / "confirmatory_blama.md"
    path.write_text(text)
    print(text)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

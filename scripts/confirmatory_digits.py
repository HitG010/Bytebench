"""Preregistered tests of the string probe, as in docs/preregistration_digits.md.

    python scripts/confirmatory_digits.py --results results/strings_main
    python scripts/confirmatory_digits.py --results results/strings_smoke --smoke --out /tmp/c.md   # design check

Primary family (Holm over six tests, alpha = 0.05; paired bootstrap, 10,000 resamples, strict EM, copy mode,
clean shots), on the long plain digit strings (14, 18 and 22 digits; 180 items):

  H1, H2  final - parent < 0 in the Bolmo-7B and the Bolmo-1B set;
  H3, H4  separators help: (final - parent, grouped) - (final - parent, digits) > 0 in the Bolmo-7B and the
          Bolmo-1B set, over the pairs with the same digits;
  H5, H6  set contrast: (final - parent) in the Bolmo-7B and the Bolmo-1B set minus (final - parent) in the
          Bwen-8B set < 0, over the same items.

H7 (not in the family): equivalence in the Bwen-8B set; the 95% interval of final - parent on the long plain
digit strings is inside [-0.05, +0.05].

Secondary (no predictions): exact match per set, model, format and length; final - parent per cell; Stage 1;
letter strings; the kinds of wrong answers. Writes confirmatory_digits.md in --results (or to --out).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from bytebench.analysis import load
from bytebench.data.strings import FORMATS, LENGTHS, TASK
from bytebench.specs import load_specs
from bytebench.stats import Estimate, holm, paired_bootstrap

METRIC = "em_strict"
ALPHA = 0.05
MARGIN = 0.05  # H7: equivalence margin
LONG = (14, 18, 22)
SMOKE_ITEMS = 150  # tp-00000..tp-00149
SETS = {"bolmo1b": ("1B", "float32", 1), "bolmo7b": ("7B", "float16", 2), "bwen8b": ("8B", "float16", 2)}
ROLES = ["parent", "stage1", "final"]
MAIN_PER_MODEL = 900
# (name, kind, triplet, predicted sign)
HYPOTHESES = [
    ("H1", "deficit", "bolmo7b", -1), ("H2", "deficit", "bolmo1b", -1),
    ("H3", "separators", "bolmo7b", +1), ("H4", "separators", "bolmo1b", +1),
    ("H5", "set contrast", "bolmo7b", -1), ("H6", "set contrast", "bolmo1b", -1),
]
TEXT = {
    "deficit": "final − parent, long plain digits",
    "separators": "(final − parent, grouped) − (final − parent, digits), long pairs",
    "set contrast": "(final − parent) − (final − parent in the Bwen-8B set), long plain digits",
}


def _p(p: float) -> str:
    return "<0.0001" if p == 0 else f"{p:.3g}"


def _fmt(e: Estimate) -> str:
    return f"{e.value:+.3f} [{e.lo:+.3f}, {e.hi:+.3f}]"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
        ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def is_smoke(item_id: str) -> bool:
    return int(item_id.split("-")[1]) < SMOKE_ITEMS


def tables(rows: list[dict]) -> tuple[dict, dict]:
    """em[(triplet, role)][id] and item[id] = (format, length, pair)."""
    em: dict[tuple[str, str], dict[str, float]] = {}
    item: dict[str, tuple[str, int, str]] = {}
    for r in rows:
        em.setdefault((r["triplet"], r["role"]), {})[r["id"]] = float(r[METRIC])
        item[r["id"]] = (r["format"], int(r["length"]), r["pair"])
    return em, item


def with_meta(rows: list[dict], data: Path) -> list[dict]:
    """Add format, length and pair from the clean data (the records hold only the id)."""
    from bytebench.schema import read_jsonl

    meta = {d["id"]: d["meta"] for d in read_jsonl(data)}
    for r in rows:
        m = meta[r["id"]]
        r.update(format=m["format"], length=m["length"], pair=m["pair"])
    return rows


def gap(em: dict, triplet: str, ids: list[str]) -> np.ndarray:
    """Per item: final - parent exact match."""
    return np.array([em[(triplet, "final")][i] - em[(triplet, "parent")][i] for i in ids])


def cell_ids(item: dict, fmt: str, lengths) -> list[str]:
    return sorted(i for i, (f, n, _) in item.items() if f == fmt and n in lengths)


def hypothesis_values(em: dict, item: dict, kind: str, triplet: str) -> np.ndarray:
    """Per-item (or per-pair) values of one primary test."""
    ids = cell_ids(item, "digits", LONG)
    if kind == "deficit":
        return gap(em, triplet, ids)
    if kind == "set contrast":
        return gap(em, triplet, ids) - gap(em, "bwen8b", ids)
    if kind == "separators":
        by_pair = {item[i][2]: i for i in cell_ids(item, "grouped", LONG)}
        grouped = [by_pair[item[i][2]] for i in ids]
        return gap(em, triplet, grouped) - gap(em, triplet, ids)
    raise ValueError(kind)


def primary(em: dict, item: dict) -> list[dict]:
    """The six tests with Holm-adjusted p-values and verdicts. A test whose set has no records is left out."""
    out = []
    for name, kind, triplet, sign in HYPOTHESES:
        need = [triplet] + (["bwen8b"] if kind == "set contrast" else [])
        if any((t, role) not in em for t in need for role in ("parent", "final")):
            continue
        e = paired_bootstrap(hypothesis_values(em, item, kind, triplet))
        out.append({"name": name, "kind": kind, "triplet": triplet, "sign": sign, "est": e})
    for h, p in zip(out, holm([h["est"].p for h in out])):
        h["holm"] = p
        ok = p < ALPHA and np.sign(h["est"].value) == h["sign"]
        h["verdict"] = "supported" if ok else ("opposite" if p < ALPHA else "not supported")
    return out


def equivalence(em: dict, item: dict, triplet: str = "bwen8b") -> tuple[Estimate, bool] | None:
    if any((triplet, role) not in em for role in ("parent", "final")):
        return None
    e = paired_bootstrap(gap(em, triplet, cell_ids(item, "digits", LONG)))
    return e, bool(e.lo >= -MARGIN and e.hi <= MARGIN)


def answer_kind(gold: str, pred: str) -> str:
    if pred == gold:
        return "correct"
    if len(pred) < len(gold):
        return "shorter"
    if len(pred) > len(gold):
        return "longer"
    return "same length"


def check_design(rows: list[dict], smoke: bool) -> list[str]:
    problems = []
    pinned = {s.name: s.revision for s in load_specs(triplets=list(SETS))}
    for (triplet, model), n in sorted(Counter((r["triplet"], r["model"]) for r in rows).items()):
        _, dtype, gpus = SETS[triplet]
        sub = [r for r in rows if r["model"] == model]
        if not smoke and n != MAIN_PER_MODEL:
            problems.append(f"{model}: {n} records, expected {MAIN_PER_MODEL}")
        if any(pinned.get(model) != r.get("revision") for r in sub):
            problems.append(f"{model}: revision is not the pinned one")
        if not smoke and ({r.get("dtype") for r in sub} != {dtype} or {r.get("n_gpus") for r in sub} != {gpus}):
            problems.append(f"{model}: dtype or number of GPUs is not {dtype} on {gpus}")
    if any(r["mode"] != "copy" or r.get("shots", "clean") != "clean" or r["perturbation"] != "clean" for r in rows):
        problems.append("records outside copy mode with clean shots and no noise")
    if any(r["task"] != TASK for r in rows):
        problems.append("records of another task")
    if not smoke and any(is_smoke(r["id"]) for r in rows):
        problems.append("smoke items in the main records")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/strings_main")
    ap.add_argument("--data", default="data/processed/tp_strings.jsonl")
    ap.add_argument("--smoke", action="store_true", help="design check on other items; no verdicts are valid")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = with_meta(load(Path(args.results) / TASK), Path(args.data))
    problems = check_design(rows, args.smoke)
    em, item = tables(rows)
    triplets = [t for t in SETS if (t, "parent") in em]

    md = ["# String probe: preregistered tests" + (" (SMOKE ITEMS: not a result)" if args.smoke else ""), "",
          f"Records: {len(rows)}; sets: {', '.join(SETS[t][0] for t in triplets)}. "
          + ("Design check: no problems." if not problems else "**Design problems:** " + "; ".join(problems)), ""]

    md += ["## 1. Primary tests (Holm over the family)", ""]
    md += table(["Test", "Set", "Contrast", "Predicted", "Estimate [95% CI]", "n", "p", "Holm p", "Verdict"],
                [[h["name"], SETS[h["triplet"]][0], TEXT[h["kind"]], "< 0" if h["sign"] < 0 else "> 0", _fmt(h["est"]),
                  h["est"].n, _p(h["est"].p), _p(h["holm"]), h["verdict"]] for h in primary(em, item)])
    eq = equivalence(em, item)
    if eq:
        md += [f"H7 (Bwen-8B, final − parent, long plain digits): {_fmt(eq[0])} (n={eq[0].n}); inside "
               f"[−{MARGIN}, +{MARGIN}]: **{'yes, supported' if eq[1] else 'no, not supported'}**.", ""]

    md += ["## 2. Exact match per cell (secondary)", ""]
    lines = []
    for t in triplets:
        for fmt in FORMATS:
            for n in LENGTHS:
                ids = cell_ids(item, fmt, (n,))
                if not ids:
                    continue
                acc = [f"{np.mean([em[(t, role)][i] for i in ids]):.3f}" if (t, role) in em else "–" for role in ROLES]
                lines.append([SETS[t][0], fmt, n, len(ids)] + acc + [_fmt(paired_bootstrap(gap(em, t, ids)))])
    md += table(["Set", "Format", "Length", "n", "Parent", "Stage 1", "Final", "Final − parent [95% CI]"], lines)

    md += ["## 3. Final − parent by format, long and short strings (secondary)", ""]
    lines = []
    for t in triplets:
        for fmt in FORMATS:
            for label, lengths in (("6, 10", (6, 10)), ("14–22", LONG)):
                ids = cell_ids(item, fmt, lengths)
                if len(ids) >= 2:
                    lines.append([SETS[t][0], fmt, label, len(ids), _fmt(paired_bootstrap(gap(em, t, ids)))])
    md += table(["Set", "Format", "Lengths", "n", "Final − parent [95% CI]"], lines)

    md += ["## 4. Wrong answers on the long plain digit strings (secondary)", ""]
    long_ids = set(cell_ids(item, "digits", LONG))
    kinds = Counter((r["triplet"], r["role"], answer_kind(r["gold"], r["pred"])) for r in rows if r["id"] in long_ids)
    md += table(["Set", "Model", "Correct", "Shorter", "Longer", "Same length"],
                [[SETS[t][0], role] + [kinds[(t, role, k)] for k in ("correct", "shorter", "longer", "same length")]
                 for t in triplets for role in ROLES if (t, role) in em])

    text = "\n".join(md) + "\n"
    path = Path(args.out) if args.out else Path(args.results) / "confirmatory_digits.md"
    path.write_text(text)
    print(text)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

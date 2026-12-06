"""Preregistered tests of the patch-vector swap on digit strings, as in docs/preregistration_patch_swap.md.

    python scripts/confirmatory_patch_swap.py --results results/patch_swap
    python scripts/confirmatory_patch_swap.py --results results/patch_swap_smoke --smoke --out /tmp/s.md

Primary family (Holm over three tests): P1-P3, EM(swap_in) - EM(own) > 0 for Bolmo-7B-Stage1, Bolmo-1B-Stage1 and
Blama-8B-Stage1 on the 300 plain digit strings. E1-E3 (one equivalence test per model): EM(swap_io) - EM(own) of the
final models Bolmo-7B, Bolmo-1B and Blama-8B has a 95% interval inside [-0.05, +0.05]. Paired bootstrap over items,
10,000 resamples, seed 0, strict EM.

Without predictions: swap_io - swap_in and swap_out - own, all contrasts by length and on the long strings, the gap
closure of the Stage-1 models (parent: its probe records), the position of the first wrong digit and the kinds of
wrong answers. Checks: the records, the swap counters, and the agreement of the own records with the probe runs.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from bytebench.analysis import load
from bytebench.data.strings import TASK
from bytebench.digits import first_error
from bytebench.schema import read_jsonl
from bytebench.specs import load_specs
from bytebench.stats import Estimate, holm, paired_bootstrap
from bytebench.swap import SWAP_CONDITIONS

METRIC = "em_strict"
ALPHA = 0.05
MARGIN = 0.05
LENGTHS, LONG = (6, 10, 14, 18, 22), (14, 18, 22)
ALL = LENGTHS
SMOKE_ITEMS = 150
SETS = {"bolmo7b": ("Bolmo-7B", "float16", 2), "bolmo1b": ("Bolmo-1B", "float32", 1),
        "blama8b": ("Blama-8B", "float16", 2)}
PROBE = {"bolmo1b": "results/strings_main", "bolmo7b": "results/strings_main", "blama8b": "results/strings_blama"}
CONDITIONS = list(SWAP_CONDITIONS)
ROLES = ("stage1", "final")
MAIN_PER_RUN = 300


def _p(p: float) -> str:
    return "<0.0001" if p == 0 else f"{p:.3g}"


def _fmt(e: Estimate) -> str:
    return f"{e.value:+.3f} [{e.lo:+.3f}, {e.hi:+.3f}]"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
        ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def name(triplet: str, role: str) -> str:
    return SETS[triplet][0] + ("-Stage1" if role == "stage1" else "" if role == "final" else " parent")


def is_smoke(item_id: str) -> bool:
    return int(item_id.split("-")[1]) < SMOKE_ITEMS


def load_all(results: Path, data: Path) -> list[dict]:
    meta = {d["id"]: d["meta"] for d in read_jsonl(data)}
    rows = []
    for cond in CONDITIONS:
        folder = results / cond / TASK
        if folder.exists():
            for r in load(folder):
                r.update(condition=cond, length=int(meta[r["id"]]["length"]), format=meta[r["id"]]["format"])
                rows.append(r)
    return rows


def counter_problem(r: dict) -> str | None:
    """The swap counters of one record do not fit its condition."""
    cond = r["condition"]
    if r.get("swap") != cond:
        return "condition field"
    if not r.get("patches_in"):
        return "no prompt patches"
    swapped_in, swapped_out = r.get("swapped_in", 0), r.get("swapped_out", 0)
    if cond == "own" and (swapped_in or swapped_out):
        return "swaps in own"
    if cond == "swap_in" and (not swapped_in or swapped_out):
        return "swap_in counters"
    if cond == "swap_out" and swapped_in:
        return "swap_out counters"
    if cond == "swap_io" and not swapped_in:
        return "swap_io counters"
    return None


def check_design(rows: list[dict], smoke: bool) -> list[str]:
    problems = []
    pinned = {s.name: s.revision for s in load_specs(triplets=list(SETS))}
    for (triplet, model, cond), n in sorted(Counter((r["triplet"], r["model"], r["condition"]) for r in rows).items()):
        _, dtype, gpus = SETS[triplet]
        sub = [r for r in rows if r["model"] == model and r["condition"] == cond]
        if not smoke and n != MAIN_PER_RUN:
            problems.append(f"{model}/{cond}: {n} records, expected {MAIN_PER_RUN}")
        if any(pinned.get(model) != r.get("revision") for r in sub):
            problems.append(f"{model}: revision is not the pinned one")
        if not smoke and ({r.get("dtype") for r in sub} != {dtype} or {r.get("n_gpus") for r in sub} != {gpus}):
            problems.append(f"{model}/{cond}: dtype or number of GPUs is not {dtype} on {gpus}")
        bad = Counter(p for p in map(counter_problem, sub) if p)
        if bad:
            problems.append(f"{model}/{cond}: {dict(bad)}")
    if any(r["role"] not in ROLES for r in rows):
        problems.append("records of a model that is not a byte model")
    if any(r["mode"] != "copy" or r.get("shots", "clean") != "clean" or r["perturbation"] != "clean" for r in rows):
        problems.append("records outside copy mode with clean shots and no noise")
    if any(r["task"] != TASK or r["format"] != "digits" for r in rows):
        problems.append("records of another task or format")
    if not smoke and any(is_smoke(r["id"]) for r in rows):
        problems.append("smoke items in the main records")
    if smoke and any(not is_smoke(r["id"]) for r in rows):
        problems.append("main items in the smoke records")
    return problems


def index(rows: list[dict]) -> dict:
    rec: dict = {}
    for r in rows:
        rec.setdefault((r["triplet"], r["role"], r["condition"]), {})[r["id"]] = r
    return rec


def ids_of(rec: dict, key: tuple, lengths) -> list[str]:
    return sorted(i for i, r in rec.get(key, {}).items() if r["length"] in lengths)


def em(rec: dict, key: tuple, ids: list[str]) -> np.ndarray:
    return np.array([float(rec[key][i][METRIC]) for i in ids])


def contrast(rec: dict, triplet: str, role: str, a: str, b: str, lengths=ALL) -> Estimate | None:
    ka, kb = (triplet, role, a), (triplet, role, b)
    if ka not in rec or kb not in rec:
        return None
    ids = sorted(set(ids_of(rec, ka, lengths)) & set(ids_of(rec, kb, lengths)))
    return paired_bootstrap(em(rec, ka, ids) - em(rec, kb, ids)) if ids else None


def primary(rec: dict) -> list[dict]:
    out = []
    for test, triplet in zip(("P1", "P2", "P3"), SETS):
        e = contrast(rec, triplet, "stage1", "swap_in", "own")
        if e is not None:
            out.append({"name": test, "triplet": triplet, "est": e})
    for h, p in zip(out, holm([h["est"].p for h in out])):
        h["holm"] = p
        h["verdict"] = "supported" if p < ALPHA and h["est"].value > 0 else ("opposite" if p < ALPHA else "not supported")
    return out


def equivalence(rec: dict) -> list[dict]:
    out = []
    for test, triplet in zip(("E1", "E2", "E3"), SETS):
        e = contrast(rec, triplet, "final", "swap_io", "own")
        if e is not None:
            ok = e.lo >= -MARGIN and e.hi <= MARGIN
            out.append({"name": test, "triplet": triplet, "est": e, "verdict": "supported" if ok else "not supported"})
    return out


def parent_em(triplet: str, ids: list[str], probe_root: Path) -> np.ndarray | None:
    path = probe_root / TASK / f"{triplet}-parent.jsonl"
    if not path.exists():
        return None
    got = {r["id"]: float(r[METRIC]) for r in read_jsonl(path)}
    return np.array([got[i] for i in ids]) if all(i in got for i in ids) else None


def closure(rec: dict, triplet: str, probe_root: Path, n_resamples: int = 10_000, seed: int = 0):
    """(EM(swap_in) - EM(own)) / (EM(parent) - EM(own)) for the Stage-1 model, with a percentile interval."""
    ka, kb = (triplet, "stage1", "swap_in"), (triplet, "stage1", "own")
    if ka not in rec or kb not in rec:
        return None
    ids = sorted(set(ids_of(rec, ka, ALL)) & set(ids_of(rec, kb, ALL)))
    par = parent_em(triplet, ids, probe_root)
    if par is None:
        return None
    num, den = em(rec, ka, ids) - em(rec, kb, ids), par - em(rec, kb, ids)
    if den.sum() == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n_resamples, len(ids)))
    nums, dens = num[idx].sum(axis=1), den[idx].sum(axis=1)
    lo, hi = np.quantile(nums[dens != 0] / dens[dens != 0], [0.025, 0.975])
    return float(num.sum() / den.sum()), float(lo), float(hi)


def answer_kind(gold: str, pred: str) -> str:
    if pred == gold:
        return "correct"
    return "shorter" if len(pred) < len(gold) else "longer" if len(pred) > len(gold) else "same length"


def probe_agreement(rec: dict, triplet: str, role: str, probe_root: Path) -> str:
    path = probe_root / TASK / f"{triplet}-{role}.jsonl"
    key = (triplet, role, "own")
    if key not in rec or not path.exists():
        return "–"
    probe = {r["id"]: r["pred"] for r in read_jsonl(path)}
    ids = [i for i in rec[key] if i in probe]
    return f"{sum(rec[key][i]['pred'] == probe[i] for i in ids)} of {len(ids)}" if ids else "–"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/patch_swap")
    ap.add_argument("--data", default="data/processed/tp_strings.jsonl")
    ap.add_argument("--smoke", action="store_true", help="design check on the smoke items; no verdicts are valid")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = load_all(Path(args.results), Path(args.data))
    if not rows:
        raise SystemExit(f"no records in {args.results}")
    problems = check_design(rows, args.smoke)
    rec = index(rows)
    triplets = [t for t in SETS if any(k[0] == t for k in rec)]
    items = "smoke items" if args.smoke else "300 plain digit strings"

    md = ["# Patch-vector swap on digit strings: preregistered tests" + (" (SMOKE ITEMS: not a result)" if args.smoke else ""),
          "", f"Records: {len(rows)}; sets: {', '.join(SETS[t][0] for t in triplets)}. "
          + ("Design check: no problems." if not problems else "**Design problems:** " + "; ".join(problems)), ""]

    md += [f"## Primary family: Stage-1 models, EM(swap_in) − EM(own), {items} (Holm over the family)", ""]
    md += table(["Test", "Model", "Predicted", "Estimate [95% CI]", "n", "p", "Holm p", "Verdict"],
                [[h["name"], name(h["triplet"], "stage1"), "> 0", _fmt(h["est"]), h["est"].n, _p(h["est"].p),
                  _p(h["holm"]), h["verdict"]] for h in primary(rec)])
    md += [f"## Final models: EM(swap_io) − EM(own), {items} (equivalence, margin {MARGIN})", ""]
    md += table(["Test", "Model", "Estimate [95% CI]", "n", "Verdict"],
                [[h["name"], name(h["triplet"], "final"), _fmt(h["est"]), h["est"].n, h["verdict"]]
                 for h in equivalence(rec)])

    md += ["## Other contrasts (no prediction)", ""]
    lines = []
    for t in triplets:
        for role in ROLES:
            row = [name(t, role)]
            for a, b, lengths in (("swap_in", "own", ALL), ("swap_out", "own", ALL), ("swap_io", "own", ALL),
                                  ("swap_io", "swap_in", ALL), ("swap_in", "own", LONG), ("swap_io", "own", LONG)):
                e = contrast(rec, t, role, a, b, lengths)
                row.append(_fmt(e) if e else "–")
            lines.append(row)
    md += table(["Model", "in − own", "out − own", "io − own", "io − in", "in − own (long)", "io − own (long)"], lines)
    lines = []
    for t in triplets:
        c = closure(rec, t, Path(PROBE[t]))
        lines.append([name(t, "stage1"), f"{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]" if c else "–"])
    md += ["Gap closure of the Stage-1 models (parent: probe records):", ""]
    md += table(["Model", "Gap closure [95% CI]"], lines)

    md += ["## Exact match by model, condition and length", ""]
    lines = []
    for t in triplets:
        for role in ROLES:
            for cond in CONDITIONS:
                key = (t, role, cond)
                if key not in rec:
                    continue
                cells = [f"{em(rec, key, ids).mean():.3f}" if (ids := ids_of(rec, key, (n,))) else "–" for n in LENGTHS]
                ids = ids_of(rec, key, ALL)
                lines.append([name(t, role), cond] + cells + [f"{int(em(rec, key, ids).sum())} of {len(ids)}"])
    md += table(["Model", "Condition", "6", "10", "14", "18", "22", "Correct"], lines)

    md += ["## First wrong digit and kinds of wrong answers (long strings)", ""]
    lines = []
    for t in triplets:
        for role in ROLES:
            for cond in CONDITIONS:
                key = (t, role, cond)
                if key not in rec:
                    continue
                long_rows = [rec[key][i] for i in ids_of(rec, key, LONG)]
                pos = [k for r in long_rows if (k := first_error(r["gold"], r["pred"])) is not None]
                kinds = Counter(answer_kind(r["gold"], r["pred"]) for r in long_rows)
                top = Counter(pos).most_common(2)
                lines.append([name(t, role), cond, len(pos), ", ".join(f"{k} ({n})" for k, n in top) or "–",
                              kinds["shorter"], kinds["longer"], kinds["same length"]])
    md += table(["Model", "Condition", "Wrong", "Most frequent first wrong index", "Shorter", "Longer", "Same length"],
                lines)

    md += ["## Checks", ""]
    lines = []
    for t in triplets:
        for role in ROLES:
            for cond in CONDITIONS:
                key = (t, role, cond)
                if key not in rec:
                    continue
                rs = list(rec[key].values())
                lines.append([name(t, role), cond, len(rs), sum(r["swapped_in"] for r in rs), sum(r["patches_in"] for r in rs),
                              sum(r["swapped_out"] for r in rs), sum(r["patches_out"] for r in rs),
                              probe_agreement(rec, t, role, Path(PROBE[t])) if cond == "own" else "–"])
    md += table(["Model", "Condition", "Records", "Swapped in", "Prompt patches", "Swapped out", "Output patches",
                 "Own answers equal to the probe run"], lines)

    text = "\n".join(md) + "\n"
    path = Path(args.out) if args.out else Path(args.results) / "confirmatory_patch_swap.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(text)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

"""Preregistered tests of the forced patch boundaries on digit strings, as in docs/preregistration_force_digits.md.

    python scripts/confirmatory_force_digits.py --results results/force_digits
    python scripts/confirmatory_force_digits.py --results results/force_digits_smoke --smoke --out /tmp/f.md

Primary family (Holm over three tests): P1-P3, EM(digit1) - EM(own) > 0 for Bolmo-7B, Bolmo-1B and Blama-8B on the
180 long plain digit strings (14, 18 and 22 digits). Secondary family (Holm over three): S1-S3, the same for the
Stage-1 models. L1-L3 (not corrected): under ``shift``, the share of wrong answers whose first wrong digit has
index mod 3 = 1 is above 0.5 (lower end of the 95% interval), for each final model with at least 20 wrong answers.
Paired bootstrap over items, 10,000 resamples, seed 0, strict EM.

Without predictions: digit1_in and digit1_out against own, the gap closure, EM by condition and length, short
strings, the position of the first wrong digit and the kinds of wrong answers. Checks: the records, the forced
flags, and the agreement of the own records of the final models with the probe runs (--probe).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from bytebench.analysis import load
from bytebench.data.strings import TASK
from bytebench.digits import DIGIT_CONDITIONS, first_error, is_digit, output_rule, run_flags
from bytebench.specs import load_specs
from bytebench.stats import Estimate, holm, paired_bootstrap

METRIC = "em_strict"
ALPHA = 0.05
LONG, SHORT = (14, 18, 22), (6, 10)
SMOKE_ITEMS = 150
MIN_WRONG = 20  # L1-L3
SETS = {"bolmo7b": ("7B", "float16", 2), "bolmo1b": ("1B", "float32", 1), "blama8b": ("Blama-8B", "float16", 2)}
CONDITIONS = {"parent": ("own",), "stage1": ("own", "digit1"), "final": DIGIT_CONDITIONS}
MAIN_PER_RUN = 300
NAMES = {"bolmo7b": "Bolmo-7B", "bolmo1b": "Bolmo-1B", "blama8b": "Blama-8B"}
PROBE_DIRS = {"bolmo1b": "results/strings_main", "bolmo7b": "results/strings_main", "blama8b": "results/strings_blama"}


def _p(p: float) -> str:
    return "<0.0001" if p == 0 else f"{p:.3g}"


def _fmt(e: Estimate) -> str:
    return f"{e.value:+.3f} [{e.lo:+.3f}, {e.hi:+.3f}]"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
        ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def is_smoke(item_id: str) -> bool:
    return int(item_id.split("-")[1]) < SMOKE_ITEMS


def load_all(results: Path, data: Path) -> list[dict]:
    """All records, with the condition (parents: own) and the length of each item."""
    from bytebench.schema import read_jsonl

    meta = {d["id"]: d["meta"] for d in read_jsonl(data)}
    rows = []
    for cond in DIGIT_CONDITIONS:
        folder = results / cond / TASK
        if not folder.exists():
            continue
        for r in load(folder):
            r["condition"] = cond
            r["length"] = int(meta[r["id"]]["length"])
            r["format"] = meta[r["id"]]["format"]
            rows.append(r)
    return rows


def expected_span_flags(gold: str, cond: str) -> list[bool | None]:
    scheme = {"digit1": "digit1", "digit1_in": "digit1", "shift": "shift"}.get(cond)
    return run_flags(gold, scheme) if scheme else [None] * len(gold.encode("utf-8"))


def flag_problems(r: dict) -> str | None:
    """The forced flags of one record do not follow its condition."""
    cond = r["condition"]
    if r["kind"] != "byte":
        return None
    if r.get("boundaries") != cond:
        return "condition field"
    want = expected_span_flags(r["gold"], cond)
    have = r.get("span_patch_ends") or []
    if len(have) != len(want) or any(w is not None and w != h for w, h in zip(want, have)):
        return "prompt flags"
    rule = output_rule(cond)
    if rule is not None:
        raw = r["raw"].encode("utf-8")
        flags = r.get("out_patch_ends") or []
        for i, b in enumerate(raw[: len(flags)]):
            if is_digit(b) and flags[i] != rule(raw[:i], b):
                return "output flags"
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
        bad = Counter(p for p in map(flag_problems, sub) if p)
        if bad:
            problems.append(f"{model}/{cond}: forced flags wrong in {dict(bad)}")
    for triplet, role, cond in {(r["triplet"], r["role"], r["condition"]) for r in rows}:
        if cond not in CONDITIONS[role]:
            problems.append(f"{triplet}-{role}: unexpected condition {cond}")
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
    """rec[(triplet, role, condition)][id] = record."""
    rec: dict = {}
    for r in rows:
        rec.setdefault((r["triplet"], r["role"], r["condition"]), {})[r["id"]] = r
    return rec


def ids_of(rec: dict, key: tuple, lengths) -> list[str]:
    return sorted(i for i, r in rec.get(key, {}).items() if r["length"] in lengths)


def em(rec: dict, key: tuple, ids: list[str]) -> np.ndarray:
    return np.array([float(rec[key][i][METRIC]) for i in ids])


def contrast(rec: dict, triplet: str, role: str, cond: str, lengths=LONG) -> Estimate | None:
    a, b = (triplet, role, cond), (triplet, role, "own")
    if a not in rec or b not in rec:
        return None
    ids = sorted(set(ids_of(rec, a, lengths)) & set(ids_of(rec, b, lengths)))
    return paired_bootstrap(em(rec, a, ids) - em(rec, b, ids)) if ids else None


def family(rec: dict, role: str, names: list[str]) -> list[dict]:
    out = []
    for name, triplet in zip(names, SETS):
        e = contrast(rec, triplet, role, "digit1")
        if e is not None:
            out.append({"name": name, "triplet": triplet, "est": e})
    for h, p in zip(out, holm([h["est"].p for h in out])):
        h["holm"] = p
        h["verdict"] = "supported" if p < ALPHA and h["est"].value > 0 else ("opposite" if p < ALPHA else "not supported")
    return out


def closure(rec: dict, triplet: str, n_resamples: int = 10_000, seed: int = 0) -> tuple[float, float, float] | None:
    """(EM(digit1) - EM(own)) / (EM(parent) - EM(own)) on the long strings, with a percentile bootstrap interval."""
    keys = [(triplet, "final", "digit1"), (triplet, "final", "own"), (triplet, "parent", "own")]
    if any(k not in rec for k in keys):
        return None
    ids = sorted(set.intersection(*(set(ids_of(rec, k, LONG)) for k in keys)))
    d1, own, par = (em(rec, k, ids) for k in keys)
    num, den = d1 - own, par - own
    if den.sum() == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n_resamples, len(ids)))
    nums, dens = num[idx].sum(axis=1), den[idx].sum(axis=1)
    ratios = nums[dens != 0] / dens[dens != 0]
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    return float(num.sum() / den.sum()), float(lo), float(hi)


def first_errors(rec: dict, key: tuple) -> list[int]:
    out = []
    for i in ids_of(rec, key, LONG):
        r = rec[key][i]
        k = first_error(r["gold"], r["pred"])
        if k is not None:
            out.append(k)
    return out


def share_test(positions: list[int], residue: int, n_resamples: int = 10_000, seed: int = 0) -> Estimate:
    hits = np.array([float(k % 3 == residue) for k in positions])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(hits), size=(n_resamples, len(hits)))
    lo, hi = np.quantile(hits[idx].mean(axis=1), [0.025, 0.975])
    return Estimate(float(hits.mean()), float(lo), float(hi), len(hits))


def answer_kind(gold: str, pred: str) -> str:
    if pred == gold:
        return "correct"
    return "shorter" if len(pred) < len(gold) else "longer" if len(pred) > len(gold) else "same length"


def probe_agreement(rec: dict, triplet: str, probe_root: Path) -> str:
    path = probe_root / TASK / f"{triplet}-final.jsonl"
    key = (triplet, "final", "own")
    if key not in rec or not path.exists():
        return "–"
    from bytebench.schema import read_jsonl

    probe = {r["id"]: r["pred"] for r in read_jsonl(path)}
    ids = [i for i in rec[key] if i in probe]
    same = sum(rec[key][i]["pred"] == probe[i] for i in ids)
    return f"{same} of {len(ids)}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/force_digits")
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

    md = ["# Forced patch boundaries on digit strings: preregistered tests"
          + (" (SMOKE ITEMS: not a result)" if args.smoke else ""), "",
          f"Records: {len(rows)}; sets: {', '.join(NAMES[t] for t in triplets)}. "
          + ("Design check: no problems." if not problems else "**Design problems:** " + "; ".join(problems)), ""]

    for title, role, names in (("Primary family: final models", "final", ["P1", "P2", "P3"]),
                               ("Secondary family: Stage-1 models", "stage1", ["S1", "S2", "S3"])):
        md += [f"## {title} (EM(digit1) − EM(own), long strings, Holm over the family)", ""]
        md += table(["Test", "Model", "Predicted", "Estimate [95% CI]", "n", "p", "Holm p", "Verdict"],
                    [[h["name"], f"{NAMES[h['triplet']]}" + ("-Stage1" if role == "stage1" else ""), "> 0",
                      _fmt(h["est"]), h["est"].n, _p(h["est"].p), _p(h["holm"]), h["verdict"]]
                     for h in family(rec, role, names)])

    md += ["## First wrong digit under shift (L1–L3; share at index mod 3 = 1, predicted > 0.5)", ""]
    lines = []
    for name, t in zip(["L1", "L2", "L3"], SETS):
        key = (t, "final", "shift")
        if key not in rec:
            continue
        pos = first_errors(rec, key)
        if len(pos) < MIN_WRONG:
            lines.append([name, NAMES[t], len(pos), "–", "no test (fewer than 20 wrong answers)"])
            continue
        e = share_test(pos, 1)
        lines.append([name, NAMES[t], len(pos), f"{e.value:.3f} [{e.lo:.3f}, {e.hi:.3f}]",
                      "supported" if e.lo > 0.5 else "not supported"])
    md += table(["Test", "Model", "Wrong answers", "Share [95% CI]", "Verdict"], lines)

    md += ["## Input and output (Q3, no prediction), shift, and gap closure (long strings)", ""]
    lines = []
    for t in triplets:
        row = [NAMES[t]]
        for cond in ("digit1_in", "digit1_out", "shift"):
            e = contrast(rec, t, "final", cond)
            row.append(_fmt(e) if e else "–")
        c = closure(rec, t)
        row.append(f"{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]" if c else "–")
        lines.append(row)
    md += table(["Model", "digit1_in − own", "digit1_out − own", "shift − own", "Gap closure [95% CI]"], lines)

    md += ["## Exact match by model, condition and length", ""]
    lines = []
    for (t, role, cond) in sorted(rec, key=lambda k: (list(SETS).index(k[0]), ["parent", "stage1", "final"].index(k[1]),
                                                   list(DIGIT_CONDITIONS).index(k[2]))):
        cells = []
        for n in (6, 10, 14, 18, 22):
            ids = ids_of(rec, (t, role, cond), (n,))
            cells.append(f"{em(rec, (t, role, cond), ids).mean():.3f}" if ids else "–")
        ids = ids_of(rec, (t, role, cond), LONG)
        cells.append(f"{int(em(rec, (t, role, cond), ids).sum())} of {len(ids)}" if ids else "–")
        lines.append([NAMES[t], role, cond] + cells)
    md += table(["Set", "Model", "Condition", "6", "10", "14", "18", "22", "Long correct"], lines)

    md += ["## Short strings: EM(digit1) − EM(own) (no prediction)", ""]
    md += table(["Set", "Model", "Estimate [95% CI]"],
                [[NAMES[t], role, _fmt(e)] for t in triplets for role in ("stage1", "final")
                 if (e := contrast(rec, t, role, "digit1", SHORT)) is not None])

    md += ["## First wrong digit and kinds of wrong answers (long strings)", ""]
    lines = []
    for key in sorted(rec):
        t, role, cond = key
        if role == "parent":
            continue
        pos = first_errors(rec, key)
        kinds = Counter(answer_kind(r["gold"], r["pred"]) for i, r in rec[key].items() if r["length"] in LONG)
        top = Counter(pos).most_common(1)
        lines.append([NAMES[t], role, cond, len(pos),
                      f"{np.mean([k % 3 == 0 and k > 0 for k in pos]):.2f}" if pos else "–",
                      f"{np.mean([k % 3 == 1 for k in pos]):.2f}" if pos else "–",
                      f"{top[0][0]} ({top[0][1]})" if top else "–",
                      kinds["shorter"], kinds["longer"], kinds["same length"]])
    md += table(["Set", "Model", "Condition", "Wrong", "Share mod 3 = 0", "Share mod 3 = 1", "Most frequent index",
                 "Shorter", "Longer", "Same length"], lines)

    md += ["## Checks", ""]
    lines = []
    for t in triplets:
        for role in ("stage1", "final"):
            key = (t, role, "own")
            if key not in rec:
                continue
            own = list(rec[key].values())
            pattern = Counter(tuple(r["span_patch_ends"]) == tuple(run_flags(r["gold"], "digit1")) for r in own)
            three = Counter(tuple(r["span_patch_ends"]) == tuple(
                [(k % 3 == 2) or k == len(r["gold"]) - 1 for k in range(len(r["gold"]))]) for r in own)
            lines.append([NAMES[t], role, three[True], pattern[True], len(own),
                          probe_agreement(rec, t, Path(PROBE_DIRS[t])) if role == "final" else "–"])
    md += table(["Set", "Model", "Own test-string patches: three digits from the left", "one digit", "Records",
                 "Own answers equal to the probe run"], lines)

    text = "\n".join(md) + "\n"
    path = Path(args.out) if args.out else Path(args.results) / "confirmatory_force_digits.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(text)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

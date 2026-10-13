"""Primary (confirmatory) tests of the T1 main run, exactly as in docs/preregistration.md (tag prereg-t1).

    python scripts/confirmatory.py --results results/main_t1/results/main

Family A: final - parent DiD per noise type. Family B: Stage-1 - parent conditional retention.
Family C: final - Stage-1 conditional retention. Strict EM, copy mode, paired bootstrap
(10,000 resamples), Holm within each family at alpha = 0.05. Also checks that the records match
the frozen design (items, mode, pinned revisions). Writes confirmatory.md next to the results.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from bytebench.analysis import comparisons, load
from bytebench.specs import load_specs
from bytebench.stats import holm

ALPHA = 0.05
PREDICTED = {  # noise type -> predicted sign of the final - parent DiD (H1a, H1b); None = no prediction
    "antspeak": +1, "space_insert": +1, "random_case": +1, "punct_insert": +1, "zero_width": +1,
    "repeat": -1, "drop": None, "separator_swap": None, "homoglyph": None, "space_delete": None,
}
FAMILIES = {
    "A": ("parent", "final", "did", "did_p", "DiD (final - parent)"),
    "B": ("parent", "stage1", "ret_diff", "ret_p", "retention (Stage 1 - parent)"),
    "C": ("stage1", "final", "ret_diff", "ret_p", "retention (final - Stage 1)"),
}


def _fmt_p(p: float) -> str:
    return "<0.0001" if p == 0 else f"{p:.3g}"  # 10,000 bootstrap resamples


def check_design(rows: list[dict], cfg: dict, triplet: str) -> list[str]:
    problems = []
    pinned = {s.name: s.revision for s in load_specs(triplets=[triplet])}
    for r in rows:
        if pinned.get(r["model"]) != r.get("revision"):
            problems.append(f"{r['model']}: revision {r.get('revision')} is not the pinned one")
            break
    if any(r["mode"] != "copy" for r in rows):
        problems.append("records outside copy mode")
    ids = sorted({int(r["id"].split("-")[1]) for r in rows})
    if ids and (ids[0] < 100 or ids[-1] > 999):
        problems.append(f"item ids outside t1-00100..t1-00999: {ids[0]}..{ids[-1]}")
    primary = {(p["name"], float(p["rates"][0]), p.get("target", "answer")) for p in cfg["perturbations"]}
    extra = {(r["perturbation"], float(r["rate"]), r["target"]) for r in rows if r["perturbation"] != "clean"} - primary
    if extra:
        problems.append(f"non-primary perturbation cells: {sorted(extra)}")
    return problems


def verdict(family: str, noise: str, value: float | None, p_holm: float | None) -> str:
    if value is None or p_holm is None:
        return "not testable"
    if family == "A":
        sign = PREDICTED[noise]
        if sign is None:
            return "no prediction" + (" (significant)" if p_holm < ALPHA else "")
    else:
        sign = -1 if family == "B" else +1
    if p_holm < ALPHA and value * sign > 0:
        return "supported"
    if p_holm < ALPHA:
        return "OPPOSITE (significant)"
    return "not supported"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="folder that holds t1_identifiers/*.jsonl")
    ap.add_argument("--config", default="configs/t1_main.yaml")
    ap.add_argument("--triplet", default="bolmo1b")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    task_dir = Path(args.results) / "t1_identifiers"
    rows = [r for r in load(task_dir) if r["triplet"] == args.triplet]
    problems = check_design(rows, cfg, args.triplet)
    comp = [c for c in comparisons(rows, "em_strict") if c["mode"] == "copy"]

    lines = ["# T1 confirmatory tests", "", f"Records: {len(rows)} ({args.triplet}). Design check: "
             + ("OK" if not problems else "PROBLEMS: " + "; ".join(problems)), ""]
    for fam, (a, b, val, pkey, label) in FAMILIES.items():
        sel = sorted((c for c in comp if c["a"] == a and c["b"] == b), key=lambda c: c["perturbation"])
        testable = [c for c in sel if c[pkey] is not None]
        adj = dict(zip((id(c) for c in testable), holm([c[pkey] for c in testable])))
        lo, hi = ("did_lo", "did_hi") if val == "did" else ("ret_lo", "ret_hi")
        n_key = "n" if val == "did" else "ret_n"
        lines += [f"## Family {fam}: {label}", "",
                  "| Noise type | Rate | n | Estimate | 95% CI | p (Holm) | Verdict |", "|---|---|---|---|---|---|---|"]
        for c in sel:
            p_holm = adj.get(id(c))
            est = c[val]
            ci = f"[{c[lo]:+.3f}, {c[hi]:+.3f}]" if c[lo] is not None else "–"
            lines.append(
                f"| {c['perturbation']} | {c['rate']} | {c[n_key]} | {est:+.3f} | {ci} | "
                f"{_fmt_p(p_holm)} | {verdict(fam, c['perturbation'], est, p_holm)} |"
                if est is not None and p_holm is not None else
                f"| {c['perturbation']} | {c['rate']} | {c[n_key]} | – | – | – | not testable |"
            )
        lines.append("")
    text = "\n".join(lines)
    (task_dir / "confirmatory.md").write_text(text + "\n")
    print(text)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

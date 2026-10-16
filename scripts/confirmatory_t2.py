"""Primary (confirmatory) tests of the T2 main run, as in docs/preregistration_t2.md.

    python scripts/confirmatory_t2.py --results results/t2_main
    python scripts/confirmatory_t2.py --results results/t2_pilot3 --pilot   # design check on the pilot-3 data

Family A: final - parent DiD per noise type. Family B: Stage-1 - parent conditional retention.
Family C: final - Stage-1 conditional retention. Strict EM, copy mode, paired bootstrap
(10,000 resamples), Holm within each family at alpha = 0.05 (the same tests as scripts/confirmatory.py
for T1). Also checks that the records match the design. Writes confirmatory.md next to the results.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from bytebench.analysis import comparisons, load
from bytebench.specs import load_specs
from bytebench.stats import holm

TASK = "t2_devanagari"
ALPHA = 0.05
# Predicted sign per family and noise type; None = no direction predicted (two-sided test, reported).
PREDICTED = {
    "A": {"zero_width": +1, "joiner_insert": None, "vowel_split": None, "nukta_precompose": None,
          "nukta_decompose": None, "punct_insert": None},
    "B": {"zero_width": -1, "joiner_insert": -1, "vowel_split": -1, "nukta_precompose": -1,
          "nukta_decompose": None, "punct_insert": None},
    "C": {"zero_width": +1, "joiner_insert": +1, "vowel_split": +1, "nukta_precompose": None,
          "nukta_decompose": None, "punct_insert": None},
}
FAMILIES = {
    "A": ("parent", "final", "did", "did_p", "DiD (final - parent)"),
    "B": ("parent", "stage1", "ret_diff", "ret_p", "retention (Stage 1 - parent)"),
    "C": ("stage1", "final", "ret_diff", "ret_p", "retention (final - Stage 1)"),
}


def _fmt_p(p: float) -> str:
    return "<0.0001" if p == 0 else f"{p:.3g}"  # 10,000 bootstrap resamples


def check_design(rows: list[dict], cfg: dict, triplet: str, pilot: bool) -> list[str]:
    problems = []
    pinned = {s.name: s.revision for s in load_specs(triplets=[triplet])}
    if {r["model"] for r in rows} != set(pinned):
        problems.append(f"models {sorted({r['model'] for r in rows})}")
    if any(pinned.get(r["model"]) != r.get("revision") for r in rows):
        problems.append("a revision is not the pinned one")
    if any(r["mode"] != "copy" or r.get("shots", "clean") != "clean" for r in rows):
        problems.append("records outside copy mode with clean shots")
    ids = sorted({r["id"] for r in rows})
    if not pilot and (len(ids) != 900 or ids[0] != "t2-00100" or ids[-1] != "t2-00999"):
        problems.append(f"items {ids[0]}..{ids[-1]} ({len(ids)})")
    cells = {(p["name"], float(p["rates"][0]), p.get("target", "answer")) for p in cfg["perturbations"]}
    seen = {(r["perturbation"], float(r["rate"]), r["target"]) for r in rows if r["perturbation"] != "clean"}
    if seen != cells:
        problems.append(f"noise cells {sorted(seen)}")
    counts = {m: sum(r["model"] == m for r in rows) for m in pinned}
    if len(set(counts.values())) != 1:
        problems.append(f"records per model {counts}")
    return problems


def verdict(family: str, noise: str, value: float | None, p_holm: float | None) -> str:
    if value is None or p_holm is None:
        return "not testable"
    sign = PREDICTED[family].get(noise)
    if sign is None:
        return "no prediction" + (" (significant)" if p_holm < ALPHA else "")
    if p_holm < ALPHA and value * sign > 0:
        return "supported"
    if p_holm < ALPHA:
        return "OPPOSITE (significant)"
    return "not supported"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="folder that holds t2_devanagari/*.jsonl")
    ap.add_argument("--config", default="configs/t2_main.yaml")
    ap.add_argument("--triplet", default="bolmo1b")
    ap.add_argument("--pilot", action="store_true", help="pilot data: skip the item check; not a result")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    task_dir = Path(args.results) / TASK
    rows = [r for r in load(task_dir) if r["triplet"] == args.triplet]
    if args.pilot:  # the pilot also had joiner_insert@0.5
        keep = {(p["name"], float(p["rates"][0])) for p in cfg["perturbations"]}
        rows = [r for r in rows if r["perturbation"] == "clean" or (r["perturbation"], float(r["rate"])) in keep]
    problems = check_design(rows, cfg, args.triplet, args.pilot)
    comp = [c for c in comparisons(rows, "em_strict") if c["mode"] == "copy"]

    lines = ["# T2 confirmatory tests", ""]
    if args.pilot:
        lines += ["**Pilot data: design check only, not a result.**", ""]
    lines += [f"Records: {len(rows)} ({args.triplet}), items: {len({r['id'] for r in rows})}. Design check: "
              + ("OK" if not problems else "PROBLEMS: " + "; ".join(problems)), ""]
    for fam, (a, b, val, pkey, label) in FAMILIES.items():
        sel = sorted((c for c in comp if c["a"] == a and c["b"] == b), key=lambda c: c["perturbation"])
        testable = [c for c in sel if c[pkey] is not None]
        adj = dict(zip((id(c) for c in testable), holm([c[pkey] for c in testable])))
        lo, hi = ("did_lo", "did_hi") if val == "did" else ("ret_lo", "ret_hi")
        n_key = "n" if val == "did" else "ret_n"
        lines += [f"## Family {fam}: {label}", "",
                  "| Noise type | Rate | n | Estimate | 95% CI | p (Holm) | Prediction | Verdict |",
                  "|---|---|---|---|---|---|---|---|"]
        for c in sel:
            p_holm = adj.get(id(c))
            est = c[val]
            sign = {1: "> 0", -1: "< 0", None: "none"}[PREDICTED[fam].get(c["perturbation"])]
            if est is None or p_holm is None:
                lines.append(f"| {c['perturbation']} | {c['rate']} | {c[n_key]} | – | – | – | {sign} | not testable |")
                continue
            lines.append(f"| {c['perturbation']} | {c['rate']} | {c[n_key]} | {est:+.3f} | [{c[lo]:+.3f}, {c[hi]:+.3f}] | "
                         f"{_fmt_p(p_holm)} | {sign} | {verdict(fam, c['perturbation'], est, p_holm)} |")
        lines.append("")
    text = "\n".join(lines)
    (task_dir / "confirmatory.md").write_text(text + "\n")
    print(text)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

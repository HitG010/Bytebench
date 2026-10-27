"""Primary (confirmatory) tests of the Bwen-8B main runs, as in docs/preregistration_8b.md.

    python scripts/confirmatory_8b.py --task t1 --results results/main_8b
    python scripts/confirmatory_8b.py --task t2 --results results/main_8b
    python scripts/confirmatory_8b.py --task t2 --smoke --out /tmp/c.md \\
        --results results/smoke_8b/run1/part_b/float16 results/smoke_8b/run3/part_b/float16   # design check only

The same families as for the 1B set (scripts/confirmatory.py, scripts/confirmatory_t2.py), with the
8B predictions and NFC exact match (em_nfc) as the metric. Family A: final - parent DiD per noise
type. Family B: Stage-1 - parent conditional retention. Family C: final - Stage-1 conditional
retention. Copy mode, paired bootstrap (10,000 resamples), Holm within each family at alpha = 0.05.

The two T2 nukta noise types are not tested: after the NFC of the Qwen tokenizer, their prompts are
the same as the clean prompts. The script checks that each model gives its clean output on every
nukta draw. It also checks that the records match the design. Writes confirmatory_8b.md next to
the results (or to --out).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

from bytebench.analysis import comparisons, load
from bytebench.specs import load_specs
from bytebench.stats import holm

TRIPLET = "bwen8b"
METRIC = "em_nfc"
ALPHA = 0.05
TASKS = {  # task folder, frozen 1B config (same items and noise draws), records per model
    "t1": ("t1_identifiers", "configs/t1_main.yaml", 6665),
    "t2": ("t2_devanagari", "configs/t2_main.yaml", 3038),
}
INVISIBLE = {"nukta_precompose", "nukta_decompose"}  # T2: the same prompt as the clean item after NFC

# Predicted sign per task, family and noise type; None = no direction predicted (two-sided test, reported).
# Source: the 1B main runs (docs/main_t1.md, docs/main_t2.md): a sign is predicted where the 1B test
# was significant.
_T1_RET = ["antspeak", "drop", "homoglyph", "punct_insert", "random_case", "repeat", "separator_swap",
           "space_insert", "zero_width"]
PREDICTED = {
    "t1": {
        "A": {"antspeak": +1, "random_case": +1, "punct_insert": +1, "homoglyph": +1, "separator_swap": +1,
              "repeat": -1, "drop": None, "space_insert": None, "zero_width": None, "space_delete": None},
        "B": {**{n: -1 for n in _T1_RET}, "space_delete": None},
        "C": {**{n: +1 for n in _T1_RET}, "space_delete": None},
    },
    "t2": {
        "A": {"joiner_insert": +1, "zero_width": None, "vowel_split": None, "punct_insert": None},
        "B": {"zero_width": -1, "joiner_insert": -1, "vowel_split": None, "punct_insert": None},
        "C": {"zero_width": +1, "joiner_insert": +1, "vowel_split": None, "punct_insert": None},
    },
}
FAMILIES = {
    "A": ("parent", "final", "did", "did_p", "DiD (final - parent)"),
    "B": ("parent", "stage1", "ret_diff", "ret_p", "retention (Stage 1 - parent)"),
    "C": ("stage1", "final", "ret_diff", "ret_p", "retention (final - Stage 1)"),
}


def _fmt_p(p: float) -> str:
    return "<0.0001" if p == 0 else f"{p:.3g}"  # 10,000 bootstrap resamples


def check_design(rows: list[dict], cfg: dict, task: str, smoke: bool) -> list[str]:
    problems = []
    _, _, n_records = TASKS[task]
    pinned = {s.name: s.revision for s in load_specs(triplets=[TRIPLET])}
    if {r["model"] for r in rows} != set(pinned):
        problems.append(f"models {sorted({r['model'] for r in rows})}")
    if any(pinned.get(r["model"]) != r.get("revision") for r in rows):
        problems.append("a revision is not the pinned one")
    if any(r.get("dtype") != "float16" or r.get("n_gpus") != 2 for r in rows):
        problems.append("records not in float16 over 2 GPUs")
    if any(r["mode"] != "copy" or r.get("shots", "clean") != "clean" for r in rows):
        problems.append("records outside copy mode with clean shots")
    dup = [k for k, n in Counter((r["model"], r["key"]) for r in rows).items() if n > 1]
    if dup:
        problems.append(f"{len(dup)} duplicate records, e.g. {dup[0]}")
    ids = sorted({r["id"] for r in rows})
    prefix = task + "-"
    if not smoke and (len(ids) != 900 or ids[0] != f"{prefix}00100" or ids[-1] != f"{prefix}00999"):
        problems.append(f"items {ids[0]}..{ids[-1]} ({len(ids)})")
    cells = {(p["name"], float(p["rates"][0]), p.get("target", "answer")) for p in cfg["perturbations"]}
    seen = {(r["perturbation"], float(r["rate"]), r["target"]) for r in rows if r["perturbation"] != "clean"}
    if seen - cells or (not smoke and seen != cells):
        problems.append(f"noise cells {sorted(seen)}")
    counts = {m: sum(r["model"] == m for r in rows) for m in pinned}
    if len(set(counts.values())) != 1 or (not smoke and set(counts.values()) != {n_records}):
        problems.append(f"records per model {counts} (expected {n_records})")
    return problems


def invisible_check(rows: list[dict]) -> list[str]:
    """T2 nukta draws: each model must give its clean output (same prediction, same gold NLL)."""
    clean = {(r["model"], r["id"]): r for r in rows if r["perturbation"] == "clean"}
    lines = []
    for model in sorted({r["model"] for r in rows}):
        draws = [r for r in rows if r["model"] == model and r["perturbation"] in INVISIBLE and (model, r["id"]) in clean]
        same = sum(r["pred"] == clean[(model, r["id"])]["pred"] for r in draws)
        d_nll = max((abs(r["gold_nll"] - clean[(model, r["id"])]["gold_nll"]) for r in draws if "gold_nll" in r), default=0.0)
        lines.append(f"| {model} | {len(draws)} | {same} | {d_nll:.4f} |")
    return lines


def verdict(task: str, family: str, noise: str, value: float | None, p_holm: float | None) -> str:
    if value is None or p_holm is None:
        return "not testable"
    sign = PREDICTED[task][family].get(noise)
    if sign is None:
        return "no prediction" + (" (significant)" if p_holm < ALPHA else "")
    if p_holm < ALPHA and value * sign > 0:
        return "supported"
    if p_holm < ALPHA:
        return "OPPOSITE (significant)"
    return "not supported"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--results", nargs="+", required=True, help="folder(s) that hold <task folder>/*.jsonl")
    ap.add_argument("--smoke", action="store_true", help="smoke-test data: skip the item and count checks; not a result")
    ap.add_argument("--out", default=None, help="default: confirmatory_8b.md in the task folder of the first --results")
    args = ap.parse_args()

    folder, config, _ = TASKS[args.task]
    cfg = yaml.safe_load(open(config))
    rows = [r for res in args.results for r in load(Path(res) / folder) if r["triplet"] == TRIPLET]
    problems = check_design(rows, cfg, args.task, args.smoke)
    comp = [c for c in comparisons(rows, METRIC) if c["mode"] == "copy" and c["perturbation"] not in INVISIBLE]

    lines = [f"# Bwen-8B {args.task.upper()} confirmatory tests", ""]
    if args.smoke:
        lines += ["**Smoke-test data: design check only, not a result.**", ""]
    lines += [f"Metric: {METRIC}. Records: {len(rows)} ({TRIPLET}), items: {len({r['id'] for r in rows})}. "
              "Design check: " + ("OK" if not problems else "PROBLEMS: " + "; ".join(problems)), ""]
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
            sign = {1: "> 0", -1: "< 0", None: "none"}[PREDICTED[args.task][fam].get(c["perturbation"])]
            if est is None or p_holm is None:
                lines.append(f"| {c['perturbation']} | {c['rate']} | {c[n_key]} | – | – | – | {sign} | not testable |")
                continue
            lines.append(f"| {c['perturbation']} | {c['rate']} | {c[n_key]} | {est:+.3f} | [{c[lo]:+.3f}, {c[hi]:+.3f}] | "
                         f"{_fmt_p(p_holm)} | {sign} | {verdict(args.task, fam, c['perturbation'], est, p_holm)} |")
        lines.append("")
    if args.task == "t2":
        lines += ["## Check: nukta draws (invisible after NFC)", "",
                  "| Model | Draws | Same prediction as clean | Largest gold-NLL difference |", "|---|---|---|---|",
                  *invisible_check(rows), ""]
    text = "\n".join(lines)
    out = Path(args.out) if args.out else Path(args.results[0]) / folder / "confirmatory_8b.md"
    out.write_text(text + "\n")
    print(text)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

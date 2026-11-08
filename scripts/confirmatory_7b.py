"""Preregistered tests of the Bolmo-7B main runs, as in docs/preregistration_7b.md.

    python scripts/confirmatory_7b.py --task t1 --results results/main_7b
    python scripts/confirmatory_7b.py --task t2 --results results/main_7b
    python scripts/confirmatory_7b.py --task t1 --results results/smoke_7b/float16 --smoke --out /tmp/c.md   # design check

The families of the 1B and 8B runs. Family A: final - parent DiD per noise type. Family B: Stage-1 -
parent conditional retention. Family C: final - Stage-1 conditional retention. Strict EM, copy mode, clean
shots, paired bootstrap (10,000 resamples), Holm within each family at alpha = 0.05. A sign is predicted
where the 1B test was significant. The 7B tokenizers leave all T2 noise visible, so all six T2 noise
types are tested.

Sensitivity: the same families with clusters resampled (T1: carrier template; T2: the changed word).
Secondary: families B and C with the punct_insert control subtracted per item; normalized EM and contains;
what the parent and the final model write; the 1B and 8B estimates next to the 7B estimates. Writes
confirmatory_7b.md in the task folder of --results (or to --out).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml
from confirmatory_8b import FAMILIES
from exploratory import cluster_families, cluster_map, control_adjusted, item_tables
from secondary_8b import _rows, families

from bytebench.analysis import comparisons, failure_type, load
from bytebench.schema import read_jsonl
from bytebench.specs import load_specs
from bytebench.stats import holm

TRIPLET = "bolmo7b"
METRIC = "em_strict"
ALPHA = 0.05
TASKS = {  # task folder, frozen 1B config (same items and noise draws), records per model
    "t1": ("t1_identifiers", "configs/t1_main.yaml", 6665),
    "t2": ("t2_devanagari", "configs/t2_main.yaml", 3038),
}
ROLES = ["parent", "stage1", "final"]
_T1_RET = ["antspeak", "drop", "homoglyph", "punct_insert", "random_case", "repeat", "separator_swap",
           "space_insert", "zero_width"]
_T2_RET = ["joiner_insert", "nukta_precompose", "zero_width"]
_T2_ALL = ["joiner_insert", "nukta_decompose", "nukta_precompose", "punct_insert", "vowel_split", "zero_width"]
# Predicted sign per task, family and noise type; None = no direction predicted (two-sided test, reported).
# Source: the 1B main runs (docs/main_t1.md, docs/main_t2.md): a sign is predicted where the 1B test
# was significant (Holm p < 0.05).
PREDICTED = {
    "t1": {
        "A": {"antspeak": +1, "random_case": +1, "punct_insert": +1, "homoglyph": +1, "separator_swap": +1,
              "repeat": -1, "drop": None, "space_insert": None, "zero_width": None, "space_delete": None},
        "B": {**{n: -1 for n in _T1_RET}, "space_delete": None},
        "C": {**{n: +1 for n in _T1_RET}, "space_delete": None},
    },
    "t2": {
        "A": {**{n: None for n in _T2_ALL}, "joiner_insert": +1, "nukta_precompose": -1},
        "B": {**{n: None for n in _T2_ALL}, **{n: -1 for n in _T2_RET}},
        "C": {**{n: None for n in _T2_ALL}, **{n: +1 for n in _T2_RET}},
    },
}


def _fmt_p(p: float) -> str:
    return "<0.0001" if p == 0 else f"{p:.3g}"  # 10,000 bootstrap resamples


def check_design(rows: list[dict], cfg: dict, task: str, smoke: bool) -> list[str]:
    problems = []
    pinned = {s.name: s.revision for s in load_specs(triplets=[TRIPLET])}
    names = sorted({r["model"] for r in rows})
    if names != sorted(pinned):
        problems.append(f"models {names}")
    if any(pinned.get(r["model"]) != r.get("revision") for r in rows):
        problems.append("revisions are not the pinned ones")
    if any(r["mode"] != "copy" or r.get("shots", "clean") != "clean" for r in rows):
        problems.append("records outside copy mode with clean shots")
    if {r.get("dtype") for r in rows} != {"float16"} or {r.get("n_gpus") for r in rows} != {2}:
        problems.append("not float16 on 2 GPUs")
    if len({(r["model"], r["key"]) for r in rows}) != len(rows):
        problems.append("duplicate records")
    primary = {(p["name"], float(p["rates"][0]), p.get("target", "answer")) for p in cfg["perturbations"]}
    extra = {(r["perturbation"], float(r["rate"]), r["target"]) for r in rows if r["perturbation"] != "clean"} - primary
    if extra:
        problems.append(f"noise cells that are not in the config: {sorted(extra)}")
    if not smoke:
        ids = sorted({int(r["id"].split("-")[1]) for r in rows})
        if ids[0] != 100 or ids[-1] != 999 or len(ids) != 900:
            problems.append(f"items {ids[0]}..{ids[-1]} ({len(ids)})")
        counts = Counter(r["model"] for r in rows)
        if set(counts.values()) != {TASKS[task][2]}:
            problems.append(f"records per model {dict(counts)}")
    return problems


def verdict(task: str, family: str, noise: str, value: float, p_holm: float) -> str:
    sign = PREDICTED[task][family].get(noise)
    if sign is None:
        return "no prediction" + (" (significant)" if p_holm < ALPHA else "")
    if p_holm < ALPHA and value * sign > 0:
        return "supported"
    if p_holm < ALPHA:
        return "OPPOSITE (significant)"
    return "not supported"


def answer_shares(rows: list[dict]) -> list[list]:
    """Noisy draws per noise type: as written / clean form / other, for the parent and the final model."""
    lines = []
    for noise in sorted({r["perturbation"] for r in rows} - {"clean"}):
        cells = [noise]
        for role in ("parent", "final"):
            c = Counter()
            for r in rows:
                if r["perturbation"] == noise and r["role"] == role:
                    kind = failure_type(r, r.get("canonical"))
                    c["written" if kind == "correct" else "clean" if kind == "normalized" else "other"] += 1
            n = sum(c.values()) or 1
            cells.append(f"{c['written'] / n:.3f} / {c['clean'] / n:.3f} / {c['other'] / n:.3f}")
        lines.append(cells)
    return lines


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
        ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--results", required=True, help="folder that holds <task folder>/*.jsonl")
    ap.add_argument("--smoke", action="store_true", help="smoke-test data: skip the item and count checks; not a result")
    ap.add_argument("--t1-data", default="data/processed/t1_identifiers.jsonl", help="clean T1 items (templates)")
    ap.add_argument("--results-1b", default=None, help="default: the 1B main run of the task")
    ap.add_argument("--results-8b", default="results/main_8b")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    folder, config, _ = TASKS[args.task]
    cfg = yaml.safe_load(open(config))
    rows = [r for r in load(Path(args.results) / folder) if r["triplet"] == TRIPLET]
    problems = check_design(rows, cfg, args.task, args.smoke)
    comp = [c for c in comparisons(rows, METRIC) if c["mode"] == "copy"]
    clean, noisy = item_tables(rows, METRIC)
    noises = sorted(n for n in noisy["parent"])
    templates = {r["id"]: r["meta"]["template"] for r in read_jsonl(Path(args.t1_data))}
    clusters = cluster_families(clean, noisy, noises, cluster_map(rows, templates))

    out = [f"# Bolmo-7B {args.task.upper()} confirmatory tests", "",
           f"Metric: {METRIC}. Records: {len(rows)}, items: {len({r['id'] for r in rows})}. Design check: "
           + ("OK" if not problems else "PROBLEMS: " + "; ".join(problems)), ""]
    if args.smoke:
        out += ["**Smoke-test data: design check only, not a result.**", ""]

    for fam, (a, b, val, pkey, label) in FAMILIES.items():
        sel = sorted((c for c in comp if c["a"] == a and c["b"] == b and c[pkey] is not None), key=lambda c: c["perturbation"])
        adj = holm([c[pkey] for c in sel])
        lo, hi, nk = ("did_lo", "did_hi", "n") if val == "did" else ("ret_lo", "ret_hi", "ret_n")
        lines = []
        for c, p in zip(sel, adj):
            cl = clusters[fam].get(c["perturbation"])
            lines.append([c["perturbation"], c["rate"], c[nk], f"{c[val]:+.3f}", f"[{c[lo]:+.3f}, {c[hi]:+.3f}]", _fmt_p(p),
                          {1: "> 0", -1: "< 0", None: "none"}[PREDICTED[args.task][fam].get(c["perturbation"])],
                          verdict(args.task, fam, c["perturbation"], c[val], p), _fmt_p(cl[3]) if cl else "–", cl[4] if cl else "–"])
        out += [f"## Family {fam}: {label}", ""]
        out += table(["Noise type", "Rate", "n", "Estimate", "95% CI", "Holm p", "Prediction", "Verdict", "Holm p, clusters", "Clusters"], lines)

    out += ["## Secondary (not confirmatory)", ""]
    ca = control_adjusted(clean, noisy, noises)
    for fam, cells in ca.items():
        out += [f"Family {fam} with punct_insert subtracted per item:", ""]
        out += table(["Noise type", "n", "Retention diff.", "punct_insert part", "Adjusted [95% CI]", "Holm p"],
                     [[n, v[0], f"{v[1]:+.3f}", f"{v[2]:+.3f}", f"{v[3].value:+.3f} [{v[3].lo:+.3f}, {v[3].hi:+.3f}]", _fmt_p(v[4])]
                      for n, v in cells.items()])

    for metric in ("em_norm", "contains"):
        fam = families(rows, metric, set())["A"]
        out += [f"Family A with {metric} (Holm p):", ""]
        out += table(["Noise type", "n", "Estimate"],
                     [[n, v[3], f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] ({_fmt_p(v[4])})"] for n, v in sorted(fam.items())])

    out += ["Noisy draws: as written / clean form / other:", ""]
    out += table(["Noise type", "Parent", "Final"], answer_shares(rows))

    results_1b = args.results_1b or {"t1": "results/main_t1/results/main", "t2": "results/t2_main"}[args.task]
    if not args.smoke and Path(results_1b).exists() and Path(args.results_8b).exists():
        here = families(rows, METRIC, set())
        one = families(_rows(results_1b, folder, "bolmo1b"), "em_strict", set())
        eight = families(_rows(args.results_8b, folder, "bwen8b"), "em_nfc", {"nukta_precompose", "nukta_decompose"})
        out += ["1B, 7B and 8B on the same items (descriptive; estimate, * = Holm p < 0.05):", ""]
        lines = []
        for fam in FAMILIES:
            for n in sorted(here[fam]):
                def cell(d):
                    v = d[fam].get(n)
                    return "–" if v is None or v[0] is None else f"{v[0]:+.3f}{'*' if v[4] < ALPHA else ''}"
                lines.append([fam, n, cell(one), cell(here), cell(eight)])
        out += table(["Family", "Noise type", "1B", "7B", "8B"], lines)

    text = "\n".join(out) + "\n"
    path = Path(args.out) if args.out else Path(args.results) / folder / "confirmatory_7b.md"
    path.write_text(text)
    print(text)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

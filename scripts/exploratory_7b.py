"""Exploratory analyses of the Bolmo-7B main runs (not preregistered; docs/main_7b.md, section 4).

    python scripts/exploratory_7b.py --results results/main_7b

1. Final - parent conditional retention on the items that the parent and the final model answer correctly when
   clean (paired bootstrap, Holm per task). At 7B the final model's clean accuracy is lower than the parent's, so
   a DiD can come from clean errors; this retention cannot.
2. The same-item decomposition A = B + C on the items that all three models answer correctly when clean.
3. What Stage 1 writes when it is wrong on clean T1 items.
4. T2: errors next to a precomposed nukta letter (U+0958-U+095F), as in docs/main_t2.md, section 3.4.

Writes exploratory_7b.md in --results (or to --out).
"""

from __future__ import annotations

import argparse
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from exploratory import decomposition, item_tables, items

from bytebench.analysis import load
from bytebench.stats import holm, paired_bootstrap

TRIPLET = "bolmo7b"
METRIC = "em_strict"
TASKS = {"t1": "t1_identifiers", "t2": "t2_devanagari"}


def _fmt_p(p: float) -> str:
    return "<0.0001" if p == 0 else f"{p:.3g}"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
        ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def pair_retention(clean: dict, noisy: dict, noises: list[str]) -> dict:
    """{noise: (n, estimate)}: final - parent retention on items both answer correctly when clean."""
    out = {}
    for noise in noises:
        ids = [i for i in items(clean, noisy, ("parent", "final"), noise)
               if clean["parent"][i] == 1 and clean["final"][i] == 1]
        if len(ids) >= 2:
            out[noise] = (len(ids), paired_bootstrap(np.array([noisy["final"][noise][i] - noisy["parent"][noise][i]
                                                              for i in ids])))
    return out


def copy_error(gold: str, pred: str) -> str:
    if pred.startswith(gold):
        return "gold, then more characters"
    if gold.startswith(pred):
        return "gold cut short"
    if len(pred) > len(gold):
        return "longer (repeated characters)"
    if len(pred) < len(gold):
        return "shorter (dropped characters)"
    return "same length, other characters"


def _pre(c: str) -> bool:
    return 0x958 <= ord(c) <= 0x95F


def nukta_error(gold: str, pred: str) -> str:
    """Is the error one dropped combining mark directly before a precomposed nukta letter?"""
    if len(pred) == len(gold) - 1:
        for i in range(len(gold)):
            if gold[:i] + gold[i + 1:] == pred:
                mark = unicodedata.category(gold[i]) in ("Mn", "Mc")
                if mark and i + 1 < len(gold) and _pre(gold[i + 1]):
                    return "mark before the letter dropped"
                return "other one-character drop"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/main_7b")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = ["# Bolmo-7B: exploratory analyses (not preregistered)", ""]
    for task, folder in TASKS.items():
        rows = [r for r in load(Path(args.results) / folder) if r["triplet"] == TRIPLET]
        clean, noisy = item_tables(rows, METRIC)
        noises = sorted(noisy["parent"])
        acc = {r: float(np.mean(list(clean[r].values()))) for r in ("parent", "stage1", "final")}
        out += [f"## {task.upper()}", "", "Clean strict EM: " + ", ".join(f"{r} {v:.3f}" for r, v in acc.items()), ""]

        pr = pair_retention(clean, noisy, noises)
        adj = holm([e.p for _, e in pr.values()])
        out += ["Final - parent retention, items that the parent and the final model answer correctly when clean:", ""]
        out += table(["Noise type", "n", "Retention diff. [95% CI]", "Holm p"],
                     [[n, k, f"{e.value:+.3f} [{e.lo:+.3f}, {e.hi:+.3f}]", _fmt_p(p)] for (n, (k, e)), p in zip(pr.items(), adj)])

        dec = decomposition(clean, noisy, noises)
        adj = holm([a.p for _, a, _, _ in dec.values()])
        out += ["Decomposition A = B + C, items that all three models answer correctly when clean:", ""]
        out += table(["Noise type", "n", "A: final - parent [95% CI]", "Holm p", "B: Stage 1 - parent", "C: final - Stage 1"],
                     [[n, k, f"{a.value:+.3f} [{a.lo:+.3f}, {a.hi:+.3f}]", _fmt_p(p), f"{b.value:+.3f}", f"{c.value:+.3f}"]
                      for (n, (k, a, b, c)), p in zip(dec.items(), adj)])

        if task == "t1":
            wrong = [r for r in rows if r["role"] == "stage1" and r["perturbation"] == "clean" and not r[METRIC]]
            kinds = Counter(copy_error(r["gold"], r["pred"]) for r in wrong)
            out += [f"Stage 1, wrong clean answers ({len(wrong)} of {len(clean['stage1'])}):", ""]
            out += table(["Error", "n"], [[k, v] for k, v in kinds.most_common()])
            out += table(["Slot", "Wrong"], [[k, v] for k, v in Counter(r["slot"] for r in wrong).most_common()])
        else:
            lines = []
            for noise in ("clean", "nukta_precompose", "nukta_decompose"):
                for role in ("parent", "stage1", "final"):
                    c = Counter()
                    for r in rows:
                        if r["role"] != role or r["perturbation"] != noise or r[METRIC]:
                            continue
                        if noise == "clean" and not any(_pre(ch) for ch in r["gold"]):
                            continue
                        if noise != "clean" and not r["changed"]:
                            continue
                        c[nukta_error(r["gold"], r["pred"])] += 1
                    lines.append([noise, role, sum(c.values()), c["mark before the letter dropped"],
                                  c["other one-character drop"], c["other"]])
            out += ["Wrong answers next to precomposed nukta letters (clean: only items whose gold has such a letter):", ""]
            out += table(["Items", "Model", "Wrong", "Mark before the letter dropped", "Other one-character drop", "Other"], lines)

    text = "\n".join(out) + "\n"
    path = Path(args.out) if args.out else Path(args.results) / "exploratory_7b.md"
    path.write_text(text)
    print(text)


if __name__ == "__main__":
    main()

"""Summarize results: accuracy per cell, cost per byte, and paired byte-vs-subword tests.

    python scripts/analyze.py --task t1_identifiers --metric em_strict

Writes results/<task>/summary.csv and results/<task>/comparisons.csv.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from bytebench.schema import read_jsonl
from bytebench.stats import diff_in_diff, holm, mcnemar_exact

COMPARISONS = [("parent", "stage1"), ("parent", "final"), ("stage1", "final")]


def load(task_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(task_dir.glob("*.jsonl")):
        rows.extend(read_jsonl(path))
    return rows


def cell(r: dict) -> tuple:
    return (r["perturbation"], r["rate"], r["target"], r["mode"])


def summary(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["model"],) + cell(r)].append(r)
    out = []
    for (model, pert, rate, target, mode), rs in sorted(groups.items()):
        out.append({
            "model": model, "perturbation": pert, "rate": rate, "target": target, "mode": mode, "n": len(rs),
            "em_strict": np.mean([r["em_strict"] for r in rs]),
            "em_norm": np.mean([r["em_norm"] for r in rs]),
            "cer": np.mean([r["cer"] for r in rs]),
            "context_units": np.mean([r["context_units"] for r in rs]),
            "bytes_per_unit": sum(r["context_bytes"] for r in rs) / max(1, sum(r["context_units"] for r in rs)),
            "ms_per_100_prompt_bytes": 1e5 * np.mean([r["batch_seconds"] / r["batch_size"] / r["prompt_bytes"] for r in rs]),
        })
    return out


def comparisons(rows: list[dict], metric: str) -> list[dict]:
    # outcome[(model, mode)][(id, pert, rate, target, seed)] -> 0/1
    outcome: dict[tuple, dict[tuple, float]] = defaultdict(dict)
    clean: dict[tuple, dict[str, float]] = defaultdict(dict)
    models: dict[tuple, str] = {}
    for r in rows:
        models[(r["triplet"], r["role"])] = r["model"]
        if r["perturbation"] == "clean":
            clean[(r["model"], r["mode"])][r["id"]] = r[metric]
        else:
            outcome[(r["model"], r["mode"])][(r["id"],) + cell(r)[:3] + (r["seed"],)] = r[metric]

    out = []
    cells = sorted({k[1:4] + (mode,) for (_, mode), d in outcome.items() for k in d})
    for triplet in sorted({t for t, _ in models}):
        for role_a, role_b in COMPARISONS:
            a, b = models.get((triplet, role_a)), models.get((triplet, role_b))
            if not a or not b:
                continue
            for pert, rate, target, mode in cells:
                keys = [
                    k for k in outcome[(a, mode)]
                    if k[1:4] == (pert, rate, target) and k in outcome[(b, mode)]
                    and k[0] in clean[(a, mode)] and k[0] in clean[(b, mode)]
                ]
                if not keys:
                    continue
                # Several perturbation seeds per item are not independent: average them per item
                # for the DiD bootstrap, and use one draw per item (lowest seed) for McNemar.
                by_id: dict[str, list[tuple]] = defaultdict(list)
                for k in sorted(keys, key=lambda k: k[4]):
                    by_id[k[0]].append(k)
                ids = sorted(by_id)
                a_c = np.array([clean[(a, mode)][i] for i in ids])
                b_c = np.array([clean[(b, mode)][i] for i in ids])
                a_p = np.array([np.mean([outcome[(a, mode)][k] for k in by_id[i]]) for i in ids])
                b_p = np.array([np.mean([outcome[(b, mode)][k] for k in by_id[i]]) for i in ids])
                did = diff_in_diff(a_c, a_p, b_c, b_p)
                p, a_only, b_only = mcnemar_exact(
                    np.array([outcome[(a, mode)][by_id[i][0]] for i in ids]),
                    np.array([outcome[(b, mode)][by_id[i][0]] for i in ids]),
                )
                out.append({
                    "triplet": triplet, "a": role_a, "b": role_b, "perturbation": pert, "rate": rate,
                    "target": target, "mode": mode, "n": did.n,
                    "a_clean": a_c.mean(), "a_pert": a_p.mean(), "b_clean": b_c.mean(), "b_pert": b_p.mean(),
                    "did": did.value, "did_lo": did.lo, "did_hi": did.hi,
                    "mcnemar_p": p, "a_only_correct": a_only, "b_only_correct": b_only,
                })
    for row, adj in zip(out, holm([r["mcnemar_p"] for r in out])):
        row["mcnemar_p_holm"] = adj
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--task", default="t1_identifiers")
    ap.add_argument("--metric", default="em_strict", choices=["em_strict", "em_norm"])
    args = ap.parse_args()

    task_dir = Path(args.results) / args.task
    rows = load(task_dir)
    if not rows:
        raise SystemExit(f"no results in {task_dir}")
    summ, comp = summary(rows), comparisons(rows, args.metric)
    write_csv(task_dir / "summary.csv", summ)
    write_csv(task_dir / "comparisons.csv", comp)
    print(f"{len(rows)} records, {len(summ)} cells, {len(comp)} comparisons -> {task_dir}")
    print("\nDiD > 0: model b loses less than model a under the perturbation.")
    for r in comp:
        print(
            f"{r['triplet']} {r['a']:>6}->{r['b']:<6} {r['perturbation']:<15} {r['rate']:<5} {r['mode']:<9} "
            f"DiD {r['did']:+.3f} [{r['did_lo']:+.3f},{r['did_hi']:+.3f}] p_holm={r['mcnemar_p_holm']:.3g} n={r['n']}"
        )


if __name__ == "__main__":
    main()

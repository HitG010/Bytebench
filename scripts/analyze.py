"""Summarize results: accuracy per cell, cost per byte, failure types and paired tests.

    python scripts/analyze.py --task t1_identifiers --metric em_strict

Writes to results/<task>/: summary.csv, comparisons.csv (DiD, McNemar, items needed for a given
CI half-width), failures.csv (failure types per model) and failure_examples.csv (for hand checks).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from bytebench.analysis import comparisons, failures, load, summary, write_csv
from bytebench.schema import load_examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--task", default="t1_identifiers")
    ap.add_argument("--metric", default="em_strict", choices=["em_strict", "em_nfc", "em_norm", "contains"])
    ap.add_argument("--clean", default="data/processed/t1_identifiers.jsonl", help="clean items (canonical forms)")
    ap.add_argument("--examples", type=int, default=50, help="failure examples per model for hand checks")
    args = ap.parse_args()

    task_dir = Path(args.results) / args.task
    rows = load(task_dir)
    if not rows:
        raise SystemExit(f"no results in {task_dir}")
    canon = {ex.id: ex.canonical for ex in load_examples(args.clean)} if Path(args.clean).exists() else {}
    summ, comp = summary(rows), comparisons(rows, args.metric)
    fail_table, fail_examples = failures(rows, canon, args.examples)
    write_csv(task_dir / "summary.csv", summ)
    write_csv(task_dir / "comparisons.csv", comp)
    write_csv(task_dir / "failures.csv", fail_table)
    write_csv(task_dir / "failure_examples.csv", fail_examples)
    print(f"{len(rows)} records, {len(summ)} cells, {len(comp)} comparisons -> {task_dir}")
    print("\nClean items:")
    for r in summ:
        if r["perturbation"] == "clean":
            extra = " ".join(f"{k}={r[k]:.3f}" for k in ("tf_em", "tf_stop", "gold_bpb") if k in r)
            print(f"  {r['model']:<18} {r['mode']:<9} n={r['n']:<4} em_strict={r['em_strict']:.3f} em_norm={r['em_norm']:.3f} {extra}")
    print("\nFailure types (all records):")
    for r in fail_table:
        print("  " + "  ".join(f"{k}={v}" for k, v in r.items()))
    print("\nDiD > 0: model b loses less than model a under the perturbation.")
    for r in comp:
        print(
            f"{r['triplet']} {r['a']:>6}->{r['b']:<6} {r['perturbation']:<15} {r['rate']:<5} {r['mode']:<9} "
            f"DiD {r['did']:+.3f} [{r['did_lo']:+.3f},{r['did_hi']:+.3f}] p_holm={r['did_p_holm']:.3g} n={r['n']}"
        )


if __name__ == "__main__":
    main()

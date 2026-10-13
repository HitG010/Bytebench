"""Summarize results: accuracy per cell, cost per byte, failure types and paired tests.

    python scripts/analyze.py --task t1_identifiers --metric em_strict

Writes to results/<task>/: summary.csv, comparisons.csv (DiD, McNemar, items needed for a given
CI half-width), failures.csv (failure types per model) and failure_examples.csv (for hand checks).
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bytebench.schema import load_examples, read_jsonl
from bytebench.stats import diff_in_diff, holm, mcnemar_exact, paired_bootstrap

COMPARISONS = [("parent", "stage1"), ("parent", "final"), ("stage1", "final")]


def load(task_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(task_dir.glob("*.jsonl")):
        rows.extend(read_jsonl(path))
    for r in rows:  # records written before the metric existed
        r.setdefault("contains", float(bool(r["gold"].strip()) and r["gold"].strip() in r["pred"]))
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
            **{k: np.mean([float(r[k]) for r in rs]) for k in ("tf_em", "tf_stop", "gold_bpb") if k in rs[0]},
        })
    return out


def failure_type(r: dict, canonical: str | None) -> str:
    """Coarse failure type of one record (prediction vs gold)."""
    pred, gold = r["pred"], r["gold"]
    if r["em_strict"]:
        return "correct"
    if not pred:
        return "empty"
    if r["mode"] == "copy" and canonical is not None and pred == canonical and gold != canonical:
        return "normalized"  # wrote the clean form instead of the text as written
    if pred.startswith(gold):
        return "overrun"  # copied the answer, then did not stop
    if gold in pred:
        return "contains_gold"  # copied the answer, but with extra words around it (span error)
    if gold.startswith(pred):
        return "truncated"
    if gold.endswith(pred):
        return "dropped_prefix"
    if r["em_norm"]:
        return "format_only"  # equal after NFKC, invisible-char removal, casefold, whitespace
    if r["cer"] <= 0.2:
        return "near_miss"
    return "other"


def failures(rows: list[dict], canon: dict[str, str], n_examples: int, seed: int = 0) -> tuple[list[dict], list[dict]]:
    counts: dict[str, Counter] = defaultdict(Counter)
    wrong: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        kind = failure_type(r, r.get("canonical", canon.get(r["id"])))
        counts[r["model"]][kind] += 1
        if kind != "correct":
            wrong[r["model"]].append({**r, "failure": kind})
    kinds = ["correct", "overrun", "contains_gold", "truncated", "dropped_prefix", "normalized", "format_only",
             "near_miss", "empty", "other"]
    table = [{"model": m, "n": sum(c.values()), **{k: c[k] for k in kinds}} for m, c in sorted(counts.items())]
    rng = random.Random(seed)
    cols = ["model", "failure", "perturbation", "rate", "id", "gold", "pred", "raw", "tf_em", "tf_stop", "gold_bpb"]
    examples = []
    for m in sorted(wrong):
        for r in rng.sample(wrong[m], min(n_examples, len(wrong[m]))):
            examples.append({c: r.get(c) for c in cols})
    return table, examples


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
                sd = float(np.std((a_c - a_p) - (b_c - b_p), ddof=1)) if len(ids) > 1 else float("nan")
                # Conditional retention: items both models get right when clean. It removes the
                # level difference (e.g. a weak Stage-1 model cannot lose much accuracy).
                both = (a_c == 1) & (b_c == 1)
                ret = paired_bootstrap(b_p[both] - a_p[both]) if both.sum() >= 2 else None
                p, a_only, b_only = mcnemar_exact(
                    np.array([outcome[(a, mode)][by_id[i][0]] for i in ids]),
                    np.array([outcome[(b, mode)][by_id[i][0]] for i in ids]),
                )
                out.append({
                    "triplet": triplet, "a": role_a, "b": role_b, "perturbation": pert, "rate": rate,
                    "target": target, "mode": mode, "n": did.n,
                    "a_clean": a_c.mean(), "a_pert": a_p.mean(), "b_clean": b_c.mean(), "b_pert": b_p.mean(),
                    "did": did.value, "did_lo": did.lo, "did_hi": did.hi, "did_p": did.p,
                    "ret_n": int(both.sum()),
                    "a_retention": float(a_p[both].mean()) if both.any() else None,
                    "b_retention": float(b_p[both].mean()) if both.any() else None,
                    "ret_diff": ret.value if ret else None,
                    "ret_lo": ret.lo if ret else None,
                    "ret_hi": ret.hi if ret else None,
                    "ret_p": ret.p if ret else None,
                    # McNemar compares perturbed accuracy levels, not robustness
                    "mcnemar_p": p, "a_only_correct": a_only, "b_only_correct": b_only,
                    "did_sd": sd,
                    # items needed for a 95% CI half-width of 0.05 / 0.03 on the DiD (normal approx.)
                    "n_for_hw05": math.ceil((1.96 * sd / 0.05) ** 2) if sd == sd else None,
                    "n_for_hw03": math.ceil((1.96 * sd / 0.03) ** 2) if sd == sd else None,
                })
    for key in ("did_p", "ret_p", "mcnemar_p"):
        idx = [i for i, r in enumerate(out) if r[key] is not None]
        for i, adj in zip(idx, holm([out[i][key] for i in idx])):
            out[i][key + "_holm"] = adj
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
    ap.add_argument("--metric", default="em_strict", choices=["em_strict", "em_norm", "contains"])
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

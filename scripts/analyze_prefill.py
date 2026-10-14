"""Free generation with the parent's token ends as Bolmo's prefill boundaries, against the main run.

    python scripts/analyze_prefill.py --prefill results/prefill_t1/results/prefill

Checks that the free outputs of the check prompts are the same as in the main run, then compares
strict EM with Bolmo's own prefill boundaries (main run) and with the parent's (paired by item),
and the DiD against the parent model, and checks predictions 5 and 6 in docs/repeat_mechanism.md.
Prints Markdown and writes it to <prefill>/summary.md.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from bytebench.analysis import comparisons
from bytebench.schema import read_jsonl
from bytebench.stats import paired_bootstrap

TASK = "t1_identifiers"
ROLES = ["final", "stage1"]


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + [
        "| " + " | ".join(str(x) for x in r) + " |" for r in rows
    ]


def paired_change(own: list[dict], new: list[dict], metric: str) -> dict[str, tuple]:
    """Per perturbation: (items, own mean, new mean, change estimate). Seeds are averaged per item."""
    old = {(r["key"], r["mode"]): r for r in own}
    diffs: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in new:
        o = old.get((r["key"], r["mode"]))
        if o is not None:
            diffs[r["perturbation"]][r["id"]].append((o[metric], r[metric]))
    out = {}
    for pert, items in diffs.items():
        pairs = np.array([np.mean(v, axis=0) for v in items.values()])
        out[pert] = (len(pairs), pairs[:, 0].mean(), pairs[:, 1].mean(), paired_bootstrap(pairs[:, 1] - pairs[:, 0]))
    return out


def fmt(e) -> str:
    return f"{e.value:+.3f} [{e.lo:+.3f}, {e.hi:+.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="results/main_t1/results/main")
    ap.add_argument("--prefill", default="results/prefill_t1/results/prefill")
    ap.add_argument("--triplet", default="bolmo1b")
    args = ap.parse_args()
    main_dir, new_dir = Path(args.main) / TASK, Path(args.prefill) / TASK

    main_rows = {m: list(read_jsonl(main_dir / f"{args.triplet}-{m}.jsonl")) for m in ["parent", *ROLES]}
    new_rows = {m: list(read_jsonl(new_dir / f"{args.triplet}-{m}.jsonl"))
                for m in ROLES if (new_dir / f"{args.triplet}-{m}.jsonl").exists()}
    out = ["# Free generation with the parent's prefill boundaries (T1 main run, Bolmo-1B set)", ""]

    lines = []
    for m, rows in new_rows.items():
        raw = {(r["key"], r["mode"]): r["raw"] for r in main_rows[m]}
        check = Path(args.prefill) / "checks" / f"{args.triplet}-{m}.jsonl"
        checked = list(read_jsonl(check)) if check.exists() else []
        same = sum(raw.get((c["key"], c["mode"])) == c["raw"] for c in checked)
        lines.append([m, len(rows), len(main_rows[m]), f"{same} of {len(checked)}",
                      f"{np.mean([r['prefill_changed'] for r in rows]):.1f}"])
    out += ["Checks: records; free outputs of the check prompts that are the same as in the main run; "
            "prefill flags changed per prompt (mean):", ""]
    out += table(["Model", "Records", "Main-run records", "Same free output", "Flags changed"], lines) + [""]

    results = {}
    for m, rows in new_rows.items():
        change = paired_change(main_rows[m], rows, "em_strict")
        results[m] = change
        order = ["clean"] + sorted(p for p in change if p != "clean")
        lines = [[p, change[p][0], f"{change[p][1]:.3f}", f"{change[p][2]:.3f}", fmt(change[p][3])] for p in order]
        out += [f"Strict EM, {m}: own prefill boundaries (main run) and the parent's (paired by item, 95% CI):", ""]
        out += table(["Cell", "Items", "Own", "Parent's", "Change"], lines) + [""]

    # DiD against the parent model: main run (own boundaries) and the new run.
    did_own = {(c["b"], c["perturbation"]): c for c in comparisons(sum(main_rows.values(), []), "em_strict") if c["a"] == "parent"}
    did_new = {(c["b"], c["perturbation"]): c
               for c in comparisons(main_rows["parent"] + sum(new_rows.values(), []), "em_strict") if c["a"] == "parent"}
    lines = []
    for m in new_rows:
        for p in sorted({k[1] for k in did_new if k[0] == m}):
            a, b = did_own.get((m, p)), did_new[(m, p)]
            lines.append([m, p, f"{a['did']:+.3f} [{a['did_lo']:+.3f}, {a['did_hi']:+.3f}]" if a else "–",
                          f"{b['did']:+.3f} [{b['did_lo']:+.3f}, {b['did_hi']:+.3f}]"])
    out += ["DiD against the parent model (strict EM; positive = Bolmo loses less accuracy), own prefill "
            "boundaries and the parent's:", ""]
    out += table(["Model", "Noise", "Own", "Parent's"], lines) + [""]

    if "final" in results and {"repeat", "clean"} <= set(results["final"]):
        rep, clean = results["final"]["repeat"][3], results["final"]["clean"][3]
        verdict = lambda ok: "supported" if ok else "not supported"  # noqa: E731
        out += ["Predictions (docs/repeat_mechanism.md):", "",
                f"5. Strict EM in the repeat cell goes up (final): {fmt(rep)}. **{verdict(rep.lo > 0)}**",
                f"6. Strict EM on clean items goes down by less than 0.01 (final): {fmt(clean)}. "
                f"**{verdict(clean.value > -0.01)}**", ""]

    text = "\n".join(out) + "\n"
    (Path(args.prefill) / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

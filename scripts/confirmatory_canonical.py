"""Preregistered tests of canonical mode v2 (RQ2), as in docs/preregistration_canonical.md.

    python scripts/confirmatory_canonical.py --results results/canonical_v2_main
    python scripts/confirmatory_canonical.py --results results/canonical_v2_pilot2 --pilot   # design check

Measure: conditional retention. For one noise block and mode, the items that both models answer
correctly when clean; per item, (b noisy EM - a noisy EM), seeds averaged. Pooled measures take one
value per item: the mean over its primary noise blocks.

- Primary (1 test): the RQ2 contrast, final - parent, pooled over the six primary noise types:
  canonical retention difference - copy retention difference, on items that qualify in both modes.
- Family S (6 tests, Holm): the same contrast for each primary noise type.
- Secondary: pooled retention differences per mode; the punct_insert control; Stage 1 against the
  parent and final against Stage 1; strict EM per cell; answers that keep the noise.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from analyze_canonical import per_item

from bytebench.analysis import load
from bytebench.stats import holm, paired_bootstrap

TASK = "t1_identifiers"
PRIMARY = ["homoglyph@0.2", "random_case@0.5", "separator_swap@1.0", "space_delete@1.0",
           "space_insert@0.1", "zero_width@0.1"]
CONTROL = "punct_insert@0.1"
ROLES = ["parent", "stage1", "final"]
N_RESAMPLES = 10_000


def retention(values: dict, a: str, b: str, mode: str, block: str) -> dict[str, float]:
    """Per item that both models answer correctly when clean: b noisy EM - a noisy EM."""
    va, vb = values.get((a, mode, block), {}), values.get((b, mode, block), {})
    return {i: vb[i][1] - va[i][1] for i in va if i in vb and va[i][0] == 1 and vb[i][0] == 1}


def contrast(values: dict, a: str, b: str, blocks: list[str]) -> tuple[dict, dict, dict]:
    """Pooled per-item values: copy retention difference, canonical one, and canonical - copy."""
    copy, canon, both = defaultdict(list), defaultdict(list), defaultdict(list)
    for block in blocks:
        rc, rk = retention(values, a, b, "copy", block), retention(values, a, b, "canonical", block)
        for i, x in rc.items():
            copy[i].append(x)
        for i, x in rk.items():
            canon[i].append(x)
        for i in set(rc) & set(rk):
            both[i].append(rk[i] - rc[i])
    mean = lambda d: {i: float(np.mean(v)) for i, v in d.items()}  # noqa: E731
    return mean(copy), mean(canon), mean(both)


def estimate(d: dict) -> object | None:
    return paired_bootstrap(np.array(list(d.values())), n_resamples=N_RESAMPLES) if len(d) > 1 else None


def fmt(e) -> str:
    if not e:
        return "–"
    p = f"p<{1 / N_RESAMPLES:g}" if e.p == 0 else f"p={e.p:.3g}"  # no resample on the other side of 0
    return f"{e.value:+.3f} [{e.lo:+.3f}, {e.hi:+.3f}], n={e.n}, {p}"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + [
        "| " + " | ".join(str(x) for x in r) + " |" for r in rows
    ]


def design_check(rows: list[dict], pilot: bool) -> list[str]:
    problems = []
    roles = sorted({r["role"] for r in rows})
    if roles != sorted(ROLES):
        problems.append(f"roles {roles}")
    if sorted({r["mode"] for r in rows}) != ["canonical", "copy"]:
        problems.append("modes")
    blocks = {r["shots"] for r in rows}
    if not pilot and blocks != set(PRIMARY + [CONTROL]):
        problems.append(f"noise blocks {sorted(blocks)}")
    if any(r.get("shots", "clean") == "clean" for r in rows):
        problems.append("records with clean shots")
    ids = sorted({r["id"] for r in rows})
    if not pilot and (ids[0] != "t1-01000" or ids[-1] != "t1-01899" or len(ids) != 900):
        problems.append(f"items {ids[0]}..{ids[-1]} ({len(ids)})")
    revisions = {(r["role"], r["revision"]) for r in rows}
    if len(revisions) != len(roles):
        problems.append(f"revisions {sorted(revisions)}")
    counts = {m: sum(r["role"] == m for r in rows) for m in roles}
    if len(set(counts.values())) != 1:
        problems.append(f"records per model {counts}")
    status = "passed" if not problems else "FAILED: " + "; ".join(problems)
    return [f"Design check {status}. Items: {len(ids)}; records per model: {counts}.", ""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/canonical_v2_main")
    ap.add_argument("--triplet", default="bolmo1b")
    ap.add_argument("--pilot", action="store_true", help="pilot data: skip the item and noise-block checks")
    args = ap.parse_args()
    rows = [r for r in load(Path(args.results) / TASK)
            if r["triplet"] == args.triplet and r.get("shots", "clean") != "clean"]
    values = per_item(rows)
    out = [f"# Canonical mode v2: preregistered tests ({args.results})", ""]
    if args.pilot:
        out += ["**Pilot data: design check only, not a result.**", ""]
    out += design_check(rows, args.pilot)

    copy, canon, both = contrast(values, "parent", "final", PRIMARY)
    primary = estimate(both)
    out += ["## Primary test", "",
            f"RQ2 contrast, final − parent, conditional retention, pooled over the six primary noise "
            f"types (canonical − copy): {fmt(primary)}.",
            "P2 is supported if the estimate is negative and p < 0.05.", ""]

    lines = []
    ests = []
    for block in PRIMARY:
        _, _, b = contrast(values, "parent", "final", [block])
        ests.append(estimate(b))
    adj = holm([e.p if e else 1.0 for e in ests])
    for block, e, p in zip(PRIMARY, ests, adj):
        lines.append([block, fmt(e), f"{p:.3g}"])
    out += ["## Family S: contrast per noise type (final − parent, Holm over 6)", ""]
    out += table(["Noise", "Canonical − copy", "Holm p"], lines) + [""]

    lines = []
    for a, b in [("parent", "final"), ("parent", "stage1"), ("stage1", "final")]:
        c, k, d = contrast(values, a, b, PRIMARY)
        lines.append([f"{b} − {a}", fmt(estimate(c)), fmt(estimate(k)), fmt(estimate(d))])
    _, _, ctrl = contrast(values, "parent", "final", [CONTROL])
    out += ["## Secondary", "",
            "Pooled retention differences over the six primary noise types (positive: the second model keeps "
            "more of its clean accuracy):", ""]
    out += table(["Models", "Copy", "Canonical", "Canonical − copy"], lines) + [""]
    out += [f"Control (punct_insert, ID not changed), final − parent, canonical − copy: {fmt(estimate(ctrl))}.", ""]

    blocks = sorted({r["shots"] for r in rows})
    lines = []
    for block in blocks:
        for mode in ["copy", "canonical"]:
            cells = []
            for m in ROLES:
                v = values.get((m, mode, block), {})
                cells.append(f"{np.mean([c for c, _ in v.values()]):.3f} / {np.mean([x for _, x in v.values()]):.3f}" if v else "–")
            lines.append([block, mode, len(values.get(("parent", mode, block), {}))] + cells)
    out += ["Strict EM, clean / noisy (same items and shots):", ""]
    out += table(["Noise", "Mode", "Items"] + ROLES, lines) + [""]

    text = "\n".join(out) + "\n"
    (Path(args.results) / "confirmatory_canonical.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

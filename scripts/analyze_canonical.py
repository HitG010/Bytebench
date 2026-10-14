"""Canonical mode v2 (RQ2): matched noisy shots, copy and canonical mode.

    python scripts/analyze_canonical.py --results results/canonical_v2_pilot

For each noise type (a block of prompts with the same shots): strict EM of the clean and the noisy
version of each item, in both modes; the DiD of each model pair in each mode; and the RQ2 contrast
(canonical DiD - copy DiD, paired by item). Also how often a model writes the noisy ID as written
in canonical mode. Prints Markdown and writes it to <results>/summary_canonical.md.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from bytebench.analysis import load
from bytebench.stats import paired_bootstrap

TASK = "t1_identifiers"
ROLES = ["parent", "stage1", "final"]
PAIRS = [("parent", "final"), ("parent", "stage1"), ("stage1", "final")]
MODES = ["copy", "canonical"]


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + [
        "| " + " | ".join(str(x) for x in r) + " |" for r in rows
    ]


def fmt(e) -> str:
    return f"{e.value:+.3f} [{e.lo:+.3f}, {e.hi:+.3f}]"


def per_item(rows: list[dict], metric: str = "em_strict") -> dict:
    """values[(role, mode, block)][id] = (clean value, noisy value averaged over seeds)."""
    clean, noisy = defaultdict(dict), defaultdict(lambda: defaultdict(list))
    for r in rows:
        k = (r["role"], r["mode"], r["shots"])
        if r["perturbation"] == "clean":
            clean[k][r["id"]] = float(r[metric])
        else:
            noisy[k][r["id"]].append(float(r[metric]))
    return {k: {i: (clean[k][i], float(np.mean(v))) for i, v in d.items() if i in clean[k]} for k, d in noisy.items()}


def drops(values: dict, a: str, b: str, mode: str, block: str) -> tuple[list[str], np.ndarray] | None:
    """Items and per-item (a drop - b drop) for one mode and block (positive: b loses less)."""
    va, vb = values.get((a, mode, block)), values.get((b, mode, block))
    if not va or not vb:
        return None
    ids = sorted(set(va) & set(vb))
    return ids, np.array([(va[i][0] - va[i][1]) - (vb[i][0] - vb[i][1]) for i in ids])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/canonical_v2_pilot")
    ap.add_argument("--triplet", default="bolmo1b")
    args = ap.parse_args()
    rows = [r for r in load(Path(args.results) / TASK) if r["triplet"] == args.triplet and r.get("shots", "clean") != "clean"]
    values = per_item(rows)
    blocks = sorted({r["shots"] for r in rows})
    roles = [m for m in ROLES if any(r["role"] == m for r in rows)]
    out = [f"# Canonical mode v2: matched noisy shots ({args.triplet}, {len({r['id'] for r in rows})} items)", ""]

    for mode in MODES:
        lines = []
        for block in blocks:
            n = len(values.get((roles[0], mode, block), {}))
            cells = []
            for m in roles:
                v = values.get((m, mode, block), {})
                cells += [f"{np.mean([c for c, _ in v.values()]):.3f}", f"{np.mean([x for _, x in v.values()]):.3f}"] if v else ["–", "–"]
            lines.append([block, n] + cells)
        header = ["Noise (shots)", "Items"] + [f"{m} {c}" for m in roles for c in ("clean", "noisy")]
        out += [f"Strict EM, {mode} mode (clean and noisy version of the same items, same shots):", ""]
        out += table(header, lines) + [""]

    for a, b in PAIRS:
        if a not in roles or b not in roles:
            continue
        lines = []
        for block in blocks:
            cells = []
            per_mode = {}
            for mode in MODES:
                d = drops(values, a, b, mode, block)
                per_mode[mode] = d
                cells.append(fmt(paired_bootstrap(d[1])) if d else "–")
            c, k = per_mode["canonical"], per_mode["copy"]
            if c and k:
                ids = sorted(set(c[0]) & set(k[0]))
                dc = dict(zip(c[0], c[1]))
                dk = dict(zip(k[0], k[1]))
                cells.append(fmt(paired_bootstrap(np.array([dc[i] - dk[i] for i in ids]))))
            else:
                cells.append("–")
            lines.append([block] + cells)
        out += [f"DiD, {b} − {a} (positive: {b} loses less accuracy), and the RQ2 contrast "
                "(canonical DiD − copy DiD, paired by item; 95% bootstrap CI):", ""]
        out += table(["Noise (shots)", "Copy DiD", "Canonical DiD", "Canonical − copy"], lines) + [""]

    # Canonical mode: does the model write the ID as written (the noisy form) or the clean form?
    # The noisy ID is the copy-mode gold of the same draw.
    as_written = {(r["key"], r["shots"]): r["gold"] for r in rows if r["mode"] == "copy"}
    lines = []
    for block in blocks:
        cells = []
        for m in roles:
            rs = [r for r in rows if r["role"] == m and r["mode"] == "canonical" and r["shots"] == block
                  and r["perturbation"] != "clean" and as_written.get((r["key"], block), r["gold"]) != r["gold"]]
            n = sum(r["pred"] == as_written[(r["key"], block)] for r in rs)
            cells.append(f"{n / len(rs):.2f} ({len(rs)})" if rs else "–")
        lines.append([block] + cells)
    out += ["Canonical mode, noisy items whose ID the noise changed: share of answers that are the ID as "
            "written (noise not removed), and items:", ""]
    out += table(["Noise (shots)"] + roles, lines) + [""]

    text = "\n".join(out) + "\n"
    (Path(args.results) / "summary_canonical.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

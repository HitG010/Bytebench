"""Preregistered tests of canonical mode at 8B (RQ2), as in docs/preregistration_canonical_8b.md.

    python scripts/confirmatory_canonical_8b.py --results results/canonical_8b
    python scripts/confirmatory_canonical_8b.py --results results/canonical_v2_main --triplet bolmo1b \\
        --metric em_strict --pilot    # test of this script: must give the 1B values

The measures and tests of the frozen 1B script (scripts/confirmatory_canonical.py), with three changes:
parent and final only; items in sorted order, so the bootstrap does not depend on the hash seed of the
process; and a sensitivity check with whole carrier templates resampled.

- Primary (1 test): the RQ2 contrast, final - parent conditional retention, canonical - copy, pooled
  over the six primary noise types.
- Family S (6 tests, Holm): the same contrast for each primary noise type.
- Secondary: retention differences per mode; the punct_insert control; the DiD; EM per cell; answers
  that keep the noise in canonical mode; the values of the 1B run next to these values.

Writes confirmatory_canonical_8b.md next to the results.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from analyze_canonical import per_item
from confirmatory_canonical import CONTROL, PRIMARY, contrast, retention

from bytebench.analysis import load
from bytebench.schema import read_jsonl
from bytebench.specs import load_specs
from bytebench.stats import Estimate, cluster_bootstrap, holm, paired_bootstrap

TASK = "t1_identifiers"
ROLES = ["parent", "final"]
MAIN_RECORDS = 14_094  # prompts per model


def estimate(d: dict[str, float]) -> Estimate | None:
    ids = sorted(d)
    return paired_bootstrap(np.array([d[i] for i in ids])) if len(ids) > 1 else None


def clustered(d: dict[str, float], templates: dict[str, str]) -> Estimate | None:
    ids = sorted(d)
    return cluster_bootstrap(np.array([d[i] for i in ids]), [templates[i] for i in ids]) if len(ids) > 1 else None


def fmt(e: Estimate | None) -> str:
    return "–" if e is None else f"{e.value:+.3f} [{e.lo:+.3f}, {e.hi:+.3f}]"


def fmt_p(p: float) -> str:
    return "<0.0001" if p == 0 else f"{p:.3g}"  # 10,000 bootstrap resamples


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
        ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def design_check(rows: list[dict], triplet: str, pilot: bool) -> list[str]:
    problems = []
    roles = sorted({r["role"] for r in rows})
    if roles != sorted(ROLES):
        problems.append(f"roles {roles}")
    if sorted({r["mode"] for r in rows}) != ["canonical", "copy"]:
        problems.append("modes")
    if {r["shots"] for r in rows} != set(PRIMARY + [CONTROL]):
        problems.append(f"noise blocks {sorted({r['shots'] for r in rows})}")
    pinned = {s.role: s.revision for s in load_specs(triplets=[triplet])}
    if any(pinned[r["role"]] != r["revision"] for r in rows):
        problems.append("revisions are not the pinned ones")
    ids = sorted({r["id"] for r in rows})
    if ids[0] != "t1-01000" or ids[-1] != "t1-01899" or len(ids) != 900:
        problems.append(f"items {ids[0]}..{ids[-1]} ({len(ids)})")
    counts = Counter(r["role"] for r in rows)
    if not pilot:
        if set(counts.values()) != {MAIN_RECORDS}:
            problems.append(f"records per model {dict(counts)}")
        if {r.get("dtype") for r in rows} != {"float16"} or {r.get("n_gpus") for r in rows} != {2}:
            problems.append("not float16 on 2 GPUs")
    if len({(r["role"], r["key"], r["mode"], r["shots"]) for r in rows}) != len(rows):
        problems.append("duplicate records")
    status = "passed" if not problems else "FAILED: " + "; ".join(problems)
    return [f"Design check {status}. Records per model: {dict(counts)}.", ""]


def primary_lines(values: dict, templates: dict[str, str]) -> tuple[list[str], Estimate]:
    _, _, both = contrast(values, "parent", "final", PRIMARY)
    e, c = estimate(both), clustered(both, templates)
    return (["## Primary test", "",
             f"RQ2 contrast, final − parent, conditional retention, canonical − copy, pooled over the six primary "
             f"noise types: {fmt(e)}, n = {len(both)}, p = {fmt_p(e.p)}.",
             f"With template clusters: {fmt(c)}, p = {fmt_p(c.p)}.",
             "The prediction is supported if the estimate is negative and p < 0.05.", ""], e)


def family_s(values: dict, templates: dict[str, str]) -> list[list]:
    cells = {b: contrast(values, "parent", "final", [b])[2] for b in PRIMARY}
    items = {b: estimate(cells[b]) for b in PRIMARY}
    clusters = {b: clustered(cells[b], templates) for b in PRIMARY}
    p_i = holm([items[b].p if items[b] else 1.0 for b in PRIMARY])
    p_c = holm([clusters[b].p if clusters[b] else 1.0 for b in PRIMARY])
    return [[b, len(cells[b]), fmt(items[b]), fmt_p(pi), fmt(clusters[b]), fmt_p(pc)]
            for b, pi, pc in zip(PRIMARY, p_i, p_c)]


def per_mode(values: dict) -> list[list]:
    """Retention differences, final − parent, per noise type in each mode, and pooled."""
    lines = []
    for b in PRIMARY + [CONTROL]:
        lines.append([b] + [fmt(estimate(retention(values, "parent", "final", m, b))) for m in ("copy", "canonical")])
    copy, canon, _ = contrast(values, "parent", "final", PRIMARY)
    lines.append(["pooled (six)", fmt(estimate(copy)), fmt(estimate(canon))])
    return lines


def answers(rows: list[dict], metric: str) -> list[list]:
    """Canonical mode, draws that change the ID: the clean form (correct), the ID as written, or other."""
    written = {(r["key"], r["shots"]): r["gold"] for r in rows if r["mode"] == "copy"}
    lines = []
    for b in PRIMARY:
        for role in ROLES:
            c = Counter()
            for r in rows:
                if r["role"] == role and r["mode"] == "canonical" and r["shots"] == b and r["perturbation"] != "clean" \
                        and written[(r["key"], b)] != r["gold"]:
                    c["clean" if r[metric] else "written" if r["pred"] == written[(r["key"], b)] else "other"] += 1
            n = sum(c.values()) or 1
            lines.append([b, role, n, f"{c['clean'] / n:.3f}", f"{c['written'] / n:.3f}", f"{c['other'] / n:.3f}"])
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/canonical_8b")
    ap.add_argument("--triplet", default="bwen8b")
    ap.add_argument("--metric", default="em_nfc")
    ap.add_argument("--results-1b", default="results/canonical_v2_main", help="the 1B run, for the secondary comparison")
    ap.add_argument("--t1-data", default="data/processed/t1_canon_clean.jsonl", help="clean items (templates)")
    ap.add_argument("--out", default=None, help="default: confirmatory_canonical_8b.md in --results")
    ap.add_argument("--pilot", action="store_true", help="test of the script: skip the record-count and float16 checks")
    args = ap.parse_args()

    def records(folder: str, triplet: str) -> list[dict]:
        return [r for r in load(Path(folder) / TASK) if r["triplet"] == triplet and r["role"] in ROLES
                and r.get("shots", "clean") != "clean"]

    rows = records(args.results, args.triplet)
    templates = {r["id"]: r["meta"]["template"] for r in read_jsonl(Path(args.t1_data))}
    values = per_item(rows, args.metric)

    out = [f"# Canonical mode at 8B: preregistered tests ({args.results}, {args.triplet}, {args.metric})", ""]
    if args.pilot:
        out += ["**Test of the script: not a result of this run.**", ""]
    out += design_check(rows, args.triplet, args.pilot)
    lines, _ = primary_lines(values, templates)
    out += lines
    out += ["## Family S: contrast per noise type (Holm over 6)", ""]
    out += table(["Noise", "n", "Canonical − copy [95% CI]", "Holm p", "Template clusters", "Holm p"], family_s(values, templates))

    out += ["## Secondary (not confirmatory)", "", "Retention difference, final − parent:", ""]
    out += table(["Noise", "Copy", "Canonical"], per_mode(values))
    _, _, ctrl = contrast(values, "parent", "final", [CONTROL])
    out += [f"Control ({CONTROL}, the ID does not change), canonical − copy: {fmt(estimate(ctrl))}.", ""]
    if args.metric != "em_strict":
        strict = per_item(rows, "em_strict")
        out += [f"Primary contrast with strict EM: {fmt(estimate(contrast(strict, 'parent', 'final', PRIMARY)[2]))}.", ""]

    lines = []
    for b in PRIMARY + [CONTROL]:
        for mode in ("copy", "canonical"):
            vp, vf = values[("parent", mode, b)], values[("final", mode, b)]
            ids = sorted(vp.keys() & vf.keys())
            did = np.array([(vp[i][0] - vp[i][1]) - (vf[i][0] - vf[i][1]) for i in ids])
            lines.append([b, mode, len(ids), f"{np.mean([vp[i][0] for i in ids]):.3f} / {np.mean([vp[i][1] for i in ids]):.3f}",
                          f"{np.mean([vf[i][0] for i in ids]):.3f} / {np.mean([vf[i][1] for i in ids]):.3f}",
                          fmt(paired_bootstrap(did))])
    out += ["EM, clean / noisy (same items and shots), and the DiD final − parent:", ""]
    out += table(["Noise", "Mode", "Items", "Parent", "Final", "DiD"], lines)

    out += ["Canonical mode, draws that change the ID: share of answers:", ""]
    out += table(["Noise", "Model", "Draws", "Clean form", "As written", "Other"], answers(rows, args.metric))

    if Path(args.results_1b).exists() and args.triplet != "bolmo1b":
        rows_1b = records(args.results_1b, "bolmo1b")
        values_1b = per_item(rows_1b, "em_strict")
        lines_1b, _ = primary_lines(values_1b, templates)
        out += ["The same measures in the 1B run (strict EM; descriptive):", "", lines_1b[2], ""]
        out += table(["Noise", "Copy", "Canonical"], per_mode(values_1b))

    text = "\n".join(out) + "\n"
    (Path(args.out) if args.out else Path(args.results) / "confirmatory_canonical_8b.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

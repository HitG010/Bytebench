"""Intervention test of the repeat mechanism: count errors with forced patch boundaries.

    python scripts/analyze_forcing.py --natural results/runs_t1/results/runs --forced results/force_t1/results/runs
    python scripts/analyze_forcing.py --forced results/force_t1/results/runs results/force_split_t1/results/runs \
        --out results/force_split_t1/results/runs/summary.md

Compares Bolmo's own traces (scripts/trace_runs.py) with the traces under forced boundaries
(--boundaries parent_runs, flip_runs, parent, parent_runs_in, parent_runs_out) on the same runs,
and checks predictions 1-4 and 7-8 in docs/repeat_mechanism.md. Runs: 2 or more bytes, not at the end of the ID, grouped by Bolmo's own
input patching (same as the parent's tokens, or different), as in analyze_runs.py.
Prints Markdown and writes it to --out (default: <first forced folder>/summary.md).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from analyze_runs import _mh_difference, kind, table

from bytebench.repeats import Run, byte_runs, run_outcome

CONDITIONS = ["own", "parent_runs", "flip_runs", "parent", "parent_runs_in", "parent_runs_out"]
GROUPS = [(True, "same"), (False, "different")]


def load(path: Path) -> dict[str, dict]:
    return {json.loads(line)["key"]: json.loads(line) for line in open(path)} if path.exists() else {}


def run_rows(traces: dict[str, dict], parent: dict[str, dict]) -> list[dict]:
    """One row per run: own patching group, stratum, and the outcome under each condition."""
    rows = []
    for k, own in traces["own"].items():
        if any(k not in traces[c] for c in traces):
            continue
        data = own["gold"].encode("utf-8")
        p_ends = parent[k]["input_unit_ends"]
        for run in byte_runs(own["gold"], min_len=2):
            if run.end >= len(data):
                continue
            shifted = Run(run.start + 1, run.end + 1, run.byte)  # the continuation starts with a space
            outcome = {c: run_outcome(t[k]["trace"], shifted, data[run.end]) for c, t in traces.items()}
            region = slice(run.start, run.end + 1)
            rows.append({
                "item": own["id"],
                "cell": own["perturbation"],
                "kind": kind(run.byte),
                "stratum": (kind(run.byte), min(run.length, 4)),
                "same": own["input_unit_ends"][region] == p_ends[region],
                "forced_as_parent": {c: t[k]["input_unit_ends"][region] == p_ends[region] for c, t in traces.items()},
                "err": {c: o in ("short", "long") for c, o in outcome.items()},
                "miss": {c: o != "ok" for c, o in outcome.items()},
            })
    return rows


def boot(rows: list[dict], stat, n_boot: int = 2000, seed: int = 0) -> tuple[float | None, float, float]:
    """Estimate and 95% item bootstrap CI of ``stat(rows)``."""
    by_item = defaultdict(list)
    for r in rows:
        by_item[r["item"]].append(r)
    items = sorted(by_item)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        v = stat([r for i in rng.integers(0, len(items), len(items)) for r in by_item[items[i]]])
        if v is not None:
            vals.append(v)
    if not vals:
        return stat(rows), float("nan"), float("nan")
    return stat(rows), float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def paired(group: bool, a: str, b: str, key: str = "err"):
    """Mean change (condition a - condition b) over the runs of one own-patching group."""
    def stat(rows):
        sel = [r[key][a] - r[key][b] for r in rows if r["same"] == group]
        return sum(sel) / len(sel) if sel else None
    return stat


def mh(cond: str):
    """Stratified difference in count errors (different - same own patching) under one condition."""
    return lambda rows: _mh_difference([(r["stratum"], r["same"], r["err"][cond], r["item"]) for r in rows])


def fmt(est, lo, hi) -> str:
    return f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]" if est is not None else "–"


def analyze(model: str, traces: dict[str, dict], parent: dict[str, dict]) -> list[str]:
    rows = run_rows(traces, parent)
    conds = [c for c in CONDITIONS if c in traces]
    out = [f"## {model}", "", f"Items in all conditions: {len({r['item'] for r in rows})}; runs: {len(rows)}.", ""]

    # Check: the forced input patching of each run is the parent's (parent_runs, parent) or not (flip_runs).
    lines = []
    for c in conds:
        n = sum(r["forced_as_parent"][c] for r in rows)
        lines.append([c, f"{n} of {len(rows)}"])
    out += ["Check: runs whose input patching (run + next byte) is the same as the parent's tokens:", ""]
    out += table(["Condition", "Runs"], lines) + [""]

    for key, label in [("err", "Count errors (short + long)"), ("miss", "Any miss at the run")]:
        lines = []
        for group, name in GROUPS:
            sel = [r for r in rows if r["same"] == group]
            lines.append([name, len(sel)] + [f"{sum(r[key][c] for r in sel) / len(sel):.3f}" if sel else "–" for c in conds])
        out += [f"{label}, by Bolmo's own input patching of the run:", ""]
        out += table(["Own patching", "Runs"] + conds, lines) + [""]

    lines = []
    for group, name in GROUPS:
        for a, b in [("parent_runs", "own"), ("flip_runs", "parent_runs"), ("parent", "parent_runs"),
                     ("parent_runs_in", "own"), ("parent_runs_out", "own"), ("parent_runs_in", "parent_runs_out")]:
            if a in traces and b in traces:
                lines.append([name, f"{a} − {b}", fmt(*boot(rows, paired(group, a, b))),
                              fmt(*boot(rows, paired(group, a, b, "miss")))])
    out += ["Paired change in count errors and in any miss (same runs, 95% item bootstrap CI):", ""]
    out += table(["Own patching", "Change", "Count errors", "Any miss"], lines) + [""]

    lines = [[c, fmt(*boot(rows, mh(c)))] for c in conds]
    out += ["Count errors, different − same own patching, stratified by character type and run length:", ""]
    out += table(["Condition", "Difference"], lines) + [""]

    # Which runs change: own count error -> no count error under parent_runs, and the reverse.
    if "parent_runs" in traces:
        lines = []
        for group, name in GROUPS:
            for k in ["digit", "letter", "space", "symbol"]:
                sel = [r for r in rows if r["same"] == group and r["kind"] == k]
                if sel:
                    fixed = sum(r["err"]["own"] and not r["err"]["parent_runs"] for r in sel)
                    broken = sum(r["err"]["parent_runs"] and not r["err"]["own"] for r in sel)
                    lines.append([name, k, len(sel), f"{sum(r['err']['own'] for r in sel) / len(sel):.3f}",
                                  f"{sum(r['err']['parent_runs'] for r in sel) / len(sel):.3f}", fixed, broken])
        out += ["Count errors by character type, own against parent_runs (fixed: error only with own "
                "boundaries; new: error only with parent_runs):", ""]
        out += table(["Own patching", "Character", "Runs", "own", "parent_runs", "Fixed", "New"], lines) + [""]

    # Items: teacher-forced exact match (every gold byte is the greedy byte).
    lines = []
    for cell in ["repeat", "clean"]:
        keys = [k for k, t in traces["own"].items() if t["perturbation"] == cell and all(k in traces[c] for c in conds)]
        if keys:
            lines.append([cell, len(keys)] + [f"{sum(all(traces[c][k]['trace']['hit']) for k in keys) / len(keys):.3f}" for c in conds]
                         + [f"{sum(all(parent[k]['trace']['hit']) for k in keys) / len(keys):.3f}"])
    out += ["Teacher-forced exact match (all items, not only items with runs):", ""]
    out += table(["Cell", "Items"] + conds + ["parent model"], lines) + [""]

    out += predictions(rows, traces)
    out += split_predictions(rows, traces)
    return out


def predictions(rows: list[dict], traces: dict) -> list[str]:
    need = {"own", "parent_runs", "flip_runs", "parent"}
    if not need <= set(traces):
        return ["Predictions: not all conditions are present.", ""]
    p1_drop = boot(rows, paired(False, "own", "parent_runs"))
    mh_own, mh_forced = mh("own")(rows), mh("parent_runs")(rows)
    p2 = paired(True, "parent_runs", "own")(rows)
    p3 = boot(rows, paired(True, "flip_runs", "parent_runs"))
    p4 = [boot(rows, paired(g, "parent", "parent_runs")) for g in (False, True)]
    verdict = lambda ok: "supported" if ok else "not supported"  # noqa: E731
    return [
        "Predictions (docs/repeat_mechanism.md):", "",
        f"1. parent_runs lowers count errors on runs with different own patching: decrease {fmt(*p1_drop)}; "
        f"stratified difference {mh_own:+.3f} → {mh_forced:+.3f}. "
        f"**{verdict(p1_drop[1] > 0 and mh_forced < 0.5 * mh_own)}**",
        f"2. parent_runs changes count errors by less than 0.02 on runs with the same own patching: "
        f"{p2:+.3f}. **{verdict(abs(p2) < 0.02)}**",
        f"3. flip_runs gives more count errors than parent_runs on runs with the same own patching: "
        f"{fmt(*p3)}. **{verdict(p3[1] > 0)}**",
        f"4. parent is similar to parent_runs (paired difference; different / same own patching): "
        f"{fmt(*p4[0])} / {fmt(*p4[1])}. **{verdict(all(lo <= 0 <= hi for _, lo, hi in p4))}** "
        "(rule: both CIs include 0)",
        "",
    ]


def split_predictions(rows: list[dict], traces: dict) -> list[str]:
    """Predictions 7 and 8: input-only and output-only forcing (final model; Stage 1 for comparison)."""
    if not {"own", "parent_runs_in", "parent_runs_out"} <= set(traces):
        return []
    out_drop = boot(rows, paired(False, "own", "parent_runs_out"))
    in_vs_out = boot(rows, paired(False, "parent_runs_in", "parent_runs_out"))
    verdict = lambda ok: "supported" if ok else "not supported"  # noqa: E731
    return [
        "Predictions 7-8 (docs/repeat_mechanism.md), runs with different own patching:", "",
        f"7. parent_runs_out lowers count errors: decrease {fmt(*out_drop)}. **{verdict(out_drop[1] > 0)}**",
        f"8. parent_runs_in leaves more count errors than parent_runs_out: {fmt(*in_vs_out)}. "
        f"**{verdict(in_vs_out[1] > 0)}**",
        "",
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--natural", default="results/runs_t1/results/runs")
    ap.add_argument("--forced", nargs="+", default=["results/force_t1/results/runs"], help="folders with forced traces")
    ap.add_argument("--out", default=None, help="default: <first forced folder>/summary.md")
    ap.add_argument("--triplet", default="bolmo1b")
    args = ap.parse_args()

    natural, forced = Path(args.natural), [Path(f) for f in args.forced]
    parent = load(natural / f"{args.triplet}-parent.jsonl")
    lines = ["# Intervention test: forced patch boundaries (T1 main run, Bolmo-1B set)", ""]
    for role in ["final", "stage1"]:
        traces = {"own": load(natural / f"{args.triplet}-{role}.jsonl")}
        for c in CONDITIONS[1:]:
            for folder in forced:
                t = load(folder / f"{args.triplet}-{role}.{c}.jsonl")
                if t:
                    traces[c] = t
        if len(traces) > 1:
            lines += analyze(f"{args.triplet}-{role}", traces, parent)
    text = "\n".join(lines) + "\n"
    out = Path(args.out) if args.out else forced[0] / "summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()

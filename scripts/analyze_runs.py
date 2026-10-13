"""Summarize how the models copy runs of one repeated character (repeat mechanism).

    python scripts/analyze_runs.py --traces results/runs_t1/results/runs

Part 1 uses only the main-run outputs (free generation). Part 2 uses the traces of
scripts/trace_runs.py (forced decoding and patch boundaries). Prints Markdown tables and writes
them to <traces>/summary.md.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from bytebench.repeats import Run, byte_runs, flags_patching, miscounts, run_outcome, run_patching
from bytebench.schema import load_examples

ROLES = ["parent", "stage1", "final"]


def kind(byte: int) -> str:
    ch = chr(byte)
    return "digit" if ch.isdigit() else "letter" if ch.isalpha() else "space" if ch == " " else "symbol"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + [
        "| " + " | ".join(str(x) for x in r) + " |" for r in rows
    ]


def pct(c: Counter, keys, total=None) -> str:
    n = total if total is not None else sum(c.values())
    return f"{sum(c[k] for k in keys) / n:.2f}" if n else "–"


def noise_runs(clean: str, noisy: str) -> list[bool] | None:
    """For each run of ``noisy``: True if the repeat noise made it longer than in ``clean``."""
    a, b = byte_runs(clean), byte_runs(noisy)
    if [r.byte for r in a] != [r.byte for r in b]:
        return None
    return [y.length > x.length for x, y in zip(a, b)]


def part1(main_dir: Path, clean_span: dict[str, str]) -> list[str]:
    out = ["## 1. Free generation (main run)", ""]
    rows = {m: [json.loads(l) for l in open(main_dir / f"bolmo1b-{m}.jsonl")] for m in ROLES}

    lines = []
    for m in ROLES:
        for cell in ["clean", "repeat"]:
            acc = defaultdict(list)
            for r in rows[m]:
                if r["perturbation"] == cell:
                    longest = max((x.length for x in byte_runs(r["gold"])), default=0)
                    acc[min(longest, 5)].append(r["em_strict"])
            lines.append([m, cell] + [f"{sum(acc[k]) / len(acc[k]):.2f} ({len(acc[k])})" if acc[k] else "–" for k in range(1, 6)])
    out += ["Strict EM by the longest run in the gold (n in brackets):", ""]
    out += table(["Model", "Cell", "1", "2", "3", "4", "5+"], lines) + [""]

    lines = []
    for m in ROLES:
        for cell in ["clean", "repeat"]:
            stat, undo, kinds, n_items = Counter(), Counter(), Counter(), 0
            for r in rows[m]:
                if r["perturbation"] != cell or r["em_strict"]:
                    continue
                if not miscounts(r["gold"], r["pred"]):
                    continue
                n_items += 1
                for g, p in zip(byte_runs(r["gold"]), byte_runs(r["pred"])):
                    if g.length != p.length:
                        stat["short" if p.length < g.length else "long"] += 1
                        kinds[kind(g.byte)] += 1
                if cell == "repeat":
                    # Did the model write the run with its length before the noise?
                    lengths = [x.length for x in byte_runs(clean_span[r["id"]])]
                    noisy = byte_runs(r["gold"])
                    pred = byte_runs(r["pred"])
                    if len(lengths) == len(noisy):
                        for c, g, p in zip(lengths, noisy, pred):
                            if g.length != p.length:
                                undo["clean length" if p.length == c else "other length"] += 1
            lines.append([m, cell, n_items, stat["short"], stat["long"],
                          ", ".join(f"{k} {v}" for k, v in kinds.most_common()) or "–",
                          f"{undo['clean length']} of {sum(undo.values())}" if cell == "repeat" else "–"])
    out += ["Wrong answers whose only error is the length of one or more runs:", ""]
    out += table(["Model", "Cell", "Items", "Runs too short", "Runs too long", "Character types",
                  "Written with the length before the noise"], lines)
    return out + [""]


def part2(trace_dir: Path, main_dir: Path, clean_span: dict[str, str]) -> list[str]:
    out = ["## 2. Forced decoding and patches (traces)", ""]
    traces = {}
    for m in ROLES:
        p = trace_dir / f"bolmo1b-{m}.jsonl"
        if p.exists():
            traces[m] = {json.loads(l)["key"]: json.loads(l) for l in open(p)}
    if not traces:
        return out + ["No traces found.", ""]

    # Check: the trace must give the same tf_em as the main run (same computation).
    lines = []
    for m, tr in traces.items():
        main = {}
        for l in open(main_dir / f"bolmo1b-{m}.jsonl"):
            r = json.loads(l)
            main[r["key"]] = r.get("tf_em")
        same = sum(all(t["trace"]["hit"]) == main.get(k) for k, t in tr.items())
        lines.append([m, len(tr), f"{same} ({same / len(tr):.3f})"])
    out += ["Check: tf_em from the trace is the same as in the main run:", ""]
    out += table(["Model", "Items", "Same tf_em"], lines) + [""]

    # Outcome of each run (length >= 2) under forced decoding.
    by_len, by_unit, by_noise, by_kind = (defaultdict(Counter) for _ in range(4))
    for m, tr in traces.items():
        for t in tr.values():
            gold, trace = t["gold"], t["trace"]
            runs = byte_runs(gold)
            lengthened = noise_runs(clean_span[t["id"]], gold) if t["perturbation"] == "repeat" else [False] * len(runs)
            data = gold.encode("utf-8")
            for j, run in enumerate(runs):
                if run.length < 2:
                    continue
                shifted = Run(run.start + 1, run.end + 1, run.byte)  # the continuation starts with a space
                after = data[run.end] if run.end < len(data) else None
                outcome = run_outcome(trace, shifted, after)
                n_units, most = run_patching(trace["units"], trace["patch_end"], shifted)
                by_len[(m, t["perturbation"], min(run.length, 5))][outcome] += 1
                by_unit[(m, min(most, 4))][outcome] += 1
                by_kind[(m, kind(run.byte))][outcome] += 1
                if t["perturbation"] == "repeat" and lengthened is not None:
                    by_noise[(m, "lengthened" if lengthened[j] else "natural", min(run.length, 4))][outcome] += 1

    lines = []
    for m in traces:
        for cell in ["clean", "repeat"]:
            for L in range(2, 6):
                c = by_len[(m, cell, L)]
                if c:
                    lines.append([m, cell, f"{L}{'+' if L == 5 else ''}", sum(c.values()), pct(c, ["short"]), pct(c, ["long"]), pct(c, ["other"])])
    out += ["Outcome of each run of 2 or more bytes (share of runs). Short: greedy decoding leaves the run early. "
            "Long: it repeats the byte once more.", ""]
    out += table(["Model", "Cell", "Run length", "Runs", "Short", "Long", "Other miss"], lines) + [""]

    lines = []
    for m in traces:
        for most in range(1, 5):
            c = by_unit[(m, most)]
            if c:
                lines.append([m, f"{most}{'+' if most == 4 else ''}", sum(c.values()), pct(c, ["short", "long"])])
    out += ["Count errors (short + long) by the largest number of run bytes in one unit "
            "(byte models: one patch chosen by the decoder; parent: one token):", ""]
    out += table(["Model", "Run bytes in one unit", "Runs", "Count errors"], lines) + [""]

    lines = []
    for m in traces:
        for origin in ["natural", "lengthened"]:
            for L in range(2, 5):
                c = by_noise[(m, origin, L)]
                if c:
                    lines.append([m, origin, f"{L}{'+' if L == 4 else ''}", sum(c.values()), pct(c, ["short"]), pct(c, ["long"])])
    out += ["Repeat cell: runs that the noise made longer, against runs of the same length that were already in the clean ID:", ""]
    out += table(["Model", "Run", "Length", "Runs", "Short", "Long"], lines) + [""]

    lines = []
    for m in traces:
        for k in ["digit", "letter", "symbol", "space"]:
            c = by_kind[(m, k)]
            if c:
                lines.append([m, k, sum(c.values()), pct(c, ["short", "long"]), pct(c, ["other"])])
    out += ["Count errors by character type (runs of 2 or more):", ""]
    out += table(["Model", "Character", "Runs", "Count errors", "Other miss"], lines) + [""]

    # Do Bolmo's patches follow the parent's tokens?
    if "parent" in traces:
        lines = []
        for m in [x for x in traces if x != "parent"]:
            same_in = same_out = n_in = n_out = items_in = items_out = 0
            for k, t in traces[m].items():
                p = traces["parent"].get(k)
                if p is None:
                    continue
                a, b = t["input_unit_ends"][:-1], p["input_unit_ends"][:-1]  # last byte: lookahead
                same_in += sum(x == y for x, y in zip(a, b))
                n_in += len(a)
                items_in += a == b
                pe = [False] * (len(t["continuation"].encode("utf-8")))
                for (s, e) in p["trace"]["units"]:
                    pe[e - 1] = True
                same_out += sum(x == y for x, y in zip(t["trace"]["patch_end"], pe))
                n_out += len(pe)
                items_out += t["trace"]["patch_end"] == pe
            n_items = len(traces[m])
            lines.append([m, f"{same_in / n_in:.3f}", f"{items_in / n_items:.3f}", f"{same_out / n_out:.3f}", f"{items_out / n_items:.3f}"])
        out += ["Agreement of Bolmo patch ends with parent token ends (per byte, and whole items):", ""]
        out += table(["Model", "Input: bytes", "Input: items", "Output: bytes", "Output: items"], lines) + [""]

        for m in [x for x in traces if x != "parent"]:
            out += input_patching_effect(traces[m], traces["parent"], m)

        # Input side: how many units hold a run of the ID in the prompt.
        lines = []
        for m, tr in traces.items():
            stat = defaultdict(Counter)
            for t in tr.values():
                for run in byte_runs(t["gold"], min_len=2):
                    n, most = flags_patching(t["input_unit_ends"], run)
                    stat[min(run.length, 5)][most] += 1
            for L in sorted(stat):
                c = stat[L]
                lines.append([m, f"{L}{'+' if L == 5 else ''}", sum(c.values()),
                              ", ".join(f"{k}: {v}" for k, v in sorted(c.items()))])
        out += ["Input side: largest number of run bytes in one unit, by run length (counts):", ""]
        out += table(["Model", "Run length", "Runs", "Run bytes in one unit: runs"], lines) + [""]
    return out


def _mh_difference(rows: list[tuple]) -> float | None:
    """Mantel-Haenszel risk difference (patching differs - same) over (character type, length) strata."""
    strata = defaultdict(lambda: {True: [0, 0], False: [0, 0]})
    for stratum, same, err, _ in rows:
        strata[stratum][same][0] += err
        strata[stratum][same][1] += 1
    num = den = 0.0
    for v in strata.values():
        (e_same, n_same), (e_diff, n_diff) = v[True], v[False]
        if n_same and n_diff:
            w = n_same * n_diff / (n_same + n_diff)
            num += w * (e_diff / n_diff - e_same / n_same)
            den += w
    return num / den if den else None


def input_patching_effect(trace: dict, parent: dict, model: str, n_boot: int = 2000) -> list[str]:
    """Count errors when the prefill patching of a run differs from the parent's tokens, or not.

    The prefill patches are fixed before the model writes anything. Runs at the end of the ID are
    left out, because their last boundary depends on the next byte. The difference is stratified
    by character type and run length (Mantel-Haenszel) with an item bootstrap CI.
    """
    import numpy as np

    rows = []
    for k, t in trace.items():
        data = t["gold"].encode("utf-8")
        p_ends = parent[k]["input_unit_ends"]
        for run in byte_runs(t["gold"], min_len=2):
            if run.end >= len(data):
                continue
            shifted = Run(run.start + 1, run.end + 1, run.byte)
            err = run_outcome(t["trace"], shifted, data[run.end]) in ("short", "long")
            same = t["input_unit_ends"][run.start : run.end + 1] == p_ends[run.start : run.end + 1]
            rows.append(((kind(run.byte), min(run.length, 4)), same, err, t["id"]))
    lines = []
    for label, same in [("same as the parent's tokens", True), ("differs", False)]:
        sel = [r for r in rows if r[1] == same]
        lines.append([model, label, len(sel), f"{sum(r[2] for r in sel) / len(sel):.3f}" if sel else "–"])
    by_item = defaultdict(list)
    for r in rows:
        by_item[r[3]].append(r)
    items = sorted(by_item)
    rng = np.random.default_rng(0)
    boot = [_mh_difference([r for i in rng.integers(0, len(items), len(items)) for r in by_item[items[i]]])
            for _ in range(n_boot)]
    boot = [b for b in boot if b is not None]
    est = _mh_difference(rows)
    text = [f"Input-side patching of each run (prefill, before any output) and count errors, {model}:", ""]
    text += table(["Model", "Patching of the run", "Runs", "Count errors"], lines) + [""]
    if est is not None and boot:
        text += [f"Difference (differs - same), stratified by character type and run length: {est:+.3f} "
                 f"[{np.quantile(boot, 0.025):+.3f}, {np.quantile(boot, 0.975):+.3f}] (95% item bootstrap CI).", ""]
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="results/runs_t1/results/runs")
    ap.add_argument("--main", default="results/main_t1/results/main/t1_identifiers")
    ap.add_argument("--clean", default="data/processed/t1_identifiers.jsonl")
    args = ap.parse_args()

    clean_span = {ex.id: ex.span for ex in load_examples(args.clean)}
    lines = ["# Runs of one repeated character (T1 main run, Bolmo-1B set)", ""]
    lines += part1(Path(args.main), clean_span)
    lines += part2(Path(args.traces), Path(args.main), clean_span)
    text = "\n".join(lines) + "\n"
    Path(args.traces).mkdir(parents=True, exist_ok=True)
    (Path(args.traces) / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

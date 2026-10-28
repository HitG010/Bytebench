"""Secondary (not confirmatory) analyses of the Bwen-8B main runs, as in section 9 of
docs/preregistration_8b.md.

    python scripts/secondary_8b.py --task t1 --results results/main_8b \\
        --results-1b results/main_t1/results/main --smoke results/smoke_8b
    python scripts/secondary_8b.py --task t2 --results results/main_8b \\
        --results-1b results/t2_main --other results/main_8b --smoke results/smoke_8b

Writes secondary_8b.md in the task folder of --results (or to --out). The p-values are Holm-corrected
within a family where a table repeats the confirmatory families; there is no correction over the
tables of this file.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bytebench.analysis import comparisons, failure_type, load
from bytebench.stats import holm, paired_bootstrap
from confirmatory_8b import FAMILIES, INVISIBLE, PREDICTED, TASKS, verdict

ROLES = ["parent", "stage1", "final"]
METRICS = ["em_nfc", "em_strict", "em_norm", "contains"]
PRECOMPOSED = {chr(c) for c in range(0x0958, 0x0960)}  # क़ … य़ (NFC composition exclusions)
FOLDERS = {"t1": "t1_identifiers", "t2": "t2_devanagari"}


def _rows(results: str, folder: str, triplet: str) -> list[dict]:
    rows = [r for r in load(Path(results) / folder) if r["triplet"] == triplet and r["mode"] == "copy"
            and r.get("shots", "clean") == "clean"]
    for r in rows:
        r["tf_em_f"] = float(r["tf_em"]) if "tf_em" in r else float("nan")
    return rows


def _fmt(x: float | None, ci: tuple | None = None) -> str:
    if x is None:
        return "–"
    return f"{x:+.3f}" + (f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "")


def _p(p: float | None) -> str:
    return "–" if p is None else ("<0.0001" if p == 0 else f"{p:.3g}")


def families(rows: list[dict], metric: str, skip: set[str]) -> dict[str, dict[str, tuple]]:
    """{family: {noise: (estimate, lo, hi, n, Holm p)}}, Holm within each family as in the main tests."""
    comp = [c for c in comparisons(rows, metric) if c["mode"] == "copy" and c["perturbation"] not in skip]
    out = {}
    for fam, (a, b, val, pkey, _) in FAMILIES.items():
        sel = [c for c in comp if c["a"] == a and c["b"] == b and c[pkey] is not None]
        lo, hi, n = ("did_lo", "did_hi", "n") if val == "did" else ("ret_lo", "ret_hi", "ret_n")
        out[fam] = {c["perturbation"]: (c[val], c[lo], c[hi], c[n], p)
                    for c, p in zip(sel, holm([c[pkey] for c in sel]))}
    return out


def _by_role(rows: list[dict]) -> dict[str, list[dict]]:
    out = defaultdict(list)
    for r in rows:
        out[r["role"]].append(r)
    return out


def clean_table(rows: list[dict]) -> list[str]:
    lines = ["| Model | n | NFC EM | Strict EM | tf_em | tf_em = NFC EM | Gold bits per byte | tf_stop |",
             "|---|---|---|---|---|---|---|---|"]
    for role, rs in sorted(_by_role([r for r in rows if r["perturbation"] == "clean"]).items(),
                           key=lambda kv: ROLES.index(kv[0])):
        agree = np.mean([float(r["tf_em"]) == r["em_nfc"] for r in rs])
        stop = f"{np.mean([float(r['tf_stop']) for r in rs]):.3f}" if rs[0]["kind"] == "byte" else "– (subword)"
        lines.append(f"| {role} | {len(rs)} | {np.mean([r['em_nfc'] for r in rs]):.3f} | "
                     f"{np.mean([r['em_strict'] for r in rs]):.3f} | {np.mean([r['tf_em_f'] for r in rs]):.3f} | "
                     f"{agree:.3f} | {np.mean([r['gold_bpb'] for r in rs]):.3f} | {stop} |")
    return lines


def metric_tables(rows: list[dict], task: str, skip: set[str]) -> list[str]:
    res = {m: families(rows, m, skip) for m in METRICS + ["tf_em_f"]}
    lines = []
    for fam, (_, _, _, _, label) in FAMILIES.items():
        lines += [f"Family {fam}: {label}. Estimate (Holm p within the family); * = Holm p < 0.05.", "",
                  "| Noise type | Prediction | " + " | ".join(METRICS + ["tf_em"]) + " |",
                  "|---|---|" + "---|" * (len(METRICS) + 1)]
        for noise in sorted(res["em_nfc"][fam]):
            sign = {1: "> 0", -1: "< 0", None: "none"}[PREDICTED[task][fam].get(noise)]
            cells = []
            for m in METRICS + ["tf_em_f"]:
                v = res[m][fam].get(noise)
                cells.append("–" if v is None or v[0] is None else
                             f"{v[0]:+.3f}{'*' if v[4] < 0.05 else ''} ({_p(v[4])})")
            lines.append(f"| {noise} | {sign} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["Verdicts per metric (supported / predicted; significant against the prediction):", ""]
    for m in METRICS + ["tf_em_f"]:
        sup = opp = n = 0
        for fam in FAMILIES:
            for noise, v in res[m][fam].items():
                if PREDICTED[task][fam].get(noise) is None or v[0] is None:
                    continue
                n += 1
                vd = verdict(task, fam, noise, v[0], v[4])
                sup += vd == "supported"
                opp += vd.startswith("OPPOSITE")
        lines.append(f"- {m.replace('_f', '')}: {sup} / {n} supported; {opp} opposite")
    return lines


def nfc_only_errors(rows: list[dict]) -> list[str]:
    lines = ["| Noise type | " + " | ".join(ROLES) + " |", "|---|" + "---|" * len(ROLES)]
    cnt, tot = Counter(), Counter()
    for r in rows:
        tot[(r["perturbation"], r["role"])] += 1
        cnt[(r["perturbation"], r["role"])] += r["em_strict"] == 0 and r["em_nfc"] == 1
    for p in sorted({r["perturbation"] for r in rows}):
        lines.append(f"| {p} | " + " | ".join(f"{cnt[(p, ro)]} of {tot[(p, ro)]}" for ro in ROLES) + " |")
    return lines


def _clean(rows: list[dict]) -> dict[tuple, dict]:
    return {(r["role"], r["id"]): r for r in rows if r["perturbation"] == "clean"}


def gold_scoring(rows: list[dict]) -> list[str]:
    """Change in gold bits per byte from clean to noisy, per item (draws averaged)."""
    clean = _clean(rows)
    delta: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["perturbation"] != "clean":
            delta[(r["perturbation"], r["role"])][r["id"]].append(r["gold_bpb"] - clean[(r["role"], r["id"])]["gold_bpb"])
    lines = ["| Noise type | n | Parent | Stage 1 | Final | Parent − final [95% CI] |", "|---|---|---|---|---|---|"]
    for p in sorted({k[0] for k in delta}):
        per = {ro: {i: np.mean(v) for i, v in delta[(p, ro)].items()} for ro in ROLES}
        ids = sorted(set(per["parent"]) & set(per["final"]))
        est = paired_bootstrap(np.array([per["parent"][i] - per["final"][i] for i in ids]))
        lines.append(f"| {p} | {len(ids)} | " + " | ".join(f"{np.mean(list(per[ro].values())):+.3f}" for ro in ROLES)
                     + f" | {_fmt(est.value, (est.lo, est.hi))} |")
    lines += ["", "tf_stop of the byte models (share of prompts where the model stops after the gold):", "",
              "| Noise type | Stage 1 | Final |", "|---|---|---|"]
    stop = defaultdict(list)
    for r in rows:
        if r["kind"] == "byte":
            stop[(r["perturbation"], r["role"])].append(float(r["tf_stop"]))
    for p in sorted({k[0] for k in stop}):
        lines.append(f"| {p} | {np.mean(stop[(p, 'stage1')]):.3f} | {np.mean(stop[(p, 'final')]):.3f} |")
    return lines


def failure_tables(rows: list[dict]) -> list[str]:
    kinds = ["normalized", "overrun", "contains_gold", "truncated", "dropped_prefix", "format_only", "near_miss",
             "empty", "other"]
    cnt: dict[tuple, Counter] = defaultdict(Counter)
    for r in rows:
        # NFC exact match decides "correct"; the other types are those of the 1B reports.
        cnt[(r["perturbation"], r["role"])]["correct" if r["em_nfc"] else failure_type(r, r.get("canonical"))] += 1
    lines = ["Wrong answers (NFC exact match) by failure type. normalized = the model wrote the clean form.", "",
             "| Noise type | Model | Wrong | " + " | ".join(kinds) + " |", "|---|---|---|" + "---|" * len(kinds)]
    for p in sorted({k[0] for k in cnt}):
        for ro in ROLES:
            c = cnt[(p, ro)]
            wrong = sum(c.values()) - c["correct"]
            lines.append(f"| {p} | {ro} | {wrong} | " + " | ".join(str(c[k]) for k in kinds) + " |")
    return lines


def lost_gained(rows: list[dict]) -> list[str]:
    """Per noise type and model: clean right → noisy wrong (lost) and the reverse (gained), by draw.
    For the final model's losses: on how many items Stage 1 is wrong when clean."""
    clean = _clean(rows)
    lines = ["| Noise type | Draws | Parent lost / gained | Stage 1 lost / gained | Final lost / gained | "
             "Final losses where Stage 1 is wrong when clean |", "|---|---|---|---|---|---|"]
    for p in sorted({r["perturbation"] for r in rows} - {"clean"}):
        cells, n, fl = [], 0, []
        for ro in ROLES:
            d = [r for r in rows if r["role"] == ro and r["perturbation"] == p]
            n = len(d)
            lost = [r for r in d if clean[(ro, r["id"])]["em_nfc"] == 1 and r["em_nfc"] == 0]
            gained = sum(clean[(ro, r["id"])]["em_nfc"] == 0 and r["em_nfc"] == 1 for r in d)
            cells.append(f"{len(lost)} / {gained}")
            if ro == "final":
                fl = lost
        on_s1 = sum(clean[("stage1", r["id"])]["em_nfc"] == 0 for r in fl)
        lines.append(f"| {p} | {n} | " + " | ".join(cells) + f" | {on_s1} of {len(fl)} |")
    return lines


def input_and_time(rows: list[dict]) -> list[str]:
    clean = _clean(rows)
    lines = ["Context length on noisy draws relative to the same items when clean (sums over draws):", "",
             "| Noise type | Bytes | Parent tokens | Byte-model units |", "|---|---|---|---|"]
    for p in sorted({r["perturbation"] for r in rows} - {"clean"}):
        out = []
        for ro, key in [("parent", "context_bytes"), ("parent", "context_units"), ("final", "context_units")]:
            d = [r for r in rows if r["role"] == ro and r["perturbation"] == p]
            out.append(sum(r[key] for r in d) / sum(clean[(ro, r["id"])][key] for r in d))
        lines.append(f"| {p} | " + " | ".join(f"×{x:.3f}" for x in out) + " |")
    par = [r for r in rows if r["role"] == "parent" and r["perturbation"] == "clean"]
    lines += ["", f"Clean context: {sum(r['context_bytes'] for r in par) / sum(r['context_units'] for r in par):.2f} "
              "bytes per parent token.", "",
              "| Model | Seconds per prompt (all records) | ms per 100 prompt bytes (clean) | Prompt bytes (clean, mean) |",
              "|---|---|---|---|"]
    for ro in ROLES:
        d = [r for r in rows if r["role"] == ro]
        c = [r for r in d if r["perturbation"] == "clean"]
        lines.append(f"| {ro} | {np.mean([r['batch_seconds'] / r['batch_size'] for r in d]):.2f} | "
                     f"{1e5 * np.mean([r['batch_seconds'] / r['batch_size'] / r['prompt_bytes'] for r in c]):.0f} | "
                     f"{np.mean([r['prompt_bytes'] for r in c]):.0f} |")
    return lines


def compare_1b(rows8: list[dict], rows1: list[dict], task: str) -> list[str]:
    f8 = families(rows8, "em_nfc", INVISIBLE if task == "t2" else set())
    f1 = families(rows1, "em_strict", set())
    head = "| Family | Noise type | 1B, strict EM | 8B, NFC EM |"
    f1n = None
    if task == "t2":
        f1n = families(rows1, "em_nfc", set())
        head = "| Family | Noise type | 1B, strict EM | 1B, NFC EM | 8B, NFC EM |"
    lines = ["Estimate [95% CI], Holm p within the family of each run (1B: all its noise types). * = Holm p < 0.05.",
             "", head, "|---|---|---|---|" + ("---|" if f1n else "")]

    def cell(v):
        return "–" if v is None or v[0] is None else f"{_fmt(v[0], (v[1], v[2]))}{'*' if v[4] < 0.05 else ''}"

    for fam in FAMILIES:
        for noise in sorted(set(f1[fam]) | set(f8[fam])):
            cols = [cell(f1[fam].get(noise))] + ([cell(f1n[fam].get(noise))] if f1n else [])
            cols.append(cell(f8[fam].get(noise)) if noise not in INVISIBLE or task == "t1" else "not tested (invisible)")
            lines.append(f"| {fam} | {noise} | " + " | ".join(cols) + " |")
    lines += ["", "Clean accuracy:", "", "| Model | 1B strict EM | 1B NFC EM | 8B strict EM | 8B NFC EM |", "|---|---|---|---|---|"]
    for ro in ROLES:
        c1 = [r for r in rows1 if r["role"] == ro and r["perturbation"] == "clean"]
        c8 = [r for r in rows8 if r["role"] == ro and r["perturbation"] == "clean"]
        lines.append(f"| {ro} | " + " | ".join(f"{np.mean([r[m] for r in c]):.3f}" for c in (c1, c8)
                                               for m in ("em_strict", "em_nfc")) + " |")
    return lines


def rq4(rows_t1: list[dict], rows_t2: list[dict]) -> list[str]:
    f1, f2 = families(rows_t1, "em_nfc", set()), families(rows_t2, "em_nfc", INVISIBLE)
    lines = ["| Family | Noise type | T1 (identifiers) | T2 (Devanagari) |", "|---|---|---|---|"]
    for noise in ["zero_width", "punct_insert"]:
        for fam in FAMILIES:
            a, b = f1[fam][noise], f2[fam][noise]
            lines.append(f"| {fam} | {noise} | {_fmt(a[0], (a[1], a[2]))} | {_fmt(b[0], (b[1], b[2]))} |")
    return lines


def without_smoke(rows: list[dict], task: str, smoke_ids: set[str]) -> list[str]:
    skip = INVISIBLE if task == "t2" else set()
    full = families(rows, "em_nfc", skip)
    red = families([r for r in rows if r["id"] not in smoke_ids], "em_nfc", skip)
    lines = [f"Items left out: {len(smoke_ids)} ({', '.join(sorted(smoke_ids))}).", "",
             "| Family | Noise type | All items | Without the smoke items | Verdict (all) | Verdict (without) |",
             "|---|---|---|---|---|---|"]
    changed = 0
    for fam in FAMILIES:
        for noise in sorted(full[fam]):
            a, b = full[fam][noise], red[fam][noise]
            va, vb = verdict(task, fam, noise, a[0], a[4]), verdict(task, fam, noise, b[0], b[4])
            changed += va != vb
            lines.append(f"| {fam} | {noise} | {_fmt(a[0])} ({_p(a[4])}) | {_fmt(b[0])} ({_p(b[4])}) | {va} | {vb} |")
    return lines + ["", f"Verdicts that change: {changed}."]


def precomposed(rows8: list[dict], rows1: list[dict]) -> list[str]:
    lines = ["| Model | Run | Gold with a precomposed letter: strict / NFC EM | Other items: strict / NFC EM |",
             "|---|---|---|---|"]
    for ro in ROLES:
        for name, rows in (("1B", rows1), ("8B", rows8)):
            c = [r for r in rows if r["role"] == ro and r["perturbation"] == "clean"]
            pre = [r for r in c if PRECOMPOSED & set(r["gold"])]
            oth = [r for r in c if not PRECOMPOSED & set(r["gold"])]
            lines.append(f"| {ro} | {name} | " + " | ".join(
                f"{np.mean([r['em_strict'] for r in g]):.3f} / {np.mean([r['em_nfc'] for r in g]):.3f} (n = {len(g)})"
                for g in (pre, oth)) + " |")
    return lines


def did_vs_retention(rows: list[dict], skip: set[str]) -> list[str]:
    comp = [c for c in comparisons(rows, "em_nfc") if c["a"] == "parent" and c["b"] == "final"
            and c["mode"] == "copy" and c["perturbation"] not in skip]
    lines = ["| Noise type | n | Parent retention | Final retention | Difference [95% CI] | DiD |", "|---|---|---|---|---|---|"]
    for c in sorted(comp, key=lambda c: c["perturbation"]):
        lines.append(f"| {c['perturbation']} | {c['ret_n']} | {c['a_retention']:.3f} | {c['b_retention']:.3f} | "
                     f"{_fmt(c['ret_diff'], (c['ret_lo'], c['ret_hi']))} | {_fmt(c['did'])} |")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--results", required=True, help="folder that holds <task folder>/*.jsonl (8B)")
    ap.add_argument("--results-1b", required=True, help="folder that holds <task folder>/*.jsonl (1B main run)")
    ap.add_argument("--other", default=None, help="8B results folder of the other task (for RQ4; t2 only)")
    ap.add_argument("--smoke", required=True, help="smoke-test results (to find the smoke items)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    folder = FOLDERS[args.task]
    rows = _rows(args.results, folder, "bwen8b")
    rows1 = _rows(args.results_1b, folder, "bolmo1b")
    skip = INVISIBLE if args.task == "t2" else set()
    smoke_ids = {r["id"] for d in Path(args.smoke).rglob(folder) for r in load(d) if r["triplet"] == "bwen8b"}

    lines = [f"# Bwen-8B {args.task.upper()}: secondary analyses (not confirmatory)", "",
             f"Records: {len(rows)} (8B), {len(rows1)} (1B).", "",
             "## 1. Clean accuracy", "", *clean_table(rows), "",
             "## 2. The confirmatory tests with other metrics", "", *metric_tables(rows, args.task, skip), ""]
    if args.task == "t2":
        lines += ["## 3. Strict-EM errors that are only the NFC form of the gold", "", *nfc_only_errors(rows), ""]
    lines += ["## 4. Gold scoring", "", *gold_scoring(rows), "",
              "## 5. Failure types", "", *failure_tables(rows), "",
              "## 6. Lost and gained answers", "", *lost_gained(rows), "",
              "## 7. Input length and time", "", *input_and_time(rows), "",
              "## 8. 1B and 8B (descriptive)", "", *compare_1b(rows, rows1, args.task), ""]
    if args.task == "t2" and args.other:
        lines += ["## 9. RQ4: T2 against T1 at 8B (descriptive)", "",
                  *rq4(_rows(args.other, FOLDERS["t1"], "bwen8b"), rows), ""]
    lines += ["## 10. The tests without the smoke items", "", *without_smoke(rows, args.task, smoke_ids), "",
              "## 11. Conditional retention, parent and final", "", *did_vs_retention(rows, skip), ""]
    if args.task == "t2":
        lines += ["## 12. Clean items with precomposed nukta letters in the gold", "", *precomposed(rows, rows1), ""]
    text = "\n".join(lines)
    out = Path(args.out) if args.out else Path(args.results) / folder / "secondary_8b.md"
    out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

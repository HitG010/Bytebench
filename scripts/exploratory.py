"""Exploratory analyses for the paper. We planned them after the results were known, so they are not
preregistered; the paper marks them as exploratory.

    python scripts/exploratory.py

1. Control-adjusted retention (families B and C). Conditional retention keeps the items that both
   models answer correctly when clean. For the less reliable model these include more items that it
   got right by chance, so its retention is lower even when the noise does not change the span.
   punct_insert changes only the context: per item, the retention difference under a noise type
   minus the retention difference under punct_insert.
2. Same-item decomposition. On the items that all three models answer correctly when clean, the
   retention differences add up: final - parent = (Stage 1 - parent) + (final - Stage 1).
3. Cluster bootstrap. Items with the same carrier template (T1), or whose noise changed the same word
   (T2, e.g. one word in many spans), are not independent: families A, B and C again, with whole
   clusters resampled; Holm within each family.
4. Shot design. Copy-mode DiD with clean shots (T1 main run) and with two of four shots that show the
   noise (copy mode of the canonical v2 run; other items from the same generator).
5. Room at 8B. The parent's loss under each noise type, and the largest DiD a byte model could reach.
6. Gold bits per byte. Parent increase - final increase from clean to noisy (> 0: the byte model is
   less affected), forced decoding of the gold.
7. Repeat forcing. Interaction of the input and output boundaries on the runs whose patching differs
   from the parent's tokens: both - input only - output only + own.
8. DiD by identifier type (T1, family A).
9. The 1B T2 families with NFC EM instead of strict EM.

Writes exploratory.md and exploratory.json to --out.
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from analyze_canonical import drops, per_item
from analyze_forcing import CONDITIONS, boot, run_rows
from analyze_forcing import load as load_traces
from confirmatory_8b import FAMILIES, INVISIBLE
from confirmatory_canonical import CONTROL, PRIMARY
from secondary_8b import _rows, families

from bytebench.analysis import load
from bytebench.schema import read_jsonl
from bytebench.stats import Estimate, cluster_bootstrap, holm, paired_bootstrap

ROLES = ["parent", "stage1", "final"]
CTRL = "punct_insert"
FOLDERS = {"t1": "t1_identifiers", "t2": "t2_devanagari"}
ALPHA = 0.05


def _fmt(e: Estimate | None, p: float | None = None) -> str:
    if e is None:
        return "–"
    s = f"{e.value:+.3f} [{e.lo:+.3f}, {e.hi:+.3f}]"
    return s if p is None else s + f" ({'<0.0001' if p == 0 else f'{p:.3g}'})"


def _est(e: Estimate | None, p: float | None = None) -> list | None:
    return None if e is None else [e.value, e.lo, e.hi, e.n, e.p if p is None else p]


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
        ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


# --- per-item values ---------------------------------------------------------------------------

def item_tables(rows: list[dict], metric: str) -> tuple[dict, dict]:
    """clean[role][id], and noisy[role][noise][id] averaged over the noise seeds of the item."""
    clean, draws = defaultdict(dict), defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        if r["perturbation"] == "clean":
            clean[r["role"]][r["id"]] = float(r[metric])
        else:
            draws[r["role"]][r["perturbation"]][r["id"]].append(float(r[metric]))
    noisy = {role: {n: {i: float(np.mean(v)) for i, v in d.items()} for n, d in by_noise.items()}
             for role, by_noise in draws.items()}
    return clean, noisy


def items(clean: dict, noisy: dict, roles, noise: str) -> list[str]:
    """Sorted items with a clean and a noisy value for every role."""
    return sorted(i for i in noisy[roles[0]].get(noise, {})
                  if all(i in noisy[r].get(noise, {}) and i in clean[r] for r in roles))


def contrast(clean: dict, noisy: dict, fam: str, noise: str) -> tuple[list[str], np.ndarray]:
    """Items and per-item values of a confirmatory contrast: DiD (A) or retention difference (B, C)."""
    a, b, val = FAMILIES[fam][:3]
    ids = items(clean, noisy, (a, b), noise)
    if val == "did":
        return ids, np.array([(clean[a][i] - noisy[a][noise][i]) - (clean[b][i] - noisy[b][noise][i]) for i in ids])
    ids = [i for i in ids if clean[a][i] == 1 and clean[b][i] == 1]
    return ids, np.array([noisy[b][noise][i] - noisy[a][noise][i] for i in ids])


def cluster_map(rows: list[dict], templates: dict[str, str]) -> dict[tuple[str, str], str]:
    """(noise, id) -> cluster. T1: the carrier template. T2 (spans are unique): the first word of the clean
    span that the noise changed, in NFC, or the whole span if the noise changed only the context."""
    out = {}
    for r in sorted(rows, key=lambda r: r["seed"]):
        key = (r["perturbation"], r["id"])
        if r["perturbation"] == "clean" or key in out:
            continue
        if r["task"] == "t1_identifiers":
            out[key] = templates[r["id"]]
            continue
        changed = [c for c, n in zip(r["canonical"].split(), r["gold"].split()) if c != n]
        out[key] = unicodedata.normalize("NFC", changed[0] if changed else r["canonical"])
    return out


# --- analyses ----------------------------------------------------------------------------------

def confirmatory_check(rows: list[dict], metric: str, skip: set[str], clean: dict, noisy: dict) -> list[str]:
    """Problems if the per-item values here do not give the confirmatory estimates."""
    problems = []
    for fam, by_noise in families(rows, metric, skip).items():
        for noise, (value, lo, hi, n, _) in by_noise.items():
            ids, v = contrast(clean, noisy, fam, noise)
            e = paired_bootstrap(v)
            if (len(ids), round(e.value, 12), round(e.lo, 12), round(e.hi, 12)) != \
                    (n, round(value, 12), round(lo, 12), round(hi, 12)):
                problems.append(f"{fam} {noise}")
    return problems


def cluster_families(clean: dict, noisy: dict, noises: list[str], cl: dict[tuple[str, str], str]) -> dict:
    """{family: {noise: (item estimate, item Holm p, cluster estimate, cluster Holm p, clusters)}}."""
    out = {}
    for fam in FAMILIES:
        cells = {}
        for noise in noises:
            ids, v = contrast(clean, noisy, fam, noise)
            if len(ids) >= 2:
                groups = [cl[(noise, i)] for i in ids]
                cells[noise] = (paired_bootstrap(v), cluster_bootstrap(v, groups), len(set(groups)))
        names = sorted(cells)
        p_item = holm([cells[n][0].p for n in names])
        p_cl = holm([cells[n][1].p for n in names])
        out[fam] = {n: (cells[n][0], pi, cells[n][1], pc, cells[n][2]) for n, pi, pc in zip(names, p_item, p_cl)}
    return out


def control_adjusted(clean: dict, noisy: dict, noises: list[str]) -> dict:
    """{family: {noise: (n, raw retention diff, control part, adjusted estimate, Holm p)}} for B and C."""
    out = {}
    for fam in ("B", "C"):
        a, b = FAMILIES[fam][:2]
        ctrl = set(items(clean, noisy, (a, b), CTRL))
        cells = {}
        for noise in noises:
            if noise == CTRL:
                continue
            ids = [i for i in items(clean, noisy, (a, b), noise)
                   if i in ctrl and clean[a][i] == 1 and clean[b][i] == 1]
            raw = np.array([noisy[b][noise][i] - noisy[a][noise][i] for i in ids])
            if len(ids) < 2 or not raw.any():  # e.g. 1B space_delete: no retained item changed
                continue
            part = np.array([noisy[b][CTRL][i] - noisy[a][CTRL][i] for i in ids])
            cells[noise] = (len(ids), float(raw.mean()), float(part.mean()), paired_bootstrap(raw - part))
        names = sorted(cells)
        out[fam] = {n: cells[n] + (p,) for n, p in zip(names, holm([cells[n][3].p for n in names]))}
    return out


def decomposition(clean: dict, noisy: dict, noises: list[str]) -> dict:
    """{noise: (n, A, B, C)} on the items that all three models answer correctly when clean."""
    out = {}
    for noise in noises:
        ids = [i for i in items(clean, noisy, ROLES, noise) if all(clean[r][i] == 1 for r in ROLES)]
        if len(ids) < 2:
            continue
        ret = {r: np.array([noisy[r][noise][i] for i in ids]) for r in ROLES}
        out[noise] = (len(ids), paired_bootstrap(ret["final"] - ret["parent"]),
                      paired_bootstrap(ret["stage1"] - ret["parent"]), paired_bootstrap(ret["final"] - ret["stage1"]))
    return out


def room(clean: dict, noisy: dict, noises: list[str]) -> dict:
    """{noise: (n, parent clean, parent noisy, largest possible DiD)} for final - parent."""
    out = {}
    for noise in noises:
        ids = items(clean, noisy, ("parent", "final"), noise)
        pc = np.mean([clean["parent"][i] for i in ids])
        pn = np.mean([noisy["parent"][noise][i] for i in ids])
        fc = np.mean([clean["final"][i] for i in ids])
        out[noise] = (len(ids), float(pc), float(pn), float((pc - pn) - (fc - 1.0)))
    return out


def gold_bpb(rows: list[dict], noises: list[str]) -> dict:
    """{noise: estimate} of parent increase - final increase in gold bits per byte, all items."""
    clean, noisy = item_tables(rows, "gold_bpb")
    out = {}
    for noise in noises:
        ids = items(clean, noisy, ("parent", "final"), noise)
        v = [(noisy["parent"][noise][i] - clean["parent"][i]) - (noisy["final"][noise][i] - clean["final"][i])
             for i in ids]
        out[noise] = paired_bootstrap(np.array(v))
    return out


def by_slot(rows: list[dict], clean: dict, noisy: dict, noises: list[str]) -> dict:
    """{noise: {slot: (n, DiD final - parent)}}."""
    slot = {r["id"]: r["slot"] for r in rows}
    out = {}
    for noise in noises:
        ids, v = contrast(clean, noisy, "A", noise)
        groups = defaultdict(list)
        for i, x in zip(ids, v):
            groups[slot[i]].append(x)
        out[noise] = {s: (len(xs), float(np.mean(xs))) for s, xs in sorted(groups.items())}
    return out


def shot_design(canonical: Path, clean_shots: dict) -> dict:
    """{noise: (clean-shot DiD, parent noisy EM, noisy-shot DiD, parent noisy EM)}, final - parent."""
    rows = [r for r in load(canonical / "t1_identifiers") if r["triplet"] == "bolmo1b"
            and r.get("shots", "clean") != "clean"]
    values = per_item(rows)
    out = {}
    for block in PRIMARY + [CONTROL]:
        noise = block.split("@")[0]
        ids, v = drops(values, "parent", "final", "copy", block)
        parent_noisy = float(np.mean([values[("parent", "copy", block)][i][1] for i in ids]))
        out[noise] = clean_shots[noise] + (paired_bootstrap(v), parent_noisy)
    return out


def forcing(runs: Path, forced: list[Path]) -> dict:
    """{role: {measure: (estimate, lo, hi)}}: the boundary interaction on the divergent runs."""
    parent = load_traces(runs / "bolmo1b-parent.jsonl")
    out = {}
    for role in ["final", "stage1"]:
        traces = {"own": load_traces(runs / f"bolmo1b-{role}.jsonl")}
        for c in CONDITIONS[1:]:
            for folder in forced:
                t = load_traces(folder / f"bolmo1b-{role}.{c}.jsonl")
                if t:
                    traces[c] = t
        rows = run_rows(traces, parent)
        out[role] = {}
        for key in ("err", "miss"):
            def stat(rs, key=key):
                sel = [r[key]["parent_runs"] - r[key]["parent_runs_in"] - r[key]["parent_runs_out"] + r[key]["own"]
                       for r in rs if not r["same"]]
                return float(np.mean(sel)) if sel else None
            out[role][key] = boot(rows, stat)
        out[role]["runs"] = sum(not r["same"] for r in rows)
    return out


# --- main --------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1-t1", default="results/main_t1/results/main")
    ap.add_argument("--r1-t2", default="results/t2_main")
    ap.add_argument("--r8", default="results/main_8b")
    ap.add_argument("--canonical", default="results/canonical_v2_main")
    ap.add_argument("--runs", default="results/runs_t1/results/runs")
    ap.add_argument("--forced", nargs="+", default=["results/force_t1/results/runs", "results/force_split_t1/results/runs"])
    ap.add_argument("--t1-data", default="data/processed/t1_identifiers.jsonl", help="clean T1 items (templates)")
    ap.add_argument("--out", default="results/exploratory")
    args = ap.parse_args()

    sets = {("1B", "t1"): (args.r1_t1, "bolmo1b", "em_strict", set()),
            ("1B", "t2"): (args.r1_t2, "bolmo1b", "em_strict", set()),
            ("8B", "t1"): (args.r8, "bwen8b", "em_nfc", set()),
            ("8B", "t2"): (args.r8, "bwen8b", "em_nfc", INVISIBLE)}
    templates = {r["id"]: r["meta"]["template"] for r in read_jsonl(Path(args.t1_data))}
    md =["# Exploratory analyses", "",
          "Planned after the results were known; not preregistered. 95% percentile intervals, 10,000 "
          "bootstrap resamples (forcing: 2,000, as in analyze_forcing.py); p-values two-sided, Holm-corrected "
          "within the family where shown in parentheses. 1B: strict EM; 8B: NFC EM.", ""]
    data: dict = {}
    for (size, task), (res, triplet, metric, skip) in sets.items():
        name = f"{size} {task.upper()}"
        rows = _rows(res, FOLDERS[task], triplet)
        clean, noisy = item_tables(rows, metric)
        noises = sorted(n for n in noisy["parent"] if n not in skip)
        problems = confirmatory_check(rows, metric, skip, clean, noisy)
        d = data[name] = {}
        md += [f"## {name}", "", "Check: the per-item values give the confirmatory estimates: "
               + ("yes" if not problems else "NO: " + ", ".join(problems)), ""]

        ca = control_adjusted(clean, noisy, noises)
        d["control_adjusted"] = {f: {n: [v[0], v[1], v[2], *_est(v[3], v[4])] for n, v in c.items()} for f, c in ca.items()}
        md += [f"### 1. Control-adjusted retention ({CTRL} subtracted per item)", ""]
        for fam, cells in ca.items():
            md += [f"Family {fam}: {FAMILIES[fam][4]}.", ""]
            md += table(["Noise type", "n", "Retention diff.", f"{CTRL} part", "Adjusted (Holm p)"],
                        [[n, v[0], f"{v[1]:+.3f}", f"{v[2]:+.3f}", _fmt(v[3], v[4])] for n, v in cells.items()])

        dec = decomposition(clean, noisy, noises)
        d["decomposition"] = {n: [v[0]] + [_est(e) for e in v[1:]] for n, v in dec.items()}
        md += ["### 2. Same-item decomposition (all three models correct when clean)", ""]
        md += table(["Noise type", "n", "A: final − parent", "B: Stage 1 − parent", "C: final − Stage 1"],
                    [[n, v[0]] + [_fmt(e) for e in v[1:]] for n, v in dec.items()])

        cf = cluster_families(clean, noisy, noises, cluster_map(rows, templates))
        d["cluster"] = {f: {n: [*_est(v[0], v[1]), *_est(v[2], v[3]), v[4]] for n, v in c.items()} for f, c in cf.items()}
        unit = "carrier template" if task == "t1" else "first changed word of the span"
        md += [f"### 3. Cluster bootstrap (cluster: {unit})", "",
               "Significant: Holm p < 0.05. Changed: the item and cluster verdicts differ.", ""]
        for fam, cells in cf.items():
            md += [f"Family {fam}: {FAMILIES[fam][4]}.", ""]
            md += table(["Noise type", "n", "Clusters", "Items (Holm p)", "Clusters (Holm p)", "Changed"],
                        [[n, v[0].n, v[4], _fmt(v[0], v[1]), _fmt(v[2], v[3]),
                          "yes" if (v[1] < ALPHA) != (v[3] < ALPHA) else ""] for n, v in cells.items()])

        bpb = gold_bpb(rows, noises)
        d["gold_bpb"] = {n: _est(e) for n, e in bpb.items()}
        md += ["### 6. Gold bits per byte (parent increase − final increase; > 0: the byte model is less affected)", ""]
        md += table(["Noise type", "n", "Estimate"], [[n, e.n, _fmt(e)] for n, e in bpb.items()])

        if size == "8B":
            rm = room(clean, noisy, noises)
            d["room"] = rm
            md += ["### 5. Room for a byte advantage (final − parent DiD)", ""]
            md += table(["Noise type", "n", "Parent clean", "Parent noisy", "Largest possible DiD"],
                        [[n, v[0], f"{v[1]:.3f}", f"{v[2]:.3f}", f"{v[3]:+.3f}"] for n, v in rm.items()])
        if task == "t1":
            bs = by_slot(rows, clean, noisy, noises)
            d["by_slot"] = bs
            slots = sorted({s for v in bs.values() for s in v})
            md += ["### 8. DiD final − parent by identifier type (n in parentheses)", ""]
            md += table(["Noise type"] + slots,
                        [[n] + [f"{v[s][1]:+.2f} ({v[s][0]})" if s in v else "–" for s in slots]
                         for n, v in bs.items()])
        if (size, task) == ("1B", "t1"):
            clean_shots = {n: (paired_bootstrap(contrast(clean, noisy, "A", n)[1]),
                               float(np.mean([noisy["parent"][n][i] for i in contrast(clean, noisy, "A", n)[0]])))
                           for n in noises}
            sd = shot_design(Path(args.canonical), clean_shots)
            d["shot_design"] = {n: [_est(v[0]), v[1], _est(v[2]), v[3]] for n, v in sd.items()}
            md += ["### 4. Shot design: copy-mode DiD final − parent, clean shots and noisy shots", "",
                   "Clean shots: T1 main run (items 100–999). Noisy shots: copy mode of the canonical v2 run "
                   "(other items; two of four shots show the noise). Parent noisy EM in brackets after the DiD.", ""]
            md += table(["Noise type", "Clean shots", "Parent noisy", "Noisy shots", "Parent noisy"],
                        [[n, _fmt(v[0]), f"{v[1]:.3f}", _fmt(v[2]), f"{v[3]:.3f}"] for n, v in sd.items()])
        if (size, task) == ("1B", "t2"):
            nfc = families(rows, "em_nfc", set())["A"]
            d["nfc_family_a"] = nfc
            md += ["### 9. Family A with NFC EM instead of strict EM (Holm p)", ""]
            md += table(["Noise type", "n", "Estimate"],
                        [[n, v[3], f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] ({v[4]:.3g})"] for n, v in sorted(nfc.items())])

    fo = forcing(Path(args.runs), [Path(f) for f in args.forced])
    data["forcing"] = fo
    md += ["## 7. Repeat forcing: interaction on the divergent runs (1B)", "",
           "both − input only − output only + own. err: count error; miss: any error at the run.", ""]
    md += table(["Model", "Runs", "Count errors", "Any error"],
                [[role, v["runs"], *(f"{v[k][0]:+.3f} [{v[k][1]:+.3f}, {v[k][2]:+.3f}]" for k in ("err", "miss"))]
                 for role, v in fo.items()])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "exploratory.md").write_text("\n".join(md) + "\n")
    (out / "exploratory.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

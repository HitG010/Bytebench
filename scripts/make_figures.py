"""Figures for the paper draft (paper/figures/), computed from the records of the preregistered runs.

    python scripts/make_figures.py

The estimates are the ones of the confirmatory and secondary scripts: the same functions, metrics,
families and Holm correction (1B and 7B: strict EM; 8B: NFC EM). The numbers that each figure shows are
also written to paper/figures/figure_data.json, so that the text can be checked against them.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from analyze_canonical import per_item  # noqa: E402
from analyze_forcing import CONDITIONS, run_rows  # noqa: E402
from analyze_forcing import load as load_traces  # noqa: E402
from confirmatory_8b import INVISIBLE  # noqa: E402
from confirmatory_canonical import PRIMARY, contrast, estimate  # noqa: E402
from confirmatory_shots import BLOCKS, SELECTED, UNSELECTED, clean_shot_values, design_contrast  # noqa: E402
from confirmatory_shots import estimate as sorted_estimate  # noqa: E402
from confirmatory_shots import noisy_shot_values  # noqa: E402
from confirmatory_shots import retention as shot_retention  # noqa: E402
from exploratory import cluster_families, cluster_map, decomposition, item_tables  # noqa: E402
from exploratory_7b import pair_retention  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from secondary_8b import _rows, families  # noqa: E402

from bytebench.analysis import failure_type, load  # noqa: E402
from bytebench.schema import read_jsonl  # noqa: E402
from bytebench.stats import holm, paired_bootstrap  # noqa: E402

# Validated categorical slots (light surface): 1B, 7B and 8B (also told apart by marker); answer types.
SIZE = {"1B": "#2a78d6", "7B": "#1baf7a", "8B": "#eb6834", "8B-L": "#6250d6"}
MARKER = {"1B": "o", "7B": "^", "8B": "s", "8B-L": "D"}
ANSWER = {"as written": "#6250d6", "clean form": "#1baf7a", "other": "#a3a29c"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLUMN = {"font.size": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5}

T1_ORDER = ["antspeak", "random_case", "separator_swap", "homoglyph", "space_delete", "punct_insert",
            "space_insert", "drop", "zero_width", "repeat"]
T2_ORDER = ["joiner_insert", "zero_width", "vowel_split", "punct_insert", "nukta_decompose", "nukta_precompose"]
SETS = {"1B": "Bolmo-1B set (parent OLMo-2 1B)", "7B": "Bolmo-7B set (parent Olmo 3 7B)",
        "8B": "Bwen-8B set (parent Qwen3-8B-Base)", "8B-L": "Blama-8B set (parent Llama 3 8B)"}
PROBE_ORDER = ("1B", "7B", "8B-L", "8B")  # the string probe: three sets whose parents group digits, then Bwen-8B


def style() -> None:
    """Times-like text (TeX Gyre Termes, as in the paper) at 8 pt; fonts embedded as TrueType."""
    for name in ["texgyretermes-regular.otf", "texgyretermes-bold.otf", "texgyretermes-italic.otf"]:
        path = subprocess.run(["kpsewhich", name], capture_output=True, text=True).stdout.strip()
        if path:
            font_manager.fontManager.addfont(path)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["TeX Gyre Termes", "DejaVu Serif"], "font.size": 8,
        "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0,
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def mono(ax, labels, size: float = 6.5) -> None:
    for t in labels:
        t.set_fontfamily("DejaVu Sans Mono")
        t.set_fontsize(size)


def recessive(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.axvline(0, color=INK2, linewidth=0.7, zorder=1)


# --- data -------------------------------------------------------------------------------------

def effect_data(args) -> dict:
    """{size: {task: {family: {noise: [est, lo, hi, n, holm p]}}}} for families A, B and C."""
    spec = {("1B", "t1"): (args.r1_t1, "bolmo1b", "em_strict", set()),
            ("1B", "t2"): (args.r1_t2, "bolmo1b", "em_strict", set()),
            ("7B", "t1"): (args.r7, "bolmo7b", "em_strict", set()),
            ("7B", "t2"): (args.r7, "bolmo7b", "em_strict", set()),
            ("8B", "t1"): (args.r8, "bwen8b", "em_nfc", set()),
            ("8B", "t2"): (args.r8, "bwen8b", "em_nfc", INVISIBLE)}
    out: dict = {}
    for (size, task), (res, triplet, metric, skip) in spec.items():
        rows = _rows(res, {"t1": "t1_identifiers", "t2": "t2_devanagari"}[task], triplet)
        fams = families(rows, metric, skip)
        out.setdefault(size, {})[task] = {f: {n: [float(x) if x is not None else None for x in v]
                                              for n, v in d.items()} for f, d in fams.items()}
        out[size][task]["answers"] = answer_types(rows, metric)
        out[size][task]["clean"] = {f"{role}|{m}": float(np.mean([r[m] for r in rows if r["role"] == role
                                                                 and r["perturbation"] == "clean"]))
                                    for role in ["parent", "stage1", "final"] for m in ("em_strict", "em_nfc")}
    return out


def answer_types(rows: list[dict], metric: str) -> dict:
    """Noisy draws per (noise, role): as written (correct in copy mode), clean form (normalized), other."""
    cnt: dict[str, Counter] = {}
    for r in rows:
        if r["perturbation"] == "clean" or r["role"] == "stage1":
            continue
        kind = "as written" if r[metric] else failure_type(r, r.get("canonical"))
        kind = kind if kind == "as written" else ("clean form" if kind == "normalized" else "other")
        cnt.setdefault(f"{r['perturbation']}|{r['role']}", Counter())[kind] += 1
    return {k: dict(v) for k, v in cnt.items()}


def canonical_data(args) -> dict:
    rows = [r for r in load(Path(args.canonical) / "t1_identifiers")
            if r["triplet"] == "bolmo1b" and r.get("shots", "clean") != "clean"]
    values = per_item(rows)

    def est(d):
        e = estimate({i: d[i] for i in sorted(d)})  # item order fixed: the dicts come from sets
        return [e.value, e.lo, e.hi, e.n, e.p]

    out = {"retention": {}, "answers": {}}
    for block in PRIMARY + ["pooled"]:
        copy, canon, both = contrast(values, "parent", "final", PRIMARY if block == "pooled" else [block])
        out["retention"][block.split("@")[0]] = {"copy": est(copy), "canonical": est(canon), "contrast": est(both)}
    as_written = {(r["key"], r["shots"]): r["gold"] for r in rows if r["mode"] == "copy"}
    for block in PRIMARY:
        for role in ["parent", "stage1", "final"]:
            rs = [r for r in rows if r["role"] == role and r["mode"] == "canonical" and r["shots"] == block
                  and r["perturbation"] != "clean" and as_written[(r["key"], block)] != r["gold"]]
            c = Counter("clean form" if r["em_strict"] else
                        "as written" if r["pred"] == as_written[(r["key"], block)] else "other" for r in rs)
            out["answers"][f"{block.split('@')[0]}|{role}"] = dict(c)
    return out


def _row(e, p: float | None = None) -> list:
    return [e.value, e.lo, e.hi, e.n, e.p if p is None else p]


def shots_data(args) -> dict:
    """Noisy-shot run (docs/main_noisy_shots.md): per noise type, final - parent retention with clean and
    noisy shots, the design contrast (Holm), the retention with noisy shots (Holm) and the DiD in both designs."""
    task = "t1_identifiers"
    rows = [r for r in load(Path(args.noisy_shots) / task) if r["triplet"] == "bolmo1b" and r["mode"] == "copy"
            and r.get("shots", "clean") != "clean"]
    clean_rows = [r for r in load(Path(args.r1_t1) / task) if r["triplet"] == "bolmo1b" and r["mode"] == "copy"]
    noisy, clean = noisy_shot_values(rows), clean_shot_values(clean_rows)
    contrasts = {b: sorted_estimate(design_contrast(noisy, clean, [b])) for b in BLOCKS}
    with_noisy = {b: sorted_estimate(shot_retention(noisy, "parent", "final", b)) for b in BLOCKS}
    p_s, p_n = holm([contrasts[b].p for b in BLOCKS]), holm([with_noisy[b].p for b in BLOCKS])

    def did(values, block, ids):
        return paired_bootstrap(np.array([(values[("parent", block)][i][0] - values[("parent", block)][i][1])
                                          - (values[("final", block)][i][0] - values[("final", block)][i][1]) for i in ids]))

    out = {"primary": _row(sorted_estimate(design_contrast(noisy, clean, SELECTED))),
           "unselected": _row(sorted_estimate(design_contrast(noisy, clean, UNSELECTED))), "noise": {}}
    for b, ps, pn in zip(BLOCKS, p_s, p_n):
        ids = sorted(noisy[("parent", b)].keys() & noisy[("final", b)].keys() & clean[("parent", b)].keys() & clean[("final", b)].keys())
        out["noise"][b.split("@")[0]] = {
            "clean": _row(sorted_estimate(shot_retention(clean, "parent", "final", b))), "noisy": _row(with_noisy[b], pn),
            "contrast": _row(contrasts[b], ps), "did_clean": _row(did(clean, b, ids)), "did_noisy": _row(did(noisy, b, ids))}
    return out


def rq2_data(folder: str, triplet: str, metric: str) -> dict:
    """Canonical run of one set: RQ2 contrast (pooled; per noise type with Holm) and the answers per mode."""
    rows = [r for r in load(Path(folder) / "t1_identifiers") if r["triplet"] == triplet and r["role"] in ("parent", "final")
            and r.get("shots", "clean") != "clean"]
    values = per_item(rows, metric)
    ests = {b: sorted_estimate(contrast(values, "parent", "final", [b])[2]) for b in PRIMARY}
    out = {"pooled": _row(sorted_estimate(contrast(values, "parent", "final", PRIMARY)[2])),
           "noise": {b.split("@")[0]: _row(ests[b], p) for b, p in zip(PRIMARY, holm([ests[b].p for b in PRIMARY]))},
           "answers": {}}
    written = {(r["key"], r["shots"]): r["gold"] for r in rows if r["mode"] == "copy"}
    for mode in ("copy", "canonical"):
        for role in ("parent", "final"):
            c = Counter()
            for r in rows:
                w = written[(r["key"], r["shots"])]
                if r["shots"] in PRIMARY and r["role"] == role and r["mode"] == mode and r["perturbation"] != "clean" and w != r["canonical"]:
                    c["as written" if r["pred"] == w else "clean form" if r["pred"] == r["canonical"] else "other"] += 1
            out["answers"][f"{mode}|{role}"] = dict(c)
    return out


def repeat_data(args) -> dict:
    """Count-error rates of ID runs by Bolmo's own input patching, under each boundary condition."""
    natural = Path(args.runs)
    parent = load_traces(natural / "bolmo1b-parent.jsonl")
    out = {}
    for role in ["final", "stage1"]:
        traces = {"own": load_traces(natural / f"bolmo1b-{role}.jsonl")}
        for c in CONDITIONS[1:]:
            for folder in args.forced:
                t = load_traces(Path(folder) / f"bolmo1b-{role}.{c}.jsonl")
                if t:
                    traces[c] = t
        rows = run_rows(traces, parent)
        out[role] = {group: {"runs": sum(r["same"] == same for r in rows),
                             **{c: float(np.mean([r["err"][c] for r in rows if r["same"] == same])) for c in traces}}
                     for same, group in [(True, "same"), (False, "different")]}
    return out


# --- figures ----------------------------------------------------------------------------------

def seven_data(args) -> dict:
    """Exploratory checks of the Bolmo-7B runs (scripts/exploratory_7b.py): {task: {noise: {...}}}.

    pair: final - parent retention on the items that both answer correctly when clean (Holm per task);
    same: final - parent on the items that all three answer correctly when clean (Holm per task);
    cluster: Holm p of the family-A DiD with clusters resampled (as in scripts/confirmatory_7b.py).
    """
    templates = {r["id"]: r["meta"]["template"] for r in read_jsonl(Path(args.t1_data))}
    out: dict = {}
    for task, folder in (("t1", "t1_identifiers"), ("t2", "t2_devanagari")):
        rows = _rows(args.r7, folder, "bolmo7b")
        clean, noisy = item_tables(rows, "em_strict")
        noises = sorted(noisy["parent"])
        pair = pair_retention(clean, noisy, noises)
        pair_p = dict(zip(pair, holm([e.p for _, e in pair.values()])))
        same = decomposition(clean, noisy, noises)
        same_p = dict(zip(same, holm([a.p for _, a, _, _ in same.values()])))
        clusters = cluster_families(clean, noisy, noises, cluster_map(rows, templates))["A"]
        cell = {}
        for n in noises:
            k, e = pair[n]
            m, a = same[n][0], same[n][1]
            cell[n] = {"pair": [e.value, e.lo, e.hi, k, pair_p[n]], "same": [a.value, a.lo, a.hi, m, same_p[n]],
                       "cluster": clusters[n][3] if n in clusters else None}
        out[task] = cell
    return out


def fig_effects(data: dict, out: Path, retention: dict) -> None:
    """Four effect panels for every noise cell at 1B, 7B and 8B: final - parent as DiD and as conditional
    retention (exploratory; scripts/exploratory_segmentation.py), interface, training."""
    rows = [("t1", n) for n in T1_ORDER] + [("t2", n) for n in T2_ORDER]
    ypos, y = [], 0.0
    for i, (task, _) in enumerate(rows):
        if i and task != rows[i - 1][0]:
            y += 0.9  # gap between the tasks
        ypos.append(y)
        y += 1
    panels = [("A", "(a) Final $-$ parent\nDiD"),
              ("R", "(b) Final $-$ parent\nretention"),
              ("B", "(c) Stage 1 $-$ parent\nretention"),
              ("C", "(d) Final $-$ Stage 1\nretention")]
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 4.7), sharey=True, gridspec_kw={"wspace": 0.09})
    for ax, (fam, title) in zip(axes, panels):
        recessive(ax)
        for (task, noise), yy in zip(rows, ypos):
            for size, dy in (("1B", -0.27), ("7B", 0.0), ("8B", 0.27)):
                v = retention[f"{size} {task}"].get(noise) if fam == "R" else data[size][task][fam].get(noise)
                if v is None or v[0] is None:  # 8B nukta cells: invisible after NFC, not tested
                    continue
                est, lo, hi, _, p = v
                ax.plot([lo, hi], [yy + dy] * 2, color=SIZE[size], linewidth=1.1, solid_capstyle="round", zorder=2)
                ax.plot(est, yy + dy, MARKER[size], markersize=3.8, zorder=3, markeredgewidth=0.9,
                        markeredgecolor=SIZE[size], markerfacecolor=SIZE[size] if p < 0.05 else "white")
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("Diff. in exact match")
        ax.tick_params(axis="x", labelsize=6.5)
        ax.tick_params(axis="x", length=2.5)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ypos, [n + ("†" if t == "t2" and n in INVISIBLE else "") for t, n in rows])
    mono(axes[0], axes[0].get_yticklabels())
    axes[0].set_ylim(ypos[-1] + 0.7, -1.6)
    for task, label in (("t1", "T1 identifiers"), ("t2", "T2 Devanagari")):
        first = ypos[[t for t, _ in rows].index(task)]
        axes[0].text(-0.02, first - 0.85, label, transform=axes[0].get_yaxis_transform(), ha="right",
                     fontsize=7, fontweight="bold", color=INK)
    handles = [Line2D([], [], marker=MARKER[s], color=SIZE[s], markersize=4.2, linewidth=1.1, label=SETS[s])
               for s in SIZE]
    sig = [Line2D([], [], marker="o", color=INK2, markersize=4.2, linewidth=0, label="Holm $p<0.05$"),
           Line2D([], [], marker="o", color=INK2, markerfacecolor="white", markersize=4.2, linewidth=0,
                  label="not significant")]
    handles = [handles[0], sig[0], handles[1], sig[1], handles[2]]  # columns fill first: row 1 = the three sets
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.05),
               handlelength=1.6, columnspacing=1.4)
    fig.savefig(out)
    plt.close(fig)


def fig_shots_modes(data: dict, out: Path) -> None:
    """Noisy shots at 1B, the RQ2 contrast at 1B and 8B, and what the models write in each mode."""
    fig = plt.figure(figsize=(6.3, 2.5))
    a1 = fig.add_axes([0.135, 0.17, 0.245, 0.68])  # explicit positions: the panels need different label widths
    a2 = fig.add_axes([0.505, 0.17, 0.205, 0.68])
    a3 = fig.add_axes([0.785, 0.17, 0.205, 0.68])

    # (a) Final - parent retention in both shot designs, 1B.
    noise = data["shots"]["noise"]
    order = sorted(noise, key=lambda n: -noise[n]["clean"][0])
    recessive(a1)
    for i, n in enumerate(order):
        c, k = noise[n]["clean"], noise[n]["noisy"]
        a1.plot(c[1:3], [i - 0.17] * 2, color=ANSWER["other"], linewidth=1.0, zorder=2)
        a1.plot(c[0], i - 0.17, "o", color=ANSWER["other"], markersize=3.8, zorder=3)
        a1.plot(k[1:3], [i + 0.17] * 2, color=SIZE["1B"], linewidth=1.0, zorder=2)
        a1.plot(k[0], i + 0.17, "o", markersize=3.8, markeredgewidth=0.9, markeredgecolor=SIZE["1B"],
                markerfacecolor=SIZE["1B"] if k[4] < 0.05 else "white", zorder=3)
    a1.set_yticks(range(len(order)), order)
    mono(a1, a1.get_yticklabels(), 6.2)
    a1.set_ylim(len(order) - 0.4, -0.6)
    a1.set_xlabel("Retention, final $-$ parent")
    a1.tick_params(axis="y", length=0)
    a1.set_title("(a) 1B: clean and noisy shots", loc="left", pad=15)
    a1.legend(handles=[Line2D([], [], marker="o", color=ANSWER["other"], markersize=3.8, label="clean shots"),
                       Line2D([], [], marker="o", color=SIZE["1B"], markersize=3.8, label="noisy shots")],
              loc="lower left", bbox_to_anchor=(-0.06, 0.985), frameon=False, ncol=2, handlelength=1.2, borderaxespad=0.1,
              columnspacing=0.9, handletextpad=0.4)

    # (b) RQ2 contrast at 1B and 8B.
    names = [b.split("@")[0] for b in PRIMARY]
    names = sorted(names, key=lambda n: data["rq2"]["1B"]["noise"][n][0]) + ["pooled"]
    recessive(a2)
    for i, n in enumerate(names):
        for size, dy in (("1B", -0.17), ("8B", 0.17)):
            v = data["rq2"][size]["pooled" if n == "pooled" else "noise"]
            v = v if n == "pooled" else v[n]
            a2.plot(v[1:3], [i + dy] * 2, color=SIZE[size], linewidth=1.0, zorder=2)
            a2.plot(v[0], i + dy, MARKER[size], markersize=3.8, markeredgewidth=0.9, markeredgecolor=SIZE[size],
                    markerfacecolor=SIZE[size] if v[4] < 0.05 else "white", zorder=3)
    a2.axhline(len(names) - 1.5, color=GRID, linewidth=0.8)
    a2.set_yticks(range(len(names)), names)
    mono(a2, a2.get_yticklabels(), 6.2)
    a2.get_yticklabels()[-1].set_fontweight("bold")
    a2.set_ylim(len(names) - 0.4, -0.6)
    a2.set_xlabel("Canonical $-$ copy")
    a2.tick_params(axis="y", length=0)
    a2.set_title("(b) RQ2 contrast", loc="left", pad=15)
    a2.legend(handles=[Line2D([], [], marker=MARKER[s], color=SIZE[s], markersize=3.8, label=s) for s in ("1B", "8B")],
              loc="lower left", bbox_to_anchor=(-0.06, 0.985), frameon=False, ncol=2, handlelength=1.2, borderaxespad=0.1,
              columnspacing=0.9, handletextpad=0.4)

    # (c) Answers per set, mode and model, with noisy shots.
    a3.spines[["top", "right", "left"]].set_visible(False)
    labels, ys, y = [], [], 0.0
    for size in ("1B", "8B"):
        for mode in ("copy", "canonical"):
            a3.text(0, y - 0.05, f"{size}, {mode} mode", fontsize=6.4, ha="left", va="center", color=INK)
            y += 0.85
            for role in ("parent", "final"):
                c = data["rq2"][size]["answers"][f"{mode}|{role}"]
                total, left = sum(c.values()), 0.0
                for kind in ("as written", "clean form", "other"):
                    w = c.get(kind, 0) / total
                    a3.barh(y, w, left=left, height=0.82, color=ANSWER[kind], edgecolor="white", linewidth=0.8)
                    if kind != "other" and w >= 0.2:
                        a3.text(left + w / 2, y, f"{w:.2f}", ha="center", va="center", fontsize=5.8,
                                color="white" if kind == "as written" else INK)
                    left += w
                labels.append(role)
                ys.append(y)
                y += 1
            y += 0.15
    a3.set_yticks(ys, labels)
    mono(a3, a3.get_yticklabels(), 5.8)
    a3.set_ylim(ys[-1] + 0.6, -0.5)
    a3.set_xlim(0, 1)
    a3.set_xticks([0, 0.5, 1], ["0", ".5", "1"])
    a3.set_xlabel("Share of noisy draws")
    a3.tick_params(axis="y", length=0)
    a3.tick_params(axis="x", length=2.5)
    a3.set_title("(c) Answers, noisy shots", loc="left", pad=15)
    a3.legend(handles=[Patch(color=ANSWER[k], label=lab) for k, lab in (("as written", "as written"), ("clean form", "clean"), ("other", "other"))],
              loc="lower left", bbox_to_anchor=(-0.32, 0.985), frameon=False, ncol=3, handlelength=0.8, borderaxespad=0.1,
              columnspacing=0.6, handletextpad=0.3, fontsize=6.6)
    fig.savefig(out)
    plt.close(fig)


def fig_repeat(data: dict, out: Path) -> None:
    conds = [("own", "own"), ("parent_runs_in", "input"), ("parent_runs_out", "output"),
             ("parent_runs", "both"), ("flip_runs", "flipped")]
    colors = {"same": "#a3a29c", "different": ANSWER["as written"]}
    fig, axes = plt.subplots(1, 2, figsize=(3.03, 1.9), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, (role, title) in zip(axes, (("final", "(a) Bolmo-1B"), ("stage1", "(b) Bolmo-1B-Stage1"))):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        x = np.arange(len(conds))
        for k, (group, dx) in enumerate((("same", -0.2), ("different", 0.2))):
            vals = [data[role][group][c] for c, _ in conds]
            ax.bar(x + dx, vals, width=0.38, color=colors[group], edgecolor="white", linewidth=0.8,
                   label={"same": "same as the parent's tokens", "different": "different from them"}[group]
                   if role == "final" else None)
            if group == "different":
                for xi, v in zip(x + dx, vals):
                    ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, color=INK2)
        ax.set_xticks(x, [lab for _, lab in conds], fontsize=7, rotation=35, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", length=0, pad=3)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Count-error rate of runs")
    axes[0].tick_params(axis="y", length=2.5, width=0.6)
    axes[0].set_ylim(0, 0.55)
    fig.text(0.53, -0.1, "Parent token boundaries forced at the run", ha="center", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.53, -0.15), ncol=2,
               frameon=False, title="Bolmo's own input patching of the run:", title_fontsize=7.5, fontsize=7.5,
               handlelength=1.0, columnspacing=1.0)
    fig.savefig(out)
    plt.close(fig)


def fig_answers(data: dict, out: Path) -> None:
    """Copy mode: what each model writes for a noisy ID, at 1B, 7B and 8B."""
    cells = [("t1", n) for n in ["zero_width", "antspeak", "random_case", "homoglyph", "repeat"]]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 1.85), sharey=True, gridspec_kw={"wspace": 0.06})
    for k, (ax, size) in enumerate(zip(axes, ("1B", "7B", "8B"))):
        ax.spines[["top", "right", "left"]].set_visible(False)
        labels, ys = [], []
        for i, (task, n) in enumerate(cells):
            for j, role in enumerate(("parent", "final")):
                y = i * 2.5 + j
                c = data[size][task]["answers"][f"{n}|{role}"]
                total, left = sum(c.values()), 0.0
                for kind in ("as written", "clean form", "other"):
                    w = c.get(kind, 0) / total
                    ax.barh(y, w, left=left, height=0.8, color=ANSWER[kind], edgecolor="white", linewidth=1.0)
                    if kind != "other" and w >= 0.12:
                        ax.text(left + w / 2, y, f"{w:.2f}", ha="center", va="center", fontsize=5.8,
                                color="white" if kind == "as written" else INK)
                    left += w
                labels.append(f"{n} · {role}" if j == 0 else role)
                ys.append(y)
        ax.set_yticks(ys, labels)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".5", ".75", "1"])
        ax.set_ylim(ys[-1] + 0.7, -0.7)
        ax.set_title(f"({'abc'[k]}) {SETS[size].replace(' (', chr(10) + '(')}", loc="left")
        ax.set_xlabel("Share of noisy draws")
        ax.tick_params(axis="x", length=2.5)
        ax.tick_params(axis="y", length=0)
    mono(axes[0], axes[0].get_yticklabels())
    fig.legend(handles=[Patch(color=ANSWER[k], label=lab) for k, lab in
                        (("as written", "ID as written (correct)"), ("clean form", "clean form (noise removed)"),
                         ("other", "other error"))],
               loc="upper center", bbox_to_anchor=(0.55, 1.2), ncol=3, frameon=False, handlelength=1.2)
    fig.savefig(out)
    plt.close(fig)


def probe_data(folder: str, data: str, blama: str | None = None) -> dict:
    """String probe (docs/preregistration_digits.md): {set: {format: {length: {role: EM}}}}, the primary tests
    and the equivalence test. Empty if the records are not here. With the records of the Blama-8B set
    (docs/preregistration_blama.md): its accuracy as set "8B-L" and its three tests."""
    from confirmatory_digits import METRIC, TASK, equivalence, primary, tables, with_meta
    from confirmatory_digits import SETS as PROBE_SETS

    if not (Path(folder) / TASK).exists() or not Path(data).exists():
        return {}
    rows = with_meta(load(Path(folder) / TASK), Path(data))
    em, item = tables(rows)
    extra = []
    if blama and (Path(blama) / TASK).exists():
        extra = with_meta(load(Path(blama) / TASK), Path(data))
    cells: dict = {}
    for r in rows + extra:
        cells.setdefault(PROBE_SETS[r["triplet"]][0] if r["triplet"] in PROBE_SETS else "8B-L", {}).setdefault(r["format"], {}).setdefault(
            str(r["length"]), {}).setdefault(r["role"], []).append(float(r[METRIC]))
    acc = {size: {fmt: {n: {role: float(np.mean(v)) for role, v in d.items()} for n, d in by.items()}
                  for fmt, by in fmts.items()} for size, fmts in cells.items()}
    tests = {h["name"]: [h["est"].value, h["est"].lo, h["est"].hi, h["est"].n, h["holm"], h["verdict"]]
             for h in primary(em, item)}
    eq = equivalence(em, item)
    if extra:
        from confirmatory_blama import primary as primary_blama

        tests |= {h["name"]: [h["est"].value, h["est"].lo, h["est"].hi, h["est"].n, h["holm"], h["verdict"]]
                  for h in primary_blama(*tables(rows + extra))}
    return {"accuracy": acc, "tests": tests,
            "equivalence": None if eq is None else [eq[0].value, eq[0].lo, eq[0].hi, eq[0].n, eq[1]]}


def hat_data(folder: str, blama_bf16: str, data: str) -> dict:
    """String probe on the TFree-HAT models (docs/preregistration_hat.md): {model: {format: {length: EM}}} for
    Llama 3.1 8B ("hat8b|parent"), TFree-HAT 8B ("hat8b|final") and TFree-HAT 7B ("hat7b|final"), and the tests G1
    to G3 (G2 with the bfloat16 records of the Blama-8B set). Empty if the records are not here."""
    from confirmatory_digits import METRIC, TASK, tables, with_meta
    from confirmatory_hat import BLAMA, primary

    if not (Path(folder) / TASK).exists() or not Path(data).exists():
        return {}
    rows = with_meta(load(Path(folder) / TASK), Path(data))
    path = Path(blama_bf16) / TASK
    blama = [r for r in with_meta(load(path), Path(data)) if r["triplet"] == BLAMA] if path.exists() else []
    em, item = tables(rows + blama)
    hat_ids = {r["id"] for r in rows}
    item = {i: v for i, v in item.items() if i in hat_ids}
    cells: dict = {}
    for r in rows:
        cells.setdefault(f"{r['triplet']}|{r['role']}", {}).setdefault(r["format"], {}).setdefault(
            str(r["length"]), []).append(float(r[METRIC]))
    acc = {m: {fmt: {n: float(np.mean(v)) for n, v in by.items()} for fmt, by in fmts.items()} for m, fmts in cells.items()}
    tests = {h["name"]: [h["est"].value, h["est"].lo, h["est"].hi, h["est"].n, h["p"], h["verdict"]]
             for h in primary(em, item)}
    return {"accuracy": acc, "tests": tests}


def fig_probe(data: dict, out: Path) -> None:
    """Exact match on plain digit strings by length: parent, Stage 1 and final model of each set; the final
    model also on the same digits with separators."""
    sizes = [s for s in PROBE_ORDER if s in data["accuracy"]]
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.03, 1.55), sharey=True, gridspec_kw={"wspace": 0.14}, squeeze=False)
    for k, (ax, size) in enumerate(zip(axes[0], sizes)):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        acc = data["accuracy"][size]
        lengths = sorted(acc["digits"], key=int)
        x = [int(n) for n in lengths]

        def line(fmt, role, **kw):
            if all(role in acc[fmt][n] for n in lengths):
                ax.plot(x, [acc[fmt][n][role] for n in lengths], **kw)

        line("digits", "parent", color=INK2, linewidth=1.0, marker="o", markersize=2.6, label="parent")
        line("digits", "stage1", color=SIZE[size], linewidth=0.9, linestyle=":", marker="o", markersize=2.2, label="Stage 1")
        line("digits", "final", color=SIZE[size], linewidth=1.3, marker=MARKER[size], markersize=3.2, label="final")
        line("grouped", "final", color=SIZE[size], linewidth=0.9, linestyle="--", marker=MARKER[size], markersize=2.4,
             markerfacecolor="white", label="final, with hyphens")
        ax.set_xticks(x, [str(v) if v in (x[0], x[len(x) // 2], x[-1]) else "" for v in x])
        ax.set_ylim(-0.04, 1.04)
        ax.set_title(SETS[size].split(" set")[0], loc="center")
        ax.tick_params(axis="both", length=2.5, width=0.6)
    axes[0][0].set_ylabel("Exact match")
    fig.supxlabel("Digits in the string", y=-0.13, fontsize=plt.rcParams["axes.labelsize"])
    handles = [Line2D([], [], color=INK2, linewidth=1.0, marker="o", markersize=2.6, label="parent"),
               Line2D([], [], color=INK, linewidth=1.3, marker="o", markersize=3.2, label="final"),
               Line2D([], [], color=INK, linewidth=0.9, linestyle=":", marker="o", markersize=2.2, label="Stage 1"),
               Line2D([], [], color=INK, linewidth=0.9, linestyle="--", marker="o", markersize=2.4, markerfacecolor="white",
                      label="final, with hyphens")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.27), ncol=2, frameon=False, handlelength=2.0,
               columnspacing=1.2)
    fig.savefig(out)
    plt.close(fig)


# --- tables (LaTeX) -----------------------------------------------------------------------------

def _num(x: float) -> str:
    return f"{x:+.3f}".replace("+", "$+$").replace("-", "$-$")


def table_clean(data: dict, out: Path) -> None:
    """Clean exact match per model (1B and 7B: strict EM; 8B: NFC EM, and strict EM for T2)."""
    names = {"1B": ("OLMo-2 1B", "Bolmo-1B-Stage1", "Bolmo-1B"), "7B": ("Olmo 3 7B", "Bolmo-7B-Stage1", "Bolmo-7B"),
             "8B": ("Qwen3-8B-Base", "Bwen-8B-Stage1", "Bwen-8B")}
    lines = []
    for size in ("1B", "7B", "8B"):
        metric = "em_nfc" if size == "8B" else "em_strict"
        for role, name in zip(("parent", "stage1", "final"), names[size]):
            t1, t2 = (data[size][t]["clean"][f"{role}|{metric}"] for t in ("t1", "t2"))
            t2s = data[size]["t2"]["clean"][f"{role}|em_strict"]
            lines.append(f"{name} & {role.replace('stage1', 'Stage 1')} & {t1:.3f} & {t2:.3f} & {t2s:.3f} \\\\")
        lines.append("" if size == "8B" else "\\midrule")
    (out / "clean.tex").write_text("\n".join(lines).rstrip() + "\n")


def table_effects(data: dict, task: str, out: Path, sizes=("1B", "8B"), name: str = "effects") -> None:
    """All confirmatory estimates of one task: families A, B and C for the given sets, with 95% CIs."""
    order = T1_ORDER if task == "t1" else T2_ORDER
    lines = []
    for noise in order:
        est, ci = [noise.replace("_", "\\_")], [""]
        for size in sizes:
            for fam in ("A", "B", "C"):
                v = data[size][task][fam].get(noise)
                if v is None or v[0] is None:
                    est.append("n/t" if size == "8B" else "--")
                    ci.append("")
                    continue
                star = "$^{*}$" if v[4] < 0.05 else ""
                est.append(f"{_num(v[0])}{star}")
                ci.append(f"\\scriptsize[{v[1]:+.3f}, {v[2]:+.3f}]".replace("-", "$-$").replace("+", "$+$"))
        lines.append("\\texttt{" + est[0] + "} & " + " & ".join(est[1:]) + " \\\\")
        lines.append(" & ".join(ci) + " \\\\[1pt]")
    (out / f"{name}_{task}.tex").write_text("\n".join(lines) + "\n")


def table_exploratory(expl: dict, shots: dict, task: str, out: Path) -> None:
    """Reanalyses (scripts/exploratory.py) and the DiD of the noisy-shot run per noise type: 1B and 8B columns.

    Star: Holm p < 0.05 (adjusted retention) or a 95% interval without 0 (other estimates). Cluster
    columns give the Holm p of the DiD with clusters resampled.
    """
    order = T1_ORDER if task == "t1" else T2_ORDER
    one, eight = expl[f"1B {task.upper()}"], expl[f"8B {task.upper()}"]

    def est(v, holm_p=None):
        if v is None:
            return "--"
        sig = (holm_p < 0.05) if holm_p is not None else (v[1] > 0 or v[2] < 0)
        return _num(v[0]) + ("$^{*}$" if sig else "")

    def p(x):
        return "$<$0.001" if x < 0.001 else f"{x:.3f}"

    lines = []
    for noise in order:
        cells = []
        cells.append(est(shots["noise"][noise]["did_noisy"]) if task == "t1" else "--")
        for fam in ("B", "C"):
            v = one["control_adjusted"][fam].get(noise)
            cells.append(est(v[3:6], v[7]) if v else "--")
        for d in (one, eight):
            dec = d["decomposition"].get(noise)
            cells.append(est(dec[1]) if dec else ("n/t" if d is eight else "--"))
            cl = d["cluster"]["A"].get(noise)
            cells.append(p(cl[9]) if cl else "n/t")
            bpb = d["gold_bpb"].get(noise)
            cells.append(est(bpb) if bpb else "n/t")
            if d is one:
                continue
            room = d["room"].get(noise)
            cells.append(f"{room[3]:.3f}" if room else "n/t")
        lines.append("\\texttt{" + noise.replace("_", "\\_") + "} & " + " & ".join(cells) + " \\\\")
    (out / f"exploratory_{task}.tex").write_text("\n".join(lines) + "\n")


def table_seven(seven: dict, task: str, out: Path) -> None:
    """Bolmo-7B exploratory checks: final - parent retention on two item sets, and the clustered Holm p."""
    order = T1_ORDER if task == "t1" else T2_ORDER

    def est(v):
        star = "$^{*}$" if v[4] < 0.05 else ""
        ci = f"[{v[1]:+.3f}, {v[2]:+.3f}]".replace("-", "$-$").replace("+", "$+$")
        return f"{_num(v[0])}{star} {{\\scriptsize {ci}}} & {v[3]}"

    lines = []
    for noise in order:
        c = seven[task][noise]
        cl = c["cluster"]
        clp = "--" if cl is None else ("$<$0.001" if cl < 0.001 else f"{cl:.3f}")
        lines.append("\\texttt{" + noise.replace("_", "\\_") + "} & " + est(c["pair"]) + " & " + est(c["same"])
                     + f" & {clp} \\\\")
    (out / f"seven_{task}.tex").write_text("\n".join(lines) + "\n")


def table_segmentation(seg: dict, out: Path) -> None:
    """Segmentation of the parent and copy errors (scripts/exploratory_segmentation.py).

    segmentation.tex (main text): per set, digits per parent token, clean EM of the parent and the final model
    on the order IDs with 18 digits, and final - parent in the repeat cell for repeated digits and letters.
    digits.tex (appendix): clean EM by the longest digit string of the gold, for the three models of each set.
    """
    def diff(v):
        star = "$^{*}$" if v[1] > 0 or v[2] < 0 else ""
        return ("0.000" if abs(v[0]) < 0.0005 else _num(v[0])) + star

    lines, full = [], []
    for size in ("1B", "7B", "8B"):
        cb, rk = seg["clean_by_digits"][size], seg["repeat_by_kind"][size]
        lines.append(f"{SETS[size].split(' set')[0]} & {seg['digit_grouping'][size]['digits_per_token']:.2f} & "
                     f"{cb['11+']['parent']:.2f} & {cb['11+']['final']:.2f} & {diff(rk['digits']['diff'])} & "
                     f"{diff(rk['letters or other']['diff'])} \\\\")
        for b, label in (("1-6", "1--6"), ("7-10", "7--10"), ("11+", "11 or more")):
            name = SETS[size].split(" set")[0] if b == "1-6" else ""
            full.append(f"{name} & {label} & {cb[b]['n']} & {cb[b]['parent']:.3f} & {cb[b]['stage1']:.3f} & "
                        f"{cb[b]['final']:.3f} \\\\")
        full.append("" if size == "8B" else "\\midrule")
    (out / "segmentation.tex").write_text("\n".join(lines) + "\n")
    (out / "digits.tex").write_text("\n".join(full).rstrip() + "\n")


def table_probe(probe: dict, out: Path, hat: dict | None = None) -> None:
    """String probe (docs/preregistration_digits.md).

    probe.tex (appendix): exact match per format and length, for the three models of each set.
    probe_tests.tex (appendix): the six primary tests and the equivalence test of the first probe, the three
    tests of the Blama-8B set (star: Holm p < 0.05) and, with the TFree-HAT records, G1 to G3 (star: p < 0.05;
    one test of a direction, no Holm).
    probe_hat.tex (appendix): exact match of the three models of the TFree-HAT probe, plain digits per length and
    the other two formats over all lengths.
    """
    sizes = [s for s in PROBE_ORDER if s in probe["accuracy"]]
    label = {"digits": "Digits", "grouped": "With hyphens", "letters": "Letters"}
    lines = []
    for fmt in ("digits", "grouped", "letters"):
        lengths = sorted(probe["accuracy"][sizes[0]][fmt], key=int)
        for n in lengths:
            cells = [f"{probe['accuracy'][s][fmt][n][role]:.3f}" if role in probe["accuracy"][s][fmt][n] else "--"
                     for s in sizes for role in ("parent", "stage1", "final")]
            lines.append(f"{label[fmt] if n == lengths[0] else ''} & {n} & " + " & ".join(cells) + " \\\\")
        lines.append("" if fmt == "letters" else "\\midrule")
    (out / "probe.tex").write_text("\n".join(lines).rstrip() + "\n")

    name = {"1B": "Bolmo-1B", "7B": "Bolmo-7B", "8B": "Bwen-8B"}
    text = {"H1": ("7B", "F $-$ P"), "H2": ("1B", "F $-$ P"), "H3": ("7B", "Hyphens"), "H4": ("1B", "Hyphens"),
            "H5": ("7B", "Set"), "H6": ("1B", "Set")}
    short = {"supported": "yes", "not supported": "no", "opposite": "no (opp.)"}
    lines = []
    for h, (size, contrast) in text.items():
        if h in probe["tests"]:
            v, lo, hi, _, holm_p, verdict = probe["tests"][h]
            star = "$^{*}$" if holm_p < 0.05 else ""
            lines.append(f"{h} & {name[size]} & {contrast} & {_num(v)} [{_num(lo)}, {_num(hi)}]{star} & {short[verdict]} \\\\")
    if probe.get("equivalence"):
        v, lo, hi, _, ok = probe["equivalence"]
        est = "0.000" if abs(v) < 0.0005 else _num(v)
        zero = lambda x: "0.000" if abs(x) < 0.0005 else _num(x)  # noqa: E731
        lines.append(f"H7 & Bwen-8B & Equal & {est} [{zero(lo)}, {zero(hi)}] & {'yes' if ok else 'no'} \\\\")
    blama = {"B1": "F $-$ P", "B2": "Hyphens", "B3": "Set"}
    if any(h in probe["tests"] for h in blama):
        lines.append("\\midrule")
    for h, contrast in blama.items():
        if h in probe["tests"]:
            v, lo, hi, _, holm_p, verdict = probe["tests"][h]
            star = "$^{*}$" if holm_p < 0.05 else ""
            lines.append(f"{h} & Blama-8B & {contrast} & {_num(v)} [{_num(lo)}, {_num(hi)}]{star} & {short[verdict]} \\\\")
    if hat and hat.get("tests"):
        lines.append("\\midrule")
        zero = lambda x: "0.000" if abs(x) < 0.0005 else _num(x)  # noqa: E731
        rows = {"G1": ("HAT 8B", "Equal", zero), "G2": ("HAT 8B", "Recipe", zero),
                "G3": ("HAT 7B", "EM", lambda x: f"{x:.3f}")}
        for h, (model, contrast, fmt) in rows.items():
            if h in hat["tests"]:
                v, lo, hi, _, p, verdict = hat["tests"][h]
                star = "$^{*}$" if p is not None and p < 0.05 else ""
                lines.append(f"{h} & {model} & {contrast} & {fmt(v)} [{fmt(lo)}, {fmt(hi)}]{star} & {short[verdict]} \\\\")
    (out / "probe_tests.tex").write_text("\n".join(lines) + "\n")

    if hat and hat.get("accuracy"):
        names = {"hat8b|parent": "Llama 3.1 8B", "hat8b|final": "TFree-HAT 8B", "hat7b|final": "TFree-HAT 7B"}
        lines = []
        for m, name in names.items():
            acc = hat["accuracy"].get(m)
            if not acc:
                continue
            digits = [f"{acc['digits'][n]:.3f}" for n in sorted(acc["digits"], key=int)]
            pooled = [f"{np.mean(list(acc[fmt].values())):.3f}" for fmt in ("grouped", "letters")]
            lines.append(f"{name} & " + " & ".join(digits + pooled) + " \\\\")
        (out / "probe_hat.tex").write_text("\n".join(lines) + "\n")


def table_language(seg: dict, out: Path) -> None:
    """Family-A DiD for the English and the Hinglish carrier sentences (T1), per set; star: 95% interval without 0."""
    lines = []
    for noise in T1_ORDER:
        cells = []
        for size in ("1B", "7B", "8B"):
            for lang in ("english", "hinglish"):
                v = seg["language"][size][noise][lang]
                cells.append(_num(v[0]) + ("$^{*}$" if v[1] > 0 or v[2] < 0 else ""))
        lines.append("\\texttt{" + noise.replace("_", "\\_") + "} & " + " & ".join(cells) + " \\\\")
    (out / "language.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1-t1", default="results/main_t1/results/main")
    ap.add_argument("--r1-t2", default="results/t2_main")
    ap.add_argument("--r7", default="results/main_7b")
    ap.add_argument("--r8", default="results/main_8b")
    ap.add_argument("--t1-data", default="data/processed/t1_identifiers.jsonl", help="clean T1 items (templates)")
    ap.add_argument("--canonical", default="results/canonical_v2_main")
    ap.add_argument("--runs", default="results/runs_t1/results/runs")
    ap.add_argument("--forced", nargs="+", default=["results/force_t1/results/runs", "results/force_split_t1/results/runs"])
    ap.add_argument("--noisy-shots", default="results/noisy_shots_main")
    ap.add_argument("--canonical-8b", default="results/canonical_8b")
    ap.add_argument("--exploratory", default="results/exploratory/exploratory.json",
                    help="output of scripts/exploratory.py (appendix table)")
    ap.add_argument("--segmentation", default="results/exploratory/segmentation.json",
                    help="output of scripts/exploratory_segmentation.py (Figure 2b, segmentation tables)")
    ap.add_argument("--probe", default="results/strings_main", help="string probe records (docs/preregistration_digits.md)")
    ap.add_argument("--probe-blama", default="results/strings_blama", help="string probe records of the Blama-8B set")
    ap.add_argument("--probe-hat", default="results/strings_hat", help="string probe records of the TFree-HAT models")
    ap.add_argument("--probe-blama-bf16", default="results/dtype_blama", help="bfloat16 records of the Blama-8B set (G2)")
    ap.add_argument("--probe-data", default="data/processed/tp_strings.jsonl")
    ap.add_argument("--out", default="paper/figures")
    ap.add_argument("--cached", action="store_true", help="plot from figure_data.json; do not compute again")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "figure_data.json"
    if args.cached:
        data = json.loads(cache.read_text())
    else:
        data = {"effects": effect_data(args), "canonical": canonical_data(args), "repeat": repeat_data(args),
                "shots": shots_data(args), "seven": seven_data(args),
                "rq2": {"1B": rq2_data(args.canonical, "bolmo1b", "em_strict"), "8B": rq2_data(args.canonical_8b, "bwen8b", "em_nfc")}}
        data["probe"] = probe_data(args.probe, args.probe_data, args.probe_blama)
        data["hat"] = hat_data(args.probe_hat, args.probe_blama_bf16, args.probe_data)
        cache.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    seg = json.loads(Path(args.segmentation).read_text())
    style()
    fig_effects(data["effects"], out / "effects.pdf", seg["retention_a"])
    fig_shots_modes(data, out / "shots_modes.pdf")
    with plt.rc_context(COLUMN):  # column-wide figures: a little larger text
        fig_repeat(data["repeat"], out / "repeat.pdf")
    fig_answers(data["effects"], out / "answers.pdf")
    if data.get("probe"):
        with plt.rc_context(COLUMN):
            fig_probe(data["probe"], out / "probe.pdf")
    tables = out.parent / "tables"
    tables.mkdir(exist_ok=True)
    table_clean(data["effects"], tables)
    table_segmentation(seg, tables)
    table_language(seg, tables)
    if data.get("probe"):
        table_probe(data["probe"], tables, data.get("hat"))
    expl = json.loads(Path(args.exploratory).read_text())
    for task in ("t1", "t2"):
        table_effects(data["effects"], task, tables)
        table_effects(data["effects"], task, tables, sizes=("7B",), name="effects7b")
        table_seven(data["seven"], task, tables)
        table_exploratory(expl, data["shots"], task, tables)
    print(f"wrote {sorted(p.name for p in out.glob('*'))}")


if __name__ == "__main__":
    main()

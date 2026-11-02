"""Figures for the paper draft (paper/figures/), computed from the records of the preregistered runs.

    python scripts/make_figures.py

The estimates are the ones of the confirmatory and secondary scripts: the same functions, metrics,
families and Holm correction (1B: strict EM; 8B: NFC EM). The numbers that each figure shows are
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
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from secondary_8b import _rows, families  # noqa: E402

from bytebench.analysis import failure_type, load  # noqa: E402

# Validated categorical slots (light surface): 1B and 8B; answer types; patching groups.
SIZE = {"1B": "#2a78d6", "8B": "#eb6834"}
MARKER = {"1B": "o", "8B": "s"}
ANSWER = {"as written": "#6250d6", "clean form": "#1baf7a", "other": "#a3a29c"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLUMN = {"font.size": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5}

T1_ORDER = ["antspeak", "random_case", "separator_swap", "homoglyph", "space_delete", "punct_insert",
            "space_insert", "drop", "zero_width", "repeat"]
T2_ORDER = ["joiner_insert", "zero_width", "vowel_split", "punct_insert", "nukta_decompose", "nukta_precompose"]
SETS = {"1B": "Bolmo-1B set (parent OLMo-2 1B)", "8B": "Bwen-8B set (parent Qwen3-8B-Base)"}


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

def fig_effects(data: dict, out: Path) -> None:
    """Three effect panels (DiD, interface, training) for every noise cell, 1B against 8B."""
    rows = [("t1", n) for n in T1_ORDER] + [("t2", n) for n in T2_ORDER]
    ypos, y = [], 0.0
    for i, (task, _) in enumerate(rows):
        if i and task != rows[i - 1][0]:
            y += 0.9  # gap between the tasks
        ypos.append(y)
        y += 1
    panels = [("A", "(a) Total effect\nfinal $-$ parent (DiD)"),
              ("B", "(b) Byte interface\nStage 1 $-$ parent (retention)"),
              ("C", "(c) Stage-2 training\nfinal $-$ Stage 1 (retention)")]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 3.9), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (fam, title) in zip(axes, panels):
        recessive(ax)
        for (task, noise), yy in zip(rows, ypos):
            for size, dy in (("1B", -0.18), ("8B", 0.18)):
                v = data[size][task][fam].get(noise)
                if v is None or v[0] is None:  # 8B nukta cells: invisible after NFC, not tested
                    continue
                est, lo, hi, _, p = v
                ax.plot([lo, hi], [yy + dy] * 2, color=SIZE[size], linewidth=1.1, solid_capstyle="round", zorder=2)
                ax.plot(est, yy + dy, MARKER[size], markersize=4.2, zorder=3, markeredgewidth=1.0,
                        markeredgecolor=SIZE[size], markerfacecolor=SIZE[size] if p < 0.05 else "white")
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("Difference in exact match")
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
    handles += [Line2D([], [], marker="o", color=INK2, markersize=4.2, linewidth=0, label="Holm $p<0.05$"),
                Line2D([], [], marker="o", color=INK2, markerfacecolor="white", markersize=4.2, linewidth=0,
                       label="not significant")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03),
               handlelength=1.6, columnspacing=1.4)
    fig.savefig(out)
    plt.close(fig)


def fig_canonical(data: dict, out: Path) -> None:
    """RQ2: retention difference final − parent in copy and canonical mode, and the answer types."""
    noises = [b.split("@")[0] for b in PRIMARY]
    order = sorted(noises, key=lambda n: data["retention"][n]["contrast"][0]) + ["pooled"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.03, 3.9), gridspec_kw={"height_ratios": [1, 1.25], "hspace": 0.62})
    recessive(a1)
    # Mode colors as in panel (b): copy = the ID as written, canonical = the clean form.
    mode_color = {"copy": ANSWER["as written"], "canonical": ANSWER["clean form"]}
    for i, n in enumerate(order):
        r = data["retention"][n]
        for mode, dy, mk in (("copy", -0.16, "o"), ("canonical", 0.16, "D")):
            est, lo, hi = r[mode][:3]
            a1.plot([lo, hi], [i + dy] * 2, color=mode_color[mode], linewidth=1.0, zorder=2)
            a1.plot(est, i + dy, mk, markersize=4 if mk == "o" else 3.6, color=mode_color[mode], zorder=3)
        a1.plot([r["copy"][0], r["canonical"][0]], [i - 0.16, i + 0.16], color=INK2, linewidth=0.5, alpha=0.6)
    a1.axhline(len(order) - 1.5, color=GRID, linewidth=0.8)
    a1.set_yticks(range(len(order)), order)
    mono(a1, a1.get_yticklabels(), 7)
    a1.get_yticklabels()[-1].set_fontweight("bold")
    a1.set_ylim(len(order) - 0.4, -0.6)
    a1.set_xlabel("Retention difference, final $-$ parent")
    a1.tick_params(axis="y", length=0)
    a1.set_title("(a) Copy and canonical mode", loc="left", pad=14)
    a1.legend(handles=[Line2D([], [], marker="o", color=mode_color["copy"], markersize=4, label="copy"),
                       Line2D([], [], marker="D", color=mode_color["canonical"], markersize=3.6, label="canonical")],
              loc="lower right", bbox_to_anchor=(1.0, 0.99), frameon=False, ncol=2, handlelength=1.4,
              borderaxespad=0.1, columnspacing=1.0)

    a2.spines[["top", "right", "left"]].set_visible(False)
    labels, y = [], 0
    for n in order[:-1]:
        for role, short in (("parent", "parent"), ("final", "final")):
            c = data["answers"][f"{n}|{role}"]
            total, left = sum(c.values()), 0.0
            for kind in ("clean form", "as written", "other"):
                w = c.get(kind, 0) / total
                a2.barh(y, w, left=left, height=0.78, color=ANSWER[kind], edgecolor="white", linewidth=1.0)
                if kind != "other" and w >= 0.15:
                    a2.text(left + w / 2, y, f"{w:.2f}", ha="center", va="center", fontsize=6.5,
                            color="white" if kind == "as written" else INK)
                left += w
            labels.append(f"{n} · {short}" if role == "parent" else short)
            y += 1
        y += 0.35
    ys = [i + 0.35 * (i // 2) for i in range(len(labels))]
    a2.set_yticks(ys, labels)
    mono(a2, a2.get_yticklabels(), 7)
    a2.set_ylim(ys[-1] + 0.6, -0.6)
    a2.set_xlim(0, 1)
    a2.set_xlabel("Share of noisy draws (canonical mode)")
    a2.tick_params(axis="y", length=0)
    a2.set_title("(b) Answers to noisy IDs in canonical mode", loc="left")
    a2.legend(handles=[Patch(color=ANSWER[k], label=lab) for k, lab in
                       (("clean form", "clean form (correct)"), ("as written", "ID as written"), ("other", "other"))],
              loc="upper center", bbox_to_anchor=(0.4, -0.28), ncol=3, frameon=False, handlelength=1.2)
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
    """Copy mode: what each model writes for a noisy ID, at 1B and 8B."""
    cells = [("t1", n) for n in ["zero_width", "antspeak", "random_case", "repeat"]]
    cells += [("t2", "zero_width"), ("t2", "joiner_insert")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 1.95), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, size in zip(axes, ("1B", "8B")):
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
                labels.append(f"{task.upper()} {n} · {role}" if j == 0 else role)
                ys.append(y)
        ax.set_yticks(ys, labels)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".5", ".75", "1"])
        ax.set_ylim(ys[-1] + 0.7, -0.7)
        ax.set_title(f"({'ab'[size == '8B']}) {SETS[size]}", loc="left")
        ax.set_xlabel("Share of noisy draws (copy mode)")
        ax.tick_params(axis="x", length=2.5)
        ax.tick_params(axis="y", length=0)
    mono(axes[0], axes[0].get_yticklabels())
    fig.legend(handles=[Patch(color=ANSWER[k], label=lab) for k, lab in
                        (("as written", "ID as written (correct)"), ("clean form", "clean form (noise removed)"),
                         ("other", "other error"))],
               loc="upper center", bbox_to_anchor=(0.55, 1.06), ncol=3, frameon=False, handlelength=1.2)
    fig.savefig(out)
    plt.close(fig)


# --- tables (LaTeX) -----------------------------------------------------------------------------

def _num(x: float) -> str:
    return f"{x:+.3f}".replace("+", "$+$").replace("-", "$-$")


def table_clean(data: dict, out: Path) -> None:
    """Clean exact match per model (1B: strict EM; 8B: NFC EM, and strict EM for T2)."""
    names = {"1B": ("OLMo-2 1B", "Bolmo-1B-Stage1", "Bolmo-1B"), "8B": ("Qwen3-8B-Base", "Bwen-8B-Stage1", "Bwen-8B")}
    lines = []
    for size in ("1B", "8B"):
        metric = "em_strict" if size == "1B" else "em_nfc"
        for role, name in zip(("parent", "stage1", "final"), names[size]):
            t1, t2 = (data[size][t]["clean"][f"{role}|{metric}"] for t in ("t1", "t2"))
            t2s = data[size]["t2"]["clean"][f"{role}|em_strict"]
            lines.append(f"{name} & {role.replace('stage1', 'Stage 1')} & {t1:.3f} & {t2:.3f} & {t2s:.3f} \\\\")
        lines.append("\\midrule" if size == "1B" else "")
    (out / "clean.tex").write_text("\n".join(lines).rstrip() + "\n")


def table_effects(data: dict, task: str, out: Path) -> None:
    """All confirmatory estimates of one task: families A, B and C at 1B and 8B, with 95% CIs."""
    order = T1_ORDER if task == "t1" else T2_ORDER
    lines = []
    for noise in order:
        est, ci = [noise.replace("_", "\\_")], [""]
        for size in ("1B", "8B"):
            for fam in ("A", "B", "C"):
                v = data[size][task][fam].get(noise)
                if v is None or v[0] is None:
                    est.append("--" if size == "1B" else "n/t")
                    ci.append("")
                    continue
                star = "$^{*}$" if v[4] < 0.05 else ""
                est.append(f"{_num(v[0])}{star}")
                ci.append(f"\\scriptsize[{v[1]:+.3f}, {v[2]:+.3f}]".replace("-", "$-$").replace("+", "$+$"))
        lines.append("\\texttt{" + est[0] + "} & " + " & ".join(est[1:]) + " \\\\")
        lines.append(" & ".join(ci) + " \\\\[1pt]")
    (out / f"effects_{task}.tex").write_text("\n".join(lines) + "\n")


def table_exploratory(expl: dict, task: str, out: Path) -> None:
    """Exploratory reanalyses (scripts/exploratory.py) per noise type: 1B and 8B columns.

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
        shots = one.get("shot_design", {}).get(noise)
        cells.append(est(shots[2]) if shots else "--")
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1-t1", default="results/main_t1/results/main")
    ap.add_argument("--r1-t2", default="results/t2_main")
    ap.add_argument("--r8", default="results/main_8b")
    ap.add_argument("--canonical", default="results/canonical_v2_main")
    ap.add_argument("--runs", default="results/runs_t1/results/runs")
    ap.add_argument("--forced", nargs="+", default=["results/force_t1/results/runs", "results/force_split_t1/results/runs"])
    ap.add_argument("--exploratory", default="results/exploratory/exploratory.json",
                    help="output of scripts/exploratory.py (appendix table)")
    ap.add_argument("--out", default="paper/figures")
    ap.add_argument("--cached", action="store_true", help="plot from figure_data.json; do not compute again")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "figure_data.json"
    if args.cached:
        data = json.loads(cache.read_text())
    else:
        data = {"effects": effect_data(args), "canonical": canonical_data(args), "repeat": repeat_data(args)}
        cache.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    style()
    fig_effects(data["effects"], out / "effects.pdf")
    with plt.rc_context(COLUMN):  # column-wide figures: a little larger text
        fig_canonical(data["canonical"], out / "canonical.pdf")
        fig_repeat(data["repeat"], out / "repeat.pdf")
    fig_answers(data["effects"], out / "answers.pdf")
    tables = out.parent / "tables"
    tables.mkdir(exist_ok=True)
    table_clean(data["effects"], tables)
    expl = json.loads(Path(args.exploratory).read_text())
    for task in ("t1", "t2"):
        table_effects(data["effects"], task, tables)
        table_exploratory(expl, task, tables)
    print(f"wrote {sorted(p.name for p in out.glob('*'))}")


if __name__ == "__main__":
    main()

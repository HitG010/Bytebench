"""Preregistered tests of the shot design (RQ1), as in docs/preregistration_noisy_shots.md.

    python scripts/confirmatory_shots.py --results results/noisy_shots_main
    python scripts/confirmatory_shots.py --results results/canonical_v2_pilot2 \\
        --clean-shots results/pilot_t1/results --pilot   # design check on pilot data (items 0-99)

The same items and noise draws run with clean shots (T1 main run) and with noisy shots (2 of 4 shots
show the noise). Measure: conditional retention. For one noise type and one shot design: the items that
both models answer correctly when clean; per item, (second model's noisy EM) - (first model's), seeds
averaged. Strict EM, copy mode.

- Primary (1 test): the design contrast, final - parent, noisy shots - clean shots, on items that
  qualify in both designs, pooled over SELECTED (one value per item: the mean over its noise types).
- Family S (10 tests, Holm): the design contrast for each noise type.
- Family N (10 tests, Holm): final - parent retention with noisy shots, for each noise type.
- Sensitivity: the same tests with whole carrier templates resampled.
- Secondary: the contrast pooled over UNSELECTED; the contrast with normalized EM and contains; the
  DiD with noisy shots; Stage 1 against the parent and final against Stage 1, also with the
  punct_insert control subtracted per item; EM per cell; what the models write for a noisy ID.

Items are always in sorted order, so the bootstrap does not depend on the hash seed of the process.
Writes confirmatory_shots.md next to the results.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from analyze_canonical import per_item

from bytebench.analysis import failure_type, load
from bytebench.schema import read_jsonl
from bytebench.specs import load_specs
from bytebench.stats import Estimate, cluster_bootstrap, holm, paired_bootstrap

TASK = "t1_identifiers"
ROLES = ["parent", "stage1", "final"]
BLOCKS = ["antspeak@1.0", "drop@0.1", "homoglyph@0.2", "punct_insert@0.1", "random_case@0.5", "repeat@0.1",
          "separator_swap@1.0", "space_delete@1.0", "space_insert@0.1", "zero_width@0.1"]
# Noise types that change the ID and have a significant family A advantage in the T1 main run.
SELECTED = ["antspeak@1.0", "homoglyph@0.2", "random_case@0.5", "separator_swap@1.0"]
# Noise types that change the ID, without such an advantage (repeat: a predicted disadvantage;
# space_delete: no retained item changed). A check of selection on significance.
UNSELECTED = ["drop@0.1", "space_insert@0.1", "zero_width@0.1"]
CONTROL = "punct_insert@0.1"
MAIN_RECORDS = 11_260  # prompts per model
MIN_SAME = 0.99  # environment check: share of clean-shot outputs that must equal the T1 main run


def block_of(r: dict) -> str:
    return f"{r['perturbation']}@{r['rate']}"


def clean_shot_values(rows: list[dict], metric: str = "em_strict") -> dict:
    """values[(role, block)][id] = (clean value, noisy value averaged over seeds), with clean shots."""
    clean, noisy = defaultdict(dict), defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["perturbation"] == "clean":
            clean[r["role"]][r["id"]] = float(r[metric])
        elif block_of(r) in BLOCKS:
            noisy[(r["role"], block_of(r))][r["id"]].append(float(r[metric]))
    return {(role, block): {i: (clean[role][i], float(np.mean(v))) for i, v in d.items() if i in clean[role]}
            for (role, block), d in noisy.items()}


def noisy_shot_values(rows: list[dict], metric: str = "em_strict") -> dict:
    """values[(role, block)][id] as in clean_shot_values; here each block has its own clean run."""
    return {(role, block): d for (role, mode, block), d in per_item(rows, metric).items() if mode == "copy"}


def retention(values: dict, a: str, b: str, block: str) -> dict[str, float]:
    """Per item that both models answer correctly when clean: b noisy value - a noisy value."""
    va, vb = values.get((a, block), {}), values.get((b, block), {})
    return {i: vb[i][1] - va[i][1] for i in va if i in vb and va[i][0] == 1 and vb[i][0] == 1}


def design_contrast(noisy: dict, clean: dict, blocks: list[str], a: str = "parent", b: str = "final") -> dict[str, float]:
    """Per item: retention difference with noisy shots - with clean shots, on the noise types where
    the item qualifies in both designs; the mean over these noise types."""
    parts = defaultdict(list)
    for block in blocks:
        rn, rc = retention(noisy, a, b, block), retention(clean, a, b, block)
        for i in rn.keys() & rc.keys():
            parts[i].append(rn[i] - rc[i])
    return {i: float(np.mean(v)) for i, v in parts.items()}


def controlled(values: dict, a: str, b: str, block: str) -> dict[str, float]:
    """Retention difference under a noise type minus the one under the context control, per item."""
    r, c = retention(values, a, b, block), retention(values, a, b, CONTROL)
    return {i: r[i] - c[i] for i in r.keys() & c.keys()}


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


def family(cells: dict[str, dict], templates: dict[str, str]) -> list[list]:
    """Table rows: n, item estimate, Holm p, cluster interval, cluster Holm p."""
    names = sorted(cells)
    items = {n: estimate(cells[n]) for n in names}
    clusters = {n: clustered(cells[n], templates) for n in names}
    p_i = holm([items[n].p if items[n] else 1.0 for n in names])
    p_c = holm([clusters[n].p if clusters[n] else 1.0 for n in names])
    return [[n, len(cells[n]), fmt(items[n]), fmt_p(pi), fmt(clusters[n]), fmt_p(pc)]
            for n, pi, pc in zip(names, p_i, p_c)]


FAMILY_HEADER = ["Noise", "n", "Estimate [95% CI]", "Holm p", "Template clusters", "Holm p"]


def environment_check(check_rows: list[dict], clean_rows: list[dict]) -> str:
    """Share of the clean-shot outputs of this kernel that are the same as in the T1 main run."""
    main = {(r["role"], r["key"]): r["pred"] for r in clean_rows}
    same = sum(main[(r["role"], r["key"])] == r["pred"] for r in check_rows)
    share = same / max(1, len(check_rows))
    verdict = "passed" if len(check_rows) and share >= MIN_SAME else "FAILED: rerun the clean-shot condition (section 3)"
    return f"Environment check {verdict}: {same} of {len(check_rows)} clean-shot outputs are the same as in the T1 main run."


def design_check(rows: list[dict], clean_rows: list[dict], pilot: bool) -> list[str]:
    problems = []
    roles = sorted({r["role"] for r in rows})
    if roles != sorted(ROLES):
        problems.append(f"roles {roles}")
    if any(r.get("shots", "clean") == "clean" for r in rows):
        problems.append("records with clean shots")
    if {r["shots"] for r in rows} != set(BLOCKS):
        problems.append(f"noise blocks {sorted({r['shots'] for r in rows})}")
    pinned = {s.role: s.revision for s in load_specs(triplets=["bolmo1b"])}
    if any(pinned[r["role"]] != r["revision"] for r in rows):
        problems.append("revisions are not the pinned ones")
    counts = {m: sum(r["role"] == m for r in rows) for m in roles}
    if not pilot:
        ids = sorted({r["id"] for r in rows})
        if ids[0] != "t1-00100" or ids[-1] != "t1-00999" or len(ids) != 900:
            problems.append(f"items {ids[0]}..{ids[-1]} ({len(ids)})")
        if set(counts.values()) != {MAIN_RECORDS}:
            problems.append(f"records per model {counts}")
        if {r.get("dtype") for r in rows} != {"float32"}:
            problems.append(f"dtypes {sorted({str(r.get('dtype')) for r in rows})}")
        draws = {r["key"]: r["gold"] for r in clean_rows if r["perturbation"] != "clean"}
        here = {r["key"]: r["gold"] for r in rows if r["perturbation"] != "clean"}
        if draws != here:
            problems.append("the noise draws are not those of the clean-shot run")
    status = "passed" if not problems else "FAILED: " + "; ".join(problems)
    return [f"Design check {status}. Records per model: {counts}.", ""]


def answer_shares(rows: list[dict], block: str, role: str) -> str:
    """Share of noisy draws that a model writes as written / in the clean form / otherwise."""
    c = Counter()
    for r in rows:
        if r["role"] == role and r["perturbation"] != "clean" and block_of(r) == block:
            kind = failure_type(r, r.get("canonical"))
            c["written" if kind == "correct" else "clean" if kind == "normalized" else "other"] += 1
    n = sum(c.values()) or 1
    return f"{c['written'] / n:.3f} / {c['clean'] / n:.3f} / {c['other'] / n:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/noisy_shots_main")
    ap.add_argument("--clean-shots", default="results/main_t1/results/main", help="the T1 main run")
    ap.add_argument("--check", default="results/noisy_shots_check", help="clean-shot outputs of this kernel (environment check)")
    ap.add_argument("--t1-data", default="data/processed/t1_identifiers.jsonl", help="clean T1 items (templates)")
    ap.add_argument("--pilot", action="store_true", help="pilot data: skip the checks of the main-run items and counts")
    args = ap.parse_args()

    rows = [r for r in load(Path(args.results) / TASK) if r["triplet"] == "bolmo1b" and r["mode"] == "copy"
            and r.get("shots", "clean") != "clean"]
    clean_rows = [r for r in load(Path(args.clean_shots) / TASK) if r["triplet"] == "bolmo1b" and r["mode"] == "copy"]
    templates = {r["id"]: r["meta"]["template"] for r in read_jsonl(Path(args.t1_data))}
    noisy, clean = noisy_shot_values(rows), clean_shot_values(clean_rows)

    out = [f"# Shot design: preregistered tests ({args.results})", ""]
    if args.pilot:
        out += ["**Pilot data: design check only, not a result.**", ""]
    out += design_check(rows, clean_rows, args.pilot)
    if not args.pilot:
        check_rows = [r for r in load(Path(args.check) / TASK) if r["triplet"] == "bolmo1b"]
        out += [environment_check(check_rows, clean_rows), ""]

    both =design_contrast(noisy, clean, SELECTED)
    e, c = estimate(both), clustered(both, templates)
    out += ["## Primary test", "",
            "Design contrast, final − parent retention, noisy shots − clean shots, pooled over "
            f"{', '.join(b.split('@')[0] for b in SELECTED)}: {fmt(e)}, n = {len(both)}, p = {fmt_p(e.p)}.",
            f"With template clusters: {fmt(c)}, p = {fmt_p(c.p)}.",
            "The prediction is supported if the estimate is negative and p < 0.05.", ""]

    out += ["## Family S: design contrast per noise type (Holm over 10)", ""]
    out += table(FAMILY_HEADER, family({b: design_contrast(noisy, clean, [b]) for b in BLOCKS}, templates))
    out += ["## Family N: final − parent retention with noisy shots (Holm over 10)", ""]
    out += table(FAMILY_HEADER, family({b: retention(noisy, "parent", "final", b) for b in BLOCKS}, templates))

    un = design_contrast(noisy, clean, UNSELECTED)
    out += ["## Secondary (not confirmatory)", "",
            f"Design contrast pooled over {', '.join(b.split('@')[0] for b in UNSELECTED)} (noise types not selected "
            f"for a significant advantage): {fmt(estimate(un))}, n = {len(un)}, p = {fmt_p(estimate(un).p)}.", ""]

    lines = []
    for metric in ["em_strict", "em_norm", "contains"]:
        n_, c_ = noisy_shot_values(rows, metric), clean_shot_values(clean_rows, metric)
        d = design_contrast(n_, c_, SELECTED)
        lines.append([metric, len(d), fmt(estimate(d)), fmt_p(estimate(d).p)])
    out += ["Design contrast, pooled over the selected noise types, per metric:", ""]
    out += table(["Metric", "n", "Estimate [95% CI]", "p"], lines)

    lines = []
    for b in BLOCKS:
        ids = sorted(noisy[("parent", b)].keys() & noisy[("final", b)].keys() & clean[("parent", b)].keys() & clean[("final", b)].keys())
        did = {name: np.array([(v[("parent", b)][i][0] - v[("parent", b)][i][1]) - (v[("final", b)][i][0] - v[("final", b)][i][1])
                               for i in ids]) for name, v in (("n", noisy), ("c", clean))}
        lines.append([b, len(ids), fmt(paired_bootstrap(did["c"])), fmt(paired_bootstrap(did["n"]))])
    out += ["DiD final − parent (positive: the byte model loses less), the same items in both designs:", ""]
    out += table(["Noise", "n", "Clean shots", "Noisy shots"], lines)

    for label, a, b in (("Stage 1 − parent", "parent", "stage1"), ("final − Stage 1", "stage1", "final")):
        out += [f"{label} retention with noisy shots (Holm over 10; second table: {CONTROL} subtracted per item, Holm over 9):", ""]
        out += table(FAMILY_HEADER, family({x: retention(noisy, a, b, x) for x in BLOCKS}, templates))
        out += table(FAMILY_HEADER, family({x: controlled(noisy, a, b, x) for x in BLOCKS if x != CONTROL}, templates))

    lines = []
    for b in BLOCKS:
        for role in ROLES:
            n_, c_ = noisy[(role, b)], clean[(role, b)]
            lines.append([b, role, f"{np.mean([x[0] for x in c_.values()]):.3f}", f"{np.mean([x[1] for x in c_.values()]):.3f}",
                          f"{np.mean([x[0] for x in n_.values()]):.3f}", f"{np.mean([x[1] for x in n_.values()]):.3f}"])
    out += ["Strict EM per cell:", ""]
    out += table(["Noise", "Model", "Clean shots: clean", "noisy", "Noisy shots: clean", "noisy"], lines)

    lines = [[b, role, answer_shares(clean_rows, b, role), answer_shares(rows, b, role)]
             for b in BLOCKS for role in ("parent", "final")]
    out += ["Noisy draws: as written / clean form / other (the noise removed = clean form):", ""]
    out += table(["Noise", "Model", "Clean shots", "Noisy shots"], lines)

    text = "\n".join(out) + "\n"
    (Path(args.results) / "confirmatory_shots.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

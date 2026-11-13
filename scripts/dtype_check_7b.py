"""Precision check of the Bolmo-7B set: the float16 results against bfloat16, the dtype of the released models
(docs/preregistration_digits.md, section 7).

    python scripts/dtype_check_7b.py

The bfloat16 records (results/dtype_7b) hold the same prompts as three cells of the float16 runs:

- T1, items t1-00100..t1-00399 that have a repeat draw: clean and repeat (results/main_7b);
- T2, the main items that have a nukta_precompose draw: clean and nukta_precompose (results/main_7b);
- the string probe, plain digit strings (results/strings_main).

For each cell and model: the share of prompts with the same answer, and exact match in both dtypes. For each
cell: the final - parent estimate in both dtypes on the same items (paired bootstrap). A result of the paper
holds in bfloat16 if the bfloat16 estimate has the same sign and its 95% interval does not contain 0.
Writes dtype_check_7b.md in --bf16 (or to --out).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bytebench.analysis import load
from bytebench.schema import read_jsonl
from bytebench.stats import Estimate, paired_bootstrap

TRIPLET = "bolmo7b"
METRIC = "em_strict"
ROLES = ["parent", "stage1", "final"]
LONG = {14, 18, 22}


def _fmt(e: Estimate | None) -> str:
    return "–" if e is None else f"{e.value:+.3f} [{e.lo:+.3f}, {e.hi:+.3f}] (n={e.n})"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
        ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def records(folder: Path, dtype: str) -> dict[str, dict[str, dict]]:
    """{role: {key: record}} of the Bolmo-7B copy-mode records with clean shots in one dtype."""
    out: dict[str, dict[str, dict]] = {}
    if not folder.exists():
        return out
    for r in load(folder):
        if r["triplet"] == TRIPLET and r["mode"] == "copy" and r.get("shots", "clean") == "clean" and r["dtype"] == dtype:
            out.setdefault(r["role"], {})[r["key"]] = r
    return out


def agreement(a: dict[str, dict], b: dict[str, dict]) -> list:
    keys = sorted(a.keys() & b.keys())
    same = sum(a[k]["pred"] == b[k]["pred"] for k in keys)
    return [len(keys), same, f"{np.mean([a[k][METRIC] for k in keys]):.3f}", f"{np.mean([b[k][METRIC] for k in keys]):.3f}"]


def retention(rec: dict[str, dict[str, dict]], noise: str, keys: set[str]) -> Estimate | None:
    """Final - parent noisy EM on the items that both copy correctly when clean (records limited to ``keys``)."""
    by = {role: {} for role in ("parent", "final")}
    for role in by:
        for k, r in rec.get(role, {}).items():
            if k in keys:
                by[role].setdefault(r["id"], {})[r["perturbation"]] = r[METRIC]
    ids = sorted(i for i, d in by["parent"].items() if {"clean", noise} <= d.keys() and {"clean", noise} <= by["final"].get(i, {}).keys()
                 and d["clean"] == 1 and by["final"][i]["clean"] == 1)
    return paired_bootstrap(np.array([by["final"][i][noise] - by["parent"][i][noise] for i in ids])) if len(ids) >= 2 else None


def did(rec: dict[str, dict[str, dict]], noise: str, keys: set[str]) -> Estimate | None:
    by = {role: {} for role in ("parent", "final")}
    for role in by:
        for k, r in rec.get(role, {}).items():
            if k in keys:
                by[role].setdefault(r["id"], {})[r["perturbation"]] = r[METRIC]
    ids = sorted(i for i, d in by["parent"].items() if {"clean", noise} <= d.keys() and {"clean", noise} <= by["final"].get(i, {}).keys())
    v = [(by["parent"][i]["clean"] - by["parent"][i][noise]) - (by["final"][i]["clean"] - by["final"][i][noise]) for i in ids]
    return paired_bootstrap(np.array(v)) if len(ids) >= 2 else None


def gap(rec: dict[str, dict[str, dict]], keys: set[str]) -> Estimate | None:
    ids = sorted(k for k in keys if k in rec.get("parent", {}) and k in rec.get("final", {}))
    return paired_bootstrap(np.array([rec["final"][k][METRIC] - rec["parent"][k][METRIC] for k in ids])) if len(ids) >= 2 else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16", default="results/dtype_7b")
    ap.add_argument("--main", default="results/main_7b")
    ap.add_argument("--probe", default="results/strings_main")
    ap.add_argument("--probe-data", default="data/processed/tp_strings.jsonl")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    md = ["# Bolmo-7B: float16 against bfloat16", ""]
    agree, claims = [], []
    cells = [("T1, clean and repeat", "t1_identifiers", Path(args.main)),
             ("T2, clean and nukta_precompose", "t2_devanagari", Path(args.main)),
             ("Probe, plain digit strings", "tp_strings", Path(args.probe))]
    for name, folder, f16_root in cells:
        bf = records(Path(args.bf16) / folder, "bfloat16")
        f16 = records(f16_root / folder, "float16")
        if not bf:
            md += [f"{name}: no bfloat16 records.", ""]
            continue
        keys = set.intersection(*[set(bf[role]) & set(f16.get(role, {})) for role in bf])
        for role in ROLES:
            if role in bf and role in f16:
                agree.append([name, role] + agreement({k: f16[role][k] for k in keys}, {k: bf[role][k] for k in keys}))
        if folder == "t1_identifiers":
            claims.append([name, "final − parent retention, repeat", _fmt(retention(f16, "repeat", keys)), _fmt(retention(bf, "repeat", keys))])
        elif folder == "t2_devanagari":
            claims.append([name, "DiD, nukta_precompose", _fmt(did(f16, "nukta_precompose", keys)), _fmt(did(bf, "nukta_precompose", keys))])
        else:
            meta = {d["id"]: d["meta"] for d in read_jsonl(args.probe_data)}
            long_keys = {k for k in keys if meta[k.split("|")[0]]["length"] in LONG}
            claims.append([name, "final − parent, 14 to 22 digits", _fmt(gap(f16, long_keys)), _fmt(gap(bf, long_keys))])
            claims.append([name, "final − parent, 6 and 10 digits", _fmt(gap(f16, keys - long_keys)), _fmt(gap(bf, keys - long_keys))])

    md += ["## 1. Answers", ""]
    md += table(["Cell", "Model", "Prompts", "Same answer", "EM float16", "EM bfloat16"], agree)
    md += ["## 2. Results in both dtypes (the same items)", ""]
    md += table(["Cell", "Contrast", "float16 [95% CI]", "bfloat16 [95% CI]"], claims)

    text = "\n".join(md) + "\n"
    path = Path(args.out) if args.out else Path(args.bf16) / "dtype_check_7b.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(text)


if __name__ == "__main__":
    main()

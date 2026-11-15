"""Precision check of the Blama-8B set: float16 against bfloat16 on the plain digit strings of the string probe
(docs/preregistration_blama.md, section 10).

    python scripts/dtype_check_blama.py

The bfloat16 records (results/dtype_blama) hold the 300 plain digit strings of the float16 run
(results/strings_blama). For each model: the share of prompts with the same answer, and exact match in both
dtypes. Then final - parent in both dtypes on the same items (paired bootstrap). B1 holds in bfloat16 if the
bfloat16 estimate on the 180 long strings has the sign of the float16 estimate and its 95% interval does not
contain 0. Writes dtype_check_blama.md in --bf16 (or to --out).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from dtype_check_7b import LONG, ROLES, _fmt, agreement, gap, table

from bytebench.analysis import load
from bytebench.schema import read_jsonl

TRIPLET, TASK = "blama8b", "tp_strings"


def records(folder: Path, dtype: str) -> dict[str, dict[str, dict]]:
    """{role: {key: record}} of the Blama-8B copy-mode records with clean shots in one dtype."""
    out: dict[str, dict[str, dict]] = {}
    for r in load(folder) if folder.exists() else []:
        if r["triplet"] == TRIPLET and r["mode"] == "copy" and r.get("shots", "clean") == "clean" and r["dtype"] == dtype:
            out.setdefault(r["role"], {})[r["key"]] = r
    return out


def holds(f16, bf16) -> bool:
    """The rule of section 10: the same sign, and the bfloat16 interval does not contain 0."""
    return bool(np.sign(bf16.value) == np.sign(f16.value) and (bf16.lo > 0 or bf16.hi < 0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16", default="results/dtype_blama")
    ap.add_argument("--f16", default="results/strings_blama")
    ap.add_argument("--data", default="data/processed/tp_strings.jsonl")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    bf = records(Path(args.bf16) / TASK, "bfloat16")
    f16 = records(Path(args.f16) / TASK, "float16")
    if set(bf) != set(ROLES):
        print(f"bfloat16 records of {sorted(bf)}; expected the three models")
        return 1
    keys = set.intersection(*[set(bf[role]) & set(f16[role]) for role in ROLES])
    meta = {d["id"]: d["meta"] for d in read_jsonl(args.data)}
    long_keys = {k for k in keys if meta[k.split("|")[0]]["length"] in LONG}
    f_long, b_long = gap(f16, long_keys), gap(bf, long_keys)

    md = ["# Blama-8B: float16 against bfloat16 (plain digit strings)", "", "## 1. Answers", ""]
    md += table(["Model", "Prompts", "Same answer", "EM float16", "EM bfloat16"],
                [[role] + agreement({k: f16[role][k] for k in keys}, {k: bf[role][k] for k in keys}) for role in ROLES])
    md += ["## 2. Final − parent in both dtypes (the same items)", ""]
    md += table(["Strings", "float16 [95% CI]", "bfloat16 [95% CI]"],
                [["14 to 22 digits (B1)", _fmt(f_long), _fmt(b_long)],
                 ["6 and 10 digits", _fmt(gap(f16, keys - long_keys)), _fmt(gap(bf, keys - long_keys))]])
    md += [f"B1 in bfloat16: **{'holds' if holds(f_long, b_long) else 'does not hold'}** "
           "(rule: the same sign, and the bfloat16 interval does not contain 0).", ""]

    text = "\n".join(md) + "\n"
    path = Path(args.out) if args.out else Path(args.bf16) / "dtype_check_blama.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

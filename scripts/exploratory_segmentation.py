"""Exploratory analyses of the parent's segmentation and of the test scale (not preregistered).

    python scripts/exploratory_segmentation.py

We planned them on 13 November 2026, after a second pre-submission review, with all results known
(docs/exploratory_segmentation.md). They use the records of the preregistered copy-mode runs with clean
shots (1B and 7B: strict EM; 8B: NFC EM) and the same paired bootstrap (10,000 resamples, seed 0).

1. Digit grouping of the parent tokenizers: digits per token inside the digit strings of the clean T1 golds.
2. Clean T1 exact match by the longest digit string of the gold (1-6, 7-10, 11 or more digits).
3. Repeat cell by the kind of the repeated characters (digits, letters or other characters, both): final -
   parent on the items that both models answer correctly when clean.
4. Family A (final - parent) as conditional retention on the items that both models answer correctly when
   clean, for every set and task; Holm within each set and task.
5. Family A on the log-odds scale (marginal interaction, 0.5 continuity correction, item bootstrap).
6. Family A DiD for the English and the Hinglish carrier sentences (T1).
7. Holm correction over all family-A tests of the three sets and both tasks.
8. Precomposed nukta letters (U+0958-U+095F) in MASSIVE hi-IN and in the T2 items.

Writes segmentation.md and segmentation.json to --out.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from confirmatory_8b import INVISIBLE
from exploratory import item_tables, items, table
from exploratory_7b import pair_retention
from secondary_8b import _rows

from bytebench.schema import read_jsonl
from bytebench.specs import load_specs
from bytebench.stats import Estimate, holm, paired_bootstrap

ROLES = ["parent", "stage1", "final"]
FOLDERS = {"t1": "t1_identifiers", "t2": "t2_devanagari"}
SETS = {  # size -> (triplet, metric)
    "1B": ("bolmo1b", "em_strict"),
    "7B": ("bolmo7b", "em_strict"),
    "8B": ("bwen8b", "em_nfc"),
}
DIGIT_BINS = ["1-6", "7-10", "11+"]
REPEAT_KINDS = ["digits", "letters or other", "both"]
LANGS = ["english", "hinglish"]


def _est(e: Estimate, p: float | None = None) -> list:
    return [e.value, e.lo, e.hi, e.n, e.p if p is None else p]


def _fmt(v: list | None) -> str:
    return "–" if v is None else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"


def _p(p: float) -> str:
    return "<0.0001" if p == 0 else f"{p:.3g}"


# --- 1. tokenizers -------------------------------------------------------------------------------

def digit_strings(text: str) -> list[str]:
    return re.findall(r"[0-9]+", text)


def digit_grouping(golds: list[str]) -> dict:
    """Per parent tokenizer: mean digits per token inside digit strings of 4 or more digits, and an example.

    Needs the tokenizer files (Hugging Face cache or network); a tokenizer that cannot load is skipped.
    """
    from transformers import AutoTokenizer

    strings = sorted({s for g in golds for s in digit_strings(g) if len(s) >= 4})
    out = {}
    for size, (triplet, _) in SETS.items():
        (spec,) = load_specs(triplets=[triplet], roles=["parent"])
        try:
            tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
        except Exception as err:  # noqa: BLE001 (offline, no cache)
            out[size] = {"repo": spec.repo, "error": type(err).__name__}
            continue
        n_tok = sum(len(tok(s, add_special_tokens=False)["input_ids"]) for s in strings)
        example = tok.convert_ids_to_tokens(tok(" OD644252611415552699", add_special_tokens=False)["input_ids"])
        out[size] = {"repo": spec.repo, "strings": len(strings),
                     "digits_per_token": sum(map(len, strings)) / n_tok, "example": " | ".join(example)}
    return out


# --- 2. clean accuracy by digit-string length ----------------------------------------------------

def digit_bin(gold: str) -> str:
    n = max([len(s) for s in digit_strings(gold)] or [0])
    return "1-6" if n <= 6 else "7-10" if n <= 10 else "11+"


def clean_by_digits(rows: list[dict], metric: str) -> dict:
    """{bin: {"n": items, role: clean EM}}; the bin "11+" is the order-ID format "OD" + 18 digits."""
    by: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["perturbation"] == "clean":
            by[digit_bin(r["gold"])][r["role"]].append(float(r[metric]))
    return {b: {"n": len(by[b]["parent"]), **{role: float(np.mean(by[b][role])) for role in ROLES}}
            for b in DIGIT_BINS if b in by}


def long_digit_difference(rows: list[dict], metric: str) -> list:
    """Final - parent clean EM on the items with a digit string of 11 or more digits (paired bootstrap)."""
    clean = {role: {r["id"]: float(r[metric]) for r in rows if r["role"] == role and r["perturbation"] == "clean"
                    and digit_bin(r["gold"]) == "11+"} for role in ("parent", "final")}
    ids = sorted(clean["parent"])
    return _est(paired_bootstrap(np.array([clean["final"][i] - clean["parent"][i] for i in ids])))


# --- 3. repeat cell by the repeated characters ---------------------------------------------------

def repeated_kind(noisy: str, clean: str) -> str:
    """Which characters the repeat noise added: digits, letters or other characters, or both."""
    added, i = [], 0
    for ch in noisy:
        if i < len(clean) and ch == clean[i]:
            i += 1
        else:
            added.append(ch)
    if i != len(clean) or not added:
        raise ValueError(f"not a repeat draw: {noisy!r} from {clean!r}")
    digits = sum(c.isdigit() for c in added)
    return "digits" if digits == len(added) else "letters or other" if digits == 0 else "both"


def repeat_by_kind(rows: list[dict], metric: str) -> dict:
    """{kind: {"n", "parent", "final", "diff": estimate}} on items that both models copy correctly when clean."""
    clean, noisy = item_tables(rows, metric)
    kind = {r["id"]: repeated_kind(r["gold"], r["canonical"]) for r in rows
            if r["perturbation"] == "repeat" and r["role"] == "parent"}
    ids = [i for i in items(clean, noisy, ("parent", "final"), "repeat")
           if clean["parent"][i] == 1 and clean["final"][i] == 1]
    out = {}
    for k in REPEAT_KINDS:
        sub = [i for i in ids if kind[i] == k]
        p = np.array([noisy["parent"]["repeat"][i] for i in sub])
        f = np.array([noisy["final"]["repeat"][i] for i in sub])
        out[k] = {"n": len(sub), "parent": float(p.mean()), "final": float(f.mean()),
                  "diff": _est(paired_bootstrap(f - p))}
    return out


# --- 4-7. family A on other scales and subsets ---------------------------------------------------

def family_a(clean: dict, noisy: dict, noises: list[str]) -> dict:
    """{noise: (ids, per-item DiD values)} for final - parent, as in the confirmatory tests."""
    out = {}
    for noise in noises:
        ids = items(clean, noisy, ("parent", "final"), noise)
        out[noise] = (ids, np.array([(clean["parent"][i] - noisy["parent"][noise][i])
                                     - (clean["final"][i] - noisy["final"][noise][i]) for i in ids]))
    return out


def log_odds_interaction(clean: dict, noisy: dict, noise: str, n_resamples: int = 2000, seed: int = 0) -> list:
    """(final noisy - final clean) - (parent noisy - parent clean) in log-odds of exact match; > 0: the
    byte model loses less. Marginal over the items of the cell; 0.5 is added to each count."""
    ids = items(clean, noisy, ("parent", "final"), noise)
    arr = {(role, c): np.array([(clean[role][i] if c == "clean" else noisy[role][noise][i]) for i in ids])
           for role in ("parent", "final") for c in ("clean", "noisy")}

    def value(idx: np.ndarray) -> float:
        def lo(x: np.ndarray) -> float:
            s = float(x[idx].sum())
            return math.log((s + 0.5) / (len(idx) - s + 0.5))
        return (lo(arr[("final", "noisy")]) - lo(arr[("final", "clean")])) \
            - (lo(arr[("parent", "noisy")]) - lo(arr[("parent", "clean")]))

    rng = np.random.default_rng(seed)
    n = len(ids)
    boots = [value(rng.integers(0, n, n)) for _ in range(n_resamples)]
    lo_, hi_ = np.quantile(boots, [0.025, 0.975])
    return [value(np.arange(n)), float(lo_), float(hi_), n]


def by_language(fam: dict, lang: dict[str, str]) -> dict:
    """{noise: {language: estimate}} of the family-A DiD for the items of each carrier language."""
    out = {}
    for noise, (ids, v) in fam.items():
        out[noise] = {}
        for name in LANGS:
            mask = np.array([lang[i] == name for i in ids])
            out[noise][name] = _est(paired_bootstrap(v[mask])) if mask.sum() >= 2 else None
    return out


# --- 8. nukta letters in natural text ------------------------------------------------------------

def _pre(text: str) -> bool:
    return any(0x958 <= ord(c) <= 0x95F for c in text)


def _dec(text: str) -> bool:
    """A base letter + U+093C (nukta) that has a precomposed form U+0958-U+095F."""
    return any(b == "़" and a in "कखगजडढफय" for a, b in zip(text, text[1:]))


def nukta_prevalence(massive: Path, t2_clean: Path) -> dict:
    utts = [json.loads(line)["utt"] for line in massive.open(encoding="utf-8") if line.strip()]
    spans = [r["span"] for r in read_jsonl(t2_clean)]
    letters = Counter(c for u in utts for c in u if 0x958 <= ord(c) <= 0x95F)
    return {
        "utterances": len(utts),
        "with_precomposed": sum(_pre(u) for u in utts),
        "with_decomposed": sum(_dec(u) for u in utts),
        "with_any_nukta": sum(_pre(u) or "़" in u for u in utts),
        "precomposed_letters": {f"U+{ord(c):04X}": n for c, n in letters.most_common()},
        "t2_items": len(spans),
        "t2_with_precomposed": sum(_pre(s) for s in spans),
    }


# --- main ----------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1-t1", default="results/main_t1/results/main")
    ap.add_argument("--r1-t2", default="results/t2_main")
    ap.add_argument("--r7", default="results/main_7b")
    ap.add_argument("--r8", default="results/main_8b")
    ap.add_argument("--massive", default="data/raw/massive/hi-IN.jsonl")
    ap.add_argument("--t2-clean", default="data/processed/t2_clean.jsonl")
    ap.add_argument("--no-tokenizers", action="store_true", help="skip the digit grouping (needs the tokenizer files)")
    ap.add_argument("--out", default="results/exploratory")
    args = ap.parse_args()

    results = {("1B", "t1"): args.r1_t1, ("1B", "t2"): args.r1_t2, ("7B", "t1"): args.r7, ("7B", "t2"): args.r7,
               ("8B", "t1"): args.r8, ("8B", "t2"): args.r8}
    data: dict = {"clean_by_digits": {}, "long_digits": {}, "repeat_by_kind": {}, "retention_a": {}, "log_odds": {},
                  "language": {}, "global_holm": {}}
    md = ["# Exploratory analyses: the parent's segmentation and the test scale (not preregistered)", ""]
    tests = []  # (size, task, noise, estimate, in-family Holm p) for the global correction

    rows_t1 = {}
    for (size, task), folder in results.items():
        triplet, metric = SETS[size]
        rows = _rows(folder, FOLDERS[task], triplet)
        clean, noisy = item_tables(rows, metric)
        skip = INVISIBLE if (size, task) == ("8B", "t2") else set()
        noises = [n for n in sorted(noisy["parent"]) if n not in skip]
        fam = family_a(clean, noisy, noises)
        ests = {n: paired_bootstrap(v) for n, (_, v) in fam.items()}
        for n, p in zip(noises, holm([ests[n].p for n in noises])):
            tests.append((size, task, n, ests[n], p))

        pr = pair_retention(clean, noisy, noises)
        adj = dict(zip(pr, holm([e.p for _, e in pr.values()])))
        data["retention_a"][f"{size} {task}"] = {n: _est(e, adj[n])[:3] + [k, adj[n]] for n, (k, e) in pr.items()}
        data["log_odds"][f"{size} {task}"] = {n: log_odds_interaction(clean, noisy, n) for n in noises}
        if task == "t1":
            rows_t1[size] = rows
            lang = {r["id"]: r["lang"] for r in rows if r["perturbation"] == "clean"}
            data["language"][size] = by_language(fam, lang)

    md += ["## 1. Digit grouping of the parent tokenizers", ""]
    if not args.no_tokenizers:
        golds = [r["gold"] for r in rows_t1["1B"] if r["perturbation"] == "clean" and r["role"] == "parent"]
        data["digit_grouping"] = digit_grouping(golds)
        md += table(["Set", "Parent", "Digits per token", "Tokens of ` OD644252611415552699`"],
                    [[s, d["repo"], f"{d['digits_per_token']:.2f}" if "digits_per_token" in d else d["error"],
                      d.get("example", "–")] for s, d in data["digit_grouping"].items()])

    md += ["## 2. Clean T1 exact match by the longest digit string of the gold", "",
           "The 49 items with 11 or more digits are the order IDs of the format `OD` + 18 digits.", ""]
    lines = []
    for size, rows in rows_t1.items():
        cb = clean_by_digits(rows, SETS[size][1])
        data["clean_by_digits"][size] = cb
        data["long_digits"][size] = long_digit_difference(rows, SETS[size][1])
        lines += [[size, b, cb[b]["n"]] + [f"{cb[b][role]:.3f}" for role in ROLES] for b in DIGIT_BINS]
    md += table(["Set", "Longest digit string", "n", "Parent", "Stage 1", "Final"], lines)
    md += table(["Set", "Final − parent, 11+ digits [95% CI]", "n"],
                [[s, _fmt(v), v[3]] for s, v in data["long_digits"].items()])

    md += ["## 3. Repeat cell by the repeated characters", "",
           "Items that the parent and the final model copy correctly when clean; noisy exact match.", ""]
    lines = []
    for size, rows in rows_t1.items():
        rk = repeat_by_kind(rows, SETS[size][1])
        data["repeat_by_kind"][size] = rk
        lines += [[size, k, rk[k]["n"], f"{rk[k]['parent']:.3f}", f"{rk[k]['final']:.3f}", _fmt(rk[k]["diff"])]
                  for k in REPEAT_KINDS]
    md += table(["Set", "Repeated characters", "n", "Parent", "Final", "Final − parent [95% CI]"], lines)

    md += ["## 4. Family A as conditional retention, and 5. on the log-odds scale", "",
           "Retention: final − parent noisy exact match on the items that both copy correctly when clean "
           "(Holm within set and task). Log-odds: (final noisy − clean) − (parent noisy − clean); "
           "positive: the byte model loses less.", ""]
    lines = []
    for size, task, noise, e, p in tests:
        key = f"{size} {task}"
        ret, lo = data["retention_a"][key].get(noise), data["log_odds"][key][noise]
        lines.append([key, noise, f"{e.value:+.3f} [{e.lo:+.3f}, {e.hi:+.3f}]", _p(p),
                      _fmt(ret), _p(ret[4]) if ret else "–", ret[3] if ret else "–",
                      f"{lo[0]:+.2f} [{lo[1]:+.2f}, {lo[2]:+.2f}]"])
    md += table(["Cell", "Noise type", "DiD [95% CI]", "Holm p", "Retention [95% CI]", "Holm p", "n", "Log-odds [95% CI]"],
                lines)

    md += ["## 6. Family A DiD by the language of the carrier sentence (T1)", ""]
    lines = [[size, noise] + [_fmt(d[name]) + (f" (n={d[name][3]})" if d[name] else "") for name in LANGS]
             for size, by in data["language"].items() for noise, d in by.items()]
    md += table(["Set", "Noise type", "English", "Hinglish"], lines)

    md += ["## 7. Holm correction over all family-A tests", ""]
    adj = holm([e.p for *_, e, _ in tests])
    changed = []
    for (size, task, noise, e, p_fam), p_all in zip(tests, adj):
        data["global_holm"][f"{size} {task} {noise}"] = [e.value, e.p, p_fam, p_all]
        if (p_fam < 0.05) != (p_all < 0.05):
            changed.append([f"{size} {task}", noise, f"{e.value:+.3f}", _p(p_fam), _p(p_all)])
    data["global_holm_tests"] = len(tests)
    md += [f"{len(tests)} tests. Verdicts that change from the correction within the family:", ""]
    md += table(["Cell", "Noise type", "DiD", "Holm p, family", "Holm p, all tests"], changed)

    md += ["## 8. Precomposed nukta letters in natural text", ""]
    if Path(args.massive).exists() and Path(args.t2_clean).exists():
        nk = nukta_prevalence(Path(args.massive), Path(args.t2_clean))
        data["nukta"] = nk
        md += [f"MASSIVE hi-IN: {nk['with_precomposed']} of {nk['utterances']} utterances "
               f"({100 * nk['with_precomposed'] / nk['utterances']:.1f}%) have a precomposed nukta letter; "
               f"{nk['with_decomposed']} have a decomposed one; {nk['with_any_nukta']} have a nukta of either kind. "
               f"T2: {nk['t2_with_precomposed']} of {nk['t2_items']} clean spans have a precomposed letter.", "",
               "Letters: " + ", ".join(f"{k} {v}" for k, v in nk["precomposed_letters"].items()), ""]
    else:
        md += ["(MASSIVE or the T2 data is not here: run scripts/fetch_massive.py and scripts/build_data.py.)", ""]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "segmentation.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    (out / "segmentation.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

"""How the parent tokenizers split the plain digit strings of the string probe.

    python scripts/digit_tokens.py                      # all four sets
    python scripts/digit_tokens.py --triplets blama8b   # needs access to meta-llama/Meta-Llama-3-8B

For each parent tokenizer (pinned revision) and each length: the number of digits in each token of the string,
inside its carrier sentence, for the main items (tp-00150 and higher). The predictions of
docs/preregistration_blama.md use this check; it runs no model.
"""

from __future__ import annotations

import argparse
from collections import Counter

from transformers import AutoTokenizer

from bytebench.schema import read_jsonl
from bytebench.specs import load_specs

SMOKE_ITEMS = 150


def token_sizes(tok, left: str, span: str, right: str) -> tuple[int, ...]:
    """Characters of ``span`` in each token that covers a part of it."""
    enc = tok(left + span + right, return_offsets_mapping=True, add_special_tokens=False)
    start, end = len(left), len(left) + len(span)
    return tuple(min(b, end) - max(a, start) for a, b in enc["offset_mapping"] if b > start and a < end)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--triplets", nargs="+", default=["bolmo1b", "bolmo7b", "bwen8b", "blama8b"])
    ap.add_argument("--data", default="data/processed/tp_strings.jsonl")
    args = ap.parse_args()

    items = [d for d in read_jsonl(args.data)
             if int(d["id"].split("-")[1]) >= SMOKE_ITEMS and d["meta"]["format"] == "digits"]
    for spec in load_specs(triplets=args.triplets, roles=["parent"]):
        tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
        patterns: dict[int, Counter] = {}
        for d in items:
            patterns.setdefault(d["meta"]["length"], Counter())[token_sizes(tok, d["left"], d["span"], d["right"])] += 1
        sizes = [s for by in patterns.values() for pat, n in by.items() for s in pat for _ in range(n)]
        print(f"{spec.repo} ({spec.revision[:10]}): {len(items)} strings, "
              f"{sum(sizes) / len(sizes):.2f} digits per token")
        for length in sorted(patterns):
            top = ", ".join(f"{'-'.join(map(str, pat))} ({n})" for pat, n in patterns[length].most_common(4))
            print(f"  {length:>2} digits: {len(patterns[length])} patterns; {top}")


if __name__ == "__main__":
    main()

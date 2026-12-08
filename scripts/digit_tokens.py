"""How the parent tokenizers, and the word splitter of the TFree-HAT models, split the plain digit strings of the
string probe.

    python scripts/digit_tokens.py                      # all four sets
    python scripts/digit_tokens.py --triplets blama8b   # needs access to meta-llama/Meta-Llama-3-8B
    python scripts/digit_tokens.py --triplets hat8b blama8b                 # Llama 3.1 and Llama 3 (gated)
    python scripts/digit_tokens.py --triplets hat8b hat7b --roles final     # HAT words (needs hat-splitter)

For each model (pinned revision) and each length: the number of digits in each unit of the string, inside its
carrier sentence, for the main items (tp-00150 and higher). A unit is a token of a subword model, or a word of the
HAT splitter (with the max_word_size of the model's config). The predictions of docs/preregistration_blama.md and
docs/preregistration_hat.md use this check; it runs no model.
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


def word_sizes(splitter, left: str, span: str, right: str, max_word_size: int) -> tuple[int, ...]:
    """Bytes of ``span`` in each HAT word that covers a part of it."""
    words = [bytes(w) for w in splitter.split_with_limit(left + span + right, max_word_size)]
    start = len(left.encode())
    end = start + len(span.encode())
    sizes, pos = [], 0
    for w in words:
        a, b = pos, pos + len(w)
        pos = b
        if b > start and a < end:
            sizes.append(min(b, end) - max(a, start))
    return tuple(sizes)


def hat_units(spec):
    """(left, span, right) -> word sizes, with the splitter settings of the pinned config; unit name; note."""
    import json

    from hat_splitter import HATSplitter
    from huggingface_hub import hf_hub_download

    cfg = json.load(open(hf_hub_download(spec.repo, "config.json", revision=spec.revision)))
    if cfg.get("special_token_dict"):
        raise SystemExit(f"{spec.repo}: special tokens in the splitter config; this check does not handle them")
    splitter, limit = HATSplitter(), int(cfg["max_word_size"])
    return (lambda left, span, right: word_sizes(splitter, left, span, right, limit)), "word", f"max_word_size {limit}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--triplets", nargs="+", default=["bolmo1b", "bolmo7b", "bwen8b", "blama8b"])
    ap.add_argument("--roles", nargs="+", default=["parent"])
    ap.add_argument("--data", default="data/processed/tp_strings.jsonl")
    args = ap.parse_args()

    items = [d for d in read_jsonl(args.data)
             if int(d["id"].split("-")[1]) >= SMOKE_ITEMS and d["meta"]["format"] == "digits"]
    for spec in load_specs(triplets=args.triplets, roles=args.roles):
        if spec.kind == "hat":
            units, unit, note = hat_units(spec)
        elif spec.kind == "subword":
            tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
            units, unit, note = (lambda left, span, right, tok=tok: token_sizes(tok, left, span, right)), "token", ""
        else:
            raise SystemExit(f"{spec.name}: no unit check for a model of kind {spec.kind}")
        patterns: dict[int, Counter] = {}
        for d in items:
            patterns.setdefault(d["meta"]["length"], Counter())[units(d["left"], d["span"], d["right"])] += 1
        sizes = [s for by in patterns.values() for pat, n in by.items() for s in pat for _ in range(n)]
        print(f"{spec.repo} ({spec.revision[:10]}{', ' + note if note else ''}): {len(items)} strings, "
              f"{sum(sizes) / len(sizes):.2f} digits per {unit}")
        for length in sorted(patterns):
            top = ", ".join(f"{'-'.join(map(str, pat))} ({n})" for pat, n in patterns[length].most_common(4))
            print(f"  {length:>2} digits: {len(patterns[length])} patterns; {top}")


if __name__ == "__main__":
    main()

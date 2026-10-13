"""Show what each model actually reads for clean vs perturbed strings. CPU only; downloads tokenizers.

For each pair it reports the number of input units (subword tokens or bytes) and whether the two
strings give identical IDs. Identical IDs mean the perturbation is invisible to that model (for
example, NFC in the Qwen tokenizer removes the nukta precomposed/decomposed difference).

    python scripts/inspect_tokenizers.py --triplets bolmo1b bwen8b
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from bytebench.specs import load_specs

PAIRS = [
    ("separator", "WH-1000XM5", "WH 1000 XM5"),
    ("homoglyph", "SBIN0001234", "SB\u0406N0001234"),
    ("zero_width", "SBIN0001234", "SBIN0\u200b001234"),
    ("fullwidth", "560034", "\uff15\uff16\uff10\uff10\uff13\uff14"),
    ("nukta_precompose", "\u091c\u093c\u0930\u0942\u0930", "\u095b\u0930\u0942\u0930"),  # ज़रूर
    ("vowel_split", "\u0906\u091c", "\u0905\u093e\u091c"),  # आज
    ("joiner_insert", "\u0915\u094d\u0937\u092e\u093e", "\u0915\u094d\u200d\u0937\u092e\u093e"),  # क्षमा
    ("romanized_variant", "mera order abhi tak nahi aaya", "mera order abi tak nhi aaya"),
    ("script_switch", "mera order abhi tak nahi aaya", "\u092e\u0947\u0930\u093e order \u0905\u092d\u0940 \u0924\u0915 \u0928\u0939\u0940\u0902 \u0906\u092f\u093e"),
]
COMPRESSION = {
    "english": "My order has not been delivered yet, please check it quickly.",
    "hinglish": "Mera order abhi tak deliver nahi hua, please jaldi check karo.",
    "hindi": "\u092e\u0947\u0930\u093e \u0911\u0930\u094d\u0921\u0930 \u0905\u092d\u0940 \u0924\u0915 \u0921\u093f\u0932\u0940\u0935\u0930 \u0928\u0939\u0940\u0902 \u0939\u0941\u0906, \u0915\u0943\u092a\u092f\u093e \u091c\u0932\u094d\u0926\u0940 \u091c\u093e\u0901\u091a \u0915\u0930\u0947\u0902\u0964",
}


def _normalizer(tok) -> str:
    base = getattr(tok, "hf_tokenizer", tok)  # Bolmo wraps the parent's tokenizer
    backend = getattr(base, "backend_tokenizer", None)
    return str(backend.normalizer) if backend is not None and backend.normalizer is not None else "None"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--triplets", nargs="+", default=["bolmo1b"])
    ap.add_argument("--out", default="results/tokenizers.json")
    args = ap.parse_args()

    report = []
    for spec in load_specs(triplets=args.triplets):
        tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision, trust_remote_code=spec.kind == "byte")
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
        entry = {"model": spec.name, "repo": spec.repo, "revision": spec.revision, "kind": spec.kind,
                 "normalizer": _normalizer(tok)}
        entry["pairs"] = [
            {"name": name, "clean_units": len(enc(a)), "perturbed_units": len(enc(b)), "invisible": enc(a) == enc(b)}
            for name, a, b in PAIRS
        ]
        entry["bytes_per_unit"] = {
            k: round(len(s.encode("utf-8")) / len(enc(s)), 2) for k, s in COMPRESSION.items()
        }
        report.append(entry)
        print(f"\n{spec.name} ({spec.repo}) normalizer={entry['normalizer']}")
        for p in entry["pairs"]:
            flag = "INVISIBLE" if p["invisible"] else ""
            print(f"  {p['name']:<18} {p['clean_units']:>3} -> {p['perturbed_units']:>3} units {flag}")
        print(f"  bytes/unit: {entry['bytes_per_unit']}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

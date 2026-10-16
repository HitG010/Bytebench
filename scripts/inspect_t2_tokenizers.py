"""For each T2 noise draw: does each model read different input units than for the clean text? CPU only.

A draw is invisible to a model when the clean and the noisy text give the same IDs (for example, an
NFC normalizer removes the difference between the two nukta forms). Also reports input units and
UTF-8 bytes per unit of the clean texts.

    python scripts/inspect_t2_tokenizers.py --config configs/t2_pilot.yaml --triplets bolmo1b bwen8b
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml
from inspect_tokenizers import _normalizer
from transformers import AutoTokenizer

from bytebench.schema import load_examples
from bytebench.specs import load_specs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/t2_pilot.yaml")
    ap.add_argument("--triplets", nargs="+", default=["bolmo1b", "bwen8b"])
    ap.add_argument("--out", default="results/t2_tokenizers.json")
    args = ap.parse_args()
    data = yaml.safe_load(open(args.config))["data"]
    clean = {ex.id: ex for ex in load_examples(data["clean"])}
    perturbed = load_examples(data["perturbed"])

    report = []
    for spec in load_specs(triplets=args.triplets):
        tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision, trust_remote_code=spec.kind == "byte")
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
        units = {i: len(enc(ex.context)) for i, ex in clean.items()}
        n_bytes = sum(len(ex.context.encode("utf-8")) for ex in clean.values())
        seen = defaultdict(lambda: [0, 0, 0])  # draws, invisible, extra units
        for ex in perturbed:
            ids = enc(ex.context)
            c = seen[f"{ex.perturbation}@{ex.rate}"]
            c[0] += 1
            c[1] += ids == enc(clean[ex.id].context)
            c[2] += len(ids) - units[ex.id]
        entry = {"model": spec.name, "repo": spec.repo, "revision": spec.revision, "kind": spec.kind,
                 "normalizer": _normalizer(tok), "bytes_per_unit": round(n_bytes / sum(units.values()), 2),
                 "noise": {k: {"draws": n, "invisible": inv / n, "extra_units": extra / n}
                           for k, (n, inv, extra) in sorted(seen.items())}}
        report.append(entry)
        print(f"\n{spec.name} normalizer={entry['normalizer']} bytes/unit={entry['bytes_per_unit']}")
        for k, v in entry["noise"].items():
            print(f"  {k:<22} draws {v['draws']:>4}  invisible {v['invisible']:.2f}  extra units {v['extra_units']:+.2f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

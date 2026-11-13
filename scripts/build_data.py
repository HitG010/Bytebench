"""Build the clean set and its perturbed draws from a config (default configs/experiment.yaml).

    python scripts/build_data.py
    python scripts/build_data.py --config configs/t1_main.yaml
    python scripts/build_data.py --config configs/t2_pilot.yaml   # needs scripts/fetch_massive.py first
    python scripts/build_data.py --config configs/strings_main.yaml   # string probe (no noise)

T1 items are generated. T2 items come from ``data.source`` (MASSIVE hi-IN); its SHA-256 must be
``data.source_sha256``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml

from bytebench.data import generate_identifiers, generate_strings, load_massive_hi
from bytebench.perturb import PerturbSpec, perturb_dataset
from bytebench.schema import save_examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    data = cfg["data"]

    if "source" in data:
        digest = hashlib.sha256(Path(data["source"]).read_bytes()).hexdigest()
        if digest != data["source_sha256"]:
            raise SystemExit(f"{data['source']}: SHA-256 {digest} is not {data['source_sha256']}")
        clean = load_massive_hi(data["source"], data["n_examples"], seed=cfg["seed"],
                                min_slot=data.get("min_slot", 100), oversample=data.get("oversample", ()),
                                mark=data.get("mark", False))
    elif data.get("generator") == "strings":  # string probe: n_per_cell items per (length, format)
        clean = generate_strings(data["n_per_cell"], seed=cfg["seed"])
    else:
        clean = generate_identifiers(data["n_examples"], seed=cfg["seed"])
    save_examples(data["clean"], clean)
    print(f"clean: {len(clean)} items -> {data['clean']}")
    print("  slots:", dict(Counter(ex.slot for ex in clean)))

    # A perturbation may set its own seeds (e.g. more draws for a noise type that few IDs can show).
    kept, rejected = [], {}
    for p in cfg["perturbations"]:
        specs = [PerturbSpec(p["name"], r, p.get("target", "answer")) for r in p["rates"]]
        k, rej = perturb_dataset(clean, specs, p.get("seeds", data["seeds"]))
        kept += k
        rejected.update(rej)
    save_examples(data["perturbed"], kept)
    print(f"perturbed: {len(kept)} draws -> {data['perturbed']}")
    print("  kept per perturbation:", json.dumps(dict(Counter(f"{e.perturbation}@{e.rate}" for e in kept)), indent=2))
    print("  rejected:", json.dumps(rejected, indent=2) if rejected else "none")


if __name__ == "__main__":
    main()

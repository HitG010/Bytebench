"""Build the clean T1 set and its perturbed draws from a config (default configs/experiment.yaml).

    python scripts/build_data.py
    python scripts/build_data.py --config configs/t1_main.yaml
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import yaml

from bytebench.data import generate_identifiers
from bytebench.perturb import PerturbSpec, perturb_dataset
from bytebench.schema import save_examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    data = cfg["data"]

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

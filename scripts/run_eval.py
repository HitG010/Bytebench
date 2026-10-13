"""Run every model of the configured triplets on the clean and perturbed sets.

    python scripts/run_eval.py --limit 50 --seeds 0 --modes copy   # quick pilot
    python scripts/run_eval.py --config configs/t1_main.yaml --offset 100   # main run, pilot items excluded
    python scripts/run_eval.py --mlstm-backend native     # if Triton does not work on this GPU
"""

from __future__ import annotations

import argparse

import yaml

from bytebench.models import default_device, load_model, load_specs
from bytebench.runner import output_path, run_model
from bytebench.schema import load_examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--triplets", nargs="+", default=None)
    ap.add_argument("--roles", nargs="+", default=None)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--mlstm-backend", default="auto", choices=["auto", "triton", "native"])
    ap.add_argument("--offset", type=int, default=0, help="skip the first N clean items (e.g. the pilot items)")
    ap.add_argument("--limit", type=int, default=None, help="use at most N clean items after the offset")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="use only these perturbation seeds")
    ap.add_argument("--modes", nargs="+", default=None, choices=["copy", "canonical"])
    ap.add_argument("--output-dir", default=None, help="default: output_dir from the config")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    clean = load_examples(cfg["data"]["clean"])
    shot_pool = list(clean)  # always the full clean set; --limit only selects items to evaluate
    perturbed = load_examples(cfg["data"]["perturbed"])
    if args.offset or args.limit:
        end = args.offset + args.limit if args.limit else None
        keep = {ex.id for ex in clean[args.offset : end]}
        clean = [ex for ex in clean if ex.id in keep]
        perturbed = [ex for ex in perturbed if ex.id in keep]
    if args.seeds is not None:
        perturbed = [ex for ex in perturbed if ex.seed in args.seeds]
    examples = clean + perturbed
    task = clean[0].task
    dec, prm = cfg["decoding"], cfg["prompt"]

    for spec in load_specs(triplets=args.triplets or cfg["triplets"], roles=args.roles or cfg["roles"]):
        lm = load_model(spec, device=args.device, dtype=args.dtype, mlstm_backend=args.mlstm_backend)
        try:
            run_model(
                lm,
                examples,
                shot_pool=shot_pool,
                out_path=output_path(args.output_dir or cfg["output_dir"], spec.name, task),
                modes=args.modes or prm["modes"],
                n_shots=prm["n_shots"],
                shot_seed=cfg["seed"],
                batch_size=dec["batch_size"],
                stop=dec["stop"],
                budget_factor=dec["max_new_bytes_factor"],
                budget_extra=dec["max_new_bytes_extra"],
                score_gold=dec.get("score_gold", False),
            )
        finally:
            lm.unload()


if __name__ == "__main__":
    main()

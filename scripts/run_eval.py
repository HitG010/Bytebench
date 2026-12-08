"""Run every model of the configured triplets on the clean and perturbed sets.

    python scripts/run_eval.py --limit 50 --seeds 0 --modes copy   # quick pilot
    python scripts/run_eval.py --config configs/t1_main.yaml --offset 100   # main run, pilot items excluded
    python scripts/run_eval.py --mlstm-backend native     # if Triton does not work on this GPU
    python scripts/run_eval.py --config configs/t1_main.yaml --offset 100 --roles final stage1 \
        --prefill-boundaries parent --no-score-gold --output-dir results/prefill   # repeat mechanism
    python scripts/run_eval.py --config configs/t1_canonical.yaml --limit 100   # canonical v2 pilot
    python scripts/run_eval.py --config configs/t2_main.yaml --offset 100 --triplets bwen8b --roles final \
        --device split --dtype float16 --shard-dir /kaggle/working/shards --output-dir results/main_8b   # 8B run
    python scripts/run_eval.py --config configs/strings_main.yaml --offset 150 --where format=digits \
        length=14,18,22 --roles final --digit-patches own digit1 shift --no-score-gold \
        --output-dir results/force_digits   # forced digit boundaries (docs/preregistration_force_digits.md)
    python scripts/run_eval.py --config configs/strings_main.yaml --offset 150 --where format=digits \
        --roles stage1 final --patch-swap own swap_in swap_out swap_io --no-score-gold \
        --output-dir results/patch_swap   # patch-vector swap (docs/preregistration_patch_swap.md)

``--prefill-boundaries parent`` gives Bolmo the parent's token ends as prefill boundaries (output
patches stay its own). Before each model, the first ``--check`` prompts must give the same output
when the model's own prefill boundaries are forced.

``--digit-patches`` runs byte models once per condition of ``bytebench.digits`` (forced patch ends on
digit runs, in the prompt and/or the output) and writes each condition to <output dir>/<condition>/.
Before each model, the first ``--check`` prompts must give the same output with the forcing mechanisms
and nothing forced (``check_digit_forcing``).

TFree-HAT models (kind "hat", ``bytebench.hat``): before each model, the model-card example and the first ``--check``
prompts run through HAT's cached and uncached generation, and both outputs go to <output dir>/checks/<model>.jsonl.
HAT has no gold scoring: use ``--no-score-gold``.

``--patch-swap`` runs byte models once per condition of ``bytebench.swap.SWAP_CONDITIONS``: the Transformer reads
the parent's input embeddings for the digit patches (1 to 3 digits) in the prompt and/or the output. The parent's
embedding matrix comes from its safetensors file. Each condition writes to <output dir>/<condition>/. Before each
model, the first ``--check`` prompts must give the free output through the swap code with an empty table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from bytebench.digits import DIGIT_CONDITIONS
from bytebench.hat import CARD_PROMPT
from bytebench.models import default_device, load_model, load_specs
from bytebench.prompts import build_prompt, select_shots
from bytebench.runner import (byte_budget, check_digit_forcing, check_prefill_forcing, check_swap_noop, output_path,
                              run_model)
from bytebench.swap import N_DIGIT_PIECES, SWAP_CONDITIONS, load_parent_embeddings, parent_table
from bytebench.schema import load_examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--triplets", nargs="+", default=None)
    ap.add_argument("--roles", nargs="+", default=None)
    ap.add_argument("--device", default=default_device(), help="e.g. cuda:0; split: one model over all GPUs")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--shard-dir", default=None, help="load the checkpoint one shard at a time through this folder")
    ap.add_argument("--deadline", type=float, default=None, help="Unix time after which no new prompt starts")
    ap.add_argument("--mlstm-backend", default="auto", choices=["auto", "triton", "native"])
    ap.add_argument("--offset", type=int, default=0, help="skip the first N clean items (e.g. the pilot items)")
    ap.add_argument("--limit", type=int, default=None, help="use at most N clean items after the offset")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="use only these perturbation seeds")
    ap.add_argument("--perturbations", nargs="+", default=None, help="use only the draws of these noise types")
    ap.add_argument("--only-changed", action="store_true",
                    help="with --perturbations: use only the clean items that have a draw of these noise types")
    ap.add_argument("--where", nargs="+", default=None, metavar="KEY=V1,V2",
                    help="use only the items whose meta value is one of the given values, e.g. format=digits length=14,18")
    ap.add_argument("--modes", nargs="+", default=None, choices=["copy", "canonical"])
    ap.add_argument("--output-dir", default=None, help="default: output_dir from the config")
    ap.add_argument("--prefill-boundaries", choices=["own", "parent"], default="own",
                    help="byte models: prefill patch boundaries (parent: the parent's token ends)")
    ap.add_argument("--digit-patches", nargs="+", choices=DIGIT_CONDITIONS, default=None,
                    help="byte models: forced patch ends on digit runs; one run per condition")
    ap.add_argument("--patch-swap", nargs="+", choices=list(SWAP_CONDITIONS), default=None,
                    help="byte models: the parent's embeddings for digit patches; one run per condition")
    ap.add_argument("--no-score-gold", action="store_true", help="skip the gold scoring (forced decoding)")
    ap.add_argument("--shots", choices=["clean", "matched"], default=None, help="default: prompt.shots from the config, else clean")
    ap.add_argument("--check", type=int, default=20, help="with --prefill-boundaries: test the forcing on N prompts first")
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
    if args.perturbations is not None:
        perturbed = [ex for ex in perturbed if ex.perturbation in args.perturbations]
        if args.only_changed:
            keep = {ex.id for ex in perturbed}
            clean = [ex for ex in clean if ex.id in keep]
    for cond in args.where or []:
        key, _, values = cond.partition("=")
        allowed = set(values.split(","))
        clean = [ex for ex in clean if str(ex.meta.get(key)) in allowed]
        perturbed = [ex for ex in perturbed if str(ex.meta.get(key)) in allowed]
    if not clean:
        raise SystemExit("no items left after the filters")
    examples = clean + perturbed
    task = clean[0].task
    dec, prm = cfg["decoding"], cfg["prompt"]

    specs = load_specs(triplets=args.triplets or cfg["triplets"], roles=args.roles or cfg["roles"])
    prefill_tokenizer = {}
    if args.prefill_boundaries == "parent":
        from transformers import AutoTokenizer

        if any(spec.kind != "byte" for spec in specs) or dec["batch_size"] != 1:
            raise SystemExit("--prefill-boundaries parent: byte models and batch size 1 only")
        for t in {spec.triplet for spec in specs}:
            (parent,) = load_specs(triplets=[t], roles=["parent"])
            prefill_tokenizer[t] = AutoTokenizer.from_pretrained(parent.repo, revision=parent.revision)

    if args.digit_patches and (prefill_tokenizer or any(spec.kind != "byte" for spec in specs) or dec["batch_size"] != 1):
        raise SystemExit("--digit-patches: byte models and batch size 1 only, not with --prefill-boundaries")
    if args.patch_swap and (args.digit_patches or prefill_tokenizer or any(spec.kind != "byte" for spec in specs)
                            or dec["batch_size"] != 1):
        raise SystemExit("--patch-swap: byte models and batch size 1 only, not with other forcing options")
    if any(spec.kind == "hat" for spec in specs) and dec.get("score_gold", False) and not args.no_score_gold:
        raise SystemExit("TFree-HAT has no gold scoring: add --no-score-gold")
    out_dir = args.output_dir or cfg["output_dir"]
    swap_tables = {}
    if args.patch_swap:
        from transformers import AutoTokenizer

        for t in sorted({spec.triplet for spec in specs}):
            (parent,) = load_specs(triplets=[t], roles=["parent"])
            emb = load_parent_embeddings(parent.repo, parent.revision)
            tok = AutoTokenizer.from_pretrained(parent.repo, revision=parent.revision)
            swap_tables[t] = {k: v.clone() for k, v in parent_table(tok, emb).items()}
            del emb
            if len(swap_tables[t]) != N_DIGIT_PIECES:
                raise SystemExit(f"{t}: {len(swap_tables[t])} digit pieces are parent tokens, expected {N_DIGIT_PIECES}")
            print(f"[{t}] parent embeddings of {len(swap_tables[t])} digit pieces from {parent.repo}", flush=True)

    for spec in specs:
        lm = load_model(spec, device=args.device, dtype=args.dtype, mlstm_backend=args.mlstm_backend,
                        shard_dir=args.shard_dir)
        try:
            if spec.kind == "hat" and args.check:
                mode = (args.modes or prm["modes"])[0]
                check = Path(out_dir) / "checks" / f"{spec.name}.jsonl"
                check.parent.mkdir(parents=True, exist_ok=True)
                same = 0
                with open(check, "w") as f:
                    card = lm.cache_check(CARD_PROMPT, 300, stop=None, template=True)
                    f.write(json.dumps({"key": "model-card", "prompt": CARD_PROMPT, **card}, ensure_ascii=False) + "\n")
                    print(f"[{spec.name}] model card example: {card['cached']!r}", flush=True)
                    for ex in examples[: args.check]:
                        prompt = build_prompt(ex, select_shots(shot_pool, ex, prm["n_shots"], cfg["seed"]), mode)
                        budget = byte_budget(ex.gold(mode), dec["max_new_bytes_factor"], dec["max_new_bytes_extra"])
                        row = lm.cache_check(prompt, budget, dec["stop"])
                        same += row["same"]
                        f.write(json.dumps({"key": ex.key, "mode": mode, "gold": ex.gold(mode), **row},
                                           ensure_ascii=False) + "\n")
                print(f"[{spec.name}] cache check: cached and uncached agree on {same} of {len(examples[: args.check])} prompts"
                      f" (model card: {card['same']}) -> {check}", flush=True)
            if args.digit_patches:
                mode = (args.modes or prm["modes"])[0]
                check = Path(out_dir) / "checks" / f"{spec.name}.jsonl"
                check.parent.mkdir(parents=True, exist_ok=True)
                with open(check, "w") as f:
                    for ex in examples[: args.check]:
                        prompt = build_prompt(ex, select_shots(shot_pool, ex, prm["n_shots"], cfg["seed"]), mode)
                        budget = byte_budget(ex.gold(mode), dec["max_new_bytes_factor"], dec["max_new_bytes_extra"])
                        raw = check_digit_forcing(lm, prompt, budget, dec["stop"])
                        f.write(json.dumps({"key": ex.key, "mode": mode, "raw": raw}, ensure_ascii=False) + "\n")
                print(f"[{spec.name}] digit forcing check passed on {args.check} prompts -> {check}", flush=True)
            if args.patch_swap:
                mode = (args.modes or prm["modes"])[0]
                check = Path(out_dir) / "checks" / f"{spec.name}.jsonl"
                check.parent.mkdir(parents=True, exist_ok=True)
                with open(check, "w") as f:
                    for ex in examples[: args.check]:
                        prompt = build_prompt(ex, select_shots(shot_pool, ex, prm["n_shots"], cfg["seed"]), mode)
                        budget = byte_budget(ex.gold(mode), dec["max_new_bytes_factor"], dec["max_new_bytes_extra"])
                        raw = check_swap_noop(lm, prompt, budget, dec["stop"])
                        f.write(json.dumps({"key": ex.key, "mode": mode, "raw": raw}, ensure_ascii=False) + "\n")
                print(f"[{spec.name}] swap check passed on {args.check} prompts -> {check}", flush=True)
            if prefill_tokenizer and args.check:
                # The free outputs are saved, to compare them with the run that used the own boundaries.
                mode = (args.modes or prm["modes"])[0]
                check = Path(args.output_dir or cfg["output_dir"]) / "checks" / f"{spec.name}.jsonl"  # not in the task folder
                check.parent.mkdir(parents=True, exist_ok=True)
                with open(check, "w") as f:
                    for ex in examples[: args.check]:
                        prompt = build_prompt(ex, select_shots(shot_pool, ex, prm["n_shots"], cfg["seed"]), mode)
                        budget = byte_budget(ex.gold(mode), dec["max_new_bytes_factor"], dec["max_new_bytes_extra"])
                        raw = check_prefill_forcing(lm, prompt, budget, dec["stop"])
                        f.write(json.dumps({"key": ex.key, "mode": mode, "raw": raw}, ensure_ascii=False) + "\n")
                print(f"[{spec.name}] prefill forcing check passed on {args.check} prompts -> {check}", flush=True)
            runs = [("boundaries", c) for c in args.digit_patches or []] + [("swap", c) for c in args.patch_swap or []]
            for kind, condition in runs or [(None, None)]:
                run_model(
                    lm,
                    examples,
                    shot_pool=shot_pool,
                    out_path=output_path(Path(out_dir) / condition if condition else out_dir, spec.name, task),
                    modes=args.modes or prm["modes"],
                    n_shots=prm["n_shots"],
                    shot_seed=cfg["seed"],
                    batch_size=dec["batch_size"],
                    stop=dec["stop"],
                    budget_factor=dec["max_new_bytes_factor"],
                    budget_extra=dec["max_new_bytes_extra"],
                    score_gold=dec.get("score_gold", False) and not args.no_score_gold,
                    prefill_tokenizer=prefill_tokenizer.get(spec.triplet),
                    shots=args.shots or prm.get("shots", "clean"),
                    noisy_shots=prm.get("noisy_shots"),
                    deadline=args.deadline,
                    boundaries=condition if kind == "boundaries" else None,
                    swap=condition if kind == "swap" else None,
                    swap_table=swap_tables.get(spec.triplet),
                )
        finally:
            lm.unload()


if __name__ == "__main__":
    main()

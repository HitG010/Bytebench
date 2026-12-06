"""Run one loaded model over examples and append one JSONL record per (example, mode).

Runs resume: records whose key is already in the output file are skipped.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

from . import digits
from .swap import SWAP_CONDITIONS, swap_patches
from .metrics import clean_prediction, score, strip_marks
from .perturb import PerturbSpec
from .prompts import answer_text, build_prompt, select_matched_shots, select_shots, shots_label
from .repeats import token_ends
from .schema import Example, read_jsonl, write_jsonl


def output_path(out_dir: str | Path, model_name: str, task: str) -> Path:
    return Path(out_dir) / task / f"{model_name}.jsonl"


def byte_budget(gold: str, factor: float, extra: int) -> int:
    """Output cap in UTF-8 bytes. The same cap applies to byte and subword models."""
    return int(factor * len(gold.encode("utf-8"))) + extra


def parent_prefill(lm, prompt: str, tokenizer) -> tuple[list[bool | None], int]:
    """The parent's token ends as Bolmo prefill boundaries, and the number of flags that change.

    The last prompt byte is left to the model (its first decoding step decides it).
    """
    ends: list[bool | None] = token_ends(tokenizer, prompt)
    ends[-1] = None
    own = lm.prefill_patch_ends(prompt, add_bos=True)
    return ends, sum(a != b for a, b in zip(own[:-1], ends[:-1]))


def check_prefill_forcing(lm, prompt: str, max_new_bytes: int, stop: str = "\n") -> str:
    """Forcing the model's own prefill boundaries must give the same output as free generation.

    Returns the free output, which can be compared with an earlier run.
    """
    free = lm.generate([prompt], max_new_bytes, stop).texts[0]
    own = lm.prefill_patch_ends(prompt, add_bos=True)[:-1] + [None]
    forced = lm.generate([prompt], max_new_bytes, stop, prefill_ends=own).texts[0]
    if forced != free:
        raise RuntimeError(f"forcing the model's own prefill boundaries changed the output: {forced!r} vs {free!r}")
    return free


def check_digit_forcing(lm, prompt: str, max_new_bytes: int, stop: str = "\n") -> str:
    """The forcing mechanisms alone must not change the output (docs/preregistration_force_digits.md).

    Free generation, generation with the model's own prefill boundaries forced, and generation with an output
    rule that forces nothing must give the same output; the rule must record one flag per output byte.
    Returns the free output.
    """
    free = check_prefill_forcing(lm, prompt, max_new_bytes, stop)
    out = lm.generate([prompt], max_new_bytes, stop, output_rule=digits.free_rule)
    if out.texts[0] != free or out.forced_out:
        raise RuntimeError(f"an output rule that forces nothing changed the output: {out.texts[0]!r} vs {free!r}")
    if len(out.patch_ends) < len(free.encode("utf-8")):
        raise RuntimeError("the output rule recorded fewer flags than output bytes")
    return free


def check_swap_noop(lm, prompt: str, max_new_bytes: int, stop: str = "\n") -> str:
    """Generation through the patch-swap code with an empty table must give the free output
    (docs/preregistration_patch_swap.md). Returns the free output."""
    free = lm.generate([prompt], max_new_bytes, stop).texts[0]
    with swap_patches(lm, {}, "io") as sw:
        out = lm.generate([prompt], max_new_bytes, stop).texts[0]
    if out != free or sw.swapped_in or sw.swapped_out or not sw.patches_in:
        raise RuntimeError(f"the swap code without a table changed the output: {out!r} vs {free!r}")
    return free


def _done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {f"{r['key']}|{r['mode']}|{r.get('shots', 'clean')}" for r in read_jsonl(path)}


def _jobs(examples: Sequence[Example], modes: Sequence[str], shots: str) -> list[tuple]:
    """(example, mode, noise spec of the shots or None) for each prompt to run.

    Matched shots: each noisy draw gets shots with its own noise, and each clean item runs once per
    noise type that has a draw of this item, with the same shots as that draw.
    """
    if shots == "clean":
        return [(ex, m, None) for ex in examples for m in modes]
    if shots != "matched":
        raise ValueError(f"shots must be clean or matched, got {shots!r}")
    spec = lambda ex: PerturbSpec(ex.perturbation, ex.rate, ex.target)  # noqa: E731
    blocks: dict[str, set] = {}
    for ex in examples:
        if ex.perturbation != "clean":
            blocks.setdefault(ex.id, set()).add(spec(ex))
    jobs = []
    for ex in examples:
        specs = [spec(ex)] if ex.perturbation != "clean" else sorted(blocks.get(ex.id, ()), key=lambda s: (s.name, s.rate))
        jobs += [(ex, m, sp) for sp in specs for m in modes]
    return jobs


def run_model(
    lm,  # bytebench.models.LoadedModel
    examples: Iterable[Example],
    shot_pool: Sequence[Example],
    out_path: str | Path,
    modes: Sequence[str] = ("copy",),
    n_shots: int = 4,
    shot_seed: int = 13,
    batch_size: int = 1,
    stop: str = "\n",
    budget_factor: float = 2.0,
    budget_extra: int = 8,
    score_gold: bool = False,
    log_every: int = 100,
    prefill_tokenizer=None,
    shots: str = "clean",
    noisy_shots: int | None = None,
    deadline: float | None = None,
    boundaries: str | None = None,
    swap: str | None = None,
    swap_table: dict | None = None,
) -> int:
    """``prefill_tokenizer``: if given, byte models use its token ends as prefill boundaries (batch size 1).
    ``shots``: clean (the same clean shots for every draw) or matched (``_jobs``); ``noisy_shots``:
    with matched shots, how many show the noise (default: all). ``deadline``: Unix time after which no
    new batch starts; a later run continues from the records (Kaggle stops a kernel at 12 hours).
    ``boundaries``: byte models, batch size 1: forced patch ends on digit runs (``bytebench.digits``); the
    record holds the condition, the forced flags and the output patch ends.
    ``swap`` (a key of ``bytebench.swap.SWAP_CONDITIONS``) with ``swap_table``: byte models, batch size 1: the
    Transformer reads the parent's embeddings for the patches in the table (``own``: an empty table); the record
    holds the condition and the numbers of patches and of swapped patches."""
    out_path = Path(out_path)
    done = _done_keys(out_path)
    label = lambda sp: "clean" if sp is None else shots_label(sp)  # noqa: E731
    jobs = [j for j in _jobs(list(examples), modes, shots) if f"{j[0].key}|{j[1]}|{label(j[2])}" not in done]
    print(f"[{lm.spec.name}] {len(jobs)} jobs to run, {len(done)} already done -> {out_path}", file=sys.stderr)

    n_written = 0
    for start in range(0, len(jobs), batch_size):
        if deadline is not None and time.time() > deadline:
            print(f"[{lm.spec.name}] time limit: stopped with {len(jobs) - start} of {len(jobs)} jobs left", file=sys.stderr)
            break
        batch = jobs[start : start + batch_size]
        prompts = [
            build_prompt(ex, select_shots(shot_pool, ex, n_shots, shot_seed) if sp is None
                         else select_matched_shots(shot_pool, ex, n_shots, shot_seed, sp, noisy_shots), m)
            for ex, m, sp in batch
        ]
        budgets = [byte_budget(ex.gold(m), budget_factor, budget_extra) for ex, m, _ in batch]
        forced = {}
        if swap is not None:
            if len(batch) != 1 or not lm.is_byte:
                raise ValueError("the patch swap needs a byte model and batch size 1")
            scope = SWAP_CONDITIONS[swap]
            with swap_patches(lm, swap_table if scope else {}, scope or "io") as sw:
                out = lm.generate(prompts, max_new_bytes=max(budgets), stop=stop)
            forced = {"swap": swap, "patches_in": sw.patches_in, "swapped_in": sw.swapped_in,
                      "patches_out": sw.patches_out, "swapped_out": sw.swapped_out}
        elif boundaries is not None:
            if len(batch) != 1 or not lm.is_byte:
                raise ValueError("forced digit boundaries need a byte model and batch size 1")
            ends = digits.prefill_flags(prompts[0], boundaries)
            own = lm.prefill_patch_ends(prompts[0], add_bos=True)
            changed = 0 if ends is None else sum(v is not None and v != o for v, o in zip(ends, own))
            out = lm.generate(prompts, max_new_bytes=max(budgets), stop=stop, prefill_ends=ends,
                              output_rule=digits.output_rule(boundaries) or digits.free_rule)
            ex = batch[0][0]
            start = prompts[0].encode("utf-8").rfind(ex.context.encode("utf-8")) + len(ex.left.encode("utf-8"))
            span = range(start, start + len(ex.span.encode("utf-8")))
            forced = {"boundaries": boundaries, "prefill_changed": changed, "out_changed": out.forced_out,
                      "span_patch_ends": [own[i] if ends is None or ends[i] is None else ends[i] for i in span],
                      "out_patch_ends": out.patch_ends}
        elif prefill_tokenizer is not None:
            if len(batch) != 1:
                raise ValueError("forced prefill boundaries need batch size 1")
            ends, changed = parent_prefill(lm, prompts[0], prefill_tokenizer)
            forced = {"prefill": "parent", "prefill_changed": changed}
            out = lm.generate(prompts, max_new_bytes=max(budgets), stop=stop, prefill_ends=ends)
        else:
            out = lm.generate(prompts, max_new_bytes=max(budgets), stop=stop)

        records = []
        for (ex, mode, sp), prompt, raw, budget in zip(batch, prompts, out.texts, budgets):
            pred = strip_marks(clean_prediction(raw, stop=stop, max_bytes=budget), ex.meta.get("marks"))
            gold = ex.gold(mode)
            # The shots show "Answer: <gold>" (marked items: "Answer: [gold]"), so the gold
            # continuation starts with a space.
            gold_score = lm.score_gold(prompt, " " + answer_text(ex, mode)) if score_gold else {}
            records.append({
                "model": lm.spec.name,
                "triplet": lm.spec.triplet,
                "role": lm.spec.role,
                "kind": lm.spec.kind,
                "revision": getattr(lm.spec, "revision", None),
                "dtype": str(getattr(lm, "dtype", "")).removeprefix("torch."),
                "n_gpus": len(getattr(lm, "sync_devices", [None])),
                "key": ex.key,
                "id": ex.id,
                "task": ex.task,
                "slot": ex.slot,
                "lang": ex.meta.get("lang"),
                "perturbation": ex.perturbation,
                "rate": ex.rate,
                "target": ex.target,
                "seed": ex.seed,
                "changed": ex.meta.get("changed", False),
                "mode": mode,
                "shots": label(sp),
                "gold": gold,
                "canonical": ex.canonical,
                "pred": pred,
                "raw": raw,
                **score(pred, gold),
                **gold_score,
                "context_bytes": len(ex.context.encode("utf-8")),
                "context_units": lm.n_units(ex.context),
                "prompt_bytes": len(prompt.encode("utf-8")),
                "prompt_units": lm.n_units(prompt),
                "budget_bytes": budget,
                "batch_size": len(batch),
                "batch_seconds": out.seconds,
                **forced,
            })
        n_written += write_jsonl(out_path, records, append=True)
        if n_written % log_every < len(batch):
            print(f"[{lm.spec.name}] {n_written}/{len(jobs)}", file=sys.stderr)
    return n_written

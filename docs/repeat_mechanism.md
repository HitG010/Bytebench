# Why the byte model miscounts repeated characters

Date: 14 October 2026. Secondary analysis of the T1 main run (`docs/main_t1.md`); not preregistered.
Kaggle kernel `hiteshfigureout/bytebench-runs-t1`, code build `build-cd0c2bf76001`.
Commands: `scripts/trace_runs.py` (traces), `scripts/analyze_runs.py` (tables). Full tables:
`results/runs_t1/results/runs/summary.md` (not in git).

## Question

In the main run, Bolmo-1B lost more accuracy than its parent under the repeat noise (DiD −0.117). Why?

## Method

- **Items:** the 613 repeat items of the main run and, as a control, the 413 clean items whose ID has a run of 2 or more identical bytes. A *run* is a sequence of one byte value, for example `0000`.
- **Traces:** for each item and model, forced decoding of the gold, with the main-run prompt. For each byte (or token), the trace records whether greedy decoding would produce it and which byte it would produce instead. For Bolmo it also records where the decoder ends a patch. It also records Bolmo's prefill patch boundaries over the ID in the input text, which are fixed before the model writes anything.
- **Run outcome:** *short* if greedy decoding leaves the run before its end, *long* if it repeats the byte once more, *other* for any other miss. *Count errors* = short + long.
- **Check:** same data, GPU type, kernels and float32 as the main run. For all 3,078 traces, tf_em is the same as in the main run.

## Results

### 1. The two models make different errors

Wrong answers in free generation whose only error is the length of one or more runs (repeat cell):

| Model | Answers | Runs too short | Runs too long | Character types | Run written with its length before the noise |
|---|---|---|---|---|---|
| Parent | 22 | 23 | 0 | spaces 18, symbols 3, letters 2 | 22 of 23 |
| Final | 57 | 56 | 7 | letters 36, spaces 13, digits 13 | 23 of 63 |

- **The parent repairs the noise.** It writes most noisy runs back with their clean length, mostly runs of spaces. This is the same "normalization" as in the main results.
- **The byte model loses count.** Its runs are almost always too short, and most have neither the noisy length nor the clean length.

### 2. Errors depend on the run length, not on the noise

Final model, count errors under forced decoding: 0.03 for runs of 2, 0.10 for runs of 3, 0.10 for runs of 4. Runs of 3 in the clean control items give the same rate (0.10). In the repeat items, runs that the noise made longer and runs of the same length that were already in the clean ID also give the same rate. Thus the byte model is not confused by the noise itself. The repeat noise makes many long runs (759 runs of 3 or more, against 51 in the clean items).

### 3. Bolmo's patches follow the parent's tokens

- Bolmo ends a patch at the same byte as the parent's token in 96.1% of the ID bytes in the input, and in 96.5% of the bytes it writes.
- Example: `77776655322222271` → Bolmo `777|766|553|222|222|71`, the same as the parent's tokens.
- The parent's tokenizer splits digits into groups of up to 3, and Bolmo follows this. For letters, spaces and symbols the tokens are less regular.

### 4. The count errors occur where Bolmo's patches do not follow the parent's tokens

Prefill patching of each run (fixed before any output) against count errors. Runs at the end of the ID are not included, because their last boundary depends on the next byte.

| Model | Patching of the run | Runs | Count errors |
|---|---|---|---|
| Final | same as the parent's tokens | 1,481 | 0.017 |
| Final | different | 228 | **0.307** |
| Stage 1 | same as the parent's tokens | 1,426 | 0.086 |
| Stage 1 | different | 283 | **0.470** |

- Different patching gives more count errors also for runs of the same length and character type. Stratified difference (Mantel-Haenszel): final **+0.195** [+0.127, +0.265], Stage 1 +0.223 [+0.158, +0.291] (95% item bootstrap CI).
- Different patching is rare for digits (3% of runs) and frequent for letters (54%), spaces (62%) and symbols (19%). This agrees with the character types in section 1: digit runs are copied well, letter runs are not.
- In 224 of the 228 runs with different input patching, the output patching is also different.

Examples (final model; `|` = end of a patch or token; `[x]` = greedy decoding writes x instead of the gold byte):

| Gold | Bolmo patches (input) | Parent tokens | Greedy decoding |
|---|---|---|---|
| `SBBBIN0832732` | `SBB\|B\|IN\|083\|…` | `S\|BB\|BIN\|083\|…` | `SBB[I]…` (run too short) |
| `arjun283@@@@ppaaaytm` | `…\|283\|@@\|@@\|pp\|…` | `…\|283\|@@@@\|pp\|…` | `…@@@@[@]…` (run too long) |
| `…115555555269…` | `…\|115\|5555552699` | `…\|115\|555\|555\|269\|9` | `…115[6]…` (run left early) |

## Interpretation

Bolmo's global model is the parent's Transformer, which learned subword tokens. Bolmo copies runs well when its patches are the same as the parent's tokens, because the global model then sees familiar units. When the boundary predictor divides a run differently, the global model sees an unfamiliar unit, and the model often writes the wrong number of bytes.

Thus the repeat weakness is not a general weakness of byte input. It comes from the subword structure that the retrofitted model keeps. This also explains why digit runs are safe: the tokenizer and Bolmo both split digits into regular groups of 3.

## Limitations

- **Association, not cause.** An unusual input can cause both the different patching and the count error. The prefill patching is fixed before the output, and the result holds within each character type and run length. But only an intervention can show the cause.
- One model set (1B) and one task.
- The strata with different patching are small for digits (13–17 runs per length).

## Intervention test: plan and predictions

Written on 14 October 2026, before the run.

**Method.** Force Bolmo's patch boundaries and trace the same 1,026 items again (final and Stage 1).
The input and the prompt stay the same; only the boundaries change. Prompt bytes are forced in
the prefill boundary mask, and output bytes in the decoder's boundary choice
(`scripts/trace_runs.py --boundaries`, `bytebench.repeats.forced_ends`):

| Condition | Forced boundaries |
|---|---|
| `parent_runs` | The parent's token ends at each run of 2 or more bytes of the ID (the byte before the run, the run, the byte after it), in the input and in the output. The model chooses all other boundaries. |
| `flip_runs` | As `parent_runs`, but one boundary between two bytes of each run is inverted, at the same place in the input and the output (random place, fixed per item). |
| `parent` | The parent's token ends at all bytes. |

Check: before each model, forcing the model's own choices on 20 items must give the same trace,
and forcing one-byte prefill patches must change it.

**Analysis.** Runs of 2 or more bytes, not at the end of the ID (as in result 4), grouped by their
own input patching (same as the parent's tokens, or different). Primary outcome: count errors
(short + long). Secondary: any miss at the run. Paired comparisons by run, 95% item bootstrap CI
(2,000 resamples); stratified differences as in result 4.

**Predictions** (final model; the same direction for Stage 1):

1. `parent_runs`, runs with different own patching: count errors go down from 0.307. The paired
   decrease has a CI above 0, and the stratified difference (different − same) falls to less than
   half of +0.195.
2. `parent_runs`, runs with the same own patching: count errors change by less than 0.02.
3. `flip_runs` against `parent_runs`, runs with the same own patching: one inverted boundary gives
   more count errors (CI above 0).
4. `parent` gives results similar to `parent_runs`: the patching of the run itself matters, not
   the patching of the rest of the prompt.

If prediction 1 fails, the cause is in the input bytes, not in the patching.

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

- **Association, not cause.** An unusual input can cause both the different patching and the count error. The prefill patching is fixed before the output, and the result holds within each character type and run length. But only an intervention can show the cause. (The intervention test below shows that the cause is partly the patching.)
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

## Intervention test: results

Kaggle kernel `devyashb/bytebench-force-runs-t1` (a second Kaggle account, one run), code build
`build-b22c2f22156a`, 14 October 2026, 36 minutes. Same data (identical SHA-256), GPU type, kernels
and float32 as the main run. Command: `scripts/analyze_forcing.py`. Full tables:
`results/force_t1/results/runs/summary.md` (not in git).

Checks: the forcing check passed in all 6 runs. The forced input patching of each run is the
same as the parent's tokens in 1,709 of 1,709 runs (`parent_runs`, `parent`) and in 0 runs
(`flip_runs`).

### Count errors and misses on the same runs

| Model | Own patching | Runs | own | parent_runs | flip_runs | parent |
|---|---|---|---|---|---|---|
| Final | same | 1,481 | 0.017 | 0.013 | 0.142 | 0.014 |
| Final | different | 228 | 0.307 | **0.149** | 0.259 | 0.171 |
| Stage 1 | same | 1,426 | 0.086 | 0.065 | 0.182 | 0.061 |
| Stage 1 | different | 283 | 0.470 | **0.155** | 0.364 | 0.145 |

Any miss at the run (count errors and other misses):

| Model | Own patching | own | parent_runs | flip_runs | parent |
|---|---|---|---|---|---|
| Final | same | 0.030 | 0.021 | 0.610 | 0.016 |
| Final | different | 0.434 | 0.202 | 0.377 | 0.211 |
| Stage 1 | same | 0.175 | 0.119 | 0.719 | 0.086 |
| Stage 1 | different | 0.922 | 0.251 | 0.813 | 0.187 |

### Predictions

| # | Prediction | Final | Stage 1 |
|---|---|---|---|
| 1 | `parent_runs` lowers count errors on runs with different own patching, and the stratified difference falls to less than half | Decrease +0.158 [+0.080, +0.237]; difference +0.195 → +0.161 [+0.099, +0.227]. **Not supported** (the second part fails) | Decrease +0.314 [+0.244, +0.389]; difference +0.223 → +0.098 [+0.045, +0.159]. **Supported** |
| 2 | `parent_runs` changes count errors by less than 0.02 on runs with the same own patching | −0.004. **Supported** | −0.022 [−0.032, −0.013]. **Not supported** (narrowly) |
| 3 | `flip_runs` gives more count errors than `parent_runs` on runs with the same own patching | +0.129 [+0.110, +0.149]. **Supported** | +0.118 [+0.094, +0.142]. **Supported** |
| 4 | `parent` is similar to `parent_runs` (both paired CIs include 0) | +0.022 [−0.005, +0.050] / +0.001 [+0.000, +0.003]. **Supported** | −0.011 [−0.038, +0.018] / −0.004 [−0.009, +0.002]. **Supported** |

Prediction 2 fails for Stage 1 because Stage 1's output patches also differ from the parent's
tokens at some runs whose input patching is the same; the forcing corrects these too.

### What the results show

1. **The patch boundaries are a cause of the errors.** The input stays the same; only the
   boundaries change.
   - With the parent's boundaries at the run, the final model's count errors on runs with
     different own patching go down by half (0.307 → 0.149), and its misses also (0.434 → 0.202).
     Stage 1: count errors 0.470 → 0.155, misses 0.922 → 0.251.
   - One inverted boundary inside a run that Bolmo copies well increases count errors from 0.013
     to 0.142, and misses from 2% to 61% of the runs. Thus Bolmo is very sensitive to one
     boundary inside a run. Most of these misses are not count errors: an unfamiliar boundary
     disturbs the copy in many ways.
2. **For the final model, the boundaries are not the full cause.** With the parent's
   boundaries, the runs with different own patching still have more errors than the other runs
   (0.149 against 0.013; stratified +0.161 [+0.099, +0.227]; any miss +0.389 → +0.236
   [+0.159, +0.312]). These runs are more difficult also for other reasons. For Stage 1, most of
   the difference goes away (any miss +0.669 → +0.120 [+0.055, +0.194]).
3. **Character types** (final model, runs with different own patching, own → `parent_runs`):
   letters 0.261 → 0.118 (161 runs), spaces 1.000 → 0.000 (15 runs), symbols 0.500 → 0.000
   (8 runs). Digits 0.205 → 0.341 (44 runs), but the misses at digit runs go down (32 → 23 runs).
   In long order IDs, the final model stops making boundaries near the end of the ID (for
   example `OD|592|597|052|222|033|44444333`). With its own patches it often fails before the run
   (an "other" miss). With the parent's boundaries it gets to the run and then makes it short.
   Digit runs have a large weight in the stratified difference, so this is why prediction 1 fails
   for the final model.
4. **Boundaries elsewhere in the prompt are not important for the runs** (prediction 4), **but
   they are important for whole items.** Teacher-forced exact match (the greedy byte is the gold
   byte at each step; an upper limit for exact match in free generation):

   | Model | Cell | Items | own | parent_runs | parent | Parent model |
   |---|---|---|---|---|---|---|
   | Final | repeat | 613 | 0.760 | 0.838 | 0.865 | 0.918 |
   | Final | clean, with a run | 413 | 0.947 | 0.954 | 0.969 | 0.973 |
   | Stage 1 | repeat | 613 | 0.268 | 0.432 | 0.579 | 0.918 |
   | Stage 1 | clean, with a run | 413 | 0.615 | 0.678 | 0.811 | 0.973 |

   With the parent's boundaries everywhere, the final model closes two thirds of its gap to the
   parent model in the repeat cell (0.760 → 0.865; parent 0.918). The two cells have different
   items, so these numbers are not a DiD.

### Interpretation after the test

The intervention changes the conclusion from "association" to "partly causal". Bolmo's global
model copies runs well when it gets the patches that its parent's tokenizer would make. When
the boundary predictor makes other patches, Bolmo makes more errors on the same input, and an
inverted boundary makes errors where there were none. Thus the repeat weakness of the final
model comes in large part from its boundary predictor. But a part of the effect stays when the
boundaries are correct, so the final model has a second weakness on these runs. The end of long
digit IDs, where the final model stops making boundaries, is one example.

### Limitations of the test

- Teacher-forced decoding, not free generation. In free generation, the output boundaries
  cannot be taken from the parent's tokenizer in advance, because a token boundary can depend on
  the bytes after it. The input (prefill) boundaries can be forced in free generation.
- `flip_runs` inverts one random boundary per run. Other changes can give other effects.
- One model set (1B), one task, one run.
- The predictions were written before the run, but this analysis is not part of the
  preregistration.

## Free generation with the parent's input boundaries: plan and predictions

Written on 14 October 2026, before the run.

**Method.** Free greedy generation, as in the main run (copy mode, all 6,665 items per model,
same prompts, output cap, GPU type, kernels and float32), but Bolmo's prefill boundaries are the
parent's token ends (`scripts/run_eval.py --prefill-boundaries parent`). The last prompt byte and
all output boundaries stay Bolmo's own choice. This fix is possible at inference time, because the
prompt is known before generation. No gold scoring. Final and Stage 1.

Checks: before each model, forcing the model's own prefill boundaries on 20 prompts must give the
same output as free generation, and these free outputs must be the same as in the main run.

**Analysis.** Paired by item against the main-run outputs of the same model: change in strict EM
for each noise type and for clean items (95% item bootstrap CI). DiD against the parent model as
in the main run (`scripts/analyze.py` on the parent's main-run results and the new results).

**Predictions** (final model):

5. Strict EM in the repeat cell goes up (paired CI above 0).
6. Strict EM on clean items goes down by less than 0.01.

Open question (no prediction): the change under the noise types where the final model lost less
accuracy than the parent in the main run.

## Free generation with the parent's input boundaries: results

Kaggle kernel `devyashb/bytebench-prefill-t1`, code build `build-789d0cc2ad27`, 14–15 October
2026, 80 minutes. Same data (identical SHA-256) as the main run. Command:
`scripts/analyze_prefill.py`. Full tables: `results/prefill_t1/results/prefill/summary.md` (not in
git).

Checks: 6,665 records per model. The forcing check passed for both models, and the 20 free outputs
per model are the same as in the main run. The parent's token ends change 9.7 (final) and 10.2
(Stage 1) prefill flags per prompt (of approximately 480 bytes).

### Strict EM, own input boundaries (main run) and the parent's (paired by item)

| Cell | Final: own | Final: parent's | Change | Stage 1: own | Stage 1: parent's | Change |
|---|---|---|---|---|---|---|
| clean | 0.923 | 0.921 | −0.002 [−0.013, +0.009] | 0.582 | 0.772 | **+0.190** [+0.161, +0.220] |
| repeat | 0.755 | 0.768 | +0.013 [−0.011, +0.039] | 0.251 | 0.460 | **+0.209** [+0.175, +0.245] |
| separator_swap | 0.923 | 0.896 | **−0.027** [−0.047, −0.010] | 0.434 | 0.593 | +0.158 [+0.114, +0.205] |
| zero_width | 0.793 | 0.774 | −0.019 [−0.039, +0.002] | 0.379 | 0.514 | +0.134 [+0.102, +0.168] |
| random_case | 0.842 | 0.828 | −0.014 [−0.033, +0.004] | 0.415 | 0.634 | +0.218 [+0.181, +0.257] |
| other 6 noise types | | | −0.000 to +0.013, all CIs include 0 | | | +0.022 to +0.213 |

### Predictions

| # | Prediction | Result |
|---|---|---|
| 5 | Strict EM in the repeat cell goes up (final) | +0.013 [−0.011, +0.039]. **Not supported** |
| 6 | Strict EM on clean items goes down by less than 0.01 (final) | −0.002 [−0.013, +0.009]. **Supported** |

### DiD against the parent model (strict EM)

- **Final:** almost no change. Repeat −0.117 → −0.101 (the CIs overlap). The five noise types where
  the final model lost less accuracy than the parent keep their advantage (for example antspeak
  +0.122 → +0.128, random_case +0.117 → +0.113).
- **Stage 1:** clean accuracy goes up more than the noisy accuracy, so most DiD values go down.
  The antspeak advantage disappears (+0.189 → +0.021 [−0.011, +0.052]). Thus a part of Stage 1's
  apparent robustness in the main run came from its low clean accuracy.

### What the results show

1. **For the final model, the input boundaries are not the problem.** The parent's input
   boundaries do not decrease its repeat errors in free generation, and they do not change its
   robustness advantages. They decrease its accuracy a little under separator_swap.
2. ~~Thus the effect in the forced-decoding test comes mostly from the output boundaries.~~
   **Corrected by the split test below:** output-only forcing does not help the final model
   either. The effect needs the parent's boundaries in the input and in the output together.
3. **For Stage 1, the input boundaries are a large problem.** With the parent's input boundaries,
   Stage 1 gains 0.12 to 0.22 strict EM in nine of ten noise cells and on clean items (clean 0.582 →
   0.772); under antspeak it gains only +0.022 [+0.001, +0.043]. Stage 1's boundary
   predictor is a main cause of its weak copying. The Stage-2 training makes the final model
   tolerant of its own input boundaries.
4. **No simple fix at inference time for the final model.** The input boundaries are known
   before generation and can be forced, but this does not help the final model. The output
   boundaries cannot be taken from the parent's tokenizer during generation, because a token
   boundary can depend on bytes that do not exist yet.

## Input-only and output-only forcing: plan and predictions

Written on 15 October 2026, before the run.

**Method.** The forced-decoding test again, on the same items, with two more conditions:
`parent_runs_out` (the parent's token ends at the runs in the output only) and `parent_runs_in`
(in the input only). The model chooses all other boundaries. Final and Stage 1. Same checks and
analysis as the first forced-decoding test.

**Predictions** (final model, runs with different own patching):

7. `parent_runs_out` lowers count errors (paired decrease, CI above 0).
8. `parent_runs_in` leaves more count errors than `parent_runs_out` (paired difference, CI above
   0).

For Stage 1 (no formal prediction): input-only forcing also lowers count errors, because the input
boundaries had a large effect on Stage 1 in free generation.

## Input-only and output-only forcing: results

Kaggle kernel `devyashb/bytebench-force-split-t1`, code build `build-3821efff6173`, 15 October
2026, 25 minutes. Same data (identical SHA-256). The forcing check passed in all 4 runs. Command:
`scripts/analyze_forcing.py --forced results/force_t1/results/runs results/force_split_t1/results/runs`.
Full tables: `results/force_split_t1/results/runs/summary.md` (not in git).

### Count errors, runs with different own patching (same runs in all conditions)

| Model | Runs | own | input only | output only | both (`parent_runs`) |
|---|---|---|---|---|---|
| Final | 228 | 0.307 | 0.325 | 0.268 | **0.149** |
| Stage 1 | 283 | 0.470 | **0.261** | 0.332 | **0.155** |

Any miss at the run: final 0.434 / 0.399 / 0.434 / 0.202; Stage 1 0.922 / 0.360 / 0.816 / 0.251.
On runs with the same own patching, no condition changes count errors by more than 0.02.

### Predictions

| # | Prediction | Final | Stage 1 |
|---|---|---|---|
| 7 | Output-only forcing lowers count errors | Decrease +0.039 [−0.031, +0.110]. **Not supported** | Decrease +0.138 [+0.083, +0.197]. **Supported** |
| 8 | Input-only forcing leaves more count errors than output-only forcing | +0.057 [−0.013, +0.127]. **Not supported** | −0.071 [−0.147, +0.003]. **Not supported** |

### What the results show

1. **Final model: the parent's boundaries help only on both sides together.** Input-only and
   output-only forcing do not lower the count errors; only both together do. The interaction
   (both − input only − output only + own) is −0.136 [−0.217, −0.052] for count errors and −0.197
   [−0.279, −0.121] for any miss.
2. **Stage 1: the two parts add up.** The input boundaries have the larger effect (any miss
   0.922 → 0.360), and the interaction is near 0 (+0.032 [−0.021, +0.089]). This agrees with the
   free-generation result: the parent's input boundaries help Stage 1 much and the final model
   not at all.
3. **Correction.** In the free-generation section I wrote that the effect in the first
   forced-decoding test comes mostly from the output boundaries. This test does not support
   that: for the final model, output-only forcing does not help.

### Exploratory: do the output patches match the input patches?

Not part of the predictions. For each run, the output patches (the decoder's boundaries over the
run and the next byte) either match the input patches of the same bytes or not. Count errors,
final model, runs with different own patching:

| Condition | Output matches input | Output does not match input |
|---|---|---|
| own | 0.219 (187 runs) | 0.707 (41 runs) |
| input only | 0.130 (146 runs) | 0.671 (82 runs) |
| output only | – | 0.268 (228 runs) |
| both | 0.149 (228 runs) | – |

- With its own boundaries, the final model's decoder usually repeats the input patching of the
  run (187 of 228 runs, also where the input patching differs from the parent's tokens). When
  it does, count errors are lower.
- Caution: when the mismatch occurs by itself, an uncertain model state can cause both the
  mismatch and the error. When the mismatch is forced (output only), the count errors are 0.268,
  much lower than 0.707.

### Interpretation after the split test

For the final model, the best copy needs input and output patches that are the same *and*
familiar to the global model (the parent's tokens). Patches that are the same but unfamiliar
(`flip_runs`, own deviating patches) and familiar patches on one side only both give more errors.
A possible explanation: the model copies the ID patch by patch, and the global model matches the
output patches to the input patches. This explanation is not tested.

For Stage 1, the input boundaries alone are the larger problem.

For a fix at inference time, the output boundaries would also have to follow the parent's tokens.
This is not possible in general, because a token boundary can depend on bytes that do not exist
yet.

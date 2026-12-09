# Paper

Paper draft: byteified LLMs on noisy Indian identifiers and Devanagari text (`main.tex`, ACL format).

## Build

XeLaTeX, because of the Devanagari examples:

    cd paper && latexmk -xelatex -outdir=../build/paper main.tex

Figures and the generated tables (`figures/*.pdf`, `tables/*.tex`):

    python scripts/make_figures.py

`\usepackage[review]{acl}` gives the anonymous version with line numbers. Change it to `preprint` (author and page numbers) or `final` (camera-ready). The acknowledgments show only with `preprint` or `final`.

## Sources of the numbers

Every number in the text comes from one of these files:

- `docs/main_t1.md`, `docs/main_canonical.md`, `docs/main_t2.md`, `docs/repeat_mechanism.md`, `docs/main_8b.md`, `docs/main_7b.md`.
- `figures/figure_data.json`.
- Exploratory analyses: `results/exploratory/exploratory.md` (`python scripts/exploratory.py`; `docs/exploratory.md`).
- Noisy shots and canonical mode at 8B: `docs/main_noisy_shots.md`, `docs/main_canonical_8b.md`.
- Segmentation, final − parent retention, log-odds scale, carrier language, nukta letters in MASSIVE (exploratory): `results/exploratory/segmentation.md` (`python scripts/exploratory_segmentation.py`; `docs/exploratory_segmentation.md`).
- String probe and bfloat16 check of the 7B set (preregistered): `docs/main_digits.md` (`python scripts/confirmatory_digits.py --results results/strings_main`; `python scripts/dtype_check_7b.py`).
- String probe on the Blama-8B set (preregistered): `docs/main_blama.md` (`python scripts/confirmatory_blama.py`; `python scripts/dtype_check_blama.py`).
- String probe on the TFree-HAT models (preregistered): `docs/main_hat.md` (`python scripts/confirmatory_hat.py`).

## Before submission

1. Make the anonymous mirror of the code and data (for example on anonymous.4open.science). Put its URL in `\coderepo` in `main.tex`, in place of the placeholder `bytebench-XXXX`.
2. Check that the "Use of AI assistants" paragraph is accurate and complete.
3. For the camera-ready version: add the project guide and the compute to the acknowledgments.

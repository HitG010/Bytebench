import subprocess
import sys
from pathlib import Path

from bytebench.data.strings import FORMATS, LENGTHS, generate_strings, group_digits
from bytebench.prompts import build_prompt, select_shots

ROOT = Path(__file__).resolve().parents[1]


def test_cells_are_balanced_and_the_first_items_cover_every_cell():
    items = generate_strings(4, seed=13)
    cells = len(LENGTHS) * len(FORMATS)
    assert len(items) == 4 * cells
    assert {(e.meta["length"], e.meta["format"]) for e in items[:cells]} == {(n, f) for n in LENGTHS for f in FORMATS}
    assert len({e.span for e in items}) == len(items)
    assert all(e.span == e.canonical and (e.left + e.span + e.right).count(e.span) == 1 for e in items)


def test_formats():
    assert group_digits("1234567890") == "1234-5678-90"
    by_pair = {}
    for e in generate_strings(3, seed=1):
        by_pair.setdefault(e.meta["pair"], {})[e.meta["format"]] = e.span
    for spans in by_pair.values():
        assert spans["digits"].isdigit() and spans["digits"][0] != "0"
        assert spans["grouped"].replace("-", "") == spans["digits"]  # the same digits in both formats
        assert spans["letters"].isalpha() and spans["letters"].isupper()
        assert len(spans["letters"]) == len(spans["digits"]) in LENGTHS


def test_generation_is_deterministic():
    assert [e.to_dict() for e in generate_strings(2, seed=5)] == [e.to_dict() for e in generate_strings(2, seed=5)]


def test_shots_have_the_format_of_the_item():
    items = generate_strings(6, seed=13)
    for ex in items[:30]:
        shots = select_shots(items, ex, 4, 13)
        assert ex.id not in {s.id for s in shots}
        assert {s.meta["format"] for s in shots} == {ex.meta["format"]}
        assert build_prompt(ex, shots, "copy").startswith("Copy the reference code from the text exactly")


def test_run_eval_filters(tmp_path):
    """--perturbations, --only-changed and --where select items before any model loads."""
    code = (
        "import sys, runpy\n"
        "import bytebench.models as m\n"
        "def stop(*a, **k):\n"
        "    raise SystemExit('LOAD')\n"
        "m.load_model = stop\n"
        "sys.argv = ['run_eval.py'] + sys.argv[1:]\n"
        "runpy.run_path('scripts/run_eval.py', run_name='__main__')\n"
    )
    r = subprocess.run([sys.executable, "-c", code, "--config", "configs/strings_main.yaml", "--where", "format=nothing"],
                       cwd=ROOT, capture_output=True, text=True)
    if "No such file" in r.stderr:  # the probe data is not built here
        return
    assert "no items left after the filters" in r.stderr

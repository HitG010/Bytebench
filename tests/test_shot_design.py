import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from confirmatory_shots import BLOCKS, CONTROL, controlled, design_contrast, environment_check, retention  # noqa: E402

B1, B2 = "repeat@0.1", "drop@0.1"


def values(**cells):
    """values[(role, block)][id] = (clean, noisy) from role_block keyword arguments."""
    names = {"p1": ("parent", B1), "f1": ("final", B1), "p2": ("parent", B2), "f2": ("final", B2),
             "pc": ("parent", CONTROL), "fc": ("final", CONTROL)}
    return {names[k]: v for k, v in cells.items()}


def test_retention_keeps_items_that_both_models_get_right_when_clean():
    v = values(p1={"a": (1, 0), "b": (1, 1), "c": (0, 0), "d": (1, 0)},
               f1={"a": (1, 1), "b": (1, 1), "c": (1, 1)})
    assert retention(v, "parent", "final", B1) == {"a": 1, "b": 0}  # c: parent wrong when clean; d: no final record


def test_design_contrast_needs_both_designs_and_averages_per_item():
    noisy = values(p1={"a": (1, 1), "b": (1, 1), "c": (0, 1)}, f1={"a": (1, 1), "b": (1, 0), "c": (1, 1)},
                   p2={"a": (1, 0)}, f2={"a": (1, 0)})
    clean = values(p1={"a": (1, 0), "b": (1, 1), "c": (1, 0)}, f1={"a": (1, 1), "b": (1, 1), "c": (1, 1)},
                   p2={"a": (1, 0)}, f2={"a": (1, 0)})
    # a: noisy-shot retention 0, clean-shot retention 1 -> -1 under B1; 0 - 0 under B2; mean -0.5.
    # b: -1 - 0 -> -1. c: does not qualify with noisy shots.
    assert design_contrast(noisy, clean, [B1, B2]) == pytest.approx({"a": -0.5, "b": -1.0})
    assert design_contrast(noisy, clean, [B1]) == pytest.approx({"a": -1.0, "b": -1.0})


def test_controlled_subtracts_the_context_control_per_item():
    v = values(p1={"a": (1, 0), "b": (1, 0)}, f1={"a": (1, 1), "b": (1, 1)},
               pc={"a": (1, 1)}, fc={"a": (1, 0)})
    assert controlled(v, "parent", "final", B1) == {"a": 2}  # b has no control value


def test_environment_check():
    main = [{"role": "final", "key": k, "pred": "x"} for k in "ab"]
    assert "passed: 2 of 2" in environment_check(main, main)
    assert "FAILED" in environment_check([{"role": "final", "key": "a", "pred": "y"}], main)
    assert "FAILED" in environment_check([], main)


def test_config_differs_from_the_t1_main_run_only_in_the_shots():
    new = yaml.safe_load(open(ROOT / "configs/t1_noisy_shots.yaml"))
    main = yaml.safe_load(open(ROOT / "configs/t1_main.yaml"))
    assert new["prompt"] == {"n_shots": 4, "modes": ["copy"], "shots": "matched", "noisy_shots": 2}
    assert new["decoding"].pop("score_gold") is False and main["decoding"].pop("score_gold") is True
    for key in ("seed", "triplets", "roles", "data", "perturbations", "decoding"):
        assert new[key] == main[key], key
    assert sorted(f"{p['name']}@{p['rates'][0]}" for p in new["perturbations"]) == BLOCKS

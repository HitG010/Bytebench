import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from confirmatory_blama import check_design, first_wrong, primary  # noqa: E402
from digit_tokens import token_sizes  # noqa: E402

from bytebench.specs import load_specs  # noqa: E402


def probe(final=0.3, n=40, bwen=True):
    """n long pairs: Blama-8B fails on plain digits (not on grouped); Bwen-8B copies all."""
    em, item = {}, {}
    rng = np.random.default_rng(0)
    for k in range(n):
        for fmt in ("digits", "grouped"):
            i = f"tp-{1000 + 2 * k + (fmt == 'grouped'):05d}"
            item[i] = (fmt, 18, f"18-{k}")
            for t, f in (("blama8b", final), ("bwen8b", 1.0)):
                if t == "bwen8b" and not bwen:
                    continue
                em.setdefault((t, "parent"), {})[i] = 1.0
                em.setdefault((t, "final"), {})[i] = 1.0 if fmt == "grouped" else float(rng.random() < f)
    return em, item


def test_primary_gives_three_tests_with_holm_and_verdicts():
    tests = primary(*probe())
    assert [t["name"] for t in tests] == ["B1", "B2", "B3"]
    assert [np.sign(t["est"].value) for t in tests] == [-1, 1, -1]
    assert all(t["verdict"] == "supported" and t["holm"] >= t["est"].p for t in tests)


def test_primary_without_a_deficit_supports_nothing():
    tests = primary(*probe(final=1.0))
    assert all(t["est"].value == 0 and t["verdict"] == "not supported" for t in tests)


def test_primary_leaves_out_the_set_contrast_without_bwen_records():
    assert [t["name"] for t in primary(*probe(bwen=False))] == ["B1", "B2"]


def test_first_wrong():
    assert first_wrong("123456", "123456") == 6
    assert first_wrong("123456", "123956") == 3
    assert first_wrong("123456", "1234") == 4
    assert first_wrong("123456", "923456") == 0


def records(n=900, start=150, **change):
    pinned = {s.name: s.revision for s in load_specs(triplets=["blama8b"])}
    rows = []
    for model, revision in pinned.items():
        for k in range(n):
            rows.append({"model": model, "role": model.split("-")[-1], "triplet": "blama8b", "revision": revision,
                         "dtype": "float16", "n_gpus": 2, "mode": "copy", "perturbation": "clean",
                         "task": "tp_strings", "id": f"tp-{start + k:05d}"} | change)
    return rows


def test_check_design():
    assert check_design(records(), smoke=False) == []
    assert check_design(records(n=60, start=0), smoke=True) == []
    assert any("900" in p for p in check_design(records(n=899), smoke=False))
    assert any("dtype" in p for p in check_design(records(dtype="bfloat16"), smoke=False))
    assert any("revision" in p for p in check_design(records(revision="0"), smoke=False))
    assert any("smoke items" in p for p in check_design(records(start=149), smoke=False))
    assert any("three models" in p for p in check_design([r for r in records() if r["role"] != "stage1"], smoke=False))


class Tok:
    """Splits a text into pieces of at most three characters, as a tokenizer that groups digits."""

    def __call__(self, text, return_offsets_mapping, add_special_tokens):
        return {"offset_mapping": [(i, min(i + 3, len(text))) for i in range(0, len(text), 3)]}


def test_token_sizes_counts_only_the_span():
    assert token_sizes(Tok(), "ab ", "1234567", " cd") == (3, 3, 1)   # tokens: "ab ", "123", "456", "7 c", "d"
    assert token_sizes(Tok(), "a", "12345", "") == (2, 3)             # tokens: "a12", "345"


def test_bfloat16_rule():
    from dtype_check_blama import holds

    from bytebench.stats import paired_bootstrap

    deficit, none = paired_bootstrap(np.array([-1.0] * 30 + [0.0] * 30)), paired_bootstrap(np.array([-1.0, 1.0] * 30))
    assert holds(deficit, deficit)
    assert not holds(deficit, none)                                        # interval contains 0
    assert not holds(deficit, paired_bootstrap(np.array([1.0] * 30 + [0.0] * 30)))  # other sign

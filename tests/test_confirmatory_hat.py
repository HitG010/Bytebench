import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from confirmatory_hat import check_blama, check_design, primary  # noqa: E402
from digit_tokens import word_sizes  # noqa: E402

from bytebench.specs import load_specs  # noqa: E402


def probe(hat8b=1.0, hat7b=1.0, blama=0.6, n=60, with_blama=True):
    """n long plain digit strings; the parents copy all; each other model copies a share of them."""
    em, item = {}, {}
    rng = np.random.default_rng(0)
    shares = {("hat8b", "final"): hat8b, ("hat7b", "final"): hat7b}
    if with_blama:
        shares[("blama8b", "final")] = blama
        em[("blama8b", "parent")] = {}
    em[("hat8b", "parent")] = {}
    for k in range(n):
        i = f"tp-{1000 + k:05d}"
        item[i] = ("digits", 18, f"18-{k}")
        for m in [m for m in em if m[1] == "parent"]:
            em[m][i] = 1.0
        for m, share in shares.items():
            em.setdefault(m, {})[i] = float(rng.random() < share)
    return em, item


def verdicts(tests):
    return {t["name"]: t["verdict"] for t in tests}


def test_all_three_supported_when_the_hat_models_copy_and_blama_does_not():
    tests = primary(*probe())
    assert [t["name"] for t in tests] == ["G1", "G2", "G3"]
    assert verdicts(tests) == {"G1": "supported", "G2": "supported", "G3": "supported"}
    assert tests[0]["est"].value == 0 and tests[1]["est"].value > 0


def test_a_deficit_of_hat8b_fails_g1_and_g2():
    tests = verdicts(primary(*probe(hat8b=0.6, blama=0.6)))
    assert tests["G1"] == "not supported" and tests["G2"] == "not supported"


def test_g3_needs_the_lower_bound():
    assert verdicts(primary(*probe(hat7b=0.9)))["G3"] == "not supported"


def test_g2_is_left_out_without_the_blama_records():
    assert [t["name"] for t in primary(*probe(with_blama=False))] == ["G1", "G3"]


def records(n=900, start=150, models=("hat8b-parent", "hat8b-final", "hat7b-final"), **change):
    pinned = {s.name: s.revision for s in load_specs(triplets=["hat8b", "hat7b"])}
    rows = []
    for model in models:
        triplet, role = model.split("-")
        for k in range(n):
            rows.append({"model": model, "role": role, "triplet": triplet, "revision": pinned[model],
                         "kind": "subword" if role == "parent" else "hat", "dtype": "bfloat16", "n_gpus": 2,
                         "mode": "copy", "perturbation": "clean", "task": "tp_strings",
                         "id": f"tp-{start + k:05d}"} | change)
    return rows


def test_check_design():
    assert check_design(records(), smoke=False) == ([], [])
    problems, notes = check_design(records(n=150, start=0, models=("hat8b-final", "hat7b-final")), smoke=True)
    assert problems == [] and notes == ["hat8b-parent: no records"]
    assert any("no records" in p for p in check_design(records(models=("hat8b-final", "hat7b-final")), smoke=False)[0])
    assert any("900" in p for p in check_design(records(n=899), smoke=False)[0])
    assert any("dtype" in p for p in check_design(records(dtype="float16"), smoke=False)[0])
    assert any("dtype" in p for p in check_design(records(n_gpus=1), smoke=False)[0])
    assert any("revision" in p for p in check_design(records(revision="0"), smoke=False)[0])
    assert any("kind" in p for p in check_design(records(kind="byte"), smoke=False)[0])
    assert any("smoke items" in p for p in check_design(records(start=149), smoke=False)[0])
    assert any("copy mode" in p for p in check_design(records(mode="canonical"), smoke=False)[0])


def blama_records(ids, **change):
    pinned = {s.name: s.revision for s in load_specs(triplets=["blama8b"])}
    return [{"model": f"blama8b-{role}", "role": role, "triplet": "blama8b", "revision": pinned[f"blama8b-{role}"],
             "dtype": "bfloat16", "n_gpus": 2, "mode": "copy", "perturbation": "clean", "task": "tp_strings",
             "format": "digits", "id": i} | change for role in ("parent", "final") for i in ids]


def test_check_blama():
    ids = [f"tp-{150 + k:05d}" for k in range(300)]
    assert check_blama(blama_records(ids), ids[:180]) == []
    assert any("float16" in p for p in check_blama(blama_records(ids, dtype="float16"), ids[:180]))
    assert any("no record" in p for p in check_blama(blama_records(ids), ids[:180] + ["tp-09999"]))
    assert any("299" in p for p in check_blama(blama_records(ids[:299]), ids[:180]))


class Splitter:
    """Splits a text at spaces, with the space at the start of the next word, as the HAT splitter does."""

    def split_with_limit(self, text, limit):
        words, cur = [], ""
        for ch in text:
            if ch == " " and cur:
                words.append(cur)
                cur = ""
            cur += ch
        return [list(w.encode())[i:i + limit] for w in words + [cur] for i in range(0, len(w.encode()), limit)]


def test_word_sizes_counts_only_the_span():
    assert word_sizes(Splitter(), "ab ", "1234567", " cd", 100) == (7,)     # words: "ab", " 1234567", " cd"
    assert word_sizes(Splitter(), "ab ", "1234567", " cd", 4) == (3, 4)     # " 123", "4567"
    assert word_sizes(Splitter(), "é ", "12", "", 100) == (2,)               # byte offsets

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from confirmatory_digits import answer_kind, equivalence, hypothesis_values, is_smoke, primary  # noqa: E402


def probe(final7=0.0, final1=0.5, n=40):
    """n long pairs: Bolmo-7B fails on plain digits (not on grouped); Bwen-8B copies all."""
    em, item = {}, {}
    rng = np.random.default_rng(0)
    for k in range(n):
        for fmt in ("digits", "grouped"):
            i = f"tp-{1000 + 2 * k + (fmt == 'grouped'):05d}"
            item[i] = (fmt, 18, f"18-{k}")
            for t, f in (("bolmo7b", final7), ("bolmo1b", final1), ("bwen8b", 1.0)):
                em.setdefault((t, "parent"), {})[i] = 1.0
                em.setdefault((t, "final"), {})[i] = 1.0 if fmt == "grouped" else float(rng.random() < f)
    return em, item


def test_hypothesis_values_have_the_predicted_signs():
    em, item = probe()
    assert hypothesis_values(em, item, "deficit", "bolmo7b").mean() == -1.0
    assert hypothesis_values(em, item, "separators", "bolmo7b").mean() == 1.0   # grouped gap 0 - digits gap -1
    assert hypothesis_values(em, item, "set contrast", "bolmo7b").mean() == -1.0
    assert len(hypothesis_values(em, item, "separators", "bolmo1b")) == 40      # one value per pair


def test_primary_gives_six_tests_with_holm_and_verdicts():
    tests = primary(*probe())
    assert [t["name"] for t in tests] == ["H1", "H2", "H3", "H4", "H5", "H6"]
    assert all(t["verdict"] == "supported" for t in tests)
    assert all(t["holm"] >= t["est"].p for t in tests)


def test_primary_leaves_out_a_set_without_records():
    em, item = probe()
    em = {k: v for k, v in em.items() if k[0] != "bwen8b"}
    assert [t["name"] for t in primary(em, item)] == ["H1", "H2", "H3", "H4"]
    assert equivalence(em, item) is None


def test_equivalence_needs_the_interval_inside_the_margin():
    em, item = probe()
    assert equivalence(em, item)[1] is True
    for i in list(em[("bwen8b", "final")])[:20]:
        em[("bwen8b", "final")][i] = 0.0
    assert equivalence(em, item)[1] is False


def test_small_helpers():
    assert is_smoke("tp-00149") and not is_smoke("tp-00150")
    assert [answer_kind("1234", p) for p in ("1234", "124", "12334", "1239")] == ["correct", "shorter", "longer", "same length"]

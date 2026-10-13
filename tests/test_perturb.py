import random
import unicodedata
from dataclasses import replace

import pytest

from bytebench.data import generate_identifiers
from bytebench.perturb import REGISTRY, PerturbSpec, check_valid, perturb_dataset, perturb_example
from bytebench.perturb.devanagari import PRECOMPOSED_NUKTA
from bytebench.schema import Example

DETERMINISTIC = {"antspeak", "uppercase", "nfd"}
MIXED = "Mera order KA 05 MN-1234 abhi nahi aaya, \u091c\u093c\u0930\u0942\u0930 \u0906\u091c \u0915\u094d\u0937\u092e\u093e"


def ex(span="WH-1000XM5", left="Is the model ", right=" in stock?"):
    return Example(id="x1", task="t", slot="model number", left=left, span=span, right=right, canonical=span)


@pytest.mark.parametrize("name", sorted(set(REGISTRY) - DETERMINISTIC))
def test_rate_zero_is_identity(name):
    assert REGISTRY[name](MIXED, 0.0, random.Random(0)) == MIXED


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_same_seed_same_result(name):
    a = perturb_example(ex(), PerturbSpec(name, 0.3, "all"), seed=1)
    b = perturb_example(ex(), PerturbSpec(name, 0.3, "all"), seed=1)
    assert a == b


def test_different_seeds_differ():
    e = ex(span="OD4127730091827364551")
    draws = {perturb_example(e, PerturbSpec("drop", 0.3), seed=s).span for s in range(5)}
    assert len(draws) > 1


def test_antspeak():
    assert REGISTRY["antspeak"]("ab c-1", 1.0, random.Random(0)) == "A B C - 1"


def test_answer_target_changes_only_the_gold():
    e = ex()
    p = perturb_example(e, PerturbSpec("antspeak", 1.0, "answer"), seed=0)
    assert (p.left, p.right) == (e.left, e.right)
    assert p.gold("copy") == "W H - 1 0 0 0 X M 5"
    assert p.gold("canonical") == "WH-1000XM5"
    assert p.meta["changed"]


def test_context_target_keeps_answer_separated():
    e = ex()
    p = perturb_example(e, PerturbSpec("space_delete", 1.0, "context"), seed=0)
    assert p.span == e.span
    assert p.left.endswith(" ") and p.right.startswith(" ")
    assert p.left.count(" ") == 1 and p.right.count(" ") == 1


def test_nfc_decomposes_precomposed_nukta():
    # Composition exclusions: NFC never produces U+0958-U+095F.
    for pre, dec in PRECOMPOSED_NUKTA.items():
        assert unicodedata.normalize("NFC", pre) == dec
        assert unicodedata.normalize("NFC", dec) == dec


def test_nukta_round_trip():
    dec = "\u091c\u093c\u0930\u0942\u0930"
    pre = REGISTRY["nukta_precompose"](dec, 1.0, random.Random(0))
    assert pre == "\u095b\u0930\u0942\u0930"
    assert REGISTRY["nukta_decompose"](pre, 1.0, random.Random(0)) == dec


def test_vowel_split_survives_nfc():
    out = REGISTRY["vowel_split"]("\u0906\u091c", 1.0, random.Random(0))
    assert out == "\u0905\u093e\u091c"
    assert unicodedata.normalize("NFC", out) == out


def test_joiner_goes_after_virama_only():
    text = "\u0915\u094d\u0937\u092e\u093e"
    out = REGISTRY["joiner_insert"](text, 1.0, random.Random(0))
    assert len(out) == len(text) + 1
    assert out[2] in ("\u200c", "\u200d")
    assert out[:2] + out[3:] == text


def test_homoglyph_keeps_digits():
    out = REGISTRY["homoglyph"]("SBIN0001234", 1.0, random.Random(0))
    assert out != "SBIN0001234"
    assert out[4:] == "0001234"


def test_romanized_variant_uses_attested_forms():
    out = REGISTRY["romanized_variant"]("Mera order abhi nahi aaya", 1.0, random.Random(3)).split()
    assert out[0] == "Meraa"  # only attested variant, case kept
    assert out[1] == "order" and out[4] == "aaya"  # unknown words unchanged
    assert out[2] in {"abi", "abhee"}
    assert out[3] in {"nahin", "nhi", "nai"}


def test_script_switch_writes_devanagari():
    out = REGISTRY["script_switch"]("abhi nahi aaya", 1.0, random.Random(0))
    assert out == "\u0905\u092d\u0940 \u0928\u0939\u0940\u0902 aaya"


def test_check_valid():
    assert check_valid(ex()) == (True, "ok")
    assert check_valid(ex(span="12", left="Room 12, code ", right=".")) == (False, "span_not_unique")
    assert check_valid(ex(span="")) == (False, "empty_span")
    moved = replace(ex(span="AB-1"), span="AB-2")
    assert check_valid(moved, {"AB-2"}) == (False, "collides_with_other_answer")


def test_perturb_dataset_accounts_for_every_draw():
    clean = generate_identifiers(30, seed=1)
    specs = [PerturbSpec("drop", 0.5), PerturbSpec("antspeak", 1.0)]
    kept, rejected = perturb_dataset(clean, specs, seeds=[0, 1])
    assert len(kept) + sum(rejected.values()) == 30 * 2 * 2
    assert all(check_valid(k)[0] and k.meta["changed"] for k in kept)


def test_unchanged_draws_are_dropped():
    clean = generate_identifiers(30, seed=1)
    pins = [e for e in clean if e.slot == "PIN code"]  # digits only: homoglyph cannot change them
    kept, rejected = perturb_dataset(pins, [PerturbSpec("homoglyph", 1.0)], seeds=[0])
    assert kept == [] and rejected == {"homoglyph@1.0:unchanged": len(pins)}
    kept, _ = perturb_dataset(pins, [PerturbSpec("homoglyph", 1.0)], seeds=[0], keep_unchanged=True)
    assert len(kept) == len(pins)

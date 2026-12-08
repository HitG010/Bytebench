from dataclasses import dataclass

import numpy as np
import pytest

from bytebench.data import generate_identifiers
from bytebench.metrics import clean_prediction, levenshtein, score, truncate_utf8
from bytebench.prompts import build_prompt, select_shots
from bytebench.runner import byte_budget, run_model
from bytebench.schema import read_jsonl
from bytebench.stats import diff_in_diff, holm, mcnemar_exact


# --- data -------------------------------------------------------------------------------

def test_identifiers_are_unique_and_unambiguous():
    exs = generate_identifiers(200, seed=5)
    assert len(exs) == 200
    assert len({e.span for e in exs}) == 200
    assert all(e.context.count(e.span) == 1 for e in exs)
    assert all(e.span == e.canonical for e in exs)
    assert len({e.slot for e in exs}) == 9
    assert generate_identifiers(50, seed=5) == exs[:50]


# --- metrics ----------------------------------------------------------------------------

def test_truncate_utf8_does_not_split_characters():
    assert truncate_utf8("ab\u0915", 4) == "ab"
    assert truncate_utf8("ab\u0915", 5) == "ab\u0915"


def test_clean_prediction():
    assert clean_prediction(" OD123\nText: more") == "OD123"
    assert clean_prediction(" OD123\n", max_bytes=4) == "OD1"


def test_score():
    assert score("WH-1000XM5", "WH-1000XM5") == {"em_strict": 1.0, "em_nfc": 1.0, "contains": 1.0, "em_norm": 1.0, "cer": 0.0}
    s_span = score("model WH-1000XM5 hai", "WH-1000XM5")
    assert s_span["em_strict"] == 0.0 and s_span["contains"] == 1.0
    s = score("wh\u200b-1000xm5", "WH-1000XM5")
    assert s["em_strict"] == 0.0 and s["em_norm"] == 1.0
    assert score("\uff15\uff16\uff10", "560")["em_norm"] == 1.0  # NFKC folds fullwidth


def test_em_nfc():
    # precomposed nukta letter (gold as written) against base + nukta (what an NFC tokenizer reads)
    s = score("\u092b\u093c\u0942\u0932", "\u095e\u0942\u0932")
    assert s["em_strict"] == 0.0 and s["em_nfc"] == 1.0
    assert score("a\u200bb", "ab")["em_nfc"] == 0.0  # NFC keeps zero-width characters


def test_levenshtein():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3


# --- stats ------------------------------------------------------------------------------

def test_mcnemar():
    assert mcnemar_exact(np.ones(5), np.ones(5))[0] == 1.0
    p, a_only, b_only = mcnemar_exact(np.ones(10), np.zeros(10))
    assert (a_only, b_only) == (10, 0)
    assert p == pytest.approx(2 / 1024)


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_bootstrap_p_value():
    from bytebench.stats import paired_bootstrap

    assert paired_bootstrap(np.zeros(30)).p == 1.0
    assert paired_bootstrap(np.ones(30)).p == 0.0
    mixed = paired_bootstrap(np.array([1.0, -1.0] * 20))
    assert mixed.p > 0.5


def test_cluster_bootstrap():
    from bytebench.stats import cluster_bootstrap, paired_bootstrap

    values = np.random.default_rng(1).normal(size=40)
    one_per_cluster, item = cluster_bootstrap(values, list(range(40))), paired_bootstrap(values)
    assert (one_per_cluster.value, one_per_cluster.lo, one_per_cluster.hi, one_per_cluster.p) == \
        (item.value, item.lo, item.hi, item.p)
    # Four clusters of identical items: the cluster interval is wider than the item interval.
    grouped = np.repeat([1.0, -1.0, 1.0, 0.0], 10)
    wide, narrow = cluster_bootstrap(grouped, list(np.repeat(list("abcd"), 10))), paired_bootstrap(grouped)
    assert wide.value == narrow.value
    assert wide.hi - wide.lo > narrow.hi - narrow.lo
    with pytest.raises(ValueError):
        cluster_bootstrap(np.array([]), [])


def test_diff_in_diff_sign():
    n = 50
    est = diff_in_diff(np.ones(n), np.zeros(n), np.ones(n), np.ones(n))
    assert est.value == 1.0 and est.lo == 1.0 and est.hi == 1.0
    with pytest.raises(ValueError):
        diff_in_diff(np.ones(3), np.ones(2), np.ones(3), np.ones(3))


# --- prompts and runner -----------------------------------------------------------------

def test_shots_and_prompt():
    exs = generate_identifiers(90, seed=2)
    target = exs[0]
    shots = select_shots(exs, target, 4, seed=13)
    assert len(shots) == 4
    assert all(s.slot == target.slot and s.id != target.id for s in shots)
    assert shots == select_shots(exs, target, 4, seed=13)
    prompt = build_prompt(target, shots, "copy")
    assert prompt.endswith(f"Text: {target.context}\nAnswer:")
    assert f"Answer: {shots[0].span}\n" in prompt


def test_byte_budget():
    assert byte_budget("ab", 2.0, 8) == 12
    assert byte_budget("\u0915", 2.0, 0) == 6


@dataclass
class _Spec:
    name: str = "fake-parent"
    triplet: str = "fake"
    role: str = "parent"
    kind: str = "subword"


@dataclass
class _Out:
    texts: list
    seconds: float


class PerfectCopier:
    """Fake model: returns the gold answer for the last 'Text:' line, then rambles on."""

    spec = _Spec()

    def __init__(self, answers: dict[str, str]):
        self.answers = answers

    def n_units(self, text: str) -> int:
        return len(text.split())

    def generate(self, prompts, max_new_bytes, stop="\n"):
        texts = []
        for p in prompts:
            context = p.rsplit("Text: ", 1)[1].rsplit("\nAnswer:", 1)[0]
            texts.append(" " + self.answers[context] + "\nText: next item")
        return _Out(texts, 0.01)

    def score_gold(self, prompt, continuation):
        return {"gold_nll": 0.5, "gold_bytes": len(continuation.encode()), "gold_bpb": 0.1, "tf_em": True}


def test_runner_end_to_end_and_resume(tmp_path):
    exs = generate_identifiers(90, seed=3)
    lm = PerfectCopier({e.context: e.span for e in exs})
    out = tmp_path / "fake.jsonl"
    n = run_model(lm, exs[:10], shot_pool=exs, out_path=out, modes=("copy", "canonical"), batch_size=3)
    assert n == 20
    rows = list(read_jsonl(out))
    assert all(r["em_strict"] == 1.0 for r in rows)
    assert run_model(lm, exs[:10], shot_pool=exs, out_path=out, modes=("copy", "canonical")) == 0


def test_runner_stops_at_the_deadline(tmp_path):
    import time

    exs = generate_identifiers(90, seed=3)
    lm = PerfectCopier({e.context: e.span for e in exs})
    out = tmp_path / "fake.jsonl"
    assert run_model(lm, exs[:5], shot_pool=exs, out_path=out, deadline=time.time() - 1) == 0
    assert run_model(lm, exs[:5], shot_pool=exs, out_path=out, deadline=time.time() + 600) == 5


# --- specs ------------------------------------------------------------------------------

def test_every_model_is_pinned():
    from bytebench.specs import load_specs

    specs = load_specs()
    assert len(specs) == 15  # four triplets; TFree-HAT 8B (parent, final) and 7B (final only)
    assert all(s.revision and len(s.revision) == 40 for s in specs)
    assert {s.kind for s in specs if s.role == "parent"} == {"subword"}
    assert {s.kind for s in specs if s.role != "parent"} == {"byte", "hat"}
    assert {s.triplet for s in specs if s.kind == "hat"} == {"hat8b", "hat7b"}


def test_sets_may_lack_a_role():
    import pytest

    from bytebench.specs import load_specs

    assert [s.name for s in load_specs(triplets=["hat8b", "hat7b"])] == ["hat8b-parent", "hat8b-final", "hat7b-final"]
    with pytest.raises(ValueError):
        load_specs(triplets=["hat7b"], roles=["parent"])


def test_runner_records_gold_scores(tmp_path):
    exs = generate_identifiers(90, seed=3)
    lm = PerfectCopier({e.context: e.span for e in exs})
    out = tmp_path / "scored.jsonl"
    run_model(lm, exs[:3], shot_pool=exs, out_path=out, score_gold=True)
    rows = list(read_jsonl(out))
    assert all(r["tf_em"] is True and r["gold_bytes"] == len((" " + r["gold"]).encode()) for r in rows)


def test_balance_layers():
    from bytebench.models import balance_layers

    # contiguous blocks; GPU 0 also holds the other parameters, so it gets fewer layers
    gpus = balance_layers(rest=1368, layer_sizes=[193] * 36, n_gpus=2)
    assert gpus == sorted(gpus) and set(gpus) == {0, 1}
    assert gpus.count(0) == 14
    assert balance_layers(rest=0, layer_sizes=[1] * 4, n_gpus=2) == [0, 0, 1, 1]
    assert balance_layers(rest=0, layer_sizes=[1] * 3, n_gpus=1) == [0, 0, 0]


def test_subword_tf():
    from bytebench.models import subword_tf

    vocab = {1: " [", 2: "\u0924", 3: "]", 4: "]\n\n", 5: "\n", 6: "].", 7: "\ufffd", 8: "\ufffd\u093e"}
    decode = lambda ids: "".join(vocab[i] for i in ids)  # noqa: E731
    assert subword_tf(decode, [1, 2, 3], [1, 2, 3], after=5) == (True, True)
    assert subword_tf(decode, [1, 2, 4], [1, 2, 3], after=1) == (True, True)  # "]" joined with the newlines
    assert subword_tf(decode, [1, 2, 6], [1, 2, 3], after=5) == (True, False)  # gold written, no stop
    assert subword_tf(decode, [1, 3, 3], [1, 2, 3], after=5) == (False, True)
    assert subword_tf(decode, [1, 2, 8], [1, 2, 7], after=5)[0] is False  # partial character: ids must match

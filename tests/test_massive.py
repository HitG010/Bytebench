import json
import unicodedata

import pytest

from bytebench.data.massive_hi import load_massive_hi, parse_annotation

NUKTA_DECOMPOSED = "ज़रूर"  # ज़रूर, base + NUKTA
NUKTA_PRECOMPOSED = "ज़रूर"  # the same word, precomposed letter


def _row(i, annot, partition="test"):
    utt, _ = parse_annotation(annot)
    return {"id": str(i), "partition": partition, "intent": "x", "annot_utt": annot, "utt": utt}


@pytest.fixture
def source(tmp_path):
    rows = [_row(i, f"मुझे [date : सोमवार {i}] को [time : सुबह {i} बजे] जगाना") for i in range(30)]
    rows += [_row(100 + i, f"[place_name : शहर{i}] में मौसम") for i in range(30)]
    rows += [
        _row(200, "[place_name : Delhi] में मौसम"),  # Latin span: not used
        _row(201, "[date : कल] और कल"),  # span not unique in the text: not used
        _row(202, f"[place_name : {NUKTA_DECOMPOSED}] जाना"),
        _row(203, f"[place_name : {NUKTA_PRECOMPOSED}] जाना"),  # the same span after NFC
        _row(204, "[color_type : लाल] रंग"),  # rare slot type
    ]
    path = tmp_path / "hi-IN.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def test_parse_annotation():
    text, slots = parse_annotation("मुझे [date : इस सप्ताह] सुबह [time : पांच बजे] जगा दो")
    assert text == "मुझे इस सप्ताह सुबह पांच बजे जगा दो"
    assert [(s, text[a:b]) for s, a, b in slots] == [("date", "इस सप्ताह"), ("time", "पांच बजे")]


def test_items_follow_the_rules(source):
    items = load_massive_hi(source, 50, min_slot=20)
    assert [ex.id for ex in items] == [f"t2-{i:05d}" for i in range(50)]
    assert all(ex.left + ex.span + ex.right == ex.context and ex.context.count(ex.span) == 1 for ex in items)
    assert all(ex.span == ex.canonical and ex.task == "t2_devanagari" for ex in items)
    assert len({ex.meta["massive_id"] for ex in items}) == 50  # one item per utterance
    assert len({unicodedata.normalize("NFC", ex.span) for ex in items}) == 50
    assert not any(ex.span in ("Delhi", "कल", "लाल") for ex in items)
    assert {ex.slot for ex in items} <= {"date", "time", "place name"}
    assert items == load_massive_hi(source, 50, min_slot=20)  # deterministic


def test_oversampled_spans_are_all_taken(source):
    items = load_massive_hi(source, 5, min_slot=20, oversample=["nukta_precompose", "nukta_decompose"])
    rare = [ex for ex in items if ex.meta["oversampled"]]
    assert len(rare) == 1 and rare[0].span in (NUKTA_DECOMPOSED, NUKTA_PRECOMPOSED)
    assert rare[0].meta["nfc"] == (rare[0].span == NUKTA_DECOMPOSED)


def test_too_few_items(source):
    with pytest.raises(ValueError):
        load_massive_hi(source, 500, min_slot=20)


def test_marks_show_the_span_and_noise_does_not_move_them(source):
    from bytebench.perturb import PerturbSpec, perturb_dataset
    from bytebench.prompts import build_prompt

    items = load_massive_hi(source, 50, min_slot=20, mark=True)
    assert all(f"[{ex.span}]" in ex.context and ex.context.count("[") == 1 for ex in items)
    noisy, _ = perturb_dataset(items, [PerturbSpec("punct_insert", 0.5, "context")], [0, 1, 2])
    assert noisy and all(f"[{ex.span}]" in ex.context and ex.span == ex.canonical for ex in noisy)
    prompt = build_prompt(items[0], items[1:5], "copy")
    assert prompt.startswith(f"Copy the {items[0].slot} in square brackets")
    assert all(f"Answer: [{s.span}]\n" in prompt for s in items[1:5])  # answers between the marks
    assert [ex.span for ex in items] == [ex.span for ex in load_massive_hi(source, 50, min_slot=20)]


def test_strip_marks():
    from bytebench.metrics import strip_marks

    assert strip_marks("[आगरा]", ["[", "]"]) == "आगरा"
    assert strip_marks("[आगरा] में", ["[", "]"]) == "आगरा"
    assert strip_marks("[आगरा", ["[", "]"]) == "आगरा"
    assert strip_marks("आगरा", ["[", "]"]) == "आगरा"
    assert strip_marks("[आगरा]", None) == "[आगरा]"


def test_runner_scores_marked_answers_without_the_marks(source, tmp_path):
    from test_core import PerfectCopier

    from bytebench.runner import run_model
    from bytebench.schema import read_jsonl

    items = load_massive_hi(source, 50, min_slot=20, mark=True)
    lm = PerfectCopier({ex.context: f"[{ex.span}]" for ex in items})
    out = tmp_path / "marked.jsonl"
    run_model(lm, items[:5], shot_pool=items, out_path=out, score_gold=True)
    rows = list(read_jsonl(out))
    assert all(r["pred"] == r["gold"] and r["em_strict"] == 1.0 for r in rows)
    assert all(r["raw"].startswith(f" [{r['gold']}]") for r in rows)
    assert all(r["gold_bytes"] == len(f" [{r['gold']}]".encode()) for r in rows)  # scored with the marks

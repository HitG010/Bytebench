"""Exact-match metrics and output post-processing."""

from __future__ import annotations

import re
import unicodedata

INVISIBLES = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))
_WS_RE = re.compile(r"\s+")


def truncate_utf8(text: str, max_bytes: int) -> str:
    """Cut ``text`` to at most ``max_bytes`` UTF-8 bytes without splitting a character."""
    return text.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")


def clean_prediction(raw: str, stop: str = "\n", max_bytes: int | None = None) -> str:
    """Apply the same byte budget to every model, then cut at the stop string."""
    text = truncate_utf8(raw, max_bytes) if max_bytes is not None else raw
    if stop and stop in text:
        text = text[: text.index(stop)]
    return text.strip()


def strip_marks(pred: str, marks: tuple[str, str] | list[str] | None) -> str:
    """Marked items (answers shown as ``[span]``): remove the opening mark and cut at the closing mark.

    A missing mark is not an error: ``[span`` and ``span`` both give ``span``.
    """
    if not marks:
        return pred
    start, end = marks
    if pred.startswith(start):
        pred = pred[len(start) :]
    return pred[: pred.index(end)] if end in pred else pred


def normalize(text: str) -> str:
    """Lenient form: NFKC, drop invisible characters, casefold, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text).translate(INVISIBLES).casefold()
    return _WS_RE.sub(" ", text).strip()


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred: str, gold: str) -> float:
    """Character error rate over code points."""
    return levenshtein(pred, gold) / max(1, len(gold))


def em_nfc(pred: str, gold: str) -> float:
    """Exact match after NFC. A model whose tokenizer applies NFC (Qwen3, Bwen) cannot see or write
    the non-NFC form of a text (e.g. precomposed nukta letters), so strict EM would score the
    tokenizer. Equal to strict EM when NFC changes neither text."""
    return float(unicodedata.normalize("NFC", pred) == unicodedata.normalize("NFC", gold.strip()))


def score(pred: str, gold: str) -> dict[str, float]:
    """``pred`` must already be cleaned with :func:`clean_prediction`."""
    return {
        "em_strict": float(pred == gold.strip()),
        "em_nfc": em_nfc(pred, gold),
        "contains": float(bool(gold.strip()) and gold.strip() in pred),  # right copy, maybe wrong span
        "em_norm": float(normalize(pred) == normalize(gold)),
        "cer": cer(pred, gold),
    }

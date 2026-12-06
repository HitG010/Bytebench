import torch

from bytebench.swap import _Swap, digit_patch

OFF = 4  # byte b has id OFF + b; ids below OFF are special (BOS = 1)


class FakeEncoder:
    """Mimics Bolmo's local encoder: prefill pools one vector per patch end, decoding one vector at a patch end."""

    def __init__(self):
        self.has_cache, self.cache_seqlens = True, 0

    def forward(self, input_ids, true_boundary_mask=None, boundary_state=None, **kwargs):
        if self.cache_seqlens == 0:
            bm = true_boundary_mask
            pe = torch.zeros(1, int(bm.sum()), 2)
        else:
            bm = None
            pe = torch.zeros(1, 1, 2) if boundary_state else torch.zeros(0, 1, 2)
        self.cache_seqlens += input_ids.shape[1]
        return None, pe, None, bm


def ids(text: bytes, bos=True):
    return torch.tensor([[1] * bos + [OFF + b for b in text]])


def test_digit_patch():
    assert digit_patch(b"123") and digit_patch(b"7")
    assert not digit_patch(b"1234") and not digit_patch(b"12a") and not digit_patch(b"")


def test_prefill_swaps_only_digit_patches_in_scope():
    table = {b"123": torch.tensor([1.0, 1.0]), b"45": torch.tensor([2.0, 2.0])}
    enc = FakeEncoder()
    swap = _Swap(enc, OFF, table, "in")
    # [BOS] "a " "123" "45" " x": patch ends after BOS, " ", "3", "5", and inside the tail
    text = b"a 12345 x"
    mask = torch.tensor([[True, False, True, False, False, True, False, True, False, False]])
    _, pe, _, _ = swap(enc.forward, ids(text), true_boundary_mask=mask)
    assert pe.shape == (1, 4, 2)
    assert pe[0, 2].tolist() == [1.0, 1.0] and pe[0, 3].tolist() == [2.0, 2.0]
    assert pe[0, 0].tolist() == [0.0, 0.0] and pe[0, 1].tolist() == [0.0, 0.0]
    assert swap.swapped_in == 2 and swap.patches_in == 4
    assert swap.pending == [ord(" "), ord("x")]


def test_decode_swaps_output_patches_only_in_scope():
    table = {b"678": torch.tensor([3.0, 3.0])}
    for scope, expect in (("out", 1), ("io", 1), ("in", 0)):
        enc = FakeEncoder()
        swap = _Swap(enc, OFF, table, scope)
        swap(enc.forward, ids(b"Answer:"[:-1]), true_boundary_mask=torch.tensor([[True] + [False] * 5 + [True]]))
        swap.pending = []  # the patch "Answer" ended in the prefill
        steps = [(b":", True), (b" ", True), (b"6", False), (b"7", False), (b"8", True)]
        for byte, end in steps:
            _, pe, _, _ = swap(enc.forward, ids(byte, bos=False), boundary_state=end)
        assert swap.swapped_out == expect and swap.patches_out == 3
        assert pe[0, 0].tolist() == ([3.0, 3.0] if expect else [0.0, 0.0])


def test_no_cache_passes_through():
    enc = FakeEncoder()
    enc.has_cache = False
    swap = _Swap(enc, OFF, {b"1": torch.ones(2)}, "io")
    _, pe, _, _ = swap(enc.forward, ids(b"1"), true_boundary_mask=torch.tensor([[True, True]]))
    assert pe.abs().sum() == 0 and swap.patches_in == 0

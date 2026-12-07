import subprocess
import sys

import torch

from bytebench.hat import causal_mask, flash_attention_forward, flash_attn_varlen_func

torch.manual_seed(0)


def naive(q, k, v, allowed):
    """q (Lq, d), k and v (Lk, d), allowed (Lq, Lk): one head, float64."""
    s = (q.double() @ k.double().T) / q.shape[-1] ** 0.5
    s = s.masked_fill(~allowed, float("-inf"))
    return torch.softmax(s, -1) @ v.double()


def test_causal_equal_lengths_matches_sdpa():
    q, k, v = (torch.randn(2, 9, 4, 16) for _ in range(3))  # (b, L, h, d)
    out = flash_attention_forward(q, k, v, None, 9, is_causal=True)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True).transpose(1, 2)
    assert torch.allclose(out, ref, atol=1e-5)


def test_causal_with_cache_is_bottom_right():
    q = torch.randn(1, 3, 2, 8)
    k, v = torch.randn(1, 7, 2, 8), torch.randn(1, 7, 2, 8)
    out = flash_attention_forward(q, k, v, None, 3, is_causal=True)
    for h in range(2):
        for i in range(3):  # query i sees keys 0 .. i + 4
            allowed = torch.zeros(1, 7, dtype=torch.bool)
            allowed[0, : i + 5] = True
            ref = naive(q[0, i : i + 1, h], k[0, :, h], v[0, :, h], allowed)
            assert torch.allclose(out[0, i, h].double(), ref[0], atol=1e-5)
    # one query with a cache sees every key
    one = flash_attention_forward(q[:, :1], k, v, None, 1, is_causal=True)
    full = naive(q[0, :1, 0], k[0, :, 0], v[0, :, 0], torch.ones(1, 7, dtype=torch.bool))
    assert torch.allclose(one[0, 0, 0].double(), full[0], atol=1e-5)
    assert causal_mask(2, 2, "cpu").tolist() == [[True, False], [True, True]]


def test_grouped_query_heads():
    q = torch.randn(1, 5, 4, 8)
    k, v = torch.randn(1, 5, 2, 8), torch.randn(1, 5, 2, 8)
    out = flash_attention_forward(q, k, v, None, 5, is_causal=True)
    ref = flash_attention_forward(q, k.repeat_interleave(2, dim=2), v.repeat_interleave(2, dim=2), None, 5, True)
    assert torch.allclose(out, ref, atol=1e-6)


def test_packed_position_ids_stay_in_their_sequence():
    q, k, v = (torch.randn(1, 5, 2, 8) for _ in range(3))
    pos = torch.tensor([[0, 1, 2, 0, 1]])
    out = flash_attention_forward(q, k, v, None, 5, is_causal=True, position_ids=pos)
    a = flash_attention_forward(q[:, :3], k[:, :3], v[:, :3], None, 3, True)
    b = flash_attention_forward(q[:, 3:], k[:, 3:], v[:, 3:], None, 2, True)
    assert torch.allclose(out, torch.cat([a, b], dim=1), atol=1e-6)
    # increasing positions that do not start at 0 (decoding with a cache) are not packed
    cont = flash_attention_forward(q, k, v, None, 5, True, position_ids=torch.arange(7, 12)[None])
    assert torch.allclose(cont, flash_attention_forward(q, k, v, None, 5, True), atol=1e-6)


def test_varlen_cross_attention_words_to_bytes():
    # 3 words with 2, 4 and 1 bytes; each word query attends to its own bytes, no causal mask
    q = torch.randn(3, 2, 8)
    k, v = torch.randn(7, 2, 8), torch.randn(7, 2, 8)
    cu_q = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    cu_k = torch.tensor([0, 2, 6, 7], dtype=torch.int32)
    out = flash_attn_varlen_func(q, k, v, cu_q, cu_k, 1, 4, causal=False)
    for w, (s, e) in enumerate([(0, 2), (2, 6), (6, 7)]):
        for h in range(2):
            ref = naive(q[w : w + 1, h], k[s:e, h], v[s:e, h], torch.ones(1, e - s, dtype=torch.bool))
            assert torch.allclose(out[w, h].double(), ref[0], atol=1e-5)


def test_varlen_bytes_to_one_word_vector():
    # decoder side: each byte attends to the single backbone vector of its word, so it gets that value exactly
    q = torch.randn(7, 2, 8)
    k, v = torch.randn(3, 2, 8), torch.randn(3, 2, 8)
    cu_q = torch.tensor([0, 2, 6, 7], dtype=torch.int32)
    cu_k = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    out = flash_attn_varlen_func(q, k, v, cu_q, cu_k, 4, 1, causal=False)
    word = torch.tensor([0, 0, 1, 1, 1, 1, 2])
    assert torch.allclose(out, v[word], atol=1e-6)


def test_sliding_window_only_above_the_key_length():
    q, k, v = (torch.randn(1, 10, 2, 8) for _ in range(3))
    # key length 10 <= window 12: no window
    assert torch.allclose(flash_attention_forward(q, k, v, None, 10, True, sliding_window=12),
                          flash_attention_forward(q, k, v, None, 10, True), atol=1e-6)
    # window 4: query i sees keys i-3 .. i
    out = flash_attention_forward(q, k, v, None, 10, True, sliding_window=4)
    for i in range(10):
        allowed = torch.zeros(1, 10, dtype=torch.bool)
        allowed[0, max(0, i - 3): i + 1] = True
        ref = naive(q[0, i : i + 1, 0], k[0, :, 0], v[0, :, 0], allowed)
        assert torch.allclose(out[0, i, 0].double(), ref[0], atol=1e-5)
    # with a cache: 2 queries, 10 keys, window 4: the last query sees keys 6 .. 9
    out = flash_attention_forward(q[:, 8:], k, v, None, 2, True, sliding_window=4)
    allowed = torch.zeros(1, 10, dtype=torch.bool)
    allowed[0, 6:] = True
    assert torch.allclose(out[0, 1, 0].double(), naive(q[0, 9:10, 0], k[0, :, 0], v[0, :, 0], allowed)[0], atol=1e-5)


def test_dtype_is_kept():
    q, k, v = (torch.randn(1, 4, 2, 8, dtype=torch.bfloat16) for _ in range(3))
    assert flash_attention_forward(q, k, v, None, 4, True).dtype == torch.bfloat16


def test_install_redirects_imports():
    code = (
        "from bytebench.hat import install, flash_attention_forward, flash_attn_varlen_func\n"
        "install()\n"
        "import transformers.modeling_flash_attention_utils as m\n"
        "from flash_attn.flash_attn_interface import flash_attn_varlen_func as f\n"
        "from transformers.modeling_flash_attention_utils import _flash_attention_forward as g\n"
        "assert f is flash_attn_varlen_func and g is flash_attention_forward\n"
        "from transformers.utils import is_flash_attn_2_available\n"
        "assert not is_flash_attn_2_available()\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

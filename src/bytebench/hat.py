"""Run Aleph Alpha's TFree-HAT models without FlashAttention (for GPUs older than Ampere, e.g. the Kaggle T4).

The released Hugging Face code of TFree-HAT calls FlashAttention-2 in two places:

- ``flash_attn.flash_attn_interface.flash_attn_varlen_func`` in its cross-attention between bytes and words
  (each word attends to its own bytes, or each byte to its own word; no causal mask);
- ``transformers.modeling_flash_attention_utils._flash_attention_forward`` in every self-attention layer of its byte
  encoder, word backbone and byte decoder (causal).

``install()`` replaces both by exact attention in PyTorch, computed in float32 and cast back to the input dtype
(FlashAttention also accumulates in float32). The model code itself is not changed. The replacements follow the
semantics of FlashAttention >= 2.1 as ``transformers`` 4.57 calls it:

- causal masks are aligned to the bottom right: with a cache, query i of q attends to keys j <= i + (k - q);
- ``position_ids`` that restart at 0 within one row mark packed sequences: attention stays inside each sequence;
- grouped-query attention: each group of query heads uses one key/value head;
- sliding windows (TFree-HAT's byte encoder and decoder: 768 bytes): only if the key length is above the window W,
  each query attends to keys at most W - 1 positions away (``window_size = (W - 1, W - 1)``), inside its sequence.

Dropout, soft-capping and padding masks are not supported (TFree-HAT inference uses none).
"""

from __future__ import annotations

import importlib.machinery
import sys
import types

import torch


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, allowed: torch.Tensor | None,
            scale: float | None) -> torch.Tensor:
    """q: (h, Lq, d), k and v: (hk, Lk, d); allowed: (Lq, Lk) bool or None. Returns (h, Lq, d) in q's dtype."""
    h, hk = q.shape[0], k.shape[0]
    if h % hk:
        raise ValueError(f"{h} query heads for {hk} key/value heads")
    if hk != h:
        k = k.repeat_interleave(h // hk, dim=0)
        v = v.repeat_interleave(h // hk, dim=0)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
    if allowed is not None:
        scores = scores.masked_fill(~allowed, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    if allowed is not None:  # a query with no allowed key gives 0 (FlashAttention's output for an empty row)
        weights = torch.nan_to_num(weights, nan=0.0)
    return torch.matmul(weights, v.float()).to(q.dtype)


def causal_mask(q_len: int, k_len: int, device) -> torch.Tensor:
    """Bottom-right aligned causal mask (FlashAttention >= 2.1): query i attends to keys j <= i + k_len - q_len."""
    i = torch.arange(q_len, device=device)[:, None]
    j = torch.arange(k_len, device=device)[None, :]
    return j <= i + (k_len - q_len)


def window_mask(q_len: int, k_len: int, window: int, device) -> torch.Tensor:
    """Keys at most ``window - 1`` positions from the bottom-right aligned query position (both sides)."""
    i = torch.arange(q_len, device=device)[:, None] + (k_len - q_len)
    j = torch.arange(k_len, device=device)[None, :]
    return (j - i).abs() <= window - 1


def segment_mask(cu_q: torch.Tensor, cu_k: torch.Tensor, causal: bool, window: int | None = None) -> torch.Tensor:
    """(total_q, total_k) mask that keeps query segment s with key segment s (cumulative lengths ``cu_q``, ``cu_k``);
    ``causal`` and ``window`` apply inside each segment, aligned to its bottom right."""
    cu_q, cu_k = cu_q.long(), cu_k.long()
    total_q, total_k = int(cu_q[-1]), int(cu_k[-1])
    seg_q = torch.bucketize(torch.arange(total_q, device=cu_q.device), cu_q[1:], right=True)
    seg_k = torch.bucketize(torch.arange(total_k, device=cu_k.device), cu_k[1:], right=True)
    allowed = seg_q[:, None] == seg_k[None, :]
    if causal or window is not None:  # bottom-right inside each segment
        pos_q = torch.arange(total_q, device=cu_q.device) - cu_q[seg_q]
        pos_k = torch.arange(total_k, device=cu_k.device) - cu_k[seg_k]
        len_q = (cu_q[1:] - cu_q[:-1])[seg_q]  # per query: the lengths of its own segment
        len_k = (cu_k[1:] - cu_k[:-1])[seg_q]
        aligned = (pos_q + len_k - len_q)[:, None]
        if causal:
            allowed &= pos_k[None, :] <= aligned
        if window is not None:
            allowed &= (pos_k[None, :] - aligned).abs() <= window - 1
    return allowed


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None,
                           dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
    """Replacement of ``flash_attn_varlen_func``: q (total_q, h, d), k and v (total_k, hk, d) -> (total_q, h, d)."""
    if dropout_p:
        raise ValueError("dropout is not supported")
    if kwargs.get("window_size", (-1, -1)) != (-1, -1) or kwargs.get("softcap", 0.0):
        raise ValueError("sliding windows and soft-capping are not supported")
    allowed = segment_mask(cu_seqlens_q, cu_seqlens_k, causal)
    out = _attend(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), allowed, softmax_scale)
    return out.transpose(0, 1)


def _packed(position_ids: torch.Tensor | None, batch_size: int) -> bool:
    """As ``transformers.modeling_flash_attention_utils._is_packed_sequence`` (4.57)."""
    if position_ids is None or batch_size != 1:
        return False
    expected = torch.arange(position_ids.shape[1], device=position_ids.device) + position_ids.min()
    return bool((expected - position_ids).abs().sum())


def flash_attention_forward(query_states, key_states, value_states, attention_mask, query_length, is_causal,
                            dropout=0.0, position_ids=None, softmax_scale=None, sliding_window=None,
                            use_top_left_mask=False, softcap=None, **kwargs):
    """Replacement of ``_flash_attention_forward``: q (b, Lq, h, d), k and v (b, Lk, hk, d) -> (b, Lq, h, d).

    ``use_top_left_mask`` is ignored: the reference is FlashAttention >= 2.1 (bottom-right masks). Without the
    flash_attn package, ``transformers`` reports an older version and passes True.
    """
    if dropout or softcap:
        raise ValueError("dropout and soft-capping are not supported")
    if attention_mask is not None and not bool(attention_mask.all()):
        raise ValueError("padding masks are not supported")
    b, q_len, k_len = query_states.shape[0], query_states.shape[1], key_states.shape[1]
    q, k, v = (x.transpose(1, 2) for x in (query_states, key_states, value_states))  # (b, h, L, d)
    window = sliding_window if sliding_window is not None and k_len > sliding_window else None
    if _packed(position_ids, b):
        if q_len != k_len:
            raise ValueError("packed sequences with a cache are not supported")
        pos = position_ids.view(-1)
        starts = (pos == 0).nonzero().view(-1).to(torch.int32)
        cu = torch.cat([starts, torch.tensor([q_len], dtype=torch.int32, device=pos.device)])
        allowed = segment_mask(cu, cu, is_causal, window)
    else:
        allowed = causal_mask(q_len, k_len, query_states.device) if is_causal else None
        if window is not None:
            near = window_mask(q_len, k_len, window, query_states.device)
            allowed = near if allowed is None else allowed & near
    out = torch.stack([_attend(q[i], k[i], v[i], allowed, softmax_scale) for i in range(b)])
    return out.transpose(1, 2)


_installed = False


def install() -> None:
    """Make TFree-HAT's code use the replacements. Call it before the model code is imported (from_pretrained);
    ``patch_loaded`` also patches a module that was imported before."""
    global _installed
    import transformers.modeling_flash_attention_utils as fa_utils

    fa_utils._flash_attention_forward = flash_attention_forward
    try:
        import flash_attn  # noqa: F401  (a real installation stays unused: the model code gets the replacements)
        import flash_attn.flash_attn_interface as interface
        interface.flash_attn_varlen_func = flash_attn_varlen_func
    except ImportError:
        package = types.ModuleType("flash_attn")
        package.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None, is_package=True)
        package.__path__ = []
        interface = types.ModuleType("flash_attn.flash_attn_interface")
        interface.__spec__ = importlib.machinery.ModuleSpec("flash_attn.flash_attn_interface", None)
        interface.flash_attn_varlen_func = flash_attn_varlen_func
        package.flash_attn_interface = interface
        sys.modules.setdefault("flash_attn", package)
        sys.modules.setdefault("flash_attn.flash_attn_interface", interface)
    _installed = True


def patch_loaded(model) -> int:
    """Point the already imported model modules at the replacements. Returns the number of names changed."""
    changed = 0
    for module in {type(m).__module__ for m in model.modules()}:
        mod = sys.modules.get(module)
        for name, fn in (("_flash_attention_forward", flash_attention_forward),
                         ("flash_attn_varlen_func", flash_attn_varlen_func)):
            if mod is not None and hasattr(mod, name) and getattr(mod, name) is not fn:
                setattr(mod, name, fn)
                changed += 1
    return changed

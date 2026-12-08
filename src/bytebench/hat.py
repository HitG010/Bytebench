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

``load_hat`` loads a TFree-HAT model (configs/models.yaml, kind "hat") in bfloat16, the released dtype, with these
replacements, split over two GPUs if needed; ``HATModel`` gives it the interface of ``bytebench.models.LoadedModel``
for the runner. TFree-HAT reads UTF-8 bytes and groups them into words with hat-splitter: the backbone reads one
vector per word of at most 100 bytes, so a digit string without spaces or hyphens is one word.
"""

from __future__ import annotations

import importlib.machinery
import sys
import time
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


# --- loading and generation -------------------------------------------------------------------------------------

CARD_PROMPT = "When was Rome founded?"  # the inference example of the model cards (with the Llama template)


def hat_device_map(model: torch.nn.Module, n_gpus: int) -> dict[str, int]:
    """Device map that divides the backbone layers over ``n_gpus`` GPUs (contiguous blocks, about the same number of
    parameters on each GPU). The byte encoder, the byte decoder, the connectors and the head stay on GPU 0: HAT's code
    creates some of their parameters on "cuda" (GPU 0), and its generate() calls them directly. accelerate's hooks
    move the activations between the GPUs at each backbone layer."""
    from .models import balance_layers

    size = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    layers = model.backbone.layers
    sizes = [size(layer) for layer in layers]
    gpus = balance_layers(size(model) - sum(sizes), sizes, n_gpus)
    device_map = {name: 0 for name, _ in model.named_children() if name != "backbone"}
    device_map |= {f"backbone.{name}": 0 for name, _ in model.backbone.named_children() if name != "layers"}
    device_map |= {f"backbone.layers.{i}": g for i, g in enumerate(gpus)}
    return device_map


def load_hat(spec, device: str = "split", dtype: str = "auto", shard_dir: str | None = None) -> "HATModel":
    """Load a TFree-HAT model in bfloat16 with the replacement attention (``install``).

    ``device``: "split" (all visible GPUs; an 8B model in bfloat16 needs two T4s) or one device such as "cuda:0".
    HAT's code creates some layers on "cuda", so it runs only on CUDA GPUs. ``shard_dir``: load the checkpoint one
    shard at a time through this folder (``bytebench.models.load_streamed``).
    """
    from transformers import AutoModelForCausalLM

    from .models import _empty_model, load_streamed

    if dtype not in ("auto", "bfloat16"):
        raise ValueError("TFree-HAT runs in bfloat16 only: its code creates several layers in bfloat16")
    if not torch.cuda.is_available():
        raise RuntimeError("TFree-HAT's code creates layers on 'cuda': it needs a CUDA GPU")
    install()
    split = device == "split"
    n_gpus = torch.cuda.device_count() if split else 1
    if split and n_gpus < 2:
        raise RuntimeError(f"device=split needs 2 or more GPUs, found {n_gpus}")
    if split:
        device_map = hat_device_map(_empty_model(spec, torch.bfloat16), n_gpus)
    else:
        device_map = {"": device}
    if shard_dir is not None:
        model = load_streamed(spec, torch.bfloat16, device_map, shard_dir)
    else:
        model = AutoModelForCausalLM.from_pretrained(spec.repo, revision=spec.revision, trust_remote_code=True,
                                                     dtype=torch.bfloat16, device_map=device_map)
    patch_loaded(model)
    names = {(type(m).__module__, n) for m in model.modules() for n in ("_flash_attention_forward", "flash_attn_varlen_func")
             if hasattr(sys.modules[type(m).__module__], n)}
    wrong = [f"{mod}.{n}" for mod, n in names
             if getattr(sys.modules[mod], n) not in (flash_attention_forward, flash_attn_varlen_func)]
    if len(names) < 2 or wrong:
        raise RuntimeError(f"the replacement attention is not in place: {len(names)} names found, wrong: {wrong}")
    model.eval()
    lm = HATModel(spec, model, "cuda:0" if split or device == "cuda" else device)
    if split:
        lm.sync_devices = [f"cuda:{i}" for i in range(n_gpus)]
    return lm


class HATModel:
    """The ``bytebench.models.LoadedModel`` interface for a TFree-HAT model: one prompt at a time, through HAT's own
    generate() with its cache, greedy, without the Llama chat template (as the base models of the other sets)."""

    dtype = torch.bfloat16

    def __init__(self, spec, model, device: str):
        self.spec, self.model, self.device = spec, model, device
        self.sync_devices = [device]

    def encode(self, text: str) -> list[int]:
        """The bytes that HAT's encoder reads (vocabulary of 256 bytes, no special tokens)."""
        return list(text.encode("utf-8"))

    def n_units(self, text: str) -> int:
        return len(self.encode(text))

    def words(self, text: str) -> list[str]:
        """HAT's words (the backbone positions) for ``text``, as hat-splitter gives them."""
        return [bytes(w).decode("utf-8", errors="replace") for w in self.model.splitter.encode(text)]

    def _sync(self) -> None:
        from .models import _sync

        for device in self.sync_devices:
            _sync(device)

    def _inputs(self, prompt: str, template: bool = False):
        return self.model._prepare_input(prompt, add_llama_template=template, device=torch.device(self.device))

    @torch.no_grad()
    def generate(self, prompts: list[str], max_new_bytes: int, stop: str = "\n", **kwargs):
        """Greedy generation until ``stop`` or ``max_new_bytes`` (HAT counts bytes). HAT's generate() checks the stop
        string after each word and cuts the text before it."""
        from .models import BatchOutput

        if kwargs:
            raise ValueError(f"not supported for TFree-HAT: {sorted(kwargs)}")
        if len(prompts) != 1:
            raise ValueError("TFree-HAT runs one prompt at a time (batch size 1)")
        input_ids, cum = self._inputs(prompts[0])
        self._sync()
        t0 = time.perf_counter()
        out = self.model.generate(input_ids, max_new_bytes, cum, use_cache=True, stop_sequences=[stop])
        self._sync()
        return BatchOutput([out.completion_text], time.perf_counter() - t0)

    @torch.no_grad()
    def cache_check(self, prompt: str, max_new_bytes: int, stop: str | None = "\n", template: bool = False) -> dict:
        """Generate ``prompt`` with HAT's cached and uncached paths. The uncached path runs the whole sequence again
        for each byte; equal outputs show that the attention masks with a cache are right in the real model."""
        input_ids, cum = self._inputs(prompt, template)
        stops = [stop] if stop else None
        a = self.model.generate(input_ids, max_new_bytes, cum, use_cache=True, stop_sequences=stops)
        b = self.model.generate(input_ids, max_new_bytes, cum, use_cache=False, stop_sequences=stops)
        la, lb = a.completion_logits.float(), b.completion_logits.float()
        n = min(len(la), len(lb))
        return {"cached": a.completion_text, "uncached": b.completion_text,
                "same": a.completion_text == b.completion_text,
                "max_logit_diff": float((la[:n] - lb[:n].to(la.device)).abs().max()) if n else None,
                "prompt_bytes": int(input_ids.shape[1]), "prompt_words": int(cum.shape[0] - 1)}

    def score_gold(self, prompt: str, continuation: str) -> dict:
        raise NotImplementedError("gold scoring is not implemented for TFree-HAT: use --no-score-gold")

    def unload(self) -> None:
        import gc

        del self.model
        gc.collect()
        torch.cuda.empty_cache()

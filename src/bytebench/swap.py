"""Patch-vector swap: give a byteified model's Transformer the parent's token embeddings for some patches.

In Bolmo, the local encoder turns each patch into one vector (``local_encoder.out_projection``), and the global
Transformer reads these vectors as its parent read token embeddings. In a Stage-1 model the Transformer is the
parent's, frozen. ``swap_patches`` replaces the vector of each selected patch by the parent's input embedding of the
token with the same bytes. The patch boundaries stay the model's own, so the model gets no other change.

Scopes: ``in`` swaps patches that end in the prompt (the prefill), ``out`` patches that end during generation,
``io`` both. ``select`` decides which patches: by default, patches of 1 to 3 ASCII digits that are one parent token.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable

import torch

SCOPES = ("in", "out", "io")
SWAP_CONDITIONS = {"own": None, "swap_in": "in", "swap_out": "out", "swap_io": "io"}  # condition -> scope
N_DIGIT_PIECES = 1110  # digit strings of 1, 2 and 3 digits


def digit_patch(piece: bytes) -> bool:
    return 1 <= len(piece) <= 3 and piece.isdigit()


def parent_table(tokenizer, embeddings: torch.Tensor, select: Callable[[bytes], bool] = digit_patch,
                 pieces: list[bytes] | None = None) -> dict[bytes, torch.Tensor]:
    """Parent input embedding for each selected byte string that is one token of a byte-level BPE tokenizer.

    ``pieces`` defaults to all digit strings of 1 to 3 digits.
    """
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

    b2u = bytes_to_unicode()
    vocab = tokenizer.get_vocab()
    if pieces is None:
        pieces = [str(i).zfill(n).encode() for n in (1, 2, 3) for i in range(10 ** n)]
    table = {}
    for piece in pieces:
        token = "".join(b2u[b] for b in piece)
        if select(piece) and token in vocab:
            table[piece] = embeddings[vocab[token]].detach()
    return table


def load_parent_embeddings(repo: str, revision: str) -> torch.Tensor:
    """The input embedding matrix (``model.embed_tokens.weight``) of a pinned checkpoint, read from its safetensors
    file only (the rest of the model is not loaded). A gated repository needs a Hugging Face token (HF_TOKEN)."""
    import json

    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    name = "model.embed_tokens.weight"
    try:
        index = hf_hub_download(repo, "model.safetensors.index.json", revision=revision)
        filename = json.load(open(index))["weight_map"][name]
    except Exception as e:  # a checkpoint in one file has no index
        if "404" not in str(e) and "EntryNotFound" not in type(e).__name__:
            raise
        filename = "model.safetensors"
    path = hf_hub_download(repo, filename, revision=revision)
    with safe_open(path, framework="pt") as f:
        return f.get_tensor(name)


class _Swap:
    def __init__(self, encoder, offset: int, table: dict[bytes, torch.Tensor], scope: str):
        if scope not in SCOPES:
            raise ValueError(f"unknown scope {scope!r}")
        self.enc, self.off, self.table, self.scope = encoder, offset, table, scope
        self.pending: list[int | None] = []  # bytes after the last patch end (None: a special id)
        self.swapped_in = self.swapped_out = 0
        self.patches_in = self.patches_out = 0

    def _byte(self, token_id: int) -> int | None:
        b = token_id - self.off
        return b if 0 <= b < 256 else None

    def _vector(self, piece: list[int | None], like: torch.Tensor) -> torch.Tensor | None:
        if any(b is None for b in piece):
            return None
        vec = self.table.get(bytes(piece))
        return None if vec is None else vec.to(device=like.device, dtype=like.dtype)

    def __call__(self, orig, input_ids, true_boundary_mask=None, boundary_state=None, pad_state=None,
                 expanded_input_ids=None, sequence_start_indices=None):
        prefill = self.enc.has_cache and self.enc.cache_seqlens == 0
        decode = self.enc.has_cache and not prefill
        h, pe, blp, bm = orig(input_ids, true_boundary_mask=true_boundary_mask, boundary_state=boundary_state,
                              pad_state=pad_state, expanded_input_ids=expanded_input_ids,
                              sequence_start_indices=sequence_start_indices)
        if prefill:
            if input_ids.shape[0] != 1:
                raise ValueError("the patch swap needs batch size 1")
            ids, mask = input_ids[0].tolist(), bm[0].tolist()
            pe = pe.clone()
            k, piece = 0, []
            for token_id, end in zip(ids, mask):
                piece.append(self._byte(token_id))
                if end:
                    self.patches_in += 1
                    vec = self._vector(piece, pe) if self.scope in ("in", "io") else None
                    if vec is not None:
                        pe[0, k] = vec
                        self.swapped_in += 1
                    k, piece = k + 1, []
            if k != pe.shape[1]:
                raise RuntimeError(f"{k} patch ends and {pe.shape[1]} patch vectors in the prefill")
            self.pending = piece
        elif decode:
            if input_ids.shape != (1, 1):
                raise ValueError("the patch swap expects one byte per decoding step")
            self.pending.append(self._byte(int(input_ids[0, 0])))
            if pe.numel() > 0:  # this byte ends a patch: the Transformer gets a new vector (else shape [0, 1, d])
                self.patches_out += 1
                vec = self._vector(self.pending, pe) if self.scope in ("out", "io") else None
                if vec is not None:
                    pe = pe.clone()
                    pe[0, 0] = vec
                    self.swapped_out += 1
                self.pending = []
        return h, pe, blp, bm


@contextmanager
def swap_patches(lm, table: dict[bytes, torch.Tensor], scope: str):
    """During the block, ``lm.generate`` gives the Transformer the parent's embeddings for the selected patches.

    Yields the swap object, whose counters (``swapped_in``, ``swapped_out``, ``patches_in``, ``patches_out``) hold
    the totals of the block.
    """
    if not lm.is_byte:
        raise ValueError("the patch swap needs a byte model")
    enc = lm.model.model.local_encoder
    swap = _Swap(enc, lm.tokenizer.offset, table, scope)
    orig = enc.forward

    def forward(*args, **kwargs):
        return swap(orig, *args, **kwargs)

    enc.forward = forward  # instance attribute hides the method
    try:
        yield swap
    finally:
        del enc.forward

"""bytebench.hat loading helpers and the HATModel interface, with stand-in models (no TFree-HAT code or weights)."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from bytebench.hat import HATModel, hat_device_map
from bytebench.models import _device_of
from bytebench.runner import run_model
from bytebench.schema import Example
from bytebench.specs import ModelSpec


class _Backbone(nn.Module):
    def __init__(self, n_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(64, 64) for _ in range(n_layers)])
        self.rotary_emb = nn.Module()  # no parameters, as LlamaRotaryEmbedding (one buffer)
        self.rotary_emb.register_buffer("inv_freq", torch.ones(4), persistent=False)


class _FakeHAT(nn.Module):
    """The module names of HATForCausalLM that hat_device_map reads."""

    def __init__(self, n_layers: int = 8):
        super().__init__()
        self.encoder = nn.Linear(16, 16)
        self.encoder_connector = nn.Linear(16, 64)
        self.backbone = _Backbone(n_layers)
        self.decoder_connector = nn.Module()
        self.decoder = nn.Linear(16, 16)
        self.layer_norm = nn.LayerNorm(16)
        self.lm_head = nn.Linear(16, 256)


def test_device_map_places_everything_and_splits_only_the_backbone():
    model = _FakeHAT(8)
    dm = hat_device_map(model, 2)
    names = [n for n, _ in model.named_parameters()] + [n for n, _ in model.named_buffers()]
    devices = {n: _device_of(n, dm) for n in names}
    assert set(devices.values()) == {0, 1}
    assert all(d == 0 for n, d in devices.items() if not n.startswith("backbone.layers."))
    layer_gpus = [dm[f"backbone.layers.{i}"] for i in range(8)]
    assert layer_gpus == sorted(layer_gpus)  # contiguous blocks
    assert 3 <= layer_gpus.count(1) <= 5  # about half of the layers (GPU 0 also holds the small modules)


class _StubHAT:
    """HATForCausalLM's _prepare_input and generate(): echoes a fixed completion and records the calls."""

    def __init__(self, completion: str):
        self.completion, self.calls = completion, []
        self.splitter = SimpleNamespace(encode=lambda text: [list(w.encode()) for w in text.split(" ") if w])

    def _prepare_input(self, text, add_llama_template=True, device=None):
        ids = torch.tensor([list(text.encode())], dtype=torch.int32)
        return ids, torch.tensor([0, ids.shape[1]], dtype=torch.int32)

    def generate(self, input_ids, max_new_tokens, cum, use_cache=True, stop_sequences=None, **kw):
        self.calls.append({"max_new_tokens": max_new_tokens, "use_cache": use_cache, "stop": stop_sequences})
        text = self.completion.split(stop_sequences[0])[0] if stop_sequences else self.completion
        return SimpleNamespace(completion_text=text[:max_new_tokens], completion_logits=torch.zeros(len(text), 256))


def _lm(completion: str) -> HATModel:
    return HATModel(ModelSpec("hat8b", "final", "stub/hat", "hat", "0" * 40), _StubHAT(completion), "cpu")


def test_generate_uses_the_cache_the_stop_string_and_the_byte_budget():
    lm = _lm(" 4932\nText:")
    out = lm.generate(["Text: code 4932\nAnswer:"], max_new_bytes=12, stop="\n")
    assert out.texts == [" 4932"]
    assert lm.model.calls == [{"max_new_tokens": 12, "use_cache": True, "stop": ["\n"]}]
    with pytest.raises(ValueError):
        lm.generate(["a", "b"], 5)
    with pytest.raises(ValueError):
        lm.generate(["a"], 5, prefill_ends=[None])
    with pytest.raises(NotImplementedError):
        lm.score_gold("a", " b")


def test_units_are_bytes_and_words_come_from_the_splitter():
    lm = _lm("")
    assert lm.n_units("abé") == 4
    assert lm.words("Card 4040-2323") == ["Card", "4040-2323"]


def test_cache_check_compares_both_paths():
    row = _lm(" 12\n").cache_check("Answer:", 8)
    assert row["same"] and row["cached"] == " 12" and row["max_logit_diff"] == 0.0
    assert row["prompt_bytes"] == len("Answer:") and row["prompt_words"] == 1


def test_runner_records_a_hat_model(tmp_path):
    ex = Example(id="tp-1", task="tp_strings", slot="code", left="Code ", span="482910", right=" here.",
                 canonical="482910", meta={"format": "digits", "shot_group": "digits"})
    out = tmp_path / "hat.jsonl"
    assert run_model(_lm(" 482910\n"), [ex], shot_pool=[ex], out_path=out, n_shots=0) == 1
    row = json.loads(out.read_text())
    assert (row["kind"], row["dtype"], row["n_gpus"], row["pred"], row["em_strict"]) == ("hat", "bfloat16", 1, "482910", 1.0)
    assert row["prompt_units"] == row["prompt_bytes"]

"""
Sampled MTP drafting (EXL3_DRAFT_SAMPLE) for the Qwen4Exp MTP head.

With the flag on and a non-greedy sampler, the generator offers the MTP head a request
temperature (and a per-step seed from the job RNG); the head then draws each draft token from
softmax(lm_head logits / T) restricted to the top-32 candidates, renormalized, and exports
exactly those candidate ids/probabilities through params so Leviathan verification can spend
them as q. With the flag off, or for a greedy sampler, the head stays on the byte-identical
lm_head_argmax path and exports nothing.

These tests pin:
- the sampled token's distribution matches the exported q (top-k renormalized softmax);
- flag-off / no-temperature sample_from_state is the unchanged argmax call;
- greedy samplers (and the flag off) never get a draft-sampling setup from the generator.
"""

import random
from types import SimpleNamespace

import pytest
import torch

import exllamav3.generator.generator as generator_mod
from exllamav3.architecture.qwen4_exp_mtp import (
    DRAFT_SAMPLE_TOP_K,
    Qwen4ExpMTPModel,
    sample_draft_from_logits,
)
from exllamav3.generator.generator import _mtp_draft_sample_setup
from exllamav3.generator.sampler.presets import ArgmaxSampler, CategoricalSampler, ComboSampler

pytestmark = pytest.mark.nogpu


def test_sampled_token_distribution_matches_exported_q():
    torch.manual_seed(7)
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0]])
    vocab_expected = torch.softmax(logits[0] / 0.7, dim = -1)
    top_vals, top_ids = torch.topk(logits[0] / 0.7, min(DRAFT_SAMPLE_TOP_K, logits.shape[-1]))
    # top_k (32) exceeds this toy vocab (8): q is the full tempered softmax, sorted by logit
    reference = torch.exp(top_vals - top_vals.max())
    reference = reference / reference.sum()

    counts = torch.zeros(logits.shape[-1])
    generator = torch.Generator().manual_seed(1234)
    draws = 20000
    for _ in range(draws):
        tokens, cand_ids, cand_probs = sample_draft_from_logits(logits, 0.7, generator = generator)
        assert cand_ids.shape == (1, logits.shape[-1])
        assert cand_probs.shape == (1, logits.shape[-1])
        torch.testing.assert_close(cand_probs[0].sum(), torch.tensor(1.0), atol = 1e-6, rtol = 0)
        torch.testing.assert_close(cand_probs[0], reference, atol = 1e-6, rtol = 1e-5)
        assert int(tokens[0]) in cand_ids[0].tolist()
        counts[int(tokens[0])] += 1
    empirical = counts / draws
    expected_by_token = torch.zeros_like(vocab_expected).scatter(-1, top_ids, reference)
    assert torch.allclose(empirical, expected_by_token, atol = 0.015), (empirical, expected_by_token)


class _StubLMHead:
    def __init__(self, logits):
        self.logits = logits

    def prepare_for_device(self, state, params):
        return state

    def forward(self, state, params):
        return self.logits


class _StubTarget:
    def __init__(self, logits):
        self.loaded_tp = False
        self.logit_layer_idx = 1
        self.config = SimpleNamespace(vocab_size = logits.shape[-1], unpadded_vocab_size = logits.shape[-1])
        self.modules = [object(), _StubLMHead(logits)]
        self.argmax_calls = 0

    def lm_head_argmax(self, state, params):
        self.argmax_calls += 1
        return torch.argmax(self.modules[self.logit_layer_idx].logits, dim = -1)


def _stub_mtp_model(target):
    model = Qwen4ExpMTPModel.__new__(Qwen4ExpMTPModel)
    mixer = SimpleNamespace(
        device = torch.device("cpu"), hc_mult = 2, hidden_size = 4,
        forward = lambda stack, params: torch.zeros(stack.shape[0], stack.shape[1], 4),
    )
    model.stack_out = SimpleNamespace(mixer = mixer)
    model.attached_model = lambda: target
    return model


def test_flag_off_sample_from_state_is_argmax_without_candidates():
    logits = torch.tensor([[[0.0, 5.0, 1.0, 2.0]]])  # [bsz=1, seq=1, V=4]
    target = _StubTarget(logits)
    model = _stub_mtp_model(target)
    params = {}
    state = torch.zeros(1, 1, 8)  # flattened pre-mixer stack: hc_mult * hidden_size
    tokens = model.sample_from_state(state, params)
    assert target.argmax_calls == 1
    assert torch.equal(tokens, torch.tensor([[1]]))
    assert "draft_candidate_ids" not in params
    assert "draft_candidate_probs" not in params


def test_sampled_sample_from_state_exports_topk_candidates():
    torch.manual_seed(3)
    logits = torch.randn(1, 1, 64)
    target = _StubTarget(logits)
    model = _stub_mtp_model(target)
    params = {"draft_sample_temperature": 1.0, "draft_sample_seed": 99}
    state = torch.zeros(1, 1, 8)
    tokens = model.sample_from_state(state.clone(), params)
    assert target.argmax_calls == 0
    assert tokens.shape == (1, 1)
    cand_ids = params["draft_candidate_ids"]
    cand_probs = params["draft_candidate_probs"]
    assert cand_ids.shape == (1, DRAFT_SAMPLE_TOP_K)
    assert cand_probs.shape == (1, DRAFT_SAMPLE_TOP_K)
    torch.testing.assert_close(cand_probs.sum(dim = -1), torch.tensor([1.0]), atol = 1e-6, rtol = 0)
    # Exported q is the renormalized top-32 softmax of the lm_head logits, descending
    expected_probs = torch.softmax(torch.topk(logits[0, 0], DRAFT_SAMPLE_TOP_K).values, dim = -1)
    torch.testing.assert_close(cand_probs[0], expected_probs, atol = 1e-6, rtol = 1e-5)
    assert int(tokens[0, 0]) in cand_ids[0].tolist()
    q_of_token = float(cand_probs[0, cand_ids[0] == int(tokens[0, 0])])
    assert q_of_token > 0.0
    # Same seed reproduces the same draw (the generator seeds from the job RNG per step)
    params2 = {"draft_sample_temperature": 1.0, "draft_sample_seed": 99}
    assert int(model.sample_from_state(state.clone(), params2)[0, 0]) == int(tokens[0, 0])


def _stub_job(sampler):
    return SimpleNamespace(
        sampler = sampler,
        sequences = [object()],
        rng = random.Random(0),
        is_prefill_done = lambda: True,
    )


def test_draft_sample_setup_gates(monkeypatch):
    job = _stub_job(CategoricalSampler(1.0))
    # Flag off (default): no setup even for a non-greedy sampler
    monkeypatch.setattr(generator_mod, "_draft_sample_enable", False)
    assert _mtp_draft_sample_setup([job]) == (None, None)
    # Flag on: greedy samplers stay on the argmax path regardless
    monkeypatch.setattr(generator_mod, "_draft_sample_enable", True)
    assert _mtp_draft_sample_setup([_stub_job(ArgmaxSampler())]) == (None, None)
    assert _mtp_draft_sample_setup([_stub_job(ComboSampler(temperature = 0.0))]) == (None, None)
    # Flag on + non-greedy: request temperature offered (fused inv_temp and plain stacks)
    temp, got_job = _mtp_draft_sample_setup([job])
    assert temp == pytest.approx(1.0) and got_job is job
    temp, _ = _mtp_draft_sample_setup([_stub_job(ComboSampler(temperature = 0.8))])
    assert temp == pytest.approx(0.8)
    temp, _ = _mtp_draft_sample_setup([_stub_job(CategoricalSampler(0.5))])
    assert temp == pytest.approx(0.5)
    # Not a single active job: no setup (one temperature cannot describe the batch)
    assert _mtp_draft_sample_setup([job, _stub_job(CategoricalSampler(1.0))]) == (None, None)
    assert _mtp_draft_sample_setup([]) == (None, None)

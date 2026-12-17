"""
Leviathan rejection sampling for draft verification (generator + sampler/custom.py).

The generator's verify loop stays on the exact-match rule unless the round's drafter exported
candidate probabilities for sampled draft tokens; when it does, a draft token x ~ q is accepted
iff U < min(1, p(x) / q(x)) under the target sampler's effective distribution p, and a rejection
emits a residual draw from norm(max(0, p - q)). These tests pin the three properties that make
that replacement safe:

- distribution equivalence: emitted tokens sampled through leviathan_verify follow p (checked
  against a target-only reference with a chi-square tolerance), at a higher acceptance rate than
  exact-match verification of the same sampled drafts would give;
- greedy parity: temperature-0 samplers never enter the rejection path (no distribution, gate
  closed), so greedy verification remains byte-identical to exact-match;
- sampler distribution: CustomSampler.distribution() reproduces the hand-computed truncated /
  tempered reference distributions for the fused and eager stacks.
"""

import random
from types import SimpleNamespace

import pytest
import torch

import exllamav3.generator.sampler.custom as sampler_custom
from exllamav3.generator.generator import _draft_q_token, _rejection_active
from exllamav3.generator.sampler.custom import (
    CustomSampler,
    SS_MinP,
    SS_Sample,
    SS_Temperature,
    leviathan_verify,
    rejection_accept_probability,
    residual_distribution,
)
from exllamav3.generator.sampler.presets import ArgmaxSampler, CategoricalSampler, ComboSampler

pytestmark = pytest.mark.nogpu

P = [0.50, 0.30, 0.15, 0.05]
Q = [0.20, 0.40, 0.30, 0.10]
DRAWS = 20000


def _draw(rng, probs):
    u = rng.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if u < acc:
            return i
    return len(probs) - 1


def _simulate(p_list, q_list, seed=1234):
    """Draft tokens ~ q_list, verified by leviathan_verify against p_list; returns (counts, accepts)"""
    rng = random.Random(seed)
    p = torch.tensor(p_list, dtype = torch.float)
    q_ids = torch.tensor([i for i, q in enumerate(q_list) if q > 0.0], dtype = torch.long)
    q_probs = torch.tensor([q for q in q_list if q > 0.0], dtype = torch.float)
    counts = [0] * len(p_list)
    accepts = 0
    for _ in range(DRAWS):
        x = _draw(rng, q_list)
        accepted, token, _ = leviathan_verify(p, x, rng.random(), rng.random(), q_ids, q_probs)
        counts[token] += 1
        accepts += accepted
    return counts, accepts


def _chi_square(counts, probs):
    return sum((c - DRAWS * p) ** 2 / (DRAWS * p) for c, p in zip(counts, probs))


def test_leviathan_distribution_equivalence():
    counts, accepts = _simulate(P, Q)
    # Emitted tokens follow the target distribution, not the draft's (df = 3; the bound is
    # generous for a correct sampler and hopeless for a biased one)
    assert _chi_square(counts, P) < 25.0, counts
    # Acceptance matches sum(min(p, q)) and beats exact-match's sum(p * q) by a wide margin
    expected = sum(min(p, q) for p, q in zip(P, Q))
    exact_match = sum(p * q for p, q in zip(P, Q))
    assert abs(accepts / DRAWS - expected) < 0.015
    assert expected > exact_match + 0.05


def test_leviathan_sparse_q_distribution_equivalence():
    # q supported on a subset of the vocabulary (a top-k candidate shortlist); the residual
    # must still deliver target tokens outside the draft support
    q_sparse = [0.50, 0.30, 0.20, 0.0]
    counts, accepts = _simulate(P, q_sparse)
    assert _chi_square(counts, P) < 25.0, counts
    assert counts[3] > 0, "residual never emitted the off-support token"
    expected = sum(min(p, q) for p, q in zip(P, q_sparse))
    assert abs(accepts / DRAWS - expected) < 0.015


def test_leviathan_delta_q_matches_exact_match_acceptance():
    # A deterministic (argmax) proposal is the delta q: its Leviathan acceptance probability
    # p(x) equals the exact-match acceptance probability, which is why the generator can keep
    # exact-match for the current drafters without bias
    p = torch.tensor(P)
    for x in range(len(P)):
        assert rejection_accept_probability(P[x], 1.0) == pytest.approx(P[x])
        accepted, token, _ = leviathan_verify(p, x, u_accept = 0.0, u_residual = 0.0)
        assert (accepted, token) == (True, x)
        # residual of a delta proposal never re-emits the draft token
        for u in (0.0, 0.25, 0.5, 0.75, 0.999999):
            accepted, token, _ = leviathan_verify(p, x, u_accept = 1.0, u_residual = u)
            assert not accepted and token != x


def test_residual_distribution():
    p = torch.tensor(P)
    q_ids = torch.tensor([0, 1, 2, 3])
    q_probs = torch.tensor(Q)
    residual = residual_distribution(p, q_ids, q_probs)
    expected = torch.tensor([max(pp - qq, 0.0) for pp, qq in zip(P, Q)])
    expected /= expected.sum()
    torch.testing.assert_close(residual, expected)
    # p == q leaves an empty residual; the fallback is p itself
    torch.testing.assert_close(residual_distribution(p, q_ids, p.clone()), p)


def test_rejection_accept_probability():
    assert rejection_accept_probability(0.10, 0.40) == pytest.approx(0.25)
    assert rejection_accept_probability(0.50, 0.40) == 1.0
    assert rejection_accept_probability(0.50, 0.0) == 1.0


def _stub_job(sampler, **overrides):
    job = SimpleNamespace(
        sampler = sampler, forced_ids = None, return_probs = False,
        return_top_tokens = 0, return_logits = False, sequences = [object()],
    )
    for k, v in overrides.items():
        setattr(job, k, v)
    return job


_DRAFT_Q = {"ids": torch.tensor([[0, 1]]), "probs": torch.tensor([[0.6, 0.4]])}
_LOGITS = torch.tensor([[2.0, 1.0, 0.0, -1.0], [0.0, 3.0, 1.0, 2.0]])


def test_greedy_samplers_stay_on_exact_match():
    # Temperature-0 stacks are greedy: no distribution, and the generator gate stays closed
    # even when candidate probabilities are present, so greedy verification is unchanged
    for sampler in (ArgmaxSampler(), CategoricalSampler(0.0), ComboSampler(temperature = 0.0)):
        assert sampler.is_greedy
        assert sampler.distribution(_LOGITS.clone()) is None
        assert not _rejection_active(_stub_job(sampler), _DRAFT_Q)


def test_rejection_gate_fallbacks():
    sampler = CategoricalSampler(1.0)
    assert not sampler.is_greedy
    # No candidate probabilities this round (every current drafter): exact-match fallback
    assert not _rejection_active(_stub_job(sampler), None)
    assert _rejection_active(_stub_job(sampler), _DRAFT_Q)
    # Aux outputs describe the pre-drawn target sample; forced tokens override sampling
    assert not _rejection_active(_stub_job(sampler, return_probs = True), _DRAFT_Q)
    assert not _rejection_active(_stub_job(sampler, return_top_tokens = 5), _DRAFT_Q)
    assert not _rejection_active(_stub_job(sampler, forced_ids = [1]), _DRAFT_Q)
    assert not _rejection_active(_stub_job(sampler, sequences = [object(), object()]), _DRAFT_Q)


def test_draft_q_token():
    ids = torch.tensor([3, 1, 2])
    probs = torch.tensor([0.2, 0.5, 0.0])
    assert _draft_q_token(ids, probs, 1) == pytest.approx(0.5)
    assert _draft_q_token(ids, probs, 2) is None      # zero-probability candidate
    assert _draft_q_token(ids, probs, 0) is None      # outside the support
    assert _draft_q_token(None, None, 1) is None


def _reference_truncated(logits, temperature, min_p = 0.0, top_k = 0, top_p = 1.0):
    """softmax(logits / T), then min-P / top-K / top-P masks in eager order, renormalized"""
    probs = torch.softmax(logits.float() / temperature, dim = -1)
    if min_p:
        probs = probs.masked_fill(probs < probs.amax(dim = -1, keepdim = True) * min_p, 0.0)
    if top_k:
        kth = torch.topk(probs, top_k, dim = -1).values[..., -1:]
        probs = probs.masked_fill(probs < kth, 0.0)
    if top_p < 1.0:
        probs = probs / probs.sum(dim = -1, keepdim = True)
        sorted_probs, sorted_indices = torch.sort(probs, dim = -1, descending = True)
        keep = (sorted_probs.cumsum(dim = -1) - sorted_probs) < top_p
        probs = torch.zeros_like(probs).scatter(-1, sorted_indices, sorted_probs * keep)
    return probs / probs.sum(dim = -1, keepdim = True)


@pytest.fixture
def set_fused(monkeypatch):
    def set_(enabled: bool):
        monkeypatch.setattr(sampler_custom, "fused_sampler_enable", enabled)
    return set_


def test_sampler_distribution_matches_reference(set_fused):
    torch.manual_seed(0)
    logits = torch.randn(2, 64) * 2

    set_fused(True)
    cases = [
        (CategoricalSampler(1.0), _reference_truncated(logits, 1.0)),
        (ComboSampler(temperature = 0.8, min_p = 0.05, top_k = 50, top_p = 0.9),
         _reference_truncated(logits, 0.8, min_p = 0.05, top_k = 50, top_p = 0.9)),
        (CustomSampler([SS_Temperature(0.8), SS_MinP(0.1), SS_Sample()]),
         _reference_truncated(logits, 0.8, min_p = 0.1)),
    ]
    for sampler, expected in cases:
        before = logits.clone()
        got = sampler.distribution(logits)
        assert got is not None
        torch.testing.assert_close(got, expected, atol = 1e-6, rtol = 1e-5)
        assert torch.equal(logits, before), "distribution() mutated the caller's logits"

    # The eager (unfused) stack exposes the same distribution through its sampler state
    set_fused(False)
    eager = CustomSampler([SS_Temperature(0.8), SS_MinP(0.1), SS_Sample()])
    assert not eager.is_greedy
    torch.testing.assert_close(
        eager.distribution(logits), _reference_truncated(logits, 0.8, min_p = 0.1),
        atol = 1e-6, rtol = 1e-5,
    )

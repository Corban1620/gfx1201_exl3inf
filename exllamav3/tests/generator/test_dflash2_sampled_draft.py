"""
Sampled DFlash2 drafting (EXL3_DF2_SAMPLE) for the DFlash2 selector.

With the flag on and a non-greedy request temperature, sample_from_state bypasses the greedy
selector walk with a sequential coupled walk: at each position the pairwise edge scores are
recomputed from the token sampled at the previous position, the top-8 candidates by corrected
score form q = softmax(scores / q_temp) (EXL3_DF2_QTEMP, default 0.6), and the sampled token
becomes the next predecessor. The exported candidate ids/probabilities go through params so
the generator's DFlash harvest crops them into the sparse proposal q for Leviathan
verification. EXL3_DF2_SAMPLE_INDEP=1 (and the no-hidden/codeless fallback) keeps the legacy
independent per-row draw from softmax(unary / draft_temp) over the top-32 unary shortlist.
With the flag off (or a greedy/mixed-temperature round, draft_temp <= 0) the stock greedy
walk is untouched, and sampled mode is refused (greedy walk kept) when the selector softcap
mode is after_correction.

These tests pin:
- the sampled token's distribution matches the exported q, per position and conditioned on
  the sampled predecessor (coupled walk), with conf = q(sampled token);
- the exported block layout ([anchor, positions...]) the generator harvest expects;
- flag-off parity: the greedy _walk_torch chain on fixed inputs is the hand-computed argmax
  walk, and the env gate defaults off;
- the generator's request-temperature extraction (greedy -> 0, else the sampler's temperature).
"""

import logging
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import exllamav3.architecture.dflash2 as df2_arch
import exllamav3.modules.arch_specific.dflash2 as df2_module
from exllamav3.generator.generator import _sampler_temperature
from exllamav3.generator.sampler.presets import ArgmaxSampler, CategoricalSampler, ComboSampler
from exllamav3.modules.arch_specific.dflash2 import (
    DF2_COUPLED_TOP_K,
    DF2_QTEMP,
    DF2_SAMPLE_TOP_K,
    DFlash2Selector,
    _parse_df2_qtemp,
    df2_sample_enabled,
    df2_sample_indep_enabled,
    sample_from_candidates,
    sampled_candidate_probs,
)

pytestmark = pytest.mark.nogpu


def test_sampled_candidate_probs_are_renormalized_tempered_softmax():
    unary = torch.tensor([[[3.0, 1.0, 0.0, -2.0], [0.0, 0.0, 0.0, 0.0]]])
    probs = sampled_candidate_probs(unary, 0.5)
    torch.testing.assert_close(probs.sum(dim = -1), torch.ones(1, 2), atol = 1e-6, rtol = 0)
    torch.testing.assert_close(probs, torch.softmax(unary / 0.5, dim = -1), atol = 1e-6, rtol = 1e-5)
    # Uniform logits stay uniform at any temperature; invalid temperatures are rejected
    torch.testing.assert_close(sampled_candidate_probs(unary, 2.0)[0, 1], torch.full((4,), 0.25))
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            sampled_candidate_probs(unary, bad)


def test_sample_from_candidates_distribution_matches_exported_q():
    torch.manual_seed(11)
    unary = torch.tensor([[[2.0, 1.0, 0.0, -1.0]]]).repeat(1, 1, 1)  # [b=1, rows=1, k=4]
    cands = torch.tensor([[[10, 20, 30, 40]]])
    anchor = torch.tensor([7])
    expected_q = torch.softmax(unary[0, 0] / 0.7, dim = -1)

    draws = 20000
    counts = torch.zeros(4)
    outs, confs, q_ids_all, q_probs_all = [], [], [], []
    gen = torch.Generator().manual_seed(1234)
    for _ in range(draws):
        out, conf, q_ids, q_probs = sample_from_candidates(unary, cands, anchor, 0.7, generator = gen)
        outs.append(out.clone()); confs.append(conf.clone())
        q_ids_all.append(q_ids.clone()); q_probs_all.append(q_probs.clone())
        token = int(out[0, 1])
        assert token in cands[0, 0].tolist()
        # Exported q row (position column) is exactly the tempered softmax over the candidates,
        # and conf is q(sampled token)
        torch.testing.assert_close(q_probs[0, 1], expected_q, atol = 1e-6, rtol = 1e-5)
        assert torch.equal(q_ids[0, 1], cands[0, 0])
        hit = (q_ids[0, 1] == token).nonzero()[0, 0]
        assert float(q_probs[0, 1, hit]) > 0.0
        assert float(conf[0, 1]) == pytest.approx(float(q_probs[0, 1, hit]))
        counts[hit] += 1
    empirical = counts / draws
    assert torch.allclose(empirical, expected_q, atol = 0.015), (empirical, expected_q)
    # Block layout: anchor column first in ids and q, conf anchor is 0, every q row sums to 1
    assert torch.equal(outs[0][:, 0], anchor)
    assert torch.equal(q_ids_all[0][:, 0, 0], anchor)
    assert float(confs[0][0, 0]) == 0.0
    torch.testing.assert_close(q_probs_all[0].sum(dim = -1), torch.ones(1, 2), atol = 1e-6, rtol = 0)


def _stub_selector(top_k=16, rank=4, vocab=64):
    sel = DFlash2Selector.__new__(DFlash2Selector)
    sel.top_k = top_k
    sel.rank = rank
    sel.vocab_size = vocab
    return sel


class _StubHiddenProj:
    """hidden_proj stand-in: returns a fixed gate tensor regardless of the hidden input."""

    def __init__(self, gate):
        self._gate = gate

    def forward(self, x, params=None):
        return self._gate


def _stub_coupled_selector(gate, top_k=16, rank=4, vocab=64, seed=21, zero_codebooks=False):
    sel = _stub_selector(top_k=top_k, rank=rank, vocab=vocab)
    torch.manual_seed(seed)
    if zero_codebooks:
        sel.pred_codebook = torch.zeros(vocab, rank)
        sel.succ_codebook = torch.zeros(vocab, rank)
    else:
        sel.pred_codebook = torch.randn(vocab, rank)
        sel.succ_codebook = torch.randn(vocab, rank)
    sel.hidden_proj = _StubHiddenProj(gate)
    return sel


def _q_by_id(q_ids_row, q_probs_row):
    return {int(i): float(p) for i, p in zip(q_ids_row.tolist(), q_probs_row.tolist())}


def _expected_coupled_q(sel, unary_row, cands_row, pred_id, gate_row, q_temp, coupled_top_k=DF2_COUPLED_TOP_K):
    # Hand-computed coupled row: corrected scores, top-8 by score, softmax(scores / q_temp)
    a_emb = sel.pred_codebook[int(pred_id)].float()
    b_emb = sel.succ_codebook[cands_row.long()].float()
    scores = unary_row.float() + torch.einsum("r,kr->k", a_emb * gate_row.float(), b_emb)
    k8 = min(coupled_top_k, scores.numel())
    top_scores, top_idx = torch.topk(scores, k8)
    top_ids = cands_row.long()[top_idx]
    probs = torch.softmax(top_scores.float() / q_temp, dim = -1)
    return top_ids, probs


def test_walk_block_sampled_coupled_exports_top8_q():
    # Coupled walk: q per position is softmax(top-8 corrected scores / q_temp), the edge
    # recomputed from the sampled predecessor; conf stays q(sampled token)
    torch.manual_seed(3)
    gate = torch.randn(1, 3, 4)
    sel = _stub_coupled_selector(gate, seed=31)
    logits = torch.randn(1, 3, 64)  # [b, rows, V]
    hidden = torch.zeros(1, 3, 16)
    anchor = torch.tensor([5])
    gen = torch.Generator().manual_seed(99)
    out, conf, q_ids, q_probs = sel.walk_block_sampled(hidden, logits, anchor, 1.0, generator = gen, q_temp = 0.6)

    assert out.shape == (1, 4) and int(out[0, 0]) == 5
    assert q_ids.shape == (1, 4, DF2_COUPLED_TOP_K) and q_ids.shape[-1] == 8
    assert q_probs.shape == q_ids.shape
    torch.testing.assert_close(q_probs[:, 1:].sum(dim = -1), torch.ones(1, 3), atol = 1e-6, rtol = 0)
    # Anchor column: dummy one-hot the generator crops away, conf anchor 0
    assert int(q_ids[0, 0, 0]) == 5 and float(q_probs[0, 0, 0]) == 1.0
    assert float(conf[0, 0]) == 0.0
    # First position conditioned on the anchor: hand-computed corrected top-8 law
    unary32, cands32 = torch.topk(logits[0, 0], DF2_SAMPLE_TOP_K)
    exp_ids, exp_probs = _expected_coupled_q(sel, unary32, cands32, 5, gate[0, 0], 0.6)
    by_id = _q_by_id(q_ids[0, 1], q_probs[0, 1])
    assert set(by_id) == set(exp_ids.tolist())
    for cand, prob in zip(exp_ids.tolist(), exp_probs.tolist()):
        assert by_id[cand] == pytest.approx(prob, abs = 1e-6)
    # Every position: sampled token inside its exported q support, conf = q(sampled)
    for r in range(3):
        row_by_id = _q_by_id(q_ids[0, r + 1], q_probs[0, r + 1])
        assert int(out[0, r + 1]) in row_by_id and row_by_id[int(out[0, r + 1])] > 0.0
        assert float(conf[0, r + 1]) == pytest.approx(row_by_id[int(out[0, r + 1])])


def test_walk_block_sampled_indep_fallback_exports_top32_q():
    # No hidden state/codebooks (legacy caller): legacy independent unary sampling over top-32
    sel = _stub_selector()
    torch.manual_seed(3)
    logits = torch.randn(1, 3, 64)  # [b, rows, V]
    anchor = torch.tensor([5])
    gen = torch.Generator().manual_seed(99)
    out, conf, q_ids, q_probs = sel.walk_block_sampled(None, logits, anchor, 1.0, generator = gen)

    assert out.shape == (1, 4) and int(out[0, 0]) == 5
    assert q_ids.shape == (1, 4, DF2_SAMPLE_TOP_K) and q_ids.shape[-1] == 32
    assert q_probs.shape == q_ids.shape
    torch.testing.assert_close(q_probs[:, 1:].sum(dim = -1), torch.ones(1, 3), atol = 1e-6, rtol = 0)
    top_vals, top_ids = torch.topk(logits[0], DF2_SAMPLE_TOP_K, dim = -1)
    expected = torch.softmax(top_vals, dim = -1)
    for r in range(3):
        assert set(q_ids[0, r + 1].tolist()) == set(top_ids[r].tolist())
        by_id = _q_by_id(q_ids[0, r + 1], q_probs[0, r + 1])
        for cand, prob in zip(top_ids[r].tolist(), expected[r].tolist()):
            assert by_id[cand] == pytest.approx(prob, abs = 1e-6)
        assert int(out[0, r + 1]) in by_id and by_id[int(out[0, r + 1])] > 0.0
        assert float(conf[0, r + 1]) == pytest.approx(by_id[int(out[0, r + 1])])


def test_walk_block_sampled_indep_env_forces_unary_q(monkeypatch):
    # EXL3_DF2_SAMPLE_INDEP=1 forces the legacy independent law even with hidden supplied
    monkeypatch.setenv("EXL3_DF2_SAMPLE_INDEP", "1")
    assert df2_sample_indep_enabled()
    torch.manual_seed(3)
    gate = torch.randn(1, 3, 4)
    sel = _stub_coupled_selector(gate, seed=31)
    logits = torch.randn(1, 3, 64)
    gen = torch.Generator().manual_seed(99)
    out, conf, q_ids, q_probs = sel.walk_block_sampled(
        torch.zeros(1, 3, 16), logits, torch.tensor([5]), 1.0, generator = gen)
    assert q_ids.shape == (1, 4, DF2_SAMPLE_TOP_K)
    top_vals, top_ids = torch.topk(logits[0], DF2_SAMPLE_TOP_K, dim = -1)
    expected = torch.softmax(top_vals, dim = -1)
    for r in range(3):
        by_id = _q_by_id(q_ids[0, r + 1], q_probs[0, r + 1])
        assert set(by_id) == set(top_ids[r].tolist())
        assert float(conf[0, r + 1]) == pytest.approx(by_id[int(out[0, r + 1])])
        for cand, prob in zip(top_ids[r].tolist(), expected[r].tolist()):
            assert by_id[cand] == pytest.approx(prob, abs = 1e-6)


def test_walk_block_sampled_scale_softcap_and_qtemp_zero_edge():
    # Unary shortlist scaled/softcapped exactly as walk_block's greedy top-k; with a zero
    # codebook the edge vanishes and q is softmax(softcapped unary top-k / q_temp) -- the
    # request/draft temperature (here 2.0) does not enter the coupled law
    gate = torch.ones(1, 1, 4)
    sel = _stub_coupled_selector(gate, vocab=5, zero_codebooks=True)
    logits = torch.tensor([[[0.0, 4.0, 1.0, -1.0, 2.0]]])
    anchor = torch.tensor([0])
    gen = torch.Generator().manual_seed(5)
    _, _, q_ids, q_probs = sel.walk_block_sampled(
        torch.zeros(1, 1, 4), logits, anchor, 2.0, scale = 2.0, softcap = 3.0,
        sample_top_k = 3, generator = gen, q_temp = 0.6)
    scaled = torch.tanh((logits[0, 0] * 2.0) / 3.0) * 3.0
    top_vals, top_ids = torch.topk(scaled, 3)
    expected = torch.softmax(top_vals / 0.6, dim = -1)
    assert q_ids.shape == (1, 2, 3)
    by_id = _q_by_id(q_ids[0, 1], q_probs[0, 1])
    assert set(by_id) == set(top_ids.tolist())
    for cand, prob in zip(top_ids.tolist(), expected.tolist()):
        assert by_id[cand] == pytest.approx(prob, abs = 1e-6)


def test_coupled_walk_conditions_on_sampled_predecessor():
    # Batch-replicated identical rows draw independently in one call: position 1's law must
    # follow each row's own sampled position-0 token (the defect the coupled walk fixes --
    # independent sampling would leave position 1 at 50/50 for every row)
    sel = _stub_selector(rank=1, vocab=6)
    sel.pred_codebook = torch.tensor([[0.0], [1.0], [-1.0], [0.0], [0.0], [0.0]])
    sel.succ_codebook = torch.tensor([[0.0], [0.0], [0.0], [10.0], [-10.0], [0.0]])
    draws = 4000
    unary = torch.zeros(draws, 2, 2)
    cands = torch.tensor([[[1, 2], [3, 4]]]).expand(draws, 2, 2).contiguous()
    gate = torch.ones(draws, 2, 1)
    anchor = torch.zeros(draws, dtype = torch.long)
    gen = torch.Generator().manual_seed(1234)
    out, conf, q_ids, q_probs = sel._walk_torch_sampled(unary, cands, gate, anchor, q_temp = 0.6, generator = gen)
    assert out.shape == (draws, 3) and q_ids.shape == (draws, 3, 2)
    # Position 0: anchor edge is 0 for both candidates, so the draw is uniform
    frac1 = float((out[:, 1] == 1).float().mean())
    assert frac1 == pytest.approx(0.5, abs = 0.02)
    # Position 1 conditioned on the sampled predecessor: +10/-10 edge decides it
    for pred_token, winner in ((1, 3), (2, 4)):
        rows = out[:, 1] == pred_token
        assert int(rows.sum()) > 1000
        frac = float((out[rows, 2] == winner).float().mean())
        assert frac > 0.99, (pred_token, frac)
        first = int(rows.nonzero()[0, 0])
        by_id = _q_by_id(q_ids[first, 2], q_probs[first, 2])
        assert by_id[winner] > 0.999
        assert float(conf[first, 2]) == pytest.approx(by_id[int(out[first, 2])])


def test_coupled_walk_block_distribution_matches_exported_q():
    # Replicated rows through walk_block_sampled: position-0 empirical law matches the
    # hand-computed coupled q, and position-1 empirical law matches q conditioned on each
    # row's sampled position-0 token; conf is q(sampled) everywhere
    torch.manual_seed(17)
    draws, rows, rank, vocab = 20000, 2, 4, 64
    gate0 = torch.randn(2, rank)
    sel = _stub_coupled_selector(gate0[None].expand(draws, rows, rank).contiguous(), seed=41)
    logits0 = torch.randn(rows, vocab)
    logits = logits0[None].expand(draws, rows, vocab).contiguous()
    hidden = torch.zeros(draws, rows, 8)
    anchor = torch.full((draws,), 5, dtype = torch.long)
    gen = torch.Generator().manual_seed(7)
    out, conf, q_ids, q_probs = sel.walk_block_sampled(hidden, logits, anchor, 1.0, q_temp = 0.6, generator = gen)
    assert out.shape == (draws, rows + 1)
    torch.testing.assert_close(q_probs[:, 1:].sum(dim = -1), torch.ones(draws, rows), atol = 1e-6, rtol = 0)
    # conf = q(sampled token) for every row/position (support ids are distinct per row)
    for r in range(rows):
        hit = (q_ids[:, r + 1] == out[:, r + 1:r + 2]).float().argmax(dim = -1)
        chosen_q = q_probs[:, r + 1].gather(-1, hit[:, None])[:, 0]
        torch.testing.assert_close(conf[:, r + 1], chosen_q, atol = 1e-6, rtol = 0)
    unary32, cands32 = torch.topk(logits0, DF2_SAMPLE_TOP_K, dim = -1)
    # Position 0 vs its coupled q (anchor-conditioned)
    exp_ids0, exp_probs0 = _expected_coupled_q(sel, unary32[0], cands32[0], 5, gate0[0], 0.6)
    exp_by_id0 = {int(i): float(p) for i, p in zip(exp_ids0.tolist(), exp_probs0.tolist())}
    for cand, prob in exp_by_id0.items():
        emp = float((out[:, 1] == cand).float().mean())
        assert emp == pytest.approx(prob, abs = 0.025), (cand, emp, prob)
    # Position 1 conditional on the sampled predecessor, per predecessor group with support
    for pred_token in exp_by_id0:
        group = out[:, 1] == pred_token
        if int(group.sum()) < 800:
            continue
        exp_ids1, exp_probs1 = _expected_coupled_q(sel, unary32[1], cands32[1], pred_token, gate0[1], 0.6)
        for cand, prob in zip(exp_ids1.tolist(), exp_probs1.tolist()):
            emp = float((out[group, 2] == cand).float().mean())
            assert emp == pytest.approx(float(prob), abs = 0.035), (pred_token, cand, emp, float(prob))


def test_walk_candidates_sampled_restricted_to_given_candidates():
    sel = _stub_selector()
    unary = torch.tensor([[[1.0, 3.0, 2.0], [0.0, 0.0, 5.0]]])
    cands = torch.tensor([[[11, 12, 13], [21, 22, 23]]])
    gen = torch.Generator().manual_seed(7)
    out, conf, q_ids, q_probs = sel.walk_candidates_sampled(unary, cands, torch.tensor([9]), 1.0, generator = gen)
    assert out.shape == (1, 3) and int(out[0, 0]) == 9
    assert q_ids.shape == (1, 3, 3)
    assert set(q_ids[0, 1].tolist()) == {11, 12, 13} and set(q_ids[0, 2].tolist()) == {21, 22, 23}
    assert int(out[0, 1]) in {11, 12, 13} and int(out[0, 2]) in {21, 22, 23}
    torch.testing.assert_close(q_probs[:, 1:].sum(dim = -1), torch.ones(1, 2), atol = 1e-6, rtol = 0)


def test_walk_candidates_sampled_coupled_with_hidden():
    # With hidden supplied (TP/sparse callers that pass the draft state, as the greedy
    # walk_candidates receives it) the candidate walk is coupled over the given shortlist:
    # q width is min(top-8, given width) and the first row matches the hand-computed law
    torch.manual_seed(9)
    gate = torch.randn(1, 2, 4)
    sel = _stub_coupled_selector(gate, seed=43)
    unary = torch.tensor([[[1.0, 3.0, 2.0, 0.0], [0.0, 0.0, 5.0, 1.0]]])
    cands = torch.tensor([[[11, 12, 13, 14], [21, 22, 23, 24]]])
    gen = torch.Generator().manual_seed(7)
    out, conf, q_ids, q_probs = sel.walk_candidates_sampled(
        unary, cands, torch.tensor([9]), 1.0, generator = gen,
        hidden = torch.zeros(1, 2, 8), q_temp = 0.6)
    assert out.shape == (1, 3) and int(out[0, 0]) == 9
    assert q_ids.shape == (1, 3, 4)
    torch.testing.assert_close(q_probs[:, 1:].sum(dim = -1), torch.ones(1, 2), atol = 1e-6, rtol = 0)
    exp_ids, exp_probs = _expected_coupled_q(sel, unary[0, 0], cands[0, 0], 9, gate[0, 0], 0.6)
    by_id = _q_by_id(q_ids[0, 1], q_probs[0, 1])
    assert set(by_id) == set(exp_ids.tolist())
    for cand, prob in zip(exp_ids.tolist(), exp_probs.tolist()):
        assert by_id[cand] == pytest.approx(prob, abs = 1e-6)
    for r in range(2):
        row_by_id = _q_by_id(q_ids[0, r + 1], q_probs[0, r + 1])
        assert int(out[0, r + 1]) in row_by_id
        assert float(conf[0, r + 1]) == pytest.approx(row_by_id[int(out[0, r + 1])])


def test_df2_sample_enabled_env_gate(monkeypatch):
    monkeypatch.delenv("EXL3_DF2_SAMPLE", raising = False)
    assert not df2_sample_enabled()
    monkeypatch.setenv("EXL3_DF2_SAMPLE", "0")
    assert not df2_sample_enabled()
    monkeypatch.setenv("EXL3_DF2_SAMPLE", "1")
    assert df2_sample_enabled()
    assert df2_module.df2_sample_enabled()
    monkeypatch.delenv("EXL3_DF2_SAMPLE_INDEP", raising = False)
    assert not df2_sample_indep_enabled()
    monkeypatch.setenv("EXL3_DF2_SAMPLE_INDEP", "1")
    assert df2_sample_indep_enabled()


def test_df2_qtemp_parse_at_import():
    # EXL3_DF2_QTEMP: positive finite float, anything invalid falls back to 0.6
    assert _parse_df2_qtemp("0.6") == pytest.approx(0.6)
    assert _parse_df2_qtemp("1.25") == pytest.approx(1.25)
    assert _parse_df2_qtemp(" 0.8 ") == pytest.approx(0.8)
    for raw in ("", None, "junk", "0", "-1", "inf", "nan"):
        assert _parse_df2_qtemp(raw) == pytest.approx(0.6), raw
    assert DF2_QTEMP == pytest.approx(_parse_df2_qtemp(os.environ.get("EXL3_DF2_QTEMP")))
    assert df2_module._resolve_qtemp(None) > 0.0
    assert df2_module._resolve_qtemp(2.0) == pytest.approx(2.0)
    assert df2_module._resolve_qtemp(-1.0) == pytest.approx(0.6)
    assert df2_module._resolve_qtemp(float("nan")) == pytest.approx(0.6)


class _StubLMHead:
    sparse_head = None

    def prepare_for_device(self, x, params):
        return torch.zeros((x.shape[0], x.shape[1], 8))

    def forward(self, x, params):
        return x


class _StubArchSelector:
    device = torch.device("cpu")
    top_k = 16

    def __init__(self):
        self.sampled_calls = []
        self.greedy_calls = []

    def walk_block_sampled(self, *args, **kwargs):
        self.sampled_calls.append((args, kwargs))
        return (torch.full((1, 4), 3, dtype = torch.long), torch.zeros(1, 4),
                torch.zeros(1, 4, 8, dtype = torch.long), torch.full((1, 4, 8), 0.125))

    def walk_block(self, *args, **kwargs):
        self.greedy_calls.append((args, kwargs))
        return torch.full((1, 4), 3, dtype = torch.long), torch.zeros(1, 4)


def _arch_stub_self(selector_softcap_mode):
    target = SimpleNamespace(
        loaded_tp = False, logit_layer_idx = 1,
        modules = [None, _StubLMHead()],
        config = SimpleNamespace(vocab_size = 8))
    return SimpleNamespace(
        selector = _StubArchSelector(),
        config = SimpleNamespace(
            final_logit_softcapping = 3.0, selector_softcap_mode = selector_softcap_mode,
            output_multiplier = 1.0),
        attached_model = lambda: target)


def test_sample_from_state_refuses_after_correction(monkeypatch, caplog):
    # after_correction: sampled mode refused (logged once across rounds), greedy walk kept,
    # no candidate q exported; before_correction: coupled sampled path taken with unary softcap
    monkeypatch.setenv("EXL3_DF2_SAMPLE", "1")
    monkeypatch.delenv("EXL3_DF2_SAMPLE_INDEP", raising = False)
    monkeypatch.setattr(df2_arch, "_df2_sample_after_warned", False)
    state = torch.zeros(1, 4, 4)
    sel_self = _arch_stub_self("after_correction")
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            params = {"dflash2_anchor_ids": torch.tensor([[5]]), "draft_temp": 1.0}
            df2_arch.DFlash2Model.sample_from_state(sel_self, state, params)
            assert params.get("draft_candidate_ids") is None
    assert sel_self.selector.sampled_calls == []
    assert len(sel_self.selector.greedy_calls) == 2
    # Greedy walk ran uncapped (topk_cap 0.0 in after mode), exactly as flag-off stock
    assert sel_self.selector.greedy_calls[0][1].get("softcap") == 0.0
    warned = [r for r in caplog.records if "after_correction" in r.getMessage()]
    assert len(warned) == 1

    sel_self = _arch_stub_self("before_correction")
    params = {"dflash2_anchor_ids": torch.tensor([[5]]), "draft_temp": 1.0}
    df2_arch.DFlash2Model.sample_from_state(sel_self, state, params)
    assert len(sel_self.selector.sampled_calls) == 1 and sel_self.selector.greedy_calls == []
    args, kwargs = sel_self.selector.sampled_calls[0]
    assert args[0].shape == (1, 3, 4)  # hidden state rows passed for the coupled gate
    assert kwargs.get("softcap") == 3.0  # before_correction unary softcap preserved
    assert params.get("draft_candidate_ids") is not None


def test_greedy_walk_torch_parity_on_fixed_inputs():
    # Flag-off parity: the stock greedy chain (unchanged by the sampled mode) picks, per row,
    # argmax over unary + <A(prev) * gate, B(cand)> starting from the anchor.
    sel = _stub_selector(rank = 3, vocab = 8)
    torch.manual_seed(21)
    sel.pred_codebook = torch.randn(8, 3)
    sel.succ_codebook = torch.randn(8, 3)
    unary = torch.randn(2, 3, 4)
    cands = torch.randint(0, 8, (2, 3, 4))
    gate = torch.randn(2, 3, 3)
    anchor = torch.tensor([1, 6])

    out, conf = sel._walk_torch(unary, cands, gate, anchor, True)

    pred = anchor.clone()
    path = [pred.clone()]
    scores = [torch.zeros(2)]
    for i in range(3):
        a_emb = F.embedding(pred, sel.pred_codebook)
        b_emb = F.embedding(cands[:, i], sel.succ_codebook)
        s = unary[:, i] + torch.einsum("br,bkr->bk", a_emb * gate[:, i], b_emb)
        score, idx = s.max(dim = -1)
        pred = cands[:, i].gather(-1, idx[:, None])[:, 0]
        path.append(pred.clone()); scores.append(score)
    torch.testing.assert_close(out, torch.stack(path, dim = 1))
    torch.testing.assert_close(conf, torch.stack(scores, dim = 1))


def test_sampler_temperature_extraction():
    assert _sampler_temperature(None) == 0.0
    assert _sampler_temperature(ArgmaxSampler()) == 0.0
    assert _sampler_temperature(ComboSampler(temperature = 0.0)) == 0.0
    assert _sampler_temperature(CategoricalSampler(1.0)) == pytest.approx(1.0)
    assert _sampler_temperature(CategoricalSampler(0.5)) == pytest.approx(0.5)
    assert _sampler_temperature(ComboSampler(temperature = 0.8)) == pytest.approx(0.8)
    # A bare non-greedy stack with no steps samples at 1.0
    assert _sampler_temperature(SimpleNamespace(is_greedy = False, steps = [])) == pytest.approx(1.0)

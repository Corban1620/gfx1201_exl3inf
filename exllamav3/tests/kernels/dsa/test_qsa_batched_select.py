"""
Opt-in batched QSA indexer selection (EXL3_QSA_BATCH_SELECT): the MULTIROW scorer and the
_select_rows_batched tile pipeline must produce exactly the same selection as the old per-job
loop, for several jobs with distinct cache lengths and more than one score tile.

The fake indexer/layer below carry only the fields selection reads (no weights, no HF config), so
these tests need a GPU and the exllamav3 extension but not a model registry or a full model load.
"""
import pytest
import torch

from exllamav3.cache.quant import CacheLayer_quant
from exllamav3.modules.qsa_indexer import QSAIndexer


CR = 4
HEAD_DIM = 128
N_HEADS = 4
BLOCK_TOPK = 128
TILE = 1024


def _fake(device, seqlens):
    """Indexer, paged layer, queries and block table for a decode batch (seq == 1)."""
    torch.manual_seed(1101 + len(seqlens))
    R = len(seqlens)
    npages, epp = 1024, 256 // CR
    ex = QSAIndexer.__new__(QSAIndexer)
    ex.compress_ratio = CR
    ex.block_topk = BLOCK_TOPK
    ex.head_dim = HEAD_DIM
    ex.n_heads = N_HEADS
    ex.scale = HEAD_DIM ** -0.5
    ex.SEL_TILE = TILE

    layer = CacheLayer_quant.__new__(CacheLayer_quant)
    layer.pooled = torch.randn(npages, epp, HEAD_DIM, device = device, dtype = torch.half) * 0.3
    # A permutation per job: page ids stay inside the plane, but each job sees a different pool
    # order (a shared identity table would hide batched-vs-single block-table indexing bugs).
    bt = torch.stack([torch.randperm(npages, device = device) for _ in range(R)]).int()
    q = torch.randn(R, 1, N_HEADS, HEAD_DIM, device = device, dtype = torch.half) * 0.4
    csl = torch.tensor(seqlens, dtype = torch.int32)
    bounds = [(p + 1) // CR for p in seqlens]
    return ex, layer, q, bt, csl, bounds


@torch.inference_mode()
def test_multirow_scores_match_single_job(device):
    """MULTIROW scorer over all jobs == the scalar scorer over each job, including -inf masks."""
    from exllamav3.modules.attention_fn.dsa_triton import dsa_indexer_scores

    seqlens = [600, 20000, 40000, 60000]
    ex, layer, q, bt, csl, bounds = _fake(device, seqlens)
    R = len(seqlens)
    npages, epp = layer.pooled.shape[0], layer.pooled.shape[1]
    T = npages * epp
    w = torch.ones(R, N_HEADS, device = device, dtype = torch.half)
    pos0 = csl.to(device)
    bmax = torch.tensor(bounds, device = device, dtype = torch.int32)

    got = dsa_indexer_scores(q[:, 0], w, layer.pooled.view(-1, HEAD_DIM), pos0, CR, bmax,
                             block_table = bt, epp = epp, scale = ex.scale,
                             t_scan = T, multirow = 1).float()
    ref = torch.empty(R, T, device = device, dtype = torch.float)
    for r in range(R):
        ref[r] = dsa_indexer_scores(q[r:r + 1, 0], w[r:r + 1], layer.pooled.view(-1, HEAD_DIM),
                                    seqlens[r], CR, T, block_table = bt[r:r + 1], epp = epp,
                                    scale = ex.scale).float()[0]
    fin = ref > -float("inf")
    assert torch.equal(fin, got > -float("inf")), "per-job causal mask differs"
    assert torch.allclose(got[fin], ref[fin], atol = 1e-5, rtol = 0), "per-job scores differ"


@pytest.mark.parametrize("bsz", [2, 4, 6])   # 6 > 4: multirow must stay on the fewq kernel
@torch.inference_mode()
def test_batched_selection_exact_parity(device, bsz):
    """_select_rows_batched == the old per-job loop, exact indices/order (multi-tile)."""
    seqlens = [600 + i * (60000 - 600) // (bsz - 1) for i in range(bsz)]
    ex, layer, q, bt, csl, bounds = _fake(device, seqlens)
    pool_flat = layer.pooled.view(-1, HEAD_DIM)
    epp = layer.pooled.shape[1]
    k_pad = ex.k_pad()
    ref = torch.empty(bsz, k_pad, dtype = torch.int32, device = device)
    for r in range(bsz):
        pos0 = seqlens[r]
        ex._select_rows(q[r:r + 1, 0].contiguous(), pool_flat, pos0, bounds[r],
                        ref[r:r + 1], block_table = bt[r], epp = epp)
    got = torch.empty_like(ref)
    ex._select_rows_batched(q[:, 0].contiguous(), pool_flat, csl.to(device), got,
                            bt, epp, max(bounds))
    assert torch.equal(got, ref), "batched selection differs from the per-job loop"


@pytest.mark.parametrize("bsz", [2, 4])
@torch.inference_mode()
def test_select_indices_paged_flag(monkeypatch, device, bsz):
    """Flag on takes one score launch per tile for ALL jobs (off: one per job per tile)."""
    import exllamav3.modules.attention_fn.dsa_triton as dsa_triton
    from exllamav3.modules.qsa_indexer import QSAIndexer as QI

    seqlens = [600 + i * (60000 - 600) // (bsz - 1) for i in range(bsz)]
    ex, layer, q, bt, csl, bounds = _fake(device, seqlens)
    n_tiles = -(-max(bounds) // TILE)                     # batched: one score call per tile
    n_tiles_per_job = sum(-(-b // TILE) for b in bounds)  # old loop: one per job per tile
    calls = []
    real = dsa_triton.dsa_indexer_scores
    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)
    monkeypatch.setattr(dsa_triton, "dsa_indexer_scores", counted)

    monkeypatch.setattr(QI, "QSA_BATCH_SELECT", False)
    off = ex.select_indices_paged(layer, q, bt, csl, csl.to(device))
    assert len(calls) == n_tiles_per_job, "default path must keep the per-job loop"
    calls.clear()

    monkeypatch.setattr(QI, "QSA_BATCH_SELECT", True)
    on = ex.select_indices_paged(layer, q, bt, csl, csl.to(device))
    assert len(calls) == n_tiles, f"batched path: {len(calls)} launches, expected {n_tiles}"
    assert torch.equal(on, off), "flag changed the selected indices"


@torch.inference_mode()
def test_batched_fallbacks(monkeypatch, device):
    """Non-decode, small-batch and short-context calls keep the old loop even with the flag on."""
    import exllamav3.modules.attention_fn.dsa_triton as dsa_triton
    from exllamav3.modules.qsa_indexer import QSAIndexer as QI

    calls = []
    real = dsa_triton.dsa_indexer_scores
    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)
    monkeypatch.setattr(dsa_triton, "dsa_indexer_scores", counted)
    monkeypatch.setattr(QI, "QSA_BATCH_SELECT", True)
    csl = torch.tensor([40000, 50000], dtype = torch.int32)
    ex, layer, q, bt, _, _ = _fake(device, [40000, 50000])

    ex.select_indices_paged(layer, q, bt, csl, None)              # no device seqlens
    assert len(calls) == sum(-(-((p + 1) // CR) // TILE) for p in [40000, 50000])
    calls.clear()

    q2 = torch.repeat_interleave(q, 2, dim = 1)                   # seq == 2 (MTP/DF2 verify)
    ex.select_indices_paged(layer, q2, bt, csl, csl.to(device))
    assert len(calls) == sum(-(-((p + 2) // CR) // TILE) for p in [40000, 50000])
    calls.clear()

    short = torch.tensor([8, 12], dtype = torch.int32)            # bounds < block_topk
    ex.select_indices_paged(layer, q, bt, short, short.to(device))
    assert len(calls) > 0

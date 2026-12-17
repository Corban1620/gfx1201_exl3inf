"""
Strip-v1 trellis repack (EXL3_TRELLIS_STRIP, WP1+WP2): the loader permutes a
routed expert's trellis in place from canonical [kb][tn][words] to
[colblock][kb][warp-tile][words] (CB=2); the ROCm tiles GEMV cores
(dec_dot/mgemv/multirow -> mr_body -> splitk_t -> dot_tile_tiles) read it via a
runtime `strip` uniform (b_stride = CB*tile_bytes, colblock base math).

CPU tripwire: the repack is a pure tile permutation (tile multiset preserved,
bytes differ from canonical, unpack is the exact inverse), the layout index
matches the kernel's base formula, and the guards reject odd tn / strided /
wrong-dtype trellises. LinearEXL3.strip gates reconstruct on CPU.

GPU memcmp (ROCm): canonical vs strip outputs must be BIT-EQUAL through mgemv
(unweighted per-slot form, the mr_body/splitk_t addressing dec_dot shares) and
the single-matrix multirow path, at the live shapes (GU K=2, down K=3 mcg) for
tpb in {1, 2}. Strip with a DIRECT core (EXL3_ROCM_GEMV_TILES=0) or the WMMA
body (EXL3_GEMV_WMMA=1, m>=2) must TORCH_CHECK-fail loud, never silently run.
"""

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.quant.exl3 import (
    TRELLIS_STRIP_CB,
    LinearEXL3,
    repack_trellis_strip,
    trellis_strip_enabled,
    unpack_trellis_strip,
)
from testlib.env import is_rocm
from testlib.exl3 import generator, rand_scale, rand_trellis
from testlib.moe import ptr_table


# ---------------------------------------------------------------------------
# CPU tripwire
# ---------------------------------------------------------------------------

def _tiles(t):
    return t.reshape(-1, t.shape[-1])


def _tile_hash_multiset(t):
    # order-independent fingerprint of the tile multiset
    h = _tiles(t).to(torch.int64)
    h = (h * 2654435761) % 1000003
    return torch.sort(h.sum(dim=1)).values


@pytest.mark.parametrize("kb, tn, K", [(5, 6, 2), (4, 8, 3), (1, 2, 2), (7, 4, 8)])
def test_repack_is_permutation_and_invertible(kb, tn, K):
    gen = generator(kb * 100 + tn + K)
    t = rand_trellis(kb * 16, tn * 16, K, gen)
    orig = t.clone()
    repack_trellis_strip(t)
    # pure permutation: same tile multiset, different byte order (when >1 colblock-kb pair)
    assert torch.equal(_tile_hash_multiset(t), _tile_hash_multiset(orig))
    if kb * tn > TRELLIS_STRIP_CB:
        assert not torch.equal(t.reshape(-1), orig.reshape(-1)), "repack was a no-op"
    # layout index: canonical tile (kb_i, tn_j) lands at the strip base the kernel computes
    w = t.shape[-1]
    flat = t.reshape(-1, w)
    for kb_i in range(kb):
        for tn_j in range(tn):
            pos = ((tn_j // TRELLIS_STRIP_CB) * kb + kb_i) * TRELLIS_STRIP_CB + tn_j % TRELLIS_STRIP_CB
            assert torch.equal(flat[pos], orig[kb_i, tn_j]), f"tile ({kb_i},{tn_j}) misplaced"
    # inverse restores byte-exactly
    unpack_trellis_strip(t)
    assert torch.equal(t, orig)


def test_repack_guards():
    gen = generator(1)
    odd_tn = rand_trellis(64, 48, 2, gen)                       # tn = 3, not divisible by CB
    with pytest.raises(AssertionError, match="tn % CB"):
        repack_trellis_strip(odd_tn)
    strided = rand_trellis(128, 128, 2, gen)[::2]
    with pytest.raises(AssertionError, match="contiguous"):
        repack_trellis_strip(strided)
    with pytest.raises(AssertionError, match="int16"):
        repack_trellis_strip(rand_trellis(64, 64, 2, gen).float())
    with pytest.raises(AssertionError, match="trellis"):
        repack_trellis_strip(rand_trellis(64, 64, 2, gen).reshape(-1))


def test_strip_env_default_off(monkeypatch):
    monkeypatch.delenv("EXL3_TRELLIS_STRIP", raising = False)
    assert trellis_strip_enabled() is False
    monkeypatch.setenv("EXL3_TRELLIS_STRIP", "0")
    assert trellis_strip_enabled() is False
    monkeypatch.setenv("EXL3_TRELLIS_STRIP", "1")
    assert trellis_strip_enabled() is True


def test_linear_strip_attr_and_reconstruct_gate():
    gen = generator(7)
    lin = LinearEXL3(
        config = None, in_features = 256, out_features = 256,
        suh = rand_scale(256, gen), svh = rand_scale(256, gen),
        trellis = rand_trellis(256, 256, 3, gen),
        mcg = True, mul1 = False, key = "strip-test",
    )
    assert lin.strip is False
    lin.strip = True
    # WP3: the fp16 reconstruct routes are strip-taught (GPU memcmp below); the
    # int8 reconstruct tier is NOT, and stays loud (raises before any ext call,
    # so this stays CPU-safe) and never int8-prefill eligible.
    with pytest.raises(RuntimeError, match="strip trellis reached"):
        lin.reconstruct_igemm_quantized(None, None, (0,), None)
    assert lin._int8_prefill_eligible() is False
    lin.strip = False
    # (canonical reconstruct itself needs a CUDA trellis -- ext.reconstruct
    # CUDAGuards -- and is covered by the GPU memcmp tests below)


# ---------------------------------------------------------------------------
# GPU memcmp (ROCm tiles cores)
# ---------------------------------------------------------------------------

def _experts(k, n, K, E, seed, device):
    gen = generator(seed)
    mats = []
    for _ in range(E):
        tr = rand_trellis(k, n, K, gen).to(device)
        tr_s = tr.clone()
        repack_trellis_strip(tr_s)
        mats.append((tr, tr_s, rand_scale(k, gen, device), rand_scale(n, gen, device)))
    return mats


@pytest.mark.parametrize("K, k, n", [(2, 1024, 1024), (3, 1024, 2048)])
@pytest.mark.parametrize("tpb", [1, 2])
@torch.inference_mode()
def test_mgemv_strip_memcmp(device, K, k, n, tpb, monkeypatch):
    if not is_rocm():
        pytest.skip("strip kernels are ROCm-only")
    monkeypatch.setenv("EXL3_GEMV_TILES_T", str(tpb))
    E = 4
    mats = _experts(k, n, K, E, K * 31 + tpb, device)
    gen = generator(99)
    x = (torch.randn(1, 1, k, generator = gen) * 0.3).half().to(device)
    a_had = torch.empty((E, 1, k), dtype = torch.half, device = device)
    suh_t = ptr_table([m[2] for m in mats], device)
    svh_t = ptr_table([m[3] for m in mats], device)

    def run(which):
        tr_t = ptr_table([m[which] for m in mats], device)
        out = torch.empty((E, 1, n), dtype = torch.half, device = device)
        ext.exl3_mgemm(x, tr_t, out, suh_t, a_had, svh_t, None, None,
                       K, -1, True, False, -1, -1, 0, strip = which == 1)
        torch.cuda.synchronize(device)
        return out

    canonical = run(0)
    stripped = run(1)
    assert torch.equal(canonical, stripped), "strip mgemv output differs from canonical"
    # the permutation is really exercised: strip bytes through the canonical core must NOT match
    tr_t = ptr_table([m[1] for m in mats], device)
    wrong = torch.empty((E, 1, n), dtype = torch.half, device = device)
    ext.exl3_mgemm(x, tr_t, wrong, suh_t, a_had, svh_t, None, None,
                   K, -1, True, False, -1, -1, 0, strip = False)
    torch.cuda.synchronize(device)
    assert not torch.equal(canonical, wrong), "strip repack had no effect on the mgemv read"


@pytest.mark.parametrize("K, k, n", [(2, 1024, 1024), (3, 1024, 2048)])
@pytest.mark.parametrize("m", [1, 4])
@torch.inference_mode()
def test_gemm_multirow_strip_memcmp(device, K, k, n, m, monkeypatch):
    if not is_rocm():
        pytest.skip("strip kernels are ROCm-only")
    gen = generator(K * 17 + m)
    tr = rand_trellis(k, n, K, gen).to(device)
    tr_s = tr.clone()
    repack_trellis_strip(tr_s)
    suh, svh = rand_scale(k, gen, device), rand_scale(n, gen, device)
    x = (torch.randn(m, k, generator = gen) * 0.3).half().to(device)
    xh = torch.empty_like(x)

    def run(t, strip):
        out = torch.empty((m, n), dtype = torch.float, device = device)
        ext.exl3_gemm(x, t, out, suh, xh, svh, -1, True, False, 0, strip)
        torch.cuda.synchronize(device)
        return out

    assert torch.equal(run(tr, False), run(tr_s, True)), "strip multirow output differs from canonical"


@torch.inference_mode()
def test_strip_direct_core_fails_loud(device, monkeypatch):
    if not is_rocm():
        pytest.skip("strip kernels are ROCm-only")
    monkeypatch.setenv("EXL3_ROCM_GEMV_TILES", "0")   # DIRECT core
    mats = _experts(256, 256, 3, 2, 5, device)
    x = (torch.randn(1, 1, 256) * 0.3).half().to(device)
    a_had = torch.empty((2, 1, 256), dtype = torch.half, device = device)
    out = torch.empty((2, 1, 256), dtype = torch.half, device = device)
    with pytest.raises(RuntimeError, match="TILES core"):
        ext.exl3_mgemm(x, ptr_table([m[1] for m in mats], device), out,
                       ptr_table([m[2] for m in mats], device), a_had,
                       ptr_table([m[3] for m in mats], device), None, None,
                       3, -1, True, False, -1, -1, 0, strip = True)
    tr, _, suh, svh = mats[0]
    tr_s = mats[0][1]
    xx = (torch.randn(4, 256) * 0.3).half().to(device)
    with pytest.raises(RuntimeError, match="strip"):
        ext.exl3_gemm(xx, tr_s, torch.empty((4, 256), dtype = torch.float, device = device),
                      suh, torch.empty_like(xx), svh, -1, True, False, 0, True)
    torch.cuda.synchronize(device)   # device still healthy after the loud failures


@torch.inference_mode()
def test_strip_wmma_body_fails_loud(device, monkeypatch):
    if not is_rocm():
        pytest.skip("strip kernels are ROCm-only")
    monkeypatch.setenv("EXL3_GEMV_WMMA", "1")
    gen = generator(11)
    tr_s = rand_trellis(256, 256, 3, gen).to(device)
    repack_trellis_strip(tr_s)
    suh, svh = rand_scale(256, gen, device), rand_scale(256, gen, device)
    x = (torch.randn(4, 256, generator = gen) * 0.3).half().to(device)
    with pytest.raises(RuntimeError, match="WMMA body"):
        ext.exl3_gemm(x, tr_s, torch.empty((4, 256), dtype = torch.float, device = device),
                      suh, torch.empty_like(x), svh, -1, True, False, 0, True)
    torch.cuda.synchronize(device)


# ---------------------------------------------------------------------------
# WP3: reconstruct kernels (single / had-fused / batched) strip memcmp
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("K, k, n", [(2, 512, 512), (3, 512, 1024)])
@pytest.mark.parametrize("mcg", [False, True])
@torch.inference_mode()
def test_reconstruct_strip_memcmp(device, K, k, n, mcg):
    if not is_rocm():
        pytest.skip("strip kernels are ROCm-only")
    gen = generator(K * 41 + (3 if mcg else 0))
    tr = rand_trellis(k, n, K, gen).to(device)
    tr_s = tr.clone()
    repack_trellis_strip(tr_s)
    suh, svh = rand_scale(k, gen, device), rand_scale(n, gen, device)
    tk = k // 16

    def run_recon(t, strip):
        w = torch.empty((k, n), dtype = torch.half, device = device)
        ext.reconstruct(w, t, K, mcg, False, strip = strip, tk = tk)
        torch.cuda.synchronize(device)
        return w

    def run_had(t, strip):
        w = torch.empty((k, n), dtype = torch.half, device = device)
        ext.reconstruct_had_slice(w, t, suh, svh, K, mcg, False, 0, strip = strip, tk = tk)
        torch.cuda.synchronize(device)
        return w

    def run_slice(t, strip):
        w = torch.empty((k, 256), dtype = torch.half, device = device)
        ext.reconstruct_slice(w, t, K, mcg, False, 256, strip = strip, tk = tk)
        torch.cuda.synchronize(device)
        return w

    assert torch.equal(run_recon(tr, False), run_recon(tr_s, True)), "strip reconstruct differs"
    assert torch.equal(run_had(tr, False), run_had(tr_s, True)), "strip reconstruct_had differs"
    assert torch.equal(run_slice(tr, False), run_slice(tr_s, True)), "strip reconstruct_slice differs"
    # sanity: strip bytes through the canonical kernel must NOT match
    assert not torch.equal(run_recon(tr, False), run_recon(tr_s, False))


@pytest.mark.parametrize("K, k, n", [(2, 512, 512), (3, 256, 512)])
@torch.inference_mode()
def test_reconstruct_batch_strip_memcmp(device, K, k, n):
    if not is_rocm():
        pytest.skip("strip kernels are ROCm-only")
    B = 3
    mats = _experts(k, n, K, B, K * 53, device)
    tk = k // 16

    def run_batch(which, strip):
        tr_t = ptr_table([m[which] for m in mats], device)
        w = torch.empty((B, k, n), dtype = torch.half, device = device)
        ext.reconstruct_batch(w, tr_t, K, True, False, strip = strip, tk = tk)
        torch.cuda.synchronize(device)
        return w

    def run_had_batch(which, strip):
        tr_t = ptr_table([m[which] for m in mats], device)
        suh_t = ptr_table([m[2] for m in mats], device)
        svh_t = ptr_table([m[3] for m in mats], device)
        w = torch.empty((B, k, n), dtype = torch.half, device = device)
        ext.reconstruct_had_batch(w, tr_t, suh_t, svh_t, K, True, False, strip = strip, tk = tk)
        torch.cuda.synchronize(device)
        return w

    assert torch.equal(run_batch(0, False), run_batch(1, True)), "strip reconstruct_batch differs"
    assert torch.equal(run_had_batch(0, False), run_had_batch(1, True)), "strip reconstruct_had_batch differs"


# ---------------------------------------------------------------------------
# WP4: BC_LinearEXL3 dense rows > 8 route through the strip tiles core (<=8 chunks)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("K, k, n", [(2, 1024, 1024), (3, 1024, 2048)])
@pytest.mark.parametrize("m", [9, 12, 20])
@torch.inference_mode()
def test_gemm_strip_dense_wide_memcmp(device, K, k, n, m, monkeypatch):
    if not is_rocm():
        pytest.skip("strip kernels are ROCm-only")
    gen = generator(K * 61 + m)
    tr = rand_trellis(k, n, K, gen).to(device)
    tr_s = tr.clone()
    repack_trellis_strip(tr_s)
    suh, svh = rand_scale(k, gen, device), rand_scale(n, gen, device)
    x = (torch.randn(m, k, generator = gen) * 0.3).half().to(device)

    def run(t, strip, xx):
        out = torch.empty((xx.shape[0], n), dtype = torch.float, device = device)
        ext.exl3_gemm(xx, t, out, suh, torch.empty_like(xx), svh, -1, True, False, 0, strip)
        torch.cuda.synchronize(device)
        return out

    wide = run(tr_s, True, x)
    # the wide call chunks internally at 8 rows: rows must be bit-identical to
    # the same <=8-row strip calls, and to the canonical route on the first chunk
    parts = torch.cat([run(tr_s, True, x[:8]), run(tr_s, True, x[8:])], 0)
    assert torch.equal(wide, parts), "strip wide dense differs from its <=8-row chunks"
    assert torch.equal(wide[:8], run(tr, False, x[:8])), "strip wide first chunk differs from canonical"

    # WMMA env on: m <= 8 stays loud (WP2 test), but the wide strip route bypasses
    # the WMMA body via chunking and must still match bit-for-bit
    monkeypatch.setenv("EXL3_GEMV_WMMA", "1")
    assert torch.equal(run(tr_s, True, x), wide), "strip wide under WMMA env differs"

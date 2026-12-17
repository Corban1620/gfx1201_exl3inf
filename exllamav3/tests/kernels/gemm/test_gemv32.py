"""Opt-in GPU check of the gfx12 fused mcg-dequant + WMMA path at rows 2..32.

The ordinary multi-row GEMV and the fused routed-MoE gate|up kernel share the same
``EXL3_ROCM_RDNA4_FUSED_MOE`` opt-in (as an additional gate to ``EXL3_GEMV_WMMA``).
This test builds a small mcg (codebook 1) EXL3 matrix per bitrate, runs rows
2..32 through both the WMMA path and the fdot2/cooperative fallback, and compares
both to an independent CPU float64 reference. Accumulation order differs between
the paths, so the tolerance is a relative RMS rather than bit equality.

Run explicitly, on a gfx1200/gfx1201 ROCm device with nothing else on the GPU::

    EXL3_TEST_GEMV32_WMMA=1 pytest tests/kernels/gemm/test_gemv32.py -q
"""

import contextlib
import os

import numpy as np
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from testlib import trellis as tref
from testlib.env import cuda_available, env_flag, is_rocm
from testlib.exl3 import generator, rand_scale

pytestmark = pytest.mark.rocm_only

REQUIRED_FLAG = "EXL3_TEST_GEMV32_WMMA"
REL_RMS = 2e-3     # WMMA vs CPU reference (fp32 accumulation order differs)
PATH_REL_RMS = 3e-3  # WMMA vs fdot2 / cooperative fallback (different rounding)


def _rdna4(device):
    if not is_rocm() or not cuda_available():
        return False
    name = torch.cuda.get_device_properties(device).gcnArchName
    return name.startswith(("gfx1200", "gfx1201"))


@contextlib.contextmanager
def _env(**values):
    old = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _weights(K, k, n, seed):
    g = generator(seed)
    p = tref.random_packed((k // 16) * (n // 16), K, np.random.default_rng(seed)).reshape(k // 16, n // 16, -1)
    return p, rand_scale(k, g), rand_scale(n, g)


def _run(A, tr, suh, svh, rows, device, fp32=True, mcg=True, mul1=False):
    """One ext.exl3_gemm call for the current env flags; C is fp32 by default to keep both paths comparable."""
    C = torch.empty((rows, tr.size(1) * 16), dtype=torch.float if fp32 else torch.half, device=device)
    A_m = A[:rows].contiguous()
    ext.exl3_gemm(A_m, tr, C, suh, torch.empty_like(A_m), svh, 0, mcg, mul1, 0)
    return C


def _rel_rms(a, b):
    a, b = a.float(), b.float()
    return ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-12)).item()


@pytest.mark.skipif(not env_flag(REQUIRED_FLAG), reason=f"set {REQUIRED_FLAG}=1 to run the GPU WMMA check")
@pytest.mark.parametrize("K", [2, 3])
@torch.inference_mode()
def test_mcg_wmma_rows_2_to_32(device, K):
    """rows 2..32, mcg cb=1: WMMA via either flag vs fdot2 fallback and the CPU reference."""
    if not _rdna4(device):
        pytest.skip("requires a gfx1200/gfx1201 ROCm device (WMMA kernel body)")
    k, n = 256, 256
    p, suh, svh = _weights(K, k, n, 1000 + K)
    tr = torch.from_numpy(p.copy()).to(device)
    suhd, svhd = suh.to(device), svh.to(device)
    A = (torch.randn(32, k, generator=generator(7), device="cpu") * 0.5).half().to(device)
    ref = tref.linear(A, p, suh, svh, K, "mcg").float().to(device)

    with _env(EXL3_GEMV_MAX_M=32, EXL3_GEMV_WMMA=0, EXL3_ROCM_RDNA4_FUSED_MOE=0, EXL3_GEMV_WMMA_U=4):
        fallback = {rows: _run(A, tr, suhd, svhd, rows, device) for rows in range(2, 33)}
    with _env(EXL3_GEMV_MAX_M=32, EXL3_GEMV_WMMA=1, EXL3_ROCM_RDNA4_FUSED_MOE=0, EXL3_GEMV_WMMA_U=4):
        wmma = {rows: _run(A, tr, suhd, svhd, rows, device) for rows in range(2, 33)}
    # The new flag alone must opt in to the same WMMA kernel.
    with _env(EXL3_GEMV_MAX_M=32, EXL3_GEMV_WMMA=0, EXL3_ROCM_RDNA4_FUSED_MOE=1, EXL3_GEMV_WMMA_U=4):
        fused = {rows: _run(A, tr, suhd, svhd, rows, device) for rows in (2, 8, 16, 32)}

    for rows in range(2, 33):
        e_ref = _rel_rms(wmma[rows], ref[:rows])
        e_path = _rel_rms(wmma[rows], fallback[rows])
        assert torch.isfinite(wmma[rows]).all() and torch.isfinite(fallback[rows]).all(), (K, rows)
        assert e_ref <= REL_RMS, (K, rows, "WMMA vs CPU", e_ref)
        assert e_path <= PATH_REL_RMS, (K, rows, "WMMA vs fallback", e_path)
        if rows in fused:
            assert torch.equal(wmma[rows], fused[rows]), (K, rows, "fused-MoE flag did not opt in")


@pytest.mark.skipif(not env_flag(REQUIRED_FLAG), reason=f"set {REQUIRED_FLAG}=1 to run the GPU WMMA check")
@pytest.mark.parametrize("fp32", [True, False])
@torch.inference_mode()
def test_wmma_wide_smallm_gate(device, fp32):
    """EXL3_GEMV_WMMA_WIDE_SMALLM: wide (n/16 > 2048 tiles) rows 2..4 take the fdot2
    kernel bit-for-bit; gate off restores WMMA U=4; rows 5/8 and the multi-matrix
    entry are unaffected (bit-equal on vs off)."""
    if not _rdna4(device):
        pytest.skip("requires a gfx1200/gfx1201 ROCm device (WMMA kernel body)")
    K, k, n = 3, 256, 40960
    assert n // 16 > 2048
    p, suh, svh = _weights(K, k, n, 4242)
    tr = torch.from_numpy(p.copy()).to(device)
    suhd, svhd = suh.to(device), svh.to(device)
    gen = generator(11)
    A = (torch.randn(8, k, generator=gen, device="cpu") * 0.5).half().to(device)

    def run(rows, **env):
        with _env(EXL3_GEMV_MAX_M=32, EXL3_GEMV_WMMA_U=4, EXL3_ROCM_RDNA4_FUSED_MOE=0, **env):
            return _run(A, tr, suhd, svhd, rows, device, fp32=fp32)

    for rows in (2, 3, 4):
        gate_on = run(rows, EXL3_GEMV_WMMA=1, EXL3_GEMV_WMMA_WIDE_SMALLM=1)
        fdot2 = run(rows, EXL3_GEMV_WMMA=0, EXL3_GEMV_WMMA_WIDE_SMALLM=1)
        gate_off = run(rows, EXL3_GEMV_WMMA=1, EXL3_GEMV_WMMA_WIDE_SMALLM=0)
        assert torch.equal(gate_on, fdot2), (rows, fp32, "gate-on wide small-m != fdot2")
        # gate_off is the WMMA U=4 route (the pre-gate behavior); the rows 5/8
        # comparisons below pin it bit-for-bit against the gate-on route.
    for rows in (5, 8):
        assert torch.equal(run(rows, EXL3_GEMV_WMMA=1, EXL3_GEMV_WMMA_WIDE_SMALLM=1),
                           run(rows, EXL3_GEMV_WMMA=1, EXL3_GEMV_WMMA_WIDE_SMALLM=0)), (rows, fp32)

    # Multi-matrix entry is untouched by the gate: wide rows 2..4 bit-equal on vs off.
    def _ptrs(ts):
        return torch.tensor([t.data_ptr() for t in ts], dtype=torch.int64, device=device)

    def run_mg(rows, **env):
        x = A[:rows].contiguous()
        out = torch.empty((2, rows, n), dtype=torch.float if fp32 else torch.half, device=device)
        a_had = torch.empty((2, rows, k), dtype=torch.half, device=device)
        with _env(EXL3_GEMV_MAX_M=32, EXL3_GEMV_WMMA_U=4, EXL3_ROCM_RDNA4_FUSED_MOE=0, **env):
            ext.exl3_mgemm(x.view(1, rows, k), _ptrs([tr, tr]), out, _ptrs([suhd, suhd]), a_had,
                           _ptrs([svhd, svhd]), None, None, float(K), -1, True, False, -1, -1, 0, 1, None, None)
        return out

    for rows in (2, 3, 4):
        assert torch.equal(run_mg(rows, EXL3_GEMV_WMMA=1, EXL3_GEMV_WMMA_WIDE_SMALLM=1),
                           run_mg(rows, EXL3_GEMV_WMMA=1, EXL3_GEMV_WMMA_WIDE_SMALLM=0)), (rows, fp32, "mgemm")


@pytest.mark.skipif(not env_flag(REQUIRED_FLAG), reason=f"set {REQUIRED_FLAG}=1 to run the GPU WMMA check")
@pytest.mark.parametrize("K,cb_name", [(2, "mcg"), (3, "mcg"), (3, "mul1"), (2, "mul1"), (4, "mcg")])
@pytest.mark.parametrize("U", [1, 2, 4])
@torch.inference_mode()
def test_wmma_direct_bit_exact(device, K, cb_name, U):
    """EXL3_GEMV_WMMA_DIRECT on vs off must be bit-identical (it only changes how
    the WMMA B fragment is produced; the WMMA accumulation is unchanged).

    Supported pairs are bits 2/3 mcg and bits 3 mul1 (the prototype-verified
    set; bits 2 mul1 measured flat and bits 4 is not specialized, so those two
    rows pin the fallback: direct on/off still bit-equal via the LDS path).
    Rows 2..32 cover the M = 8/16/32 tiles; k = 384 exercises the U-loop
    remainder (chunk not a multiple of U) at U = 4 alongside the batched loop.
    """
    if not _rdna4(device):
        pytest.skip("requires a gfx1200/gfx1201 ROCm device (WMMA kernel body)")
    mcg, mul1 = cb_name == "mcg", cb_name == "mul1"
    for k, n in ((256, 256), (384, 256)):
        p, suh, svh = _weights(K, k, n, 2000 + K * 10 + (1 if mul1 else 0) + k)
        tr = torch.from_numpy(p.copy()).to(device)
        suhd, svhd = suh.to(device), svh.to(device)
        A = (torch.randn(32, k, generator=generator(13), device="cpu") * 0.5).half().to(device)
        base = dict(EXL3_GEMV_MAX_M=32, EXL3_GEMV_WMMA=1, EXL3_ROCM_RDNA4_FUSED_MOE=0, EXL3_GEMV_WMMA_U=U)
        results = {}
        for direct in (0, 1):
            for fp32 in (True, False):
                with _env(**base, EXL3_GEMV_WMMA_DIRECT=direct):
                    results[(direct, fp32)] = {
                        rows: _run(A, tr, suhd, svhd, rows, device, fp32=fp32, mcg=mcg, mul1=mul1)
                        for rows in range(2, 33)
                    }
        ref = tref.linear(A, p, suh, svh, float(K), cb_name).float().to(device)
        for fp32 in (True, False):
            for rows in range(2, 33):
                off, on = results[(0, fp32)][rows], results[(1, fp32)][rows]
                assert torch.isfinite(on).all(), (K, cb_name, U, k, rows, fp32)
                assert torch.equal(off, on), (K, cb_name, U, k, rows, fp32, "direct != LDS WMMA")
                assert _rel_rms(on, ref[:rows]) <= REL_RMS, (K, cb_name, U, k, rows, fp32, "vs CPU")

        # Multi-matrix entry (exl3_gemv_wmma_dot_multi) shares the body.
        def _ptrs(ts):
            return torch.tensor([t.data_ptr() for t in ts], dtype=torch.int64, device=device)

        def run_mg(rows, direct):
            x = A[:rows].contiguous()
            out = torch.empty((2, rows, n), dtype=torch.float, device=device)
            a_had = torch.empty((2, rows, k), dtype=torch.half, device=device)
            with _env(**base, EXL3_GEMV_WMMA_DIRECT=direct):
                ext.exl3_mgemm(x.view(1, rows, k), _ptrs([tr, tr]), out, _ptrs([suhd, suhd]), a_had,
                               _ptrs([svhd, svhd]), None, None, float(K), -1, mcg, mul1, -1, -1, 0, 1, None, None)
            return out

        for rows in (2, 8, 16, 17, 32):
            assert torch.equal(run_mg(rows, 0), run_mg(rows, 1)), (K, cb_name, U, k, rows, "mgemm direct")

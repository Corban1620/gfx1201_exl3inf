"""
mcg codebook CPU decode: the AVX2 kernel must reproduce the scalar mcg float GEMV.

mcg_tiles_avx2 decodes 8 trellis states at a time (SIMD multiply/mask/xor, fp16->float,
fp16 re-round, add) and does each 16-column dot product in two __m256 accumulators. Both
the scalar and AVX2 mcg tiers use fp32 activations, so their outputs are directly
comparable; unlike mul1 they are not affected by int8 quantization. Each tier is run in
its own child process because EXL3_MOE_CPU_MAX_ISA is read once at extension load.
"""

import pytest
import torch

from testlib.exl3 import generator, rand_scale, rand_trellis
from testlib.moe_cpu import run_per_tier, supported_tiers

pytestmark = pytest.mark.nogpu

H, I, E, TOPK = 128, 128, 2, 2
ROWS = 4
SEL = [[0, 1], [1, 0], [0, 0], [1, 1]]


def _mcg_forward(K, seed):
    """Run one mcg layer at the tier selected by EXL3_MOE_CPU_MAX_ISA in this child"""
    from exllamav3.ext import exllamav3_ext as ext

    gen = generator(seed)

    def linear(k, n):
        return rand_trellis(k, n, K, gen), rand_scale(k, gen), rand_scale(n, gen)

    ex = {
        "g": [linear(H, I) for _ in range(E)],
        "u": [linear(H, I) for _ in range(E)],
        "d": [linear(I, H) for _ in range(E)],
    }
    lists = []
    for p in ("g", "u", "d"):
        lists += [[e[0].contiguous() for e in ex[p]],
                  [e[1].contiguous() for e in ex[p]],
                  [e[2].contiguous() for e in ex[p]]]
    # codebook 2 = mcg; native (unswizzled) trellis, no biases, gated SiLU
    handle = ext.exl3_moe_cpu_make_layer(*lists, [], [], [], 0, 0.0, 0.0, 0, 2)
    try:
        gen2 = generator(seed + 1)
        x = (torch.randn(ROWS, H, generator=gen2) * 0.05).half()
        sel = torch.tensor(SEL, dtype=torch.long)
        w = (torch.rand(ROWS, TOPK, generator=gen2) * 0.5 + 0.5).half()
        out = torch.empty((ROWS, H), dtype=torch.float32)
        ext.exl3_moe_cpu_forward(handle, x.contiguous(), sel.contiguous(), w.contiguous(), out, 1)
        return out
    finally:
        ext.exl3_moe_cpu_free_layer(handle)


@pytest.mark.parametrize("K", [1, 2, 3, 4, 5, 6, 7, 8])
def test_mcg_avx2_matches_scalar(K):
    if "avx2" not in supported_tiers():
        pytest.skip("no AVX2 tier on this host")
    outs = run_per_tier(_mcg_forward, K, 2000 + K, tiers=("scalar", "avx2"))
    scalar, avx2 = outs["scalar"], outs["avx2"]
    assert torch.isfinite(avx2).all() and scalar.abs().max() > 0
    # bit-close (FMA contraction aside), far inside the mcg tier test's 0.05 tolerance
    err = ((scalar - avx2).norm(dim=1) / (scalar.norm(dim=1) + 1e-12)).max().item()
    assert err < 0.001, f"K={K} mcg avx2-vs-scalar row error {err}"

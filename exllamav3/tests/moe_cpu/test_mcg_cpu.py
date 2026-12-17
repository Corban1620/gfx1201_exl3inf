"""
mcg codebook on the CPU expert-offload path: exl3_moe_cpu_make_layer's trailing codebook=2.

The offload layer path passes one codebook per layer to the kernel; an mcg layer must load in
native (unswizzled) trellis order and produce the same expert MLP as the independent trellis reference
(tests/testlib/trellis.py: decode(..., 'mcg') + dense dequant). Integer rates K=2 and K=3,
gated SiLU experts, no biases. The scalar ISA tier is used because its fp32 activation path is
the one the pure-CPU reference models; int8 tier rounding is covered by the mul1 tier tests.
"""

import pytest
import torch
import torch.nn.functional as F

from testlib import trellis
from testlib.exl3 import generator, rand_scale, rand_trellis
from testlib.moe_cpu import run_per_tier

pytestmark = pytest.mark.nogpu

H, I, E, TOPK = 128, 128, 2, 2
ROWS = 4
SEL = [[0, 1], [1, 0], [0, 0], [1, 1]]
REL_TOL = 0.05   # int8 activation quantization in the scalar tier, not codebook accuracy


def _random_experts(K, seed):
    """One small random mcg expert set (gate/up/down, no biases)"""
    gen = generator(seed)

    def linear(k, n):
        return (rand_trellis(k, n, K, gen), rand_scale(k, gen), rand_scale(n, gen))

    return {
        "g": [linear(H, I) for _ in range(E)],
        "u": [linear(H, I) for _ in range(E)],
        "d": [linear(I, H) for _ in range(E)],
    }


def _mcg_forward_case(K, seed):
    """(CPU kernel output, pure-CPU trellis reference) for one mcg layer; runs in a child process"""
    from exllamav3.ext import exllamav3_ext as ext

    ex = _random_experts(K, seed)
    lists = []
    for p in ("g", "u", "d"):
        lists += [[e[0].contiguous() for e in ex[p]],
                  [e[1].contiguous() for e in ex[p]],
                  [e[2].contiguous() for e in ex[p]]]
    # Trailing codebook argument: 2 = mcg (3 = mul1, the default). Native trellis layout: mcg
    # is not swizzled in the offload worker, so pass swizzle = 0 here too.
    handle = ext.exl3_moe_cpu_make_layer(*lists, [], [], [], 0, 0.0, 0.0, 0, 2)
    try:
        gen = generator(seed + 1)
        x = (torch.randn(ROWS, H, generator = gen) * 0.05).half()
        sel = torch.tensor(SEL, dtype = torch.long)
        w = (torch.rand(ROWS, TOPK, generator = gen) * 0.5 + 0.5).half()
        out = torch.empty((ROWS, H), dtype = torch.float32)
        ext.exl3_moe_cpu_forward(handle, x.contiguous(), sel.contiguous(), w.contiguous(), out, 1)

        ref = torch.zeros((ROWS, H), dtype = torch.float64)
        for t in range(ROWS):
            for j in range(TOPK):
                e = int(sel[t, j])
                g = trellis.linear(x[t : t + 1], *ex["g"][e], K, "mcg")
                u = trellis.linear(x[t : t + 1], *ex["u"][e], K, "mcg")
                act = F.silu(g) * u          # activation 0 with act_limit = 0
                d = trellis.linear(act, *ex["d"][e], K, "mcg")
                ref[t] += float(w[t, j]) * d[0]
        return out, ref.float()
    finally:
        ext.exl3_moe_cpu_free_layer(handle)


@pytest.mark.parametrize("K", [2, 3])
def test_mcg_cpu_forward_matches_trellis_reference(K):
    # The ISA cap is read once at static init, so force the scalar tier in a child process
    outs = run_per_tier(_mcg_forward_case, K, 1000 + K, tiers = ("scalar",))
    got, ref = outs["scalar"]
    assert torch.isfinite(got).all() and ref.abs().max() > 0
    err = ((got - ref).norm(dim = 1) / (ref.norm(dim = 1) + 1e-12)).max().item()
    assert err < REL_TOL, f"K={K} mcg: row error {err}"

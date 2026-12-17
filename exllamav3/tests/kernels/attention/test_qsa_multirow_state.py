"""
Synthetic checks for the opt-in multirow QSA decode selection pieces: the device state fill
(pool-unit bounds from per-job cache seqlens), the MULTIROW fewq scorer and the MULTIROW pool
expand. Each is compared to the same kernel run one job at a time with scalar state, which is
the eager Python path's form. Exact equality is expected: the top-k total order (score
descending, index ascending) is unchanged.
"""

import pytest
import torch

PAGE_POOLS = 64      # pools per page (PAGE_SIZE / compress_ratio in the real model)
POOLS = 128
H_I, D_I = 4, 32
CR = 4
SEL = 8
KP = 32
K_PAD = -(-(SEL * CR + CR - 1) // 32) * 32


@pytest.mark.parametrize("bsz", [2, 4, 6, 8])
@torch.inference_mode()
def test_state_and_selection_match_single_job(bsz, device):
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.attention_fn.dsa_triton import _dsa_indexer_fewq_kernel, _dsa_pool_expand_kernel
    from exllamav3.modules.attention_fn.qsa_triton import _qsa_decode_state_kernel

    seqlens = [1024 + 137 * i for i in range(bsz)]         # distinct jobs
    cache_seqlens = torch.tensor(seqlens, dtype = torch.int32, device = device)
    t_scan = (max(seqlens) + 1) // CR
    state = torch.empty((3, 8), dtype = torch.int32, device = device)

    # Device fill, including the token -> POOL conversion for the causal bound
    _qsa_decode_state_kernel[(1,)](
        cache_seqlens, state[0], state[1], state[2], t_scan,
        BSZ = bsz, Q_LEN = 1, CR = CR, STRIDE = 8, num_warps = 1,
    )
    assert torch.equal(state[0, :bsz], torch.full((bsz,), t_scan, dtype = torch.int32, device = device))
    assert torch.equal(state[1, :bsz], cache_seqlens)
    assert torch.equal(state[2, :bsz], ((cache_seqlens + 1) // CR).int())

    # Paged pool plane, one page pair per job; random q/keys are enough for an exact
    # path-vs-path comparison (both sides read the same values)
    g = torch.Generator().manual_seed(11)
    q = (torch.randn(bsz, H_I, D_I, generator = g) * 0.3).half().to(device)
    w = torch.ones((bsz, H_I), dtype = torch.half, device = device)
    npr = -(-POOLS // PAGE_POOLS)
    bt = (torch.arange(npr, dtype = torch.int32).unsqueeze(0) +
          torch.arange(bsz, dtype = torch.int32).unsqueeze(1) * npr).to(device)
    pool = (torch.randn(npr * bsz * PAGE_POOLS, D_I, generator = g) * 0.3).half().to(device)
    scale = D_I ** -0.5 * H_I ** -0.5
    consts = dict(H_i = H_I, H_pad = max(16, 1 << (H_I - 1).bit_length()), D_i = D_I,
                  S_stride = POOLS, compress_rate = CR, scale = scale, BLOCK_N = 128,
                  EPP = PAGE_POOLS, DEBUG_BOUNDS = 0, DEBUG_PAGES = 0)

    scores = torch.full((bsz, POOLS), -float("inf"), dtype = torch.half, device = device)
    _dsa_indexer_fewq_kernel[(bsz, POOLS // 128)](
        q, w, pool, scores, state[0], bsz, state[1], state[2], bt, npr,
        SEQ = 1, MULTIROW = 1, **consts, num_warps = 8, num_stages = 2,
    )
    ref_scores = torch.full((bsz, POOLS), -float("inf"), dtype = torch.half, device = device)
    for j, sl in enumerate(seqlens):
        bound = (sl + 1) // CR
        _dsa_indexer_fewq_kernel[(1, POOLS // 128)](
            q[j:j + 1], w[j:j + 1], pool, ref_scores[j:j + 1], bound, 1, sl, bound,
            bt[j:j + 1], 0, SEQ = 1, MULTIROW = 0, **consts, num_warps = 8, num_stages = 2,
        )
    assert torch.equal(scores, ref_scores), "MULTIROW fewq scores differ from the single-job path"

    idx = torch.empty((bsz, KP), dtype = torch.int32, device = device)
    ext.dsa_topk(scores, idx, SEL, None, 0)
    ref_idx = torch.empty((bsz, KP), dtype = torch.int32, device = device)
    for j in range(bsz):
        ext.dsa_topk(ref_scores[j:j + 1], ref_idx[j:j + 1], SEL, None, 0)
    assert torch.equal(idx, ref_idx), "MULTIROW selected pool ids differ from the single-job path"

    out = torch.full((bsz, K_PAD), -1, dtype = torch.int32, device = device)
    _dsa_pool_expand_kernel[(bsz, 1)](
        idx, out, state[1], P = CR, SEL = SEL, K_pad = K_PAD, KP_pool = KP, TAIL = 1,
        SEQ = 1, MULTIROW = 1, BLOCK = 256, num_warps = 4,
    )
    ref_out = torch.full((bsz, K_PAD), -1, dtype = torch.int32, device = device)
    for j, sl in enumerate(seqlens):
        _dsa_pool_expand_kernel[(1, 1)](
            idx[j:j + 1], ref_out[j:j + 1], sl, P = CR, SEL = SEL, K_pad = K_PAD,
            KP_pool = KP, TAIL = 1, SEQ = 1, MULTIROW = 0, BLOCK = 256, num_warps = 4,
        )
    assert torch.equal(out, ref_out), "MULTIROW expanded indices differ from the single-job path"

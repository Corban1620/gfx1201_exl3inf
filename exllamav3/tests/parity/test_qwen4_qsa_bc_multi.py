"""
Opt-in fused multirow QSA sparse decode (EXL3_QSA_BC_MULTI) against the eager Python path.

A single QSA attention module is driven through chunked prefill (per job, so each job has a
different cache length), then several decode steps with bsz 2/4/6/8. Every step runs twice on
identical pre-step state, eager first (BC disabled) then BC with the flag on; the plane and cache
writes are idempotent at the same positions. Checked: the attention output, the exact expanded
index rows (score-descending / index-ascending top-k order), flag-off fallback, and the
q_len > 1 fallback to eager. Both the first (eager C++) BC call and graph capture + replay are
exercised by the repeated decode steps.

Use the 4-layer quantized stub (registry role qwen4-exp-stub) when present. Alternatively point
EXL3_QSA_MULTI_MODEL at any quantized Qwen4 checkpoint to run the same test on a real layer.
"""

import os

import pytest
import torch

from testlib.parity import Gate, mutated

MAX_TOKENS = 4096
START = [2200 + 137 * i for i in range(8)]
STEPS = 4
CHUNK = 256


@pytest.fixture(scope = "module")
def setup(model_registry, device):
    from exllamav3 import Config, Model
    from exllamav3.modules import Attention

    path = os.environ.get("EXL3_QSA_MULTI_MODEL")
    if not path:
        entry = model_registry.get("qwen4-exp-stub")
        if not entry.available:
            pytest.skip("test model 'qwen4-exp-stub' not available (set EXL3_QSA_MULTI_MODEL)")
        path = entry.path
    config = Config.from_directory(path)
    model = Model.from_config(config)
    attn = next((m for module in model.modules for m in module
                 if isinstance(m, Attention) and m.qsa_indexer is not None), None)
    assert attn is not None, "no QSA attention module found"
    config.stc.begin_deferred_load()
    attn.load(device)
    config.stc.end_deferred_load()
    config.stc.close()
    yield config, attn
    attn.unload()


@pytest.fixture(scope = "module")
def cache_layers():
    # Keep layers alive: BCAttn instances are keyed by id(layer), which can otherwise be
    # recycled between parametrized cases and reuse a graph bound to another cache
    layers = []
    yield layers


def _cache(setup, device, cache_layers, cache):
    from exllamav3.cache.qsa import CacheLayer_qsa, CacheLayer_qsa_quant
    config, attn = setup
    if cache == "fp16":
        layer = CacheLayer_qsa(config, attn, cache_id = 0, max_num_tokens = MAX_TOKENS * 8)
    else:
        layer = CacheLayer_qsa_quant(config, attn, cache_id = 0, max_num_tokens = MAX_TOKENS * 8,
                                     k_bits = 8, v_bits = 8)
    layer.alloc(device)
    plain = (layer.k, layer.v) if cache == "fp16" else (layer.qk, layer.qv, layer.sk, layer.sv)
    # The gather may touch pages that prefill never wrote; make those deterministic
    with torch.no_grad():
        for t in (*plain, layer.raw_k, layer.pooled):
            t.zero_()
    cache_layers.append(layer)
    return layer


def _block_table(bsz, device):
    from exllamav3.constants import PAGE_SIZE
    npr = MAX_TOKENS // PAGE_SIZE
    return (torch.arange(npr, dtype = torch.int32).unsqueeze(0) +
            torch.arange(bsz, dtype = torch.int32).unsqueeze(1) * npr).to(device)


def _params(layer, bt, seqlens, device):
    return {
        "attn_mode": "flash_attn",
        "cache": layer,
        "block_table": bt,
        "cache_seqlens": torch.tensor(seqlens, dtype = torch.int32),
        "positions": torch.tensor(seqlens, dtype = torch.int32, device = device),
        "causal": True,
        "batch_shape": (len(seqlens), MAX_TOKENS),
    }


def _prefill(attn, layer, bt, seqlens, device):
    g = torch.Generator().manual_seed(13)
    for job, seqlen in enumerate(seqlens):
        for t in range(0, seqlen, CHUNK):
            n = min(CHUNK, seqlen - t)
            x = (torch.randn(1, n, attn.hidden_size, generator = g) * 0.2).half().to(device)
            p = _params(layer, bt[job:job + 1], [t], device)
            p.pop("positions")
            p["position_ids"] = torch.arange(t, t + n, dtype = torch.int32, device = device).unsqueeze(0)
            attn.forward(x, p)


@pytest.mark.parametrize("cache", ["q8", "fp16"])
@pytest.mark.parametrize("bsz", [2, 4, 6, 8])
@torch.inference_mode()
def test_multirow_matches_eager(setup, device, cache_layers, bsz, cache):
    import exllamav3.modules.attn as attn_mod
    import exllamav3.modules.attention_fn.bc_attn as bc_mod
    from exllamav3.util.tensor import g_tensor_cache

    config, attn = setup
    idx = attn.qsa_indexer
    layer = _cache(setup, device, cache_layers, cache)
    bt = _block_table(bsz, device)
    starts = START[:bsz]
    _prefill(attn, layer, bt, starts, device)

    k_pad = idx.k_pad()
    g = torch.Generator().manual_seed(29)
    errs, exact_indices, exact_flag_off = [], [], []

    def eager(x, seqlens):
        with mutated([attn_mod], "_bc_attn_enable", False):
            return attn.forward(x, _params(layer, bt, seqlens, device)).clone()

    for step in range(STEPS):
        seqlens = [s + step for s in starts]
        x = (torch.randn(bsz, 1, attn.hidden_size, generator = g) * 0.3).half().to(device)
        o_eager = eager(x, seqlens)
        # Flag off: batched sparse steps keep the eager path, unchanged
        with mutated([bc_mod], "qsa_bc_multi", False):
            o_off = attn.forward(x, _params(layer, bt, seqlens, device))
        exact_flag_off.append(torch.equal(o_off, o_eager))
        with mutated([bc_mod], "qsa_bc_multi", True):
            o_bc = attn.forward(x, _params(layer, bt, seqlens, device))
        bca = attn.bc_attn[id(layer)]
        assert (bsz, 1, 1) in bca.slot_widths, "multirow sparse slot was not configured"
        errs.append((o_bc.float() - o_eager.float()).abs().max().item())

        # Exact per-row selection: score-descending / index-ascending top-k order
        bc_idx = g_tensor_cache.get_bucketed(device, bsz * k_pad, torch.int32, "bca_qsa_indices") \
            .view(bsz, k_pad)
        q = g_tensor_cache.get_bucketed(device, bsz * idx.n_heads * idx.head_dim, torch.half, "bca_qsa_q") \
            .view(bsz, 1, idx.n_heads, idx.head_dim)
        ref_idx = idx.select_indices_paged(layer, q, bt, torch.tensor(seqlens),
                                           torch.tensor(seqlens, dtype = torch.int32, device = device))
        exact_indices.append(torch.equal(bc_idx, ref_idx))

    gate = Gate(f"QSA BC multirow vs eager (bsz {bsz}, {cache} KV)")
    gate.lt("max abs output error", max(errs), 1e-3)
    gate.true("exact selection rows", all(exact_indices), str(exact_indices))
    gate.true("flag-off fallback", all(exact_flag_off), str(exact_flag_off))
    gate.assert_passes()


@pytest.mark.parametrize("bsz", [2, 4])
@torch.inference_mode()
def test_verify_shape_falls_back(setup, device, cache_layers, bsz):
    """q_len > 1 is MTP-verify shape: even with the flag on, the sparse slot declines and
    every query row keeps its own eager selection."""
    cache = "q8"
    import exllamav3.modules.attn as attn_mod
    import exllamav3.modules.attention_fn.bc_attn as bc_mod

    config, attn = setup
    layer = _cache(setup, device, cache_layers, cache)
    bt = _block_table(bsz, device)
    seqlens = START[:bsz]
    _prefill(attn, layer, bt, seqlens, device)

    q_len = 2
    x = (torch.randn(bsz, q_len, attn.hidden_size, generator = torch.Generator().manual_seed(31)) * 0.3) \
        .half().to(device)
    p = _params(layer, bt, seqlens, device)
    with mutated([attn_mod], "_bc_attn_enable", False):
        ref = attn.forward(x, p).clone()
    with mutated([bc_mod], "qsa_bc_multi", True):
        got = attn.forward(x, p)
    assert torch.equal(got, ref), "q_len > 1 must fall back to the eager path"

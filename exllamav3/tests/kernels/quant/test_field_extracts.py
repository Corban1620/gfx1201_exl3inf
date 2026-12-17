"""
A4 constant-extract field reader (rocm/quant/exl3_gemv_tiles_rdna.cuh):
exl3_dq8_3bits_fast / exl3_dq4_fast / exl3_dq2_fast now right-align the dword
pair once and take every 16-bit state at a constant offset (v_bfe_u32 /
v_alignbit_b32), instead of one 64-bit fshift per state.

This test compiles ONE small extension that contains both decoders side by
side: the header's (new) decoders and verbatim copies of the pre-A4 fshift
chains (old_* below, using fshift from quant/exl3_dq.cuh). It then requires
BIT-IDENTICAL frag0/frag1 bit patterns (half2 words) between old and new:

  * plan/tile mode: 4096 random 16x16 tiles per (bits, cb) -- edges tiles all
    zero / all ones / 0xaa.. / 0x55.. included -- decoded for all 32 lanes via
    the real per-lane plan (exl3_lane_plan + exl3_dq_tile_decode), i.e.
    131072 lane decodes per bits value. bits = 3, 5, 6, 7, 8 are the A4
    targets; bits = 4 is a harness sanity case (both sides use a copy of the
    untouched aligned decoder).
  * direct mode: 16384 random (a, b) dword pairs per (bits, cb) fed straight
    to the decoders with s2 sweeping all of 0..31 (512 pairs per s2), which
    covers shift values the per-lane plan never produces for a given bits.

cb sweeps all three codebooks (0, 1, 2). ROCm only: the tiles header is
ROCm-only (inline AMD asm in the hash), so the test skips elsewhere.

Note: this pins decoder equality only. It does not by itself claim any
end-to-end speedup; that needs a paired kernel/e2e bench on the live server.
"""

import hashlib
import os
import shutil

import numpy as np
import pytest
import torch
from torch.utils.cpp_extension import load_inline

from testlib.env import is_rocm

import exllamav3

EXT_DIR = os.path.join(os.path.dirname(os.path.abspath(exllamav3.__file__)), "exllamav3_ext")

# Header tree the tiles header pulls in (relative includes), copied so the
# ROCm load_inline hipify pass never rewrites the source tree in place
# (same reason as tests/kernels/portability/test_ptx_portable.py).
COPY_FILES = [
    "arch.cuh",
    "ptx_portable.cuh",
    "ptx.cuh",
    "rocm/ptx_rocm.cuh",
    "rocm/quant/exl3_gemv_tiles_rdna.cuh",
    "quant/codebook.cuh",
    "quant/exl3_dq.cuh",
]

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cstring>
#include <hip/hip_fp16.h>
// Normally provided by util.cuh, which production TUs include before the
// tiles header; defining the two unions here keeps this TU self-contained.
union half2_uint32
{
    uint32_t as_uint32;
    half2 as_half2;
    __device__ half2_uint32(uint32_t val) : as_uint32(val) {}
    __device__ half2_uint32(half2 val) : as_half2(val) {}
    __device__ half2_uint32() : as_uint32(0) {}
};
union half_uint16
{
    uint16_t as_uint16;
    half as_half;
    __device__ half_uint16(uint16_t val) : as_uint16(val) {}
    __device__ half_uint16(half val) : as_half(val) {}
    __device__ half_uint16() : as_uint16(0) {}
};
#include "rocm/quant/exl3_gemv_tiles_rdna.cuh"

// ---- pre-A4 reference decoders (verbatim fshift chains) ---------------------
template <int bits, int cb>
__device__ __forceinline__ void old_dq8_3bits_fast(uint32_t a, uint32_t b, int s2, FragB& frag0, FragB& frag1)
{
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    w7 = fshift(b, a, s2);
    w6 = w7 >> bits;
    w5 = w6 >> bits;
    w4 = w5 >> bits;
    w3 = fshift(b, a, s2 + bits * 4);
    w2 = w3 >> bits;
    w1 = w2 >> bits;
    w0 = w1 >> bits;
    frag0[0] = exl3_decode_3inst_2_fast<cb>(w0, w1);
    frag0[1] = exl3_decode_3inst_2_fast<cb>(w2, w3);
    frag1[0] = exl3_decode_3inst_2_fast<cb>(w4, w5);
    frag1[1] = exl3_decode_3inst_2_fast<cb>(w6, w7);
}

template <int bits, int cb>
__device__ __forceinline__ void old_dq4_fast(uint32_t a, uint32_t b, int s2, FragB& frag)
{
    uint32_t w3 = fshift(b, a, s2);
    uint32_t w2 = fshift(b, a, s2 + bits);
    uint32_t w1 = fshift(b, a, s2 + bits * 2);
    uint32_t w0 = fshift(b, a, s2 + bits * 3);
    frag[0] = exl3_decode_3inst_2_fast<cb>(w0, w1);
    frag[1] = exl3_decode_3inst_2_fast<cb>(w2, w3);
}

template <int bits, int cb>
__device__ __forceinline__ half2 old_dq2_fast(uint32_t a, uint32_t b, int s2)
{
    uint32_t w1 = fshift(b, a, s2);
    uint32_t w0 = fshift(b, a, s2 + bits);
    return exl3_decode_3inst_2_fast<cb>(w0, w1);
}

// bits=4 aligned decoder, copied from exl3_dq8_4bits_fast (untouched by A4);
// used as the old side of the sanity case.
template <int cb>
__device__ __forceinline__ void old_dq8_4bits_fast(uint32_t a, uint32_t b, FragB& frag0, FragB& frag1)
{
    uint32_t s = __funnelshift_r(b, a, 20);
    frag0[0] = exl3_dq_pair<cb, false, false>(s >> 8, s >> 4);
    frag0[1] = exl3_dq_pair<cb, false, true >(s,      b);
    frag1[0] = exl3_dq_pair<cb, false, false>(b >> 12, b >> 8);
    frag1[1] = exl3_dq_pair<cb, false, false>(b >> 4,  b);
}

template <int bits, int cb>
__device__ __forceinline__ void old_tile_decode(const uint32_t* raw, const Exl3LanePlan<bits>& lp, FragB& frag0, FragB& frag1)
{
    if constexpr (bits == 3) old_dq8_3bits_fast<bits, cb>(raw[0], raw[1], lp.sh[0], frag0, frag1);
    else if constexpr (bits == 4) old_dq8_4bits_fast<cb>(raw[0], raw[1], frag0, frag1);
    else if constexpr (bits == 7)
    {
        frag0[0] = old_dq2_fast<bits, cb>(raw[0], raw[1], lp.sh[0]);
        frag0[1] = old_dq2_fast<bits, cb>(raw[2], raw[3], lp.sh[1]);
        frag1[0] = old_dq2_fast<bits, cb>(raw[4], raw[5], lp.sh[2]);
        frag1[1] = old_dq2_fast<bits, cb>(raw[6], raw[7], lp.sh[3]);
    }
    else
    {
        old_dq4_fast<bits, cb>(raw[0], raw[1], lp.sh[0], frag0);
        old_dq4_fast<bits, cb>(raw[2], raw[3], lp.sh[1], frag1);
    }
}

__device__ __forceinline__ uint32_t h2_bits(half2 v)
{
    uint32_t u;
    __builtin_memcpy(&u, &v, sizeof(u));
    return u;
}

__device__ __forceinline__ void store_frags(uint32_t* out, const FragB& f0, const FragB& f1)
{
    out[0] = h2_bits(f0.elems[0]);
    out[1] = h2_bits(f0.elems[1]);
    out[2] = h2_bits(f1.elems[0]);
    out[3] = h2_bits(f1.elems[1]);
}

// ---- plan/tile mode ----------------------------------------------------------
template <int bits, int cb>
__global__ void plan_kernel(const uint32_t* tiles, uint32_t* out_old, uint32_t* out_new, int n_tiles)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tiles * 32) return;
    int tile = idx >> 5, lane = idx & 31;
    Exl3LanePlan<bits> lp = exl3_lane_plan<bits>(lane);
    constexpr int R = Exl3LanePlan<bits>::R;
    uint32_t raw[8];
    #pragma unroll
    for (int i = 0; i < R; ++i) raw[i] = tiles[tile * (8 * bits) + (lp.off[i] >> 2)];
    FragB fo0, fo1, fn0, fn1;
    old_tile_decode<bits, cb>(raw, lp, fo0, fo1);
    exl3_dq_tile_decode<bits, cb>(raw, lp, fn0, fn1);
    store_frags(out_old + idx * 4, fo0, fo1);
    store_frags(out_new + idx * 4, fn0, fn1);
}

// ---- direct mode (arbitrary s2 in 0..31, random dword pair) ------------------
template <int bits, int cb>
__global__ void direct_kernel(const uint32_t* pairs, uint32_t* out_old, uint32_t* out_new, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint32_t a = pairs[2 * idx], b = pairs[2 * idx + 1];
    int s2 = idx & 31;
    uint32_t ov[4] = {0, 0, 0, 0}, nv[4] = {0, 0, 0, 0};
    if constexpr (bits == 3)
    {
        FragB o0, o1, nn0, nn1;
        old_dq8_3bits_fast<bits, cb>(a, b, s2, o0, o1);
        exl3_dq8_3bits_fast<bits, cb>(a, b, s2, nn0, nn1);
        ov[0] = h2_bits(o0[0]); ov[1] = h2_bits(o0[1]); ov[2] = h2_bits(o1[0]); ov[3] = h2_bits(o1[1]);
        nv[0] = h2_bits(nn0[0]); nv[1] = h2_bits(nn0[1]); nv[2] = h2_bits(nn1[0]); nv[3] = h2_bits(nn1[1]);
    }
    else if constexpr (bits == 7)
    {
        ov[0] = h2_bits(old_dq2_fast<bits, cb>(a, b, s2));
        nv[0] = h2_bits(exl3_dq2_fast<bits, cb>(a, b, s2));
    }
    else
    {
        FragB o, nn;
        old_dq4_fast<bits, cb>(a, b, s2, o);
        exl3_dq4_fast<bits, cb>(a, b, s2, nn);
        ov[0] = h2_bits(o[0]); ov[1] = h2_bits(o[1]);
        nv[0] = h2_bits(nn[0]); nv[1] = h2_bits(nn[1]);
    }
    for (int i = 0; i < 4; ++i) { out_old[idx * 4 + i] = ov[i]; out_new[idx * 4 + i] = nv[i]; }
}

template <int bits, int cb>
static void launch_plan(torch::Tensor tiles, torch::Tensor out_old, torch::Tensor out_new)
{
    int n_tiles = tiles.size(0);
    int total = n_tiles * 32;
    plan_kernel<bits, cb><<<(total + 255) / 256, 256>>>(
        (const uint32_t*) tiles.data_ptr(), (uint32_t*) out_old.data_ptr(), (uint32_t*) out_new.data_ptr(), n_tiles);
}

template <int bits, int cb>
static void launch_direct(torch::Tensor pairs, torch::Tensor out_old, torch::Tensor out_new)
{
    int n = pairs.size(0) / 2;
    direct_kernel<bits, cb><<<(n + 255) / 256, 256>>>(
        (const uint32_t*) pairs.data_ptr(), (uint32_t*) out_old.data_ptr(), (uint32_t*) out_new.data_ptr(), n);
}

#define A4_PLAN_CASE(B, C) case (B * 10 + C): launch_plan<B, C>(tiles, out_old, out_new); break;
void run_plan(torch::Tensor tiles, int64_t bits, int64_t cb, torch::Tensor out_old, torch::Tensor out_new)
{
    switch (bits * 10 + cb)
    {
        A4_PLAN_CASE(3, 0) A4_PLAN_CASE(3, 1) A4_PLAN_CASE(3, 2)
        A4_PLAN_CASE(4, 0) A4_PLAN_CASE(4, 1) A4_PLAN_CASE(4, 2)
        A4_PLAN_CASE(5, 0) A4_PLAN_CASE(5, 1) A4_PLAN_CASE(5, 2)
        A4_PLAN_CASE(6, 0) A4_PLAN_CASE(6, 1) A4_PLAN_CASE(6, 2)
        A4_PLAN_CASE(7, 0) A4_PLAN_CASE(7, 1) A4_PLAN_CASE(7, 2)
        A4_PLAN_CASE(8, 0) A4_PLAN_CASE(8, 1) A4_PLAN_CASE(8, 2)
        default: TORCH_CHECK(false, "run_plan: unsupported bits/cb");
    }
}
#undef A4_PLAN_CASE

#define A4_DIRECT_CASE(B, C) case (B * 10 + C): launch_direct<B, C>(pairs, out_old, out_new); break;
void run_direct(torch::Tensor pairs, int64_t bits, int64_t cb, torch::Tensor out_old, torch::Tensor out_new)
{
    switch (bits * 10 + cb)
    {
        A4_DIRECT_CASE(3, 0) A4_DIRECT_CASE(3, 1) A4_DIRECT_CASE(3, 2)
        A4_DIRECT_CASE(5, 0) A4_DIRECT_CASE(5, 1) A4_DIRECT_CASE(5, 2)
        A4_DIRECT_CASE(6, 0) A4_DIRECT_CASE(6, 1) A4_DIRECT_CASE(6, 2)
        A4_DIRECT_CASE(7, 0) A4_DIRECT_CASE(7, 1) A4_DIRECT_CASE(7, 2)
        A4_DIRECT_CASE(8, 0) A4_DIRECT_CASE(8, 1) A4_DIRECT_CASE(8, 2)
        default: TORCH_CHECK(false, "run_direct: unsupported bits/cb");
    }
}
#undef A4_DIRECT_CASE
"""

CPP_SRC = """
void run_plan(torch::Tensor tiles, int64_t bits, int64_t cb, torch::Tensor out_old, torch::Tensor out_new);
void run_direct(torch::Tensor pairs, int64_t bits, int64_t cb, torch::Tensor out_old, torch::Tensor out_new);
"""


@pytest.fixture(scope = "module")
def field_ext(tmp_path_factory):
    if not is_rocm():
        pytest.skip("tiles header is ROCm-only")
    digest = hashlib.sha256()
    tmp_ext = tmp_path_factory.mktemp("field_ext") / "exllamav3_ext"
    for rel in COPY_FILES:
        src = os.path.join(EXT_DIR, rel)
        with open(src, "rb") as f:
            digest.update(f.read())
        dst = tmp_ext / rel
        dst.parent.mkdir(parents = True, exist_ok = True)
        shutil.copy(src, dst)
    compat = os.path.join(EXT_DIR, "rocm", "compat.h")
    rocm_include = os.path.join(EXT_DIR, "rocm", "include")
    src_digest = hashlib.sha256(CUDA_SRC.encode()).hexdigest()[:6]
    return load_inline(
        name = f"exl3_field_extracts_a4_{digest.hexdigest()[:10]}_{src_digest}",
        cpp_sources = CPP_SRC,
        cuda_sources = f"// a4 field extracts {digest.hexdigest()}\n" + CUDA_SRC,
        functions = ["run_plan", "run_direct"],
        extra_include_paths = [str(tmp_ext), rocm_include],
        extra_cuda_cflags = ["-DUSE_ROCM", "-O3", "-include", compat],
        verbose = False,
    )


def _assert_equal(old, new, what, bits, cb):
    bad = (old != new).nonzero()
    assert bad.numel() == 0, (
        f"{what} mismatch bits={bits} cb={cb}: {bad.shape[0]} differing half2 words, "
        f"first at {bad[0].tolist() if bad.numel() else None} "
        f"(old={old[tuple(bad[0].tolist())].item() if bad.numel() else None}, "
        f"new={new[tuple(bad[0].tolist())].item() if bad.numel() else None})"
    )


@pytest.mark.parametrize("bits", [3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("cb", [0, 1, 2])
@torch.inference_mode()
def test_field_extracts_match_fshift_chains(device, field_ext, bits, cb):
    rng = np.random.default_rng(1000 * bits + cb)
    i32 = lambda x: torch.from_numpy(np.ascontiguousarray(x).view(np.int32)).to(device)

    # plan/tile mode: 4096 random tiles x 32 lanes
    n_tiles = 4096
    tiles = rng.integers(0, 1 << 32, (n_tiles, 8 * bits), dtype = np.uint64).astype(np.uint32)
    tiles[0].fill(0)
    tiles[1].fill(0xFFFFFFFF)
    tiles[2].fill(0xAAAAAAAA)
    tiles[3].fill(0x55555555)
    tiles[4] = (np.arange(8 * bits, dtype = np.uint32) * np.uint32(0x01010101)).astype(np.uint32)
    old = torch.empty((n_tiles * 32, 4), dtype = torch.int32, device = device)
    new = torch.empty_like(old)
    field_ext.run_plan(i32(tiles), bits, cb, old, new)
    torch.cuda.synchronize(device)
    _assert_equal(old, new, "plan/tile", bits, cb)

    if bits == 4:
        return  # direct mode has no bits=4 production decoder (aligned path above is the sanity case)

    # direct mode: 16384 random dword pairs, s2 = idx & 31 sweeps 0..31
    n_pairs = 16384
    pairs = rng.integers(0, 1 << 32, (n_pairs, 2), dtype = np.uint64).astype(np.uint32)
    pairs[0] = (0, 0)
    pairs[1] = (0xFFFFFFFF, 0xFFFFFFFF)
    pairs[2] = (0xAAAAAAAA, 0x55555555)
    old = torch.empty((n_pairs, 4), dtype = torch.int32, device = device)
    new = torch.empty_like(old)
    field_ext.run_direct(i32(pairs), bits, cb, old, new)
    torch.cuda.synchronize(device)
    _assert_equal(old, new, "direct", bits, cb)

"""
Luke458 steal #3: DPP butterflies in quant/hadamard_inner.cuh.

Compiles ONE small extension containing the header's shuffle_had_* butterflies
(the new side) next to verbatim copies of the pre-DPP __shfl_xor versions
(old_* below), over both the bare butterflies (f4x32 / f2x32 / fx32 / h2x32)
and the full had_hf / had_ff / had_fh 128-point inners with every
(pre_scale, post_scale) combination. Outputs must be BIT-IDENTICAL
(torch.equal on the integer views), specials (inf / nan / +-0 / huge /
subnormal) included.

Bench (env EXL3_HAD_BENCH=1, skipped otherwise): in-register dependent-chain
micro-bench of each butterfly plus full had_hf / had_ff kernel launches,
old vs new, printed as speedup ratios. The keep gate (>=15% on the affected
had kernels) is judged from these numbers, not asserted here (timing is not
a unit-test invariant).
"""

import hashlib
import os
import shutil

import pytest
import torch
from torch.utils.cpp_extension import load_inline

from testlib.env import is_rocm

import exllamav3

EXT_DIR = os.path.join(os.path.dirname(os.path.abspath(exllamav3.__file__)), "exllamav3_ext")

COPY_FILES = [
    "compat.cuh",
    "util.cuh",
    "quant/hadamard_inner.cuh",
]

CUDA_SRC = r"""
#include <torch/extension.h>
#include <hip/hip_fp16.h>
#include "util.cuh"
#include "quant/hadamard_inner.cuh"

// ---- pre-DPP reference butterflies (verbatim __shfl_xor copies) -------------
__device__ inline void old_shuffle_had_f4x32(float& h0, float& h1, float& h2, float& h3, const int lane_id)
{
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1)
    {
        uint32_t i0 = __float_as_uint(h0);
        uint32_t i1 = __float_as_uint(h1);
        uint32_t i2 = __float_as_uint(h2);
        uint32_t i3 = __float_as_uint(h3);
        uint64_t h01 =  (uint64_t) i0 | (((uint64_t) i1) << 32);
        uint64_t h23 =  (uint64_t) i2 | (((uint64_t) i3) << 32);
        uint64_t ph01 = __shfl_xor_sync(0xffffffff, h01, i);
        uint64_t ph23 = __shfl_xor_sync(0xffffffff, h23, i);
        float ph0 = __uint_as_float((uint32_t) (ph01 & 0xffffffff));
        float ph1 = __uint_as_float((uint32_t) (ph01 >> 32));
        float ph2 = __uint_as_float((uint32_t) (ph23 & 0xffffffff));
        float ph3 = __uint_as_float((uint32_t) (ph23 >> 32));
        int32_t sfm = -static_cast<int32_t>(lane_id & i) >> 31;
        i0 ^= sfm & 0x80000000;
        i1 ^= sfm & 0x80000000;
        i2 ^= sfm & 0x80000000;
        i3 ^= sfm & 0x80000000;
        h0 = __uint_as_float(i0) + ph0;
        h1 = __uint_as_float(i1) + ph1;
        h2 = __uint_as_float(i2) + ph2;
        h3 = __uint_as_float(i3) + ph3;
    }
}

__device__ inline void old_shuffle_had_f2x32(float& v, float& w, const int lane_id)
{
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1)
    {
        uint64_t vw = ((uint64_t) __float_as_uint(v)) | (((uint64_t) __float_as_uint(w)) << 32);
        uint64_t pvw = __shfl_xor_sync(0xffffffff, vw, i);
        float pv = __uint_as_float((uint32_t) (pvw & 0xffffffff));
        float pw = __uint_as_float((uint32_t) (pvw >> 32));
        uint32_t vi = __float_as_uint(v);
        uint32_t wi = __float_as_uint(w);
        int32_t sfm = -static_cast<int16_t>(lane_id & i) >> 31;
        vi ^= (sfm & 0x80000000);
        wi ^= (sfm & 0x80000000);
        v = __uint_as_float(vi) + pv;
        w = __uint_as_float(wi) + pw;
    }
}

__device__ inline float old_shuffle_had_fx32(float v, const int lane_id)
{
    for (int i = 1; i < 32; i <<= 1)
    {
        float pv = __shfl_xor_sync(0xffffffff, v, i);
        uint32_t* vi = reinterpret_cast<uint32_t*>(&v);
        int32_t sfm = -static_cast<int16_t>(lane_id & i) >> 31;
        *vi ^= (sfm & 0x80000000);
        v = v + pv;
    }
    return v;
}

__device__ inline half2 old_shuffle_had_h2x32(half2 v, int lane_id)
{
    for (int i = 1; i < 32; i <<= 1)
    {
        half2 pv = __shfl_xor_sync(0xffffffff, v, i);
        uint32_t* vi = reinterpret_cast<uint32_t*>(&v);
        int32_t sfm = -static_cast<int16_t>(lane_id & i) >> 31;
        *vi ^= (sfm & 0x80008000);
        v = __hadd2(v, pv);
    }
    return v;
}

// ---- old full inners (header bodies with old_shuffle_* substituted) ---------
template <bool pre_scale, bool post_scale>
inline __device__ void old_had_hf_r_128_inner(const half* __restrict__ input_ptr, half* __restrict__ output_ptr,
                                              const half* __restrict__ scale, const float r_scale)
{
    int t = threadIdx.x & 31;
    half4 v = ((half4*) input_ptr)[t];
    if constexpr (pre_scale)
    {
        int i = blockIdx.y * 32 + t;
        half4 scales = ((half4*) scale)[i];
        v.x = __hmul2(v.x, scales.x);
        v.y = __hmul2(v.y, scales.y);
    }
    float v0 = __half2float(__low2half(v.x));
    float v1 = __half2float(__high2half(v.x));
    float v2 = __half2float(__low2half(v.y));
    float v3 = __half2float(__high2half(v.y));
    float s0 = v0 + v1; float d0 = v0 - v1;
    float s1 = v2 + v3; float d1 = v2 - v3;
    float h0 = s0 + s1; float h1 = d0 + d1;
    float h2 = s0 - s1; float h3 = d0 - d1;
    old_shuffle_had_f4x32(h0, h1, h2, h3, t);
    v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
    v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
    if constexpr (post_scale)
    {
        int i = blockIdx.y * 32 + t;
        half4 scales = ((half4*) scale)[i];
        v.x = __hmul2(v.x, scales.x);
        v.y = __hmul2(v.y, scales.y);
    }
    ((half4*) output_ptr)[t] = v;
}

template <bool pre_scale, bool post_scale>
inline __device__ void old_had_ff_r_128_inner(const float* __restrict__ input_ptr, float* __restrict__ output_ptr,
                                              const half* __restrict__ scale, const float r_scale)
{
    int t = threadIdx.x & 31;
    float4 v = ((float4*) input_ptr)[t];
    if constexpr (pre_scale)
    {
        int i = blockIdx.y * 32 + t;
        half4 scales = ((half4*) scale)[i];
        v.x *= __low2float(scales.x);
        v.y *= __high2float(scales.x);
        v.z *= __low2float(scales.y);
        v.w *= __high2float(scales.y);
    }
    float v0 = v.x; float v1 = v.y; float v2 = v.z; float v3 = v.w;
    float s0 = v0 + v1; float d0 = v0 - v1;
    float s1 = v2 + v3; float d1 = v2 - v3;
    v.x = s0 + s1; v.y = d0 + d1; v.z = s0 - s1; v.w = d0 - d1;
    old_shuffle_had_f2x32(v.x, v.y, t);
    old_shuffle_had_f2x32(v.z, v.w, t);
    v.x *= r_scale; v.y *= r_scale; v.z *= r_scale; v.w *= r_scale;
    if constexpr (post_scale)
    {
        int i = blockIdx.y * 32 + t;
        half4 scales = ((half4*) scale)[i];
        v.x *= __low2float(scales.x);
        v.y *= __high2float(scales.x);
        v.z *= __low2float(scales.y);
        v.w *= __high2float(scales.y);
    }
    ((float4*) output_ptr)[t] = v;
}

template <bool pre_scale, bool post_scale>
inline __device__ void old_had_fh_r_128_inner(const float* __restrict__ input_ptr, half* __restrict__ output_ptr,
                                              const half* __restrict__ scale, const float r_scale)
{
    int t = threadIdx.x & 31;
    float4 v = ((float4*) input_ptr)[t];
    if constexpr (pre_scale)
    {
        int i = blockIdx.y * 32 + t;
        half4 scales = ((half4*) scale)[i];
        v.x *= __low2float(scales.x);
        v.y *= __high2float(scales.x);
        v.z *= __low2float(scales.y);
        v.w *= __high2float(scales.y);
    }
    float v0 = v.x; float v1 = v.y; float v2 = v.z; float v3 = v.w;
    float s0 = v0 + v1; float d0 = v0 - v1;
    float s1 = v2 + v3; float d1 = v2 - v3;
    v.x = s0 + s1; v.y = d0 + d1; v.z = s0 - s1; v.w = d0 - d1;
    old_shuffle_had_f2x32(v.x, v.y, t);
    old_shuffle_had_f2x32(v.z, v.w, t);
    v.x *= r_scale; v.y *= r_scale; v.z *= r_scale; v.w *= r_scale;
    half4 o;
    o.x = __floats2half2_rn(v.x, v.y);
    o.y = __floats2half2_rn(v.z, v.w);
    if constexpr (post_scale)
    {
        int i = blockIdx.y * 32 + t;
        half4 scales = ((half4*) scale)[i];
        o.x = __hmul2(o.x, scales.x);
        o.y = __hmul2(o.y, scales.y);
    }
    ((half4*) output_ptr)[t] = o;
}

// ---- bare-butterfly kernels: one warp per vector ----------------------------
__global__ void f4_kernel(const float* __restrict__ inp, float* __restrict__ oo, float* __restrict__ on)
{
    int lane = threadIdx.x & 31;
    const float4* p = (const float4*) (inp + (size_t) blockIdx.x * 128) + lane;
    float4 a = *p, b = *p;
    old_shuffle_had_f4x32(a.x, a.y, a.z, a.w, lane);
    shuffle_had_f4x32(b.x, b.y, b.z, b.w, lane);
    ((float4*) (oo + (size_t) blockIdx.x * 128))[lane] = a;
    ((float4*) (on + (size_t) blockIdx.x * 128))[lane] = b;
}

__global__ void f2_kernel(const float* __restrict__ inp, float* __restrict__ oo, float* __restrict__ on)
{
    int lane = threadIdx.x & 31;
    const float4* p = (const float4*) (inp + (size_t) blockIdx.x * 128) + lane;
    float4 a = *p, b = *p;
    old_shuffle_had_f2x32(a.x, a.y, lane); old_shuffle_had_f2x32(a.z, a.w, lane);
    shuffle_had_f2x32(b.x, b.y, lane);    shuffle_had_f2x32(b.z, b.w, lane);
    ((float4*) (oo + (size_t) blockIdx.x * 128))[lane] = a;
    ((float4*) (on + (size_t) blockIdx.x * 128))[lane] = b;
}

__global__ void fx_kernel(const float* __restrict__ inp, float* __restrict__ oo, float* __restrict__ on)
{
    int lane = threadIdx.x & 31;
    float a = inp[(size_t) blockIdx.x * 32 + lane];
    float b = a;
    a = old_shuffle_had_fx32(a, lane);
    b = shuffle_had_fx32(b, lane);
    oo[(size_t) blockIdx.x * 32 + lane] = a;
    on[(size_t) blockIdx.x * 32 + lane] = b;
}

__global__ void h2_kernel(const uint32_t* __restrict__ inp, uint32_t* __restrict__ oo, uint32_t* __restrict__ on)
{
    int lane = threadIdx.x & 31;
    uint32_t bits = inp[(size_t) blockIdx.x * 32 + lane];
    half2 a = *reinterpret_cast<half2*>(&bits);
    half2 b = a;
    a = old_shuffle_had_h2x32(a, lane);
    b = shuffle_had_h2x32(b, lane);
    oo[(size_t) blockIdx.x * 32 + lane] = *reinterpret_cast<uint32_t*>(&a);
    on[(size_t) blockIdx.x * 32 + lane] = *reinterpret_cast<uint32_t*>(&b);
}

// ---- full-inner kernels (production offset math from quant/hadamard.cu) -----
template <bool PRE, bool POST, bool NEW>
__global__ __launch_bounds__(32) void hf_kernel(const half* __restrict__ inp, half* __restrict__ outp,
                                                 const half* __restrict__ scale, const float r_scale)
{
    inp += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    outp += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    if constexpr (NEW) had_hf_r_128_inner<PRE, POST>(inp, outp, scale, r_scale);
    else old_had_hf_r_128_inner<PRE, POST>(inp, outp, scale, r_scale);
}

template <bool PRE, bool POST, bool NEW>
__global__ __launch_bounds__(32) void ff_kernel(const float* __restrict__ inp, float* __restrict__ outp,
                                                 const half* __restrict__ scale, const float r_scale)
{
    inp += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    outp += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    if constexpr (NEW) had_ff_r_128_inner<PRE, POST>(inp, outp, scale, r_scale);
    else old_had_ff_r_128_inner<PRE, POST>(inp, outp, scale, r_scale);
}

template <bool PRE, bool POST, bool NEW>
__global__ __launch_bounds__(32) void fh_kernel(const float* __restrict__ inp, half* __restrict__ outp,
                                                 const half* __restrict__ scale, const float r_scale)
{
    inp += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    outp += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    if constexpr (NEW) had_fh_r_128_inner<PRE, POST>(inp, outp, scale, r_scale);
    else old_had_fh_r_128_inner<PRE, POST>(inp, outp, scale, r_scale);
}

// ---- bench kernels: dependent in-register chain, rescaled by 1/32 per iter --
template <bool NEW>
__global__ void bench_f4_kernel(const float* __restrict__ inp, float* __restrict__ outp, int iters)
{
    int lane = threadIdx.x & 31;
    float4 v = ((const float4*) (inp + (size_t) blockIdx.x * 128))[lane];
    #pragma unroll 1
    for (int it = 0; it < iters; ++it)
    {
        if constexpr (NEW) shuffle_had_f4x32(v.x, v.y, v.z, v.w, lane);
        else old_shuffle_had_f4x32(v.x, v.y, v.z, v.w, lane);
        v.x *= 0.03125f; v.y *= 0.03125f; v.z *= 0.03125f; v.w *= 0.03125f;
    }
    ((float4*) (outp + (size_t) blockIdx.x * 128))[lane] = v;
}

template <bool NEW>
__global__ void bench_f2_kernel(const float* __restrict__ inp, float* __restrict__ outp, int iters)
{
    int lane = threadIdx.x & 31;
    float4 v = ((const float4*) (inp + (size_t) blockIdx.x * 128))[lane];
    #pragma unroll 1
    for (int it = 0; it < iters; ++it)
    {
        if constexpr (NEW) { shuffle_had_f2x32(v.x, v.y, lane); shuffle_had_f2x32(v.z, v.w, lane); }
        else { old_shuffle_had_f2x32(v.x, v.y, lane); old_shuffle_had_f2x32(v.z, v.w, lane); }
        v.x *= 0.03125f; v.y *= 0.03125f; v.z *= 0.03125f; v.w *= 0.03125f;
    }
    ((float4*) (outp + (size_t) blockIdx.x * 128))[lane] = v;
}

template <bool NEW>
__global__ void bench_fx_kernel(const float* __restrict__ inp, float* __restrict__ outp, int iters)
{
    int lane = threadIdx.x & 31;
    float v = inp[(size_t) blockIdx.x * 32 + lane];
    #pragma unroll 1
    for (int it = 0; it < iters; ++it)
    {
        v = NEW ? shuffle_had_fx32(v, lane) : old_shuffle_had_fx32(v, lane);
        v *= 0.03125f;
    }
    outp[(size_t) blockIdx.x * 32 + lane] = v;
}

template <bool NEW>
__global__ void bench_h2_kernel(const uint32_t* __restrict__ inp, uint32_t* __restrict__ outp, int iters)
{
    int lane = threadIdx.x & 31;
    uint32_t bits = inp[(size_t) blockIdx.x * 32 + lane];
    half2 v = *reinterpret_cast<half2*>(&bits);
    const half2 sc = __float2half2_rn(0.03125f);
    #pragma unroll 1
    for (int it = 0; it < iters; ++it)
    {
        v = NEW ? shuffle_had_h2x32(v, lane) : old_shuffle_had_h2x32(v, lane);
        v = __hmul2(v, sc);
    }
    outp[(size_t) blockIdx.x * 32 + lane] = *reinterpret_cast<uint32_t*>(&v);
}

// ---- launchers ---------------------------------------------------------------
void run_f4(torch::Tensor inp, torch::Tensor oo, torch::Tensor on)
{ f4_kernel<<<inp.size(0), 32>>>((float*) inp.data_ptr(), (float*) oo.data_ptr(), (float*) on.data_ptr()); }
void run_f2(torch::Tensor inp, torch::Tensor oo, torch::Tensor on)
{ f2_kernel<<<inp.size(0), 32>>>((float*) inp.data_ptr(), (float*) oo.data_ptr(), (float*) on.data_ptr()); }
void run_fx(torch::Tensor inp, torch::Tensor oo, torch::Tensor on)
{ fx_kernel<<<inp.size(0), 32>>>((float*) inp.data_ptr(), (float*) oo.data_ptr(), (float*) on.data_ptr()); }
void run_h2(torch::Tensor inp, torch::Tensor oo, torch::Tensor on)
{ h2_kernel<<<inp.size(0), 32>>>((uint32_t*) inp.data_ptr(), (uint32_t*) oo.data_ptr(), (uint32_t*) on.data_ptr()); }

template <bool PRE, bool POST, bool NEW>
static void launch_hf(torch::Tensor inp, torch::Tensor outp, torch::Tensor scale)
{
    dim3 grid((unsigned) inp.size(0), (unsigned) (scale.numel() / 128));
    hf_kernel<PRE, POST, NEW><<<grid, 32>>>((half*) inp.data_ptr(), (half*) outp.data_ptr(), (half*) scale.data_ptr(), 0.088388347648f);
}
template <bool PRE, bool POST, bool NEW>
static void launch_ff(torch::Tensor inp, torch::Tensor outp, torch::Tensor scale)
{
    dim3 grid((unsigned) inp.size(0), (unsigned) (scale.numel() / 128));
    ff_kernel<PRE, POST, NEW><<<grid, 32>>>((float*) inp.data_ptr(), (float*) outp.data_ptr(), (half*) scale.data_ptr(), 0.088388347648f);
}
template <bool PRE, bool POST, bool NEW>
static void launch_fh(torch::Tensor inp, torch::Tensor outp, torch::Tensor scale)
{
    dim3 grid((unsigned) inp.size(0), (unsigned) (scale.numel() / 128));
    fh_kernel<PRE, POST, NEW><<<grid, 32>>>((float*) inp.data_ptr(), (half*) outp.data_ptr(), (half*) scale.data_ptr(), 0.088388347648f);
}

#define DPP_DISPATCH(LAUNCH, INP, OUTP, SCALE, PRE, POST, NEW) \
    if (PRE && POST) LAUNCH<true, true, NEW>(INP, OUTP, SCALE); \
    else if (PRE) LAUNCH<true, false, NEW>(INP, OUTP, SCALE); \
    else if (POST) LAUNCH<false, true, NEW>(INP, OUTP, SCALE); \
    else LAUNCH<false, false, NEW>(INP, OUTP, SCALE);

void run_hf(torch::Tensor inp, torch::Tensor outp, torch::Tensor scale, int64_t pre, int64_t post, int64_t use_new)
{
    if (use_new) { DPP_DISPATCH(launch_hf, inp, outp, scale, pre, post, true) }
    else { DPP_DISPATCH(launch_hf, inp, outp, scale, pre, post, false) }
}
void run_ff(torch::Tensor inp, torch::Tensor outp, torch::Tensor scale, int64_t pre, int64_t post, int64_t use_new)
{
    if (use_new) { DPP_DISPATCH(launch_ff, inp, outp, scale, pre, post, true) }
    else { DPP_DISPATCH(launch_ff, inp, outp, scale, pre, post, false) }
}
void run_fh(torch::Tensor inp, torch::Tensor outp, torch::Tensor scale, int64_t pre, int64_t post, int64_t use_new)
{
    if (use_new) { DPP_DISPATCH(launch_fh, inp, outp, scale, pre, post, true) }
    else { DPP_DISPATCH(launch_fh, inp, outp, scale, pre, post, false) }
}

void bench_f4(torch::Tensor inp, torch::Tensor outp, int64_t iters, int64_t use_new)
{
    if (use_new) bench_f4_kernel<true><<<inp.size(0), 32>>>((float*) inp.data_ptr(), (float*) outp.data_ptr(), (int) iters);
    else bench_f4_kernel<false><<<inp.size(0), 32>>>((float*) inp.data_ptr(), (float*) outp.data_ptr(), (int) iters);
}
void bench_f2(torch::Tensor inp, torch::Tensor outp, int64_t iters, int64_t use_new)
{
    if (use_new) bench_f2_kernel<true><<<inp.size(0), 32>>>((float*) inp.data_ptr(), (float*) outp.data_ptr(), (int) iters);
    else bench_f2_kernel<false><<<inp.size(0), 32>>>((float*) inp.data_ptr(), (float*) outp.data_ptr(), (int) iters);
}
void bench_fx(torch::Tensor inp, torch::Tensor outp, int64_t iters, int64_t use_new)
{
    if (use_new) bench_fx_kernel<true><<<inp.size(0), 32>>>((float*) inp.data_ptr(), (float*) outp.data_ptr(), (int) iters);
    else bench_fx_kernel<false><<<inp.size(0), 32>>>((float*) inp.data_ptr(), (float*) outp.data_ptr(), (int) iters);
}
void bench_h2(torch::Tensor inp, torch::Tensor outp, int64_t iters, int64_t use_new)
{
    if (use_new) bench_h2_kernel<true><<<inp.size(0), 32>>>((uint32_t*) inp.data_ptr(), (uint32_t*) outp.data_ptr(), (int) iters);
    else bench_h2_kernel<false><<<inp.size(0), 32>>>((uint32_t*) inp.data_ptr(), (uint32_t*) outp.data_ptr(), (int) iters);
}
"""

CPP_SRC = """
void run_f4(torch::Tensor inp, torch::Tensor oo, torch::Tensor on);
void run_f2(torch::Tensor inp, torch::Tensor oo, torch::Tensor on);
void run_fx(torch::Tensor inp, torch::Tensor oo, torch::Tensor on);
void run_h2(torch::Tensor inp, torch::Tensor oo, torch::Tensor on);
void run_hf(torch::Tensor inp, torch::Tensor outp, torch::Tensor scale, int64_t pre, int64_t post, int64_t use_new);
void run_ff(torch::Tensor inp, torch::Tensor outp, torch::Tensor scale, int64_t pre, int64_t post, int64_t use_new);
void run_fh(torch::Tensor inp, torch::Tensor outp, torch::Tensor scale, int64_t pre, int64_t post, int64_t use_new);
void bench_f4(torch::Tensor inp, torch::Tensor outp, int64_t iters, int64_t use_new);
void bench_f2(torch::Tensor inp, torch::Tensor outp, int64_t iters, int64_t use_new);
void bench_fx(torch::Tensor inp, torch::Tensor outp, int64_t iters, int64_t use_new);
void bench_h2(torch::Tensor inp, torch::Tensor outp, int64_t iters, int64_t use_new);
"""

FUNCTIONS = ["run_f4", "run_f2", "run_fx", "run_h2", "run_hf", "run_ff", "run_fh",
             "bench_f4", "bench_f2", "bench_fx", "bench_h2"]


@pytest.fixture(scope="module")
def had_ext(tmp_path_factory):
    if not is_rocm():
        pytest.skip("DPP butterflies are ROCm-only (header falls back to shfl elsewhere)")
    digest = hashlib.sha256()
    tmp_ext = tmp_path_factory.mktemp("had_dpp_ext") / "exllamav3_ext"
    for rel in COPY_FILES:
        src = os.path.join(EXT_DIR, rel)
        with open(src, "rb") as f:
            digest.update(f.read())
        dst = tmp_ext / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
    compat = os.path.join(EXT_DIR, "rocm", "compat.h")
    rocm_include = os.path.join(EXT_DIR, "rocm", "include")
    return load_inline(
        name=f"exl3_had_dpp_{digest.hexdigest()[:10]}",
        cpp_sources=CPP_SRC,
        cuda_sources=f"// had dpp {digest.hexdigest()}\n" + CUDA_SRC,
        functions=FUNCTIONS,
        extra_include_paths=[str(tmp_ext), rocm_include],
        extra_cuda_cflags=["-DUSE_ROCM", "-O3", "-include", compat],
        extra_ldflags=["-lhipblas"],
        verbose=False,
    )


def _specials(x):
    """Inject inf/nan/+-0/huge/subnormal into a float tensor (in place, CPU)."""
    flat = x.view(-1)
    vals = [0.0, -0.0, 1.0, -1.0, float("inf"), float("-inf"), float("nan"),
            1e30, -1e30, 1e-30, 5e-324, 3.4e38, -3.4e38, 65504.0, 6.1e-5]
    for i, v in enumerate(vals):
        flat[i] = v
        flat[-1 - i] = -v if v == v else v  # keep the nan entry nan
    return x


def _randn(shape, device, scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g) * scale).to(device)


def _assert_bits_equal(old, new, what):
    assert old.shape == new.shape, f"{what}: shape {old.shape} vs {new.shape}"
    bad = (old.view(torch.int32) != new.view(torch.int32)).nonzero()
    if bad.numel():
        idx = tuple(bad[0].tolist())
        pytest.fail(f"{what}: {bad.shape[0]} differing elements, first at {idx} "
                    f"(old={old[idx].item()}, new={new[idx].item()})")


@pytest.mark.parametrize("mag", [1e-3, 1.0, 1e3])
@torch.inference_mode()
def test_butterflies_match_shfl(device, had_ext, mag):
    nvec = 256
    x = _specials(_randn((nvec, 128), "cpu", mag, seed=int(mag * 1000) + 7)).to(device)
    oo, on = torch.empty_like(x), torch.empty_like(x)
    had_ext.run_f4(x, oo, on)
    torch.cuda.synchronize(device)
    _assert_bits_equal(oo, on, f"f4x32 mag={mag}")
    had_ext.run_f2(x, oo, on)
    torch.cuda.synchronize(device)
    _assert_bits_equal(oo, on, f"f2x32 mag={mag}")

    x32 = _specials(_randn((nvec, 32), "cpu", mag, seed=11)).to(device)
    oo32, on32 = torch.empty_like(x32), torch.empty_like(x32)
    had_ext.run_fx(x32, oo32, on32)
    torch.cuda.synchronize(device)
    _assert_bits_equal(oo32, on32, f"fx32 mag={mag}")

    h = (torch.randn((nvec, 32, 2), generator=torch.Generator().manual_seed(3)) * 0.5).half().to(device)
    bits = h.view(torch.int32).contiguous()
    bo, bn = torch.empty_like(bits), torch.empty_like(bits)
    had_ext.run_h2(bits, bo, bn)
    torch.cuda.synchronize(device)
    assert torch.equal(bo, bn), f"h2x32 mag={mag}: differing half2 words"


@pytest.mark.parametrize("pre", [0, 1])
@pytest.mark.parametrize("post", [0, 1])
@torch.inference_mode()
def test_full_inners_match_shfl(device, had_ext, pre, post):
    rows, blocks = 64, 2
    scale = (0.5 + torch.rand(blocks * 128, generator=torch.Generator().manual_seed(5))).half().to(device)
    r = 0.088388347648

    xh = _specials(_randn((rows, blocks * 128), "cpu", 1.0, seed=13)).half().to(device)
    oo, on = torch.empty_like(xh), torch.empty_like(xh)
    had_ext.run_hf(xh, oo, scale, pre, post, 0)
    had_ext.run_hf(xh, on, scale, pre, post, 1)
    torch.cuda.synchronize(device)
    assert torch.equal(oo.view(torch.int16), on.view(torch.int16)), f"hf pre={pre} post={post}"

    xf = _specials(_randn((rows, blocks * 128), "cpu", 1.0, seed=17)).to(device)
    fo, fn = torch.empty_like(xf), torch.empty_like(xf)
    had_ext.run_ff(xf, fo, scale, pre, post, 0)
    had_ext.run_ff(xf, fn, scale, pre, post, 1)
    torch.cuda.synchronize(device)
    _assert_bits_equal(fo, fn, f"ff pre={pre} post={post}")

    ho, hn = torch.empty_like(xh), torch.empty_like(xh)
    had_ext.run_fh(xf, ho, scale, pre, post, 0)
    had_ext.run_fh(xf, hn, scale, pre, post, 1)
    torch.cuda.synchronize(device)
    assert torch.equal(ho.view(torch.int16), hn.view(torch.int16)), f"fh pre={pre} post={post}"
    del r


def _time_ms(fn, device, repeats=5):
    times = []
    for _ in range(3):
        fn()
    torch.cuda.synchronize(device)
    for _ in range(repeats):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize(device)
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]


@pytest.mark.skipif(os.environ.get("EXL3_HAD_BENCH") != "1", reason="bench only with EXL3_HAD_BENCH=1")
@torch.inference_mode()
def test_bench_had_dpp(device, had_ext):
    print("\n=== had DPP micro-bench (old=shfl, new=header) ===")
    nvec = 2048
    xf = _randn((nvec, 128), device, 1.0, seed=23)
    out = torch.empty_like(xf)
    for name, fn, iters in [
        ("f4x32", lambda u: had_ext.bench_f4(xf, out, iters, u), 10000),
        ("f2x32x2", lambda u: had_ext.bench_f2(xf, out, iters, u), 10000),
    ]:
        t_old = _time_ms(lambda: fn(0), device)
        t_new = _time_ms(lambda: fn(1), device)
        print(f"BENCH {name}: old={t_old:.3f}ms new={t_new:.3f}ms speedup={t_old / t_new:.3f}x")

    x32 = _randn((nvec, 32), device, 1.0, seed=29)
    o32 = torch.empty_like(x32)
    for name, fn, iters in [
        ("fx32", lambda u: had_ext.bench_fx(x32, o32, iters, u), 20000),
    ]:
        t_old = _time_ms(lambda: fn(0), device)
        t_new = _time_ms(lambda: fn(1), device)
        print(f"BENCH {name}: old={t_old:.3f}ms new={t_new:.3f}ms speedup={t_old / t_new:.3f}x")

    h = (torch.randn((nvec, 32, 2), generator=torch.Generator().manual_seed(31)) * 0.5).half().to(device)
    bits = h.view(torch.int32).contiguous()
    bout = torch.empty_like(bits)
    t_old = _time_ms(lambda: had_ext.bench_h2(bits, bout, 20000, 0), device)
    t_new = _time_ms(lambda: had_ext.bench_h2(bits, bout, 20000, 1), device)
    print(f"BENCH h2x32: old={t_old:.3f}ms new={t_new:.3f}ms speedup={t_old / t_new:.3f}x")

    # full had kernels, large enough that launch overhead is negligible
    rows, blocks = 4096, 8
    scale = (0.5 + torch.rand(blocks * 128, generator=torch.Generator().manual_seed(5))).half().to(device)
    xh = _randn((rows, blocks * 128), device, 1.0, seed=37).half()
    xf2 = _randn((rows, blocks * 128), device, 1.0, seed=41)
    oh, of = torch.empty_like(xh), torch.empty_like(xf2)
    for name, fn in [
        ("had_hf_pre", lambda u: had_ext.run_hf(xh, oh, scale, 1, 0, u)),
        ("had_hf_post", lambda u: had_ext.run_hf(xh, oh, scale, 0, 1, u)),
        ("had_hf_none", lambda u: had_ext.run_hf(xh, oh, scale, 0, 0, u)),
        ("had_ff_pre", lambda u: had_ext.run_ff(xf2, of, scale, 1, 0, u)),
        ("had_ff_none", lambda u: had_ext.run_ff(xf2, of, scale, 0, 0, u)),
        ("had_fh_none", lambda u: had_ext.run_fh(xf2, oh, scale, 0, 0, u)),
    ]:
        def loop(u, fn=fn):
            for _ in range(20):
                fn(u)
        t_old = _time_ms(lambda: loop(0), device, repeats=3) / 20
        t_new = _time_ms(lambda: loop(1), device, repeats=3) / 20
        print(f"BENCH {name}: old={t_old * 1000:.1f}us new={t_new * 1000:.1f}us speedup={t_old / t_new:.3f}x")

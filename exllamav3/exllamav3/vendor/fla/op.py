# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors


import os
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice
from .utils import IS_GATHER_SUPPORTED
from .utils import IS_NVIDIA_BLACKWELL

if os.environ.get('FLA_USE_FAST_OPS', '0') == '1':
    @triton.jit
    def exp(x): return tldevice.fast_expf(x.to(tl.float32))
    @triton.jit
    def exp2(x): return tldevice.exp2(x.to(tl.float32))
    @triton.jit
    def log(x): return tldevice.fast_logf(x.to(tl.float32))
    @triton.jit
    def log2(x): return tldevice.fast_log2f(x.to(tl.float32))
    @triton.jit
    def tanh(x): return tldevice.fast_tanhf(x.to(tl.float32))
else:
    @triton.jit
    def exp(x): return tl.exp(x.to(tl.float32))
    @triton.jit
    def exp2(x): return tl.math.exp2(x.to(tl.float32))
    @triton.jit
    def log(x): return tl.log(x.to(tl.float32))
    @triton.jit
    def log2(x): return tl.log2(x.to(tl.float32))
    @triton.jit
    def tanh(x): return tldevice.tanh(x.to(tl.float32))
if IS_NVIDIA_BLACKWELL:
    """
    Compute tl.dot with Blackwell workaround.

    On SM100 datacenter and SM120 consumer Blackwell GPUs, wraps the result in
    inline assembly to prevent the TritonGPUHoistTMEMAlloc pass from incorrectly
    fusing add and dot operations.
    See: https://github.com/fla-org/flash-linear-attention/issues/638

    TODO: Remove this workaround once the Triton compiler bug is fixed.
    Track upstream issue at: https://github.com/triton-lang/triton/issues/8695
    """
    @triton.jit
    def safe_dot(a, b, allow_tf32: tl.constexpr = None):
        return tl.inline_asm_elementwise(
            asm="mov.f32 $0, $1;",
            constraints="=r,r",
            args=[tl.dot(a, b, allow_tf32=allow_tf32)],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
else:
    @triton.jit
    def safe_dot(a, b, allow_tf32: tl.constexpr = None):
        return tl.dot(a, b, allow_tf32=allow_tf32)
if not IS_GATHER_SUPPORTED:
    @triton.jit
    def gather(src, index, axis, _builder=None):
        """
        Gather operation that works when tl.gather is not supported.
        This is a fallback implementation that returns None.
        Just to make triton compiler happy.
        """
        return None
else:
    gather = tl.gather
if hasattr(triton.language, '_experimental_make_tensor_descriptor'):
    # For Triton 3.3.x
    make_tensor_descriptor = triton.language._experimental_make_tensor_descriptor
elif hasattr(triton.language, 'make_tensor_descriptor'):
    # For Triton 3.4.x and later
    make_tensor_descriptor = triton.language.make_tensor_descriptor
else:
    """
    Fallback implementation when TMA is not supported.
    Returns None to indicate TMA descriptors are unavailable.
    Just make triton compiler happy.
    """
    @triton.jit
    def make_tensor_descriptor(
        base,
        shape,
        strides,
        block_shape,
        _builder=None,
    ):
        return None


@triton.jit
def store_2d_vec4_16bit(
    base_ptr,
    val_f32,
    row_offs,
    col_vec4_offs,
    row_stride,
    T,
    COLS: tl.constexpr,
    ROWS: tl.constexpr,
    BCOLS: tl.constexpr,
):
    """Pack 4 adjacent 16-bit columns into uint64 so RDNA WMMA layouts emit
    coalesced global_store_b128 instead of 8KB-strided scalar buffer_store_b16.
    (Ported from vLLM PR #66958, Shan2L.)"""
    u16 = val_f32.to(base_ptr.dtype.element_ty).to(tl.uint16, bitcast=True)
    lo16, hi16 = tl.split(tl.reshape(u16, [ROWS, BCOLS // 2, 2]))
    u32 = lo16.to(tl.uint32) | (hi16.to(tl.uint32) << 16)
    lo32, hi32 = tl.split(tl.reshape(u32, [ROWS, BCOLS // 4, 2]))
    u64 = lo32.to(tl.uint64) | (hi32.to(tl.uint64) << 32)
    ptr_u64 = base_ptr.to(tl.pointer_type(tl.uint64))
    mask = (row_offs[:, None] < T) & (col_vec4_offs[None, :] < (COLS // 4))
    tl.store(
        ptr_u64
        + row_offs[:, None].to(tl.int64) * (row_stride // 4)
        + col_vec4_offs[None, :],
        u64,
        mask=mask,
    )


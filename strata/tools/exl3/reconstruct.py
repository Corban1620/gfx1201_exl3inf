"""EXL3 tile permutation, Hadamard, and full weight reconstruction (numpy reference).

Transcribed from exllamav3 `modules/quant/exl3_lib/quantize.py` (tensor_core_perm),
`modules/quant/exl3.py` (get_weight_tensor), and the kernels `reconstruct.cu` / `hadamard.cu`.

The stored form is the rotated/quantized weight; the original-basis weight is

    W = diag(suh) . H128 . W_hat . H128 . diag(svh)

with H128 the natural-order Sylvester Hadamard scaled by 1/sqrt(128), applied in blocks of 128
along each dimension, and W_hat the decoded tile matrix.

The important consequence, and the main optimization, is that a GEMV never needs W at all:

    x W = (((x . suh) H128)) . W_hat . ((H128 . svh))
        = H128(x . suh)  @  W_hat  then  . H128  then  . svh

so only W_hat (the decoded tiles) has to be produced, on the fly, and the two Hamardard passes
run on the 1-row activation instead of the huge weight.  `folded_forward` below is that path;
`reconstruct_weight` is the materialized path used for prefill (reconstruct + GEMM).
"""
from __future__ import annotations

import numpy as np

from .codebook import decode_tiles_lut

HAD_BLOCK = 128


def tile_perm() -> np.ndarray:
    """tensor_core_perm: `tc[j] == row_major[perm[j]]` (index into the row-major 16x16 tile)."""
    perm = np.zeros(256, dtype=np.int64)
    for t in range(32):
        r0 = (t % 4) * 2
        r1, r2, r3 = r0 + 1, r0 + 8, r0 + 9
        c0 = t // 4
        c1 = c0 + 8
        perm[t * 8 + 0] = r0 * 16 + c0
        perm[t * 8 + 1] = r1 * 16 + c0
        perm[t * 8 + 2] = r2 * 16 + c0
        perm[t * 8 + 3] = r3 * 16 + c0
        perm[t * 8 + 4] = r0 * 16 + c1
        perm[t * 8 + 5] = r1 * 16 + c1
        perm[t * 8 + 6] = r2 * 16 + c1
        perm[t * 8 + 7] = r3 * 16 + c1
    return perm


def tile_perm_inv() -> np.ndarray:
    """argsort(tile_perm): map stored TC order back to row-major, `rm = tc[perm_inv]`."""
    return np.argsort(tile_perm())


def had128() -> np.ndarray:
    """Natural-order Sylvester Hadamard, scaled by 1/sqrt(128): H[i,j] = (-1)^popcount(i&j)/sqrt(128)."""
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < HAD_BLOCK:
        h = np.block([[h, h], [h, -h]])
    return (h / np.sqrt(float(HAD_BLOCK))).astype(np.float32)


def _had_cols(m: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Apply h to blocks of 128 consecutive columns (the `_r` transform)."""
    rows, cols = m.shape
    m = m.reshape(rows, cols // HAD_BLOCK, HAD_BLOCK)
    m = np.einsum("bik,kj->bij", m.astype(np.float32), h)
    return m.reshape(rows, cols)


def _had_rows(m: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Apply h to blocks of 128 consecutive rows (the `_l` transform)."""
    rows, cols = m.shape
    m = m.reshape(rows // HAD_BLOCK, HAD_BLOCK, cols)
    m = np.einsum("ij,bjn->bin", h, m.astype(np.float32))
    return m.reshape(rows, cols)


def decode_weight_hat(trellis, cb: int) -> np.ndarray:
    """Undo the tile permutation: return W_hat (in x out), the decoded tiles in row-major order.

    `trellis` is [in/16, out/16, 256*K/16] int16; K is inferred from the last dimension.
    """
    tr = np.asarray(trellis)
    ki, nj, words = tr.shape
    bits = words * 16 // 256
    if bits < 1 or words * 16 != 256 * bits:
        raise ValueError("bad trellis tail dim %d (not 256*K/16)" % words)
    perm_i = tile_perm_inv()
    # Decode all tiles in one batch, then un-permute each 16x16 tile to row-major.
    flat = decode_tiles_lut(cb, tr.reshape(ki * nj, words), bits)   # (ki*nj, 256) TC order
    rm = flat[:, perm_i].reshape(ki, nj, 16, 16)                    # row-major tiles
    out = rm.transpose(0, 2, 1, 3).reshape(ki * 16, nj * 16)
    return out.astype(np.float16)


def weight_from_what(w_hat, suh, svh) -> np.ndarray:
    """The core algebra: W = diag(suh) . H . w_hat . H . diag(svh), in fp32.

    Kept separate from the decode so the Hadamard/sign algebra can be tested against the folded
    form without depending on the codebook.
    """
    h = had128()
    w = _had_rows(np.asarray(w_hat, dtype=np.float32), h)
    w = _had_cols(w, h)
    w = w * np.asarray(suh, dtype=np.float32)[:, None]
    w = w * np.asarray(svh, dtype=np.float32)[None, :]
    return w


def folded_from_what(x, w_hat, suh, svh) -> np.ndarray:
    """The same product without building W: y = H(x . suh) @ w_hat . H . svh."""
    x = np.asarray(x, dtype=np.float32)
    h = had128()
    xh = _had_cols(x * np.asarray(suh, dtype=np.float32)[None, :], h)
    z = xh @ np.asarray(w_hat, dtype=np.float32)
    return _had_cols(z, h) * np.asarray(svh, dtype=np.float32)[None, :]


def reconstruct_weight(trellis, suh, svh, cb: int) -> np.ndarray:
    """Materialize the original-basis weight W = diag(suh) . H . W_hat . H . diag(svh) (fp16)."""
    return weight_from_what(decode_weight_hat(trellis, cb), suh, svh).astype(np.float16)


def folded_forward(x, trellis, suh, svh, cb: int) -> np.ndarray:
    """The decode-time GEMV without materializing W: y = H(x . suh) @ W_hat . H . svh.

    `x` is (tokens, in).  This must equal `x @ reconstruct_weight(...)` up to fp16 rounding; the
    test checks exactly that, which pins the sign/Hadamard algebra of both paths.
    """
    return folded_from_what(x, decode_weight_hat(trellis, cb), suh, svh)


# ---------------------------------------------------------------------------------------------------
# Quantized token embedding (exllamav3 ngram_codec), opt-in for Qwen4-35B-A3B-exl3.
#
# The checkpoint has `embed_tokens.trellis` I16 [n_vocab, words] and `embed_tokens.signs` F16
# [groups, group_dim].  Rows are `groups` back-to-back rings of `1 + group_dim*K/16` uint16 words:
# word 0 is the fp16 scale, the rest is a bitstream whose low-K fields are the trellis symbols.
# A ring decodes to `hadamard(decode_mul1(state) * scale) * signs[g]`.  The C++ packer
# (`src/artifact/exl3_pack.cpp`, `stage_quant_embedding`) runs the same arithmetic.
# ---------------------------------------------------------------------------------------------------


def hadamard_rotate(x: np.ndarray) -> np.ndarray:
    """Orthonormal Walsh-Hadamard over the last (power-of-two) dimension, upstream butterfly order."""
    x = np.asarray(x, dtype=np.float32)
    shape, n = x.shape, x.shape[-1]
    if n & (n - 1):
        raise ValueError("hadamard_rotate: last dimension must be a power of two")
    x = x.reshape(-1, n)
    h = 1
    while h < n:
        x = x.reshape(-1, n // (2 * h), 2, h)
        x = np.stack((x[:, :, 0] + x[:, :, 1], x[:, :, 0] - x[:, :, 1]), axis=2)
        h *= 2
    return (x.reshape(shape) * (n ** -0.5)).astype(np.float32)


def unpack_embedding_rings(packed: np.ndarray, K: int, group_dim: int = 256):
    """(N, words) I16/U16 rings -> (states (N, group_dim) uint16, scales (N,) fp16).

    `words = 1 + group_dim*K//16`; the stream word count is `words - 1`, read cyclically for the
    tail-biting window.  With K=6 and words=97 (Qwen4), group_dim comes back as 256.
    """
    p = np.ascontiguousarray(packed).astype(np.uint16)
    n_words = p.shape[1]
    n_stream = n_words - 1
    derived_dim = n_stream * 16 // K
    if derived_dim != group_dim or n_stream * 16 != group_dim * K:
        raise ValueError(f"ring words {n_words} imply dim {derived_dim} at K={K}, expected {group_dim}")
    scales = p[:, 0].copy().view(np.float16)
    stream = p[:, 1:].astype(np.int64)
    bit = np.arange(group_dim, dtype=np.int64) * K
    w0 = bit >> 4
    w1 = (w0 + 1) % n_stream
    window = stream[:, w0] | (stream[:, w1] << 16)
    symbols = (window >> (bit & 15)) & ((1 << K) - 1)
    states = np.zeros_like(symbols)
    for j in range((15 + K) // K):
        states |= np.roll(symbols, j, axis=1) << (j * K)
    return (states & 0xFFFF).astype(np.uint16), scales


def dequant_embedding_rows(
    packed: np.ndarray,
    signs: np.ndarray,
    K: int | None = None,
    group_dim: int = 256,
    hidden_size: int | None = None,
    codebook: np.ndarray | None = None,
) -> np.ndarray:
    """Decode quantized token-embedding rows to fp32 [N, hidden_size].

    `packed` is [N, groups * (1 + group_dim*K/16)] int16; `signs` is [groups, group_dim] fp16.
    `K=None` derives K from the ring width (Qwen4: 776/8 = 97 words -> K=6).  Pass an explicit K
    only for a synthetic fixture; it must satisfy `words == 1 + group_dim*K/16` or this raises.
    """
    from .codebook import mul1_lut

    packed = np.ascontiguousarray(packed)
    signs = np.ascontiguousarray(signs)
    if packed.ndim != 2 or signs.ndim != 2 or signs.shape[1] != group_dim:
        raise ValueError("dequant_embedding_rows: bad packed/signs shapes")
    groups = signs.shape[0]
    if packed.shape[1] % groups:
        raise ValueError("dequant_embedding_rows: row words not divisible by group count")
    words = packed.shape[1] // groups
    if K is None:
        K = (words - 1) * 16 // group_dim
        if words != 1 + group_dim * K // 16:
            raise ValueError("dequant_embedding_rows: cannot derive K from the ring width")
    if K < 1 or K > 8 or words != 1 + group_dim * K // 16:
        raise ValueError(f"dequant_embedding_rows: K={K} does not fit {words} words x {group_dim}")
    if hidden_size is None:
        hidden_size = groups * group_dim
    if hidden_size > groups * group_dim:
        raise ValueError("dequant_embedding_rows: hidden_size exceeds groups * group_dim")
    cb = mul1_lut() if codebook is None else codebook
    sg = signs.astype(np.uint16).copy().view(np.float16).astype(np.float32)
    decoded = []
    for g in range(groups):
        states, scales = unpack_embedding_rings(packed[:, g * words:(g + 1) * words], K, group_dim)
        ring = cb[states].astype(np.float32) * scales.astype(np.float32)[:, None]
        decoded.append(hadamard_rotate(ring) * sg[g][None, :])
    return np.concatenate(decoded, axis=1)[:, :hidden_size]

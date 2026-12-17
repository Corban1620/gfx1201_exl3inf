from __future__ import annotations
import os
from typing_extensions import override
import torch
from ..constants import PAGE_SIZE
from ..model import Config
from .cache import CacheLayer
from typing import TYPE_CHECKING
from exllamav3.ext import exllamav3_ext as ext
from ..util.pinned_arena import PinnedArena
if TYPE_CHECKING:
    from ..modules import Attention
import numpy as np

# Opt-in: keep the four quantized KV tensors of each layer in page-locked host memory and hand the
# kernels zero-copy CUDA aliases (PinnedArena + ext.pinned_cuda_view), so a long context no longer
# consumes VRAM for KV. The QSA indexer planes in cache/qsa.py call super().alloc() and allocate
# raw_k/pooled on `device` themselves, so they stay in VRAM; only the K/V loads become PCIe reads.
# This is meant for sparse QSA decode, where a step gathers only ~2048 selected tokens per layer
# rather than walking the whole cache. Default 0 leaves the all-VRAM path byte-for-byte unchanged.
_kv_host = os.environ.get("EXL3_KV_HOST", "0") != "0"


def _align256(nbytes: int) -> int:
    return (nbytes + 255) // 256 * 256


class CacheLayer_quant(CacheLayer):

    def __init__(
        self,
        config: Config | None,
        attention: Attention,
        cache_id: int,
        max_num_tokens: int,
        k_bits: int,
        v_bits: int,
        compand_a: float = 0.0,
    ):
        super().__init__(config, attention, cache_id, max_num_tokens)
        self.compand_a = compand_a

        assert max_num_tokens % PAGE_SIZE == 0, \
            f"max_num_tokens must be a multiple of {PAGE_SIZE}."
        assert (2 <= k_bits <= 8) and (2 <= v_bits <= 8), "quantized cache must be from 2 to 8 bits"

        self.shape = (
            (max_num_tokens // PAGE_SIZE, PAGE_SIZE, attention.num_kv_heads, attention.head_dim)
            if attention else None
        )

        self.k_bits = k_bits
        self.v_bits = v_bits
        self.token_dim = attention.num_kv_heads * attention.head_dim
        self.qshape_k = ((max_num_tokens // PAGE_SIZE, PAGE_SIZE, self.token_dim // 32 * k_bits) if attention else None)
        self.qshape_v = ((max_num_tokens // PAGE_SIZE, PAGE_SIZE, self.token_dim // 32 * v_bits) if attention else None)
        self.qshape_s = ((max_num_tokens // PAGE_SIZE, PAGE_SIZE, self.token_dim // 32) if attention else None)

        self.qk = None
        self.qv = None
        self.sk = None
        self.sv = None
        self.device = None
        self._kv_arena = None
        self._kv_host_tensors = None


    def _alloc_pinned_kv(self, device: torch.device):
        """Allocate qk/qv/sk/sv as zero-copy CUDA aliases of one mapped, page-locked host arena.

        The QSA indexer planes are allocated by QSAPlanes.alloc on `device` after this returns, so
        raw_k/pooled stay in VRAM; only the quantized K/V reads and writes cross PCIe. That is a
        deliberate fit for sparse QSA decode, where each layer gathers ~2048 selected tokens per
        step instead of streaming the whole context -- the host read penalty stays bounded. Dense
        full-context attention over these aliases would hammer PCIe and is not the target.

        All four flat CPU tensors live at 256-byte-aligned offsets in a single PinnedArena, which is
        zeroed once here; one device alias per tensor is made with cudaHostGetDevicePointer. The
        aliases are non-owning, so the arena and the host tensors are held on self to outlive them
        and are released in free(). Any failure raises instead of falling back to VRAM: removing KV
        from VRAM is the entire point of this profile.
        """
        qk_nbytes = int(np.prod(self.qshape_k)) * torch.int.itemsize
        qv_nbytes = int(np.prod(self.qshape_v)) * torch.int.itemsize
        sk_nbytes = int(np.prod(self.qshape_s)) * torch.half.itemsize
        sv_nbytes = int(np.prod(self.qshape_s)) * torch.half.itemsize

        off_qk = 0
        off_qv = _align256(off_qk + qk_nbytes)
        off_sk = _align256(off_qv + qv_nbytes)
        off_sv = _align256(off_sk + sk_nbytes)
        total = off_sv + sv_nbytes

        dev_index = device.index if device.index is not None else 0
        arena = None
        try:
            # Memory registered with the driver belongs to the device current at registration and
            # the alias must be on that device (same pattern as Linear.pin_linears).
            with torch.cuda.device(device):
                arena = PinnedArena(
                    total, f"Pinned KV cache of layer {self.cache_id}", mapped = True, required = True
                )
                base = arena.tensor
                base.zero_()

                def host_view(offset, nbytes, dtype, shape):
                    return base[offset : offset + nbytes].view(dtype).view(shape)

                qk_h = host_view(off_qk, qk_nbytes, torch.int, self.qshape_k)
                qv_h = host_view(off_qv, qv_nbytes, torch.int, self.qshape_v)
                sk_h = host_view(off_sk, sk_nbytes, torch.half, self.qshape_s)
                sv_h = host_view(off_sv, sv_nbytes, torch.half, self.qshape_s)

                self._kv_arena = arena
                self._kv_host_tensors = (qk_h, qv_h, sk_h, sv_h)
                self.qk = ext.pinned_cuda_view(qk_h, dev_index)
                self.qv = ext.pinned_cuda_view(qv_h, dev_index)
                self.sk = ext.pinned_cuda_view(sk_h, dev_index)
                self.sv = ext.pinned_cuda_view(sv_h, dev_index)
        except Exception as e:
            self.qk = self.qv = self.sk = self.sv = None
            self._kv_host_tensors = None
            self._kv_arena = None
            if arena is not None:
                arena.close()
            raise RuntimeError(
                f"EXL3_KV_HOST: could not allocate pinned host KV for layer {self.cache_id} ({e})"
            ) from e


    @override
    def alloc(self, device: torch.device):
        self.device = device
        if _kv_host and device.type == "cuda" and self.shape is not None:
            self._alloc_pinned_kv(device)
            return
        self.qk = torch.zeros(self.qshape_k, dtype = torch.int, device = device) if self.shape else None
        self.qv = torch.zeros(self.qshape_v, dtype = torch.int, device = device) if self.shape else None
        self.sk = torch.zeros(self.qshape_s, dtype = torch.half, device = device) if self.shape else None
        self.sv = torch.zeros(self.qshape_s, dtype = torch.half, device = device) if self.shape else None


    @override
    def free(self):
        self.device = None
        self.qk = None
        self.qv = None
        self.sk = None
        self.sv = None
        arena = self._kv_arena
        self._kv_host_tensors = None
        self._kv_arena = None
        if arena is not None:
            arena.close()


    def get_qkv(self):
        # Raw quantized tensors for attention kernels with online dequant; no temp allocation
        return self.qk, self.sk, self.qv, self.sv, self.k_bits, self.v_bits

    def update_kv_direct(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        # Quantize new contiguous K/V rows (bsz, length, kv_heads, head_dim) straight into the
        # paged quantized cache at positions cache_seqlens..+length
        ext.quant_cache_paged(
            k.contiguous(), self.qk, self.sk,
            v.contiguous(), self.qv, self.sv,
            cache_seqlens, block_table,
            PAGE_SIZE,
            length,
            self.compand_a,
            True
        )

    @override
    def get_kv(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor, sliding_window: int = -1):
        k = torch.empty(self.shape, dtype = torch.half, device = self.device)
        v = torch.empty(self.shape, dtype = torch.half, device = self.device)
        ext.dequant_cache_paged(self.qk, self.sk, k, self.qv, self.sv, v, cache_seqlens, block_table, PAGE_SIZE, sliding_window, self.compand_a)
        return k, v


    @override
    def update_kv(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        ext.quant_cache_paged(
            k, self.qk, self.sk,
            v, self.qv, self.sv,
            cache_seqlens, block_table,
            PAGE_SIZE,
            length,
            self.compand_a,
            False
        )


    @override
    def copy_page(self, source: CacheLayer_quant, from_page: int, to_page: int, num_tokens: int):
        assert self.qshape_k == source.qshape_k
        assert self.qshape_v == source.qshape_v
        self.qk[to_page, :num_tokens, :].copy_(source.qk[from_page, :num_tokens, :], non_blocking = True)
        self.qv[to_page, :num_tokens, :].copy_(source.qv[from_page, :num_tokens, :], non_blocking = True)
        self.sk[to_page, :num_tokens, :].copy_(source.sk[from_page, :num_tokens, :], non_blocking = True)
        self.sv[to_page, :num_tokens, :].copy_(source.sv[from_page, :num_tokens, :], non_blocking = True)


    @override
    def get_tensors(self):
        return [self.qk, self.qv, self.sk, self.sv]


    @override
    def storage_size(self):
        return (
            np.prod(self.qshape_k) * torch.int.itemsize +
            np.prod(self.qshape_v) * torch.int.itemsize +
            2 * np.prod(self.qshape_s) * torch.half.itemsize
        )


    @override
    def overhead_size(self):
        return 2 * np.prod(self.shape[2:]) * torch.half.itemsize


    @override
    def tp_export(self, plan):
        return {
            "cls": CacheLayer_quant,
            "args": {
                "cache_id": self.cache_id,
                "max_num_tokens": self.max_num_tokens,
                "k_bits": self.k_bits,
                "v_bits": self.v_bits,
            }
        }
from __future__ import annotations
import os
from typing_extensions import override
import numpy as np
import torch
from .cache import CacheLayer
from .fp16 import CacheLayer_fp16
from .quant import CacheLayer_quant
from ..constants import PAGE_SIZE
from exllamav3.ext import exllamav3_ext as ext
from ..util.pinned_arena import PinnedArena

# Opt-in: keep the QSA indexer's per-token RAW keys in page-locked host memory and hand the kernels a
# zero-copy CUDA alias via PinnedArena + ext.pinned_cuda_view (same pattern as cache/quant.py). Only the
# pool-update kernel reads raw_k; every scorer, top-k and attention path reads pooled only, so a host
# alias is bit-exact -- no arithmetic is performed on raw_k in place. pooled deliberately stays in VRAM.
# Default 0 leaves the all-VRAM path byte-for-byte unchanged; pinning failure raises rather than falling
# back to VRAM.
_qsa_raw_host = os.environ.get("EXL3_QSA_RAW_HOST", "0") != "0"


class QSAPlanes:
    """
    Mixin adding the QSA indexer's side planes to a K/V cache layer: per-token RAW indexer keys
    (unnormed, unroped) and per-4-token-block POOLED keys (fp32 mean -> norm -> rope at block
    start, written once a block completes). PAGE_SIZE is a multiple of the compress ratio, so
    blocks never straddle pages and page sharing / copy-on-write / defrag carry the planes along
    with the KV they describe. The planes stay fp16 whatever the K/V storage is: they are the
    input to every block score, and 128 + 32 values per token is small next to the K/V.
    """

    def _init_planes(self, attention, max_num_tokens: int):
        idx = attention.qsa_indexer
        assert idx is not None
        self.index_head_dim = idx.head_dim
        self.compress_ratio = idx.compress_ratio
        assert PAGE_SIZE % self.compress_ratio == 0
        num_pages = max_num_tokens // PAGE_SIZE
        self.raw_k_shape = (num_pages, PAGE_SIZE, self.index_head_dim)
        self.pooled_shape = (num_pages, PAGE_SIZE // self.compress_ratio, self.index_head_dim)
        self.raw_k = None
        self.pooled = None
        self._raw_host = None
        self._raw_arena = None

    def _alloc_raw_host(self, device: torch.device):
        """Allocate raw_k as a zero-copy CUDA alias of one mapped, page-locked host arena.

        Only the pool-update kernel reads raw_k, and it writes only pooled, so the alias is bit-exact.
        The alias is non-owning: the zeroed host tensor and the arena are held on self to outlive it and
        are released in free(). Any failure raises instead of silently falling back to VRAM.
        """
        raw_nbytes = int(np.prod(self.raw_k_shape)) * torch.half.itemsize
        dev_index = device.index if device.index is not None else 0
        arena = None
        try:
            # Memory registered with the driver belongs to the device current at registration and the
            # alias must be on that device (same pattern as cache/quant.py and Linear.pin_linears).
            with torch.cuda.device(device):
                arena = PinnedArena(
                    raw_nbytes, f"Pinned QSA raw keys of layer {self.cache_id}",
                    mapped = True, required = True
                )
                base = arena.tensor
                base.zero_()
                host = base[:raw_nbytes].view(torch.half).view(self.raw_k_shape)
                self._raw_arena = arena
                self._raw_host = host
                self.raw_k = ext.pinned_cuda_view(host, dev_index)
        except Exception as e:
            self.raw_k = None
            self._raw_host = None
            self._raw_arena = None
            if arena is not None:
                arena.close()
            raise RuntimeError(
                f"EXL3_QSA_RAW_HOST: could not allocate pinned host raw keys for layer {self.cache_id} ({e})"
            ) from e

    @override
    def alloc(self, device: torch.device):
        super().alloc(device)
        if _qsa_raw_host and device.type == "cuda":
            self._alloc_raw_host(device)
        else:
            self.raw_k = torch.zeros(self.raw_k_shape, dtype = torch.half, device = device)
        self.pooled = torch.zeros(self.pooled_shape, dtype = torch.half, device = device)

    @override
    def free(self):
        super().free()
        self.raw_k = None
        self.pooled = None
        arena = self._raw_arena
        self._raw_host = None
        self._raw_arena = None
        if arena is not None:
            arena.close()

    @override
    def copy_page(self, source, from_page: int, to_page: int, num_tokens: int):
        super().copy_page(source, from_page, to_page, num_tokens)
        self.raw_k[to_page, :num_tokens].copy_(source.raw_k[from_page, :num_tokens], non_blocking = True)
        nb = (num_tokens + self.compress_ratio - 1) // self.compress_ratio
        self.pooled[to_page, :nb].copy_(source.pooled[from_page, :nb], non_blocking = True)

    @override
    def get_tensors(self):
        return super().get_tensors() + [self.raw_k, self.pooled]

    @override
    def storage_size(self):
        return super().storage_size() + \
            (np.prod(self.raw_k_shape) + np.prod(self.pooled_shape)) * torch.half.itemsize


class CacheLayer_qsa(QSAPlanes, CacheLayer_fp16):
    """fp16 KV cache layer with the QSA indexer planes."""

    def __init__(
        self,
        config,
        attention,
        cache_id: int,
        max_num_tokens: int,
    ):
        super().__init__(config, attention, cache_id, max_num_tokens)
        self._init_planes(attention, max_num_tokens)

    @override
    def tp_export(self, plan):
        return {
            "cls": CacheLayer_qsa,
            "args": {
                "cache_id": self.cache_id,
                "max_num_tokens": self.max_num_tokens
            }
        }


class CacheLayer_qsa_quant(QSAPlanes, CacheLayer_quant):
    """Quantized KV cache layer (CacheLayer_quant packing, read online by the dense and the
    gathered sparse attention kernels) with the fp16 QSA indexer planes."""

    def __init__(
        self,
        config,
        attention,
        cache_id: int,
        max_num_tokens: int,
        k_bits: int,
        v_bits: int,
        compand_a: float = 0.0,
    ):
        super().__init__(config, attention, cache_id, max_num_tokens, k_bits, v_bits, compand_a)
        self._init_planes(attention, max_num_tokens)

    @override
    def tp_export(self, plan):
        return {
            "cls": CacheLayer_qsa_quant,
            "args": {
                "cache_id": self.cache_id,
                "max_num_tokens": self.max_num_tokens,
                "k_bits": self.k_bits,
                "v_bits": self.v_bits,
            }
        }

"""
CPU-only checks for the opt-in EXL3_KV_HOST path in cache/quant.py.

The real path needs a mapped pinned arena and a CUDA alias from the driver. Here the arena and
pinned_cuda_view are replaced by host-only stand-ins so the flat layout, zeroing, alias wiring,
teardown and failure behavior are checked without a GPU. The two plain-allocation tests pin the
default and non-CUDA behavior, which must stay unchanged.
"""
import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from exllamav3.cache import quant as qmod


pytestmark = pytest.mark.nogpu


def make_layer(k_bits = 8, v_bits = 8):
    attn = SimpleNamespace(num_kv_heads = 2, head_dim = 256)
    return qmod.CacheLayer_quant(None, attn, 0, 4096, k_bits, v_bits)


class FakeArena:
    """A page-size-rounded byte mapping, pre-filled so the code's zero_() is observable."""

    def __init__(self, nbytes, what, mapped = False, required = False):
        self.size = (nbytes + 4095) // 4096 * 4096
        self.what = what
        self.mapped = mapped
        self.required = required
        self.tensor = torch.frombuffer(bytearray(self.size), dtype = torch.uint8)
        self.tensor.fill_(0xA5)
        self.closed = False

    def close(self):
        self.closed = True


class FakeAlias:
    """Non-owning stand-in for the CUDA view, keeping a reference to its host tensor."""

    def __init__(self, host, index):
        self.host = host
        self.device_index = index
        self.dtype = host.dtype
        self.shape = host.shape

    def data_ptr(self):
        return self.host.data_ptr()


def patch_pinned_path(monkeypatch, view_fn = None):
    arenas = []
    aliases = []

    def make_arena(nbytes, what, mapped = False, required = False):
        arena = FakeArena(nbytes, what, mapped, required)
        arenas.append(arena)
        return arena

    def cuda_view(t, idx):
        alias = FakeAlias(t, idx)
        aliases.append(alias)
        return alias

    monkeypatch.setattr(qmod, "_kv_host", True)
    # Creating torch.device("cuda", 0) needs no driver; entering the real context manager would.
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(qmod, "PinnedArena", make_arena)
    monkeypatch.setattr(qmod.ext, "pinned_cuda_view", view_fn or cuda_view)
    return arenas, aliases


def test_default_path_unchanged(monkeypatch):
    monkeypatch.setattr(qmod, "_kv_host", False)
    layer = make_layer()
    layer.alloc(torch.device("cpu"))
    try:
        assert layer.qk.shape == layer.qshape_k and layer.qk.dtype == torch.int
        assert layer.qv.shape == layer.qshape_v and layer.qv.dtype == torch.int
        assert layer.sk.shape == layer.qshape_s and layer.sk.dtype == torch.half
        assert layer.sv.shape == layer.qshape_s and layer.sv.dtype == torch.half
        assert all(t.device.type == "cpu" and not torch.count_nonzero(t) for t in layer.get_tensors())
        assert layer.get_qkv()[:4] == (layer.qk, layer.sk, layer.qv, layer.sv)
        assert layer.storage_size() == (
            np.prod(layer.qshape_k) * 4 + np.prod(layer.qshape_v) * 4 + 2 * np.prod(layer.qshape_s) * 2
        )
        assert layer._kv_arena is None and layer._kv_host_tensors is None
    finally:
        layer.free()
    assert layer.qk is layer.qv is layer.sk is layer.sv is None


def test_flag_on_cpu_device_still_plain(monkeypatch):
    # The flag is scoped to CUDA; a CPU device must keep the ordinary allocation path.
    monkeypatch.setattr(qmod, "_kv_host", True)
    layer = make_layer()
    layer.alloc(torch.device("cpu"))
    try:
        assert all(t.device.type == "cpu" for t in layer.get_tensors())
        assert layer._kv_arena is None and layer._kv_host_tensors is None
    finally:
        layer.free()


def test_pinned_path_layout_wiring_and_free(monkeypatch):
    arenas, aliases = patch_pinned_path(monkeypatch)
    layer = make_layer(k_bits = 8, v_bits = 4)
    layer.alloc(torch.device("cuda", 0))
    try:
        assert len(arenas) == 1
        arena = arenas[0]
        assert arena.mapped and arena.required and "layer 0" in arena.what

        host = layer._kv_host_tensors
        assert layer._kv_arena is arena
        assert [t.shape for t in host] == [
            layer.qshape_k, layer.qshape_v, layer.qshape_s, layer.qshape_s
        ]
        assert [t.dtype for t in host] == [torch.int, torch.int, torch.half, torch.half]
        base = arena.tensor.data_ptr()
        for t in host:
            assert (t.data_ptr() - base) % 256 == 0   # 256-byte-aligned offsets in the arena
            assert not torch.count_nonzero(t)          # arena zeroed once before the views
        assert arena.size >= sum(t.numel() * t.element_size() for t in host)

        assert len(aliases) == 4
        assert [a.host for a in aliases] == list(host)
        assert all(a.device_index == 0 for a in aliases)
        assert layer.get_qkv()[:4] == (layer.qk, layer.sk, layer.qv, layer.sv)
        assert layer.get_tensors() == [layer.qk, layer.qv, layer.sk, layer.sv]
        assert layer.storage_size() == (
            np.prod(layer.qshape_k) * 4 + np.prod(layer.qshape_v) * 4 + 2 * np.prod(layer.qshape_s) * 2
        )
    finally:
        layer.free()
    assert arena.closed                                # pinned mapping released on free()
    assert layer.qk is layer.qv is layer.sk is layer.sv is None
    assert layer._kv_arena is None and layer._kv_host_tensors is None


def test_pinned_failure_raises_without_vram_fallback(monkeypatch):
    def failing_view(t, idx):
        raise RuntimeError("no device pointer")

    arenas, _ = patch_pinned_path(monkeypatch, failing_view)
    layer = make_layer()
    with pytest.raises(RuntimeError, match = "EXL3_KV_HOST"):
        layer.alloc(torch.device("cuda", 0))
    assert arenas and arenas[0].closed
    assert layer.qk is layer.qv is layer.sk is layer.sv is None
    assert layer._kv_arena is None and layer._kv_host_tensors is None

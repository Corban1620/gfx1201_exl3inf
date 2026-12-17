"""
CPU-only checks for the opt-in EXL3_QSA_RAW_HOST path in cache/qsa.py.

The real path needs a mapped pinned arena and a CUDA alias from the driver. Here the arena and
pinned_cuda_view are replaced by host-only stand-ins so the layout, zeroing, alias wiring, teardown
and failure behavior are checked without a GPU. torch.zeros is patched to record which device each
plane requests, so we can also pin that pooled stays device-resident and that the flag-off path is
unchanged even on a CUDA device.
"""
import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from exllamav3.cache import qsa as qmod


pytestmark = pytest.mark.nogpu


class FakeBase:
    """Stand-in for CacheLayer: QSAPlanes is a mixin and calls super().alloc()/free()."""

    def __init__(self):
        self.cache_id = 0
        self.alloc_calls = 0
        self.free_calls = 0

    def alloc(self, device):
        self.alloc_calls += 1

    def free(self):
        self.free_calls += 1

    def copy_page(self, source, from_page, to_page, num_tokens):
        pass

    def get_tensors(self):
        return []

    def storage_size(self):
        return 0


class PlanesStub(qmod.QSAPlanes, FakeBase):
    pass


def make_planes(head_dim = 128, compress_ratio = 4, max_num_tokens = 4096):
    attn = SimpleNamespace(qsa_indexer = SimpleNamespace(head_dim = head_dim, compress_ratio = compress_ratio))
    planes = PlanesStub()
    planes._init_planes(attn, max_num_tokens)
    return planes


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
    """Non-owning stand-in for the CUDA view: reports a cuda device and holds its host tensor."""

    def __init__(self, host, index):
        self.host = host
        self.device_index = index
        self.device = torch.device("cuda", index)
        self.dtype = host.dtype
        self.shape = host.shape

    def data_ptr(self):
        return self.host.data_ptr()


def patch_zeros(monkeypatch):
    """Record the device/shape/dtype of each torch.zeros call without touching a GPU."""
    calls = []
    real_zeros = torch.zeros

    def fake_zeros(shape, dtype = None, device = None):
        calls.append((tuple(shape), dtype, device))
        return real_zeros(shape, dtype = dtype)

    monkeypatch.setattr(qmod.torch, "zeros", fake_zeros)
    return calls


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

    monkeypatch.setattr(qmod, "_qsa_raw_host", True)
    # Creating torch.device("cuda", 0) needs no driver; entering the real context manager would.
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(qmod, "PinnedArena", make_arena)
    monkeypatch.setattr(qmod.ext, "pinned_cuda_view", view_fn or cuda_view)
    zeros = patch_zeros(monkeypatch)
    return arenas, aliases, zeros


def test_default_path_unchanged(monkeypatch):
    monkeypatch.setattr(qmod, "_qsa_raw_host", False)
    planes = make_planes()
    planes.alloc(torch.device("cpu"))
    try:
        assert planes.raw_k.shape == planes.raw_k_shape
        assert planes.pooled.shape == planes.pooled_shape
        assert planes.raw_k.dtype == planes.pooled.dtype == torch.half
        assert all(t.device.type == "cpu" and not torch.count_nonzero(t) for t in planes.get_tensors())
        assert planes.get_tensors() == [planes.raw_k, planes.pooled]
        assert planes.storage_size() == (np.prod(planes.raw_k_shape) + np.prod(planes.pooled_shape)) * 2
        assert planes._raw_arena is None and planes._raw_host is None
        assert planes.alloc_calls == 1
    finally:
        planes.free()
    assert planes.raw_k is planes.pooled is None
    assert planes.free_calls == 1


def test_flag_on_cpu_device_still_plain(monkeypatch):
    # The flag is scoped to CUDA; a CPU device must keep the ordinary allocation path.
    monkeypatch.setattr(qmod, "_qsa_raw_host", True)
    planes = make_planes()
    planes.alloc(torch.device("cpu"))
    try:
        assert all(t.device.type == "cpu" for t in planes.get_tensors())
        assert planes._raw_arena is None and planes._raw_host is None
    finally:
        planes.free()


def test_flag_off_cuda_still_plain(monkeypatch):
    # Even on CUDA, flag-off must allocate both planes with plain torch.zeros on the device.
    monkeypatch.setattr(qmod, "_qsa_raw_host", False)
    zeros = patch_zeros(monkeypatch)
    dev = torch.device("cuda", 0)
    planes = make_planes()
    planes.alloc(dev)
    try:
        assert [(c[0], c[1], c[2]) for c in zeros] == [
            (planes.raw_k_shape, torch.half, dev),
            (planes.pooled_shape, torch.half, dev),
        ]
        assert planes._raw_arena is None and planes._raw_host is None
    finally:
        planes.free()


def test_pinned_path_layout_wiring_and_free(monkeypatch):
    arenas, aliases, zeros = patch_pinned_path(monkeypatch)
    dev = torch.device("cuda", 0)
    planes = make_planes()
    planes.alloc(dev)
    try:
        assert len(arenas) == 1
        arena = arenas[0]
        assert arena.mapped and arena.required
        assert "raw keys" in arena.what and "layer 0" in arena.what

        host = planes._raw_host
        assert planes._raw_arena is arena
        assert host.shape == planes.raw_k_shape and host.dtype == torch.half
        assert host.device.type == "cpu"
        assert host.data_ptr() == arena.tensor.data_ptr()   # single tensor, aligned offset 0
        assert not torch.count_nonzero(host)                # arena zeroed once before the view
        nbytes = int(np.prod(planes.raw_k_shape)) * torch.half.itemsize
        assert arena.size == ((nbytes + 4095) // 4096) * 4096

        assert len(aliases) == 1
        assert aliases[0].host is host and aliases[0].device_index == 0
        assert aliases[0].shape == planes.raw_k_shape and aliases[0].dtype == torch.half
        assert aliases[0].device.type == "cuda"
        assert planes.raw_k is aliases[0]

        # pooled still comes from torch.zeros on the device, after the alias is wired.
        assert [(c[0], c[1], c[2]) for c in zeros] == [(planes.pooled_shape, torch.half, dev)]
        assert planes.pooled.shape == planes.pooled_shape
        assert planes.get_tensors() == [planes.raw_k, planes.pooled]
        assert planes.storage_size() == (np.prod(planes.raw_k_shape) + np.prod(planes.pooled_shape)) * 2
        assert planes.alloc_calls == 1
    finally:
        planes.free()
    assert arena.closed                                     # pinned mapping released on free()
    assert planes.raw_k is planes.pooled is None
    assert planes._raw_arena is None and planes._raw_host is None
    assert planes.free_calls == 1


def test_pinned_failure_raises_without_vram_fallback(monkeypatch):
    def failing_view(t, idx):
        raise RuntimeError("no device pointer")

    arenas, _, _ = patch_pinned_path(monkeypatch, failing_view)
    planes = make_planes()
    with pytest.raises(RuntimeError, match = "EXL3_QSA_RAW_HOST"):
        planes.alloc(torch.device("cuda", 0))
    assert arenas and arenas[0].closed
    assert planes.raw_k is planes.pooled is None
    assert planes._raw_arena is None and planes._raw_host is None

"""
Reference test for add_sigmoid_gate_proj (z += x * sigmoid(y @ w)), the fused shared-expert gate used for
batches of up to 32 rows. The gate logit is a block-wide sum broadcast to all 1024 threads, so a wrong
broadcast shows up as a wrong gate. The one-hot case puts the whole dot product in thread 0. Checked against
an fp32 torch reference. Rejects (TORCH_CHECK): wrong dtypes, w not (dim, 1), y or z not the size of x, and
non-contiguous operands (rows are read at a flat dim stride).
"""

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext


def reference(x, y, z, w):
    return z + x * torch.sigmoid(y.float() @ w.float())


@pytest.mark.parametrize("bsz", [1, 4, 32])
@pytest.mark.parametrize("dim", [256, 2048, 4096])
@torch.inference_mode()
def test_add_sigmoid_gate_proj(device, bsz, dim):
    x = torch.randn(bsz, dim, dtype = torch.float, device = device)
    y = torch.randn(bsz, dim, dtype = torch.half, device = device)
    z = torch.randn(bsz, dim, dtype = torch.float, device = device)
    w = (torch.randn(dim, 1, device = device) / dim ** 0.5).half()
    ref_z = reference(x, y, z, w)
    ext.add_sigmoid_gate_proj(x, y, z, w)
    torch.testing.assert_close(z, ref_z, rtol = 1e-4, atol = 1e-4)


@torch.inference_mode()
def test_add_sigmoid_gate_proj_one_hot(device):
    bsz, dim = 32, 2048
    x = torch.ones(bsz, dim, dtype = torch.float, device = device)
    y = torch.zeros(bsz, dim, dtype = torch.half, device = device)
    y[:, 0] = 1.0
    z = torch.zeros(bsz, dim, dtype = torch.float, device = device)
    w = torch.zeros(dim, 1, dtype = torch.half, device = device)
    w[0, 0] = 0.5
    for _ in range(20):
        z.zero_()
        ext.add_sigmoid_gate_proj(x, y, z, w)
        torch.testing.assert_close(z, torch.full_like(z, 0.62245935), rtol = 1e-5, atol = 1e-5)



def assert_device_ok(device):
    # A failed launch would leave an error for the next op on the device
    torch.cuda.synchronize(device)
    assert torch.ones(8, device = device).sum().item() == 8


@pytest.mark.parametrize("bsz, dim", [(0, 256), (4, 0)])
@torch.inference_mode()
def test_add_sigmoid_gate_proj_empty(device, bsz, dim):
    # No rows: nothing to do. dim 0: the gate logit is an empty dot product (0), but x and z are empty too, so there
    # is still nothing to write
    zbuf = torch.full((64,), 7.0, device = device)
    ext.add_sigmoid_gate_proj(torch.empty(bsz, dim, device = device), torch.empty(bsz, dim, dtype = torch.half, device = device),
                              zbuf[8:8].view(bsz, dim), torch.empty(dim, 1, dtype = torch.half, device = device))
    assert (zbuf == 7.0).all()
    with pytest.raises(RuntimeError, match = "incorrect datatype"):
        ext.add_sigmoid_gate_proj(torch.empty(bsz, dim, device = device).half(), torch.empty(bsz, dim, dtype = torch.half, device = device),
                                  zbuf[8:8].view(bsz, dim), torch.empty(dim, 1, dtype = torch.half, device = device))
    assert_device_ok(device)


@torch.inference_mode()
def test_add_sigmoid_gate_proj_rejects(device):
    x = torch.randn(4, 256, device = device)
    y = torch.randn(4, 256, device = device).half()
    z = torch.randn(4, 256, device = device)
    w = torch.randn(256, 1, device = device).half()
    with pytest.raises(RuntimeError, match = "incompatible shapes"):
        ext.add_sigmoid_gate_proj(x, y[:2], z, w)
    with pytest.raises(RuntimeError, match = "incompatible shapes"):
        ext.add_sigmoid_gate_proj(x, y, z[:2], w)
    with pytest.raises(RuntimeError, match = "contiguous"):
        ext.add_sigmoid_gate_proj(x, y, torch.randn(256 * 2, 4, device = device).t()[:, ::2], w)
    with pytest.raises(RuntimeError, match = "contiguous"):
        ext.add_sigmoid_gate_proj(x, torch.randn(256, 4, device = device).half().t(), z, w)
    assert_device_ok(device)


@torch.inference_mode()
def test_add_sigmoid_gate_proj_routed_fold_matches_old_path(device):
    """Routed-copy fold in BC_BlockSparseMLP::run_bszN_rdna: the kernel now starts z from the
    routed rows (z = routed + sh * sigmoid(y @ w)) instead of a preceding dst.copy_(routed) +
    add_sigmoid_gate_proj. The Python binding stays 4-arg, so the fold is exercised exactly as
    the C++ caller composes it: dst preloaded with routed, then the gate kernel. The old path
    (copy_ + addcmul_) is compared against that composition, including the vanishing-gate case
    where the result must still equal routed.
    """
    bsz, dim = 4, 2048
    torch.manual_seed(4321)
    routed = torch.randn(bsz, dim, dtype = torch.float, device = device)
    sh = torch.randn(bsz, dim, dtype = torch.float, device = device)
    y = torch.randn(bsz, dim, dtype = torch.half, device = device)
    w = (torch.randn(dim, 1, device = device) / dim ** 0.5).half()

    old = routed.clone()
    old.addcmul_(torch.sigmoid(y.float() @ w.float()), sh)

    new = routed.clone()  # the fold's z = routed[idx] base, via the 4-arg binding
    ext.add_sigmoid_gate_proj(sh, y, new, w)

    max_abs = (new - old).abs().max().item()
    print(f"add_sigmoid_gate_proj routed-fold max abs diff: {max_abs:.3e}")
    assert max_abs < 1e-4, f"max abs diff {max_abs} >= 1e-4"

    # vanishing gate: sigmoid(y @ w) ~ 0 (constant positive w, y = -100 -> dot << 0), so the
    # result must still be exactly the routed copy
    y_tiny = torch.full((bsz, dim), -100.0, dtype = torch.half, device = device)
    w_tiny = torch.full((dim, 1), 0.1, dtype = torch.half, device = device)
    new_tiny = routed.clone()
    ext.add_sigmoid_gate_proj(sh, y_tiny, new_tiny, w_tiny)
    torch.testing.assert_close(new_tiny, routed, rtol = 1e-4, atol = 1e-4)
    assert_device_ok(device)


@torch.inference_mode()
def test_add_sigmoid_gate_proj_matches_old_path(device):
    """A/B against the pre-fusion shared-expert gate in BC_BlockSparseMLP::run_bszN_rdna:

        g = sigmoid(y.float() @ w.float())   # (bsz, 1)
        dst.addcmul_(g, sh)                  # dst += g * sh

    Real Qwen4 shapes: sh/dst (4, 2048) fp32, y (4, 2048) fp16, w (2048, 1) fp16.
    """
    bsz, dim = 4, 2048
    torch.manual_seed(1234)
    sh = torch.randn(bsz, dim, dtype = torch.float, device = device)
    y = torch.randn(bsz, dim, dtype = torch.half, device = device)
    w = (torch.randn(dim, 1, device = device) / dim ** 0.5).half()
    dst0 = torch.randn(bsz, dim, dtype = torch.float, device = device)

    g = torch.sigmoid(y.float() @ w.float())
    old = dst0 + g * sh

    new = dst0.clone()
    ext.add_sigmoid_gate_proj(sh, y, new, w)

    max_abs = (new - old).abs().max().item()
    print(f"add_sigmoid_gate_proj max abs diff: {max_abs:.3e}")
    assert max_abs < 1e-3, f"max abs diff {max_abs} >= 1e-3"
    assert_device_ok(device)

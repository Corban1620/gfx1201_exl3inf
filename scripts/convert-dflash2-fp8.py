#!/usr/bin/env python3
"""Quantize the BF16 DFlash2 drafter's projection weights to FP8 E4M3 with
E8M0 block scales (block = 1 row x 32 cols), in the layout ExLlamaV3's
Linear.load_fp16 E8M0 path dequantizes at load (`<key>.scale` uint8 grid).

Only Linear projection weights are converted; norms, conv kernels and the
candidate-selector codebooks stay BF16. Output loads through the existing
DFlash2DraftModel path unchanged.
"""
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

SRC = Path("models/Qwen4-DFlash2-bf16")
DST = Path("models/Qwen4-DFlash2-FP8")
BLOCK = 32

PROJ_MARKERS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def quantize(w_bf16):
    w = w_bf16.float()
    rows, cols = w.shape
    assert cols % BLOCK == 0, w.shape
    blocks = w.view(rows, cols // BLOCK, BLOCK)
    amax = blocks.abs().amax(dim=-1).clamp(min=1e-12)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    scale_byte = (exp + 127).to(torch.uint8)
    scaled = blocks / torch.exp2(exp).unsqueeze(-1)
    packed = scaled.reshape(rows, cols).to(torch.float8_e4m3fn)
    # validate round-trip in the loader's arithmetic
    deq = (packed.float().view(rows, cols // BLOCK, BLOCK) * torch.exp2(exp).unsqueeze(-1))
    deq = deq.reshape(rows, cols).half()
    return packed, scale_byte, deq


def main():
    src = load_file(str(SRC / "model.safetensors"))
    out = {}
    for k, v in src.items():
        is_proj = v.dtype == torch.bfloat16 and v.dim() == 2 and (
            any(m in k for m in PROJ_MARKERS) or k == "fc.weight")
        if is_proj:
            packed, scale, deq = quantize(v)
            out[k] = packed
            out[k.rsplit(".weight", 1)[0] + ".scale"] = scale
            err = (deq.float() - v.float()).abs()
            rel = err.max().item() / v.float().abs().max().item()
            print(f"{k}: {list(v.shape)} -> fp8, maxabs={err.max().item():.6f} rel={rel:.5f}")
        else:
            out[k] = v
    DST.mkdir(parents=True, exist_ok=True)
    save_file(out, str(DST / "model.safetensors"), metadata={"format": "pt"})
    shutil.copy(SRC / "config.json", DST / "config.json")
    print("wrote", DST, len(out), "tensors")


if __name__ == "__main__":
    main()

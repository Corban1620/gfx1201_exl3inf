#!/usr/bin/env python3
"""Quantize the BF16 DFlash2 drafter's projection weights to INT8 with
per-output-row scales, in the layout ExLlamaV3's Linear.load_fp16 handles:
  <key>.weight        int8 [out, in]   (round(w / scale_row))
  <key>.weight_scale  float32 [out, 1] (amax / 127 per row)
The loader casts int8->fp16 and multiplies by the transposed scale at load.
Near-lossless vs FP8 E4M3 (127 levels/row vs ~8 effective FP8 levels).
Codebooks/norms/conv stay BF16.
"""
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

SRC = Path("models/Qwen4-DFlash2-bf16")
DST = Path("models/Qwen4-DFlash2-INT8")

PROJ_MARKERS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def quantize(w_bf16):
    w = w_bf16.float()
    amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = amax / 127.0
    q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
    deq = (q.float() * scale).half()
    return q, scale.float(), deq


def main():
    src = load_file(str(SRC / "model.safetensors"))
    out = {}
    for k, v in src.items():
        is_proj = v.dtype == torch.bfloat16 and v.dim() == 2 and (
            any(m in k for m in PROJ_MARKERS) or k == "fc.weight")
        if is_proj:
            q, scale, deq = quantize(v)
            out[k] = q
            out[k.rsplit(".weight", 1)[0] + ".weight_scale"] = scale
            err = (deq.float() - v.float()).abs()
            rel = err.max().item() / v.float().abs().max().item()
            print(f"{k}: {list(v.shape)} -> int8, maxabs={err.max().item():.6f} rel={rel:.5f}")
        else:
            out[k] = v
    DST.mkdir(parents=True, exist_ok=True)
    save_file(out, str(DST / "model.safetensors"), metadata={"format": "pt"})
    shutil.copy(SRC / "config.json", DST / "config.json")
    print("wrote", DST, len(out), "tensors")


if __name__ == "__main__":
    main()

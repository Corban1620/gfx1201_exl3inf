#!/usr/bin/env python3
"""Convert jnjn/Qwen4-35B-A3B-Dflash2-NVFP4-vLLM-VocaTrim to the BF16 DFlash2
layout understood by ExLlamaV3's DFlash2DraftModel.

Packed NVFP4 tensors (U8, two E2M1 values per byte along the packed dim) are
unpacked and rescaled with their per-row/group FP8 scales and global scale_2.
Everything else is copied verbatim. lm_head/d2t/scale tensors are dropped:
the BF16 drafter has no lm_head tensor (it shares the target head).

Nibble order is auto-selected by correlation against the reference BF16
checkpoint in models/Qwen4-DFlash2-bf16.
"""
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

SRC = Path("models/Qwen4-DFlash2-NVFP4-vLLM-VocaTrim")
REF = Path("models/Qwen4-DFlash2-bf16")
DST = Path("models/Qwen4-DFlash2-NVFP4-converted")

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def unpack(packed, scales, scale2, order):
    rows, cols2 = packed.shape
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    first, second = (lo, hi) if order == "lo_first" else (hi, lo)
    vals = torch.stack([first, second], dim=-1).reshape(rows, cols2 * 2)
    signs = torch.where((vals & 0x8) != 0, -1.0, 1.0)
    mags = E2M1[(vals & 0x7).long()]
    w = signs * mags
    groups = w.reshape(rows, -1, 16)
    s = scales.float().unsqueeze(-1) * float(scale2.float().reshape(-1)[0])
    return (groups * s).reshape(rows, cols2 * 2)


def main():
    src = load_file(str(SRC / "model.safetensors"))
    ref = load_file(str(REF / "model.safetensors"))
    packed_names = [k for k, v in src.items()
                    if k.endswith(".weight") and v.dtype == torch.uint8]
    print("packed tensors:", len(packed_names))

    # Auto-select nibble order by correlation on the first packed tensor.
    probe = packed_names[0]
    results = {}
    for order in ("lo_first", "hi_first"):
        dq = unpack(src[probe], src[probe + "_scale"], src[probe + "_scale_2"], order)
        r = ref[probe].float()
        if dq.shape != r.shape:
            print(probe, "shape mismatch", dq.shape, r.shape)
            continue
        corr = torch.corrcoef(torch.stack([dq.flatten(), r.flatten()]))[0, 1].item()
        results[order] = corr
        print(f"{probe} order={order} corr={corr:.6f}")
    order = max(results, key=results.get)
    print("selected order:", order)

    out = {}
    for k, v in src.items():
        if k == "d2t" or k.startswith("lm_head"):
            continue
        if k.endswith("_scale") or k.endswith("_scale_2"):
            continue
        if k in packed_names:
            dq = unpack(v, src[k + "_scale"], src[k + "_scale_2"], order)
            out[k] = dq.to(torch.bfloat16)
            r = ref[k].float()
            corr = torch.corrcoef(torch.stack([dq.flatten(), r.flatten()]))[0, 1].item()
            md = (dq - r).abs().max().item()
            print(f"{k}: corr={corr:.5f} maxabs_vs_bf16={md:.5f} shape={list(dq.shape)}")
        else:
            out[k] = v

    missing = set(ref) - set(out)
    extra = set(out) - set(ref)
    print("missing vs ref:", sorted(missing))
    print("extra vs ref:", sorted(extra))
    assert not missing and not extra, "tensor set mismatch with BF16 reference"

    DST.mkdir(parents=True, exist_ok=True)
    save_file(out, str(DST / "model.safetensors"), metadata={"format": "pt"})
    shutil.copy(REF / "config.json", DST / "config.json")
    print("wrote", DST, len(out), "tensors")


if __name__ == "__main__":
    main()

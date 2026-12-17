#!/usr/bin/env python3
"""Add plain gated-residual `.weight` tensors to the Mia-AiLab 2.67bpw quant.

That quant stores `input_mix_weight_down/up` as EXL3 `mcg` tensors, but ExLlamaV3's
hyperconnections module expects plain `.weight`. Reconstruct each small tensor to fp16
and put it in a supplementary safetensors shard; all original files stay symlinked.
"""
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from exllamav3.modules.quant.exl3 import LinearEXL3

SRC = Path("models/Qwen4-35B-A3B-EXL3-16GB")
DST = Path("models/Qwen4-35B-A3B-EXL3-16GB-fixed")
DST.mkdir(parents=True, exist_ok=True)

index = json.loads((SRC / "model.safetensors.index.json").read_text())
wmap = index["weight_map"]

pat = re.compile(r"^(.*\.(?:attn|mlp)_hyper_connection\.input_mix_weight_(down|up))\.(mcg|suh|svh|trellis)$")
groups = {}
for key in wmap:
    m = pat.match(key)
    if m:
        groups.setdefault(m.group(1), {})[m.group(3)] = key
print("tensor groups:", len(groups))

fixed = {}
for i, (base, parts) in enumerate(sorted(groups.items())):
    need = ("mcg", "suh", "svh", "trellis")
    if any(p not in parts for p in need):
        raise SystemExit(f"missing {need} for {base}")
    shard = wmap[parts["trellis"]]
    with safe_open(str(SRC / shard), framework="pt") as f:
        tensors = {p: f.get_tensor(parts[p]).cuda() for p in need}
    trellis = tensors["trellis"]
    k = int(trellis.shape[-1] // 16)
    in_features, out_features = {
        "down": (int(tensors["suh"].numel()), int(tensors["svh"].numel())),
        "up": (int(tensors["suh"].numel()), int(tensors["svh"].numel())),
    }[base.rsplit("_", 1)[1]]
    lin = LinearEXL3(None, in_features, out_features,
                     suh=tensors["suh"], svh=tensors["svh"],
                     trellis=trellis, mcg=tensors["mcg"], out_dtype=torch.half)
    w = lin.get_weight_tensor().cpu()
    # ExLlamaV3 expects checkpoint orientation: down [rank, hc_dim], up [hc_dim, rank]
    w = w.T.contiguous().to(torch.bfloat16)
    fixed[base + ".weight"] = w
    del tensors, lin, w
    if i % 20 == 0:
        torch.cuda.empty_cache()
        print(f"  {i}/{len(groups)}")

out_shard = "hc-fp16.safetensors"
save_file(fixed, str(DST / out_shard), metadata={"format": "pt"})
print("wrote", out_shard, len(fixed), "tensors", sum(v.numel() * v.element_size() for v in fixed.values()) / 1e6, "MB")

# Symlink every original file, then replace the index
for p in SRC.iterdir():
    link = DST / p.name
    if link.exists():
        continue
    link.symlink_to(p.resolve())
(DST / "model.safetensors.index.json").unlink()
for k in fixed:
    wmap[k] = out_shard
index["weight_map"] = wmap
(DST / "model.safetensors.index.json").write_text(json.dumps(index))
print("patched directory:", DST)

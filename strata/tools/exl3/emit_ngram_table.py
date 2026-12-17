"""Emit a tiny synthetic EXL3 n-gram table (`ngram_embedding.safetensors`) plus its expected decoded rows,
for src/kernels/ple_exl3_parity.cpp.  Uses the numpy spec (tools/exl3/ngram.py) as the oracle.

    python3 tools/exl3/emit_ngram_table.py --out <dir>
    python3 tools/exl3/emit_ngram_table.py --out <dir> --row-dim 128 --K 8   # Qwen4-35B ng8 profile

The default row width (160) is unchanged; K now defaults to 8 (ng8).  A Qwen4 build must pass
--row-dim 128 --K 8 (or set STRATA_PLE_ROW_DIM / STRATA_PLE_K) so the fixture matches its compiled
PLE_HEAD_DIM and row width.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from exl3 import ngram                                             # noqa: E402

# The multipliers are the same in Qwen3.8 and Qwen4-35B (read from the latter's safetensors header).
LAYER_MULTIPLIERS = np.array([23703573157769, 20109073645365, 8052911324071], dtype=np.int64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--K", type=int, default=int(os.environ.get("STRATA_PLE_K", "8")))
    ap.add_argument("--row-dim", type=int, default=ngram.ROW_DIM)
    ap.add_argument("--ple-layer", type=int, default=int(os.environ.get("STRATA_PLE_LAYER", "1")))
    ap.add_argument("--seed", type=int, default=99)
    args = ap.parse_args()
    from safetensors.numpy import save_file

    # words_per_row's default is resolved at call time (ngram.py), so an explicit dim keeps this
    # consistent even when the module-level ROW_DIM was fixed at import from the environment.
    dim = args.row_dim
    ngram.ROW_DIM = dim
    ngram.HEAD_BIAS_DIM = dim
    rows, K, heads = args.rows, args.K, 16
    rng = np.random.default_rng(args.seed)
    assert rows % heads == 0
    assert dim % 16 == 0 and dim * K % 16 == 0

    prefix = f"model.language_model.layers.{args.ple_layer}.ple.ple_embedding.ngram_embedding"
    rings = np.zeros((rows, ngram.words_per_row(K, dim)), dtype=np.int16)
    for r in range(rows):
        sym = rng.integers(0, 1 << K, size=dim, dtype=np.int64)
        st = np.zeros(dim, dtype=np.int64)
        for j in range((15 + K) // K):
            st |= np.roll(sym, j) << (j * K)
        rings[r] = ngram.pack_row((st & 0xFFFF).astype(np.uint16), np.float16(rng.uniform(0.01, 0.1)), K)

    sizes = np.full(heads, rows // heads, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    head_bias = (rng.standard_normal((heads, dim)) * 0.05).astype(np.float16)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file({
        prefix + ".shard_0.trellis": rings,
        prefix + ".head_bias": head_bias,
        prefix + ".head_offsets": offsets,
        prefix + ".head_vocab_sizes": sizes,
        prefix + ".layer_multipliers": LAYER_MULTIPLIERS,
    }, str(out / "ngram_embedding.safetensors"))

    cb = ngram.mul1_codebook()
    exp = np.stack([ngram.decode_table_row(r, rings[r], K, cb, head_bias.astype(np.float32), offsets)
                    for r in range(rows)]).astype(np.float32)
    exp.tofile(str(out / "expected.f32"))
    print("wrote %s: rows=%d K=%d dim=%d words=%d" % (out / "ngram_embedding.safetensors", rows, K, dim,
                                                      ngram.words_per_row(K, dim)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

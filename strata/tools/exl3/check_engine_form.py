"""The engine-form transforms of the EXL3 loader, in numpy, checked against what the loader staged.

    strata-exl3-pack <model_dir> --dump <dir>            # the loader's staged bytes, one file per role
    python3 tools/exl3/check_engine_form.py <model_dir> <dir>

The oracle is `llama.cpp`'s converter (`conversion/qwen4exp.py` and the mixins it inherits from
`conversion/qwen.py`), which is what the engine's own GGUF packs are built with:

    - the v-head reorder (`_LinearAttentionVReorderBase`): HF stores the v heads grouped by k head,
      `[G0_v0 G0_v1 G0_v2 G1_v0 ...]`, the engine pairs v head `h` with k head `h % 16` (tiled).
    - `A_log` -> `-exp(A_log)`: the GDN gate multiplies the softplus by it.
    - the zero-centred gammas: HF stores `w`, the engine's RMSNorm reads `1 + w`.
    - the indexer q/k projections are stored [out][in] for `bf16_gemv` (a row of `n_in` per output).

A mismatch means the loader's staging is wrong, never the oracle.  This is a manual check: it needs
the downloaded model, and the role list is the one `strata-exl3-pack --dump` writes.

`--qwen4` is the opt-in profile for Qwen4-35B-A3B-exl3: 40 layers, N_V=32, conv/value channels
8192/4096, hc_lr=256, and the quantized token embedding (`.trellis` + `.signs`).  The 22-role set is
identical; only the geometry used to compute the expectations changes.  Without the flag every
number and every line of output is the original Qwen3.8 check.
"""
from __future__ import annotations

import json
import pathlib
import sys
from dataclasses import dataclass, replace

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import exl3                                                              # noqa: E402
from exl3.codebook import CB_3INST, CB_MCG, CB_MUL1                      # noqa: E402


@dataclass(frozen=True)
class Profile:
    """Geometry the expectations are computed from.  Mirrors `strata::core::ModelGeometry`."""

    n_k: int = 16
    n_v: int = 48
    head: int = 128
    conv_ch: int = 10240
    value_dim: int = 6144
    hc_lr: int = 320
    # None: derive from the trellis ring width.  For this checkpoint 776 words / 8 groups = 97
    # words per group -> K = (97 - 1) * 16 / 256 = 6 (NOT 5; (776/8-1)/16 is 6).
    embed_k: int | None = None
    embed_groups: int = 8
    group_dim: int = 256
    n_layers: int = 48


DEFAULT = Profile()
QWEN4 = Profile(n_v=32, conv_ch=8192, value_dim=4096, hc_lr=256, n_layers=40)

# Kept for callers that imported these module constants; the defaults are unchanged.
N_K, N_V, HEAD = DEFAULT.n_k, DEFAULT.n_v, DEFAULT.head
V_PER_K = N_V // N_K
CONV_CH, VALUE_DIM = DEFAULT.conv_ch, DEFAULT.value_dim
LAYER = "model.language_model.layers."

# PLE lives at HF layer 1 in *both* families; verified from Qwen4's own weight map
# (`model.language_model.layers.1.ple.key_proj.weight` et al.).  Do not change for --qwen4.
PLE_LAYER = 1

# (engine name, hf base, kind, transform); kind: f32, bf16, exl3
ROLES = [
    ("blk.0.ssm_a", LAYER + "0.linear_attn.A_log", "f32", "neg_exp_v"),
    ("blk.0.ssm_dt.bias", LAYER + "0.linear_attn.dt_bias", "f32", "v1"),
    ("blk.0.ssm_alpha.weight", LAYER + "0.linear_attn.in_proj_a.weight", "bf16", "vrow"),
    ("blk.0.ssm_beta.weight", LAYER + "0.linear_attn.in_proj_b.weight", "bf16", "vrow"),
    ("blk.0.ssm_conv1d.weight", LAYER + "0.linear_attn.conv1d.weight", "f32", "conv_v"),
    ("blk.0.hc_attn_norm.weight", LAYER + "0.attn_hyper_connection.hc_norm.weight", "f32", "norm1"),
    ("blk.0.hc_ffn_norm.weight", LAYER + "0.mlp_hyper_connection.hc_norm.weight", "f32", "norm1"),
    ("blk.3.attn_q_norm.weight", LAYER + "3.self_attn.q_norm.weight", "f32", "norm1"),
    ("blk.3.attn_k_norm.weight", LAYER + "3.self_attn.k_norm.weight", "f32", "norm1"),
    ("blk.3.indexer.q_norm.weight", LAYER + "3.self_attn.indexer.q_layernorm.weight", "f32", "norm1"),
    ("blk.3.indexer.k_norm.weight", LAYER + "3.self_attn.indexer.k_layernorm.weight", "f32", "norm1"),
    ("blk.1.ple_norm_key.weight", LAYER + f"{PLE_LAYER}.ple.norm_key.weight", "f32", "norm1"),
    ("blk.1.ple_norm_query.weight", LAYER + f"{PLE_LAYER}.ple.norm_query.weight", "f32", "norm1"),
    ("blk.1.ple_norm_conv.weight", LAYER + f"{PLE_LAYER}.ple.norm_conv.weight", "f32", "norm1"),
    ("output_hc_norm.weight", "model.language_model.hyper_connection_mixer.hc_norm.weight", "f32", "norm1"),
    ("blk.3.indexer.q_proj.weight", LAYER + "3.self_attn.indexer.index_qk_proj", "bf16", "split_q"),
    ("blk.3.indexer.k_proj.weight", LAYER + "3.self_attn.indexer.index_qk_proj", "bf16", "split_k"),
    ("blk.0.ffn_gate_inp.weight", LAYER + "0.mlp.gate.weight", "bf16", "id"),                 # control
    ("blk.0.ffn_gate_shexp.weight", LAYER + "0.mlp.shared_expert.gate_proj", "exl3", "id"),    # control
    ("blk.0.attn_qkv.weight", LAYER + "0.linear_attn.in_proj_qkv", "exl3", "trellis_qkv"),
    ("blk.0.attn_gate.weight", LAYER + "0.linear_attn.in_proj_z", "exl3", "trellis_z"),
    ("blk.0.ssm_out.weight", LAYER + "0.linear_attn.out_proj", "exl3", "trellis_in"),
]


def reorder_v(a: np.ndarray, dim: int, head_dim: int, p: Profile = DEFAULT) -> np.ndarray:
    """`_LinearAttentionVReorderBase._reorder_v_heads`: grouped -> tiled along `dim`."""
    n_k, v_per_k = p.n_k, p.n_v // p.n_k
    shape = list(a.shape)
    ns = shape[:dim] + [n_k, v_per_k, head_dim] + shape[dim + 1:]
    a = a.reshape(ns)
    perm = list(range(len(ns)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return np.ascontiguousarray(a.transpose(perm).reshape(shape))


class Model:
    """The model's shards, read directly: the numpy backend of `safetensors` refuses BF16."""

    def __init__(self, d: str):
        self.dir = pathlib.Path(d)
        self.map = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]
        self._hdr: dict[str, tuple[str, dict]] = {}

    def _header(self, shard: str):
        if shard not in self._hdr:
            import struct
            with open(self.dir / shard, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self._hdr[shard] = (str(self.dir / shard), json.loads(f.read(n)))
        return self._hdr[shard]

    def get(self, name: str) -> np.ndarray:
        import struct
        path, hdr = self._header(self.map[name])
        t = hdr[name]
        dt = {"F32": np.float32, "F16": np.float16, "I16": np.int16, "BF16": np.uint16}[t["dtype"]]
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            base = 8 + n
            f.seek(base + t["data_offsets"][0])
            raw = f.read(t["data_offsets"][1] - t["data_offsets"][0])
        a = np.frombuffer(raw, dtype=dt).reshape(t["shape"])
        if dt is np.uint16:                                  # BF16
            return (a.astype(np.uint32) << 16).view(np.float32)
        return a

    def tensor_info(self, name: str):
        """(dtype, shape) from the shard header, without reading the tensor's bytes."""
        _, hdr = self._header(self.map[name])
        return hdr[name]["dtype"], hdr[name]["shape"]

    def exl3(self, base: str):
        tr = self.get(base + ".trellis").astype(np.int16)
        suh = self.get(base + ".suh")
        svh = self.get(base + ".svh")
        cb = CB_MUL1 if base + ".mul1" in self.map else (CB_MCG if base + ".mcg" in self.map else CB_3INST)
        return tr, suh, svh, cb


def head_index(n: int, p: Profile = DEFAULT) -> tuple[list[int], list[int]]:
    """(src, dst) for `n` heads: tiled head `t` comes from grouped head
    `(t % n_k) * v_per_k + t / n_k`."""
    n_k, n_v = p.n_k, p.n_v
    v_per_k = n_v // n_k
    src = [((t % n_k) * v_per_k + t // n_k) for t in range(n_v)]
    dst = list(range(n_v))
    return [i for s in src for i in range(s * n, (s + 1) * n)], [i for d in dst for i in range(d * n, (d + 1) * n)]


def exl3_form(m: Model, hf: str, what: str, p: Profile = DEFAULT) -> bytes:
    """The loader's host trellis|suh|svh for one EXL3 linear, permuted where the converter reorders.

    A v head is 128 = 8 tiles, so the reorder moves whole 16-row tiles: `trellis_qkv`/`trellis_z` are
    the output dim (the j tiles and `svh`), `trellis_in` the input dim (the i tiles and `suh`).
    """
    tr, suh, svh, _ = m.exl3(hf)
    tr, suh, svh = tr.copy(), suh.copy(), svh.copy()
    tiles = p.head // 16
    if what == "id":
        pass
    elif what in ("trellis_qkv", "trellis_z"):
        j0 = (p.conv_ch - p.value_dim) // 16 if what == "trellis_qkv" else 0
        src = [j0 + ((t % p.n_k) * (p.n_v // p.n_k) + t // (p.n_v // p.n_k)) * tiles + r
               for t in range(p.n_v) for r in range(tiles)]
        dst = [j0 + t * tiles + r for t in range(p.n_v) for r in range(tiles)]
        tr[:, dst, :] = tr[:, src, :]
        s_src, s_dst = head_index(p.head, p)
        svh[[j0 * 16 + i for i in s_dst]] = svh[[j0 * 16 + i for i in s_src]]
    elif what == "trellis_in":
        src = [((t % p.n_k) * (p.n_v // p.n_k) + t // (p.n_v // p.n_k)) * tiles + r
               for t in range(p.n_v) for r in range(tiles)]
        dst = [t * tiles + r for t in range(p.n_v) for r in range(tiles)]
        tr[dst, :, :] = tr[src, :, :]
        s_src, s_dst = head_index(p.head, p)
        suh[s_dst] = suh[s_src]
    else:
        raise ValueError("unknown trellis transform " + what)
    return tr.tobytes() + suh.tobytes() + svh.tobytes()


def bf16(a: np.ndarray) -> np.ndarray:
    """The loader's f32->bf16 (`f32_to_bf16`): round by adding half an ulp to the magnitude bits."""
    bits = np.ascontiguousarray(a, dtype="<f4").view(np.uint32)
    return (((bits + np.uint32(0x8000)) & np.uint32(0xFFFF0000)) >> np.uint32(16)).astype(np.uint16)


def bf16_to_f32(a: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(a, dtype="<u2").astype(np.uint32) << np.uint32(16)).view("<f4")


def expected(m: Model, hf: str, kind: str, what: str, p: Profile = DEFAULT):
    """(bytes, exact) - exact for the integer trellis, a tolerance comparison otherwise."""
    if kind == "exl3":
        return exl3_form(m, hf, what, p), True
    if what in ("split_q", "split_k"):
        tr, suh, svh, cb = m.exl3(hf)
        w = exl3.reconstruct_weight(tr, suh, svh, cb)          # [in, out]
        rows = slice(0, 512) if what == "split_q" else slice(512, None)
        a = np.ascontiguousarray(w[:, rows].T)                 # [out][in], the engine's bf16_gemv layout
        return bf16(a).tobytes(), False
    a = m.get(hf)
    if what == "norm1":
        a = a + np.float32(1.0)
    elif what == "neg_exp_v":
        a = reorder_v(-np.exp(a.astype(np.float64)).astype(np.float32), 0, 1, p)
    elif what in ("v1", "vrow"):
        a = reorder_v(a, 0, 1, p)
    elif what == "conv_v":
        a = a.reshape(a.shape[0], -1)
        a = np.concatenate([a[:p.conv_ch - p.value_dim], reorder_v(a[p.conv_ch - p.value_dim:], 0, p.head, p)], axis=0)
    return (bf16(a).tobytes() if kind == "bf16" else np.ascontiguousarray(a, dtype="<f4").tobytes(), False)


def check_embedding(m: Model, dump_dir: pathlib.Path, p: Profile, n_rows: int = 4) -> int:
    """Opt-in (`--check-embed`) parity for Qwen4's quantized token embedding.

    Derives K from the ring width, decodes a few rows with the numpy reference, and compares them
    with a `token_embd.weight.bin` dump if one is present (BF16 [n_vocab, hidden]).  With no dump,
    prints the reference values so the C++ packer's output can be diffed offline.
    """
    from exl3.reconstruct import dequant_embedding_rows

    prefix = "model.language_model.embed_tokens"
    dtype, shape = m.tensor_info(prefix + ".trellis")
    _, signs_shape = m.tensor_info(prefix + ".signs")
    groups, group_dim = p.embed_groups, p.group_dim
    words = shape[1] // groups
    K = p.embed_k if p.embed_k is not None else (words - 1) * 16 // group_dim
    print("embedding: trellis=%s %s signs=%s groups=%d group_dim=%d -> K=%d (%d words/group)"
          % (dtype, tuple(shape), tuple(signs_shape), groups, group_dim, K, words))
    packed = np.ascontiguousarray(m.get(prefix + ".trellis")[:n_rows]).view(np.uint16)
    # F16 comes back as np.float16: view the BITS, do not cast the numeric value.
    signs = np.ascontiguousarray(m.get(prefix + ".signs")).view(np.uint16).reshape(groups, group_dim)
    cfg = json.loads((m.dir / "config.json").read_text())
    hidden = int(cfg.get("text_config", cfg).get("hidden_size", groups * group_dim))
    want = dequant_embedding_rows(packed, signs, K=K, group_dim=group_dim, hidden_size=hidden)
    dump = dump_dir / "token_embd.weight.bin"
    if not dump.exists():
        print("embedding: no %s; reference row0[:8] = %s" % (dump.name, np.array2string(want[0, :8], precision=6)))
        return 0
    raw = np.fromfile(dump, dtype="<u2")
    if raw.size < n_rows * hidden:
        print("embedding: dump has only %d BF16 values, need %d for %d rows" % (raw.size, n_rows * hidden, n_rows))
        return 1
    got = bf16_to_f32(raw[:n_rows * hidden]).reshape(n_rows, hidden)
    if got.shape != want.shape:
        print("embedding: FAIL shape %s vs %s" % (got.shape, want.shape))
        return 1
    err = float(np.max(np.abs(got.astype(np.float64) - want.astype(np.float64))))
    # BF16 storage of an fp32 reference: about half an ulp of the value.
    ok = bool(np.allclose(got, want, rtol=8e-3, atol=1e-5))
    print("embedding: %s (max abs %.3g, %d rows x %d)" % ("PASS" if ok else "FAIL", err, n_rows, hidden))
    return 0 if ok else 1


def main() -> int:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print("usage: check_engine_form.py <model_dir> <dump_dir> [--qwen4] [--embed-k K] [--check-embed]")
        return 0 if args else 2
    model_dir, dump_dir = args[0], pathlib.Path(args[1])
    opts = args[2:]
    p = QWEN4 if "--qwen4" in opts else DEFAULT
    if "--embed-k" in opts:
        p = replace(p, embed_k=int(opts[opts.index("--embed-k") + 1]))
    m = Model(model_dir)
    bad = 0
    for engine, hf, kind, what in ROLES:
        want_bytes, exact = expected(m, hf, kind, what, p)
        got = np.fromfile(dump_dir / (engine + ".bin"), dtype=np.uint8)
        if exact:
            ok = got.tobytes() == want_bytes
            detail = "" if ok else " (%d vs %d bytes)" % (len(got), len(want_bytes))
        else:
            if kind == "bf16":
                want = (np.frombuffer(want_bytes, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
                g = (got.view("<u2").astype(np.uint32) << 16).view(np.float32)
            else:
                want = np.frombuffer(want_bytes, dtype="<f4")
                g = got.view("<f4")
            if g.shape != want.shape:
                ok, detail = False, " (shape %s vs %s)" % (g.shape, want.shape)
            else:
                ok = bool(np.allclose(g.astype(np.float64), want.astype(np.float64), rtol=2e-2, atol=1e-4))
                detail = "" if ok else " (max abs %.3g)" % float(np.max(np.abs(g - want)))
        print("%-32s %s%s" % (engine, "PASS" if ok else "FAIL", detail))
        bad += not ok
    print("check_engine_form: %d/%d roles match the converter" % (len(ROLES) - bad, len(ROLES)))
    if "--check-embed" in opts:
        bad += check_embedding(m, dump_dir, p)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
DFlash2-specific modules: grouped dynamic convolutions, the conv-wrapped
transformer block, and the top-k candidate selector.

Reference: the ``DFlash2DraftModel`` implementation in the ``dflash`` package.

The residual stream stays in fp32, matching the standard transformer path.
RMSNorm and convolution prepare outputs are fp16; convolution finish returns
fp32 before the residual add.
"""

from __future__ import annotations
import math
import os
from typing_extensions import override
import torch
import torch.nn.functional as F

from ...model.config import Config
from .. import Module, Linear, RMSNorm, Attention, GatedMLP
from ...util.tensor import to2

from ...ext import exllamav3_ext as ext


# Optional sampled DFlash2 proposals (EXL3_DF2_SAMPLE=1, default off): sequential coupled
# sampling that mirrors the greedy selector walk -- at each position the pairwise edge scores
# are recomputed from the token sampled at the previous position,
#   score_l(b) = unary_l(b) + <pred(prev) * gate_l, succ(b)>,
# the top-8 candidates by that corrected score form the proposal q_l =
# softmax(top8 scores / q_temp) (q_temp from EXL3_DF2_QTEMP, default 0.6, Radiance parity),
# x_l is drawn from q_l, and x_l becomes the predecessor for position l + 1. The candidate
# ids/probabilities are exported for Leviathan rejection sampling in the generator
# (params["draft_candidate_ids"/"draft_candidate_probs"], block layout with the anchor column
# first, exactly as the generator's DFlash harvest crops it), and conf stays q(x_l), the
# exported probability of the sampled token (anchor column 0). Flag off (or draft_temp <= 0,
# e.g. a greedy request) keeps the stock greedy walk byte-identical. The legacy independent
# per-row unary sampling remains reachable with EXL3_DF2_SAMPLE_INDEP=1 (and as the fallback
# when no hidden state / codebooks are supplied, e.g. legacy tensor-parallel callers that
# hand over candidates without the draft hidden state).
DF2_SAMPLE_TOP_K = 32
DF2_COUPLED_TOP_K = 8


def _parse_df2_qtemp(raw: str | None) -> float:
    """EXL3_DF2_QTEMP parsed at import: a positive finite float, else the 0.6 default."""
    try:
        val = float(raw) if raw is not None and str(raw).strip() != "" else 0.6
    except (TypeError, ValueError):
        return 0.6
    return val if math.isfinite(val) and val > 0.0 else 0.6


DF2_QTEMP = _parse_df2_qtemp(os.environ.get("EXL3_DF2_QTEMP"))


def _resolve_qtemp(q_temp: float | None) -> float:
    """Explicit q_temp argument wins, else the import-time DF2_QTEMP; invalid -> 0.6."""
    val = DF2_QTEMP if q_temp is None else q_temp
    try:
        val = float(val)
    except (TypeError, ValueError):
        return 0.6
    return val if math.isfinite(val) and val > 0.0 else 0.6


def df2_sample_enabled() -> bool:
    return os.environ.get("EXL3_DF2_SAMPLE", "0") not in ("", "0")


def df2_sample_indep_enabled() -> bool:
    return os.environ.get("EXL3_DF2_SAMPLE_INDEP", "0") not in ("", "0")


def sampled_candidate_probs(unary: torch.Tensor, draft_temp: float) -> torch.Tensor:
    """softmax(unary / draft_temp) over the candidate shortlist, renormalized [.., k]"""
    if not (math.isfinite(draft_temp) and draft_temp > 0.0):
        raise ValueError(f"draft_temp must be positive and finite, got {draft_temp!r}")
    return torch.softmax(unary.float() / draft_temp, dim = -1)


def sample_from_candidates(
    unary: torch.Tensor,
    cands: torch.Tensor,
    anchor_ids: torch.Tensor,
    draft_temp: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample one candidate per row from softmax(unary / draft_temp) over cands.

    unary [b, rows, k] scores (already scaled/softcapped as walk_block would), cands [b, rows, k]
    vocabulary ids, anchor_ids [b]. Returns (ids, conf, q_ids, q_probs) in block layout:
    ids [b, rows + 1] = [anchor, sampled...], conf [b, rows + 1] = [0, q(sampled)...], and the
    sparse proposal q as q_ids/q_probs [b, rows + 1, k] (the anchor column is a dummy one-hot
    the generator crops away). The sampled token is always inside q's support with q > 0 unless
    its softmax probability underflows to exactly 0.
    """
    if unary.shape != cands.shape or unary.dim() != 3:
        raise ValueError(f"sample_from_candidates: unary/cands must match [b, rows, k], got {tuple(unary.shape)} / {tuple(cands.shape)}")
    bsz, rows, k = unary.shape
    anchor_ids = anchor_ids.long().reshape(bsz)
    probs = sampled_candidate_probs(unary, draft_temp)
    idx = torch.multinomial(probs.reshape(bsz * rows, k), 1, generator = generator).reshape(bsz, rows)
    chosen = cands.long().gather(-1, idx[:, :, None])[:, :, 0]
    chosen_probs = probs.gather(-1, idx[:, :, None])[:, :, 0]
    out = torch.cat([anchor_ids[:, None], chosen], dim = 1)
    conf = torch.cat([torch.zeros((bsz, 1), dtype = chosen_probs.dtype, device = chosen_probs.device), chosen_probs], dim = 1)
    anchor_q_ids = anchor_ids[:, None, None].expand(bsz, 1, k)
    anchor_q_probs = torch.zeros((bsz, 1, k), dtype = probs.dtype, device = probs.device)
    anchor_q_probs[:, :, 0] = 1.0
    q_ids = torch.cat([anchor_q_ids, cands.long()], dim = 1)
    q_probs = torch.cat([anchor_q_probs, probs], dim = 1)
    return out, conf, q_ids, q_probs


def warmup_sampled_drafting(device, vocab_size: int, rows: int) -> None:
    """Pay the sampled path's first-call kernel loads at load time (EXL3_DF2_SAMPLE=1 only).

    The sampled walk launches eager torch kernels the greedy path never touches (cast +
    full-vocab topk, softmax, multinomial), and arming it also engages the generator's
    Leviathan verification (distribution replay and the residual cumsum/searchsorted over the
    vocabulary). On ROCm each such kernel loads its module on first use (~25-105 ms apiece in a
    fresh process, ~0.1-0.2 ms steady-state), so without a warmup the whole sum lands in the
    first sampled generation's completion time. One dummy sampled walk at realistic shapes
    (rows = block_size - 1, full vocab width) plus the same-shaped verification ops moves that
    cost to load. Best-effort by design: callers swallow failures, since a failed warmup only
    restores the stock first-call cost.
    """
    device = torch.device(device)
    # Same op sequence as walk_block_sampled on a bf16 head output: cast/scale, optional
    # softcap shape, top-32 over the full vocabulary, then the sampled draw.
    logits = torch.zeros((1, rows, vocab_size), dtype = torch.bfloat16, device = device)
    unary_logits = logits.float() * 1.0
    unary_logits = torch.tanh(unary_logits)
    unary, cands = torch.topk(unary_logits, min(DF2_SAMPLE_TOP_K, vocab_size), dim = -1, sorted = False)
    anchor_ids = torch.zeros((1,), dtype = torch.long, device = device)
    _, _, q_ids, q_probs = sample_from_candidates(unary, cands, anchor_ids, 1.0)
    # Coupled-walk shapes the greedy path also never touches: codebook embedding of the
    # sampled predecessor, the pairwise einsum over the unary shortlist, top-8 by corrected
    # score and its tempered softmax + draw.
    dummy_a = torch.zeros((1, 8), dtype = torch.bfloat16, device = device)
    dummy_b = torch.zeros((1, rows, unary.shape[-1], 8), dtype = torch.bfloat16, device = device)
    dummy_gate = torch.zeros((1, rows, 8), dtype = torch.bfloat16, device = device)
    dummy_scores = unary[:, 0] + torch.einsum("br,bkr->bk", (dummy_a * dummy_gate[:, 0]).float(), dummy_b[:, 0].float())
    dummy_top, _ = torch.topk(dummy_scores, min(DF2_COUPLED_TOP_K, unary.shape[-1]), dim = -1)
    dummy_q = torch.softmax(dummy_top.float() / _resolve_qtemp(None), dim = -1)
    _ = torch.multinomial(dummy_q.reshape(-1, dummy_q.shape[-1]), 1)
    # Verification-shaped ops the generator launches on the first sampled round: distribution
    # replay (clone/masked_fill/normalize over [1, V]), the sparse residual distribution
    # (clone/scatter_add_/clamp_/sum over [V]), its cumsum + searchsorted draw, and the
    # host readback of a candidate row.
    p = torch.softmax(unary_logits[:, 0, :], dim = -1)
    work = unary_logits.clone()[:, :1, :]
    masked = work.masked_fill(work < -1.0, 0.0)
    _ = masked / masked.sum(dim = -1, keepdim = True)
    _ = torch.sort(p[None, :], dim = -1, descending = True)
    residual = p[0].float().clone()
    residual.scatter_add_(0, cands[0, 0].long(), -q_probs[0, 1].float())
    residual.clamp_(min = 0.0)
    residual = residual / residual.sum()
    cumulative = residual.cumsum(dim = 0)
    _ = int(torch.searchsorted(
        cumulative, torch.tensor(0.5, dtype = cumulative.dtype, device = device), right = True,
    ).clamp(max = vocab_size - 1).item())
    _ = float(p[0, 0].item())
    _ = q_ids[0, 0].detach().cpu().tolist()
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _grouped_dynamic_convolve_torch(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.float().view(batch, length, groups, group_size)
    dynamic = dynamic.float().view(batch, length, base.shape[0], groups, 1)
    output = torch.zeros_like(blocks)
    for offset in range(min(base.shape[0], length)):
        values = blocks[:, : length - offset]
        kernel = base[offset].float().view(1, 1, groups, group_size)
        weights = kernel + dynamic[:, offset:, offset]
        output[:, offset:] += weights * values
    output = output.view(batch, length, hidden_size)
    if residual is not None:
        residual += output
        return residual
    return output.to(hidden.dtype)


def _grouped_dynamic_convolve(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Transcribed from dflash.model._grouped_dynamic_convolve.

    hidden  [b, l, H]; dynamic [b, l, taps, H//group_size] (any strides); base [taps, H].
    output[t] = sum_taps  base[tap] * x[t - tap] + dyn[tap][t] * x[t - tap]
    (causal; tap 0 = current position). Result has hidden's dtype, or, with residual (fp32
    [b, l, H]), is added into residual in place and residual is returned (the finish()
    variant's residual add, fused into the kernel).
    """
    # TODO: HIP version
    if not hidden.is_cuda or not ext.HAS_DFLASH2:
        return _grouped_dynamic_convolve_torch(hidden, dynamic, base, group_size, residual)
    hidden = hidden.contiguous()
    if residual is not None:
        ext.dflash2_dynconv(hidden, dynamic, base, residual, group_size, True)
        return residual
    output = torch.empty_like(hidden)
    ext.dflash2_dynconv(hidden, dynamic, base, output, group_size, False)
    return output


class DFlash2DynConv(Module):
    """Two-tap grouped dynamic conv (dflash ``GroupedDynamicCausalConv``).

    Checkpoint tensors (raw, unquantized, bf16):
      {key}.base_kernel        [2, kernel_size, hidden]   (prepare base, finish base)
      {key}.kernel_projection  Linear(hidden -> 2 * kernel_size * groups)

    prepare() uses fp16 input/output. finish() adds the fp32 result into the block's
    fp32 residual stream in place (one kernel, no separate add).
    """

    def __init__(
        self,
        config: Config,
        key: str,
        hidden_size: int,
        kernel_size: int,
        group_size: int,
        qmap: str | None = None,
    ):
        super().__init__(config, key, None)
        self.module_name = "DFlash2DynConv"
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.groups = hidden_size // group_size

        self.proj = Linear(
            config = config,
            key = f"{key}.kernel_projection",
            in_features = hidden_size,
            out_features = 2 * kernel_size * self.groups,
            qmap = qmap,
            trim_padded_out = True,
        )
        self.register_submodule(self.proj)

        self.base_kernel = None
        self.key_base_kernel = f"{key}.base_kernel"
        self.base_kernel_numel = 2 * kernel_size * hidden_size
        self.caps.update({"x_cpu": True})

    def optimizer_targets(self):
        return []

    @override
    def weights_numel(self):
        return self.base_kernel_numel + super().weights_numel()

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        self.base_kernel = self.config.stc.get_tensor(
            self.key_base_kernel, self.device, optional = False, allow_bf16 = True
        )
        expected_shape = (2, self.kernel_size, self.hidden_size)
        if self.base_kernel.shape != expected_shape:
            raise ValueError(
                f"Expected {self.key_base_kernel} shape {expected_shape}, "
                f"got {tuple(self.base_kernel.shape)}"
            )

    @override
    def unload(self):
        self.base_kernel = None
        super().unload()

    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.base_kernel is not None:
            t[self.key_base_kernel] = self.base_kernel.contiguous()
        return t

    def prepare(self, x: torch.Tensor, params: dict):
        """x [b, l, H] (post-norm) -> (convolved half, finish-time dynamic half)"""
        x = x.half()
        dyn = self.proj.forward(x, params)
        dyn = dyn.view(*x.shape[:-1], 2, self.kernel_size, self.groups)
        y = _grouped_dynamic_convolve(
            x, dyn[..., 0, :, :], self.base_kernel[0], self.group_size)
        return y, dyn[..., 1, :, :]

    def finish(self, x: torch.Tensor, dynamic: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        """Sublayer output x [b, l, H] (fp16 or fp32) -> conv result in fp32, or, with residual
        (fp32 [b, l, H]), residual += conv result in place (returned)"""
        if residual is not None:
            return _grouped_dynamic_convolve(
                x, dynamic, self.base_kernel[1], self.group_size, residual = residual)
        return _grouped_dynamic_convolve(
            x.float(), dynamic, self.base_kernel[1], self.group_size)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype = None):
        y, dyn = self.prepare(x, params)
        return to2(self.finish(y, dyn), out_dtype, torch.float)


class DFlash2Block(Module):
    """Reference DFlash2 decoder layer (Qwen3DFlashDecoderLayer):

        r = x; x = attn_norm(x); x, k = attn_conv.prepare(x); x = attn(x);
        x = attn_conv.finish(x, k); x = r + x
        r = x; x = mlp_norm(x);  x, k = mlp_conv.prepare(x);  x = mlp(x);
        x = mlp_conv.finish(x, k); x = r + x

    Residual stream fp32; normed sub-ops fp16. The residual adds are fused into the
    finish() convolutions.
    """

    def __init__(
        self,
        config: Config,
        key: str,
        layer_idx: int,
        attn: Attention,
        mlp: GatedMLP,
        attn_norm: RMSNorm,
        mlp_norm: RMSNorm,
        attn_conv: DFlash2DynConv,
        mlp_conv: DFlash2DynConv,
    ):
        super().__init__(config, key, None)
        self.module_name = "DFlash2Block"
        self.layer_idx = layer_idx
        self.attn = attn
        self.mlp = mlp
        self.attn_norm = attn_norm
        self.mlp_norm = mlp_norm
        self.attn_conv = attn_conv
        self.mlp_conv = mlp_conv
        for m in (attn, mlp, attn_norm, mlp_norm, attn_conv, mlp_conv):
            self.register_submodule(m)

    def optimizer_targets(self):
        return [self.attn.optimizer_targets(), self.mlp.optimizer_targets()]

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype = None):
        x = x.float() if x.dtype != torch.float else x
        y = self.attn_norm.forward(x, params, out_dtype = torch.half)
        y, kernel = self.attn_conv.prepare(y, params)
        y = self.attn.forward(y, params)
        x = self.attn_conv.finish(y, kernel, residual = x)

        y = self.mlp_norm.forward(x, params, out_dtype = torch.half)
        y, kernel = self.mlp_conv.prepare(y, params)
        y = self.mlp.forward(y, params)
        x = self.mlp_conv.finish(y, kernel, residual = x)

        return to2(x, out_dtype, torch.float)


class DFlash2Selector(Module):
    """Top-k candidate selector (dflash ``CandidateSelector``).

    Checkpoint tensors (raw, unquantized, BARE keys — no .weight suffix):
      candidate_selector.predecessor_codebook  [vocab, rank]
      candidate_selector.successor_codebook    [vocab, rank]
      candidate_selector.hidden_projection     Linear(hidden -> rank, no bias)

    walk(): top-k(16) per row from draft logits, then greedy chained walk
      S_t(a, b) = U_t(b) + <A(a) ⊙ H(h_t), B(b)>,  a = previous path token
    """

    def __init__(
        self,
        config: Config,
        key: str,
        vocab_size: int,
        hidden_size: int,
        rank: int,
        top_k: int,
    ):
        super().__init__(config, key, None)
        self.module_name = "DFlash2Selector"
        self.vocab_size = vocab_size
        self.rank = rank
        self.top_k = top_k

        self.hidden_proj = Linear(
            config = config,
            key = f"{key}.hidden_projection",
            in_features = hidden_size,
            out_features = rank,
            trim_padded_out = True,
        )
        self.register_submodule(self.hidden_proj)

        self.key_pred = f"{key}.predecessor_codebook"
        self.key_succ = f"{key}.successor_codebook"
        self.pred_codebook = None
        self.succ_codebook = None
        self.caps.update({"x_cpu": True})

    def optimizer_targets(self):
        return []

    @override
    def weights_numel(self):
        return 2 * self.vocab_size * self.rank + super().weights_numel()

    def forward(self, x: torch.Tensor, params: dict, out_dtype = None):
        # The selector is part of the module list so loading, autosplit and compilation account
        # for its tensors. Proposal generation invokes walk() after the shared target LM head.
        return to2(x, out_dtype, None)

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        # Older trainers append .weight to the bare codebook keys;
        # try bare first, fall back to suffixed (same bytes either way).
        self.pred_codebook = self.config.stc.get_tensor(
            self.key_pred, self.device, optional = True, allow_bf16 = True)
        if self.pred_codebook is None:
            self.pred_codebook = self.config.stc.get_tensor(
                self.key_pred + ".weight", self.device, optional = False, allow_bf16 = True)
        self.succ_codebook = self.config.stc.get_tensor(
            self.key_succ, self.device, optional = True, allow_bf16 = True)
        if self.succ_codebook is None:
            self.succ_codebook = self.config.stc.get_tensor(
                self.key_succ + ".weight", self.device, optional = False, allow_bf16 = True)
        expected_shape = (self.vocab_size, self.rank)
        if self.pred_codebook.shape != expected_shape:
            raise ValueError(
                f"Expected {self.key_pred} shape {expected_shape}, "
                f"got {tuple(self.pred_codebook.shape)}"
            )
        if self.succ_codebook.shape != expected_shape:
            raise ValueError(
                f"Expected {self.key_succ} shape {expected_shape}, "
                f"got {tuple(self.succ_codebook.shape)}"
            )
        # EXL3_DF2_SAMPLE=1: pay the sampled walk's (and its Leviathan verification's)
        # first-call kernel loads now, at load, instead of in the first sampled generation.
        # Flag off: untouched. Best-effort: a failed warmup only restores the stock cost.
        if df2_sample_enabled() and torch.device(device).type == "cuda":
            try:
                rows = max(1, (getattr(self.config, "block_size", 8) or 8) - 1)
                warmup_sampled_drafting(device, self.vocab_size, rows)
            except Exception:
                pass

    @override
    def unload(self):
        self.pred_codebook = None
        self.succ_codebook = None
        super().unload()

    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.pred_codebook is not None:
            t[self.key_pred] = self.pred_codebook.contiguous()
            t[self.key_succ] = self.succ_codebook.contiguous()
        return t

    def walk(
        self,
        hidden: torch.Tensor,        # [b, rows, H] post-norm draft state
        logits: torch.Tensor,        # [b, rows, V] float draft logits
        anchor_ids: torch.Tensor,    # [b]
        return_confidence: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Greedily rerank each row's top-k tokens, conditioned on the preceding token.
        Returns the path [b, rows] (and per-row winning scores [b, rows])."""
        out, conf = self.walk_block(hidden, logits, anchor_ids, return_confidence)
        if return_confidence:
            return out[:, 1:], conf[:, 1:]
        return out[:, 1:]


    def walk_block(
        self,
        hidden: torch.Tensor,
        logits: torch.Tensor,
        anchor_ids: torch.Tensor,
        return_confidence: bool = False,
        vocab_size: int | None = None,
        scale: float = 1.0,
        softcap: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """walk() in the generator's block layout: ids [b, rows + 1] = [anchor, path...] and,
        when requested, confidence [b, rows + 1] = [0, winning score...]. logits may be wider
        than vocab_size (padded head) and are scaled / softcapped on the fly. On CUDA the top-k
        and the whole chain run as two kernels (no per-row host round trip, no torch
        intermediates)."""
        vocab_size = vocab_size or logits.shape[-1]
        # The generator passes state[:, 1:], a strided view for more than one row, and .half() on
        # an fp16 state returns that view as is
        gate = self.hidden_proj.forward(hidden.half().contiguous(), params = {})
        anchor_ids = anchor_ids.long()
        bsz, rows = logits.shape[:2]
        cuda = ext.HAS_DFLASH2 and hidden.is_cuda and self.pred_codebook.dtype in (torch.half, torch.bfloat16)
        if cuda and self.top_k in (8, 16, 32) and logits.stride(-1) == 1:
            unary = torch.empty((bsz, rows, self.top_k), dtype = torch.float, device = hidden.device)
            cands = torch.empty((bsz, rows, self.top_k), dtype = torch.long, device = hidden.device)
            ext.dflash2_topk(logits, vocab_size, scale, softcap, unary, cands)
        else:
            logits = logits[..., :vocab_size].float() * scale
            if softcap > 0.0:
                logits = torch.tanh(logits / softcap) * softcap
            unary, cands = torch.topk(logits, self.top_k, dim = -1, sorted = False)
        return self._walk(hidden, gate, unary, cands, anchor_ids, return_confidence, cuda)


    def walk_candidates(
        self,
        hidden: torch.Tensor,
        unary: torch.Tensor,
        cands: torch.Tensor,
        anchor_ids: torch.Tensor,
        return_confidence: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """walk_block from candidates already selected: unary [b, rows, top_k] scores (scaled and
        softcapped as walk_block would) and cands [b, rows, top_k] vocabulary ids. The tensor-parallel
        target computes these per shard and merges them, so no full-width logits ever leave the ranks."""
        gate = self.hidden_proj.forward(hidden.half().contiguous(), params = {})
        cuda = ext.HAS_DFLASH2 and hidden.is_cuda and self.pred_codebook.dtype in (torch.half, torch.bfloat16)
        return self._walk(hidden, gate, unary, cands, anchor_ids.long(), return_confidence, cuda)


    def _coupled_available(self, hidden: torch.Tensor | None) -> bool:
        return (
            hidden is not None
            and not df2_sample_indep_enabled()
            and getattr(self, "pred_codebook", None) is not None
            and getattr(self, "succ_codebook", None) is not None
            and getattr(self, "hidden_proj", None) is not None
        )


    def walk_block_sampled(
        self,
        hidden: torch.Tensor | None,
        logits: torch.Tensor,
        anchor_ids: torch.Tensor,
        draft_temp: float = 1.0,
        vocab_size: int | None = None,
        scale: float = 1.0,
        softcap: float = 0.0,
        sample_top_k: int = DF2_SAMPLE_TOP_K,
        generator: torch.Generator | None = None,
        q_temp: float | None = None,
        coupled_top_k: int = DF2_COUPLED_TOP_K,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Coupled sampled counterpart of walk_block for EXL3_DF2_SAMPLE: top-k (32 by default,
        wider than the greedy selector's configured top-k) unary logits per row, scaled/softcapped
        exactly as walk_block does, then a sequential walk conditioned on each row's own sampled
        predecessor (see _walk_torch_sampled). hidden is the draft state [b, rows, H] walk_block
        receives; gate = hidden_proj(hidden) exactly as there. Returns (ids, conf, q_ids, q_probs)
        in block layout with conf = q(sampled token), as sample_from_candidates exports. When no
        hidden state/codebooks are available, or EXL3_DF2_SAMPLE_INDEP=1, falls back to the legacy
        independent per-row draw from softmax(unary / draft_temp) over the same shortlist."""
        vocab_size = vocab_size or logits.shape[-1]
        k = min(sample_top_k, vocab_size)
        unary_logits = logits[..., :vocab_size].float() * scale
        if softcap > 0.0:
            unary_logits = torch.tanh(unary_logits / softcap) * softcap
        unary, cands = torch.topk(unary_logits, k, dim = -1, sorted = False)
        if self._coupled_available(hidden):
            gate = self.hidden_proj.forward(hidden.half().contiguous(), params = {})
            return self._walk_torch_sampled(
                unary, cands, gate, anchor_ids,
                q_temp = q_temp, coupled_top_k = coupled_top_k, generator = generator)
        return sample_from_candidates(unary, cands, anchor_ids, draft_temp, generator = generator)


    def walk_candidates_sampled(
        self,
        unary: torch.Tensor,
        cands: torch.Tensor,
        anchor_ids: torch.Tensor,
        draft_temp: float = 1.0,
        generator: torch.Generator | None = None,
        hidden: torch.Tensor | None = None,
        q_temp: float | None = None,
        coupled_top_k: int = DF2_COUPLED_TOP_K,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """walk_block_sampled for paths that hand over pre-truncated candidates (tensor-parallel /
        sparse head): their width is whatever the caller selected (the configured selector top-k),
        so the unary shortlist is that given width. When the caller supplies the draft hidden
        state [b, rows, H] (the tensor the greedy walk_candidates receives) the walk is coupled
        exactly as walk_block_sampled: gate is recomputed on the selector device from hidden
        after the candidates have been merged there, so no gate transport across ranks is needed.
        Without hidden (legacy callers) the independent per-row sampling is kept. Returns
        (ids, conf, q_ids, q_probs) in block layout with conf = q(sampled token)."""
        if self._coupled_available(hidden):
            gate = self.hidden_proj.forward(hidden.half().contiguous(), params = {})
            return self._walk_torch_sampled(
                unary, cands, gate, anchor_ids,
                q_temp = q_temp, coupled_top_k = coupled_top_k, generator = generator)
        return sample_from_candidates(unary, cands, anchor_ids, draft_temp, generator = generator)


    def _walk(self, hidden, gate, unary, cands, anchor_ids, return_confidence, cuda):
        bsz, rows = unary.shape[:2]
        if cuda:
            out = torch.empty((bsz, rows + 1), dtype = torch.long, device = hidden.device)
            conf = torch.empty((bsz, rows + 1), dtype = torch.float, device = hidden.device) if return_confidence else None
            ext.dflash2_selector_walk(
                unary.float().contiguous(), cands.long().contiguous(), gate.contiguous(),
                self.pred_codebook, self.succ_codebook, anchor_ids.to(hidden.device, non_blocking = anchor_ids.is_pinned()).contiguous(), out, conf,
            )
            return out, conf
        return self._walk_torch(unary.float(), cands.long(), gate.float(), anchor_ids, return_confidence)


    def _walk_torch(self, unary, cands, gate, anchor_ids, return_confidence):
        pred = anchor_ids
        path = [pred]
        confidence = [torch.zeros_like(pred, dtype = torch.float)]
        for i in range(unary.shape[1]):
            a_emb = F.embedding(pred, self.pred_codebook).float()
            b_emb = F.embedding(cands[:, i], self.succ_codebook).float()
            scores = unary[:, i] + torch.einsum("br,bkr->bk", a_emb * gate[:, i], b_emb)
            score, idx = torch.max(scores, dim = -1)
            pred = cands[:, i].gather(-1, idx[:, None])[:, 0]
            path.append(pred)
            confidence.append(score)
        out = torch.stack(path, dim = 1)
        return out, (torch.stack(confidence, dim = 1) if return_confidence else None)


    def _walk_torch_sampled(
        self,
        unary: torch.Tensor,
        cands: torch.Tensor,
        gate: torch.Tensor,
        anchor_ids: torch.Tensor,
        q_temp: float | None = None,
        coupled_top_k: int = DF2_COUPLED_TOP_K,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sequential coupled sampling over a unary shortlist, mirroring _walk_torch: at each
        position l the edge scores are recomputed from the token sampled at l - 1 (the anchor
        at l = 0), scores = unary_l + <pred(prev) * gate_l, succ(cand_l)>; the top coupled_top_k
        (8) by corrected score form q_l = softmax(top scores / q_temp) with q_temp from
        EXL3_DF2_QTEMP (default 0.6); x_l ~ q_l becomes the next predecessor. Returns
        (ids, conf, q_ids, q_probs) in block layout: ids [b, rows + 1] = [anchor, sampled...],
        conf [b, rows + 1] = [0, q(x_l)...] (the same conf semantics sample_from_candidates
        exports), q_ids/q_probs [b, rows + 1, coupled_top_k] with a dummy one-hot anchor column
        the generator crops away. Every sampled token is in its row's q support."""
        unary = unary.float()
        cands = cands.long()
        gate = gate.float()
        bsz, rows, k_unary = unary.shape
        anchor_ids = anchor_ids.long().reshape(bsz)
        qtemp = _resolve_qtemp(q_temp)
        k_q = max(1, min(coupled_top_k, k_unary))
        if rows == 0:
            anchor_q_ids = anchor_ids[:, None, None].expand(bsz, 1, k_q)
            anchor_q_probs = torch.zeros((bsz, 1, k_q), dtype = unary.dtype, device = unary.device)
            anchor_q_probs[:, :, 0] = 1.0
            conf0 = torch.zeros((bsz, 1), dtype = unary.dtype, device = unary.device)
            return anchor_ids[:, None], conf0, anchor_q_ids.contiguous(), anchor_q_probs
        pred = anchor_ids
        path = [pred]
        confidence = [torch.zeros_like(pred, dtype = torch.float)]
        q_ids_rows = []
        q_probs_rows = []
        for i in range(rows):
            a_emb = F.embedding(pred, self.pred_codebook).float()
            b_emb = F.embedding(cands[:, i], self.succ_codebook).float()
            scores = unary[:, i] + torch.einsum("br,bkr->bk", a_emb * gate[:, i], b_emb)
            top_scores, top_idx = torch.topk(scores, k_q, dim = -1, sorted = True)
            top_ids = cands[:, i].gather(-1, top_idx)
            probs = torch.softmax(top_scores / qtemp, dim = -1)
            idx = torch.multinomial(probs, 1, generator = generator)
            pred = top_ids.gather(-1, idx)[:, 0]
            path.append(pred)
            confidence.append(probs.gather(-1, idx)[:, 0])
            q_ids_rows.append(top_ids)
            q_probs_rows.append(probs)
        out = torch.stack(path, dim = 1)
        conf = torch.stack(confidence, dim = 1)
        anchor_q_ids = anchor_ids[:, None, None].expand(bsz, 1, k_q)
        anchor_q_probs = torch.zeros((bsz, 1, k_q), dtype = unary.dtype, device = unary.device)
        anchor_q_probs[:, :, 0] = 1.0
        q_ids = torch.cat([anchor_q_ids, torch.stack(q_ids_rows, dim = 1)], dim = 1)
        q_probs = torch.cat([anchor_q_probs, torch.stack(q_probs_rows, dim = 1)], dim = 1)
        return out, conf, q_ids, q_probs

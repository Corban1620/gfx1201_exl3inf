from __future__ import annotations
from typing_extensions import override
import os
import torch
from ..util.device_copy import to_device
import weakref

from ..model.config import Config
from ..model.model import Model
from ..modules import Embedding, Linear, GatedResidual
from ..modules.module import Module
from ..modules.arch_specific.qwen4_exp_mtp import Qwen4ExpMTPInputLayer
from ..modules.attn import prepare_for_attn

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .qwen4_exp import Qwen4ExpConfig

"""
MTP (multi-token prediction) draft head for Qwen3.8-Flash-Next: input combine over the trunk's
PRE-collapse hyper-connection stream stack (exported by the trunk's final mixer) plus the next
token's embedding, one full qwen4_exp decoder block (QSA attention, MoE, gated-residual sites),
and its own combine-less mixer. Shares the trunk's embedding and lm_head.

No reference implementation exists for this head; the input-combine stream handling
(Qwen4ExpMTPInputLayer.stream_tap) is a semantic guess that must be confirmed by acceptance
rate on the full model.
"""

# Sampled MTP drafting (EXL3_DRAFT_SAMPLE=1, set up by the generator): the draft token is drawn
# from softmax(lm_head logits / request temperature) restricted to this many top candidates,
# renormalized, and the candidate ids/probabilities are exported through params
# ("draft_candidate_ids"/"draft_candidate_probs", [bsz, k] per step) so the generator's Leviathan
# verification can spend them as the proposal distribution q. Without a
# params["draft_sample_temperature"] the head stays on the byte-identical lm_head_argmax path.
DRAFT_SAMPLE_TOP_K = 32


def _sample_from_topk(top_vals, top_ids, temperature, generator = None):
    """Sample one candidate per row from softmax(top_vals / T); leading dims are flattened rows"""
    if temperature <= 0.0:
        raise ValueError("draft sampling temperature must be > 0")
    shape = top_vals.shape[:-1]
    vals = top_vals.reshape(-1, top_vals.shape[-1]).float()
    ids = top_ids.reshape(-1, top_ids.shape[-1])
    probs = torch.softmax(vals / temperature, dim = -1)
    # A row of all -inf logits (degenerate draft state) softmaxes to NaN; fall back to uniform
    # over its candidates so the exported q still sums to 1 and the draw stays well-defined
    bad = ~torch.isfinite(probs).all(dim = -1, keepdim = True) | (probs.sum(dim = -1, keepdim = True) <= 0)
    if bool(bad.any()):
        probs = torch.where(bad, torch.full_like(probs, 1.0 / probs.shape[-1]), probs)
    probs = probs / probs.sum(dim = -1, keepdim = True)
    # torch.multinomial uses `generator` when given (the generator passes a torch.Generator
    # seeded from the job's RNG per draft step) and the global torch RNG otherwise; either way
    # the draw is from exactly the exported renormalized top-k distribution
    picked = torch.multinomial(probs, 1, generator = generator).squeeze(-1)
    tokens = ids.gather(-1, picked.unsqueeze(-1)).squeeze(-1)
    return tokens.view(shape), ids.view((*shape, ids.shape[-1])), probs.view((*shape, probs.shape[-1]))


def sample_draft_from_logits(logits, temperature = 1.0, top_k = DRAFT_SAMPLE_TOP_K, generator = None):
    """
    Sampled draft tokens from lm_head logits [..., V] at `temperature`, restricted to the top-k
    candidates renormalized (softmax over the top-k logits at that temperature).

    Returns (token_ids [...], candidate_ids [..., k], candidate_probs [..., k]) with the candidate
    probabilities renormalized over the top-k set (sorted descending by logit), i.e. exactly the
    sparse q the sampled token was drawn from, in the generator's harvest format.
    """
    k = min(top_k, logits.shape[-1])
    top_vals, top_ids = torch.topk(logits.float(), k, dim = -1, sorted = True)
    return _sample_from_topk(top_vals, top_ids, temperature, generator)


class Qwen4ExpMTPStackOut(Module):
    """
    Terminal module of the MTP draft chain: passes the decoder block's stream stack through
    FLATTENED (bsz, seq, hc_mult * hidden) instead of collapsing it, so the model's forward
    output can feed the next drafting step's target_hidden (symmetric with the trunk's pre-mixer
    stack export). The mixer is owned here as a submodule (so it loads with the model) and is
    applied by sample_from_state() before the shared lm_head.
    """

    def __init__(self, config, key: str, mixer: GatedResidual):
        super().__init__(config, key, None)
        self.mixer = mixer
        self.register_submodule(mixer)

    def optimizer_targets(self):
        return []

    # The compile step collects a top-level module's output tensors by ITS key prefix; this
    # module's own key ("mtp_stack_out") names no tensors, so it must hand the collection to
    # the owned mixer (prefix "mtp.hyper_connection_mixer."), or the mixer's tensors stay in
    # the qtensors files and never reach the compiled shards
    def get_compile_sizes(self, stc):
        return self.mixer.get_compile_sizes(stc)

    def get_compile_tensors(self, stc):
        return self.mixer.get_compile_tensors(stc)

    def forward(self, x, params, out_dtype = None):
        return x.flatten(-2).half()


class Qwen4ExpMTPModel(Model):

    def __init__(
        self,
        config: Qwen4ExpConfig,
        **kwargs
    ):
        super().__init__(config, **kwargs)
        from .qwen4_exp import build_qwen4_block

        self.input_layer = Qwen4ExpMTPInputLayer(
            config = config,
            key = "mtp",
            hidden_size = config.hidden_size,
            hc_mult = config.hc_mult,
            rms_norm_eps = config.rms_norm_eps,
            out_dtype = torch.float,
            qbits_key = "mtp_bits",
        )
        self.modules = [self.input_layer]
        self.first_block_idx = len(self.modules)

        for idx in range(config.mtp_num_hidden_layers):
            self.modules.append(
                build_qwen4_block(
                    config,
                    f"mtp.layers.{idx}",
                    idx,
                    "full_attention",
                    qbits_key = "mtp_bits",
                )
            )

        self.last_kv_module_idx = len(self.modules) - 1

        # The draft chain's output is the flattened PRE-mixer stream stack (it feeds the next
        # drafting step's target_hidden); sample_from_state applies the mixer + shared lm_head
        self.stack_out = Qwen4ExpMTPStackOut(
            config,
            "mtp_stack_out",
            GatedResidual(
                config = config,
                key = "mtp.hyper_connection_mixer",
                hc_mult = config.hc_mult,
                hidden_size = config.hidden_size,
                rms_norm_eps = config.rms_norm_eps,
                use_combine = False,
                out_dtype = torch.half,
            ),
        )
        self.modules.append(self.stack_out)
        GatedResidual.link_sites(self.modules)

        self.caps.update({
            "supports_tp": False,
            "attach_target": True,
            "mtp_draft": True,
            "default_draft_size": 4,
            "autosplit_load_fwd": False,
        })

        # Cross-references populated by attach_to()
        self.target_embed = None
        self.target_lm_head = None
        self.attached_model = None

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        return prepare_for_attn(input_ids, params)

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        raise NotImplementedError("MTP draft model does not have its own chat template")

    def attach_to(self, target):
        """
        Bind to target model: borrow embed_tokens / lm_head and have the trunk's final mixer
        export the pre-collapse stream stack as the draft input state.
        """
        self.input_layer.attached_model = weakref.ref(target)
        self.attached_model = weakref.ref(target)

        target_embed = None
        for m in target.modules:
            if isinstance(m, Embedding):
                target_embed = m
                break
        assert target_embed is not None, "Could not locate target's Embedding module"
        self.target_embed = weakref.ref(target_embed)

        assert isinstance(target.modules[-1], Linear), "Expected Linear lm_head as last target module"
        self.target_lm_head = weakref.ref(target.modules[-1])

        target_mixer = target.modules[target.logit_layer_idx - 1]
        assert isinstance(target_mixer, GatedResidual) and not target_mixer.use_combine, \
            "Expected the trunk's combine-less mixer immediately before lm_head"
        self.draft_verifier_params.update({
            "export_state_norm_keys": {target_mixer.key},
        })

    def default_load_shape_dtype(self, chunk_size):
        return (1, 1), torch.long

    def default_load_params(self, max_chunk_size):
        return {}

    def sample_from_state(
        self,
        state: torch.Tensor,
        params: dict
    ) -> torch.Tensor:
        # state is the flattened pre-mixer stream stack; collapse it before the shared head
        mixer = self.stack_out.mixer
        bsz, seq, _ = state.shape
        stack = to_device(state, mixer.device).view(bsz, seq, mixer.hc_mult, mixer.hidden_size)
        state = mixer.forward(stack, params)
        target = self.attached_model()
        temperature = params.get("draft_sample_temperature")
        if temperature is None or target.loaded_tp or state.shape[1] != 1:
            # Argmax path (default; also the tensor-parallel and multi-position fallbacks, where
            # no full logits are available here): the target's head, TP-aware; exports draft
            # confidence when the generator asks
            return target.lm_head_argmax(state, params)
        # Sampled drafting: full lm_head logits (layer-split path only; the sparse-head argmax
        # shortcut in lm_head_argmax is bypassed because a sampled token needs the distribution),
        # cropped to the unpadded vocabulary exactly as lm_head_argmax crops it
        lm = target.modules[target.logit_layer_idx]
        logits = lm.forward(lm.prepare_for_device(state, params), params)
        logits = logits[..., :getattr(target.config, "unpadded_vocab_size", target.config.vocab_size)]
        generator = None
        seed = params.get("draft_sample_seed")
        if seed is not None:
            generator = torch.Generator(device = logits.device)
            generator.manual_seed(int(seed))
        tokens, cand_ids, cand_probs = sample_draft_from_logits(
            logits.view(logits.shape[0], -1), temperature, DRAFT_SAMPLE_TOP_K, generator,
        )
        # The generator harvests per-step candidates as [bsz, k] (stacked to [bsz, window, k]);
        # seq == 1 is guaranteed above, so the single position's candidates export directly
        params["draft_candidate_ids"] = cand_ids
        params["draft_candidate_probs"] = cand_probs
        if os.environ.get("EXL3_DRAFT_SAMPLE_DEBUG") and not getattr(self, "_draft_sample_debug_printed", False):
            self._draft_sample_debug_printed = True
            print(f"DS1-SAMPLED-MTP engaged: temperature={temperature} top_k={DRAFT_SAMPLE_TOP_K} "
                  f"tokens={tokens.tolist()} cand_ids={cand_ids.tolist()} "
                  f"cand_probs={[round(float(x), 6) for x in cand_probs.reshape(-1)[:8]]}...", flush = True)
        if params.get("export_draft_conf"):
            params["draft_conf"] = logits.amax(dim = -1)
        return tokens.view(state.shape[0], 1)

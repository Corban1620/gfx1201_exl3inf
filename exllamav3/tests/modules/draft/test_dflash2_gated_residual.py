import torch
from exllamav3.modules.hyperconnections import GatedResidual
from exllamav3.modules.transformer import TransformerBlock


class _StubGatedResidual(GatedResidual):
    """Minimal GatedResidual subclass for unit-testing export handoff without GPU kernels."""

    def __init__(self, key: str, hc_mult: int, hidden_size: int, use_combine: bool = True, scale: float = 1.0):
        super().__init__(
            config = None,
            key = key,
            hc_mult = hc_mult,
            hidden_size = hidden_size,
            rms_norm_eps = 1e-6,
            use_combine = use_combine,
        )
        self._scale = scale
        self._ws = None

    def _mix(self, streams: torch.Tensor, cached: bool = True, params: dict | None = None):
        b, s, h, d = streams.shape
        out = (streams.mean(dim = 2) * self._scale).half().reshape(b * s, d)
        # Reuse one workspace buffer to verify _record_exported_mix clones its output
        if self._ws is None or self._ws.shape != out.shape:
            self._ws = torch.empty_like(out)
        self._ws.copy_(out)
        post = torch.ones((b * s, h), dtype = torch.float, device = streams.device) if self.use_combine else None
        return post, self._ws

    def apply_(self, x, y, post, comb, params):
        return x


class _StubSublayer:
    device = None

    def forward(self, x, params, out_dtype = None):
        return x


def test_gated_residual_export_handoff_to_next_block():
    b0_attn = _StubGatedResidual("layers.0.attn_hc", 4, 8, scale = 1.0)
    b0_mlp = _StubGatedResidual("layers.0.mlp_hc", 4, 8, scale = 1.0)
    b1_attn = _StubGatedResidual("layers.1.attn_hc", 4, 8, scale = 2.5)
    b1_mlp = _StubGatedResidual("layers.1.mlp_hc", 4, 8, scale = 1.0)
    final_mixer = _StubGatedResidual("hyper_connection_mixer", 4, 8, use_combine = False, scale = 3.0)

    b0 = TransformerBlock(None, "layers.0", layer_idx = 0, attn = _StubSublayer(), attn_hc = b0_attn, mlp_hc = b0_mlp)
    b1 = TransformerBlock(None, "layers.1", layer_idx = 1, attn = _StubSublayer(), attn_hc = b1_attn, mlp_hc = b1_mlp)
    GatedResidual.link_sites([b0, b1, final_mixer])

    x = torch.arange(1 * 2 * 4 * 8, dtype = torch.float).view(1, 2, 4, 8) / 100.0
    params = {"export_state_layers": {0, 1}}

    x = b0.forward(x, params)
    assert params.get("gr_export_site") is b1_attn
    assert "export_states" not in params

    x = b1.forward(x, params)
    assert params.get("gr_export_site") is final_mixer
    assert len(params["export_states"]) == 1
    expected_0 = (x.mean(dim = 2) * 2.5).half()
    assert torch.equal(params["export_states"][0], expected_0)
    # Overwriting b1_attn's workspace must not mutate the exported clone
    b1_attn._ws.zero_()
    assert torch.equal(params["export_states"][0], expected_0)

    out = final_mixer.forward(x, params)
    assert "gr_export_site" not in params
    assert len(params["export_states"]) == 2
    expected_1 = (x.mean(dim = 2) * 3.0).half()
    assert torch.equal(params["export_states"][1], expected_1)
    assert torch.equal(out, expected_1)


def test_gated_residual_export_fallback_when_unlinked():
    b0_attn = _StubGatedResidual("layers.0.attn_hc", 4, 8, scale = 2.0)
    b0_mlp = _StubGatedResidual("layers.0.mlp_hc", 4, 8, scale = 1.0)
    b0 = TransformerBlock(None, "layers.0", layer_idx = 0, attn_hc = b0_attn, mlp_hc = b0_mlp)

    x = torch.ones((1, 2, 4, 8), dtype = torch.float) * 1.5
    params = {"export_state_layers": {0}}
    b0.forward(x, params)
    assert "gr_export_site" not in params
    assert len(params["export_states"]) == 1
    assert torch.equal(params["export_states"][0], x.mean(dim = 2).half())


def test_gated_residual_export_final_layer_in_prefill_ls():
    from types import SimpleNamespace
    from exllamav3.model.model_ls import Model_LSMixin

    b0_attn = _StubGatedResidual("layers.0.attn_hc", 4, 8, scale = 1.0)
    b0_mlp = _StubGatedResidual("layers.0.mlp_hc", 4, 8, scale = 1.0)
    b1_attn = _StubGatedResidual("layers.1.attn_hc", 4, 8, scale = 2.5)
    b1_mlp = _StubGatedResidual("layers.1.mlp_hc", 4, 8, scale = 1.0)
    final_mixer = _StubGatedResidual("hyper_connection_mixer", 4, 8, use_combine = False, scale = 3.0)

    b0 = TransformerBlock(None, "layers.0", layer_idx = 0, attn = _StubSublayer(), attn_hc = b0_attn, mlp_hc = b0_mlp)
    b1 = TransformerBlock(None, "layers.1", layer_idx = 1, attn = _StubSublayer(), attn_hc = b1_attn, mlp_hc = b1_mlp)
    GatedResidual.link_sites([b0, b1, final_mixer])

    class _StubModel(Model_LSMixin):
        def __init__(self):
            self.config = SimpleNamespace(moe_cpu_hosts = {})
            self.fwd_modules = [(b0, 0, 0), (b1, 0, 1), (final_mixer, 0, 2)]
            self.last_kv_module_idx_instance = (1, 0)

        @property
        def last_kv_end(self):
            return 2  # prefill stops after b1, before final_mixer

        def get_layer_instances(self):
            return []

    m = _StubModel()
    x = torch.arange(1 * 2 * 4 * 8, dtype = torch.float).view(1, 2, 4, 8) / 100.0
    params = {"prefill": True, "export_state_layers": {0, 1}}
    m.prefill_ls(x, params)

    assert "prefill" not in params
    assert "gr_export_site" not in params
    assert len(params["export_states"]) == 2
    assert torch.equal(params["export_states"][0], (x.mean(dim = 2) * 2.5).half())
    assert torch.equal(params["export_states"][1], (x.mean(dim = 2) * 3.0).half())

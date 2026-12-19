# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from tokenspeed_kernel.ops.activation.deferred_moe import DeferredMoEOutput
from tokenspeed_kernel.ops.activation.triton import moe_finalize_deferred
from tokenspeed_kernel.ops.layernorm import (
    gated_residual_combine_norm,
    grouped_gemma_rmsnorm,
)
from tokenspeed_kernel.ops.residual import gated_residual_combine, gated_residual_mix

import tokenspeed.runtime.distributed.comm_manager as comm_manager_module
import tokenspeed.runtime.layers.hyperconnection as hyperconnection_module
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (
    Qwen4ExpBackend,
)
from tokenspeed.runtime.layers.attention.configs.base import (
    AttnConfig,
    SoftmaxAttnConfig,
)
from tokenspeed.runtime.layers.hyperconnection import (
    GatedResidualSimple,
    HyperConnectionConfig,
)
from tokenspeed.runtime.models.qwen4_exp import Qwen4ExpModel, _Qwen4ExpDecoderMixin
from tokenspeed.runtime.models.qwen4_exp_nextn import Qwen4ExpDraftAttentionDecoderLayer
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter


def test_runtime_uses_tokenspeed_kernel_boundary() -> None:
    source = inspect.getsource(hyperconnection_module)
    assert "from tokenspeed_kernel.ops.residual import" in source
    assert "import triton" not in source
    assert "@triton.jit" not in source


def test_kernel_boundary_is_gpu_only() -> None:
    normalized = torch.empty(1, 8)
    projection = torch.empty(4, 8)
    up = torch.empty(8, 2)
    with pytest.raises(ValueError, match="requires GPU tensors"):
        gated_residual_mix(
            normalized,
            projection,
            up,
            2,
            4,
            2,
            projection_rows=4,
            weights_independent=False,
        )
    with pytest.raises(ValueError, match="requires GPU tensors"):
        gated_residual_combine(torch.empty(1, 4), normalized, torch.empty(1, 2), 2, 4)
    with pytest.raises(ValueError, match="requires GPU tensors"):
        grouped_gemma_rmsnorm(normalized, torch.empty(8), 4, 1e-6)
    with pytest.raises(ValueError, match="requires GPU tensors"):
        gated_residual_combine_norm(
            torch.empty(1, 4),
            normalized,
            torch.empty(1, 2),
            torch.empty(8),
            2,
            4,
            1e-6,
            preload_residual=False,
        )


def test_up_weight_loader_copies_checkpoint() -> None:
    lowrank = 3
    mixer = GatedResidualSimple(
        HyperConnectionConfig(hc_count=2, hidden_size=4, hc_lowrank=lowrank)
    )
    param = mixer.input_mix_weight_up.weight
    loaded = torch.randn_like(param)

    param.weight_loader(param, loaded)

    torch.testing.assert_close(param, loaded)


def test_up_weight_loader_rejects_shape_change() -> None:
    mixer = GatedResidualSimple(
        HyperConnectionConfig(hc_count=2, hidden_size=4, hc_lowrank=3)
    )
    param = mixer.input_mix_weight_up.weight

    with pytest.raises(ValueError, match="shape mismatch"):
        param.weight_loader(param, torch.empty(8, 4))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("use_combine", "inject_first"), [(False, False), (True, False), (True, True)]
)
def test_projection_loader_pads_storage_once(dtype, use_combine, inject_first) -> None:
    mixer = GatedResidualSimple(
        HyperConnectionConfig(hc_count=4, hidden_size=8, hc_lowrank=5),
        use_mix=True,
        use_combine=use_combine,
    ).to(dtype=dtype)
    param = mixer.mix_inject_proj.weight
    logical_rows = 5 + (4 if use_combine else 0)
    expected_rows = (
        (logical_rows + 7) // 8 * 8 if dtype is not torch.float32 else logical_rows
    )
    shards = {"mix": torch.randn(5, 32, dtype=dtype)}
    if use_combine:
        shards["inject"] = torch.randn(4, 32, dtype=dtype)
    order = list(reversed(shards)) if inject_first else list(shards)
    storage = None
    for name in order:
        param.weight_loader(param, shards[name], name)
        assert param.shape == (expected_rows, 32)
        if storage is None:
            storage = param.data_ptr()
        assert param.data_ptr() == storage
    mixer.process_weights_after_loading(mixer)
    assert param.data_ptr() == storage
    torch.testing.assert_close(param[:5], shards["mix"] / 4, rtol=0, atol=0)
    if use_combine:
        torch.testing.assert_close(
            param[5:logical_rows], shards["inject"] / 4, rtol=0, atol=0
        )
        normalized = torch.randn(3, 32, dtype=dtype)
        torch.testing.assert_close(
            mixer._inject_logits(normalized),
            torch.nn.functional.linear(normalized, param[5:logical_rows]),
            rtol=0,
            atol=0,
        )
    assert torch.count_nonzero(param[logical_rows:]) == 0
    # Reloading a shard keeps captured CUDA graph pointers valid.
    replacement = -shards["mix"]
    param.weight_loader(param, replacement, "mix")
    assert param.data_ptr() == storage
    torch.testing.assert_close(param[:5], replacement / 4, rtol=0, atol=0)


def test_projection_postprocess_preserves_fp32_logical_width() -> None:
    mixer = GatedResidualSimple(
        HyperConnectionConfig(hc_count=4, hidden_size=8, hc_lowrank=5)
    ).to(dtype=torch.bfloat16)
    mixer.process_weights_after_loading(mixer)
    assert mixer.mix_inject_proj.weight.shape == (16, 32)
    mixer.float()
    original = mixer.mix_inject_proj.weight[:9].detach().clone()
    mixer.process_weights_after_loading(mixer)
    assert mixer.mix_inject_proj.weight.shape == (9, 32)
    torch.testing.assert_close(mixer.mix_inject_proj.weight, original, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [17, 257])
@torch.inference_mode()
def test_loaded_projection_padding_survives_graph_weight_reload(dtype, rows) -> None:
    with torch.device("cuda"):
        mixer = GatedResidualSimple(
            HyperConnectionConfig(
                hc_count=4, hidden_size=2560, hc_lowrank=320, params_dtype=dtype
            )
        ).to(dtype=dtype)
    generator = torch.Generator(device="cuda").manual_seed(59 + rows)
    projection = (
        torch.randn(324, 10240, dtype=dtype, device="cuda", generator=generator) * 0.01
    )
    up = torch.randn(10240, 320, dtype=dtype, device="cuda", generator=generator) * 0.01
    param = mixer.mix_inject_proj.weight
    param.weight_loader(param, projection[:320], "mix")
    param.weight_loader(param, projection[320:], "inject")
    mixer.input_mix_weight_up.weight.weight_loader(mixer.input_mix_weight_up.weight, up)
    storage = param.data_ptr()
    assert param.shape == (328, 10240)
    value = torch.randn(rows, 10240, dtype=dtype, device="cuda", generator=generator)

    def invoke():
        mixed, residuals = mixer.mix(value, normalized=value)
        return mixed, residuals[2]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with mock.patch.object(
        hyperconnection_module,
        "pad_gated_residual_projection_weight",
        side_effect=AssertionError("forward must use the loaded weight directly"),
    ):
        with torch.cuda.stream(stream):
            invoke()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = invoke()
    for factor in (1.0, -0.5):
        param.weight_loader(param, projection[:320] * factor, "mix")
        param.weight_loader(param, projection[320:] * factor, "inject")
        assert param.data_ptr() == storage
        value.normal_(generator=generator)
        graph.replay()
        torch.cuda.synchronize()
        x = value.cpu().double()
        projected = x @ param[:324].cpu().double().T
        gate = torch.nn.functional.silu(projected[:, :320]) @ up.cpu().double().T
        expected = (
            (gate.sigmoid() * x).reshape(rows, 4, 2560).mean(1),
            projected[:, 320:],
        )
        tolerance = 0.01 if dtype is torch.bfloat16 else 0.002
        torch.testing.assert_close(
            tuple(output.cpu().double() for output in outputs),
            expected,
            rtol=tolerance,
            atol=tolerance,
        )
    graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize(
    ("per_branch_norm", "dtype"),
    [
        (False, torch.bfloat16),
        (True, torch.bfloat16),
        (True, torch.float32),
    ],
)
def test_combine_norm_uses_consumers_norm(
    per_branch_norm: bool, dtype: torch.dtype
) -> None:
    config = HyperConnectionConfig(
        hc_count=3,
        hidden_size=13,
        hc_lowrank=7,
        rms_norm_eps=1e-6,
        params_dtype=dtype,
        hc_per_branch_norm=per_branch_norm,
    )
    previous = GatedResidualSimple(config, use_mix=True, use_combine=True).to(
        device="cuda", dtype=dtype
    )
    current = GatedResidualSimple(config, use_mix=True, use_combine=True).to(
        device="cuda", dtype=dtype
    )
    with torch.no_grad():
        previous.hc_norm.weight.fill_(0.25)
        current.hc_norm.weight.fill_(-0.125)
    residual = torch.randn(5, 39, device="cuda", dtype=dtype)
    block = torch.randn(5, 13, device="cuda", dtype=dtype)
    _, previous_residuals = previous.mix(residual, normalized=None)
    combined = previous.combine(block, previous_residuals)
    expected_mix, expected_residuals = current.mix(combined, normalized=None)

    with mock.patch.object(
        current.hc_norm,
        "forward",
        side_effect=AssertionError("unexpected separate norm"),
    ):
        combined, normalized = current.combine_norm(block, previous_residuals)
        actual_mix, actual_residuals = current.mix(combined, normalized=normalized)

    torch.testing.assert_close(actual_mix, expected_mix, rtol=0, atol=0)
    torch.testing.assert_close(actual_residuals, expected_residuals, rtol=0, atol=0)
    # The next injection must retain the unnormalized residual from the fused op.
    next_block = torch.randn_like(block)
    torch.testing.assert_close(
        current.combine(next_block, actual_residuals),
        current.combine(next_block, expected_residuals),
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize(
    "communication", ["idle", "unchanged", "row_slice", "unrelated"]
)
def test_attention_to_mlp_fusion_after_communication(communication: str) -> None:
    config = HyperConnectionConfig(
        hc_count=4,
        hidden_size=8,
        hc_lowrank=6,
        rms_norm_eps=1e-6,
        params_dtype=torch.float32,
        hc_per_branch_norm=True,
    )
    attention = GatedResidualSimple(config, use_mix=True, use_combine=True).cuda()
    mlp = GatedResidualSimple(config, use_mix=True, use_combine=True).cuda()
    rows = 0 if communication == "idle" else 6
    residual = torch.randn(rows, 32, device="cuda")
    output = torch.randn(rows, 8, device="cuda")
    _, residuals = attention.mix(residual, normalized=None)
    row_slice = slice(2, 5) if communication == "row_slice" else slice(None)
    communicated_residual = residual[row_slice]
    communicated_output = output[row_slice]
    if communication == "unrelated":
        communicated_residual = communicated_residual.flip(0) * 3.0 + 1.0
        # Recompute gates from the communicated rows without using norm_for;
        # reusing old logits or projecting unnormalized rows changes the result.
        fresh = attention._normalize(communicated_residual)
        aligned_residuals = (
            communicated_residual,
            fresh,
            attention._inject_logits(fresh),
        )
    else:
        aligned_residuals = attention.norm_for(communicated_residual, residuals)
    combined = attention.combine(communicated_output, aligned_residuals)
    expected_mix, expected_residuals = mlp.mix(combined, normalized=None)
    post_attn_comm = mock.Mock(
        return_value=(communicated_output, communicated_residual)
    )
    layer = SimpleNamespace(
        attn_hyper_connection=attention,
        mlp_hyper_connection=mlp,
        comm_manager=SimpleNamespace(
            post_attn_comm=post_attn_comm, needs_pre_attn_all_gather=lambda: False
        ),
    )
    ctx = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: communication == "idle")
    )

    with (
        mock.patch.object(
            attention,
            "combine",
            side_effect=AssertionError("unexpected separate combine"),
        ),
        mock.patch.object(
            attention, "_normalize", wraps=attention._normalize
        ) as normalize,
    ):
        actual_mix, actual_residuals = _Qwen4ExpDecoderMixin._finish_attention(
            layer, output, residuals, ctx
        )

    torch.testing.assert_close(actual_mix, expected_mix, rtol=0, atol=0)
    torch.testing.assert_close(actual_residuals, expected_residuals, rtol=0, atol=0)
    assert post_attn_comm.call_count == (0 if communication == "idle" else 1)
    assert normalize.call_count == (1 if communication == "unrelated" else 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_non_power_of_two_hc_scales_projection_results() -> None:
    hc_count, hidden_size, lowrank = 3, 8, 6
    mixer = GatedResidualSimple(
        HyperConnectionConfig(
            hc_count=hc_count,
            hidden_size=hidden_size,
            hc_lowrank=lowrank,
            params_dtype=torch.float32,
        )
    ).cuda()
    down_weight = torch.randn(lowrank, hc_count * hidden_size, device="cuda")
    inject_weight = torch.randn(hc_count, hc_count * hidden_size, device="cuda")
    param = mixer.mix_inject_proj.weight
    loader = param.weight_loader
    loader(param, down_weight, "mix")
    loader(param, inject_weight, "inject")

    torch.testing.assert_close(param[:lowrank], down_weight)
    torch.testing.assert_close(param[lowrank:], inject_weight)
    assert mixer._projection_scale == pytest.approx(1.0 / hc_count)

    hyper_input = torch.randn(5, hc_count * hidden_size, device="cuda")
    block_output = torch.randn(5, hidden_size, device="cuda")
    mixed, residuals = mixer.mix(hyper_input, normalized=None)
    combined = mixer.combine(block_output, residuals)
    normalized = residuals[1]

    down = torch.nn.functional.linear(normalized, down_weight) / hc_count
    gate = mixer.input_mix_weight_up(torch.nn.functional.silu(down))
    expected_mixed = (
        torch.sigmoid(gate).unflatten(-1, (hc_count, hidden_size))
        * normalized.unflatten(-1, (hc_count, hidden_size))
    ).mean(dim=-2)
    torch.testing.assert_close(mixed, expected_mixed)

    inject = 2 * torch.sigmoid(
        torch.nn.functional.linear(normalized, inject_weight) / hc_count
    )
    expected_combined = hyper_input.unflatten(
        -1, (hc_count, hidden_size)
    ) + block_output.unsqueeze(-2) * inject.unsqueeze(-1)
    torch.testing.assert_close(combined, expected_combined.flatten(-2))


def test_runtime_declares_loaded_hc_weights_independent(monkeypatch) -> None:
    mixer = GatedResidualSimple(
        HyperConnectionConfig(hc_count=4, hidden_size=8, hc_lowrank=3)
    )
    value = torch.randn(2, 32)
    mixed = torch.randn(2, 8)
    inject = torch.randn(2, 4)
    monkeypatch.setattr(mixer, "_normalize", lambda x: x)
    call = mock.Mock(return_value=(mixed, inject))
    monkeypatch.setattr(hyperconnection_module, "gated_residual_mix", call)
    mixer.mix(value, normalized=None)
    assert call.call_args.kwargs["weights_independent"] is True


@pytest.mark.parametrize("has_normalized", [False, True])
def test_mix_rejects_wrong_residual_width(has_normalized: bool) -> None:
    mixer = GatedResidualSimple(
        HyperConnectionConfig(
            hc_count=4,
            hidden_size=8,
            hc_lowrank=3,
            rms_norm_eps=1e-6,
            params_dtype=torch.float32,
            hc_per_branch_norm=True,
        ),
        use_mix=True,
        use_combine=True,
    )
    value = torch.empty(2, 31)
    with pytest.raises(ValueError, match="hyper input width must be 32, got 31"):
        mixer.mix(value, normalized=value if has_normalized else None)


@pytest.mark.parametrize(
    ("layer_id", "attn_tp", "other_tp", "is_moe"),
    [
        (0, 1, 1, False),
        (1, 1, 4, False),
        (0, 4, 1, False),
        (1, 4, 1, False),
        (1, 4, 4, False),
        (1, 4, 1, True),
    ],
)
def test_residual_fusion_gather_boundaries_match_communication(
    monkeypatch, layer_id: int, attn_tp: int, other_tp: int, is_moe: bool
) -> None:
    mapping = SimpleNamespace(
        has_attn_tp=attn_tp > 1,
        attn=SimpleNamespace(
            tp_size=attn_tp,
            tp_rank=0,
            tp_group=list(range(attn_tp)),
            has_qcp=False,
            qcp_size=1,
        ),
        dense=SimpleNamespace(tp_size=other_tp),
        moe=SimpleNamespace(tp_ep_size=other_tp),
    )
    manager = CommManager(
        mapping=mapping,
        layer_id=layer_id,
        is_moe=is_moe,
        prev_is_moe=is_moe,
        input_layernorm=None,
        post_attn_layernorm=None,
        dense_batch_invariant=False,
        query_sharded=False,
    )
    x = torch.arange(12).reshape(3, 4)
    gather = mock.Mock(side_effect=lambda value, **kwargs: value.repeat(2, 1))
    monkeypatch.setattr(comm_manager_module, "token_all_gather", gather)
    monkeypatch.setattr(
        manager, "attn_tp_group_scattered_num_tokens", lambda ctx: [3] * attn_tp
    )
    expected_final = attn_tp > 1 and attn_tp != other_tp
    expected_pre = layer_id > 0 and expected_final
    assert manager.needs_pre_attn_all_gather() == expected_pre
    assert manager.needs_final_all_gather() == expected_final
    ctx = SimpleNamespace(query_shard=None)
    for operation, expected in (
        (manager.pre_attn_comm, expected_pre),
        (manager.gather_residual, expected_pre),
    ):
        gather.reset_mock()
        result = operation(x, ctx)
        assert gather.call_count == int(expected)
        assert (result is x) == (not expected)
    gather.reset_mock()
    result, residual = manager.post_final_norm_comm(x, x, ctx)
    assert gather.call_count == int(expected_final)
    assert residual is x and (result is x) == (not expected_final)


def _qwen4_exp_backend_without_ple() -> Qwen4ExpBackend:
    """The model's real composite backend, with no PLE or indexer backend."""
    spec = SoftmaxAttnConfig(
        num_attention_heads=1, num_kv_heads=1, head_dim=8, attn_tp_size=1
    )
    config = AttnConfig(
        device="cpu",
        dtype=torch.float32,
        kv_cache_dtype=torch.float32,
        kv_cache_quant_method="none",
        context_len=32,
        max_bs=4,
        max_resident_requests=4,
        components=(spec,),
    )
    return Qwen4ExpBackend(config, AttentionBackend(config, spec), None, None)


class _TailFusionPLE:
    def start_prefetch(self, input_ids, ctx):
        pass

    def __call__(self, value, ids, ctx):
        return torch.tanh(value)


class _TailFusionLayer(torch.nn.Module, _Qwen4ExpDecoderMixin):
    """Exercise the real residual chain around small deterministic sublayers."""

    def __init__(
        self,
        config: HyperConnectionConfig,
        pre_gather: bool,
        final_gather: bool,
        ple: bool,
    ):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.attn_hyper_connection = GatedResidualSimple(
            config, use_mix=True, use_combine=True
        )
        self.mlp_hyper_connection = GatedResidualSimple(
            config, use_mix=True, use_combine=True
        )
        self.mlp = torch.nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.is_moe = False
        self.materialize_tail = False
        self.ple = _TailFusionPLE() if ple else None
        self.comm_manager = SimpleNamespace(
            needs_pre_attn_all_gather=lambda: pre_gather,
            needs_final_all_gather=lambda: final_gather,
            pre_attn_comm=lambda value, ctx: (
                torch.cat((value, value.flip(0)), dim=0) if pre_gather else value
            ),
            # Model rank 0 of a two-rank RSAG leg: gather before attention,
            # then keep the same local rows of its output and HC residual.
            slice_scattered_rows=lambda value, ctx: value[: value.shape[0] // 2],
            post_attn_comm=lambda value, residual, ctx: (
                value[: value.shape[0] // 2] if pre_gather else value,
                residual,
            ),
            pre_mlp_comm=lambda value, ctx: value,
            post_mlp_comm=lambda value, residual, ctx: (value, residual),
            post_final_norm_comm=lambda value, residual, ctx: (
                torch.cat((value.flip(0), value), dim=0),
                residual,
            ),
            get_num_tokens=lambda ctx: (ctx.input_num_tokens, ctx.input_num_tokens),
        )

    def forward(
        self, positions, hidden_states, residual, ctx, input_ids, aux_hidden_states
    ):
        del positions, aux_hidden_states
        mixed, residuals = self._prepare_attention(
            hidden_states, residual, input_ids, ctx
        )
        attention_output = mixed if ctx.forward_mode.is_idle() else mixed * 0.125
        mixed, residuals = self._finish_attention(attention_output, residuals, ctx)
        output, residuals = self._run_mlp(mixed, residuals, ctx)
        assert isinstance(output, torch.Tensor)
        if self.materialize_tail:
            return self.mlp_hyper_connection.combine(output, residuals), None
        return output, residuals


def _tail_fusion_model(
    dtype: torch.dtype, boundary: str, layer_count: int
) -> Qwen4ExpModel:
    config = HyperConnectionConfig(
        hc_count=4,
        hidden_size=32,
        hc_lowrank=16,
        rms_norm_eps=1e-6,
        params_dtype=dtype,
        hc_per_branch_norm=True,
    )
    model = Qwen4ExpModel.__new__(Qwen4ExpModel)
    torch.nn.Module.__init__(model)
    model.config = config
    model.hidden_size = config.hidden_size
    model.embed_tokens = torch.nn.Embedding(32, config.hidden_size)
    model.layers = torch.nn.ModuleList(
        _TailFusionLayer(
            config,
            pre_gather=boundary == "pre_gather" and index == 1,
            final_gather=boundary == "final_gather" and index == layer_count - 1,
            ple=boundary == "ple" and index == 1,
        )
        for index in range(layer_count)
    )
    model.hyper_connection_mixer = GatedResidualSimple(
        config, use_mix=True, use_combine=False
    )
    model.monokernel_state = None
    model.layers_to_capture = []
    model = model.to(device="cuda", dtype=dtype)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, GatedResidualSimple):
                module.hc_norm.weight.uniform_(-0.25, 0.25)
    return model


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize(
    ("dtype", "boundary"),
    [
        (torch.bfloat16, "none"),
        (torch.bfloat16, "ple"),
        (torch.float32, "pre_gather"),
        (torch.bfloat16, "final_gather"),
        (torch.float32, "deepstack"),
    ],
)
def test_mlp_tail_fusion_preserves_intervening_operations(
    dtype: torch.dtype, boundary: str
) -> None:
    torch.manual_seed(103)
    model = _tail_fusion_model(dtype, boundary, 3)
    ids = torch.arange(4, device="cuda")
    positions = ids.clone()
    ctx = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        input_num_tokens=4,
        attn_backend=_qwen4_exp_backend_without_ple(),
    )
    deepstack = (
        torch.randn(4, 96, device="cuda", dtype=dtype)
        if boundary == "deepstack"
        else None
    )

    def run():
        return model(
            input_ids=ids,
            positions=positions,
            ctx=ctx,
            input_embeds=None,
            pp_proxy_tensors=None,
            input_deepstack_embeds=deepstack,
        )

    for layer in model.layers:
        layer.materialize_tail = True
    expected, expected_hc = run()
    for layer in model.layers:
        layer.materialize_tail = False
    with (
        mock.patch.object(
            hyperconnection_module,
            "gated_residual_combine",
            wraps=hyperconnection_module.gated_residual_combine,
        ) as combine,
        mock.patch.object(
            hyperconnection_module,
            "gated_residual_combine_norm",
            wraps=hyperconnection_module.gated_residual_combine_norm,
        ) as fused,
    ):
        actual, actual_hc = run()
    materialized_tails = {
        "none": 0,
        "ple": 1,
        "pre_gather": 1,
        "final_gather": 1,
        "deepstack": 3,
    }[boundary]
    assert combine.call_count == materialized_tails
    assert fused.call_count == 6 - materialized_tails
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_hc[0], expected_hc[0], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize(("rows", "layer_count"), [(0, 1), (1, 3), (4, 1)])
def test_mlp_tail_fusion_graph_replay_keeps_current_residual(
    rows: int, layer_count: int
) -> None:
    torch.manual_seed(109)
    model = _tail_fusion_model(torch.bfloat16, "none", layer_count)
    ids = torch.arange(rows, device="cuda")
    ctx = SimpleNamespace(
        forward_mode=ForwardMode.IDLE if rows == 0 else ForwardMode.DECODE,
        input_num_tokens=rows,
    )
    value = torch.randn(rows, 32, device="cuda", dtype=torch.bfloat16)

    def run():
        return model(
            input_ids=ids,
            positions=ids,
            ctx=ctx,
            input_embeds=value,
            pp_proxy_tensors=None,
            input_deepstack_embeds=None,
        )

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual, actual_hc = run()
    for seed in (113, 127):
        torch.manual_seed(seed)
        value.copy_(torch.randn_like(value))
        for layer in model.layers:
            layer.materialize_tail = True
        expected, expected_hc = run()
        for layer in model.layers:
            layer.materialize_tail = False
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_hc[0], expected_hc[0], rtol=0, atol=0)


class _DeferringMoE(torch.nn.Module):
    """A MoE block whose output is routed rows plus a gated shared expert,
    deferred to the consumer when ``defer`` is set."""

    def __init__(self, hidden_size: int, top_k: int, defer: bool):
        super().__init__()
        self.top_k = top_k
        self.defer = defer
        self.use_deepep = False
        self.comm_manager = SimpleNamespace(should_fuse=lambda rows: False)
        self.route_proj = torch.nn.Linear(hidden_size, top_k * hidden_size, bias=False)
        self.shared = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate_weight = torch.nn.Parameter(torch.randn(hidden_size) * 0.1)

    def forward_deferring_finalize(self, mixed, num_global_tokens, max_tokens, ctx):
        rows, hidden = mixed.shape
        deferred = DeferredMoEOutput(
            route_outputs=self.route_proj(mixed).reshape(rows * self.top_k, hidden),
            route_rows=None,
            route_weights=torch.softmax(mixed[:, : self.top_k].float(), dim=-1),
            moe_input=mixed,
            shared_gate_weight=self.gate_weight,
            shared_output=self.shared(mixed),
        )
        return deferred if self.defer else moe_finalize_deferred(deferred)


class _DeferringMoELayer(_TailFusionLayer):
    """A tail-fusion layer whose MLP is the MoE block ``moe``."""

    def __init__(
        self,
        config: HyperConnectionConfig,
        pre_gather: bool,
        final_gather: bool,
        ple: bool,
        moe: _DeferringMoE,
    ):
        super().__init__(config, pre_gather, final_gather, ple)
        self.mlp = moe
        self.is_moe = True

    def forward(
        self, positions, hidden_states, residual, ctx, input_ids, aux_hidden_states
    ):
        del positions, aux_hidden_states
        mixed, residuals = self._prepare_attention(
            hidden_states, residual, input_ids, ctx
        )
        mixed, residuals = self._finish_attention(mixed * 0.125, residuals, ctx)
        return self._run_mlp(mixed, residuals, ctx)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("boundary", ["none", "ple", "final_gather", "deepstack"])
def test_deferred_moe_finalize_joins_the_next_combine(boundary: str) -> None:
    """A deferred MoE output gives the same streams as the finalized one."""
    torch.manual_seed(137)
    dtype = torch.bfloat16
    model = _tail_fusion_model(dtype, boundary, 3)
    config = model.config
    for index, old in enumerate(model.layers):
        layer = _DeferringMoELayer(
            config,
            pre_gather=boundary == "pre_gather" and index == 1,
            final_gather=boundary == "final_gather" and index == 2,
            ple=boundary == "ple" and index == 1,
            moe=_DeferringMoE(config.hidden_size, top_k=4, defer=False),
        )
        layer.load_state_dict(old.state_dict(), strict=False)
        model.layers[index] = layer.to(device="cuda", dtype=dtype)
    ids = torch.arange(4, device="cuda")
    ctx = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        input_num_tokens=4,
        attn_backend=_qwen4_exp_backend_without_ple(),
    )
    deepstack = (
        torch.randn(4, 4 * config.hidden_size, device="cuda", dtype=dtype)
        if boundary == "deepstack"
        else None
    )

    def run():
        return model(
            input_ids=ids,
            positions=ids,
            ctx=ctx,
            input_embeds=None,
            pp_proxy_tensors=None,
            input_deepstack_embeds=deepstack,
        )

    expected, expected_hc = run()
    for layer in model.layers:
        layer.mlp.defer = True
    actual, actual_hc = run()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_hc[0], expected_hc[0], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@torch.inference_mode()
def test_combine_mix_finalizes_a_deferred_output_below_the_fused_prefill_rows() -> None:
    """A mixer with prefill weights takes a small deferred extend through the
    standard mixer, with the bits of the finalized output."""
    torch.manual_seed(139)
    dtype, hidden, top_k, rows = torch.bfloat16, 128, 4, 8
    config = HyperConnectionConfig(
        hc_count=4,
        hidden_size=hidden,
        hc_lowrank=16,
        rms_norm_eps=1e-6,
        params_dtype=dtype,
        hc_per_branch_norm=True,
    )
    mixer = GatedResidualSimple(config).to(device="cuda", dtype=dtype)
    # The weights a fused prefill reads. This extend is below its row minimum.
    mixer.prefill_projection = mixer.mix_inject_proj.weight.clone()
    mixer.hc_norm.prefill_gemma_weight = mixer.hc_norm.weight.float() + 1.0
    ctx = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
    hyper_input = torch.randn(rows, 4 * hidden, device="cuda", dtype=dtype)
    mixed, residuals = mixer.mix(hyper_input, normalized=None)
    deferred = DeferredMoEOutput(
        route_outputs=torch.randn(rows * top_k, hidden, device="cuda", dtype=dtype),
        route_rows=None,
        route_weights=torch.softmax(mixed[:, :top_k].float(), dim=-1),
        moe_input=mixed,
        shared_gate_weight=torch.randn(hidden, device="cuda", dtype=dtype) * 0.1,
        shared_output=torch.randn(rows, hidden, device="cuda", dtype=dtype),
    )
    expected, expected_state = mixer.combine_mix(
        moe_finalize_deferred(deferred), residuals, ctx
    )
    actual, actual_state = mixer.combine_mix(deferred, residuals, ctx)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for value, reference in zip(actual_state, expected_state, strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_mtp_tail_fusion_preserves_narrowed_residual_rows() -> None:
    torch.manual_seed(131)
    model = _tail_fusion_model(torch.bfloat16, "none", 1)
    layer = model.layers[0]
    ids = torch.arange(4, device="cuda")
    value = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
    ctx = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        input_num_tokens=2,
        draft_narrowing=object(),
        gather_ids=torch.tensor([3, 0], device="cuda"),
    )
    layer.self_attention = lambda positions, mixed, ctx: (
        mixed.index_select(0, ctx.gather_ids) * 0.125
    )
    mixed, residuals = layer._prepare_attention(value, None, ids, ctx)
    output = layer.self_attention(ids, mixed, ctx)
    residuals = tuple(tensor.index_select(0, ctx.gather_ids) for tensor in residuals)
    combined = layer.attn_hyper_connection.combine(output, residuals)
    mixed, residuals = layer.mlp_hyper_connection.mix(combined, normalized=None)
    expected_hc = layer.mlp_hyper_connection.combine(layer.mlp(mixed), residuals)
    expected, _ = model.hyper_connection_mixer.mix(expected_hc, normalized=None)

    with mock.patch.object(
        hyperconnection_module,
        "gated_residual_combine",
        side_effect=AssertionError("unexpected separate combine"),
    ):
        output, residuals = Qwen4ExpDraftAttentionDecoderLayer.forward(
            layer,
            positions=ids,
            hidden_states=value,
            residual=None,
            input_ids=ids,
            ctx=ctx,
        )
        combined, normalized = model.hyper_connection_mixer.combine_norm(
            output, residuals
        )
        actual, actual_residuals = model.hyper_connection_mixer.mix(
            combined, normalized=normalized
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_residuals[0], expected_hc, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_prefill_weight_reload_preserves_graph(dtype):
    from tokenspeed_kernel.ops.residual.cute_dsl import supports_up_mix

    if not supports_up_mix(torch.device("cuda")):
        pytest.skip("requires SM107 and CuTe DSL")
    with torch.device("cuda"):
        mixer = GatedResidualSimple(
            HyperConnectionConfig(
                hc_count=4, hidden_size=2560, hc_lowrank=320, params_dtype=dtype
            )
        ).to(dtype=dtype)
    projection = torch.randn_like(mixer.mix_inject_proj.weight) * 0.01
    param = mixer.mix_inject_proj.weight
    param.weight_loader(param, projection[:320], "mix")
    param.weight_loader(param, projection[320:], "inject")
    up = mixer.input_mix_weight_up.weight
    up.weight_loader(up, torch.randn_like(up) * 0.01)
    storage = mixer.packed_up_weight.data_ptr()
    projection_storage = param.data_ptr()
    value = torch.randn(4097, 10240, device="cuda", dtype=dtype)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        mixer.mix(value, normalized=value)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result, residuals = mixer.mix(value, normalized=value)
    # Exercise each weight update separately while reusing the captured graph.
    for shard in ("mix", "inject", "up") * 2:
        if shard == "up":
            up.weight_loader(up, torch.randn_like(up) * 0.05)
        else:
            replacement = torch.randn_like(projection) * 0.01
            weight = replacement[:320] if shard == "mix" else replacement[320:]
            param.weight_loader(param, weight, shard)
        assert mixer.packed_up_weight.data_ptr() == storage
        assert param.data_ptr() == projection_storage
        graph.replay()
        expected, expected_inject = gated_residual_mix(
            value,
            param,
            up,
            4,
            2560,
            320,
            projection_rows=324,
            weights_independent=True,
            override="triton_hyperconnection_mix",
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(result, expected, rtol=0.005, atol=0.002)
        torch.testing.assert_close(
            residuals[2], expected_inject, rtol=0.005, atol=0.002
        )
    graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("shape", [(2048, 256), (2560, 320)])
@torch.inference_mode()
def test_decode_up_weight_reload_preserves_graph(shape):
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        pytest.skip("requires the gfx950 decode mix")
    hidden_size, lowrank = shape
    wide = 4 * hidden_size
    with torch.device("cuda"):
        mixer = GatedResidualSimple(
            HyperConnectionConfig(
                hc_count=4,
                hidden_size=hidden_size,
                hc_lowrank=lowrank,
                params_dtype=torch.bfloat16,
            )
        ).to(dtype=torch.bfloat16)
    param = mixer.mix_inject_proj.weight
    projection = torch.randn_like(param) * 0.01
    param.weight_loader(param, projection[:lowrank], "mix")
    param.weight_loader(param, projection[lowrank : lowrank + 4], "inject")
    up = mixer.input_mix_weight_up.weight
    up.weight_loader(up, torch.randn_like(up) * 0.01)
    # The decode pair reads the up weight from this load-time layout.
    storage = mixer.packed_up_weight.data_ptr()
    assert storage != up.data_ptr()
    value = torch.randn(64, wide, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        mixer.mix(value, normalized=value)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result, _ = mixer.mix(value, normalized=value)
    for _ in range(2):
        up.weight_loader(up, torch.randn_like(up) * 0.05)
        assert mixer.packed_up_weight.data_ptr() == storage
        graph.replay()
        expected, _ = gated_residual_mix(
            value,
            param,
            up,
            4,
            hidden_size,
            lowrank,
            projection_rows=lowrank + 4,
            weights_independent=True,
            override="triton_hyperconnection_mix",
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(result, expected, rtol=0.01, atol=0.004)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() not in {(10, 0), (10, 3), (10, 7)},
    reason="requires SM100/SM103/SM107",
)
@pytest.mark.parametrize(("world_size", "dense_tp"), [(1, 1), (2, 2), (2, 1)])
@torch.inference_mode()
def test_target_prefill_weight_admission(
    monkeypatch, world_size: int, dense_tp: int
) -> None:
    from tokenspeed_kernel.selection import kernel_override

    from tokenspeed.runtime.configs.qwen4_exp_config import Qwen4ExpTextConfig
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
    from tokenspeed.runtime.utils.env import global_server_args_dict

    config = Qwen4ExpTextConfig(
        vocab_size=128,
        hidden_size=2560,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        layer_types=["full_attention", "full_attention"],
        hc_count=4,
        hc_lowrank=320,
        num_experts=None,
    )
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        model = Qwen4ExpModel(
            config,
            Mapping(
                rank=0,
                world_size=world_size,
                attn_tp_size=world_size,
                dense_tp_size=dense_tp,
            ),
            enable_fp8_attn_proj=False,
        )
    for site in model.modules():
        if isinstance(site, GatedResidualSimple):
            site.process_weights_after_loading(site)
    first, second = model.layers
    rows = 8
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=1,
        input_num_tokens=rows,
        forward_mode=ForwardMode.EXTEND,
        output_layout=ForwardOutputLayout(1, 1, 0, 1),
    )
    hyper_input = torch.randn(rows, 4 * 2560, device="cuda", dtype=torch.bfloat16)
    block, residuals = first.attn_hyper_connection.mix(hyper_input, normalized=None)
    expected = first.mlp_hyper_connection.combine_mix(block, residuals, ctx)
    with kernel_override(
        "residual", "gated_residual_prefill", "cute_dsl_gated_residual_prefill"
    ):
        monkeypatch.setitem(global_server_args_dict, "numerics", "rl-bitwise")
        model.prepare_prefill_weights()
        assert first.mlp_hyper_connection.prefill_projection is None
        assert second.attn_hyper_connection.prefill_projection is None
        monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
        model.prepare_prefill_weights()
    # The first attention mixer and the final output never consume a fused boundary.
    assert first.attn_hyper_connection.prefill_projection is None
    assert model.hyper_connection_mixer.prefill_projection is None
    first_storage = first.mlp_hyper_connection.prefill_projection.untyped_storage()
    sites = [second.mlp_hyper_connection]
    if world_size == dense_tp:
        sites.append(second.attn_hyper_connection)
    else:
        # The gather between injection and mixing prevents this fused boundary.
        assert second.attn_hyper_connection.prefill_projection is None
    for site in sites:
        assert (
            site.prefill_projection.untyped_storage().data_ptr()
            == first_storage.data_ptr()
        )
    # Preparing weights for large prefills preserves native BF16 small-batch results.
    actual = first.mlp_hyper_connection.combine_mix(block, residuals, ctx)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in {(10, 0), (10, 3), (10, 7)},
    reason="requires SM100/SM103/SM107",
)
@torch.inference_mode()
def test_fused_prefill_graph_replay() -> None:
    from dataclasses import replace

    from tokenspeed_kernel.selection import kernel_override

    from tokenspeed.runtime.execution.breakable_cuda_graph import BreakableCapture
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.layers.hyperconnection import (
        prepare_gated_residual_prefill_weights,
    )

    rows, hc, hidden = 16384, 4, 2560
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=1,
        input_num_tokens=rows,
        forward_mode=ForwardMode.EXTEND,
        output_layout=ForwardOutputLayout(1, 1, 0, 1),
        is_prefill_graph_dummy=True,
    )
    with torch.device("cuda"):
        mixer = GatedResidualSimple(
            HyperConnectionConfig(hc_count=hc, hidden_size=hidden, hc_lowrank=320)
        ).bfloat16()
        mixer.process_weights_after_loading(mixer)
        block, residual, logits = [
            torch.randn(rows, width, dtype=torch.bfloat16)
            for width in (hidden, hc * hidden, hc)
        ]
    state = (residual, residual, logits)
    with kernel_override(
        "residual", "gated_residual_prefill", "cute_dsl_gated_residual_prefill"
    ):
        prepare_gated_residual_prefill_weights([mixer])
        graph = BreakableCapture(
            memory_saver_adapter=TorchMemorySaverAdapter.create(False, device="cuda")
        )
        graph.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(graph.stream):
            mixer.combine_mix(block, state, ctx)
        torch.cuda.current_stream().wait_stream(graph.stream)
        with graph:
            mixed, captured = mixer.combine_mix(block, state, ctx)

        for live_rows, num_decodes, width in (
            (rows, 0, 1),
            (rows, 1, 1),
            (16037, 42, 4),
        ):
            block[:live_rows].normal_()
            block[live_rows:].zero_()
            live_ctx = replace(
                ctx,
                bs=1 + num_decodes,
                forward_mode=ForwardMode.from_num_extends(1, 1 + num_decodes),
                output_layout=ForwardOutputLayout(1, 1, num_decodes, width),
                is_prefill_graph_dummy=False,
                input_num_tokens=live_rows,
            )
            # Use the bucket geometry on both sides to isolate replay from split-K rounding.
            expected, eager = mixer.combine_mix(block, state, live_ctx)
            graph.replay(valid_rows=live_rows)
            torch.testing.assert_close(mixed, expected, rtol=0, atol=0)
            torch.testing.assert_close(captured.gate, eager.gate, rtol=0, atol=0)

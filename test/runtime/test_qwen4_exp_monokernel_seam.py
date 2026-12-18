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

"""The Qwen4-Exp decode monokernel seam: which forwards take the kernels, how
the layers are packed, and which layer classes the switch builds. CPU only."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import FusedDecodeLayer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.configs.qwen4_exp_config import Qwen4ExpTextConfig  # noqa: E402
from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.drafter.eagle import (  # noqa: E402
    AcceptedPrefixPublisher,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.output_layout import (  # noqa: E402
    ForwardOutputLayout,
)
from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (  # noqa: E402
    Qwen4ExpBackend,
)
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig  # noqa: E402
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig  # noqa: E402
from tokenspeed.runtime.layers.dense.unquant import (  # noqa: E402
    UnquantizedLinearMethod,
)
from tokenspeed.runtime.layers.dense.w8a8_fp8 import W8A8Fp8LinearMethod  # noqa: E402
from tokenspeed.runtime.layers.quantization.w8a8_fp8 import (  # noqa: E402
    W8A8Fp8Config,
)
from tokenspeed.runtime.models.monokernel import (  # noqa: E402
    NoMonokernel,
    unserved_error,
)
from tokenspeed.runtime.models.qwen4_exp import (  # noqa: E402
    Qwen4ExpAttentionDecoderLayer,
    Qwen4ExpLinearDecoderLayer,
    Qwen4ExpModel,
    Qwen4ExpMonokernelAttentionDecoderLayer,
    Qwen4ExpMonokernelLinearDecoderLayer,
)
from tokenspeed.runtime.models.qwen4_exp_monokernel import (  # noqa: E402
    ATTENTION_TP,
    MAX_ROWS,
    NOT_BF16_SHARED,
    NOT_MXFP4,
    NOT_RENORMALIZED,
    DeltaMonokernelLayer,
    QSAMonokernelLayer,
    Qwen4ExpMonokernelState,
    _common_reasons,
    _dense_all,
    _max_rows,
    _moe_tensors,
    enable_decode_monokernels,
    forward_chain,
)
from tokenspeed.runtime.models.qwen4_exp_nextn import (  # noqa: E402
    Qwen4ExpDraftAttentionDecoderLayer,
    Qwen4ExpDraftModel,
    Qwen4ExpMonokernelDraftAttentionDecoderLayer,
)
from tokenspeed.runtime.utils.server_args import (  # noqa: E402
    DECODE_MONOKERNEL_ARCHITECTURES,
    decode_monokernel_refusal,
)


class _DraftBackend:
    """The draft model's attention backend: QSA only, no recurrent state."""

    @property
    def linear_attn_backend(self):
        raise RuntimeError("the draft backend has no linear attention")

    def advance_draft_forward_metadata(self, seq_lens: torch.Tensor) -> None:
        del seq_lens


def _decode_ctx(bs: int, rows: int, narrowing) -> ForwardContext:
    return ForwardContext(
        attn_backend=narrowing.attn_backend if narrowing else _DraftBackend(),
        token_to_kv_pool=None,
        bs=bs,
        num_extends=0,
        input_num_tokens=rows,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, bs, 1),
        draft_narrowing=narrowing,
    )


def test_draft_steps_take_the_kernels() -> None:
    """Every draft step of up to 8 rows takes the kernels: the first step
    (the requests' verified rows, chains; a prefix launch, then the live
    rows' decode launch) and the one-row steps after it. The draft backend
    has no recurrent state, and the rule never asks for it."""
    backend = _DraftBackend()
    first = AcceptedPrefixPublisher(backend, torch.tensor([7]))
    assert forward_chain(4, _decode_ctx(1, 4, first), MAX_ROWS) == 4
    assert forward_chain(1, _decode_ctx(1, 1, None), MAX_ROWS) == 1
    assert forward_chain(4, _decode_ctx(4, 4, None), MAX_ROWS) == 1
    two = AcceptedPrefixPublisher(backend, torch.tensor([7, 9]))
    assert forward_chain(4, _decode_ctx(2, 4, two), MAX_ROWS) == 2
    assert forward_chain(8, _decode_ctx(2, 8, two), MAX_ROWS) == 4
    assert forward_chain(12, _decode_ctx(3, 12, two), MAX_ROWS) is None
    assert forward_chain(8, _decode_ctx(8, 8, None), MAX_ROWS) == 1
    assert forward_chain(9, _decode_ctx(9, 9, None), MAX_ROWS) is None


def test_a_target_verify_without_gated_deltanet_keeps_the_regular_path() -> None:
    """A Qwen4-Exp view without Gated DeltaNet layers has no ReplaySSM
    payload for the kernels to fill: its verify keeps the regular path
    instead of failing on the missing recurrent backend."""
    qsa = MHAConfig(
        backend_name="qsa",
        num_attention_heads=1,
        num_kv_heads=1,
        head_dim=2,
        attn_tp_size=1,
        cache_layer_types=("full_attention",),
        sliding_window_tokens=None,
    )
    config = AttnConfig(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        kv_cache_mxfp8=False,
        kernel_page_size=64,
        context_len=1024,
        max_bs=2,
        max_resident_requests=2,
        pd_disaggregation_enabled=False,
        speculative_num_steps=3,
        speculative_num_draft_tokens=4,
        is_draft=False,
        draft_block_decode=False,
        components=(qsa,),
    )
    # The full-attention child only, with no hybrid wrapper.
    backend = Qwen4ExpBackend(config, _DraftBackend(), None, None)
    assert not backend.has_linear_attn

    def verify_ctx(rows: int) -> ForwardContext:
        return ForwardContext(
            attn_backend=backend,
            token_to_kv_pool=None,
            bs=1,
            num_extends=0,
            input_num_tokens=rows,
            forward_mode=ForwardMode.DECODE,
            output_layout=ForwardOutputLayout(0, 0, 1, 1),
            draft_narrowing=None,
        )

    assert forward_chain(4, verify_ctx(4), MAX_ROWS) is None
    # One row per request still takes the kernels.
    assert forward_chain(1, verify_ctx(1), MAX_ROWS) == 1


def test_every_fused_draft_layer_reads_the_lengths_from_before_the_publish() -> None:
    """The draft's first step publishes the accepted lengths into the buffer
    that holds the verified rows' lengths. A second fused layer of the same
    forward must still see the lengths from before the publish."""
    seq_lens = torch.tensor([12, 15])

    class _PublishingBackend(_DraftBackend):
        def advance_draft_forward_metadata(self, lengths: torch.Tensor) -> None:
            seq_lens.copy_(lengths)

    narrowing = AcceptedPrefixPublisher(_PublishingBackend(), torch.tensor([10, 11]))
    state = Qwen4ExpMonokernelState(
        torch.device("cpu"), scratch_pairs=1, layers=1, max_rows=MAX_ROWS
    )
    state.start_step()
    first = state.draft_lengths(seq_lens, narrowing)
    assert seq_lens.tolist() == [10, 11]
    second = state.draft_lengths(seq_lens, narrowing)
    assert first.tolist() == second.tolist() == [12, 15]
    # The next forward copies its own lengths.
    state.start_step()
    assert state.draft_lengths(seq_lens, narrowing).tolist() == [10, 11]


class _RegularLayer(torch.nn.Module):
    """A regular decoder layer that records the forwards it runs."""

    def __init__(self) -> None:
        super().__init__()
        self.layer_id = 0
        self.ple = None
        self.forwards = 0

    def forward(
        self, positions, hidden_states, residual, ctx, input_ids, aux_hidden_states=None
    ):
        self.forwards += 1
        if aux_hidden_states is not None:
            aux_hidden_states.append(hidden_states)
        return hidden_states, residual


class _MonokernelLayer(QSAMonokernelLayer, _RegularLayer):
    pass


class _DeltaMonokernelLayer(DeltaMonokernelLayer, _RegularLayer):
    pass


class _Packing:
    """Packing without the checkpoint's weights: the layer packs into a
    layer of its own, or fails with its reasons."""

    def __init__(self, layer_id: int, reasons: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.reasons = reasons
        self.final_mixer: torch.nn.Module | None = None

    def prepare_monokernel(self, final_mixer: torch.nn.Module | None) -> None:
        if self.reasons:
            raise NoMonokernel(*self.reasons)
        self.final_mixer = final_mixer
        self.fused = FusedDecodeLayer(
            decode=None,
            weights=None,
            scratch_pairs=4 + self.layer_id,
            late_weights=torch.tensor([self.layer_id]),
        )


class _PackingDelta(_Packing, DeltaMonokernelLayer, _RegularLayer):
    pass


class _PackingQSA(_Packing, QSAMonokernelLayer, _RegularLayer):
    pass


class _Backbone(torch.nn.Module):
    def __init__(self, layers) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)
        self.hyper_connection_mixer = torch.nn.Linear(1, 1)
        self.monokernel_state: Qwen4ExpMonokernelState | None = None


@pytest.mark.parametrize("last", [_PackingQSA, _PackingDelta])
def test_packing_shares_one_state_and_folds_the_final_mixer(last) -> None:
    """Every layer gets the shared state and the next layer's late weights
    to warm. Only a last layer whose launch can run the final mixer (QSA)
    gets it."""
    layers = [_PackingDelta(0), _PackingQSA(1), _PackingDelta(2), last(3)]
    model = _Backbone(layers)
    enable_decode_monokernels(model)
    state = model.monokernel_state
    assert state is not None and state.scratch.numel() == 7
    # A draft first step's prefix launch tags as layer len(layers) + i.
    assert state.layers == 4
    assert all(layer.monokernel_state is state for layer in layers)
    assert [layer.warm.tolist() for layer in layers[:3]] == [[1], [2], [3]]
    assert layers[3].warm is None
    folds = last is _PackingQSA
    assert [layer.final_mixer for layer in layers] == [None, None, None] + [
        model.hyper_connection_mixer if folds else None
    ]


def test_packing_fails_and_names_every_unserved_layer() -> None:
    layers = [
        _PackingDelta(0, (ATTENTION_TP,)),
        _PackingQSA(1),
        _PackingQSA(2, (ATTENTION_TP, NOT_MXFP4)),
    ]
    model = _Backbone(layers)
    with pytest.raises(ValueError) as error:
        enable_decode_monokernels(model)
    assert str(error.value) == unserved_error(
        "_Backbone", {0: [ATTENTION_TP], 2: [ATTENTION_TP, NOT_MXFP4]}
    )
    assert model.monokernel_state is None


def test_a_monokernel_layer_runs_other_forwards_with_its_regular_code() -> None:
    """A forward that the kernels do not serve (here 9 rows, past the
    kernels' plans) runs the regular layer's code."""
    layer = _MonokernelLayer()
    rows = torch.zeros(9, 2)
    out = layer(
        positions=None,
        hidden_states=rows,
        residual=None,
        ctx=_decode_ctx(9, 9, None),
        input_ids=None,
    )
    assert out[0] is rows and layer.forwards == 1


def test_a_launch_refuses_a_pending_residual() -> None:
    """Every layer of a forward launches or none does, so a launch never
    gets a pending residual. If one does, it fails instead of combining it."""
    layer = _MonokernelLayer()
    layer.monokernel_state = Qwen4ExpMonokernelState(
        torch.device("cpu"), scratch_pairs=1, layers=1, max_rows=MAX_ROWS
    )
    rows = torch.zeros(1, 2)
    with pytest.raises(RuntimeError, match="pending residual"):
        layer(
            positions=None,
            hidden_states=rows,
            residual=(rows, rows, rows),
            ctx=_decode_ctx(1, 1, None),
            input_ids=None,
        )
    assert layer.forwards == 0


def _launch(layer, aux_hidden_states):
    """Run ``layer`` as a one-row decode launch with the regular layer's
    keyword arguments, as ``Qwen4ExpModel.forward`` calls it."""
    layer.monokernel_state = Qwen4ExpMonokernelState(
        torch.device("cpu"), scratch_pairs=1, layers=1, max_rows=MAX_ROWS
    )
    rows = torch.zeros(1, 2)
    return layer(
        positions=None,
        hidden_states=rows,
        residual=(rows, rows, rows),
        ctx=_decode_ctx(1, 1, None),
        input_ids=None,
        aux_hidden_states=aux_hidden_states,
    )


@pytest.mark.parametrize("cls", [_MonokernelLayer, _DeltaMonokernelLayer])
def test_a_launch_takes_the_model_aux_argument_without_a_tap(cls) -> None:
    """The model passes ``aux_hidden_states=None`` to every layer it does not
    tap. A launch takes it and goes on (here to the pending residual check,
    the first thing the launch does with its inputs)."""
    layer = cls()
    with pytest.raises(RuntimeError, match="pending residual"):
        _launch(layer, None)
    assert layer.forwards == 0


@pytest.mark.parametrize("cls", [_MonokernelLayer, _DeltaMonokernelLayer])
def test_a_launch_refuses_an_aux_tap(cls) -> None:
    """A launch hands over no attention input, so a tap request fails
    instead of leaving the tap list short."""
    layer = cls()
    taps: list[torch.Tensor] = []
    with pytest.raises(RuntimeError, match="aux hidden-state tap"):
        _launch(layer, taps)
    assert taps == [] and layer.forwards == 0


@pytest.mark.parametrize("cls", [_MonokernelLayer, _DeltaMonokernelLayer])
def test_a_regular_forward_of_a_monokernel_layer_passes_the_tap_on(cls) -> None:
    """A forward the kernels do not serve runs the regular code, which
    takes the tap."""
    layer = cls()
    rows = torch.zeros(9, 2)
    taps: list[torch.Tensor] = []
    layer(
        positions=None,
        hidden_states=rows,
        residual=None,
        ctx=_decode_ctx(9, 9, None),
        input_ids=None,
        aux_hidden_states=taps,
    )
    assert len(taps) == 1 and taps[0] is rows and layer.forwards == 1


def test_the_switch_refuses_a_model_without_monokernels() -> None:
    for architecture in DECODE_MONOKERNEL_ARCHITECTURES:
        assert decode_monokernel_refusal([architecture]) is None
    refusal = decode_monokernel_refusal(["Qwen3ForCausalLM"])
    assert refusal is not None and "Qwen3ForCausalLM" in refusal


@pytest.mark.parametrize("switch", [False, True])
def test_the_switch_builds_the_monokernel_layer_classes(switch) -> None:
    """With --decode-monokernel, the target builds each layer from its
    monokernel class; without it, from the regular class."""
    model = Qwen4ExpModel.__new__(Qwen4ExpModel)
    torch.nn.Module.__init__(model)
    model.config = Qwen4ExpTextConfig(decode_monokernel=switch)
    built = {
        layer_type: model.decoder_layer_cls(layer_type)
        for layer_type in ("attention", "linear_attention")
    }
    if switch:
        assert built == {
            "attention": Qwen4ExpMonokernelAttentionDecoderLayer,
            "linear_attention": Qwen4ExpMonokernelLinearDecoderLayer,
        }
    else:
        assert built == {
            "attention": Qwen4ExpAttentionDecoderLayer,
            "linear_attention": Qwen4ExpLinearDecoderLayer,
        }


@pytest.mark.parametrize("shares_index", [False, True])
def test_a_draft_that_shares_the_index_builds_the_regular_layer(
    shares_index,
) -> None:
    """Draft steps that reuse the first step's top-k keep the regular draft
    layer even with the switch: the monokernel selects its own top-k."""
    model = Qwen4ExpDraftModel.__new__(Qwen4ExpDraftModel)
    torch.nn.Module.__init__(model)
    model.config = Qwen4ExpTextConfig(
        decode_monokernel=True, index_share_for_mtp_iteration=shares_index
    )
    expected = (
        Qwen4ExpDraftAttentionDecoderLayer
        if shares_index
        else Qwen4ExpMonokernelDraftAttentionDecoderLayer
    )
    assert model.decoder_layer_cls("attention") is expected


def _linear(method, rows: int, cols: int) -> torch.nn.Module:
    """A projection module as a linear layer holds it, its weights created
    and processed after loading by ``method``."""
    layer = torch.nn.Module()
    layer.quant_method = method
    method.create_weights(
        layer, cols, [rows], cols, rows, torch.bfloat16, weight_loader=None
    )
    return layer


def test_packing_reads_bf16_and_per_channel_fp8_projections() -> None:
    """The kernels read a BF16 projection's weight, and a per-channel FP8
    one (the AttnFP8 checkpoint's) as its row-major E4M3 weight and FP32
    row scales; any other projection serves no kernel."""
    bf16 = _linear(UnquantizedLinearMethod(), 32, 64)
    fp8 = _linear(W8A8Fp8LinearMethod(W8A8Fp8Config(True)), 32, 64)
    codes = torch.randn(32, 64).to(torch.float8_e4m3fn)
    fp8.weight.data.copy_(codes)
    fp8.weight_scale.data.copy_(torch.rand(32, 1))
    scales = fp8.weight_scale.data.reshape(-1).clone()
    fp8.quant_method.process_weights_after_loading(fp8)
    weights = _dense_all((bf16, fp8))
    # Read in place.
    assert weights[0].data_ptr() == bf16.weight.data_ptr()
    weight, scale = weights[1]
    assert weight.shape == (32, 64) and weight.is_contiguous()
    assert torch.equal(weight.view(torch.uint8), codes.view(torch.uint8))
    assert torch.equal(scale, scales)
    # A projection in another format (here BF16 kept as FP32) has no kernel.
    other = _linear(UnquantizedLinearMethod(), 32, 64)
    other.weight.data = other.weight.data.float()
    assert _dense_all((bf16, other)) is None


def _block_fp8_moe(kernel: str, shared_method) -> torch.nn.Module:
    """A MoE block whose routed experts run ``kernel`` over 128 x 128
    block-FP8 weights, with a shared expert of ``shared_method``."""
    experts = torch.nn.Module()
    experts.plan = {"apply_kernel_name": kernel}
    for name, shape in (("w13_weight", (4, 256, 128)), ("w2_weight", (4, 128, 128))):
        weight = torch.zeros(shape, dtype=torch.float8_e4m3fn)
        setattr(experts, name, torch.nn.Parameter(weight, requires_grad=False))
    experts.w13_weight_scale_inv = torch.nn.Parameter(
        torch.ones(4, 2, 1), requires_grad=False
    )
    experts.w2_weight_scale_inv = torch.nn.Parameter(
        torch.ones(4, 1, 1), requires_grad=False
    )
    mlp = torch.nn.Module()
    mlp.experts = experts
    mlp.topk = SimpleNamespace(topk_config=SimpleNamespace(top_k=2, renormalize=True))
    mlp.gate = torch.nn.Linear(128, 4, bias=False, dtype=torch.bfloat16)
    mlp.shared_expert_gate = torch.nn.Linear(128, 1, bias=False, dtype=torch.bfloat16)
    mlp.shared_expert = torch.nn.Module()
    mlp.shared_expert.gate_up_proj = _linear(shared_method, 256, 128)
    mlp.shared_expert.down_proj = _linear(shared_method, 128, 128)
    return mlp


@pytest.mark.parametrize(
    ("kernel", "n16k32"),
    [
        ("gluon_fp8_block_exact_mfma_moe_apply", True),
        ("gluon_fp8_block_precomputed_moe_apply", False),
        ("triton_fp8_block_precomputed_moe_apply", False),
    ],
)
def test_packing_reads_block_fp8_experts_in_their_layout(kernel, n16k32) -> None:
    """Block-FP8 routed experts pack as the "fp8" format: their E4M3 weights
    and inverse scales in place, in the N16/K32 tiles of the kernel whose
    preprocessor packs them or row-major, and the BF16 shared expert."""
    mlp = _block_fp8_moe(kernel, UnquantizedLinearMethod())
    experts = mlp.experts
    tensors, tiled = _moe_tensors(mlp)
    assert not tiled
    assert tensors["experts"] == "fp8"
    assert tensors["top_k"] == 2
    assert tensors["n16k32"] is n16k32
    for key, value in (
        ("w13", experts.w13_weight),
        ("s13", experts.w13_weight_scale_inv),
        ("w2", experts.w2_weight),
        ("s2", experts.w2_weight_scale_inv),
        ("shared_gu", mlp.shared_expert.gate_up_proj.weight),
        ("shared_dn", mlp.shared_expert.down_proj.weight),
    ):
        assert tensors[key].data_ptr() == value.data_ptr(), key


def test_a_router_that_keeps_raw_top_k_weights_has_no_monokernel() -> None:
    """The fused router renormalizes the selected experts' weights, so a layer
    whose router does not (norm_topk_prob off) keeps the regular path."""
    mlp = _block_fp8_moe(
        "gluon_fp8_block_exact_mfma_moe_apply", UnquantizedLinearMethod()
    )
    layer = SimpleNamespace(
        is_moe=True,
        mlp=mlp,
        mapping=SimpleNamespace(
            attn=SimpleNamespace(tp_size=1), moe=SimpleNamespace(world_size=1)
        ),
    )
    assert _common_reasons(layer) == []
    mlp.topk.topk_config.renormalize = False
    assert _common_reasons(layer) == [NOT_RENORMALIZED]


def test_packing_refuses_block_fp8_experts_with_a_quantized_shared_expert() -> None:
    """The FP8 experts' stages read a BF16 shared expert only."""
    mlp = _block_fp8_moe(
        "gluon_fp8_block_precomputed_moe_apply",
        W8A8Fp8LinearMethod(W8A8Fp8Config(True)),
    )
    with pytest.raises(NoMonokernel, match=NOT_BF16_SHARED):
        _moe_tensors(mlp)


def test_the_row_cap_reads_a_strict_integer(monkeypatch) -> None:
    """TOKENSPEED_QWEN4_EXP_MONOKERNEL_MAX_ROWS lowers the rows from
    MAX_ROWS; anything but an integer 1-8 fails instead of falling back."""
    monkeypatch.delenv("TOKENSPEED_QWEN4_EXP_MONOKERNEL_MAX_ROWS", raising=False)
    assert _max_rows() == MAX_ROWS == 8
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_MONOKERNEL_MAX_ROWS", "4")
    assert _max_rows() == 4
    for value in ("0", "9", "four", "4.5", "-1"):
        monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_MONOKERNEL_MAX_ROWS", value)
        with pytest.raises(ValueError, match="integer 1-8"):
            _max_rows()


def test_the_row_cap_gates_the_launches_and_sizes_the_state() -> None:
    """With a cap of 4, one request's 4-row verify chain and draft steps of
    up to 4 requests take the kernels, two requests' 8-row verify keeps the
    regular path, and the state's constants hold 4 rows. A layer before
    packing (no state) keeps MAX_ROWS."""
    backend = _DraftBackend()
    one = AcceptedPrefixPublisher(backend, torch.tensor([7]))
    two = AcceptedPrefixPublisher(backend, torch.tensor([7, 9]))
    state = Qwen4ExpMonokernelState(
        torch.device("cpu"), scratch_pairs=1, layers=1, max_rows=4
    )
    layer = _MonokernelLayer()
    layer.monokernel_state = state
    assert layer.launch_chain(4, _decode_ctx(1, 4, one)) == 4
    assert layer.launch_chain(4, _decode_ctx(4, 4, None)) == 1
    assert layer.launch_chain(8, _decode_ctx(2, 8, two)) is None
    assert layer.launch_chain(5, _decode_ctx(5, 5, None)) is None
    assert state._no_page.shape == (4,)
    assert max(bs * chain for bs, chain in state._scratch_rows) == 4
    layer.monokernel_state = None
    assert layer.launch_chain(8, _decode_ctx(2, 8, two)) == 4


def test_enabling_the_monokernels_reads_the_row_cap(monkeypatch) -> None:
    """The cap is read when the monokernels are enabled, not at import: a
    malformed value fails there, and a valid one reaches the shared state."""
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_MONOKERNEL_MAX_ROWS", "nine")
    with pytest.raises(ValueError, match="integer 1-8"):
        enable_decode_monokernels(_Backbone([_PackingDelta(0), _PackingQSA(1)]))
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_MONOKERNEL_MAX_ROWS", "4")
    model = _Backbone([_PackingDelta(0), _PackingQSA(1)])
    enable_decode_monokernels(model)
    assert model.monokernel_state.max_rows == 4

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

"""Kimi-K3 AttnRes mixing + router numerics tests (cheap; kernel parity on GPU).

Covers the ``attn_res_fwd`` op the model routes AttnRes mixing through: the
torch fallback must match the reference ``modeling_kimi.py::_apply_attn_res``
math, the model wiring must slice candidates correctly, and (when a Blackwell
kernel build is present) the CUDA kernel must match the torch fallback.
"""

import os
import sys
from contextlib import contextmanager
from types import MethodType, SimpleNamespace
from unittest import mock

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

import tokenspeed_kernel.ops.residual as residual_ops  # noqa: E402
from tokenspeed_kernel.ops.residual import attn_res_fwd  # noqa: E402
from tokenspeed_kernel.ops.residual.torch import torch_attn_res_fwd  # noqa: E402

from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.layers.layernorm import RMSNorm  # noqa: E402
from tokenspeed.runtime.layers.linear import ReplicatedLinear  # noqa: E402
from tokenspeed.runtime.models import kimi_k3  # noqa: E402

_HIDDEN = 64
_BLOCKS = 4
_EPS = 1e-5


def _make_inputs(num_tokens: int, seed: int = 0):
    torch.manual_seed(seed)
    prefix_sum = torch.randn(num_tokens, _HIDDEN, dtype=torch.bfloat16)
    # Block-major [num_blocks, T, hidden], matching the model's scratch layout.
    block_residual = torch.randn(_BLOCKS, num_tokens, _HIDDEN, dtype=torch.bfloat16)
    norm = RMSNorm(_HIDDEN, eps=_EPS)
    norm.weight.data.uniform_(0.5, 1.5)
    proj = torch.nn.Linear(_HIDDEN, 1, bias=False)
    return prefix_sum, block_residual, proj, norm


def _reference_apply_attn_res(prefix_sum, block_residual, proj, norm):
    """The checkpoint's modeling_kimi.py::_apply_attn_res, over block-major
    candidates [N, T, H] = blocks then the current stream."""
    return torch_attn_res_fwd(
        layer_residual=prefix_sum.clone(),
        block_residual=block_residual,
        res_weight=proj.weight.squeeze(0),
        rms_weight=norm.weight,
        eps=norm.variance_epsilon,
    )


def _bind_dense_mlp(layer):
    """Give a fake decoder layer the real ``dense_mlp`` over its ``mlp``,
    with no dense reduce on the attention reducer."""
    layer._dense_reduce_on_attn = False
    layer.dense_mlp = MethodType(kimi_k3.KimiLinearDecoderLayer.dense_mlp, layer)


class TestAttnResTests:
    def test_attn_res_fold_rewrites_its_products_in_place(self):
        layer = kimi_k3.KimiLinearDecoderLayer.__new__(kimi_k3.KimiLinearDecoderLayer)
        torch.nn.Module.__init__(layer)
        layer.self_attention_res_norm = RMSNorm(_HIDDEN, eps=_EPS)
        layer.mlp_res_norm = RMSNorm(_HIDDEN, eps=_EPS)
        layer.self_attention_res_proj = ReplicatedLinear(_HIDDEN, 1, bias=False)
        layer.mlp_res_proj = ReplicatedLinear(_HIDDEN, 1, bias=False)
        layer._attn_wp = None
        layer._mlp_wp = None

        def load(seed):
            torch.manual_seed(seed)
            with torch.no_grad():
                for module in (
                    layer.self_attention_res_norm,
                    layer.mlp_res_norm,
                    layer.self_attention_res_proj,
                    layer.mlp_res_proj,
                ):
                    module.weight.uniform_(0.5, 1.5)
            layer.fold_attn_res_weights()
            return [
                (norm.weight.float() * proj.weight.reshape(-1).float()).to(
                    torch.bfloat16
                )
                for norm, proj in (
                    (layer.self_attention_res_norm, layer.self_attention_res_proj),
                    (layer.mlp_res_norm, layer.mlp_res_proj),
                )
            ]

        load(0)
        attn_wp, mlp_wp = layer._attn_wp, layer._mlp_wp
        # A live update re-derives into the tensors captured graphs read.
        expected = load(1)
        assert layer._attn_wp is attn_wp and layer._mlp_wp is mlp_wp
        assert torch.equal(attn_wp, expected[0]) and torch.equal(mlp_wp, expected[1])

    def test_batched_iris_reduce_consumes_attnres_combine(self):

        import tokenspeed.runtime.models.kimi_k3_comm as kimi_k3_comm

        group = object()
        comm = kimi_k3_comm.K3AttnComm.__new__(kimi_k3_comm.K3AttnComm)
        comm.iris_state = SimpleNamespace(
            attnres_supported=mock.Mock(),
            attnres_combine=mock.Mock(),
            reduce_attention=mock.Mock(return_value=None),
        )
        comm.attn_ar_fusion_ok = False
        comm.cute_ar = None
        comm.mapping = SimpleNamespace(
            nprocs_per_node=8,
            attn=SimpleNamespace(tp_rank=0, tp_group=tuple(range(8))),
        )
        partial = torch.randn(4, _HIDDEN, dtype=torch.bfloat16)
        prefix = torch.randn_like(partial)
        scratch = (object(), object(), object())
        mlp_wp = torch.randn(_HIDDEN, dtype=torch.bfloat16)
        out_weight = torch.randn(_HIDDEN, dtype=torch.bfloat16)
        combine = (scratch, object(), object(), out_weight, _EPS)
        expected_h = torch.randn_like(partial)
        expected_residual = torch.randn_like(partial)

        with (
            mock.patch.object(kimi_k3_comm, "_get_process_group", return_value=group),
            mock.patch.object(
                comm.iris_state,
                "attnres_supported",
                return_value=True,
            ) as supported,
            mock.patch.object(
                comm.iris_state,
                "attnres_combine",
                return_value=(expected_h, expected_residual),
            ) as fused,
        ):
            residual, hidden = comm.attn_reduce(
                partial,
                prefix,
                combine,
                producer_direct=False,
                mlp_wp=mlp_wp,
            )

        assert (residual) is (expected_residual)
        assert (hidden) is (expected_h)
        supported.assert_called_once()
        assert (supported.call_args.args[0]) is (partial)
        assert (supported.call_args.args[1]) is (prefix)
        assert (supported.call_args.args[2]) is (mlp_wp)
        fused.assert_called_once()

    def test_fused_attention_window_defers_attnres_combine(self):

        import tokenspeed.runtime.models.kimi_k3_comm as kimi_k3_comm

        group = object()
        comm = kimi_k3_comm.K3AttnComm.__new__(kimi_k3_comm.K3AttnComm)
        comm.iris_state = SimpleNamespace(
            attnres_supported=mock.Mock(),
            attnres_combine=mock.Mock(),
            reduce_attention=mock.Mock(return_value=None),
        )
        comm.attn_ar_fusion_ok = False
        comm.cute_ar = None
        comm.mapping = SimpleNamespace(
            nprocs_per_node=8,
            attn=SimpleNamespace(tp_rank=0, tp_group=tuple(range(8))),
        )
        partial = torch.randn(17, _HIDDEN, dtype=torch.bfloat16)
        prefix = torch.randn_like(partial)
        reduced = torch.randn_like(partial)
        combine = (
            (object(), object(), object()),
            object(),
            object(),
            torch.randn(_HIDDEN, dtype=torch.bfloat16),
            _EPS,
        )

        with (
            mock.patch.object(kimi_k3_comm, "_get_process_group", return_value=group),
            mock.patch.object(
                comm.iris_state,
                "attnres_supported",
                side_effect=lambda partial, *_args, **_kwargs: partial.shape[0] <= 16,
            ) as supported,
            mock.patch.object(
                kimi_k3_comm,
                "all_reduce",
                return_value=reduced,
            ) as fallback_reduce,
        ):
            residual, hidden = comm.attn_reduce(
                partial,
                prefix,
                combine,
                producer_direct=False,
                mlp_wp=torch.randn(_HIDDEN, dtype=torch.bfloat16),
            )

        torch.testing.assert_close(residual, prefix + reduced)
        assert (hidden) is None
        supported.assert_called_once()
        fallback_reduce.assert_called_once_with(partial, comm.mapping.attn.tp_group)

    def test_attnres_reduce_prefers_the_lamport_mailboxes(self, subtests):
        """Prepared or not, the partial reduces through the Iris mailboxes
        when they take it; the ordinary all-reduce serves the rest and every
        partial under the deterministic knobs."""
        import tokenspeed.runtime.models.kimi_k3_comm as kimi_k3_comm

        comm = kimi_k3_comm.K3AttnComm.__new__(kimi_k3_comm.K3AttnComm)
        comm.mapping = SimpleNamespace(attn=SimpleNamespace(tp_group=object()))
        partial = torch.randn(4, _HIDDEN, dtype=torch.bfloat16)
        prefix = torch.randn_like(partial)
        lamport = torch.randn_like(partial)
        fallback = torch.randn_like(partial)
        for producer_direct in (False, True):
            for served in (True, False):
                for knob in (
                    None,
                    "force_deterministic_rsag",
                    "batch_invariant_collectives",
                ):
                    with subtests.test(
                        producer_direct=producer_direct, served=served, knob=knob
                    ):
                        comm.iris_state = SimpleNamespace(
                            reduce_attention=mock.Mock(
                                return_value=lamport if served else None
                            )
                        )
                        args = {} if knob is None else {knob: True}
                        with (
                            mock.patch.dict(kimi_k3_comm.global_server_args_dict, args),
                            mock.patch.object(
                                kimi_k3_comm,
                                "all_reduce",
                                side_effect=lambda value, group: (
                                    (fallback,)
                                    if isinstance(value, tuple)
                                    else fallback
                                ),
                            ) as ordinary,
                        ):
                            residual, delta = comm.reduce_for_attnres(
                                partial, prefix, producer_direct=producer_direct
                            )
                        assert residual is prefix
                        if served and knob is None:
                            assert delta is lamport
                            ordinary.assert_not_called()
                            comm.iris_state.reduce_attention.assert_called_once_with(
                                partial
                            )
                        else:
                            assert delta is fallback
                            expected = (partial,) if producer_direct else partial
                            ordinary.assert_called_once_with(
                                expected, comm.mapping.attn.tp_group
                            )
                        if knob is not None:
                            comm.iris_state.reduce_attention.assert_not_called()

    def test_fused_attention_reduce_window(self, subtests):

        import tokenspeed.runtime.models.kimi_k3_comm as kimi_k3_comm

        combine = (
            (object(), object(), object()),
            object(),
            object(),
            torch.randn(_HIDDEN, dtype=torch.bfloat16),
            _EPS,
        )

        state = SimpleNamespace(attnres_supported=mock.Mock())
        with (
            mock.patch.object(
                kimi_k3_comm, "_get_process_group", return_value=object()
            ),
            mock.patch.object(
                state,
                "attnres_supported",
                side_effect=lambda partial, *_args, **_kwargs: partial.shape[0] <= 16,
            ) as supported,
        ):
            for num_tokens, expected in (
                (16, True),
                (17, False),
            ):
                with subtests.test(num_tokens=num_tokens):
                    partial = torch.randn(
                        num_tokens,
                        _HIDDEN,
                        dtype=torch.bfloat16,
                    )
                    comm = kimi_k3_comm.K3AttnComm.__new__(kimi_k3_comm.K3AttnComm)
                    comm.iris_state = state
                    comm.mapping = SimpleNamespace(
                        nprocs_per_node=8,
                        attn=SimpleNamespace(
                            tp_rank=0,
                            tp_group=tuple(range(8)),
                        ),
                    )
                    assert (
                        comm.fused_attnres_reduce_available(
                            partial,
                            partial,
                            combine,
                            torch.randn(_HIDDEN, dtype=torch.bfloat16),
                        )
                    ) == (expected)

        assert (supported.call_count) == (2)

    def test_torch_fallback_matches_reference(self):
        prefix_sum, block_residual, proj, norm = _make_inputs(17)
        got = torch_attn_res_fwd(
            layer_residual=prefix_sum,
            block_residual=block_residual,
            res_weight=proj.weight.reshape(-1).to(torch.bfloat16),
            rms_weight=norm.weight.to(torch.bfloat16),
            eps=_EPS,
        )
        ref = _reference_apply_attn_res(prefix_sum, block_residual, proj, norm)
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

    def test_model_wiring_slices_valid_blocks(self):
        prefix_sum, block_residual, proj, norm = _make_inputs(9, seed=2)
        got = kimi_k3._apply_attn_res(prefix_sum, block_residual, proj, norm, 2)
        ref = _reference_apply_attn_res(prefix_sum, block_residual[:2], proj, norm)
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

    def test_model_wiring_keeps_full_storage_only_for_snapshot_writes(self):
        prefix_sum, block_residual, proj, norm = _make_inputs(3)
        with mock.patch.object(
            kimi_k3, "attn_res_fwd", return_value=prefix_sum
        ) as forward:
            kimi_k3._apply_attn_res(prefix_sum, block_residual, proj, norm, 2)
            read_blocks = forward.call_args.args[1]
            assert (read_blocks.shape[0]) == (2)
            assert (read_blocks.data_ptr()) == (block_residual.data_ptr())

            kimi_k3._apply_attn_res(
                prefix_sum,
                block_residual,
                proj,
                norm,
                2,
                block_write_idx=2,
            )
            assert (forward.call_args.args[1]) is (block_residual)

    def test_zero_valid_blocks_is_identity(self):
        prefix_sum, block_residual, proj, norm = _make_inputs(5, seed=3)
        got = kimi_k3._apply_attn_res(prefix_sum, block_residual, proj, norm, 0)
        torch.testing.assert_close(got, prefix_sum)

    def test_delta_update_and_block_write_match_reference(self):
        prefix_sum, block_residual, proj, norm = _make_inputs(7, seed=7)
        delta = torch.randn_like(prefix_sum)
        original_prefix = prefix_sum.clone()
        original_blocks = block_residual.clone()

        got = attn_res_fwd(
            layer_residual=prefix_sum,
            block_residual=block_residual,
            res_weight=proj.weight.reshape(-1).to(torch.bfloat16),
            rms_weight=norm.weight.to(torch.bfloat16),
            eps=_EPS,
            delta=delta,
            num_valid_blocks=2,
            block_write_idx=2,
        )

        updated_prefix = (original_prefix + delta).to(torch.bfloat16)
        ref = _reference_apply_attn_res(updated_prefix, original_blocks[:2], proj, norm)
        torch.testing.assert_close(prefix_sum, updated_prefix, rtol=0, atol=0)
        torch.testing.assert_close(block_residual[2], updated_prefix, rtol=0, atol=0)
        torch.testing.assert_close(block_residual[:2], original_blocks[:2])
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

    def test_partial_snapshot_storage_is_a_dispatch_trait(self):
        prefix_sum, block_residual, proj, norm = _make_inputs(3)
        selected = SimpleNamespace(impl=torch_attn_res_fwd)
        with mock.patch.object(
            residual_ops, "select_kernel", return_value=selected
        ) as select:
            assert not (
                residual_ops.attn_res_fwd_available(
                    prefix_sum,
                    block_residual,
                    proj.weight.reshape(-1).to(torch.bfloat16),
                    norm.weight.to(torch.bfloat16),
                    num_valid_blocks=2,
                )
            )

        assert select.call_args.kwargs["traits"]["partial_block_storage"]

    def test_specialized_availability_rejects_cpu_inputs(self):
        hidden = 7168
        prefix_sum = torch.zeros(1, hidden, dtype=torch.bfloat16)
        block_residual = torch.zeros(1, 1, hidden, dtype=torch.bfloat16)
        weight = torch.ones(hidden, dtype=torch.bfloat16)

        assert not (
            residual_ops.attn_res_fwd_available(
                prefix_sum,
                block_residual,
                weight,
                weight,
                out_norm_weight=weight,
            )
        )
        actual = attn_res_fwd(
            prefix_sum,
            block_residual,
            weight,
            weight,
            out_norm_weight=weight,
        )
        expected = torch_attn_res_fwd(
            layer_residual=prefix_sum,
            block_residual=block_residual,
            res_weight=weight,
            rms_weight=weight,
            eps=1e-6,
            out_norm_weight=weight,
        )
        torch.testing.assert_close(actual, expected)

    def test_fused_model_graph_matches_vllm_operation_order(self, subtests):
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
        from tokenspeed.runtime.models import kimi_k3_comm

        for is_block_write_layer, forward_mode in (
            (False, ForwardMode.EXTEND),
            (True, ForwardMode.EXTEND),
            (False, ForwardMode.DECODE),
            (True, ForwardMode.DECODE),
        ):
            with subtests.test(
                is_block_write_layer=is_block_write_layer, forward_mode=forward_mode
            ):
                events = []
                hidden_states = torch.ones(4096, 4, dtype=torch.bfloat16)
                original_prefix = hidden_states.clone()
                block_residual = torch.zeros(3, 4096, 4, dtype=torch.bfloat16)
                reduced = torch.full_like(hidden_states, 3)

                def apply_attn_res(
                    prefix,
                    blocks,
                    proj,
                    norm,
                    num_valid_blocks,
                    out_norm=None,
                    *,
                    delta=None,
                    block_write_idx=-1,
                ):
                    del proj, norm, out_norm
                    events.append(
                        ("attn_res", prefix, delta, num_valid_blocks, block_write_idx)
                    )
                    if delta is not None:
                        prefix.add_(delta)
                    if block_write_idx >= 0:
                        blocks[block_write_idx].copy_(prefix)
                    return torch.full_like(prefix, len(events))

                class SelfAttention:
                    o_proj = None

                    def __call__(self, **kwargs):
                        events.append(("attention", kwargs["hidden_states"]))
                        return torch.full_like(hidden_states, 2)

                def reduce_attention(value, group):
                    del value, group
                    events.append(("all_reduce",))
                    return reduced

                def mlp(value):
                    events.append(("mlp", value))
                    return torch.full_like(value, 5)

                layer = SimpleNamespace(
                    is_block_write_layer=is_block_write_layer,
                    block_write_idx=1,
                    prev_valid_blocks=1,
                    self_attention_res_proj=object(),
                    self_attention_res_norm=object(),
                    input_layernorm=object(),
                    self_attn=SelfAttention(),
                    comm_manager=object(),
                    mapping=SimpleNamespace(attn=SimpleNamespace(tp_group=object())),
                    mlp_res_proj=SimpleNamespace(weight=torch.empty(1, _HIDDEN)),
                    mlp_res_norm=SimpleNamespace(
                        weight=torch.empty(_HIDDEN), variance_epsilon=_EPS
                    ),
                    post_attention_layernorm=SimpleNamespace(
                        weight=torch.empty(_HIDDEN), variance_epsilon=_EPS
                    ),
                    is_moe_layer=False,
                    mlp=mlp,
                    _prepare_next_fallback_attnres_partial=mock.Mock(),
                    _next_fallback_attnres_partial_args=mock.Mock(return_value=None),
                )
                _bind_dense_mlp(layer)
                layer.k3_comm = kimi_k3_comm.K3AttnComm.__new__(kimi_k3_comm.K3AttnComm)
                layer.k3_comm.iris_state = None
                layer.k3_comm.mapping = layer.mapping

                with (
                    mock.patch.object(kimi_k3, "_apply_attn_res", apply_attn_res),
                    mock.patch.object(
                        layer.k3_comm, "acquire_projection_output", return_value=None
                    ),
                    mock.patch.object(kimi_k3_comm, "all_reduce", reduce_attention),
                ):
                    result, actual_blocks = (
                        kimi_k3.KimiLinearDecoderLayer._forward_fused_attnres_graph(
                            layer,
                            positions=torch.empty(0),
                            hidden_states=hidden_states,
                            ctx=SimpleNamespace(forward_mode=forward_mode),
                            block_residual=block_residual,
                            stream=None,
                            banked=None,
                        )
                    )

                assert ([event[0] for event in events]) == (
                    ["attn_res", "attention", "all_reduce", "attn_res", "mlp"]
                )
                pre, post = events[0], events[3]
                assert (pre[1]) is (hidden_states)
                assert (pre[2]) is None
                assert (pre[3]) == (1)
                assert (pre[4]) == (1 if is_block_write_layer else -1)
                assert (post[3]) == (2 if is_block_write_layer else 1)
                assert (post[4]) == (-1)
                assert (actual_blocks) is (block_residual)
                if is_block_write_layer:
                    assert (post[1]) is (reduced)
                    assert (post[2]) is None
                    torch.testing.assert_close(block_residual[1], original_prefix)
                    torch.testing.assert_close(result, reduced + 5)
                else:
                    assert (post[1]) is (hidden_states)
                    assert (post[2]) is (reduced)
                    torch.testing.assert_close(result, original_prefix + reduced + 5)

    def test_fused_graph_projection_carries_the_next_split_partials(self, subtests):
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
        from tokenspeed.runtime.models import kimi_k3_comm

        dual, single = (object(),) * 6, (object(),) * 4
        for owed, fusable in (
            (None, True),
            (single, True),
            (dual, False),
            (dual, True),
        ):
            with subtests.test(owed=owed and len(owed), fusable=fusable):
                hidden_states = torch.ones(8, 4, dtype=torch.bfloat16)
                block_residual = torch.zeros(3, 8, 4, dtype=torch.bfloat16)
                mixed = torch.full_like(hidden_states, 7)
                self_attn = mock.Mock(return_value=torch.full_like(hidden_states, 2))
                self_attn.o_proj = None
                self_attn.can_fuse_attnres_partials.return_value = fusable
                layer = SimpleNamespace(
                    is_block_write_layer=True,
                    block_write_idx=1,
                    prev_valid_blocks=1,
                    self_attention_res_proj=object(),
                    self_attention_res_norm=object(),
                    input_layernorm=object(),
                    self_attn=self_attn,
                    comm_manager=object(),
                    mapping=SimpleNamespace(attn=SimpleNamespace(tp_group=object())),
                    mlp_res_proj=SimpleNamespace(weight=torch.empty(1, _HIDDEN)),
                    mlp_res_norm=SimpleNamespace(
                        weight=torch.empty(_HIDDEN), variance_epsilon=_EPS
                    ),
                    post_attention_layernorm=SimpleNamespace(
                        weight=torch.empty(_HIDDEN), variance_epsilon=_EPS
                    ),
                    is_moe_layer=False,
                    mlp=lambda value: torch.full_like(value, 5),
                    _prepare_next_fallback_attnres_partial=mock.Mock(),
                    _next_fallback_attnres_partial_args=mock.Mock(return_value=owed),
                )
                _bind_dense_mlp(layer)
                layer.k3_comm = kimi_k3_comm.K3AttnComm.__new__(kimi_k3_comm.K3AttnComm)
                layer.k3_comm.iris_state = None
                layer.k3_comm.mapping = layer.mapping

                with (
                    mock.patch.object(kimi_k3, "_apply_attn_res", return_value=mixed),
                    mock.patch.object(
                        layer.k3_comm, "acquire_projection_output", return_value=None
                    ),
                    mock.patch.object(
                        kimi_k3_comm, "all_reduce", side_effect=lambda value, _: value
                    ),
                ):
                    kimi_k3.KimiLinearDecoderLayer._forward_fused_attnres_graph(
                        layer,
                        positions=torch.empty(0),
                        hidden_states=hidden_states,
                        ctx=SimpleNamespace(forward_mode=ForwardMode.DECODE),
                        block_residual=block_residual,
                        stream=None,
                        banked=None,
                    )

                carried = owed is dual and fusable
                assert (self_attn.call_args.kwargs["attnres_partial_args"]) is (
                    dual if carried else None
                )
                assert (layer._prepare_next_fallback_attnres_partial.call_count) == (
                    0 if carried else 1
                )

    def test_mixer_passes_an_explicit_residual_shard_to_moe(self, subtests):
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        for writes_block, mode in (
            (False, ForwardMode.DECODE),
            (True, ForwardMode.MIXED),
        ):
            with subtests.test(writes_block=writes_block, mode=mode):
                hidden = torch.empty((4096, 7168), dtype=torch.bfloat16, device="meta")
                history = torch.empty(
                    (5, 4096, 7168), dtype=torch.bfloat16, device="meta"
                )
                partial = torch.empty_like(hidden)
                shard = torch.empty((512, 7168), dtype=torch.bfloat16, device="meta")
                normalized, output = torch.empty_like(hidden), torch.empty_like(hidden)
                weight = torch.empty((7168,), dtype=torch.bfloat16, device="meta")
                norm = SimpleNamespace(weight=weight, variance_epsilon=1e-6)
                moe = mock.Mock(spec=kimi_k3.KimiLinearMoE, return_value=output)
                moe.native_latent_moe = None
                comm = SimpleNamespace(
                    acquire_projection_output=mock.Mock(return_value=partial),
                    take_published=mock.Mock(return_value=None),
                    mix_for_moe=mock.Mock(return_value=(shard, normalized)),
                    reduce_for_attnres=mock.Mock(
                        side_effect=AssertionError("mixed twice")
                    ),
                )
                layer = SimpleNamespace(
                    is_block_write_layer=writes_block,
                    block_write_idx=4,
                    prev_valid_blocks=4,
                    self_attention_res_proj=object(),
                    self_attention_res_norm=norm,
                    input_layernorm=norm,
                    self_attn=mock.Mock(return_value=partial),
                    mapping=Mapping(rank=0, world_size=8, attn_tp_size=8),
                    mlp_res_proj=SimpleNamespace(weight=weight),
                    mlp_res_norm=norm,
                    post_attention_layernorm=norm,
                    is_moe_layer=True,
                    block_sparse_moe=moe,
                    k3_comm=comm,
                    comm_manager=SimpleNamespace(get_num_tokens=lambda _: (4096, 4096)),
                    _prepare_next_fallback_attnres_partial=mock.Mock(),
                    _next_fallback_attnres_partial_args=mock.Mock(return_value=None),
                )
                ctx = SimpleNamespace(forward_mode=mode)
                with mock.patch.object(
                    kimi_k3, "_apply_attn_res", return_value=hidden
                ) as pre_mix:
                    actual, actual_history = (
                        kimi_k3.KimiLinearDecoderLayer._forward_fused_attnres_graph(
                            layer, torch.empty(0), hidden, ctx, history, None, None
                        )
                    )
                assert (actual) is (output)
                assert (actual_history) is (history)
                assert (pre_mix.call_count) == (1)
                assert (comm.mix_for_moe.call_args.args[1]) is (
                    None if writes_block else hidden
                )
                assert (comm.mix_for_moe.call_args.kwargs["num_valid_blocks"]) == (
                    4 + int(writes_block)
                )
                assert (moe.call_count) == (1)
                assert (moe.call_args.args[0]) is (normalized)
                assert (moe.call_args.args[1]) is (shard)
                assert (moe.call_args.kwargs) == (
                    dict(
                        num_global_tokens=4096,
                        max_num_tokens_per_gpu=4096,
                        ctx=ctx,
                        prefix_is_sharded=True,
                        next_mix=None,
                        attention_gather=None,
                    )
                )
                # At 4096 rows the MoE projects its own rows while the rest gather.
                assert comm.mix_for_moe.call_args.kwargs["defer_gather"] is True

    def test_fused_model_graph_preserves_single_token_collective_path(self):
        weight = torch.empty(_HIDDEN, dtype=torch.bfloat16)
        norm = SimpleNamespace(weight=weight, variance_epsilon=_EPS)
        layer = SimpleNamespace(
            _dflash_attnres_capture_fallback=False,
            is_block_write_layer=False,
            block_write_idx=1,
            prev_valid_blocks=1,
            _mlp_wp=weight,
            _mlp_slot=3,
            self_attention_res_proj=SimpleNamespace(weight=weight.reshape(1, -1)),
            self_attention_res_norm=norm,
            input_layernorm=norm,
            mlp_res_proj=SimpleNamespace(weight=weight.reshape(1, -1)),
            mlp_res_norm=norm,
            post_attention_layernorm=norm,
            k3_comm=SimpleNamespace(
                fused_attnres_reduce_available=mock.Mock(return_value=False)
            ),
        )
        block_residual = torch.empty(2, 2, _HIDDEN, dtype=torch.bfloat16)

        with mock.patch.object(
            kimi_k3, "attn_res_fwd_available", return_value=True
        ) as available:
            assert not (
                kimi_k3.KimiLinearDecoderLayer._fused_attnres_graph_available(
                    layer,
                    torch.empty(1, _HIDDEN, dtype=torch.bfloat16),
                    block_residual[:, :1],
                )
            )
            available.assert_not_called()

            assert kimi_k3.KimiLinearDecoderLayer._fused_attnres_graph_available(
                layer,
                torch.empty(2, _HIDDEN, dtype=torch.bfloat16),
                block_residual,
            )
            assert (available.call_count) == (2)

    def test_fused_attention_reduce_preempts_decomposed_graph(self):
        weight = torch.empty(_HIDDEN, dtype=torch.bfloat16)
        norm = SimpleNamespace(weight=weight, variance_epsilon=_EPS)
        split_limit = kimi_k3.ATTNRES_SPLIT_MAX_TOKENS
        use_fused_reduce = mock.Mock(
            side_effect=lambda partial, *_args: partial.shape[0] <= split_limit
        )
        layer = SimpleNamespace(
            is_block_write_layer=False,
            block_write_idx=1,
            prev_valid_blocks=1,
            _dflash_attnres_capture_fallback=False,
            _mlp_wp=weight,
            _mlp_slot=3,
            self_attention_res_proj=SimpleNamespace(weight=weight.reshape(1, -1)),
            self_attention_res_norm=norm,
            input_layernorm=norm,
            mlp_res_proj=SimpleNamespace(weight=weight.reshape(1, -1)),
            mlp_res_norm=norm,
            post_attention_layernorm=norm,
            k3_comm=SimpleNamespace(fused_attnres_reduce_available=use_fused_reduce),
        )
        hidden_states = SimpleNamespace(shape=(split_limit, _HIDDEN), is_cuda=True)
        fallback_hidden_states = SimpleNamespace(
            shape=(split_limit + 1, _HIDDEN), is_cuda=True
        )
        scratch = (object(), object(), object())

        with (
            mock.patch.object(kimi_k3, "_sliced_scratch", return_value=scratch),
            mock.patch.object(
                kimi_k3,
                "attn_res_fwd_available",
                return_value=True,
            ) as available,
        ):
            assert not (
                kimi_k3.KimiLinearDecoderLayer._fused_attnres_graph_available(
                    layer,
                    hidden_states,
                    object(),
                )
            )
            assert kimi_k3.KimiLinearDecoderLayer._fused_attnres_graph_available(
                layer,
                fallback_hidden_states,
                object(),
            )

        assert (available.call_count) == (2)
        assert (use_fused_reduce.call_count) == (1)
        fused_args = use_fused_reduce.call_args_list[0].args
        assert (fused_args[0]) is (hidden_states)
        assert (fused_args[1]) is (hidden_states)
        assert (fused_args[2][0]) is (scratch)
        assert (fused_args[3]) is (weight)

    def test_fused_attention_reduce_runs_after_scratch_production(self, subtests):
        events = []

        class Fork:
            @contextmanager
            def scope(self, *, enable):
                self.assert_enabled = enable
                yield self
                # An enabled StreamFork joins before leaving the scope.
                events.append("scope_exit")

            @contextmanager
            def branch(self):
                yield

        h = SimpleNamespace(shape=(16, _HIDDEN), is_cuda=True)
        prefix = torch.zeros(16, _HIDDEN, dtype=torch.bfloat16)
        hidden = torch.ones_like(prefix)
        weight = mock.Mock()
        weight.reshape.return_value = weight
        fork = Fork()
        reduce = mock.Mock(
            side_effect=lambda *_args, **_kwargs: (
                events.append("reduce"),
                (prefix, hidden),
            )[1]
        )
        attention = mock.Mock(side_effect=lambda **_kwargs: events.append("attention"))
        attention.return_value = object()
        layer = SimpleNamespace(
            _premixed_input=None,
            _banked_input=None,
            _attnres_scores=None,
            moe_tail=None,
            _fused_attnres_graph_available=mock.Mock(return_value=False),
            _mix_into_attention=mock.Mock(return_value=(h, prefix)),
            _mix_partial_args=mock.Mock(return_value=None),
            prev_valid_blocks=1,
            is_block_write_layer=False,
            _mlp_slot=3,
            _mlp_split=False,
            _next_attn_mix=None,
            _hoist_next_mlp=False,
            _mlp_wp=object(),
            mlp_res_proj=SimpleNamespace(weight=weight),
            mlp_res_norm=SimpleNamespace(weight=object(), variance_epsilon=_EPS),
            post_attention_layernorm=SimpleNamespace(weight=object()),
            self_attn=attention,
            comm_manager=object(),
            k3_comm=SimpleNamespace(
                attn_ar_fusion_ok=False,
                acquire_projection_output=mock.Mock(return_value=None),
                fused_attnres_reduce_available=mock.Mock(return_value=True),
            ),
            attn_fork=fork,
            _reduce_attn_accumulate=reduce,
            is_moe_layer=False,
            mlp=mock.Mock(return_value=torch.zeros_like(prefix)),
        )
        _bind_dense_mlp(layer)

        # Exercise NVIDIA (0) and AMD (16) thresholds on either host. Scratch
        # consumers must follow scope exit even when the producer overlaps.
        for fork_threshold, is_capture, fork_enabled in (
            (0, False, False),
            (0, True, True),
            (16, False, False),
            (16, True, False),
        ):
            with subtests.test(fork_threshold=fork_threshold, is_capture=is_capture):
                events.clear()
                reduce.reset_mock()
                with (
                    mock.patch.object(
                        kimi_k3, "ATTNRES_STREAM_FORK_THRESHOLD", fork_threshold
                    ),
                    mock.patch.object(
                        kimi_k3, "get_is_capture_mode", return_value=is_capture
                    ),
                    mock.patch.object(
                        kimi_k3, "_sliced_scratch", return_value=object()
                    ),
                    mock.patch.object(
                        kimi_k3,
                        "attnres_partial",
                        side_effect=lambda *_args: events.append("partial"),
                    ),
                ):
                    kimi_k3.KimiLinearDecoderLayer.forward(
                        layer,
                        object(),
                        object(),
                        object(),
                        [object()],
                    )

                assert (fork.assert_enabled) == (fork_enabled)
                assert (events) == (["partial", "attention", "scope_exit", "reduce"])
                reduce.assert_called_once()

    def test_gated_projection_reduce_serves_only_the_iris_combine(self, subtests):
        """The fused o-projection stands in only where ``attn_reduce`` would
        take the Iris AttnRes combine, and returns that branch's pair."""
        import tokenspeed.runtime.models.kimi_k3_comm as kimi_k3_comm

        comm = kimi_k3_comm.K3AttnComm.__new__(kimi_k3_comm.K3AttnComm)
        x = torch.randn(4, 24, dtype=torch.bfloat16)
        gate = torch.randn_like(x)
        norm_weight = torch.ones(8)
        weight = torch.randn(_HIDDEN, 24, dtype=torch.bfloat16)
        prefix = torch.randn(4, _HIDDEN, dtype=torch.bfloat16)
        scratch = (object(), object(), object())
        out_weight = torch.randn(_HIDDEN, dtype=torch.bfloat16)
        combine = (scratch, object(), object(), out_weight, _EPS)
        mlp_wp = torch.randn(_HIDDEN, dtype=torch.bfloat16)
        hidden, residual = torch.randn_like(prefix), torch.randn_like(prefix)
        for case, setup, expected in (
            ("iris", {}, True),
            ("vendor", {"attn_ar_fusion_ok": True}, False),
            ("unprepared", {"iris_state": None}, False),
        ):
            with (
                subtests.test(case=case),
                mock.patch.dict(
                    kimi_k3_comm.global_server_args_dict,
                    {"comm_fusion_max_num_tokens": 2048},
                ),
            ):
                comm.cute_ar = setup.get("cute_ar")
                comm.attn_ar_fusion_ok = setup.get("attn_ar_fusion_ok", False)
                comm.iris_state = setup.get(
                    "iris_state",
                    SimpleNamespace(
                        attnres_supported=mock.Mock(return_value=True),
                        attnres_projection_supported=mock.Mock(
                            return_value=setup.get("projection_supported", True)
                        ),
                        attnres_projection_combine=mock.Mock(
                            return_value=(hidden, residual)
                        ),
                    ),
                )
                operands = (
                    setup.get("prefix", prefix),
                    setup.get("combine", combine),
                    mlp_wp,
                )
                assert (
                    comm.gated_projection_reduce_available(
                        x, gate, norm_weight, weight, *operands
                    )
                ) == (expected)
                if not expected:
                    continue
                result = comm.gated_projection_reduce(
                    x, gate, norm_weight, weight, 1e-6, *operands
                )
                assert (result[0]) is (residual)
                assert (result[1]) is (hidden)

    def test_kda_attention_reduces_inside_its_projection(self, subtests):
        """Off the stream fork and the producer-direct buffer, a KDA layer
        offers its attention the reduce; the separate reduce runs unless the
        attention took it."""

        class Fork:
            @contextmanager
            def scope(self, *, enable):
                yield self

            @contextmanager
            def branch(self):
                yield

        h = SimpleNamespace(shape=(8, _HIDDEN), is_cuda=True)
        prefix = torch.zeros(8, _HIDDEN, dtype=torch.bfloat16)
        fused = (torch.ones_like(prefix), torch.full_like(prefix, 2.0))
        separate = (torch.full_like(prefix, 3.0), torch.full_like(prefix, 4.0))
        weight = mock.Mock()
        weight.reshape.return_value = weight
        scratch = object()
        for kda, takes, capture, projection_out in (
            (True, True, False, None),
            (True, False, False, None),
            (True, True, True, None),
            (True, True, False, object()),
            (False, True, False, None),
        ):
            with subtests.test(
                kda=kda,
                takes=takes,
                capture=capture,
                producer_direct=projection_out is not None,
            ):

                def attention(**kwargs):
                    output_reduce = kwargs.get("output_reduce")
                    if output_reduce is not None and takes:
                        output_reduce.result = fused
                        return fused[1]
                    return object()

                self_attn = (
                    mock.Mock(spec=kimi_k3.KimiLinearKDA) if kda else mock.Mock()
                )
                self_attn.side_effect = attention
                self_attn.o_proj = object()
                layer = SimpleNamespace(
                    _premixed_input=None,
                    _banked_input=None,
                    _attnres_scores=None,
                    moe_tail=None,
                    _fused_attnres_graph_available=mock.Mock(return_value=False),
                    _mix_into_attention=mock.Mock(return_value=(h, prefix)),
                    _mix_partial_args=mock.Mock(return_value=None),
                    prev_valid_blocks=1,
                    is_block_write_layer=False,
                    _mlp_slot=3,
                    _mlp_split=False,
                    _next_attn_mix=None,
                    _hoist_next_mlp=False,
                    _mlp_wp=object(),
                    mlp_res_proj=SimpleNamespace(weight=weight),
                    mlp_res_norm=SimpleNamespace(
                        weight=object(), variance_epsilon=_EPS
                    ),
                    post_attention_layernorm=SimpleNamespace(weight=object()),
                    self_attn=self_attn,
                    comm_manager=object(),
                    k3_comm=SimpleNamespace(
                        attn_ar_fusion_ok=False,
                        acquire_projection_output=mock.Mock(
                            return_value=projection_out
                        ),
                        fused_attnres_reduce_available=mock.Mock(return_value=True),
                    ),
                    attn_fork=Fork(),
                    _reduce_attn_accumulate=mock.Mock(return_value=separate),
                    is_moe_layer=False,
                    mlp=mock.Mock(return_value=torch.zeros_like(prefix)),
                )
                _bind_dense_mlp(layer)
                with (
                    mock.patch.object(kimi_k3, "ATTNRES_STREAM_FORK_THRESHOLD", 0),
                    mock.patch.object(
                        kimi_k3, "get_is_capture_mode", return_value=capture
                    ),
                    mock.patch.object(kimi_k3, "_sliced_scratch", return_value=scratch),
                    mock.patch.object(kimi_k3, "attnres_partial"),
                ):
                    result, _ = kimi_k3.KimiLinearDecoderLayer.forward(
                        layer, object(), object(), object(), [object()]
                    )

                offered = kda and not capture and projection_out is None
                output_reduce = self_attn.call_args.kwargs.get("output_reduce")
                assert (output_reduce is not None) == (offered)
                expected = fused if offered and takes else separate
                assert (layer._reduce_attn_accumulate.call_count) == (
                    0 if expected is fused else 1
                )
                assert (layer.mlp.call_args.args[0]) is (expected[1])
                torch.testing.assert_close(result, expected[0])

    def test_fused_to_fallback_populates_next_split_partial(self, subtests):
        hidden_states = SimpleNamespace(shape=(4, _HIDDEN), is_cuda=True)
        block_residual = torch.zeros(3, 4, _HIDDEN, dtype=torch.bfloat16)
        attn_weight = torch.empty(_HIDDEN, dtype=torch.bfloat16)
        mlp_weight = torch.empty(_HIDDEN, dtype=torch.bfloat16)
        attn_scratch = (object(), object(), object())
        mlp_scratch = (object(), object(), object())

        def sliced_scratch(_, slot, num_tokens):
            assert (num_tokens) == (4)
            return attn_scratch if slot == 1 else mlp_scratch

        for next_fused in (False, True):
            for hoist_mlp in (False, True):
                with subtests.test(next_fused=next_fused, hoist_mlp=hoist_mlp):
                    next_layer = SimpleNamespace(
                        _attn_wp=attn_weight,
                        _attn_slot=1,
                        _mlp_wp=mlp_weight,
                        _mlp_slot=7,
                        self_attention_res_norm=SimpleNamespace(variance_epsilon=_EPS),
                        mlp_res_norm=SimpleNamespace(variance_epsilon=_EPS),
                        _fused_attnres_graph_available=mock.Mock(
                            return_value=next_fused
                        ),
                    )
                    layer = SimpleNamespace(
                        _next_attn_mix=(next_layer, 2),
                        _hoist_next_mlp=hoist_mlp,
                    )
                    layer._next_fallback_attnres_partial_args = MethodType(
                        kimi_k3.KimiLinearDecoderLayer._next_fallback_attnres_partial_args,
                        layer,
                    )
                    with (
                        mock.patch.object(
                            kimi_k3, "_sliced_scratch", side_effect=sliced_scratch
                        ) as get_scratch,
                        mock.patch.object(kimi_k3, "attnres_partial") as partial,
                        mock.patch.object(
                            kimi_k3, "attnres_partial_dual"
                        ) as partial_dual,
                    ):
                        kimi_k3.KimiLinearDecoderLayer._prepare_next_fallback_attnres_partial(
                            layer, hidden_states, block_residual
                        )

                    next_layer._fused_attnres_graph_available.assert_called_once_with(
                        hidden_states, block_residual
                    )
                    if next_fused:
                        get_scratch.assert_not_called()
                        partial.assert_not_called()
                        partial_dual.assert_not_called()
                    elif hoist_mlp:
                        assert (get_scratch.call_args_list) == (
                            [
                                mock.call(hidden_states, 1, 4),
                                mock.call(hidden_states, 7, 4),
                            ]
                        )
                        partial.assert_not_called()
                        partial_dual.assert_called_once()
                        args = partial_dual.call_args.args
                        torch.testing.assert_close(args[0], block_residual[:2])
                        assert (args[1]) is (mlp_weight)
                        assert (args[2]) is (attn_weight)
                        assert (args[3]) == (_EPS)
                        assert (args[4]) is (mlp_scratch)
                        assert (args[5]) is (attn_scratch)
                    else:
                        get_scratch.assert_called_once_with(hidden_states, 1, 4)
                        partial.assert_called_once()
                        partial_dual.assert_not_called()
                        args = partial.call_args.args
                        torch.testing.assert_close(args[0], block_residual[:2])
                        assert (args[1]) is (attn_weight)
                        assert (args[2]) == (_EPS)
                        assert (args[3]) is (attn_scratch)

    def test_attention_premix_carries_the_fast_mix_operands(self):
        hidden_states = SimpleNamespace(shape=(4, _HIDDEN), is_cuda=True)
        block_residual = object()
        scratch = (object(), object(), object())
        layer = SimpleNamespace(
            _attn_split=True,
            prev_valid_blocks=2,
            _attn_wp=object(),
            _attn_slot=1,
            input_layernorm=SimpleNamespace(weight=object()),
            self_attention_res_norm=SimpleNamespace(variance_epsilon=_EPS),
            _fused_attnres_graph_available=mock.Mock(return_value=False),
        )
        layer._fast_attention_mix = lambda hidden: (
            kimi_k3.KimiLinearDecoderLayer._fast_attention_mix(layer, hidden)
        )
        premix = kimi_k3.KimiLinearDecoderLayer._attention_premix

        with mock.patch.object(kimi_k3, "_sliced_scratch", return_value=scratch):
            assert (premix(layer, hidden_states, block_residual)) == (
                kimi_k3._AttentionPremix(
                    layer._attn_wp, layer.input_layernorm.weight, _EPS, scratch
                )
            )
            # Wherever we would not run the fast-path combine, nothing fuses it.
            wide = SimpleNamespace(shape=(33, _HIDDEN), is_cuda=True)
            assert premix(layer, wide, block_residual) is None
            layer._fused_attnres_graph_available.return_value = True
            assert premix(layer, hidden_states, block_residual) is None
            layer._fused_attnres_graph_available.return_value = False
            layer._attn_split = False
            assert premix(layer, hidden_states, block_residual) is None

    def test_premixed_attention_input_replaces_the_combine(self):
        prefix = torch.zeros(4, _HIDDEN, dtype=torch.bfloat16)
        premixed = torch.ones_like(prefix)
        layer = SimpleNamespace(
            _fast_attention_mix=lambda _hidden: True,
            is_block_write_layer=False,
            _attn_wp=object(),
            _attn_slot=1,
            input_layernorm=SimpleNamespace(weight=object()),
            self_attention_res_norm=SimpleNamespace(variance_epsilon=_EPS),
        )
        mix = kimi_k3.KimiLinearDecoderLayer._mix_into_attention

        with (
            mock.patch.object(kimi_k3, "attnres_combine") as combine,
            mock.patch.object(kimi_k3, "_sliced_scratch", return_value=object()),
        ):
            h, prefix_sum = mix(layer, prefix, object(), premixed)
            assert (h) is (premixed)
            assert (prefix_sum) is (prefix)
            combine.assert_not_called()
            h, _ = mix(layer, prefix, object())
            combine.assert_called_once()
            assert (h) is (combine.return_value)

    def test_fast_mix_combine_launches_the_hoisted_partials(self):
        prefix = torch.zeros(4, _HIDDEN, dtype=torch.bfloat16)
        scratch = (object(), object(), object())
        partials = tuple(object() for _ in range(6))
        layer = SimpleNamespace(
            _fast_attention_mix=lambda _hidden: True,
            is_block_write_layer=False,
            _attn_wp=object(),
            _attn_slot=1,
            input_layernorm=SimpleNamespace(weight=object()),
            self_attention_res_norm=SimpleNamespace(variance_epsilon=_EPS),
        )
        mix = kimi_k3.KimiLinearDecoderLayer._mix_into_attention

        with (
            mock.patch.object(kimi_k3, "attnres_combine") as combine,
            mock.patch.object(kimi_k3, "attnres_combine_partial_dual") as fused,
            mock.patch.object(kimi_k3, "_sliced_scratch", return_value=scratch),
        ):
            h, prefix_sum = mix(layer, prefix, object(), None, partials)

        combine.assert_not_called()
        assert (h) is (fused.return_value)
        assert (prefix_sum) is (prefix)
        args = fused.call_args.args
        assert (len(args)) == (12)
        assert (args[0]) is (prefix)
        assert (args[1]) is (layer._attn_wp)
        assert (args[2]) is (layer.input_layernorm.weight)
        assert (args[3]) == (_EPS)
        assert (args[4]) is (scratch)
        assert (args[5].shape) == (prefix.shape)
        assert all(a is b for a, b in zip(args[6:], partials))

    def test_mix_partial_args_only_where_the_partials_follow_the_combine(
        self, subtests
    ):
        """The combine takes the hoisted partials only where ``forward``
        would launch them on the main stream right after it."""
        hidden_states = SimpleNamespace(shape=(8, _HIDDEN), is_cuda=True)
        block_residual = object()
        partials = tuple(object() for _ in range(6))
        for case, setup, capture, fork_threshold, expected in (
            ("hoisted", {}, False, 0, True),
            ("graph below the fork threshold", {}, True, 16, True),
            ("forked to the aux stream", {}, True, 0, False),
            ("premixed", {"premixed": object()}, False, 0, False),
            ("block write", {"is_block_write_layer": True}, False, 0, False),
            ("not hoisted", {"_hoist_next_mlp": False}, False, 0, False),
            ("no fast mix", {"fast_mix": False}, False, 0, False),
            ("next layer mixes alone", {"fallback": None}, False, 0, False),
            ("projection produces them", {"projection": True}, False, 0, False),
        ):
            with subtests.test(case=case):
                layer = SimpleNamespace(
                    is_block_write_layer=setup.get("is_block_write_layer", False),
                    _hoist_next_mlp=setup.get("_hoist_next_mlp", True),
                    _fast_attention_mix=mock.Mock(
                        return_value=setup.get("fast_mix", True)
                    ),
                    _next_fallback_attnres_partial_args=mock.Mock(
                        return_value=setup.get("fallback", partials)
                    ),
                    self_attn=SimpleNamespace(
                        can_fuse_attnres_partials=mock.Mock(
                            return_value=setup.get("projection", False)
                        )
                    ),
                )
                with (
                    mock.patch.object(
                        kimi_k3, "ATTNRES_STREAM_FORK_THRESHOLD", fork_threshold
                    ),
                    mock.patch.object(
                        kimi_k3, "get_is_capture_mode", return_value=capture
                    ),
                ):
                    result = kimi_k3.KimiLinearDecoderLayer._mix_partial_args(
                        layer, hidden_states, block_residual, setup.get("premixed")
                    )
                assert (result) is (partials if expected else None)

    def test_combined_launch_scores_the_layer_after_next(self, subtests):
        """The combined launch passes on the scores the previous launch stored
        for it, and stores the layer after next's for the next launch, only
        at sizes whose launches take scores."""
        hidden_states = torch.zeros(8, _HIDDEN, dtype=torch.bfloat16)
        handed = object()
        for case, available, following in (
            ("both ways", True, True),
            ("last launch of a block", True, False),
            ("unscored size", False, True),
        ):
            with subtests.test(case=case):
                next_layer = SimpleNamespace(_attnres_scores=None)
                after_next = SimpleNamespace(
                    layer_id=7, _mlp_wp=object(), _attn_wp=object()
                )
                layer = SimpleNamespace(
                    _next_attn_mix=(next_layer, 4),
                    _attnres_score_next=after_next if following else None,
                )
                with (
                    mock.patch.object(kimi_k3, "_ATTNRES_SCORES", None),
                    mock.patch.object(
                        kimi_k3,
                        "attnres_column_partials_available",
                        return_value=available,
                    ) as serves,
                ):
                    args = kimi_k3.KimiLinearDecoderLayer._attnres_score_args(
                        layer, hidden_states, handed
                    )
                    slot = kimi_k3._attnres_scores(hidden_states, 1)
                serves.assert_called_once_with(8, 4)
                if not available:
                    assert (args) == (())
                    assert next_layer._attnres_scores is None
                    continue
                scores, next_scores = args
                assert (scores) is (handed)
                if not following:
                    assert next_scores is None
                    assert next_layer._attnres_scores is None
                    continue
                weight_a, weight_b, out = next_scores
                assert (weight_a) is (after_next._mlp_wp)
                assert (weight_b) is (after_next._attn_wp)
                assert (out.shape) == ((3, 4, 8))
                assert (out.dtype) == (torch.float32)
                # The layer after next's parity picks the slot.
                assert (out.data_ptr()) == (slot.data_ptr())
                assert (next_layer._attnres_scores) is (out)

    def test_forward_drops_handed_scores_on_every_path(self):
        """Scores handed to a layer never outlive its forward, whichever path
        it takes."""
        layer = SimpleNamespace(
            _premixed_input=None,
            _banked_input=None,
            _attnres_scores=object(),
            moe_tail=None,
            _fused_attnres_graph_available=mock.Mock(return_value=True),
            _forward_fused_attnres_graph=mock.Mock(return_value=("out", "blocks")),
        )
        result = kimi_k3.KimiLinearDecoderLayer.forward(
            layer, object(), object(), object(), object()
        )
        assert (result) == (("out", "blocks"))
        assert layer._attnres_scores is None

    def test_decode_entries_keep_their_bits_with_handed_scores(self):
        """The decode AttnRes entries of a 93-layer stack with 12-layer
        blocks (1 to 8 snapshots), as the fast path runs them: with the
        combined launches handing each other snapshot scores, every layer's
        mixed input and every hoisted partial keep their bits."""
        from tokenspeed_kernel.platform import current_platform

        if not (torch.cuda.is_available() and current_platform().is_cdna5):
            pytest.skip("the snapshot-score handoff runs on CDNA5")
        layers_count, block, tokens, hidden = 93, 12, 8, 7168
        generator = torch.Generator(device="cuda").manual_seed(0)

        def randn(*shape, scale=1.0):
            values = torch.randn(*shape, device="cuda", generator=generator)
            return (values * scale).to(torch.bfloat16)

        layer_methods = (
            "_fast_attention_mix",
            "_mix_partial_args",
            "_next_fallback_attnres_partial_args",
            "_prepare_next_fallback_attnres_partial",
            "_attnres_score_args",
            "_mix_into_attention",
        )
        layers = []
        for i in range(layers_count):
            layer = SimpleNamespace(
                layer_id=i,
                is_block_write_layer=i % block == 0,
                block_write_idx=i // block,
                prev_valid_blocks=-(-i // block),
                _attn_wp=randn(hidden, scale=0.05),
                _mlp_wp=randn(hidden, scale=0.05),
                input_layernorm=SimpleNamespace(weight=1 + randn(hidden, scale=0.1)),
                self_attention_res_norm=SimpleNamespace(variance_epsilon=_EPS),
                mlp_res_norm=SimpleNamespace(variance_epsilon=_EPS),
                _attn_slot=kimi_k3._attnres_attn_slot(i),
                _mlp_slot=kimi_k3._attnres_mlp_slot(i),
                _attn_split=False,
                _mlp_split=False,
                _next_attn_mix=None,
                _hoist_next_mlp=False,
                _attnres_scores=None,
                _attnres_score_next=None,
                self_attn=SimpleNamespace(
                    can_fuse_attnres_partials=lambda *_args: False
                ),
            )
            # Block-write layers take the fused graph on the decode path.
            layer._fused_attnres_graph_available = (
                lambda *_args, writes=layer.is_block_write_layer: writes
            )
            for name in layer_methods:
                method = getattr(kimi_k3.KimiLinearDecoderLayer, name)
                setattr(layer, name, MethodType(method, layer))
            layers.append(layer)
        for cur, nxt in zip(layers, layers[1:]):
            if nxt.prev_valid_blocks > 0:
                cur._next_attn_mix = (nxt, nxt.prev_valid_blocks)
                nxt._attn_split = True
                cur._hoist_next_mlp = not nxt.is_block_write_layer
                nxt._mlp_split = cur._hoist_next_mlp
        kimi_k3._pair_attnres_scores(layers, 0, layers_count)
        prefixes = [randn(tokens, hidden) for _ in range(layers_count)]
        snapshots = -(-layers_count // block)

        def run_entries():
            blocks = torch.zeros(
                snapshots, tokens, hidden, device="cuda", dtype=torch.bfloat16
            )
            # Slots a layer has not written yet must match across runs too.
            for slot in range(4):
                for t in kimi_k3._attnres_scratch(prefixes[0], slot):
                    t.zero_()
            recorded = []
            for layer, prefix in zip(layers, prefixes, strict=True):
                scores, layer._attnres_scores = layer._attnres_scores, None
                if layer.is_block_write_layer:
                    blocks[layer.block_write_idx] = prefix
                    layer._prepare_next_fallback_attnres_partial(prefix, blocks)
                    mixed = None
                else:
                    partials = layer._mix_partial_args(prefix, blocks, None)
                    if partials is not None:
                        partials += layer._attnres_score_args(prefix, scores)
                    mixed, _ = layer._mix_into_attention(prefix, blocks, None, partials)
                    mixed = mixed.clone()
                slots = [
                    t.clone()
                    for slot in range(4)
                    for t in kimi_k3._sliced_scratch(prefix, slot, tokens)
                ]
                recorded.append((mixed, slots))
            return recorded

        with mock.patch.object(
            kimi_k3, "attnres_column_partials_available", return_value=False
        ):
            plain = run_entries()
        handed = run_entries()
        assert any(layer._attnres_score_next is not None for layer in layers)
        for index, ((plain_mix, plain_slots), (mix, slots)) in enumerate(
            zip(plain, handed, strict=True)
        ):
            assert (mix is None) == (plain_mix is None)
            if mix is not None:
                assert torch.equal(mix, plain_mix), index
            for got, want in zip(slots, plain_slots, strict=True):
                assert torch.equal(got, want), index

    def test_backbone_pairs_score_handoffs_inside_blocks(self):
        layers = [
            SimpleNamespace(
                layer_id=i,
                is_block_write_layer=i % 12 == 0,
                _hoist_next_mlp=(i + 1) % 12 != 0 and i + 1 < 30,
                _attnres_score_next=None,
            )
            for i in range(30)
        ]
        kimi_k3._pair_attnres_scores(layers, 0, 30)
        paired = {
            layer.layer_id: layer._attnres_score_next.layer_id
            for layer in layers
            if layer._attnres_score_next is not None
        }
        assert (paired) == ({i: i + 2 for i in range(28) if i % 12 not in (0, 10, 11)})

    def test_combined_partials_skip_their_own_launch(self, subtests):
        class Fork:
            @contextmanager
            def scope(self, *, enable):
                assert not enable
                yield self

            @contextmanager
            def branch(self):
                yield

        h = SimpleNamespace(shape=(8, _HIDDEN), is_cuda=True)
        prefix = torch.zeros(8, _HIDDEN, dtype=torch.bfloat16)
        weight = mock.Mock()
        weight.reshape.return_value = weight
        next_layer = SimpleNamespace(
            _attn_wp=object(),
            _attn_slot=1,
            _mlp_wp=object(),
            _mlp_slot=2,
            _fused_attnres_graph_available=mock.Mock(return_value=False),
        )
        for combined in (False, True):
            with subtests.test(combined=combined):
                partials = tuple(object() for _ in range(6)) if combined else None
                layer = SimpleNamespace(
                    _premixed_input=None,
                    _banked_input=None,
                    _attnres_scores=None,
                    _attnres_score_args=mock.Mock(return_value=()),
                    moe_tail=None,
                    _fused_attnres_graph_available=mock.Mock(return_value=False),
                    _mix_partial_args=mock.Mock(return_value=partials),
                    _mix_into_attention=mock.Mock(return_value=(h, prefix)),
                    prev_valid_blocks=1,
                    is_block_write_layer=False,
                    _mlp_slot=0,
                    _mlp_split=True,
                    _next_attn_mix=(next_layer, 1),
                    _hoist_next_mlp=True,
                    _mlp_wp=object(),
                    mlp_res_proj=SimpleNamespace(weight=weight),
                    mlp_res_norm=SimpleNamespace(
                        weight=object(), variance_epsilon=_EPS
                    ),
                    post_attention_layernorm=SimpleNamespace(weight=object()),
                    self_attn=mock.Mock(
                        return_value=object(),
                        can_fuse_attnres_partials=mock.Mock(return_value=False),
                    ),
                    comm_manager=object(),
                    k3_comm=SimpleNamespace(
                        attn_ar_fusion_ok=False,
                        acquire_projection_output=mock.Mock(return_value=None),
                        fused_attnres_reduce_available=mock.Mock(return_value=True),
                    ),
                    attn_fork=Fork(),
                    _reduce_attn_accumulate=mock.Mock(
                        return_value=(prefix, torch.ones_like(prefix))
                    ),
                    is_moe_layer=False,
                    mlp=mock.Mock(return_value=torch.zeros_like(prefix)),
                )
                _bind_dense_mlp(layer)
                hidden_states, block_residual = object(), torch.zeros(1, 8, _HIDDEN)
                with (
                    mock.patch.object(
                        kimi_k3, "get_is_capture_mode", return_value=False
                    ),
                    mock.patch.object(
                        kimi_k3, "_sliced_scratch", return_value=object()
                    ),
                    mock.patch.object(kimi_k3, "attnres_partial") as partial,
                    mock.patch.object(kimi_k3, "attnres_partial_dual") as dual,
                ):
                    kimi_k3.KimiLinearDecoderLayer.forward(
                        layer, object(), hidden_states, object(), block_residual
                    )

                layer._mix_partial_args.assert_called_once_with(
                    hidden_states, block_residual, None
                )
                if combined:
                    layer._attnres_score_args.assert_called_once_with(
                        hidden_states, None
                    )
                else:
                    layer._attnres_score_args.assert_not_called()
                layer._mix_into_attention.assert_called_once_with(
                    hidden_states, block_residual, None, partials
                )
                partial.assert_not_called()
                assert (dual.call_count) == (0 if combined else 1)
                assert layer.self_attn.call_args.kwargs["attnres_partial_args"] is None
                if combined:
                    layer.self_attn.can_fuse_attnres_partials.assert_not_called()

    def test_moe_layer_hands_the_next_attention_mix_to_its_tail(self, subtests):
        class Fork:
            @contextmanager
            def scope(self, *, enable):
                yield self

            @contextmanager
            def branch(self):
                yield

        positions, hidden_states, ctx = object(), object(), object()
        block_residual = [object()]
        h = SimpleNamespace(shape=(16, _HIDDEN), is_cuda=True)
        prefix = torch.zeros(16, _HIDDEN, dtype=torch.bfloat16)
        hidden = torch.ones_like(prefix)
        output = torch.full_like(prefix, 2)
        mixed = torch.full_like(prefix, 3)
        weight = mock.Mock()
        weight.reshape.return_value = weight

        def moe(*_args, attention_mix=None, **_kwargs):
            if attention_mix is not None:
                attention_mix.out = mixed
            return output

        for tail_mixes, next_fused in ((True, False), (False, False), (False, True)):
            with subtests.test(tail_mixes=tail_mixes, next_fused=next_fused):
                premix = (
                    kimi_k3._AttentionPremix(object(), object(), _EPS, (object(),) * 3)
                    if tail_mixes
                    else None
                )
                next_layer = SimpleNamespace(
                    _attn_wp=object(),
                    _attn_slot=1,
                    _premixed_input=None,
                    _attention_premix=mock.Mock(return_value=premix),
                    _fused_attnres_graph_available=mock.Mock(return_value=next_fused),
                )
                premixed = object()
                layer = SimpleNamespace(
                    _premixed_input=premixed,
                    _banked_input=None,
                    _attnres_scores=None,
                    moe_tail=None,
                    _fused_attnres_graph_available=mock.Mock(return_value=False),
                    _mix_into_attention=mock.Mock(return_value=(h, prefix)),
                    _mix_partial_args=mock.Mock(return_value=None),
                    prev_valid_blocks=1,
                    is_block_write_layer=False,
                    _mlp_slot=3,
                    _mlp_split=False,
                    _next_attn_mix=(next_layer, 1),
                    _hoist_next_mlp=False,
                    _mlp_wp=object(),
                    mlp_res_proj=SimpleNamespace(weight=weight),
                    mlp_res_norm=SimpleNamespace(
                        weight=object(), variance_epsilon=_EPS
                    ),
                    post_attention_layernorm=SimpleNamespace(weight=object()),
                    self_attn=mock.Mock(return_value=object()),
                    comm_manager=SimpleNamespace(
                        get_num_tokens=mock.Mock(return_value=(16, 16))
                    ),
                    k3_comm=SimpleNamespace(
                        attn_ar_fusion_ok=False,
                        acquire_projection_output=mock.Mock(return_value=None),
                        fused_attnres_reduce_available=mock.Mock(return_value=True),
                    ),
                    attn_fork=Fork(),
                    _reduce_attn_accumulate=mock.Mock(return_value=(prefix, hidden)),
                    is_moe_layer=True,
                    block_sparse_moe=mock.Mock(side_effect=moe),
                )
                with (
                    mock.patch.object(
                        kimi_k3, "get_is_capture_mode", return_value=False
                    ),
                    mock.patch.object(
                        kimi_k3, "_sliced_scratch", return_value=object()
                    ),
                    mock.patch.object(kimi_k3, "attnres_partial") as launch_partial,
                ):
                    result, residual = kimi_k3.KimiLinearDecoderLayer.forward(
                        layer, positions, hidden_states, ctx, block_residual
                    )

                assert (result) is (output)
                assert (residual) is (block_residual)
                # Our own premixed input is consumed once.
                layer._mix_into_attention.assert_called_once_with(
                    hidden_states, block_residual, premixed, None
                )
                assert layer._premixed_input is None
                next_layer._fused_attnres_graph_available.assert_called_once_with(
                    hidden_states, block_residual
                )
                # A next layer that mixes from the blocks gets no partial or premix.
                assert ([call.args[1] for call in launch_partial.call_args_list]) == (
                    [layer._mlp_wp]
                    if next_fused
                    else [next_layer._attn_wp, layer._mlp_wp]
                )
                if next_fused:
                    next_layer._attention_premix.assert_not_called()
                else:
                    next_layer._attention_premix.assert_called_once_with(
                        prefix, block_residual
                    )
                moe_kwargs = layer.block_sparse_moe.call_args.kwargs
                if tail_mixes:
                    assert (moe_kwargs["attention_mix"]) is (premix)
                    assert (next_layer._premixed_input) is (mixed)
                else:
                    assert "attention_mix" not in moe_kwargs
                    assert next_layer._premixed_input is None

    def test_cuda_kernel_matches_torch_fallback(self):
        # Only runs where the Blackwell attn_res build is present (e.g. B300 CI).
        try:
            from tokenspeed_kernel.ops.residual.cuda import _HAS_CUDA_KERNEL
        except ImportError:
            _HAS_CUDA_KERNEL = False
        if not (_HAS_CUDA_KERNEL and torch.cuda.is_available()):
            pytest.skip("Blackwell attn_res kernel not available")
        from tokenspeed_kernel.ops.residual import attn_res_fwd

        torch.manual_seed(0)
        T, H, K = 128, 7168, 8  # kernel-eligible shape (H in supported set)
        dev = "cuda"
        prefix = torch.randn(T, H, dtype=torch.bfloat16, device=dev)
        blocks = torch.randn(K, T, H, dtype=torch.bfloat16, device=dev)
        res_w = torch.randn(H, dtype=torch.bfloat16, device=dev)
        rms_w = torch.rand(H, dtype=torch.bfloat16, device=dev) + 0.5
        got = attn_res_fwd(prefix, blocks, res_w, rms_w, _EPS)  # cuda path
        ref = torch_attn_res_fwd(
            layer_residual=prefix,
            block_residual=blocks,
            res_weight=res_w,
            rms_weight=rms_w,
            eps=_EPS,
        )
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

    def test_cuda_kernel_writes_the_snapshot_after_its_delta(self):
        # Where no junction serves, a block-write layer's own mix stores its snapshot.
        try:
            from tokenspeed_kernel.ops.residual.cuda import _HAS_CUDA_KERNEL
        except ImportError:
            _HAS_CUDA_KERNEL = False
        if not (_HAS_CUDA_KERNEL and torch.cuda.is_available()):
            pytest.skip("Blackwell attn_res kernel not available")
        from tokenspeed_kernel.ops.residual import attn_res_fwd

        H, valid = 7168, 3
        gen = torch.Generator(device="cuda").manual_seed(0)
        res_w, rms_w, out_w = (
            (torch.randn(H, generator=gen, device="cuda") * s + o).bfloat16()
            for s, o in ((0.05, 0.0), (0.1, 1.0), (0.1, 1.0))
        )
        # The token kernel's and online v2's row counts.
        for T in (128, 2048):
            prefix, delta = (
                torch.randn(T, H, generator=gen, device="cuda").bfloat16()
                for _ in range(2)
            )
            storage = torch.randn(
                valid + 2, T, H, generator=gen, device="cuda"
            ).bfloat16()
            assert residual_ops.attn_res_fwd_available(
                prefix,
                storage,
                res_w,
                rms_w,
                _EPS,
                out_norm_weight=out_w,
                delta=delta,
                num_valid_blocks=valid,
                block_write_idx=valid,
            )
            expected_prefix, expected_storage = prefix.clone(), storage.clone()
            expected = attn_res_fwd(
                expected_prefix,
                expected_storage[:valid],
                res_w,
                rms_w,
                _EPS,
                out_norm_weight=out_w,
                delta=delta,
            )
            expected_storage[valid] = expected_prefix
            got = attn_res_fwd(
                prefix,
                storage,
                res_w,
                rms_w,
                _EPS,
                out_norm_weight=out_w,
                delta=delta,
                num_valid_blocks=valid,
                block_write_idx=valid,
            )
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
            torch.testing.assert_close(prefix, expected_prefix, rtol=0, atol=0)
            torch.testing.assert_close(storage, expected_storage, rtol=0, atol=0)

    def test_cuda_kernel_single_token_dispatches_match_torch(self):
        """T=1 specialized dispatches.

        N in {1, 2, 4, 8, 12} at H=7168 routes to the single-CTA / split-K
        single-token kernels when no fused out-norm is requested, and to the
        online kernel (which fuses the norm) otherwise. N counts the layer
        residual, so K = N - 1 blocks. Cover both, plus N=13 (> N_MAX) which
        must stay on the torch fallback.
        """
        try:
            from tokenspeed_kernel.ops.residual.cuda import _HAS_CUDA_KERNEL
        except ImportError:
            _HAS_CUDA_KERNEL = False
        if not (_HAS_CUDA_KERNEL and torch.cuda.is_available()):
            pytest.skip("Blackwell attn_res kernel not available")
        from tokenspeed_kernel.ops.residual import attn_res_fwd

        torch.manual_seed(0)
        T, H = 1, 7168
        dev = "cuda"
        for K in (1, 3, 7, 11, 12):
            prefix = torch.randn(T, H, dtype=torch.bfloat16, device=dev)
            blocks = torch.randn(K, T, H, dtype=torch.bfloat16, device=dev)
            res_w = torch.randn(H, dtype=torch.bfloat16, device=dev)
            rms_w = torch.rand(H, dtype=torch.bfloat16, device=dev) + 0.5
            got = attn_res_fwd(prefix, blocks, res_w, rms_w, _EPS)
            ref = torch_attn_res_fwd(
                layer_residual=prefix,
                block_residual=blocks,
                res_weight=res_w,
                rms_weight=rms_w,
                eps=_EPS,
            )
            torch.testing.assert_close(
                got, ref, atol=2e-2, rtol=2e-2, msg=f"N={K} no-norm"
            )
            out_norm_w = torch.rand(H, dtype=torch.bfloat16, device=dev) + 0.5
            got_n = attn_res_fwd(
                prefix, blocks, res_w, rms_w, _EPS, out_norm_weight=out_norm_w
            )
            ref_n = _manual_rmsnorm(ref, out_norm_w, _EPS)
            torch.testing.assert_close(
                got_n, ref_n, atol=2e-2, rtol=2e-2, msg=f"N={K} out-norm"
            )


def _manual_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float):
    xf = x.float()
    rs = (xf.square().mean(-1, keepdim=True) + eps).rsqrt()
    return (xf * rs * weight.float()).to(x.dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("bucket", [256, 640])
def test_padded_prefill_replay_keeps_every_attnres_row(bucket):
    """A padded prefill-graph replay hands the model's AttnRes mixes its live
    row count. Padded rows enter zero (the graph zeroes their embeddings and
    each break's tail) and stay zero, so every row of every mix, padded rows
    included, keeps the bits the unpadded eager mixes store."""
    from tokenspeed.runtime.execution.breakable_cuda_graph import (
        BreakableCapture,
        break_here,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    hidden = 7168
    generator = torch.Generator(device="cuda").manual_seed(bucket)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=generator) * scale).to(
            torch.bfloat16
        )

    def weights():
        # Signed output weights: a zero mix stores -0.0 under a negative one.
        return (
            SimpleNamespace(weight=randn(1, hidden, scale=0.05)),
            SimpleNamespace(weight=1 + randn(hidden, scale=0.1), variance_epsilon=_EPS),
            SimpleNamespace(weight=randn(hidden), variance_epsilon=_EPS),
        )

    attention_weights, mlp_weights, register_weights = weights(), weights(), weights()
    prefix = torch.empty(bucket, hidden, device="cuda", dtype=torch.bfloat16)
    blocks = torch.empty(8, bucket, hidden, device="cuda", dtype=torch.bfloat16)
    attention_rows = torch.empty_like(prefix)
    attention_out = torch.empty_like(prefix)

    def layer(attention):
        # A block-write layer's attention mix (staged past 256 rows), the
        # following mlp mix with the attention output as delta, and a mix of
        # two snapshots (register tile).
        mixed = kimi_k3._apply_attn_res(
            prefix,
            blocks,
            *attention_weights[:2],
            4,
            attention_weights[2],
            block_write_idx=4,
        )
        delta = attention()
        after = kimi_k3._apply_attn_res(
            prefix, blocks, *mlp_weights[:2], 5, mlp_weights[2], delta=delta
        )
        two = kimi_k3._apply_attn_res(
            prefix, blocks, *register_weights[:2], 2, register_weights[2]
        )
        return mixed, after, two

    def fill(live):
        prefix.copy_(randn(bucket, hidden))
        prefix[live:] = 0
        blocks.copy_(randn(8, bucket, hidden))
        blocks[:4, live:] = 0
        attention_rows.copy_(randn(bucket, hidden))
        # The replay scrubs the break's tail; the eager mixes get it scrubbed.
        attention_rows[live:] = 1e4

    def bits(tensors):
        return [t.view(torch.int16).clone() for t in tensors]

    fill(bucket)
    layer(lambda: attention_rows)
    cap = BreakableCapture(
        live_rows=True,
        memory_saver_adapter=TorchMemorySaverAdapter.create(False, device="cuda"),
    )
    with cap:
        captured = layer(lambda: break_here(torch.clone, attention_out, attention_rows))
    for live in (bucket, bucket - 1, bucket // 2 + 3, 1, None):
        rows = bucket if live is None else live
        fill(rows)
        state = (prefix.clone(), blocks.clone(), attention_rows.clone())
        scrubbed = attention_rows.clone()
        scrubbed[rows:] = 0
        expected = bits((*layer(lambda: scrubbed), prefix, blocks))
        prefix.copy_(state[0])
        blocks.copy_(state[1])
        attention_rows.copy_(state[2])
        cap.replay(valid_rows=live)
        assert int(cap.live_rows) == (rows if live is not None else (1 << 31) - 1)
        actual = bits((*captured, prefix, blocks))
        for name, got, want in zip(
            ("attention mix", "mlp mix", "two-snapshot mix", "prefix", "blocks"),
            actual,
            expected,
            strict=True,
        ):
            assert torch.equal(got, want), (name, live)
        assert not any(t[rows:].any() for t in captured)


class TestAttnResOutNormTests:
    def test_output_eps_is_ignored_without_output_norm(self):
        prefix_sum, block_residual, proj, norm = _make_inputs(11, seed=4)
        kwargs = {
            "layer_residual": prefix_sum,
            "block_residual": block_residual,
            "res_weight": proj.weight.reshape(-1).to(torch.bfloat16),
            "rms_weight": norm.weight.to(torch.bfloat16),
            "eps": _EPS,
        }
        expected = attn_res_fwd(**kwargs)
        actual = attn_res_fwd(**kwargs, out_norm_eps=2 * _EPS)
        torch.testing.assert_close(actual, expected)

    def test_public_fallback_supports_distinct_output_eps(self):
        prefix_sum, block_residual, proj, norm = _make_inputs(11, seed=5)
        out_norm = RMSNorm(_HIDDEN, eps=_EPS)
        out_norm.weight.data.uniform_(0.5, 1.5)
        output_eps = 2 * _EPS
        fused = attn_res_fwd(
            layer_residual=prefix_sum,
            block_residual=block_residual,
            res_weight=proj.weight.reshape(-1).to(torch.bfloat16),
            rms_weight=norm.weight.to(torch.bfloat16),
            eps=_EPS,
            out_norm_weight=out_norm.weight.to(torch.bfloat16),
            out_norm_eps=output_eps,
        )
        mixed = attn_res_fwd(
            layer_residual=prefix_sum,
            block_residual=block_residual,
            res_weight=proj.weight.reshape(-1).to(torch.bfloat16),
            rms_weight=norm.weight.to(torch.bfloat16),
            eps=_EPS,
        )
        ref = _manual_rmsnorm(mixed, out_norm.weight, output_eps)
        torch.testing.assert_close(fused, ref, atol=2e-2, rtol=2e-2)

    def test_model_helper_out_norm_wiring(self):
        if not torch.cuda.is_available():
            pytest.skip("RMSNorm.forward requires CUDA")
        prefix_sum, block_residual, proj, norm = _make_inputs(6, seed=6)
        prefix_sum = prefix_sum.cuda()
        block_residual = block_residual.cuda()
        proj = proj.to(torch.bfloat16).cuda()
        norm = norm.cuda()
        out_norm = RMSNorm(_HIDDEN, eps=_EPS).to(torch.bfloat16).cuda()
        out_norm.weight.data.uniform_(0.5, 1.5)
        got = kimi_k3._apply_attn_res(
            prefix_sum, block_residual, proj, norm, 2, out_norm=out_norm
        )
        mixed = kimi_k3._apply_attn_res(prefix_sum, block_residual, proj, norm, 2)
        torch.testing.assert_close(
            got, _manual_rmsnorm(mixed, out_norm.weight, _EPS), atol=2e-2, rtol=2e-2
        )
        # Zero valid blocks: the helper must still apply the out-norm.
        got0 = kimi_k3._apply_attn_res(
            prefix_sum, block_residual, proj, norm, 0, out_norm=out_norm
        )
        torch.testing.assert_close(
            got0,
            _manual_rmsnorm(prefix_sum, out_norm.weight, _EPS),
            atol=2e-2,
            rtol=2e-2,
        )

    def test_cuda_kernel_out_norm_matches_torch(self):
        try:
            from tokenspeed_kernel.ops.residual.cuda import _HAS_CUDA_KERNEL
        except ImportError:
            _HAS_CUDA_KERNEL = False
        if not (_HAS_CUDA_KERNEL and torch.cuda.is_available()):
            pytest.skip("Blackwell attn_res kernel not available")
        from tokenspeed_kernel.ops.residual import attn_res_fwd

        torch.manual_seed(1)
        T, H, K = 64, 7168, 8
        dev = "cuda"
        prefix = torch.randn(T, H, dtype=torch.bfloat16, device=dev)
        blocks = torch.randn(K, T, H, dtype=torch.bfloat16, device=dev)
        res_w = torch.randn(H, dtype=torch.bfloat16, device=dev)
        rms_w = torch.rand(H, dtype=torch.bfloat16, device=dev) + 0.5
        out_w = torch.rand(H, dtype=torch.bfloat16, device=dev) + 0.5
        got = attn_res_fwd(prefix, blocks, res_w, rms_w, _EPS, out_norm_weight=out_w)
        ref = torch_attn_res_fwd(
            layer_residual=prefix,
            block_residual=blocks,
            res_weight=res_w,
            rms_weight=rms_w,
            eps=_EPS,
            out_norm_weight=out_w,
        )
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)


class TestRouterGateTests:
    def test_router_dispatch_matches_fp32_gemm(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA required")
        gate = kimi_k3.KimiLinearMoEGate(hidden_size=7168, num_experts=896).cuda()
        torch.manual_seed(0)
        gate.weight.data.copy_(torch.randn(896, 7168, dtype=torch.bfloat16).cuda())
        x = torch.randn(3, 7168, dtype=torch.bfloat16, device="cuda")
        got = gate(x)
        ref = torch.nn.functional.linear(x.float(), gate.weight)
        assert (got.dtype) == (torch.float32)
        torch.testing.assert_close(got, ref, atol=1e-3, rtol=1e-3)
        # Routing consumes top-k ids: they must be identical.
        assert torch.equal(
            got.topk(16, dim=-1).indices.sort(-1).values,
            ref.topk(16, dim=-1).indices.sort(-1).values,
        )

    def test_router_gemm_runs_in_fp32(self):
        gate = kimi_k3.KimiLinearMoEGate(hidden_size=_HIDDEN, num_experts=8)
        torch.manual_seed(0)
        # fp32 at rest: the checkpoint's bf16 weight is cast once at load time
        # (default_weight_loader copy_), mirrored here.
        loaded = torch.randn(8, _HIDDEN, dtype=torch.bfloat16)
        gate.weight.data.copy_(loaded)
        assert (gate.weight.dtype) == (torch.float32)
        x = torch.randn(6, _HIDDEN, dtype=torch.bfloat16)
        logits = gate(x)
        # fp32 GEMM: logits must match the fully up-cast bf16 reference.
        assert (logits.dtype) == (torch.float32)
        ref = torch.nn.functional.linear(x.float(), loaded.float())
        torch.testing.assert_close(logits, ref)

    def test_bf16_router_weight_uses_fp32_fallback(self):
        gate = kimi_k3.KimiLinearMoEGate(
            hidden_size=_HIDDEN,
            num_experts=8,
        ).to(dtype=torch.bfloat16)
        torch.manual_seed(1)
        gate.weight.data.copy_(torch.randn_like(gate.weight))
        x = torch.randn(2, _HIDDEN, dtype=torch.bfloat16)

        logits = gate(x)

        assert (logits.dtype) == (torch.float32)
        torch.testing.assert_close(
            logits,
            torch.nn.functional.linear(x.float(), gate.weight.float()),
        )


class TestKimiKDAMergedProjTests:
    def test_loader_layout_and_forward_parity(self):
        torch.manual_seed(0)
        hidden, head_dim, num_heads, tp = 16, 4, 8, 2
        proj = num_heads * head_dim
        ws = {
            n: torch.randn(proj, hidden, dtype=torch.bfloat16)
            for n in ("q", "k", "v", "g")
        }
        ws["f_a"] = torch.randn(head_dim, hidden, dtype=torch.bfloat16)
        ws["b"] = torch.randn(num_heads, hidden, dtype=torch.bfloat16)
        for rank in range(tp):
            m = kimi_k3.KimiKDAMergedProj(
                hidden_size=hidden,
                proj=proj,
                num_heads=num_heads,
                head_dim=head_dim,
                tp_rank=rank,
                tp_size=tp,
                fp8_channel_quant=False,
            )
            for sid, w in ws.items():
                m.weight.weight_loader(m.weight, w, sid)
            x = torch.randn(3, hidden, dtype=torch.bfloat16)
            pl = proj // tp
            hl = num_heads // tp
            packed, _ = m(x, ctx=None)
            mixed_qkv, gate, f_a_out, beta = packed[:, : m.used_rows].split(
                [3 * pl, pl, head_dim, hl], dim=-1
            )

            def ref(w, rows, rk=rank):
                return x @ w[rk * rows : (rk + 1) * rows].t()

            torch.testing.assert_close(
                mixed_qkv,
                torch.cat(
                    [ref(ws["q"], pl), ref(ws["k"], pl), ref(ws["v"], pl)], dim=-1
                ),
            )
            assert not (mixed_qkv.is_contiguous())
            assert (mixed_qkv.stride()) == ((m.weight.shape[0], 1))
            assert (mixed_qkv.untyped_storage().data_ptr()) == (
                gate.untyped_storage().data_ptr()
            )
            torch.testing.assert_close(gate, ref(ws["g"], pl))
            # f_a is replicated: full output on every rank.
            torch.testing.assert_close(f_a_out, x @ ws["f_a"].t())
            torch.testing.assert_close(beta, ref(ws["b"], hl))
            # Rows are padded to the tactic-friendly multiple.
            assert (m.weight.shape[0] % m._ROW_ALIGN) == (0)

    def test_decode_single_row_slice_is_zero_copy(self):
        m = kimi_k3.KimiKDAMergedProj(
            hidden_size=8,
            proj=8,
            num_heads=2,
            head_dim=4,
            tp_rank=0,
            tp_size=1,
            fp8_channel_quant=False,
        )
        torch.nn.init.normal_(m.weight)
        packed, _ = m(torch.randn(1, 8, dtype=torch.bfloat16), ctx=None)
        mixed, gate = packed[:, :24], packed[:, 24:32]
        # [1, 3p] slice of a [1, total] row is already contiguous: no copy.
        assert mixed.is_contiguous()
        assert (mixed.untyped_storage().data_ptr()) == (
            gate.untyped_storage().data_ptr()
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))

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

import json
from dataclasses import asdict, replace
from functools import partial
from math import prod

import pytest
import torch
from tokenspeed_kernel.op_profile import (
    CostRegistry,
    OpProfile,
    OpRecord,
    ProfileSession,
    TensorDescription,
    current_op_metadata,
    profile_engine_contract,
    profile_session_active,
    record_selected_kernel,
    wrap_op_for_profiling,
)
from tokenspeed_kernel.profile_costs_core_fusion_op import (
    grouped_expert_cost,
    grouped_experts_cost_v2,
    mla_decode_cost,
    mla_decode_cost_v2,
    mla_project_value_cost_v2,
)
from tokenspeed_kernel.profile_utilization import (
    HardwareProfile,
    ScopeTiming,
    analyze_utilization,
)
from tokenspeed_kernel.registry import KernelSpec


def description(shape, size=2, dtype="torch.bfloat16"):
    stride = tuple(prod(shape[i + 1 :]) for i in range(len(shape)))
    return TensorDescription(tuple(shape), dtype, stride, "cuda:0", prod(shape) * size)


def record(inputs, output, metadata, values, rule):
    return OpRecord(
        0,
        None,
        None,
        0,
        "diagnostic.op",
        "diagnostic_wrapper",
        rule,
        inputs,
        {"return": output},
        0,
        100,
        None,
        "fixture",
        scalar_args=metadata,
        tensor_values=values,
    )


def mla_record(layout, final=136, batch=1, *, width=8):
    heads, latent, tail = 8, 512, 64
    if layout == "query_axis":
        rows, axis, lengths = batch, width, (final,) * batch
        ids, positions = tuple(range(batch)), (0,) * batch
    else:
        rows, axis = batch * width, 1
        lengths = tuple(
            final - width + j + 1 for _ in range(batch) for j in range(width)
        )
        ids = tuple(b for b in range(batch) for _ in range(width))
        positions = tuple(j for _ in range(batch) for j in range(width))
    inputs = {
        "q": description((rows, axis, heads, latent + tail)),
        "kv_cache": description((32, 64, 1, latent + tail)),
        "page_table": description((rows, 16), 4, "torch.int32"),
        "cache_seqlens": description((rows,), 4, "torch.int32"),
    }
    metadata = dict(
        mla_logical_batch=batch,
        mla_query_width=width,
        kv_lora_rank=latent,
        qk_rope_head_dim=tail,
        mla_dcp_size=1,
        mla_attention_tp_size=8,
        window_left=-1,
        noncausal_block_size=1,
        mla_cache_policy="logical_request_once.v2",
        mla_layout=layout,
        mla_row_request_ids=ids,
        mla_row_query_positions=positions,
        return_lse=False,
    )
    return record(
        inputs,
        description((rows, axis, heads, latent)),
        metadata,
        {"cache_seqlens": lengths},
        "diagnostic_mla_decode.v2",
    )


def _check_cost(cost, flops, reads, writes):
    assert cost.useful_flops == flops
    assert cost.logical_read_bytes == reads
    assert cost.logical_write_bytes == writes
    assert cost.estimated_hbm_bytes == reads + writes
    assert cost.executed_flops is None
    assert cost.compute_type is None


@pytest.mark.parametrize("layout", ["query_axis", "flattened"])
def test_mla_cost_matches_known_causal_and_request_union_cost(layout):
    op = mla_record(layout)
    cost = mla_decode_cost_v2(op)
    # Both layouts attend 1060 causal pairs and read the same 136-row KV
    # union; their actual metadata interfaces contain one vs eight rows.
    expected_reads = {"query_axis": 230416, "flattened": 230528}[layout]
    _check_cost(cost, 18452480, expected_reads, 65536)
    assert cost.rule == "diagnostic_mla_decode.v2"


def test_mla_layouts_share_useful_flops_and_request_union_not_metadata_rows():
    axis, flat = (
        mla_decode_cost_v2(mla_record(layout)) for layout in ("query_axis", "flattened")
    )
    assert axis.useful_flops == flat.useful_flops
    # Eight actual metadata rows vs one, all with 3 touched page-table entries.
    assert flat.logical_read_bytes - axis.logical_read_bytes == (8 - 1) * (4 + 3 * 4)
    advanced = mla_decode_cost_v2(mla_record("flattened", final=137))
    assert advanced.useful_flops - flat.useful_flops == 2 * 8 * (576 + 512) * 8


@pytest.mark.parametrize(
    "failure", ["missing", "wrong_lengths", "wrong_mapping", "dcp", "policy"]
)
def test_mla_missing_or_incompatible_live_metadata_is_unavailable(failure):
    op = mla_record("flattened")
    metadata, values = dict(op.scalar_args), dict(op.tensor_values)
    if failure == "missing":
        values["cache_seqlens"] = None
    elif failure == "wrong_lengths":
        values["cache_seqlens"] = (136,) * 8
    elif failure == "wrong_mapping":
        metadata.pop("mla_row_query_positions")
    elif failure == "dcp":
        metadata["mla_dcp_size"] = 2
    else:
        metadata["mla_cache_policy"] = "implicit_sharing"
    with pytest.raises(ValueError):
        mla_decode_cost_v2(replace(op, scalar_args=metadata, tensor_values=values))


def _portable_mla(layout):
    op = mla_record(layout)
    metadata = {
        **op.scalar_args,
        "selected_kernel_names": (_MLA_NAME,),
        "selected_solutions": ("triton",),
        "selected_compute_types": ("fp32_simt",),
        "selected_engine_contract_ids": (_MLA_CONTRACT,),
        "selected_compute_type": "fp32_simt",
        "selected_engine_contract_id": _MLA_CONTRACT,
    }
    return replace(op, scalar_args=metadata)


def test_mla_only_exact_single_leaf_contract_selects_fp32_simt():
    op = _portable_mla("flattened")
    assert mla_decode_cost_v2(op).compute_type == "fp32_simt"
    for change in (
        {"selected_kernel_names": ("diagnostic_mla_decode",)},
        {"selected_kernel_names": (_MLA_NAME, "torch.bmm")},
        {"selected_engine_contract_id": None},
        {"selected_kernel_names": None},
        {"selected_compute_types": (None,)},
        {"selected_solutions": ("unknown",)},
    ):
        modified = replace(op, scalar_args={**op.scalar_args, **change})
        assert mla_decode_cost_v2(modified).compute_type is None


def test_portable_contract_cannot_normalize_an_unsupported_query_axis_width():
    assert mla_decode_cost_v2(_portable_mla("query_axis")).compute_type is None


def expert_record(routes=((2, 7), (2, 3))):
    return _fp8_experts(
        routes,
        hidden=4,
        useful=6,
        allocated=8,
        experts=2,
        ep_size=4,
        rank=1,
        groups=1,
        block=4,
    )


def _fp8_experts(
    routes, *, hidden, useful, allocated, experts, ep_size, rank, groups, block
):
    rows, topk = len(routes), len(routes[0])
    h_blocks, i_blocks = hidden // block, allocated // block
    inputs = dict(
        hidden_states=description((rows, hidden)),
        routes=description((rows * topk,), 4, "torch.int32"),
        weights=description((rows, topk), 4, "torch.float32"),
        w13=description((experts, 2 * allocated, hidden), 1, "torch.float8_e4m3fn"),
        w2=description((experts, hidden, allocated), 1, "torch.float8_e4m3fn"),
        scale13=description((experts, 2 * i_blocks, h_blocks), 4, "torch.float32"),
        scale2=description((experts, h_blocks, i_blocks), 4, "torch.float32"),
    )
    metadata = dict(
        route_policy="global_expert_id",
        expert_placement="trivial",
        enable_eplb=False,
        redundant_experts=0,
        zero_experts=0,
        all_to_all=False,
        tp_size=1,
        dcp_size=1,
        do_finalize=True,
        shared_projection=False,
        hidden_dim=hidden,
        useful_intermediate=useful,
        allocated_intermediate=allocated,
        local_experts=experts,
        num_experts=ep_size * experts,
        ep_size=ep_size,
        ep_rank=rank,
        group_count=groups,
        logical_tokens=rows // groups,
        weight_format="fp8",
        scale_block_shape=(block, block),
    )
    return record(
        inputs,
        description((rows, hidden)),
        metadata,
        {"routes": tuple(i for row in routes for i in row)},
        "diagnostic_grouped_experts.v2",
    )


@pytest.mark.parametrize(
    "routes,flops,reads",
    [(((2, 7), (2, 3)), 432, 288), (((0, 7), (0, 7)), 0, 48)],
)
def test_expert_instances_unique_weights_and_actual_scales_match_known_cost(
    routes, flops, reads
):
    op = expert_record(routes)
    cost = grouped_experts_cost_v2(op)
    # Repeated routes count three products but read each of two local experts
    # once. The empty owner still reads the 48-byte input/route boundary.
    _check_cost(cost, flops, reads, 16)


def test_missing_scales_leave_useful_flops_known_and_mbu_unavailable():
    op = expert_record()
    known = grouped_experts_cost_v2(op)
    missing = grouped_experts_cost_v2(
        replace(op, inputs={k: v for k, v in op.inputs.items() if k != "scale13"})
    )
    assert missing.useful_flops == known.useful_flops == 6 * 3 * 4 * 6
    assert missing.estimated_hbm_bytes is None
    assert any("incomplete" in assumption for assumption in missing.assumptions)


@pytest.mark.parametrize(
    "change",
    [
        {"zero_experts": 1},
        {"all_to_all": True},
        {"tp_size": 8},
        {"route_policy": "gmoe_aware"},
        {"expert_placement": "dynamic"},
        {"enable_eplb": True},
        {"useful_intermediate": None},
        {"do_finalize": False},
    ],
)
def test_unsupported_expert_policy_or_missing_pre_padding_geometry_is_unavailable(
    change,
):
    op = expert_record()
    with pytest.raises(ValueError):
        grouped_experts_cost_v2(replace(op, scalar_args={**op.scalar_args, **change}))


def test_missing_current_routes_are_not_replaced_by_expected_balance():
    op = expert_record()
    with pytest.raises(ValueError, match="Actual per-call routing IDs unavailable"):
        grouped_experts_cost_v2(replace(op, tensor_values={"routes": None}))


def _analyze_op(op, rule, engine):
    session = ProfileSession(run_id="cost", model_id="fixture", rank=0, backend="none")
    session.ops.append(op)
    registry = CostRegistry()
    registry.register(op.cost_rule, rule)
    hardware = HardwareProfile("fixture", {engine: 1000}, 1000, "analytical fixture")
    timing = ScopeTiming("fixture", 0, 100, 100)
    return analyze_utilization(session.report(costs=registry), [timing], hardware)[0]


def test_unknown_expert_engine_keeps_flops_and_io_but_not_mfu():
    op = expert_record()
    result = _analyze_op(op, grouped_experts_cost_v2, "fp8_e4m3_tensor")
    assert result["useful_flops"] == 432
    assert result["estimated_mbu"] is not None
    assert result["mfu"] is None and result["mfu_total"] is None
    assert "no proven compute type" in result["mfu_missing_reason"]


@pytest.mark.parametrize("layout,width", [("query_axis", 1), ("flattened", 8)])
def test_native_mla_adapter_uses_actual_lengths_and_matches_known_cost(layout, width):
    fixture = mla_record(layout, width=width)
    op = replace(
        fixture,
        cost_rule=None,
        scalar_args=dict(
            logical_batch=1,
            query_width=width,
            attention_tp_size=8,
            dcp_size=1,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            window_left=-1,
            noncausal_block_size=1,
            return_lse=False,
        ),
    )
    evaluate = partial(mla_decode_cost, hbm_policy="logical_io_once")
    cost = evaluate(op)
    # Width 1 attends 136 KV rows; width 8 attends 129+...+136.
    # KV bytes are the 136-row request union, with metadata per actual row.
    expected = {
        "query_axis": (2367488, 165904, 8192),
        "flattened": (18452480, 230528, 65536),
    }[layout]
    _check_cost(cost, *expected)
    with pytest.raises(ValueError, match="Actual per-call"):
        evaluate(replace(op, tensor_values={}))
    with pytest.raises(ValueError, match="geometry"):
        evaluate(replace(op, scalar_args={**op.scalar_args, "logical_batch": None}))


def test_native_expert_adapter_keeps_route_instances_unique_weights_and_prepadding_size():
    op = record(
        {
            "hidden_states": description((2, 4)),
            "topk_output.topk_ids": description((2, 2), 4, "torch.int32"),
            "topk_output.topk_weights": description((2, 2), 4, "torch.float32"),
            "self.w13_weight": description((2, 16, 4), 1, "torch.float8_e4m3fn"),
            "self.w2_weight": description((2, 4, 8), 1, "torch.float8_e4m3fn"),
            "self.w13_weight_scale_inv": description((2, 4, 1), 4, "torch.float32"),
            "self.w2_weight_scale_inv": description((2, 1, 2), 4, "torch.float32"),
        },
        description((2, 4)),
        {
            "self.hidden_size": 4,
            "self.profile_useful_intermediate_size": 6,
            "self.num_experts": 8,
            "self.num_local_experts": 2,
            "self.ep_rank": 1,
            "self.ep_size": 4,
            "self.tp_size": 1,
            "self.zero_expert_num": 0,
            "self.ep_num_redundant_experts": 0,
            "self._quant_kind": "fp8",
            "self.profile_scale_block_shape": (4, 4),
            "self.plan.supports_all_to_all_ep": False,
            "moe_group_count": 1,
            "moe_route_policy": "global_expert_id",
            "moe_expert_placement": "trivial",
            "moe_enable_eplb": False,
            "logical_batch": 1,
            "query_width": 2,
            "dcp_size": 1,
            "do_finalize": True,
        },
        {"topk_output.topk_ids": (2, 7, 2, 3)},
        None,
    )
    evaluate = partial(grouped_expert_cost, hbm_policy="logical_io_once")
    cost = evaluate(op)
    # Three local route instances, two unique local weights/scales: F=432;
    # R=16 hidden +16 IDs +16 route weights +192 expert weights +48 scales.
    _check_cost(cost, 432, 288, 16)
    packed = {**op.scalar_args, "logical_batch": 2, "logical_tokens": 2}
    del packed["query_width"]
    assert evaluate(replace(op, scalar_args=packed)) == cost
    for field, value, reason in (
        ("logical_tokens", 3, "differs from logical batch/query width"),
        ("self.profile_useful_intermediate_size", None, "pre-padding"),
    ):
        with pytest.raises(ValueError, match=reason):
            evaluate(replace(op, scalar_args={**op.scalar_args, field: value}))
    with pytest.raises(ValueError, match="Actual per-call"):
        evaluate(replace(op, tensor_values={}))


def _run_diagnostic(fn, name, mode, *, family="test", **kwargs):
    wrapped = wrap_op_for_profiling(
        fn,
        spec=KernelSpec(name=name, family=family, mode=mode),
        profile=OpProfile(cost_rule=None, scalar_args=tuple(kwargs)),
    )
    session = ProfileSession(run_id=mode, model_id="fixture", rank=0, backend="none")
    with session.iteration(iter_id=0):
        output = wrapped(torch.tensor([1]), **kwargs)
    assert len(session.ops) == 1
    return output, session


_MLA_NAME = "triton_mla_decode_with_kvcache"
_MLA_CONTRACT = "mla.triton_decode.fp32_simt.v1"


@profile_engine_contract(compute_type="fp32_simt", contract_id=_MLA_CONTRACT)
def _mla_leaf(x):
    return x + 1


def test_actual_active_record_identity_is_serializable_without_child_or_scalar_overwrite():
    def diagnostic(x, compute_type):
        assert profile_session_active()
        record_selected_kernel(_MLA_NAME, "triton", implementation=_mla_leaf)
        return _mla_leaf(x)

    assert not profile_session_active()
    output, session = _run_diagnostic(
        diagnostic, "diagnostic_wrapper", "identity", compute_type="caller_owned"
    )
    assert output.item() == 2
    op = session.ops[0]
    assert op.implementation == "diagnostic_wrapper"
    assert op.scalar_args["compute_type"] == "caller_owned"
    assert op.scalar_args["selected_kernel_names"] == (_MLA_NAME,)
    assert op.scalar_args["selected_compute_type"] == "fp32_simt"
    serialized = json.loads(json.dumps(session.report(costs=CostRegistry())))["ops"][0][
        "scalar_args"
    ]
    assert serialized["selected_kernel_names"] == [_MLA_NAME]
    assert serialized["selected_engine_contract_ids"] == [_MLA_CONTRACT]
    assert current_op_metadata() is None and not profile_session_active()


def test_multiple_selected_leaves_clear_single_engine_and_keep_order():
    def composite(x):
        record_selected_kernel(_MLA_NAME, "triton", implementation=_mla_leaf)
        record_selected_kernel("torch.bmm", "torch", implementation=torch.bmm)
        return x

    _, session = _run_diagnostic(composite, "diagnostic", "composite")
    metadata = session.ops[0].scalar_args
    assert metadata["selected_kernel_names"] == (
        _MLA_NAME,
        "torch.bmm",
    )
    assert metadata["selected_compute_types"] == ("fp32_simt", None)
    assert (
        metadata["selected_compute_type"] is None
        and metadata["selected_engine_contract_id"] is None
    )
    json.dumps(asdict(session.ops[0]))


def test_torch_value_projection_retains_flops_and_io_without_engine_proof():
    op = record(
        {"attention": description((8, 8, 512)), "weight": description((8, 512, 128))},
        description((8, 1024)),
        {},
        {},
        "diagnostic_mla_project_value.v2",
    )
    cost = mla_project_value_cost_v2(op)
    assert cost.useful_flops == 2 * 8 * 8 * 512 * 128
    assert (
        cost.estimated_hbm_bytes
        == sum(t.logical_bytes for t in op.inputs.values())
        + op.outputs["return"].logical_bytes
    )
    assert cost.compute_type is None


def test_mla_fused_gate_counts_projection_once_without_latent_io():
    op = mla_record("query_axis")
    weight = description((8, 512, 128))
    output = description((8, 1024))
    fused = replace(
        op,
        inputs={**op.inputs, "value_weight": weight, "gate": output},
        outputs={"return": output},
    )
    # The fused boundary reads the gate and writes projected values, not latents.
    flops = 18452480 + 2 * 8 * 8 * 512 * 128
    reads = 230416 + weight.logical_bytes + output.logical_bytes
    _check_cost(mla_decode_cost_v2(fused), flops, reads, output.logical_bytes)


def test_grouped_expert_group_major_routes_with_ep8():
    groups, tokens, topk, hidden, intermediate, local = 8, 8, 12, 512, 1024, 384
    route_rows = tuple(
        tuple(group * local + k for k in range(topk))
        for group in range(groups)
        for _ in range(tokens)
    )
    op = _fp8_experts(
        route_rows,
        hidden=hidden,
        useful=intermediate,
        allocated=intermediate,
        experts=local,
        ep_size=8,
        rank=0,
        groups=groups,
        block=128,
    )
    cost = grouped_experts_cost_v2(op)
    # This rank owns 96 actual route instances but only 12 unique experts.
    # R=65536 hidden +6144 route metadata +18874368 weights +4608 scales.
    _check_cost(cost, 301989888, 18950656, 65536)
    empty = replace(
        op,
        scalar_args={**op.scalar_args, "group_count": 0},
        tensor_values={"routes": ()},
        inputs={
            **op.inputs,
            "routes": description((0,), 4, "torch.int32"),
            "hidden_states": description((0, hidden)),
            "weights": description((0, topk), 4, "torch.float32"),
        },
    )
    with pytest.raises(ValueError, match="row geometry"):
        grouped_experts_cost_v2(empty)
    bad_routes = tuple(0 for _ in op.tensor_values["routes"])
    with pytest.raises(ValueError, match="group-major row mapping"):
        grouped_experts_cost_v2(replace(op, tensor_values={"routes": bad_routes}))


@pytest.mark.parametrize(
    "variant",
    ["builtin", "same_name", "copied_wraps", "malformed_marker", "malformed_compute"],
)
def test_mla_engine_proof_belongs_to_selected_callable(variant):
    from functools import wraps

    from tokenspeed_kernel.registry import KernelRegistry
    from tokenspeed_kernel.selection import SelectedKernel

    declared = _mla_leaf
    registry = KernelRegistry()
    spec = KernelSpec(name=_MLA_NAME, family="attention", mode="mla_decode")
    registry.register(spec, declared)
    if variant != "builtin":

        def replacement(x):
            return x + 2

        replacement.__name__ = declared.__name__
        if variant == "copied_wraps":
            replacement = wraps(declared)(replacement)
        elif variant == "malformed_marker":
            replacement._tokenspeed_profile_engine_contract = (
                "fp32_simt",
                _MLA_CONTRACT,
            )
        elif variant == "malformed_compute":
            replacement._tokenspeed_profile_engine_contract = replace(
                declared._tokenspeed_profile_engine_contract,
                implementation=replacement,
                compute_type="not_an_engine",
            )
        registry.register(spec, replacement)
    kernel = SelectedKernel(spec.name, registry.get_impl(spec.name))

    def diagnostic(x):
        record_selected_kernel(kernel.name, "triton", implementation=kernel.impl)
        return kernel(x)

    output, session = _run_diagnostic(
        diagnostic, "diagnostic", "mla_decode", family="attention"
    )
    metadata = session.ops[0].scalar_args
    assert output.item() == (2 if variant == "builtin" else 3)
    assert metadata["selected_compute_type"] == (
        "fp32_simt" if variant == "builtin" else None
    )
    op = mla_record("flattened")
    op = replace(op, scalar_args={**op.scalar_args, **metadata})
    result = _analyze_op(op, mla_decode_cost_v2, "fp32_simt")
    assert (result["mfu"] is not None) == (variant == "builtin")


def test_output_bank_conv_pad_reads_only_source_index_and_leaves_output_untouched():
    from tokenspeed_kernel.profile_costs import CausalConv1dUpdateCost

    op = record(
        dict(
            x=description((1, 3072)),
            weight=description((3072, 4)),
            conv_state=description((32, 3072, 3)),
            conv_state_indices=description((1,), 4, "torch.int32"),
            output_state_indices=description((1, 1), 4, "torch.int32"),
        ),
        description((1, 3072)),
        {"pad_slot_id": -1},
        {"conv_state_indices": (-1,), "output_state_indices": (999,)},
        "causal_conv1d_update.v3",
    )
    op = replace(
        op,
        op_name="conv.causal_conv1d_update",
        implementation="triton_causal_conv1d_update",
    )
    rule = CausalConv1dUpdateCost(hbm_policy="logical_io_once")
    cost = rule(op)
    assert (
        cost.useful_flops,
        cost.logical_read_bytes,
        cost.logical_write_bytes,
        cost.estimated_hbm_bytes,
    ) == (0, 4, 0, 4)
    assert (
        CausalConv1dUpdateCost(hbm_policy="unavailable")(op).estimated_hbm_bytes is None
    )
    live = replace(
        op, tensor_values={"conv_state_indices": (0,), "output_state_indices": (-1,)}
    )
    cost = rule(live)
    assert (cost.useful_flops, cost.logical_read_bytes, cost.logical_write_bytes) == (
        24576,
        49160,
        6144,
    )
    for source in (-2, 32):
        with pytest.raises(ValueError, match="neither pad_slot_id"):
            rule(
                replace(
                    op,
                    tensor_values={**op.tensor_values, "conv_state_indices": (source,)},
                )
            )

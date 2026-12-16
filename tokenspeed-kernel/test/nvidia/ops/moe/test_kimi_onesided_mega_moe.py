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

"""Registry, bucket-plan, and shared-layout tests for K3 One-Sided MegaMoE."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from tokenspeed_kernel.ops.moe import moe_plan, moe_process_weights
from tokenspeed_kernel.platform import ArchVersion, current_platform
from tokenspeed_kernel.thirdparty.flashinfer.kimi_onesided_mega_moe import (
    CONCURRENT_SHARED_MAX_TOKENS,
    MAX_SUPPORTED_TOKENS,
    _bucket_plan,
    _canonical_top,
    _select_capacity,
    _share_onesided_layouts,
    prepare_kimi_onesided_mega_moe_weights,
)


def _skip_unless_blackwell() -> None:
    p = current_platform()
    if not (p.is_nvidia and ArchVersion(10, 0) <= p.arch_version <= ArchVersion(10, 3)):
        pytest.skip("Requires NVIDIA SM100/SM103 platform")


def _k3_plan(
    *,
    ep_size: int | None = 16,
    num_experts: int = 896,
    top_k: int = 16,
    hidden: int = 3584,
    ispp: int = 3072,
) -> dict:
    return moe_plan(
        weight_dtype="mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        a2a_backend="none",
        ep_size=ep_size,
        ispp=ispp,
        hidden=hidden,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        num_experts=num_experts,
        top_k=top_k,
        internal_activation_dtype="fp8",
        fast_math=False,
        combine_order="rank",
        features=frozenset(),
        solution="mega_moe",
    )


@pytest.mark.parametrize(
    "ep_size,num_experts,top_k,hidden,ispp",
    [
        (16, 896, 16, 3584, 3072),
        (8, 256, 8, 2048, 1024),
        (4, 64, 4, 1024, 512),
    ],
)
def test_moe_plan_selects_onesided_for_aligned_multi_rank_mxfp4_situ(
    ep_size: int, num_experts: int, top_k: int, hidden: int, ispp: int
) -> None:
    _skip_unless_blackwell()
    plan = _k3_plan(
        ep_size=ep_size,
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        ispp=ispp,
    )
    assert plan["apply_kernel_name"] == "onesided_mxfp4_situ_mega_moe_apply"
    assert plan["solution"] == "mega_moe"
    assert plan["supports_k3_joint_projection"]
    assert plan["concurrent_shared_max_tokens"] == CONCURRENT_SHARED_MAX_TOKENS
    assert plan["prepare_input_buffers"] is not None


@pytest.mark.parametrize("ep_size", [None, 1])
def test_moe_plan_falls_back_to_flashinfer_for_non_multi_rank_ep(
    ep_size: int | None,
) -> None:
    _skip_unless_blackwell()
    plan = _k3_plan(ep_size=ep_size)
    assert plan["apply_kernel_name"] == "flashinfer_mxfp4_situ_mega_moe_apply"
    assert plan["concurrent_shared_max_tokens"] == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hidden": 3520},
        {"hidden": 1280},
        {"hidden": 16896},
        {"ispp": 3008},
        {"top_k": 33},
        {"ep_size": 16, "num_experts": 100},
    ],
)
def test_moe_plan_falls_back_for_unsupported_geometry(kwargs: dict) -> None:
    _skip_unless_blackwell()
    plan = _k3_plan(**kwargs)
    assert plan["apply_kernel_name"] == "flashinfer_mxfp4_situ_mega_moe_apply"
    assert plan["concurrent_shared_max_tokens"] == 0


def test_moe_plan_override_selects_original_flashinfer_megamoe() -> None:
    _skip_unless_blackwell()
    with mock.patch.dict(
        os.environ,
        {
            "TOKENSPEED_KERNEL_OVERRIDE_MOE_APPLY": (
                "flashinfer_mxfp4_situ_mega_moe_apply"
            )
        },
    ):
        plan = _k3_plan()
    assert plan["apply_kernel_name"] == "flashinfer_mxfp4_situ_mega_moe_apply"
    assert plan["concurrent_shared_max_tokens"] == 0


def test_bucket_plan_supports_up_to_8192_and_rejects_overflow() -> None:
    assert MAX_SUPPORTED_TOKENS == 8192
    capacities, knobs = _bucket_plan(8192, num_sms=148)
    assert capacities[-1] == 8192
    assert knobs[-1] == {"dispatch_protocol": "pull"}
    for cap, ov in zip(capacities, knobs, strict=True):
        if cap <= CONCURRENT_SHARED_MAX_TOKENS:
            assert ov is not None and ov["max_sm_count"] == (132 if cap < 64 else 144)
        else:
            assert ov is None or "max_sm_count" not in ov

    caps_mid, _ = _bucket_plan(5000, num_sms=148)
    assert caps_mid[-1] == 8192
    assert _canonical_top(5000) == _canonical_top(6000) == 8192

    with pytest.raises(ValueError, match="at most 8192 tokens"):
        _bucket_plan(8193, num_sms=148)
    with pytest.raises(ValueError, match="requires max_tokens >= 1"):
        _bucket_plan(0, num_sms=148)


def test_routed_tactics_and_bucket_boundaries() -> None:
    capacities, knobs = _bucket_plan(8192, num_sms=152)
    bands = dict(zip(capacities, knobs, strict=True))
    for rows in range(1, 8193):
        assert _select_capacity(rows, capacities) == next(
            n for n in capacities if n >= rows
        )
    assert _select_capacity(8, (1, 2, 4, 8)) == 8
    assert bands[128]["pull_warps"] == 0
    for cap in (128, 160, 192, 256):
        assert bands[cap]["dispatch_protocol"] == "pull"
        assert bands[cap]["combine_protocol"] == "counter"
    with pytest.raises(ValueError, match="8193"):
        _select_capacity(8193, capacities)


@pytest.mark.parametrize("rows", [1, 7, 12, 48, 128])
def test_joint_routes_and_quantization(rows):
    _skip_unless_blackwell()
    from tokenspeed_kernel.thirdparty.flashinfer.k3_onesided_quant import (
        load_quant_module,
    )

    mod = load_quant_module()
    generator = torch.Generator(device="cuda").manual_seed(17)
    packed = torch.randn(rows, 4480, device="cuda", generator=generator)
    # Include ties and signed corrections with a clear margin between the winners.
    packed[0, :896].zero_()
    bias = torch.zeros(896, device="cuda")
    bias[32:48] = 2
    bias[512:] = -1
    ids = torch.empty(rows, 16, dtype=torch.int32, device="cuda")
    weights = torch.empty_like(ids, dtype=torch.float32)
    data = torch.empty(rows, 3584, dtype=torch.uint8, device="cuda")
    scales = torch.empty(rows, 32, dtype=torch.int32, device="cuda")
    mod.rank_and_stage(packed, bias, weights, ids, data, scales)
    scores = torch.sigmoid(packed[:, :896])
    expected = scores[:, 32:48]
    assert torch.equal(ids, torch.arange(32, 48, device="cuda").expand_as(ids))
    torch.testing.assert_close(
        weights, expected / expected.sum(1, keepdim=True), rtol=2e-6, atol=1e-7
    )
    # Equal scores select the lowest IDs. The other rows span all seven
    # waves, with a wide gap at the cutoff to avoid near-tie rounding.
    bias.zero_()
    winners = torch.arange(0, 896, 56, device="cuda")
    packed[1:, :896].fill_(-2)
    packed[1:, winners] = 2
    mod.rank_and_stage(packed, bias, weights, ids, data, scales)
    assert torch.equal(ids[0], torch.arange(16, device="cuda"))
    assert torch.equal(ids[1:], winners.expand_as(ids[1:]))
    ref = torch.empty_like(data)
    sf = torch.empty_like(scales)
    mod.quant_mxfp8_sentinel_safe(packed[:, 896:].bfloat16(), ref, sf)
    assert torch.equal(data, ref)
    assert torch.equal(scales[:, :28], sf[:, :28])
    with pytest.raises(ValueError, match="matrix"):
        mod.rank_and_stage(packed, bias, weights, ids.long(), data, scales)


def _make_fake_entry(
    *,
    dispatch_protocol: str,
    combine_protocol: str,
    fc1_bytes: int,
    combine_bytes: int,
    sentinel: bool,
):
    local_specs = [
        ("tail_done", 64, 16, "tail_reset"),
        ("sentinel_ctrl", 16, 128, "zero_on_first_allocate"),
        ("sentinel_ticket", 512, 128, "zero_on_first_allocate"),
        ("phase_counter", 8, 16, "zero_on_first_allocate"),
        ("grid_counter", 4, 16, "zero_on_first_allocate"),
        ("gather_index", 1024, 32, "data"),
        ("fc1_output", fc1_bytes, 128, "data"),
    ]
    shared_specs = [
        ("token_ready", 16, 16, "tail_reset"),
        ("barrier_sig", 8, 16, "zero_on_first_allocate"),
        ("topk_ready", 64, 16, "data"),
        ("topk_index_inbox", 4096, 16, "data"),
        ("pre_reduced", combine_bytes, 128, "data"),
    ]
    import cutlass
    from tokenspeed_kernel.thirdparty.flashinfer.k3_onesided_engine.engine.helpers.device_workspace import (
        DeviceWorkspace,
    )

    ws = DeviceWorkspace()
    for space, specs in (("local", local_specs), ("shared", shared_specs)):
        for name, size, alignment, reset in specs:
            ws.register(
                name,
                cutlass.Uint8,
                (size,),
                buffer_space=space,
                byte_alignment=alignment,
                reset=reset,
            )
    ws.finalize()
    data_row_bytes = 3584
    set_lcm = 4096 * 7  # lcm(4096, 3584) == 28672
    shared_set_bytes = (ws.total_bytes("shared") + set_lcm - 1) // set_lcm * set_lcm
    token_comm = SimpleNamespace(
        sentinel_control_region="sentinel_ctrl",
        gather_index_region="gather_index",
        topk_ready_region="topk_ready",
        plain_activation_row_elements=3584,
        activation_dtype=SimpleNamespace(width=8),
        shared_set_bytes=shared_set_bytes,
    )
    tail_barrier = (
        SimpleNamespace(
            phase_counter_region="phase_counter",
            signal_region="barrier_sig",
        )
        if combine_protocol == "counter"
        else None
    )
    kernel = SimpleNamespace(
        _device_workspace=ws,
        token_comm=token_comm,
        tail_barrier=tail_barrier,
        scheduler=SimpleNamespace(sm_die_table_region="sm_die"),
        sentinel_landing_regions=(
            ("pre_reduced", "topk_index_inbox") if sentinel else ("topk_index_inbox",)
        ),
        shared_set_bytes=shared_set_bytes,
        gather_set_row_offset=shared_set_bytes // data_row_bytes,
    )
    cfg = SimpleNamespace(
        dispatch_protocol=dispatch_protocol,
        combine_protocol=combine_protocol,
        gather_padding_spread=True,
        resolved_die_local_weights=False,
    )
    return cfg, kernel


def test_share_onesided_layouts_overlays_scratch_and_isolates_persistent_state() -> (
    None
):
    s1 = _make_fake_entry(
        dispatch_protocol="sentinel",
        combine_protocol="sentinel",
        fc1_bytes=1 << 20,
        combine_bytes=2 << 20,
        sentinel=True,
    )
    c1 = _make_fake_entry(
        dispatch_protocol="pull",
        combine_protocol="counter",
        fc1_bytes=16 << 20,
        combine_bytes=32 << 20,
        sentinel=False,
    )
    c2 = _make_fake_entry(
        dispatch_protocol="pull",
        combine_protocol="counter",
        fc1_bytes=64 << 20,
        combine_bytes=128 << 20,
        sentinel=False,
    )
    entries = [s1, c1, c2]
    orig_sentinel_set = s1[1].shared_set_bytes
    orig_sentinel_pre_off = s1[1]._device_workspace.offset("pre_reduced")

    layout = _share_onesided_layouts(entries)

    # Local scratch overlays onto one ~64 MiB backing instead of 1 + 16 + 64 = 81 MiB.
    assert layout["total_local_bytes"] < (66 << 20)
    # Local tail_reset stays at offset 0 for every bucket.
    for _, k in entries:
        assert k._device_workspace.offset("tail_done") == 0
    # Overlaid counter buckets share one local epoch/phase domain, disjoint from s1.
    assert c1[1]._device_workspace.offset("sentinel_ctrl") == c2[
        1
    ]._device_workspace.offset("sentinel_ctrl")
    assert c1[1]._device_workspace.offset("phase_counter") == c2[
        1
    ]._device_workspace.offset("phase_counter")
    assert s1[1]._device_workspace.offset("sentinel_ctrl") != c1[
        1
    ]._device_workspace.offset("sentinel_ctrl")
    # Per-bucket private local regions (ticket, grid_counter, gather_index) are disjoint.
    local_priv_spans = []
    for _, k in entries:
        ws = k._device_workspace
        for name in ("sentinel_ticket", "grid_counter", "gather_index"):
            start = ws.offset(name)
            end = start + ws.nbytes(name)
            assert start >= ws.tail_reset_bytes("local")
            assert end <= ws.offset("fc1_output")
            local_priv_spans.append((start, end))
    local_priv_spans.sort()
    for (_, prev_end), (next_start, _) in zip(
        local_priv_spans, local_priv_spans[1:], strict=False
    ):
        assert prev_end <= next_start
    # All buckets share the exact same overlaid fc1_output start offset.
    assert len({k._device_workspace.offset("fc1_output") for _, k in entries}) == 1

    # Sentinel bucket keeps its isolated sub-slice and untouched offsets.
    spans = layout["bucket_shared_spans"]
    assert s1[1].shared_set_bytes == orig_sentinel_set
    assert s1[1]._device_workspace.offset("pre_reduced") == orig_sentinel_pre_off
    assert spans[0][1] <= spans[1][0]
    # Counter buckets share one overlaid symmetric span, epoch barrier signal & topk_ready.
    assert spans[1] == spans[2]
    assert c1[1].shared_set_bytes == c2[1].shared_set_bytes
    assert c1[1].token_comm.shared_set_bytes == c1[1].shared_set_bytes
    assert c1[1].gather_set_row_offset * 3584 == c1[1].shared_set_bytes
    for name in ("barrier_sig", "topk_ready"):
        assert c1[1]._device_workspace.offset(name) == c2[1]._device_workspace.offset(
            name
        )
        assert c1[1]._device_workspace.offset(name) >= c1[
            1
        ]._device_workspace.tail_reset_bytes("shared")
        assert c1[1]._device_workspace.offset(name) + c1[1]._device_workspace.nbytes(
            name
        ) <= c1[1]._device_workspace.offset("pre_reduced")
    # Sentinel-armed inboxes stay disjoint across overlaid counter buckets while
    # large non-sentinel combine planes overlay onto the same start offset.
    assert c1[1]._device_workspace.offset("topk_index_inbox") != c2[
        1
    ]._device_workspace.offset("topk_index_inbox")
    assert c1[1]._device_workspace.offset("pre_reduced") == c2[
        1
    ]._device_workspace.offset("pre_reduced")
    # Combined symmetric size is ~2 * (2 MiB + 128 MiB) = ~260 MiB, NOT 2 * (2 + 32 + 128) = 324 MiB.
    assert layout["total_shared_bytes"] < (270 << 20)


def test_share_onesided_layouts_keeps_counter_dispatch_isolated_from_pull() -> None:
    counter_disp = _make_fake_entry(
        dispatch_protocol="counter",
        combine_protocol="counter",
        fc1_bytes=8 << 20,
        combine_bytes=8 << 20,
        sentinel=False,
    )
    pull_disp = _make_fake_entry(
        dispatch_protocol="pull",
        combine_protocol="counter",
        fc1_bytes=16 << 20,
        combine_bytes=16 << 20,
        sentinel=False,
    )
    layout = _share_onesided_layouts([counter_disp, pull_disp])
    spans = layout["bucket_shared_spans"]
    # Counter-dispatch does not maintain topk_ready and must not share the pull
    # epoch/topk_ready domain or symmetric slice.
    assert spans[0][1] <= spans[1][0]
    assert counter_disp[1]._device_workspace.offset("sentinel_ctrl") != pull_disp[
        1
    ]._device_workspace.offset("sentinel_ctrl")


def test_share_onesided_layouts_keeps_pull_walk_dedup_isolated() -> None:
    dedup = _make_fake_entry(
        dispatch_protocol="pull",
        combine_protocol="counter",
        fc1_bytes=8 << 20,
        combine_bytes=8 << 20,
        sentinel=False,
    )
    dedup[0].pull_walk_dedup = True
    plain = _make_fake_entry(
        dispatch_protocol="pull",
        combine_protocol="counter",
        fc1_bytes=16 << 20,
        combine_bytes=16 << 20,
        sentinel=False,
    )
    layout = _share_onesided_layouts([dedup, plain])
    spans = layout["bucket_shared_spans"]
    assert spans[0][1] <= spans[1][0]
    assert dedup[1]._device_workspace.offset("sentinel_ctrl") != plain[
        1
    ]._device_workspace.offset("sentinel_ctrl")


def test_sentinel_quantization_and_invalid_buffers():
    _skip_unless_blackwell()
    from tokenspeed_kernel.thirdparty.flashinfer.k3_onesided_engine.frontend.kernel_helpers import (
        quantize_mxfp8_block32,
    )
    from tokenspeed_kernel.thirdparty.flashinfer.k3_onesided_quant import (
        quant_mxfp8_sentinel_safe as quant,
    )

    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    data = torch.empty_like(x, dtype=torch.uint8)
    scales = torch.empty(4, 2, device="cuda", dtype=torch.int32)
    quant(x, data, scales)
    ref, sf = quantize_mxfp8_block32(x, torch.float8_e4m3fn)
    assert torch.equal(data, ref.view(torch.uint8))
    assert torch.equal(scales.view(torch.uint8), sf.view(torch.uint8))
    x[0, 0] = -float("nan")
    quant(x, data, scales)
    assert not (data == 255).any()
    for args, message in (
        ((x.float(), data, scales), "bfloat16"),
        ((x, data.int(), scales), "uint8"),
        ((x, data, scales.byte()), "int32"),
        ((x.cpu(), data.cpu(), scales.cpu()), "CUDA"),
        ((x, data[:1].expand_as(data), scales), "overlapping"),
        ((x, data, scales[:1].expand_as(scales)), "overlapping"),
        (
            (x, data, torch.empty(4, 4, device="cuda", dtype=torch.int32)[:, ::2]),
            "contiguous",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            quant(*args)


def test_online_shards_match_fresh_preprocessing():
    _skip_unless_blackwell()
    w = torch.nn.Module()
    w.tp_size = 1
    shapes = {
        "w13_weight": (2, 512, 192),
        "w13_weight_scale": (2, 512, 12),
        "w2_weight": (2, 384, 128),
        "w2_weight_scale": (2, 384, 8),
    }
    raw = {}
    for name, shape in shapes.items():
        raw[name] = torch.randint(256, shape, device="cuda", dtype=torch.uint8)
        w.register_parameter(
            name, torch.nn.Parameter(raw[name].clone(), requires_grad=False)
        )
    moe_process_weights(_k3_plan(), w)
    addresses = [p.data_ptr() for p in w.parameters()]
    for shard in ("w3", "w1", "w2", "w13"):
        leg = "w2" if shard == "w2" else "w13"
        for suffix in ("weight", "weight_scale"):
            name = f"{leg}_{suffix}"
            update = raw[name][1]
            if shard in ("w1", "w3"):
                update = update.chunk(2)[int(shard == "w3")]
            update.random_(256)
            if suffix == "weight_scale":
                update = update.view(torch.float8_e8m0fnu)
            param = w.get_parameter(name)
            param.weight_loader(param, update, shard_id=shard, local_expert_id=1)
        expected = prepare_kimi_onesided_mega_moe_weights(*raw.values())
        state = w._moe_backend_state
        for actual, ref in zip(
            state.fc1 + state.fc2, expected.fc1 + expected.fc2, strict=True
        ):
            assert torch.equal(actual.view(torch.uint8), ref.view(torch.uint8))
        assert [p.data_ptr() for p in w.parameters()] == addresses


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

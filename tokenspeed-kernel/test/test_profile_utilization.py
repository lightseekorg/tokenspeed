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
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from functools import partial, wraps
from math import prod
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.op_profile import (
    CostRegistry,
    OpCost,
    OpProfile,
    OpRecord,
    ProfileSession,
    TensorDescription,
    _prepare_dsa_prefill_metadata,
    _recording_inputs,
    _recording_op,
    _recording_values,
    _snapshot_selection,
    count_unique_valid_gpu,
    current_op_metadata,
    default_engine_contract,
    default_op_profile,
    is_profile_observer_hook,
    prepare_half_tensor_metadata,
    prepare_torch_dense_gemm_metadata,
    profile_engine_contract,
    profile_function,
    profile_session_active,
    profiled,
    record_integer_selection,
    record_selected_kernel,
    wrap_op_for_profiling,
)
from tokenspeed_kernel.profile_costs import (
    AttentionMatmulCost,
    CausalConv1dUpdateCost,
    CollectiveCost,
    CollectiveTraffic,
    DenseMatmulCost,
    default_cost_registry,
    diagnostic_grouped_experts_cost,
    diagnostic_mla_decode_cost,
    diagnostic_mla_project_value_cost,
    grouped_expert_cost,
    mla_decode_cost,
)
from tokenspeed_kernel.profile_utilization import (
    GraphReplayCollector,
    HardwareProfile,
    ScopeTiming,
    _aggregate_communication,
    _partition_from_inventory,
    _torch_trace_args,
    analyze_utilization,
    annotate_torch_trace,
    classify_moe_kernel_substage,
    compute_concurrent_overlap_ns,
    compute_pdl_event_attribution,
    hardware_for_analysis,
    scope_metrics,
    subtract_observer_overhead_ns,
)
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec, register_kernel
from tokenspeed_kernel.selection import SelectedKernel
from torch.testing import assert_close

_PROFILES_DIR = Path(__file__).resolve().parents[2] / "docs" / "hardware-profiles"
_HW_FIXTURE = HardwareProfile("FixtureGPU", {"bf16_tensor": 1e15}, 1e12, "fixture")
_REPLAY_GEOM = {"batch_size": 1, "padded_batch_size": 1, "query_shard": False}


@contextmanager
def _record(run_id):
    session = ProfileSession(run_id=run_id, model_id="test", rank=0, backend="none")
    with session.iteration(iter_id=0):
        yield session


def _with_input(record, name, **changes):
    tensor = replace(record.inputs[name], **changes)
    return replace(record, inputs={**record.inputs, name: tensor})


def _report(session, policy):
    return session.report(costs=default_cost_registry(hbm_policy=policy))


def _analysis(session, index=0):
    # Both policies see the same captured operation, including malformed metadata.
    plain = _report(session, "unavailable")["analysis"]["ops"][index]
    logical = _report(session, "logical_io_once")["analysis"]["ops"][index]
    cost, baseline = logical["cost"], plain["cost"]
    if cost is None:
        assert baseline is None
        assert plain["missing_reason"] == logical["missing_reason"]
    else:
        assert baseline is not None, plain["missing_reason"]
        assert baseline["estimated_hbm_bytes"] is None
        assert (
            cost["estimated_hbm_bytes"]
            == cost["logical_read_bytes"] + cost["logical_write_bytes"]
        )
        # Only the HBM estimate and its documented assumptions may change.
        for field in cost.keys() - {"estimated_hbm_bytes", "assumptions"}:
            assert baseline[field] == cost[field], field
    return logical


def _check_cost(session, *, flops, reads, writes, index=0):
    entry = _analysis(session, index)
    cost = entry["cost"]
    assert cost is not None, entry["missing_reason"]
    assert cost["useful_flops"] == flops
    assert cost["logical_read_bytes"] == reads
    assert cost["logical_write_bytes"] == writes
    assert cost["compute_type"] is None
    return cost


def _check_missing(session, reason, index=0):
    entry = _analysis(session, index)
    assert entry["cost"] is None
    assert reason in entry["missing_reason"]


def _cuda_descriptors(record):
    def on_cuda(tensors):
        return {key: replace(t, device="cuda:0") for key, t in tensors.items()}

    return replace(
        record, inputs=on_cuda(record.inputs), outputs=on_cuda(record.outputs)
    )


def _reference(fn, family, mode, rule, *, traits=None, **profile):
    registry = KernelRegistry()
    spec = KernelSpec(
        name=f"profile_{mode}_reference", family=family, mode=mode, traits=traits or {}
    )
    registry.register(spec, fn, profile=OpProfile(cost_rule=rule, **profile))
    return registry.get_impl(spec.name)


@pytest.mark.parametrize("batched", [False, True])
def test_registered_compute_costs(batched):
    from tokenspeed_kernel.numerics.torch.gemm import torch_bmm, torch_mm

    batch = (2,) if batched else ()
    a, b = torch.randn(*batch, 3, 5), torch.randn(*batch, 4, 5)
    fn = torch_bmm if batched else torch_mm
    with _record("compute") as session:
        result = fn(a, b, None, None, torch.float64)
    assert_close(result, (a @ b.transpose(-1, -2)).double())
    record = session.ops[0]
    assert record.implementation == ("torch_bmm" if batched else "torch_mm")
    _check_cost(
        session,
        flops=2 * (2 if batched else 1) * 3 * 4 * 5,
        reads=(a.numel() + b.numel()) * 4,
        writes=result.numel() * 8,
    )


def test_fp8_block_matmul_counts_scales_without_assuming_compute_engine():
    def reference(A, B, A_scales, B_scales, *, out):
        a = A.float() * A_scales.repeat_interleave(128, 1)
        b = (
            B.float()
            * B_scales.repeat_interleave(128, 0).repeat_interleave(128, 1)[: B.shape[0]]
        )
        out.copy_(a @ b.T)
        return out

    mm = _reference(reference, "gemm", "mm", "fp8_block_mm_128")
    a = torch.full((3, 256), 0.5).to(torch.float8_e4m3fn)
    b = torch.full((192, 256), 0.25).to(torch.float8_e4m3fn)
    a_scale, b_scale = torch.full((3, 2), 0.5), torch.full((2, 2), 2.0)
    out = torch.empty(3, 192, dtype=torch.bfloat16)
    with _record("fp8") as session:
        result = mm(a, b, a_scale, b_scale, out=out)
    assert result is out
    assert_close(result, torch.full_like(result, 32))
    _check_cost(session, flops=294912, reads=49960, writes=1152)

    # Only descriptors move to CUDA; this precision-policy check uses no device.
    record = session.ops[0]
    session.ops[0] = _cuda_descriptors(record)
    # CUDA placement alone cannot prove the selected FP8 mainloop.
    cuda_cost = _analysis(session)["cost"]
    assert cuda_cost["compute_type"] is None
    assert "FP8 matrix mainloop" in cuda_cost["compute_components"][0]["missing_reason"]
    session.ops[0] = replace(session.ops[0], autocast_enabled=True)
    assert _analysis(session)["cost"]["compute_type"] is None
    session.ops[0] = _with_input(record, "B_scales", shape=(1, 2))
    _check_missing(session, "scales disagree")


@pytest.mark.parametrize("parallel", [False, True])
def test_rmsnorm_cost_counts_explicit_outputs(parallel):
    def reference(input, weight, eps=1e-6, out=None):
        value = input.float() * torch.rsqrt(
            input.float().square().mean(-1, keepdim=True) + eps
        )
        value = (value * weight.float()).to(input.dtype)
        return value if out is None else out.copy_(value)

    def reference_parallel(
        input1, weight1, output1, input2, weight2, output2, eps=1e-6
    ):
        reference(input1, weight1, eps, out=output1)
        reference(input2, weight2, eps, out=output2)

    rule = "rmsnorm_fused_parallel" if parallel else "rmsnorm"
    fn = _reference(
        reference_parallel if parallel else reference, "layernorm", "rmsnorm", rule
    )
    shape = (2, 4) if parallel else (2, 3, 4)
    x = torch.arange(8 if parallel else 24, dtype=torch.bfloat16).reshape(shape) / 8
    weight = torch.tensor([0.25, 0.5, 1.0, 2.0], dtype=x.dtype)
    out = torch.empty_like(x)
    x2, weight2 = torch.ones(2, 8, dtype=x.dtype), torch.full((8,), 0.5, dtype=x.dtype)
    with _record("norm") as session:
        result = (
            fn(x, weight, out, x2, weight2, x2) if parallel else fn(x, weight, out=out)
        )
    if parallel:
        assert result is None and not session.ops[0].outputs
        assert_close(x2, torch.full_like(x2, 0.5))
    else:
        assert result is out
    assert_close(
        out,
        torch.nn.functional.rms_norm(x.float(), (4,), weight.float(), eps=1e-6).to(
            x.dtype
        ),
    )
    # Both cases normalize 24 elements. Weight reads differ; output1/out is
    # write-only, while the aliased input2/output2 has one read and one write.
    reads = 72 if parallel else 56
    _check_cost(session, flops=96, reads=reads, writes=48)
    record = session.ops[0]
    session.ops[0] = _cuda_descriptors(record)
    assert _analysis(session)["cost"]["compute_type"] == "fp32_simt"
    name = "output2" if parallel else "weight"
    session.ops[0] = _with_input(record, name, shape=(1,))
    _check_missing(session, "RMSNorm")


@pytest.mark.parametrize("fixed_format", [False, True])
def test_fp8_quantization_cost_counts_values_and_scales(fixed_format):
    from tokenspeed_kernel.numerics.torch.quantization import (
        torch_quantize_fp8_with_scale,
    )

    traits = {
        "granularity": frozenset(
            {"token_group_128"} if fixed_format else {"token", "token_group_128"}
        ),
        "scale_encoding": frozenset(
            {"float32"} if fixed_format else {"float32", "ue8m0"}
        ),
        "scale_layout": frozenset({"mn_major"}),
    }
    quantize = _reference(
        torch_quantize_fp8_with_scale,
        "quantization",
        "fp8_with_scale",
        "fp8_token_group_128",
        traits=traits,
    )
    x = torch.full((3, 256), 0.5, dtype=torch.bfloat16)
    with _record("quant") as session:
        values, scales = quantize(
            x,
            granularity="token_group",
            group_size=128,
            scale_encoding="float32",
            enable_pdl=False,
        )
    assert_close(values.float() * scales.repeat_interleave(128, 1), x.float())
    cost = _check_cost(session, flops=768, reads=1536, writes=792)
    record = session.ops[0]
    assert "group_size" not in record.scalar_args
    for scales in (
        replace(record.outputs["return[1]"], shape=(3, 4)),
        replace(record.outputs["return[1]"], dtype="torch.uint8"),
    ):
        session.ops[0] = replace(
            record, outputs={**record.outputs, "return[1]": scales}
        )
        _check_missing(session, "FP32 scales")
    session.ops[0] = replace(record, scalar_args={})
    without_args = _analysis(session)
    if fixed_format:
        assert record.scalar_args["profile_argument_group_size"] == 128
        assert without_args["cost"] == cost
        assert record.static_traits == {
            "granularity": "token_group_128",
            "scale_encoding": "float32",
            "scale_layout": "mn_major",
        }
    else:
        assert without_args["cost"] is None
        assert "128-wide groups" in without_args["missing_reason"]
    session.ops[0] = replace(
        record, scalar_args={"granularity": "token", "scale_encoding": "float32"}
    )
    _check_missing(session, "128-wide groups")


def test_mla_nope_cost_describes_holders_and_counts_touched_cache_rows():
    from tokenspeed_kernel.ops.attention.prologue.types import (
        LatentKVCache,
        MLAPrologueOutput,
    )

    def reference(*, query, q_pe, latent_cache, cache, rotary=None, expanded=None):
        query[..., -q_pe.shape[-1] :].copy_(q_pe)
        cache.kv_cache[cache.slots, 0] = latent_cache
        return MLAPrologueOutput(query=query, key=None, value=None)

    prologue = _reference(reference, "attention", "mla_prologue", "mla_nope_prologue")
    query = torch.full((2, 3, 8), 42, dtype=torch.bfloat16)
    q_pe = torch.full((2, 3, 2), 0.5, dtype=query.dtype)
    latent = torch.arange(16, dtype=query.dtype).reshape(2, 8)
    cache = LatentKVCache(
        kv_cache=torch.zeros(128, 1, 8, dtype=query.dtype),
        sanitize=False,
        slots=torch.tensor([3, 17]),
        write_mask=None,
    )
    with _record("cache") as session:
        output = prologue(query=query, q_pe=q_pe, latent_cache=latent, cache=cache)
    assert output.query is query
    assert_close(query[..., :6], torch.full_like(query[..., :6], 42))
    assert_close(query[..., 6:], q_pe)
    assert_close(cache.kv_cache[cache.slots, 0], latent)
    # Twelve query-tail elements + sixteen latent elements, plus two int64 slots.
    # The other 126 cache rows and 36 query-prefix elements are untouched.
    _check_cost(session, flops=0, reads=72, writes=56)
    record = session.ops[0]
    assert record.inputs["cache.kv_cache"].shape == (128, 1, 8)
    assert record.outputs["return.query"].shape == (2, 3, 8)
    # Unsupported mask/rotary variants must not silently reuse the NoPE rule.
    for field, message in (
        ("cache.write_mask", "masked write count"),
        ("rotary.cos_sin_cache", "excludes RoPE"),
    ):
        session.ops[0] = replace(
            record, inputs={**record.inputs, field: record.inputs["cache.slots"]}
        )
        _check_missing(session, message)


@pytest.mark.parametrize("paged", [False, True])
def test_mla_cache_copy_cost_counts_only_accessed_rows(paged):
    def scatter(kv_buffer, loc, cache_k_nope, cache_k_rope, *, write_mask):
        values = torch.cat((cache_k_nope, cache_k_rope), dim=-1)
        if write_mask is not None:
            loc, values = loc[write_mask], values[write_mask]
        indices = (loc // 16, loc % 16) if paged else loc
        kv_buffer[indices] = values.to(kv_buffer.dtype)

    def gather(kv_buffer, loc, cache_k_nope, cache_k_rope):
        indices = (loc // 16, loc % 16) if paged else loc
        values = kv_buffer[indices]
        cache_k_nope.copy_(values[..., :6])
        cache_k_rope.copy_(values[..., 6:])

    scatter, gather = (
        _reference(fn, "kvcache", f"mla_{mode}", f"mla_cache_{mode}")
        for fn, mode in ((scatter, "scatter"), (gather, "gather"))
    )
    # Paged storage deliberately has a gap between pages. Neither those gaps
    # nor the 61 untouched cache rows belong in the transfer byte count.
    storage = torch.full(
        (4, 19, 1, 8) if paged else (64, 1, 8), -3, dtype=torch.bfloat16
    )
    cache = storage[:, :16] if paged else storage
    source = torch.arange(24, dtype=torch.float32).reshape(3, 1, 8) / 4
    output = torch.empty_like(source)
    slots = torch.tensor([1, 31, 52])
    indices = (slots // 16, slots % 16) if paged else slots
    expected = storage.clone()
    expected[indices] = source.to(storage.dtype)
    with _record("cache-copy") as session:
        assert (
            scatter(cache, slots, source[..., :6], source[..., 6:], write_mask=None)
            is None
        )
        assert gather(cache, slots, output[..., :6], output[..., 6:]) is None
    assert_close(output, source, rtol=0, atol=0)
    assert_close(storage, expected, rtol=0, atol=0)
    assert all(not record.outputs for record in session.ops)
    _check_cost(session, flops=0, reads=120, writes=48, index=0)
    _check_cost(session, flops=0, reads=72, writes=96, index=1)

    # A real partial write still executes, but its cost must not charge all
    # rows without an explicit snapshot of the mask's values.
    mask = torch.tensor([True, False, True])
    with session.iteration(iter_id=1):
        scatter(
            cache, slots, source[..., :6] + 100, source[..., 6:] + 100, write_mask=mask
        )
    assert_close(cache[indices][1], source[1].to(cache.dtype), rtol=0, atol=0)
    assert_close(
        cache[indices][mask], (source[mask] + 100).to(cache.dtype), rtol=0, atol=0
    )
    _check_missing(session, "masked write count", index=-1)


def _attention_scores(scores, causal):
    if causal:
        qlen, klen = scores.shape[-2:]
        mask = torch.arange(klen)[None, :] > klen - qlen + torch.arange(qlen)[:, None]
        scores.masked_fill_(mask, -torch.inf)
    return scores.softmax(-1).nan_to_num(), scores.logsumexp(-1)


def _check_visible_pairs(outputs, lse, lengths, causal):
    """Zero queries and unit values make LSE the log of the visible key count."""
    row = pairs = 0
    for qlen, klen in lengths:
        for i in range(qlen):
            visible = sum(not causal or j <= klen - qlen + i for j in range(klen))
            pairs += visible
            assert_close(outputs[row], torch.full_like(outputs[row], int(visible > 0)))
            expected = torch.tensor(float(visible)).log().expand(outputs.shape[1])
            assert_close(lse[row], expected)
            row += 1
    assert row == len(outputs)
    return pairs


@pytest.mark.parametrize(
    "query_length,causal", [(1, True), (3, True), (8, True), (3, False)]
)
def test_paged_mla_uses_visible_length_snapshots(query_length, causal):
    def reference(
        q, k_cache, block_table, cache_seqlens, head_dim_v, causal, is_fp8_kvcache=False
    ):
        outputs, normalizers = [], []
        for i, length in enumerate(cache_seqlens.tolist()):
            kv = k_cache[block_table[i]].flatten(0, 2)[:length].float()
            scores = torch.einsum("qhd,kd->hqk", q[i].float(), kv)
            probabilities, lse = _attention_scores(scores, causal)
            outputs.append(
                torch.einsum("hqk,kv->qhv", probabilities, kv[:, :head_dim_v])
            )
            normalizers.append(lse)
        return torch.stack(outputs).to(q.dtype), torch.stack(normalizers)

    decode = _reference(
        reference,
        "attention",
        "mla_decode",
        "flashmla_decode",
        scalar_args=("head_dim_v", "causal", "is_fp8_kvcache"),
        integer_tensor_args=("cache_seqlens",),
    )
    q = torch.zeros(2, query_length, 2, 4, dtype=torch.bfloat16)
    cache = torch.ones(32, 4, 1, 4, dtype=q.dtype)
    table = torch.tensor([[3, 8], [5, 11]], dtype=torch.int32)
    lengths = torch.tensor([2, 5], dtype=torch.int32)
    with _record("paged") as session:
        output, lse = decode(q, cache, table, lengths, head_dim_v=2, causal=causal)
        lengths.fill_(99)  # A later step reuses the same metadata buffer.
    assert session.ops[0].tensor_values["cache_seqlens"] == (2, 5)
    lengths = [(query_length, 2), (query_length, 5)]
    pair_count = _check_visible_pairs(
        output.flatten(0, 1), lse.transpose(-1, -2).flatten(0, 1), lengths, causal
    )
    # Seven logical latent rows, not all 128 allocated rows; V is a key prefix.
    _check_cost(
        session,
        flops=2 * 2 * pair_count * (4 + 2),
        reads=q.numel() * 2 + 7 * 4 * 2 + 3 * 4 + 2 * 4,
        writes=output.numel() * 2 + lse.numel() * 4,
    )
    record = session.ops[0]
    for values, message in (
        (None, "snapshot unavailable"),
        ((2, 9), "visible lengths disagree"),
    ):
        session.ops[0] = replace(record, tensor_values={"cache_seqlens": values})
        _check_missing(session, message)


@pytest.mark.parametrize("causal", [False, True])
def test_varlen_attention_cost_uses_actual_causal_pairs(causal):
    def reference(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        *,
        causal,
        window_size=(-1, -1),
        attention_chunk=0,
    ):
        outputs, normalizers = [], []
        for qs, qe, ks, ke in zip(
            cu_seqlens_q, cu_seqlens_q[1:], cu_seqlens_k, cu_seqlens_k[1:], strict=False
        ):
            key = k[ks:ke].repeat_interleave(2, dim=1).float()
            value = v[ks:ke].repeat_interleave(2, dim=1).float()
            scores = torch.einsum("qhd,khd->hqk", q[qs:qe].float(), key)
            probabilities, lse = _attention_scores(scores, causal)
            outputs.append(torch.einsum("hqk,khd->qhd", probabilities, value))
            normalizers.append(lse)
        return torch.cat(outputs).to(q.dtype), torch.cat(normalizers, dim=1)

    varlen = _reference(
        reference,
        "attention",
        "mha_varlen",
        "attention_varlen",
        scalar_args=("causal", "window_size", "attention_chunk"),
        integer_tensor_args=("cu_seqlens_q", "cu_seqlens_k"),
    )
    q = torch.zeros(4, 4, 4, dtype=torch.bfloat16)
    k = torch.ones(7, 2, 4, dtype=q.dtype)
    v = torch.ones(7, 2, 3, dtype=q.dtype)
    cu_q = torch.tensor([0, 3, 4], dtype=torch.int32)
    cu_k = torch.tensor([0, 2, 7], dtype=torch.int32)
    with _record("varlen") as session:
        out, lse = varlen(q, k, v, cu_q, cu_k, causal=causal)
        cu_q.fill_(99)
        cu_k.fill_(99)
    pairs = _check_visible_pairs(out, lse.T, ((3, 2), (1, 5)), causal)
    _check_cost(
        session,
        flops=2 * 4 * pairs * (4 + 3),
        reads=(q.numel() + k.numel() + v.numel()) * 2 + 24,
        writes=out.numel() * 2 + lse.numel() * 4,
    )
    record = session.ops[0]
    used_desc = replace(record.inputs["cu_seqlens_k"], shape=(2,), logical_bytes=8)
    session.ops[0] = replace(
        record,
        inputs={**record.inputs, "seqused_k": used_desc},
        tensor_values={**record.tensor_values, "seqused_k": (1, 3)},
    )
    used_cost = _analysis(session)["cost"]
    assert used_cost["useful_flops"] == 2 * 4 * (4 if causal else 6) * (4 + 3)
    live_kv_rows = 1 + 3
    assert (
        used_cost["logical_read_bytes"]
        == (q.numel() + live_kv_rows * 2 * (4 + 3)) * 2 + 24 + 8
    )
    with_lengths = session.ops[0]
    for values in (None, (3, 3)):
        session.ops[0] = replace(
            with_lengths,
            tensor_values={**record.tensor_values, "seqused_k": values},
        )
        _check_missing(session, "seqused_k live lengths")
    for lengths, reason in ((None, "snapshot unavailable"), ((0, 5, 4), "partition")):
        session.ops[0] = replace(
            record, tensor_values={**record.tensor_values, "cu_seqlens_q": lengths}
        )
        _check_missing(session, reason)
    session.ops[0] = replace(
        record, scalar_args={**record.scalar_args, "window_size": (1, 0)}
    )
    _check_missing(session, "native attention only")


@pytest.mark.parametrize("inplace", [False, True])
def test_attention_merge_cost_counts_boundary_io(inplace):
    def merge(out_a, lse_a, out_b, lse_b, *, inplace):
        lse = torch.logaddexp(lse_a, lse_b)
        output = (
            out_a.float() * (lse_a - lse).exp()[..., None]
            + out_b.float() * (lse_b - lse).exp()[..., None]
        ).to(out_a.dtype)
        if inplace:
            return out_a.copy_(output), lse_a.copy_(lse)
        return output, lse

    merge_op = _reference(
        merge, "attention", "attn_merge_state", "attention_merge_state"
    )
    out_a = torch.arange(24, dtype=torch.bfloat16).reshape(2, 3, 4)
    out_b = out_a.flip(-1)
    lse_a = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    lse_b = -lse_a
    logits = torch.stack((lse_a, lse_b))
    weights = logits.softmax(0)
    expected = (
        out_a.float() * weights[0, ..., None] + out_b.float() * weights[1, ..., None]
    ).to(out_a.dtype)
    expected_lse = logits.logsumexp(0)
    with _record("merge") as session:
        output, lse = merge_op(out_a, lse_a, out_b, lse_b, inplace=inplace)
    assert_close(output, expected)
    assert_close(lse, expected_lse)
    assert (output is out_a) is inplace and (lse is lse_a) is inplace
    # Both BF16 values and FP32 LSEs.
    cost = _check_cost(session, flops=72, reads=144, writes=72)
    assert cost["executed_flops"] is None
    record = session.ops[0]
    session.ops[0] = _cuda_descriptors(record)
    assert _analysis(session)["cost"]["compute_type"] == "fp32_simt"
    session.ops[0] = _with_input(record, "lse_b", dtype="torch.bfloat16")
    _check_missing(session, "FP32")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_registered_causal_conv_cost_counts_packed_channels_and_used_state(
    weight_dtype,
):
    from tokenspeed_kernel.ops.attention.gdn._triton.causal_conv1d_metadata import (
        build_causal_conv1d_prefill_metadata,
    )
    from tokenspeed_kernel.ops.conv.triton import triton_causal_conv1d_prefill

    channels, tokens, width = 96, 12, 4
    x = torch.full((tokens, channels), 2.0, device="cuda", dtype=torch.bfloat16).T
    weight = torch.ones((channels, width), device="cuda", dtype=weight_dtype)
    state = torch.ones((8, channels, width - 1), device="cuda", dtype=torch.bfloat16)
    boundaries = torch.tensor([0, 5, 12], device="cuda", dtype=torch.int32)
    metadata = build_causal_conv1d_prefill_metadata(boundaries, torch.tensor([5, 7]), 8)
    with _record("conv") as session:
        output = triton_causal_conv1d_prefill(
            x,
            weight,
            None,
            state,
            boundaries,
            cache_indices=torch.tensor([2, 5], device="cuda", dtype=torch.int32),
            has_initial_state=torch.ones(2, device="cuda", dtype=torch.bool),
            activation=None,
            prefill_metadata=metadata,
        )
    expected = torch.tensor([5, 6, 7, 8, 8, 5, 6, 7, 8, 8, 8, 8], dtype=output.dtype)
    assert_close(output.cpu(), expected.expand(channels, -1))
    assert_close(
        state[[2, 5]].cpu(), torch.full((2, channels, 3), 2.0, dtype=state.dtype)
    )
    # Only two state rows are accessed, although eight rows are allocated.
    state_bytes = 2 * channels * (width - 1) * 2
    reads = x.numel() * 2 + weight.numel() * weight.element_size() + state_bytes
    writes = output.numel() * 2 + state_bytes
    timing = ScopeTiming(
        trace_label=session.ops[0].trace_label,
        start_timestamp=0,
        end_timestamp=1000,
        gpu_duration_ns=1000,
    )
    hardware = HardwareProfile(
        "test",
        {"fp32_simt": 1e12, "bf16_tensor": 10e12},
        1e12,
        "synthetic peaks for normalization validation",
    )
    total = reads + writes
    for policy, expected_bytes in (("unavailable", None), ("logical_io_once", total)):
        report = _report(session, policy)
        cost = report["analysis"]["ops"][0]["cost"]
        assert cost["useful_flops"] == 2 * tokens * channels * width
        assert cost["logical_read_bytes"] == reads
        assert cost["logical_write_bytes"] == writes
        assert cost["estimated_hbm_bytes"] == expected_bytes
        assert cost["compute_type"] == "fp32_simt"
        row = analyze_utilization(report, [timing], hardware)[0]
        assert row["mfu"] == pytest.approx(cost["useful_flops"] / 1e6)
        assert "MFU=N/A" not in row["nvtx_label"]
        if expected_bytes is None:
            assert row["estimated_mbu"] is None
        else:
            assert row["estimated_mbu"] == pytest.approx(expected_bytes / 1e6)
        missing = analyze_utilization(
            report,
            [timing],
            replace(hardware, compute_flops_per_second={"bf16_tensor": 10e12}),
        )[0]
        assert missing["mfu"] is None
        assert missing["mfu_missing_reason"] == "peak unavailable for fp32_simt"


def test_gated_delta_cost_counts_recurrence_and_returned_state():
    def scan(q, k, v, g, initial_state):
        state = initial_state[0].clone()
        outputs = []
        for qt, kt, vt, gt in zip(q, k, v, g, strict=True):
            state = state * gt[:, None, :]
            correction = vt - torch.einsum("hvk,hk->hv", state, kt)
            state = state + correction[:, :, None] * kt[:, None, :]
            outputs.append(torch.einsum("hvk,hk->hv", state, qt))
        return torch.stack(outputs), state.unsqueeze(0)

    delta = _reference(scan, "attention", "delta", "gated_delta_prefill")
    q = torch.full((4, 2, 3), 0.1)
    k, g = torch.full_like(q, 0.2), torch.full_like(q, 0.9)
    v = torch.ones(4, 2, 5)
    initial_state = torch.zeros(1, 2, 5, 3)
    with _record("delta") as session:
        output, final_state = delta(q, k, v, g, initial_state)
    first, state = scan(q[:2], k[:2], v[:2], g[:2], initial_state)
    second, split_final = scan(q[2:], k[2:], v[2:], g[2:], state)
    assert_close(output, torch.cat((first, second)))
    assert_close(final_state, split_final)
    cost = _check_cost(session, flops=880, reads=568, writes=280)
    assert cost["executed_flops"] is None


def _timings(records, duration):
    return [
        ScopeTiming(
            r.trace_label, r.cpu_start_ns, r.cpu_start_ns + r.cpu_duration_ns, duration
        )
        for r in records
    ]


@pytest.fixture
def fixture(fresh_registry):
    @register_kernel(
        "gemm",
        "mm",
        name="utilization_mm",
        solution="reference",
        signatures=frozenset(),
        profile=OpProfile(cost_rule="mm"),
    )
    def mm(a, b):
        return a @ b

    class Layer:
        @profiled(level="layer")
        def forward(self):
            return mm(torch.ones(2, 3), torch.ones(3, 4))

    layer = Layer()
    session = ProfileSession(run_id="test", model_id="test", rank=0, backend="none")
    session.bind_layer(layer, layer_id=7)
    with session.iteration(iter_id=0):
        layer.forward()
        layer.forward()
    costs = CostRegistry()
    dense = DenseMatmulCost(lhs="a", rhs="b", output="return")
    costs.register(
        "mm",
        lambda op: replace(
            dense(op), compute_type="synthetic", estimated_hbm_bytes=104
        ),
    )
    timings = _timings(session.ops, 100_000_000) + _timings(session.layers, 200_000_000)
    hardware = HardwareProfile("test", {"synthetic": 1000}, 1000, "analytical fixture")
    return session, costs, timings, hardware, layer


@pytest.fixture
def analysis_inputs(fixture):
    session, costs, timings, hardware, _ = fixture
    return session.report(costs=costs), timings, hardware


def test_metrics_match_analytical_reference_and_repeated_calls(analysis_inputs):
    report, timings, hardware = analysis_inputs
    rows = analyze_utilization(report, timings, hardware)
    assert len(rows) == 4
    ops = [r for r in rows if r["kind"] == "op"]
    layers = [r for r in rows if r["kind"] == "layer"]
    for group, flops, bandwidth, mfu, mbu in (
        (ops, 480, 1040, 0.48, 1.04),
        (layers, 240, 520, 0.24, 0.52),
    ):
        for row in group:
            assert row["useful_flops_per_second"] == pytest.approx(flops)
            assert row["estimated_hbm_bytes_per_second"] == pytest.approx(bandwidth)
            assert row["mfu"] == pytest.approx(mfu)
            assert row["estimated_mbu"] == pytest.approx(mbu)
            assert f"MFU={mfu:.2%} Est.MBU(HBM)={mbu:.2%}" in row["nvtx_label"]
    for row in layers:
        assert row["op_count"] == 1
        assert "AI=0.4615 FLOP/B | roofline=HBM" in row["nvtx_label"]
    assert [r["occurrence"] for r in layers] == [0, 1]


def test_nested_layer_counts_each_descendant_op_once(fixture):
    session, costs, _, hardware, child = fixture

    class Parent:
        @profiled(level="layer")
        def forward(self):
            child.forward()
            return child.forward()

    parent = Parent()
    session.bind_layer(parent, layer_id=0)
    with session.iteration(iter_id=1):
        parent.forward()
    timings = _timings([*session.ops, *session.layers], 400_000_000)
    rows = analyze_utilization(session.report(costs=costs), timings, hardware)
    row = next(r for r in rows if r["kind"] == "layer" and r["layer_id"] == 0)
    assert row["op_count"] == row["covered_op_count"] == 2
    assert row["useful_flops"] == 96
    assert row["mfu"] == pytest.approx(0.24)


def test_torch_trace_projects_only_correlated_device_work(analysis_inputs):
    report, _, hardware = analysis_inputs
    report["layers"][1]["layer_id"] = None

    def event(cat, name, start, duration, correlation=None, tid=5):
        return {
            "cat": cat,
            "name": name,
            "ts": start,
            "dur": duration,
            "pid": 1,
            "tid": tid,
            "ph": "X",
            "args": {"correlation": correlation},
        }

    op, other = report["ops"]
    layer, model = report["layers"]
    events = [
        event("user_annotation", model["trace_label"], 0, 50),
        event("user_annotation", layer["trace_label"], 1, 20),
        event("user_annotation", op["trace_label"], 2, 17),
        event("user_annotation", other["trace_label"], 23, 22),
        event("user_annotation", "Profiler integer metadata D2H", 1.1, 0.8),
        event("cuda_runtime", "cudaMemcpyAsync", 1.2, 0.1, 10),
        event("gpu_memcpy", "DtoH", 50, 30, 10),
        event("cuda_driver", "cuLaunchKernel", 3, 1, 11),
        event("cuda_runtime", "cudaMemsetAsync", 7, 1, 12),
        event("cuda_driver", "cuLaunchKernel", 26, 1, 13),
        event("cuda_driver", "other thread", 11, 1, 14, tid=8),
        event("kernel", "gemm", 100, 5, 11),
        event("gpu_memset", "memset", 108, 2, 12),
        event("kernel", "gemm", 150, 7, 13),
        event("kernel", "unrelated", 300, 500, 14),
    ]
    trace = annotate_torch_trace(report, {"traceEvents": events}, hardware)
    projected = trace["traceEvents"][len(events) :]
    assert [(e["tid"], e["dur"]) for e in projected] == [
        ("Op", 10),
        ("Op", 7),
        ("Layer", 10),
        ("Model", 57),
    ]
    assert all("AI=" in e["name"] and "roofline=HBM" in e["name"] for e in projected)
    for item in projected:
        a = item["args"]
        assert a["mfu"] is not None and a["estimated_mbu"] is not None
        assert a["gpu_duration_ns"] == item["dur"] * 1000
        assert a["useful_flops"] > 0 and a["estimated_hbm_bytes"] > 0
        assert (
            a["arithmetic_intensity_flops_per_byte"] > 0
            and "roofline=HBM" in a["roofline"]
        )
    assert trace["tokenspeed"]["scopes"][-1]["useful_flops"] == 96
    no_gpu = annotate_torch_trace(report, {"traceEvents": events[:4]}, hardware)
    assert all(row["mfu"] is None for row in no_gpu["tokenspeed"]["scopes"])
    assert no_gpu["traceEvents"] == events[:4]


def _check_no_metrics(row):
    assert row["mfu"] is None and row["estimated_mbu"] is None
    assert row["useful_flops_per_second"] is None
    assert row["estimated_hbm_bytes_per_second"] is None


def test_missing_cost_is_unavailable_and_has_reason(fixture):
    session, _, timings, hardware, _ = fixture
    rows = analyze_utilization(session.report(costs=CostRegistry()), timings, hardware)
    for row in rows:
        _check_no_metrics(row)
        assert row["covered_op_count"] == 0
        assert "cost rule unavailable" in row["mfu_missing_reason"]
        if row["kind"] == "op":
            assert "MFU=N/A Est.MBU(HBM)=N/A" in row["nvtx_label"]
        else:
            assert row["nvtx_label"].startswith(
                f"L{row['layer_id']} | MFU=N/A Est.MBU(HBM)=N/A"
            )
            assert "roofline=N/A" in row["nvtx_label"]


def test_missing_peaks_and_hbm_estimates_are_independent(analysis_inputs):
    report, timings, hardware = analysis_inputs
    rows = analyze_utilization(
        report, timings, replace(hardware, compute_flops_per_second={})
    )
    assert rows[0]["mfu"] is None and rows[0]["estimated_mbu"] is not None
    rows = analyze_utilization(
        report,
        timings,
        replace(hardware, compute_flops_per_second={}, hbm_bytes_per_second=None),
    )
    assert rows[0]["mfu"] is None and rows[0]["estimated_mbu"] is None
    assert rows[0]["useful_flops_per_second"] == pytest.approx(480)
    assert rows[0]["estimated_hbm_bytes_per_second"] == pytest.approx(1040)
    report["analysis"]["ops"][0]["cost"]["estimated_hbm_bytes"] = None
    rows = analyze_utilization(report, timings, hardware)
    assert rows[0]["mfu"] is not None and rows[0]["estimated_mbu"] is None
    assert rows[0]["useful_flops_per_second"] == pytest.approx(480)
    assert rows[0]["estimated_hbm_bytes_per_second"] is None
    assert rows[0]["mbu_missing_reason"] == "HBM traffic estimate unavailable"


def test_unqualified_device_time_invalidates_parent_utilization(analysis_inputs):
    report, timings, hardware = analysis_inputs
    timings[0] = replace(timings[0], unavailable_reason="different CUDA device")
    rows = analyze_utilization(report, timings, hardware)
    for row in (rows[0], rows[2]):
        _check_no_metrics(row)
        assert "different CUDA device" in row["mfu_missing_reason"]
    assert rows[1]["mfu"] is not None


def _extend_layer(timings, label):
    end = max(t.end_timestamp for t in timings)
    return [
        replace(t, end_timestamp=end) if t.trace_label == label else t for t in timings
    ]


@pytest.mark.parametrize("other_flops", [48, 0])
def test_layer_normalizes_only_nonzero_compute_types(analysis_inputs, other_flops):
    report, timings, hardware = analysis_inputs
    other_cost = report["analysis"]["ops"][1]["cost"]
    other_cost["useful_flops"] = other_flops
    other_cost["compute_type"] = "other" if other_flops else None
    # A parent layer encloses both ops; its own event window is the denominator.
    label = report["layers"][0]["trace_label"]
    timings = _extend_layer(timings, label)
    hardware = replace(
        hardware, compute_flops_per_second={"synthetic": 1000, "other": 2000}
    )
    rows = analyze_utilization(report, timings, hardware)
    row = next(r for r in rows if r["trace_label"] == label)
    assert row["estimated_mbu"] == pytest.approx(1.04)
    expected = {"synthetic": 0.24}
    if other_flops:
        expected["other"] = 0.12
    total = sum(expected.values())
    assert row["mfu_by_compute_type"] == pytest.approx(expected)
    assert row["mfu"] == pytest.approx(total)
    assert row["mfu_missing_reason"] is None
    if other_flops:
        assert row["mfu_total"] == pytest.approx(total)
        assert row["mfu_total_missing_reason"] is None


@pytest.mark.parametrize("duration", [0, -1, float("nan"), float("inf")])
def test_invalid_device_time_never_uses_cpu_time(analysis_inputs, duration):
    report, timings, hardware = analysis_inputs
    timings[0] = replace(timings[0], gpu_duration_ns=duration)
    row = analyze_utilization(report, timings, hardware)[0]
    _check_no_metrics(row)
    assert "GPU duration unavailable" in row["mfu_missing_reason"]


def test_attribution_gaps_and_duplicate_timings_are_rejected(analysis_inputs):
    report, timings, hardware = analysis_inputs
    with pytest.raises(ValueError, match="exactly one timing"):
        analyze_utilization(report, timings[1:], hardware)
    with pytest.raises(ValueError, match="Duplicate"):
        analyze_utilization(report, timings + timings[:1], hardware)


@pytest.mark.parametrize("failed", [True, False])
def test_invalid_layer_does_not_report_throughput_or_utilization(
    analysis_inputs, failed
):
    report, timings, hardware = analysis_inputs
    if failed:
        report["layers"][0]["error"] = "RuntimeError"
        reason = "layer failed: RuntimeError"
    else:
        reason = "unqualified layer timing"
        timings[2] = replace(timings[2], unavailable_reason=reason)
    rows = analyze_utilization(report, timings, hardware)
    row = next(r for r in rows if r["kind"] == "layer")
    _check_no_metrics(row)
    assert row["mfu_missing_reason"] == reason


@pytest.mark.parametrize("suffix", [".json", ".yaml", ".yml"])
def test_hardware_file_formats_preserve_metrics(analysis_inputs, tmp_path, suffix):
    if suffix != ".json":
        pytest.importorskip("yaml", reason="YAML profiles require the profiling extra")
    report, timings, hardware = analysis_inputs
    path = tmp_path / f"hardware{suffix}"
    path.write_text(
        json.dumps(asdict(hardware))
        if suffix == ".json"
        else """# Peaks use FLOP/s and byte/s, not TFLOP/s or GB/s.
name: test
compute_flops_per_second:
  synthetic: 1.0e+3
hbm_bytes_per_second: 1000
source: analytical fixture
"""
    )
    loaded = HardwareProfile.from_file(path)
    assert loaded == hardware
    assert analyze_utilization(report, timings, loaded) == analyze_utilization(
        report, timings, hardware
    )
    if suffix == ".json":
        assert HardwareProfile.from_json(path) == loaded
    unknown = replace(hardware, compute_flops_per_second={}, hbm_bytes_per_second=None)
    path.write_text(json.dumps(asdict(unknown)))  # JSON is also valid YAML.
    loaded = HardwareProfile.from_file(path)
    assert loaded == unknown
    rows = analyze_utilization(report, timings, loaded)
    assert rows[0]["mfu"] is None and rows[0]["estimated_mbu"] is None
    assert rows[0]["useful_flops_per_second"] == pytest.approx(480)
    path.write_text("[]")
    with pytest.raises(ValueError, match="must be a mapping"):
        HardwareProfile.from_file(path)


@pytest.mark.parametrize("peak", [0, -1, float("nan"), float("inf"), True, "1e12"])
def test_invalid_hardware_peaks_rejected(peak):
    with pytest.raises(ValueError, match="finite and positive"):
        HardwareProfile("test", {"type": peak}, 1000, "test")
    with pytest.raises(ValueError, match="finite and positive"):
        HardwareProfile("test", {}, peak, "test")


@pytest.mark.parametrize(
    "kind,source,role,total,bus",
    [
        ("all_reduce_sum", "input", "a", 24, 24),
        ("reduce_scatter_sum", "input", "a", 24, 12),
        ("all_gather", "output", "return", 32, 16),
    ],
)
@pytest.mark.parametrize("fused_compute", [False, True])
def test_collective_bytes_and_busbw(
    fixture, kind, source, role, total, bus, fused_compute
):
    session, _, timings, hardware, _ = fixture
    # Reuse real tensor metadata to check the offline full-array role and units.
    rule = CollectiveCost(kind, role, source, 2, "tp")
    cost = rule(session.ops[0])
    assert cost.communication.total_bytes == total  # dtype size is already included.
    assert cost.communication.bus_bytes == bus
    expected = 448 if kind == "all_reduce_sum" else 224
    assert CollectiveTraffic(kind, 256, 8, "tp").bus_bytes == expected
    costs = CostRegistry()
    # Fused ops carry both communication traffic and useful compute FLOPs.
    costs.register(
        "mm",
        lambda op: replace(
            rule(op),
            useful_flops=48 if fused_compute else 0,
            compute_type="synthetic" if fused_compute else None,
        ),
    )
    row = analyze_utilization(session.report(costs=costs), timings, hardware)[0]
    assert row["busbw_bytes_per_second"] == pytest.approx(bus / 0.1)
    assert row["algbw_bytes_per_second"] == pytest.approx(total / 0.1)
    assert row["estimated_mbu"] is None
    label = row["nvtx_label"]
    assert "Est.MBU(HBM)=N/A" in label
    if fused_compute:
        assert row["mfu"] == pytest.approx(48 / (1000 * 0.1))
        assert "MFU=48.00%" in label
    else:
        assert row["mfu"] == row["mfu_total"] == 0
        assert row["mfu_missing_reason"] is None
        assert "MFU=" not in label
    assert "commAlgBW=" in label
    assert "commBusBW=" in label
    heading = label.split(" | ")
    assert heading[:2] == [session.ops[0].op_name, "Est.CommBWUtil=N/A"]
    assert heading[2].startswith("GPU=") and heading[2].endswith("us")
    assert float(heading[2][4:-2]) == 100000
    assert (
        label.index("Est.CommBWUtil=")
        < label.index("Est.MBU(HBM)=")
        < label.index("commAlgBW=")
    )
    assert "comm util N/A:" in label


def _comm_member(tx, rx, util, cap, ranks=(0, 1)):
    return {
        "collective_count": 1,
        "communication_capacity": cap,
        "communication_observation": {"comm_ranks": ranks},
        "estimated_comm_utilization": util,
        "estimated_comm_tx_payload_bytes": tx,
        "estimated_comm_rx_payload_bytes": rx,
    }


def _agg_base():
    return {
        "busbw_missing_reason": None,
        "comm_unavailable_reason": None,
        "estimated_comm_utilization": None,
    }


def test_parent_communication_uses_its_own_gpu_span_and_one_direction():
    cap = {"bytes_per_second": 1000}
    op = _comm_member(80, 20, 0.8, cap, [0, 1])
    reverse = _comm_member(20, 80, 0.8, cap, [0, 1])
    # Each op takes 100ms. The layer also includes 200ms of other work.
    layer, model = _agg_base(), _agg_base()
    _aggregate_communication(layer, [op, reverse], 400_000_000)
    _aggregate_communication(model, [op, reverse], 500_000_000)
    assert layer["estimated_comm_utilization"] == pytest.approx(0.25)
    assert model["estimated_comm_utilization"] == pytest.approx(0.20)
    assert model["communication_bottleneck_direction"] == "tx_and_rx"
    missing = {**model, "estimated_comm_utilization": None}
    _aggregate_communication(
        missing, [op, {**reverse, "estimated_comm_utilization": None}], 500_000_000
    )
    assert missing["estimated_comm_utilization"] is None


def test_layer_busbw_window_and_unavailable_results(fixture):
    session, costs, timings, hardware, _ = fixture
    report = session.report(costs=costs)
    report["analysis"]["ops"][0]["cost"] = asdict(
        CollectiveCost("all_reduce_sum", "a", "input", 2, "tp")(session.ops[0])
    )
    timings = _extend_layer(timings, session.layers[0].trace_label)
    rows = analyze_utilization(report, timings, hardware)
    assert rows[0]["busbw_bytes_per_second"] == pytest.approx(24 / 0.1)
    assert rows[2]["busbw_bytes_per_second"] == pytest.approx(24 / 0.2)
    assert rows[2]["mfu"] == pytest.approx(48 / (1000 * 0.2))
    invalid = [replace(timings[0], gpu_duration_ns=0), *timings[1:]]
    invalid_op = analyze_utilization(report, invalid, hardware)[0]
    assert invalid_op["busbw_bytes_per_second"] is None
    report["layers"][0]["error"] = "failed"
    failed_layer = analyze_utilization(report, timings, hardware)[2]
    assert failed_layer["busbw_bytes_per_second"] is None
    report["layers"][0]["error"] = None
    saved = report["analysis"]["ops"][1]["cost"]
    report["analysis"]["ops"][1].update(cost=None, missing_reason="unknown")
    row = analyze_utilization(report, timings, hardware)[2]
    assert row["busbw_bytes_per_second"] is None
    assert "incomplete cost coverage" in row["busbw_missing_reason"]
    report["analysis"]["ops"][1]["cost"] = saved
    saved["communication"] = asdict(CollectiveTraffic("all_reduce_sum", 32, 2, "dp"))
    row = analyze_utilization(report, timings, hardware)[2]
    assert row["busbw_bytes_per_second"] is None
    assert "mixed communication groups" in row["busbw_missing_reason"]
    assert CollectiveTraffic("all_reduce_sum", 64, 1, "one").bus_bytes == 0
    with pytest.raises(ValueError, match="positive integer"):
        CollectiveTraffic("all_reduce_sum", 64, 0, "empty")


def test_attention_cost_uses_query_heads_and_causal_pairs():
    def attention(q, k, v, *, attn_mask):
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, enable_gqa=True
        )

    wrapped = _reference(attention, "attention", "gqa", "attention")
    session = ProfileSession(
        run_id="attention", model_id="test", rank=0, backend="none"
    )
    cases = (
        (4, 4, "full", 16),
        (4, 4, "causal_lower_right", 10),
        (1, 8, "causal_lower_right", 8),
        (2, 5, "causal_lower_right", 9),
        (5, 2, "causal_lower_right", 3),
        (2, 5, "causal_upper_left", 3),
        (5, 2, "causal_upper_left", 9),
    )
    for iter_id, (query_length, kv_length, mask, pairs) in enumerate(cases):
        attn_mask = None
        if mask != "full":
            offset = kv_length - query_length if mask == "causal_lower_right" else 0
            attn_mask = (
                torch.arange(kv_length)[None, :]
                <= torch.arange(query_length)[:, None] + offset
            )
            assert attn_mask.sum().item() == pairs
        with session.iteration(iter_id=iter_id):
            wrapped(
                torch.randn(2, 4, query_length, 3),
                torch.randn(2, 2, kv_length, 3),
                torch.randn(2, 2, kv_length, 5),
                attn_mask=attn_mask,
            )
        rule = AttentionMatmulCost(q="q", k="k", v="v", output="return", mask=mask)
        cost = rule(session.ops[-1])
        assert cost.useful_flops == 2 * 2 * 4 * pairs * (3 + 5)
        assert cost.executed_flops is None and cost.estimated_hbm_bytes is None


# --- Cost contracts ---


def description(shape, size=2, dtype="torch.bfloat16", device="cuda:0"):
    stride = tuple(prod(shape[i + 1 :]) for i in range(len(shape)))
    return TensorDescription(tuple(shape), dtype, stride, device, prod(shape) * size)


def _i32(shape):
    return description(shape, 4, "torch.int32")


def _f32(shape):
    return description(shape, 4, "torch.float32")


def _fp8(shape):
    return description(shape, 1, "torch.float8_e4m3fn")


def _u8(shape):
    return description(shape, 1, "torch.uint8")


def record(
    inputs, output=None, metadata=None, values=None, rule=None, *, outputs=None, **kw
):
    if outputs is None:
        outputs = {} if output is None else {"return": output}
    base = dict(
        iter_id=0,
        layer_id=None,
        occurrence=None,
        inner_id=0,
        op_name="diagnostic.op",
        implementation="diagnostic_wrapper",
        cpu_start_ns=0,
        cpu_duration_ns=100,
        error=None,
        trace_label="fixture",
    )
    base.update(kw)
    return OpRecord(
        **base,
        cost_rule=rule,
        inputs=inputs,
        outputs=outputs,
        scalar_args=metadata or {},
        tensor_values=values or {},
    )


def _contract_args(kernel_name, compute_type, contract_id, *, as_list=True):
    seq = list if as_list else tuple
    args = {
        "selected_compute_type": compute_type,
        "selected_engine_contract_id": contract_id,
        "selected_kernel_names": seq([kernel_name]),
        "selected_compute_types": seq([compute_type]),
        "selected_engine_contract_ids": seq([contract_id]),
    }
    if as_list:
        args.update(selected_kernel_name=kernel_name, selected_solution="triton")
    else:
        args["selected_solutions"] = ("triton",)
    return args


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
        "page_table": _i32((rows, 16)),
        "cache_seqlens": _i32((rows,)),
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
        mla_cache_policy="logical_request_once",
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
        "diagnostic_mla_decode",
    )


def _check_contract_cost(cost, flops, reads, writes):
    assert cost.useful_flops == flops
    assert cost.logical_read_bytes == reads
    assert cost.logical_write_bytes == writes
    assert cost.estimated_hbm_bytes == reads + writes
    assert cost.executed_flops is None and cost.compute_type is None


def test_mla_layouts_share_useful_flops_and_request_union_not_metadata_rows():
    # Same 1060 causal pairs and 136 KV rows, but one vs eight metadata rows.
    axis, flat = (
        diagnostic_mla_decode_cost(mla_record(layout))
        for layout in ("query_axis", "flattened")
    )
    for cost, reads in ((axis, 230416), (flat, 230528)):
        _check_contract_cost(cost, 18452480, reads, 65536)
        assert cost.rule == "diagnostic_mla_decode"
    assert flat.logical_read_bytes - axis.logical_read_bytes == (8 - 1) * (4 + 3 * 4)
    advanced = diagnostic_mla_decode_cost(mla_record("flattened", final=137))
    assert advanced.useful_flops - flat.useful_flops == 2 * 8 * (576 + 512) * 8


@pytest.mark.parametrize(
    "scalar_upd,val_upd",
    [
        ({}, {"cache_seqlens": None}),
        ({}, {"cache_seqlens": (136,) * 8}),
        ({"mla_row_query_positions": ...}, {}),
        ({"mla_dcp_size": 2}, {}),
        ({"mla_cache_policy": "implicit_sharing"}, {}),
    ],
    ids=["missing", "wrong_lengths", "wrong_mapping", "dcp", "policy"],
)
def test_mla_missing_or_incompatible_live_metadata_is_unavailable(scalar_upd, val_upd):
    op = mla_record("flattened")
    metadata, values = dict(op.scalar_args), {**op.tensor_values, **val_upd}
    for k, v in scalar_upd.items():
        if v is ...:
            metadata.pop(k)
        else:
            metadata[k] = v
    with pytest.raises(ValueError):
        diagnostic_mla_decode_cost(
            replace(op, scalar_args=metadata, tensor_values=values)
        )


def _portable_mla(layout):
    op = mla_record(layout)
    return replace(
        op,
        scalar_args={
            **op.scalar_args,
            **_contract_args(_MLA_NAME, "fp32_simt", _MLA_CONTRACT, as_list=False),
        },
    )


def test_mla_only_exact_single_leaf_contract_selects_fp32_simt():
    op = _portable_mla("flattened")
    assert diagnostic_mla_decode_cost(op).compute_type == "fp32_simt"
    for change in (
        {"selected_kernel_names": ("diagnostic_mla_decode",)},
        {"selected_kernel_names": (_MLA_NAME, "torch.bmm")},
        {"selected_engine_contract_id": None},
        {"selected_kernel_names": None},
        {"selected_compute_types": (None,)},
        {"selected_solutions": ("unknown",)},
    ):
        assert (
            diagnostic_mla_decode_cost(
                replace(op, scalar_args={**op.scalar_args, **change})
            ).compute_type
            is None
        )


def test_portable_contract_cannot_normalize_an_unsupported_query_axis_width():
    assert diagnostic_mla_decode_cost(_portable_mla("query_axis")).compute_type is None


def _fp8_experts(
    routes=((2, 7), (2, 3)),
    *,
    hidden=4,
    useful=6,
    allocated=8,
    experts=2,
    ep_size=4,
    rank=1,
    groups=1,
    block=4,
):
    rows, topk = len(routes), len(routes[0])
    h_blocks, i_blocks = hidden // block, allocated // block
    inputs = dict(
        hidden_states=description((rows, hidden)),
        routes=_i32((rows * topk,)),
        weights=_f32((rows, topk)),
        w13=_fp8((experts, 2 * allocated, hidden)),
        w2=_fp8((experts, hidden, allocated)),
        scale13=_f32((experts, 2 * i_blocks, h_blocks)),
        scale2=_f32((experts, h_blocks, i_blocks)),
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
        "diagnostic_grouped_experts",
    )


expert_record = _fp8_experts


@pytest.mark.parametrize(
    "routes,flops,reads",
    [(((2, 7), (2, 3)), 432, 288), (((0, 7), (0, 7)), 0, 48)],
)
def test_expert_instances_unique_weights_and_actual_scales_match_known_cost(
    routes, flops, reads
):
    op = expert_record(routes)
    cost = diagnostic_grouped_experts_cost(op)
    # Repeated routes count three products but read each of two local experts
    # once. The empty owner still reads the 48-byte input/route boundary.
    _check_contract_cost(cost, flops, reads, 16)


def test_missing_scales_leave_useful_flops_known_and_mbu_unavailable():
    op = expert_record()
    known = diagnostic_grouped_experts_cost(op)
    missing = diagnostic_grouped_experts_cost(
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
        diagnostic_grouped_experts_cost(
            replace(op, scalar_args={**op.scalar_args, **change})
        )


def test_missing_current_routes_are_not_replaced_by_expected_balance():
    op = expert_record()
    with pytest.raises(ValueError, match="Actual per-call routing IDs unavailable"):
        diagnostic_grouped_experts_cost(replace(op, tensor_values={"routes": None}))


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
    result = _analyze_op(op, diagnostic_grouped_experts_cost, "fp8_e4m3_tensor")
    assert result["useful_flops"] == 432
    assert result["estimated_mbu"] is not None
    assert result["mfu"] is None and result["mfu_total"] is None
    assert "no proven compute type" in result["mfu_missing_reason"]


@pytest.mark.parametrize("layout,width", [("query_axis", 1), ("flattened", 8)])
def test_native_mla_adapter_uses_actual_lengths_and_matches_known_cost(layout, width):
    fixture = mla_record(layout, width=width)
    geometry = dict(logical_batch=1, query_width=width, attention_tp_size=8, dcp_size=1)
    common = {k: v for k, v in fixture.scalar_args.items() if not k.startswith("mla_")}
    op = replace(fixture, cost_rule=None, scalar_args={**common, **geometry})
    evaluate = partial(mla_decode_cost, hbm_policy="logical_io_once")
    cost = evaluate(op)
    # Width 1 attends 136 KV rows; width 8 attends 129+...+136.
    # KV bytes are the 136-row request union, with metadata per actual row.
    expected = {
        "query_axis": (2367488, 165904, 8192),
        "flattened": (18452480, 230528, 65536),
    }[layout]
    _check_contract_cost(cost, *expected)
    with pytest.raises(ValueError, match="Actual per-call"):
        evaluate(replace(op, tensor_values={}))
    with pytest.raises(ValueError, match="geometry"):
        evaluate(replace(op, scalar_args={**op.scalar_args, "logical_batch": None}))


def test_native_expert_adapter_keeps_route_instances_unique_weights_and_prepadding_size():
    fixture = expert_record()
    inp = fixture.inputs
    op = record(
        {
            "hidden_states": inp["hidden_states"],
            "topk_output.topk_ids": _i32((2, 2)),
            "topk_output.topk_weights": inp["weights"],
            "self.w13_weight": inp["w13"],
            "self.w2_weight": inp["w2"],
            "self.w13_weight_scale_inv": inp["scale13"],
            "self.w2_weight_scale_inv": inp["scale2"],
        },
        fixture.outputs["return"],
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
        {"topk_output.topk_ids": fixture.tensor_values["routes"]},
    )
    evaluate = partial(grouped_expert_cost, hbm_policy="logical_io_once")
    cost = evaluate(op)
    # Three local route instances, two unique local weights/scales: F=432;
    # R=16 hidden +16 IDs +16 route weights +192 expert weights +48 scales.
    _check_contract_cost(cost, 432, 288, 16)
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
_MLA_CONTRACT = "mla.triton_decode.fp32_simt"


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
        "diagnostic_mla_project_value",
    )
    cost = diagnostic_mla_project_value_cost(op)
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
    _check_contract_cost(
        diagnostic_mla_decode_cost(fused), flops, reads, output.logical_bytes
    )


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
    cost = diagnostic_grouped_experts_cost(op)
    # This rank owns 96 actual route instances but only 12 unique experts.
    # R=65536 hidden +6144 route metadata +18874368 weights +4608 scales.
    _check_contract_cost(cost, 301989888, 18950656, 65536)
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
        diagnostic_grouped_experts_cost(empty)
    bad_routes = tuple(0 for _ in op.tensor_values["routes"])
    with pytest.raises(ValueError, match="group-major row mapping"):
        diagnostic_grouped_experts_cost(
            replace(op, tensor_values={"routes": bad_routes})
        )


@pytest.mark.parametrize(
    "variant",
    ["builtin", "same_name", "copied_wraps", "malformed_marker", "malformed_compute"],
)
def test_mla_engine_proof_belongs_to_selected_callable(variant):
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
    result = _analyze_op(op, diagnostic_mla_decode_cost, "fp32_simt")
    assert (result["mfu"] is not None) == (variant == "builtin")


def test_output_bank_conv_pad_reads_only_source_index_and_leaves_output_untouched():
    op = record(
        dict(
            x=description((1, 3072)),
            weight=description((3072, 4)),
            conv_state=description((32, 3072, 3)),
            conv_state_indices=_i32((1,)),
            output_state_indices=_i32((1, 1)),
        ),
        description((1, 3072)),
        {"pad_slot_id": -1},
        {"conv_state_indices": (-1,), "output_state_indices": (999,)},
        "causal_conv1d_update",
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


def test_varlen_attention_accepts_json_roundtripped_window_size_list():
    op = record(
        dict(
            q=description((4, 2, 64)),
            k=description((4, 2, 64)),
            v=description((4, 2, 64)),
            cu_seqlens_q=_i32((2,)),
            cu_seqlens_k=_i32((2,)),
        ),
        description((4, 2, 64)),
        {"causal": True, "window_size": (-1, -1), "attention_chunk": 0},
        {"cu_seqlens_q": (0, 4), "cu_seqlens_k": (0, 4)},
        "attention_varlen",
    )
    report = json.loads(
        json.dumps(
            {
                "run_id": "varlen-roundtrip",
                "model_id": "fixture",
                "rank": 0,
                "ops": [asdict(op)],
                "layers": [],
            }
        )
    )
    assert isinstance(report["ops"][0]["scalar_args"]["window_size"], list)
    cost = default_cost_registry(hbm_policy="logical_io_once").analyze_recorded(report)[
        "ops"
    ][0]["cost"]
    assert cost["useful_flops"] > 0 and cost["estimated_hbm_bytes"] > 0


def test_eager_host_control_input_matches_conv_descriptor():
    from tokenspeed_kernel.profile_costs import _eager_host_control_input

    desc = dict(
        device="cpu",
        dtype="torch.int64",
        shape=[2],
        stride=[1],
        storage_offset=0,
        logical_bytes=16,
    )
    args = (
        "conv.causal_conv1d_prefill",
        "triton_causal_conv1d_prefill",
        "prefill_metadata.cu_seqlens_cpu",
    )
    assert _eager_host_control_input(*args, desc)
    assert not _eager_host_control_input(*args, {**desc, "device": "cuda:0"})


def test_collective_broadcast_allows_non_divisible_tensor():
    op = record({"tensor": _i32((1,))}, _i32((1,)), {}, {}, "sampling_broadcast")
    cost = CollectiveCost("broadcast", "tensor", "input", 8, "tp")(op)
    assert cost.communication.total_bytes == 4 and cost.communication.bus_bytes == 4.0


def test_mla_and_grouped_experts_malformed_inputs_raise_value_error():
    proj = record(
        dict(attention=description((2, 4, 16)), weight=description((4, 16, 8))),
        description((2, 32)),
        {},
        {},
        "mla_project_value",
    )
    with pytest.raises(ValueError, match="output boundary unavailable"):
        diagnostic_mla_project_value_cost(replace(proj, outputs={}))
    mla = mla_record("flattened")
    with pytest.raises(ValueError, match="dimensions disagree"):
        diagnostic_mla_decode_cost(
            replace(mla, scalar_args={**mla.scalar_args, "qk_rope_head_dim": None})
        )
    experts = expert_record()
    with pytest.raises(ValueError, match="Invalid contiguous EP ownership"):
        diagnostic_grouped_experts_cost(
            replace(
                experts,
                scalar_args={
                    **experts.scalar_args,
                    "local_experts": 0,
                    "num_experts": 0,
                },
            )
        )
    bad_scale = replace(
        experts,
        scalar_args={
            **experts.scalar_args,
            "weight_format": "fp8",
            "scale_block_shape": (None, 128),
        },
    )
    assert diagnostic_grouped_experts_cost(bad_scale).estimated_hbm_bytes is None


def test_h200_sxm_hardware_profile_validates_peaks_and_nvlink():
    profile = HardwareProfile.from_file(_PROFILES_DIR / "nvidia-h200-sxm-141gb.yaml")
    assert profile.is_structured and profile.name == "NVIDIA H200 SXM 141GB"
    assert profile.hbm_bytes_per_second == 4_800_000_000_000
    for engine, peak in (
        ("bf16_tensor", 989_500_000_000_000),
        ("fp8_e4m3_tensor", 1_979_000_000_000_000),
        ("fp32_simt", 67_000_000_000_000),
        ("bf16_simt", 134_000_000_000_000),
    ):
        assert profile.compute_flops_per_second[engine] == peak
    assert (
        profile.device["memory_gb"] == 141
        and profile.device["compute_capability"] == "9.0"
    )
    validated = profile.validate_device(
        {
            "name": "NVIDIA H200 141GB HBM3e",
            "total_memory": 141 * 1024**3,
            "compute_capability": "9.0",
            "partition": "full_device",
        }
    )
    assert validated.selection["status"] == "explicit_selection_checked"
    assert len(profile.communication_capacities) == 5
    assert all(
        c["bytes_per_second"] == 450_000_000_000 and c["active_link_count"] == 18
        for c in profile.communication_capacities
    )


def test_builtin_mainline_gemm_profiles_and_engine_contracts():
    expected_rules = {
        ("gemm", "mm", "torch_mm"): "torch_mm",
        ("gemm", "bmm", "torch_bmm"): "torch_bmm",
        ("gemm", "mm", "deepgemm_mm_fp8_blockscale"): "fp8_block_mm_128",
        ("gemm", "mm", "triton_mm_fp8_blockscale"): "fp8_block_mm",
        ("gemm", "bmm", "triton_bmm_fp8_blockscale"): "fp8_block_mm",
        ("gemm", "mm", "flashinfer_mm_mxfp8"): "fp8_block_mm",
        ("gemm", "mm", "trtllm_cutedsl_mm_fp8_blockscale"): "fp8_block_mm",
        ("gemm", "mm", "torch_mm_fp8_scaled"): "fp8_scaled_mm",
        ("gemm", "mm", "triton_mm_fp8_scaled"): "fp8_scaled_mm",
        ("gemm", "mm", "cublaslt_mm_nvfp4"): "nvfp4_mm",
        ("gemm", "mm", "flashinfer_cute_dsl_mm_nvfp4_a16"): "nvfp4_mm",
        ("gemm", "mv", "triton_rowcta_gemv"): "dense_mv",
        ("gemm", "router_projection", "cute_dsl_ll_bf16_router"): "dense_router",
        (
            "gemm",
            "grouped_bf16_projection",
            "grouped_bf16_projection_rowcta",
        ): "grouped_bf16_projection",
    }
    for (family, mode, name), rule in expected_rules.items():
        profile = default_op_profile(KernelSpec(name=name, family=family, mode=mode))
        assert profile is not None and profile.cost_rule == rule

    # Portable fallback implementations must not claim a fixed hardware engine.
    for name, expected in (
        ("triton_mm_fp8_blockscale", "fp8_e4m3_tensor"),
        ("cublaslt_mm_nvfp4", "nvfp4_tensor"),
        ("flashinfer_cute_dsl_mm_nvfp4_a16", "bf16_tensor"),
        ("cute_dsl_mm_fp8_tensor_scaled_m1", "fp32_simt"),
        ("torch_mm_fp8_blockscale", None),
    ):
        contract = default_engine_contract(
            KernelSpec(name=name, family="gemm", mode="mm")
        )
        assert (None if contract is None else contract[0]) == expected


def test_new_gemm_cost_rules_and_selected_engine_contract_resolution():
    costs = default_cost_registry(hbm_policy="logical_io_once")
    cases = [
        (
            "fp8_block_mm",
            {
                "A": _fp8((2, 4, 128)),
                "B": _fp8((2, 64, 128)),
                "A_scales": _u8((2, 4, 4)),
                "B_scales": _u8((2, 64, 4)),
            },
            description((2, 4, 64)),
            (
                "triton_bmm_fp8_blockscale",
                "fp8_e4m3_tensor",
                "gemm.triton_bmm_fp8_blockscale.fp8_e4m3_tensor",
            ),
            2 * 2 * 4 * 64 * 128,
            None,
        ),
        (
            "fp8_scaled_mm",
            {
                "A": _fp8((8, 64)),
                "B": _fp8((64, 32)),
                "A_scales": _f32((8, 1)),
                "B_scales": _f32((32, 1)),
                "bias": description((32,)),
            },
            description((8, 32)),
            (
                "triton_mm_fp8_scaled",
                "fp8_e4m3_tensor",
                "gemm.triton_mm_fp8_scaled.fp8_e4m3_tensor",
            ),
            2 * 8 * 32 * 64,
            8 * 64 + 64 * 32 + 32 + 128 + 64,
        ),
        (
            "nvfp4_mm",
            {
                "A": _u8((4, 32)),
                "B": _u8((32, 16)),
                "A_scales": _u8((4, 4)),
                "B_scales": _u8((16, 4)),
                "alpha": _f32((1,)),
            },
            description((4, 16)),
            (
                "cublaslt_mm_nvfp4",
                "nvfp4_tensor",
                "gemm.cublaslt_mm_nvfp4.nvfp4_tensor",
            ),
            2 * 4 * 16 * 64,
            None,
        ),
        (
            "nvfp4_mm",
            {
                "A": description((4, 64)),
                "B": _u8((16, 32)),
                "B_scales": _u8((32, 4, 1, 4, 1, 1)),
            },
            description((4, 16)),
            (
                "flashinfer_cute_dsl_mm_nvfp4_a16",
                "bf16_tensor",
                "gemm.flashinfer_cute_dsl_mm_nvfp4_a16.bf16_tensor",
            ),
            2 * 4 * 16 * 64,
            None,
        ),
        (
            "dense_mv",
            {"x": description((1, 128)), "weight": _f32((64, 128))},
            _f32((1, 64)),
            (
                "triton_rowcta_gemm_fp32",
                "fp32_simt",
                "gemm.triton_rowcta_gemm_fp32.fp32_simt",
            ),
            2 * 1 * 64 * 128,
            None,
        ),
        (
            "dense_router",
            {"hidden_states": description((2, 128)), "weight": description((32, 128))},
            _f32((2, 32)),
            (
                "cuda_dsv3_dsv4_linear_fp32",
                "fp32_simt",
                "gemm.cuda_dsv3_dsv4_linear_fp32.fp32_simt",
            ),
            2 * 2 * 32 * 128,
            None,
        ),
        (
            "grouped_bf16_projection",
            {"x": description((1, 2, 128)), "weight": description((2, 64, 128))},
            description((1, 2, 64)),
            (
                "grouped_bf16_projection_rowcta",
                "fp32_simt",
                "gemm.grouped_bf16_projection_rowcta.fp32_simt",
            ),
            2 * 2 * 1 * 64 * 128,
            None,
        ),
    ]
    ops = []
    for rule, inputs, out, contract, expected_flops, expected_reads in cases:
        op = record(inputs, out, _contract_args(*contract), {}, rule)
        ops.append((rule, op))
        cost = costs._rules[rule](op)
        assert cost.useful_flops == expected_flops
        assert cost.compute_type == contract[1]
        if cost.compute_components is not None:
            assert cost.compute_components[0].contract_id == contract[2]
        elif rule == "fp8_block_mm":
            pytest.fail("fp8_block_mm should populate compute_components")
        if expected_reads is not None:
            assert cost.logical_read_bytes == expected_reads

    # Tampered / multi-leaf contract must be rejected and stay unresolved.
    tampered = replace(
        ops[0][1],
        scalar_args={**ops[0][1].scalar_args, "selected_kernel_names": ["a", "b"]},
    )
    assert costs._rules["fp8_block_mm"](tampered).compute_type is None


def test_prepare_torch_dense_gemm_and_half_tensor_metadata(monkeypatch):
    class FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def _run(fn, args, *, allow_tf32=False, precision="highest", autocast=False):
        meta = {}
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(torch, "is_autocast_enabled", lambda *_a, **_kw: autocast)
        monkeypatch.setattr(
            torch.backends.cuda, "matmul", SimpleNamespace(allow_tf32=allow_tf32)
        )
        monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: precision)
        tok = _recording_op.set(meta)
        try:
            fn(args)
        finally:
            _recording_op.reset(tok)
        return meta

    bf16_cpu = torch.zeros((2, 4), dtype=torch.bfloat16)
    bf16_gpu = bf16_cpu.as_subclass(FakeCudaTensor)
    fp16_gpu = torch.zeros((2, 4), dtype=torch.float16).as_subclass(FakeCudaTensor)
    fp32_gpu = torch.zeros((2, 4), dtype=torch.float32).as_subclass(FakeCudaTensor)
    dense, half = prepare_torch_dense_gemm_metadata, prepare_half_tensor_metadata

    for fn, args, kw, expected in (
        (dense, {"A": bf16_cpu, "B": bf16_cpu}, {}, None),
        (dense, {"A": bf16_gpu, "B": bf16_gpu}, {}, "bf16_tensor"),
        (dense, {"A": fp16_gpu, "B": fp16_gpu}, {}, "fp16_tensor"),
        (
            dense,
            {"A": fp32_gpu, "B": fp32_gpu},
            {"allow_tf32": True, "precision": "high"},
            "tf32_tensor",
        ),
        (
            dense,
            {"A": fp32_gpu, "B": fp32_gpu},
            {"allow_tf32": False, "precision": "highest"},
            "fp32_simt",
        ),
        (dense, {"A": bf16_gpu, "B": bf16_gpu}, {"autocast": True}, None),
        (half, {"q": bf16_gpu, "is_fp8_kvcache": False}, {}, "bf16_tensor"),
        (half, {"q": bf16_gpu, "is_fp8_kvcache": True}, {}, None),
    ):
        meta = _run(fn, args, **kw)
        assert (meta.get("compute_type") if expected else meta) == (expected or {})


def test_mha_dsa_and_moe_cost_rule_regressions():
    costs = default_cost_registry(hbm_policy="logical_io_once")

    def eval_cost(op):
        return costs._rules[op.cost_rule](op)

    # 1. MHA decode causal pairs (mq=2, L=2 -> 3 visible pairs, 2 touched KV rows)
    mha = record(
        {
            "q": description((2, 4, 64)),
            "k_cache": description((4, 2, 64)),
            "v_cache": description((4, 2, 64)),
            "cache_seqlens": _i32((1,)),
        },
        description((2, 4, 64)),
        {"max_seqlen_q": 2},
        {"mha_decode_kv_sum": (3, 2)},
        "mha_decode_with_kvcache",
    )
    assert eval_cost(mha).useful_flops == 2 * 3 * 4 * (64 + 64)

    # 2. DSA flat 2D cache & unavailable HBM when unique_rows < 0
    dsa = record(
        {
            "q": description((2, 4, 576)),
            "kv_cache": description((128, 576)),
            "topk_slots": _i32((2, 4)),
        },
        description((2, 4, 512)),
        {"kv_lora_rank": 512, "qk_rope_head_dim": 64, "max_seqlen_k": 4},
        {"dsa_kv_summary": (8, -1)},
        "dsa_prefill",
    )
    dsa_cost = eval_cost(dsa)
    assert dsa_cost.useful_flops == 2 * 8 * 4 * (576 + 512)
    assert dsa_cost.estimated_hbm_bytes is None

    # 3. Masked MLA scatter scales source reads by active written_rows
    scatter = record(
        {
            "kv_buffer": description((8, 1, 576)),
            "loc": _i32((4,)),
            "cache_k_nope": description((4, 512)),
            "cache_k_rope": description((4, 64)),
            "write_mask": description((4,), 1, "torch.bool"),
        },
        None,
        {},
        {"write_mask_count": (0,)},
        "mla_cache_scatter",
        outputs={},
    )
    sc_cost = eval_cost(scatter)
    assert sc_cost.logical_write_bytes == 0
    assert sc_cost.logical_read_bytes == (
        scatter.inputs["loc"].logical_bytes + scatter.inputs["write_mask"].logical_bytes
    )

    # 4. QKV split uses live valid_tokens for mixed_qkv reads
    qkv = record(
        {"mixed_qkv": description((8, 64)), "valid_tokens": _i32((1,))},
        None,
        {},
        {"valid_tokens": (2,)},
        "qkv_split",
        outputs={"return[0]": description((1, 8, 2, 32))},
    )
    assert eval_cost(qkv).logical_read_bytes == 2 * 64 * 2 + 4

    # 5. H200 RSAG, Lamport A2A & NCCL A2A inherit NVLink 4.0 board evidence
    h200 = HardwareProfile.from_file(_PROFILES_DIR / "nvidia-h200-sxm-141gb.yaml")
    rsag = [c for c in h200.communication_capacities if c["algorithm"] == "rsag"]
    a2a = {
        c["protocol"]: c
        for c in h200.communication_capacities
        if c["algorithm"] == "all_to_all"
    }
    assert (
        len(rsag) == 1
        and rsag[0]["nvlink_board"]["pci_device_id"] == 0x233510DE
        and rsag[0]["link_generation"] == "4.0"
        and set(a2a) == {"lamport"}
        and a2a["lamport"]["normalization"] == "tokenspeed_lamport_a2a_remote_payload"
    )

    # 6. Registry deferred profile re-registration & snapshot/restore
    reg = KernelRegistry()
    spec = KernelSpec(
        name="plugin_ref",
        family="gemm",
        mode="mm",
        registration_module="ext_plugin.mod",
    )
    ref = ImportRef("tokenspeed_kernel.op_profile", "OpProfile")
    p1, p2 = OpProfile("torch_mm"), OpProfile("fp8_block_mm_128")
    reg.register(spec, ref, profile=p1)
    snap = reg.snapshot()
    reg.register(spec, ref, profile=p2)
    assert reg._deferred_profiles["plugin_ref"] is p2
    reg.restore(snap)
    assert reg._deferred_profiles["plugin_ref"] is p1


def test_pdl_overlap_and_multistream_concurrent_overlap_and_model_name(analysis_inputs):
    report, timings, hardware = analysis_inputs
    # 1. Hopper PDL same-stream overlap: ev2 starts at 160 while ev1 ends at 200 -> 40ns PDL wait, 60ns exclusive.
    ev1 = {"name": "k1", "device": 0, "stream": 7, "start_ns": 100, "end_ns": 200}
    ev2 = {"name": "k2", "device": 0, "stream": 7, "start_ns": 160, "end_ns": 260}
    ev3 = {"name": "k3", "device": 0, "stream": 8, "start_ns": 180, "end_ns": 280}
    pdl = compute_pdl_event_attribution([ev1, ev2, ev3])
    assert (pdl[id(ev1)], pdl[id(ev2)], pdl[id(ev3)]) == (
        (0.0, 100.0),
        (40.0, 60.0),
        (0.0, 100.0),
    )

    # 2. Multi-stream overlap: stream 7 busy [100, 260]=160, stream 8 busy [180, 280]=100, union [100, 280]=180 -> 80ns overlap.
    assert compute_concurrent_overlap_ns([ev1, ev2, ev3]) == 80.0
    assert compute_concurrent_overlap_ns([ev1, ev2]) == 0.0

    # 3. Observer overhead subtraction: sequential mid-layer observer [200, 250] excluded, overlapped [120, 140] ignored.
    assert (
        subtract_observer_overhead_ns(
            [(100, 200), (250, 350)], [(120, 140), (200, 250), (400, 450)], 100, 350
        )
        == 50.0
    )

    # 4. Op-level PDL fields + Layer-level concurrent_overlap_ns & model_name.
    report["layers"][0]["model_name"] = "TargetModel"
    report["layers"][1]["model_name"] = "DraftModel"
    pdl_timings = [
        timings[0],
        replace(
            timings[1],
            gpu_duration_ns=100_000_000,
            pdl_wait_ns=40_000_000,
            exclusive_gpu_duration_ns=60_000_000,
        ),
        replace(
            timings[2],
            gpu_duration_ns=200_000_000,
            concurrent_overlap_ns=50_000_000,
            observer_overhead_ns=10_000_000,
        ),
        timings[3],
    ]
    op0, op1, ly0, ly1 = analyze_utilization(report, pdl_timings, hardware)
    assert "pdl_wait_ns" not in op0
    assert (
        op1["pdl_wait_ns"] == 40_000_000
        and op1["exclusive_gpu_duration_ns"] == 60_000_000
    )
    assert op1["exclusive_mfu"] == pytest.approx(op1["mfu"] * (100 / 60))
    assert op1["exclusive_mbu"] == pytest.approx(op1["estimated_mbu"] * (100 / 60))
    op1_args = _torch_trace_args(op1)
    assert op1_args["pdl_wait_ns"] == 40_000_000
    assert op1_args["exclusive_mfu"] == pytest.approx(op1["exclusive_mfu"])

    assert ly0["model_name"] == "TargetModel" and ly1["model_name"] == "DraftModel"
    assert (
        ly0["concurrent_overlap_ns"] == 50_000_000
        and ly0["observer_overhead_ns"] == 10_000_000
    )
    ly0_args = _torch_trace_args(ly0)
    assert ly0_args["model_name"] == "TargetModel"
    assert ly0_args["concurrent_overlap_ns"] == 50_000_000
    assert ly0_args["observer_overhead_ns"] == 10_000_000


def test_moe_experts_offline_substage_classification_and_intermediate_hbm():
    for kernel_name, expected in (
        ("void cutlass::device_kernel<cutlass::gemm::GemmUniversal<fp8>>()", "gemm"),
        ("flashinfer::fp8_blockscale_scale_1x128_kernel", "quant"),
        ("void cub::DeviceScanKernel<int>()", "prefix_sum"),
        ("void doActivationKernel<__nv_bfloat16>()", "activation"),
        ("void expandInputRowsKernel<__nv_bfloat16>()", "expand"),
        ("void finalizeMoeRoutingKernel<__nv_bfloat16>()", "finalize"),
        ("Memcpy DtoD", "other"),
    ):
        assert classify_moe_kernel_substage(kernel_name) == expected

    hidden, inter, a_local = 256, 128, 16
    useful_flops, base_hbm = 6 * a_local * hidden * inter, 100_000
    op_rec = asdict(
        record(
            {"hidden_states": description((8, hidden))},
            None,
            {
                "self.hidden_size": hidden,
                "self.profile_useful_intermediate_size": inter,
                "self._quant_kind": "fp8",
            },
            {},
            "grouped_experts",
            layer_id=0,
            occurrence=0,
            op_name="moe.experts",
            implementation="moe_experts_api",
            cpu_duration_ns=1000,
            trace_label="moe_op",
        )
    )
    cost = asdict(
        OpCost(
            useful_flops=useful_flops,
            executed_flops=None,
            logical_read_bytes=base_hbm,
            logical_write_bytes=0,
            estimated_hbm_bytes=base_hbm,
            rule="grouped_experts",
            assumptions=(),
            compute_type="fp8_e4m3_tensor",
        )
    )
    report = {
        "ops": [op_rec],
        "layers": [],
        "analysis": {
            "ops": [
                {
                    "iter_id": 0,
                    "layer_id": 0,
                    "inner_id": 0,
                    "cost": cost,
                    "missing_reason": None,
                }
            ],
            "layers": [],
        },
    }
    gpu_evs = tuple(
        {"name": name, "device": 0, "stream": 1, "start_ns": start, "end_ns": end}
        for name, start, end in (
            ("cub::DeviceScanKernel", 0, 5_000),
            ("expandInputRowsKernel", 5_000, 15_000),
            ("fp8_blockscale_scale_1x128_kernel", 15_000, 25_000),
            ("cutlass::device_kernel<GemmUniversal_fp8>", 25_000, 55_000),
            ("swiglu_kernel", 55_000, 65_000),
            ("fp8_blockscale_scale_1x128_kernel", 65_000, 70_000),
            ("cutlass::device_kernel<GemmUniversal_fp8>", 70_000, 90_000),
            ("finalizeMoeRoutingKernel", 90_000, 100_000),
        )
    )
    hw = HardwareProfile("h200", {"fp8_e4m3_tensor": 1e15}, 4e12, "synthetic")
    row = analyze_utilization(
        report, [ScopeTiming("moe_op", 0, 100_000, 100_000, gpu_events=gpu_evs)], hw
    )[0]
    sub = row["substages"]
    assert (
        sub["gemm"]["gpu_duration_ns"] == 50_000.0 and sub["gemm"]["kernel_count"] == 2
    )
    assert (
        sub["quant"]["gpu_duration_ns"] == 15_000.0
        and sub["quant"]["kernel_count"] == 2
    )
    for stage, dur in (
        ("prefix_sum", 5_000.0),
        ("expand", 10_000.0),
        ("activation", 10_000.0),
        ("finalize", 10_000.0),
    ):
        assert sub[stage]["gpu_duration_ns"] == dur
    assert sub["gemm_only_mfu"] == pytest.approx(row["mfu"] * 2.0)
    assert (
        sub["intermediate_hbm_bytes"] > 0
        and sub["total_estimated_mbu"] > row["estimated_mbu"]
    )
    assert _torch_trace_args(row)["substages"] == sub


def test_multi_engine_roofline_diagnostics():
    hw = HardwareProfile(
        "h200", {"bf16_tensor": 1e15, "fp32_simt": 5e13}, 4e12, "synthetic"
    )
    entry = {
        "cost": {
            "useful_flops": 12_000_000,
            "estimated_hbm_bytes": 60_000,
            "compute_type": None,
            "compute_components": [
                {"useful_flops": 10_000_000, "compute_type": "bf16_tensor"},
                {"useful_flops": 2_000_000, "compute_type": "fp32_simt"},
            ],
            "communication": None,
        },
        "missing_reason": None,
    }
    # Ideal times: bf16_tensor = 10ns, fp32_simt = 40ns, hbm = 15ns; actual = 50ns.
    m = scope_metrics([entry], 50.0, hw, scope_kind="op")
    assert m["ideal_time_ns_by_resource"] == pytest.approx(
        {"bf16_tensor": 10.0, "fp32_simt": 40.0, "hbm": 15.0}
    )
    assert m["bottleneck_resource"] == "fp32_simt"
    assert m["roofline_efficiency"] == pytest.approx(40.0 / 50.0)
    assert m["mfu"] == pytest.approx(10.0 / 50.0 + 40.0 / 50.0)
    args = _torch_trace_args(
        {
            **m,
            "trace_label": "fused",
            "iter_id": 0,
            "kind": "op",
            "layer_id": 0,
            "gpu_duration_ns": 50.0,
        }
    )
    assert args["bottleneck_resource"] == "fp32_simt" and args[
        "roofline_efficiency"
    ] == pytest.approx(0.8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_dsa_kv_summary_handles_pool_over_1m_and_cuda_graph_capture():
    class _DummyObserver:
        def __init__(self):
            self.observer_entries, self.captured = 0, {}

        def record_func(self, label, *, display_name):
            return nullcontext()

        @contextmanager
        def observer_scope(self):
            self.observer_entries += 1
            yield

        def snapshot_integer_values(self, source, target, name):
            self.captured[name] = source.clone()
            target[name] = None

        def snapshot_integer_selection(self, producer, target, inputs, name):
            _snapshot_selection(self, producer, target, inputs, name)

    # Pool capacity = 2_097_152 (> 1_048_576 cliff), referenced slots include duplicates,
    # invalid -1 sentinels, and values above 1_048_576!
    call_args = {
        "topk_slots": torch.tensor(
            [
                [1_500_000, 1_500_000, 2_000_000, -1],
                [2_000_000, 42, 999_999, 1_999_999],
            ],
            dtype=torch.int32,
            device="cuda",
        ),
        "topk_lens": torch.tensor([3, 3], dtype=torch.int32, device="cuda"),
        "kv_cache": torch.empty((2_097_152, 1), dtype=torch.int8, device="meta"),
    }
    obs = _DummyObserver()
    session = ProfileSession(run_id="dsa", model_id="m", rank=0, backend="none")
    with session.observe(obs), session.iteration(iter_id=0):
        toks = (
            _recording_op.set({}),
            _recording_inputs.set({}),
            _recording_values.set({}),
        )
        try:
            # Verify CUDA Graph capture safety as well as eager execution.
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                _prepare_dsa_prefill_metadata(call_args)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    _prepare_dsa_prefill_metadata(call_args)
                g.replay()
            torch.cuda.synchronize()
        finally:
            for var, tok in zip(
                (_recording_op, _recording_inputs, _recording_values), toks
            ):
                var.reset(tok)

    # Row 0 valid (len=3): {1_500_000, 2_000_000}; Row 1 valid (len=3, ignores 4th col 1_999_999): {2_000_000, 42, 999_999}
    # Total valid_kv = 6, unique_rows = 4 ({42, 999_999, 1_500_000, 2_000_000}).
    assert (
        obs.captured["dsa_kv_summary"].tolist() == [6, 4] and obs.observer_entries >= 2
    )


def _make_graph_capture(
    monkeypatch,
    nodes,
    *,
    session=None,
    capture_id="c1",
    metadata=None,
    modules=(),
    max_scopes=16,
):
    from tokenspeed_kernel.profile_cupti import GraphCapture

    monkeypatch.setattr(
        torch,
        "zeros",
        lambda *a, **kw: torch.empty(a[0], dtype=kw.get("dtype", torch.uint8)),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return GraphCapture(
        session=session
        or ProfileSession(run_id="r", model_id="m", rank=0, backend="none"),
        costs=CostRegistry(),
        hardware=HardwareProfile("test", {"bf16_tensor": 1e12}, 1e12, "synthetic"),
        capture_id=capture_id,
        graph_key=("default", 1),
        nodes=nodes,
        max_metadata_bytes=64,
        max_scopes=max_scopes,
        metadata={} if metadata is None else metadata,
        modules=list(modules),
    )


def test_graph_capture_observer_scope_excludes_selection_nodes(monkeypatch):
    class FakeNodes:
        def __init__(self):
            self.ids, self.node_types, self._next = set(), {}, 100

        def add_node(self, node_type: int = 0) -> int:
            nid, self._next = self._next, self._next + 1
            self.ids.add(nid)
            self.node_types[nid] = {
                "graph_node_id": nid,
                "graph_id": 1,
                "cuda_graph_node_type": node_type,
                "unavailable_reason": None,
            }
            return nid

        def snapshot(self):
            return 1, set(self.ids)

    nodes, obs_node_id, model_node_id = FakeNodes(), None, None

    def preparer(_args):
        def producer():
            nonlocal obs_node_id
            obs_node_id = nodes.add_node(0)
            return torch.tensor([1, 2], dtype=torch.int64)

        record_integer_selection("sel", producer)

    @profile_function(
        "gemm", "mm", profile=OpProfile("none", metadata_preparer=preparer)
    )
    def fake_op(x):
        nonlocal model_node_id
        model_node_id = nodes.add_node(0)
        return x

    class FakeLayer(torch.nn.Module):
        def forward(self, x):
            return fake_op(x)

    layer = FakeLayer()
    cap = _make_graph_capture(
        monkeypatch,
        nodes,
        metadata={"run_id": "r"},
        modules=[(layer, 0, "layers.0", "TargetModel")],
    )
    with cap:
        layer(torch.ones(2, 2))

    saved = cap.report
    assert saved is not None
    assert obs_node_id in saved["observer_graph_node_ids"]
    assert model_node_id not in saved["observer_graph_node_ids"]
    for sc in saved["graph_scopes"]:
        assert (
            obs_node_id not in sc["graph_node_ids"]
            and model_node_id in sc["graph_node_ids"]
        )
    assert saved["layers"][0]["model_name"] == "TargetModel"


def test_published_hardware_profiles_roundtrip_and_mig_checks():
    paths = sorted(_PROFILES_DIR.glob("*.yaml"))
    assert paths
    for path in paths:
        profile = HardwareProfile.from_file(path)
        assert profile.is_structured
        report = json.loads(json.dumps(asdict(profile)))
        assert hardware_for_analysis(report, path) == profile
        assert (
            hardware_for_analysis(report, None).input_snapshot == profile.input_snapshot
        )

    hw = HardwareProfile.from_file(_PROFILES_DIR / "nvidia-h800-pcie-80gb.yaml")
    observed = {"name": hw.device["match_names"][0], "partition": "full_device"}
    assert (
        hw.validate_device(observed).selection["status"] == "explicit_selection_checked"
    )
    with pytest.raises(ValueError, match="match"):
        hw.validate_device({**observed, "partition": "mig"})
    inventory = (
        "GPU 0: NVIDIA H800 (UUID: GPU-aaa)\n  MIG 1g.10gb Device 0: (UUID: MIG-bbb)\n"
    )
    assert _partition_from_inventory("aaa", inventory)["partition"] == "full_device"
    assert _partition_from_inventory("MIG-bbb", inventory)["mig_profile"] == "1g.10gb"


def test_communication_route_recording_and_mnnvl_directional_bw(monkeypatch):
    from tokenspeed_kernel import profile_communication as comm

    hw = HardwareProfile.from_file(
        _PROFILES_DIR / "nvidia-h800-sxm-80gb.yaml"
    ).validate_device(
        {"name": "NVIDIA H800", "partition": "full_device", "uuid": "GPU-fixture-0"}
    )
    switches = [f"00000000:{bus:02x}:00.0" for bus in range(5, 9) for _ in range(2)]
    rows = [
        dict(
            rank=r,
            host="node-0",
            uuid=f"GPU-fixture-{r}",
            switch_device_type=1,
            links=[
                dict(
                    link=i,
                    active=True,
                    version=6,
                    rate_bytes_per_second=26_562_000_000,
                    remote_device_type=1,
                    remote_pci=addr,
                )
                for i, addr in enumerate(switches)
            ],
        )
        for r in range(8)
    ]
    monkeypatch.setattr(
        comm, "_binding", {"run_id": "fixture", "rank": 0, "rank_evidence": rows}
    )
    monkeypatch.setattr(comm, "_group_observations", {})

    def _run_route(extra, **kwargs):
        meta = dict(extra)
        tok = _recording_op.set(meta)
        try:
            comm.record_communication_route(
                ranks=tuple(range(8)), group_name="tp", **kwargs
            )
        finally:
            _recording_op.reset(tok)
        return meta

    group = f"nccl:{'tp'!r}:{tuple(range(8))}"

    def _comm_cost(size, flops=0, compute_type=None):
        return OpCost(
            useful_flops=flops,
            executed_flops=None,
            logical_read_bytes=size,
            logical_write_bytes=size,
            estimated_hbm_bytes=2 * size,
            rule="fixture",
            assumptions=(),
            compute_type=compute_type,
            communication=CollectiveTraffic("all_reduce_sum", size, 8, group),
        )

    def _eval(cost, obs):
        return scope_metrics(
            [{"cost": asdict(cost)}],
            8000,
            hw,
            scope_kind="op",
            communication_observation=obs,
        )

    # NCCL route records group/placement without NVLink directional model.
    nccl_obs = _run_route(
        {}, backend="nccl", workspace=None, algorithm=None, protocol=None
    )
    assert nccl_obs["comm_placement"] == "single_node"
    assert nccl_obs["comm_topology"] == "single_node_nvswitch"
    assert "comm_transport" not in nccl_obs

    # Triton RSAG multimem tags NVLink transport.
    rsag_obs = _run_route(
        {},
        backend="triton",
        workspace="symm_mem",
        algorithm="rsag",
        protocol="multimem",
    )
    assert rsag_obs["comm_transport"] == "nvlink"

    # MNNVL one-shot directional payload utilization: TX=S, RX=(P-1)*S.
    payload = 8192
    oneshot_obs = _run_route(
        dict(
            comm_pattern=0,
            comm_use_oneshot=True,
            comm_payload_bytes=payload,
            comm_payload_element_size=2,
        ),
        backend="trtllm",
        workspace="mnnvl",
        algorithm="oneshot",
        protocol="mnnvl",
    )
    cost_one = _comm_cost(payload)
    row_one = _eval(cost_one, oneshot_obs)
    assert row_one["estimated_comm_tx_payload_bytes"] == payload
    assert row_one["estimated_comm_rx_payload_bytes"] == 7 * payload
    assert row_one["estimated_comm_utilization"] == pytest.approx(
        7 * payload / 8e-6 / 200e9
    )

    # MNNVL two-shot owned-token payload utilization: 59 tokens across 8 ranks -> rank 0 owns 8.
    ts_payload = 59 * 8192
    twoshot_obs = _run_route(
        dict(
            comm_pattern=1,
            comm_use_oneshot=False,
            comm_payload_bytes=ts_payload,
            comm_payload_element_size=2,
            comm_payload_tokens=59,
            comm_payload_bytes_per_token=8192,
        ),
        backend="trtllm",
        workspace="mnnvl",
        algorithm="twoshot",
        protocol="mnnvl",
    )
    row_two = _eval(
        _comm_cost(ts_payload, flops=4096, compute_type="fp32_simt"), twoshot_obs
    )
    assert row_two["communication_capacity"]["algorithm"] == "twoshot"
    assert row_two["communication_payload_model"]["owned_tokens"] == 8
    assert row_two["estimated_comm_tx_payload_bytes"] == ts_payload
    assert row_two["estimated_comm_rx_payload_bytes"] == (7 * 8 + 51) * 8192
    assert row_two["estimated_comm_utilization"] == pytest.approx(
        (7 * 8 + 51) * 8192 / 8e-6 / 200e9
    )

    # Mismatched active link count leaves CommBWUtil N/A while keeping BusBW.
    row_bad = _eval(cost_one, {**oneshot_obs, "comm_rank_active_link_counts": (7,) * 8})
    assert row_bad["estimated_comm_utilization"] is None
    assert "active link count" in row_bad["estimated_comm_utilization_missing_reason"]
    assert row_bad["busbw_bytes_per_second"] == pytest.approx(14336 / 8e-6)

    # Missing or reduced NVLink rates must mark communication utilization unavailable.
    for rate_obs in (
        {
            k: v
            for k, v in oneshot_obs.items()
            if k != "comm_rank_min_link_rate_bytes_per_second"
        },
        {
            **oneshot_obs,
            "comm_rank_min_link_rate_bytes_per_second": (13_281_000_000.0,) * 8,
        },
    ):
        row_rate_bad = _eval(cost_one, rate_obs)
        assert row_rate_bad["estimated_comm_utilization"] is None
        assert "rates" in row_rate_bad["estimated_comm_utilization_missing_reason"]

    # _aggregate_communication handles mixed list/tuple comm_ranks and over-unity warning.
    cap = {"bytes_per_second": 1e9, "normalization": "fixture"}
    members = [
        _comm_member(800, 800, 0.6, cap, [0, 1]),
        _comm_member(800, 800, 0.6, cap, (0, 1)),
    ]
    agg = _agg_base()
    _aggregate_communication(agg, members, duration_ns=1000)
    assert agg["estimated_comm_utilization"] == pytest.approx(1.6)
    assert "exceeds reference capacity" in agg["estimated_comm_utilization_warning"]


def test_bind_communication_profile_rejects_mismatched_config_or_rank(monkeypatch):
    import torch.distributed as dist
    from tokenspeed_kernel import profile_communication as comm

    monkeypatch.setattr(comm, "_binding", None)
    monkeypatch.setattr(comm, "_group_observations", {})
    monkeypatch.setattr(comm, "_probe", lambda _dev: {"host": "n0", "uuid": "GPU-0"})
    monkeypatch.setattr(dist, "get_world_size", lambda _g: 2)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda _g: [0, 1])

    def _bind(cfg):
        comm.bind_communication_profile(
            run_id="r1", config=cfg, rank=0, device="cuda:0", cpu_group=object()
        )

    def _gather(extra):
        def _fn(out, local, group=None):
            del group
            out[0], out[1] = dict(local), {**local, "rank": 1, **extra}

        return _fn

    monkeypatch.setattr(
        dist,
        "all_gather_object",
        _gather({"config_sha256": comm._config_digest({"backend": "torch"})}),
    )
    with pytest.raises(ValueError, match="mismatch"):
        _bind({"backend": "cupti"})
    assert comm._binding is None

    monkeypatch.setattr(dist, "all_gather_object", _gather({}))
    _bind({"backend": "cupti"})
    assert comm._binding is not None
    assert comm._binding["config_sha256"] == comm._config_digest({"backend": "cupti"})
    with pytest.raises(ValueError, match="already bound"):
        _bind({"backend": "torch"})


def test_probe_collects_nvlink_speed_and_board_identity(monkeypatch):
    from tokenspeed_kernel import profile_communication as comm

    fake_nvml = SimpleNamespace(
        NVMLError=RuntimeError,
        NVML_SUCCESS=0,
        NVML_VALUE_TYPE_UNSIGNED_INT=1,
        NVML_VALUE_TYPE_UNSIGNED_LONG=2,
        NVML_VALUE_TYPE_UNSIGNED_LONG_LONG=3,
        NVML_VALUE_TYPE_SIGNED_LONG_LONG=4,
        NVML_VALUE_TYPE_DOUBLE=5,
        NVML_NVLINK_DEVICE_TYPE_SWITCH=1,
        NVML_NVLINK_MAX_LINKS=2,
        NVML_DEVICE_MIG_DISABLE=0,
        NVML_FI_DEV_NVLINK_GET_SPEED=149,
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByUUID=lambda _u: "h0",
        nvmlDeviceGetPciInfo=lambda _h: SimpleNamespace(
            pciDeviceId=0x232C10DE, pciSubSystemId=0x206310DE
        ),
        nvmlDeviceGetMigMode=lambda _h: (0, 0),
        nvmlDeviceGetNvLinkState=lambda _h, _l: 1,
        nvmlDeviceGetNvLinkVersion=lambda _h, _l: 6,
        nvmlDeviceGetNvLinkRemoteDeviceType=lambda _h, _l: 1,
        nvmlDeviceGetNvLinkRemotePciInfo=lambda _h, link: SimpleNamespace(
            busId=f"00000000:0{link + 5}:00.0"
        ),
        nvmlDeviceGetFieldValues=lambda _h, fields: [
            SimpleNamespace(
                nvmlReturn=0, valueType=1, value=SimpleNamespace(uiVal=26562)
            )
            for _ in fields
        ],
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)
    monkeypatch.setattr(comm, "_cuda_uuid", lambda _d: "GPU-fake-0")
    probed = comm._probe("cuda:0")
    assert probed["pci_device_id"] == 0x232C10DE
    assert probed["pci_subsystem_id"] == 0x206310DE
    assert probed["full_device"] is True
    assert [lnk["rate_bytes_per_second"] for lnk in probed["links"]] == [
        26_562_000_000.0
    ] * 2
    monkeypatch.setattr(
        comm,
        "_binding",
        {
            "run_id": "probe-test",
            "config_sha256": None,
            "rank": 0,
            "rank_evidence": [{**probed, "rank": 0}],
        },
    )
    monkeypatch.setattr(comm, "_group_observations", {})
    obs = comm._group_observation((0,), "tp")
    assert obs["comm_rank_min_link_rate_bytes_per_second"] == (26_562_000_000.0,)
    assert obs["comm_rank_max_link_rate_bytes_per_second"] == (26_562_000_000.0,)
    assert obs["comm_rank_pci_device_ids"] == (0x232C10DE,)
    assert obs["comm_rank_pci_subsystem_ids"] == (0x206310DE,)
    assert obs["comm_rank_full_devices"] == (True,)


def test_count_unique_valid_gpu_handles_over_1m_pool_and_edge_cases():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for max_domain in (1024, 2_500_000):
        for tensor, expected in (
            (torch.empty((0,), dtype=torch.int32, device=device), 0),
            (torch.full((16,), -1, dtype=torch.int32, device=device), 0),
            (torch.tensor([7], dtype=torch.int32, device=device), 1),
            (
                torch.tensor(
                    [-1, 5, 5, 0, max_domain - 1, -1, max_domain, 5, 0],
                    dtype=torch.int32,
                    device=device,
                ),
                3,
            ),
        ):
            valid = (tensor >= 0) & (tensor < max_domain)
            assert (
                int(count_unique_valid_gpu(tensor, valid, max_domain=max_domain))
                == expected
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_count_unique_valid_gpu_over_1m_is_cuda_graph_capture_safe():
    max_domain = 2_500_000
    slots = torch.tensor(
        [[-1, 10, 10, 2_000_001], [10, 2_000_001, -1, 42]],
        dtype=torch.int32,
        device="cuda",
    )
    out = torch.empty((), dtype=torch.int64, device="cuda")

    def _run():
        out.copy_(
            count_unique_valid_gpu(
                slots, (slots >= 0) & (slots < max_domain), max_domain=max_domain
            )
        )

    _run()
    torch.cuda.synchronize()
    assert int(out.item()) == 3
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run()
    slots.copy_(
        torch.tensor(
            [[1, 2, 3, 4], [1_500_000, 2_499_999, -1, 4]],
            dtype=torch.int32,
            device="cuda",
        )
    )
    graph.replay()
    torch.cuda.synchronize()
    assert int(out.item()) == 6


class _FakeCuptiExt:
    def __init__(
        self,
        *,
        kernels=(),
        external_corrs=None,
        dropped_records=0,
        parse_errors=0,
        strict_active=False,
    ):
        self._ts = 1_000_000
        self._kernels, self._external_corrs = list(kernels), dict(external_corrs or {})
        self._dropped, self._parse_errors, self._strict = (
            dropped_records,
            parse_errors,
            strict_active,
        )
        self.active, self.start_calls, self.stop_calls = False, 0, 0

    def start_activity(self):
        if self._strict:
            assert not self.active
        self.active = True
        self.start_calls += 1

    def get_timestamp(self):
        self._ts += 1000
        return self._ts

    def push_external_id(self, _eid):
        pass

    def pop_external_id(self):
        return 0

    def stop_and_flush(self):
        if self._strict:
            assert self.active
        self.active = False
        self.stop_calls += 1
        return {
            "kernels": self._kernels,
            "memcpys": [],
            "memsets": [],
            "external_corrs": self._external_corrs,
            "clone_map": {},
            "dropped_records": self._dropped,
            "parse_errors": self._parse_errors,
        }


class _FakeEvent:
    def __init__(self, *, ready=False):
        self.ready, self.queries = ready, 0

    def query(self):
        self.queries += 1
        return self.ready

    def synchronize(self):
        self.ready = True


def _cupti_session(monkeypatch, run_id, *, ext=None, costs=None, **kwargs):
    from tokenspeed_kernel import profile_cupti

    fake_ext = ext or _FakeCuptiExt()
    monkeypatch.setattr(
        profile_cupti,
        "load_cupti_extension",
        lambda: (fake_ext, "fake_cupti.so", "fake_cudart.so"),
    )
    sess = profile_cupti.CuptiTimelineSession(
        run_id=run_id,
        rank=0,
        hardware=_HW_FIXTURE,
        costs=costs or default_cost_registry(hbm_policy="logical_io_once"),
        **kwargs,
    )
    return sess, fake_ext


def _fake_replay_capture(run_id, cap_bytes=600 * 1024, val=42):
    storage = torch.zeros(cap_bytes, dtype=torch.uint8)
    storage[:4].view(torch.int32)[0] = val
    return SimpleNamespace(
        used=cap_bytes,
        storage=storage,
        report={
            "run_id": run_id,
            "model_id": "fixture",
            "rank": 0,
            "ops": [],
            "layers": [],
            "graph_scopes": [],
            "graph_node_types": [],
            "observer_graph_node_ids": [],
            "integer_snapshots": [
                {
                    "trace_label": "op0",
                    "name": "val",
                    "offset": 0,
                    "count": 1,
                    "dtype": "torch.int32",
                }
            ],
        },
    )


def _replay_step(sess, step_id, iter_id, cap, *, event=None, finalize=False):
    with sess.replay_scope(
        step_id=step_id, iter_id=iter_id, capture=cap, geometry=_REPLAY_GEOM
    ):
        pass
    if event is not None and sess._replays[-1]["host_buf"] is not None:
        sess._replays[-1]["copy_event"] = event
    if finalize:
        sess.finalize_replay_metadata(step_id)
    return sess._replays[-1]


@pytest.mark.parametrize(("dropped_records", "parse_errors"), [(3, 0), (0, 2)])
def test_cupti_eager_dropped_records_and_parse_errors_invalidate_metrics(
    tmp_path, monkeypatch, dropped_records, parse_errors
):
    ext = _FakeCuptiExt(
        kernels=[
            ("gemm_k", 0, 7, 10_000, 20_000, 101, 0, 0, 1, 1, 1, 128, 1, 1, 32, 0, 0)
        ],
        external_corrs={101: 1},
        dropped_records=dropped_records,
        parse_errors=parse_errors,
    )
    costs = default_cost_registry(hbm_policy="logical_io_once")
    sess, _ = _cupti_session(monkeypatch, "drop-test", ext=ext, costs=costs)
    sess.start()
    op_rec = record(
        {"A": description((16, 16)), "B": description((16, 16))},
        description((16, 16)),
        {"compute_type": "bf16_tensor"},
        {},
        "torch_mm",
    )
    with sess.eager_record_func(op_rec.trace_label, display_name="op"):
        pass
    base = {
        "run_id": "drop-test",
        "model_id": "fixture",
        "rank": 0,
        "ops": [asdict(op_rec)],
        "layers": [],
    }
    sess.register_eager_report({**base, "analysis": costs.analyze_recorded(base)})
    summary = sess.stop_and_export(trace_path=tmp_path / "trace.json.gz")
    assert (
        summary["dropped_records"] == dropped_records
        and summary["parse_errors"] == parse_errors
    )
    assert len(summary["scopes"]) == 1
    row = summary["scopes"][0]
    assert row["mfu_total"] is None and row["estimated_mbu"] is None
    assert "CUPTI activity incomplete" in (row["mfu_missing_reason"] or "")
    assert "CUPTI activity incomplete" in (row["mbu_missing_reason"] or "")


def test_cupti_replay_metadata_recycles_slots_and_per_slot_budget(
    tmp_path, monkeypatch
):
    # 600 KiB capture with 1 MiB per-slot limit and 2 slots:
    # recycling on finalize_replay_metadata allows 12 consecutive replays to all succeed.
    cap = _fake_replay_capture("slot-test")
    sess, _ = _cupti_session(
        monkeypatch, "slot-test", max_metadata_bytes=1 << 20, metadata_slots=2
    )
    sess.start()
    for i in range(12):
        _replay_step(sess, f"slot-test:r0:s{i}", i, cap, finalize=True)
    assert sess._outstanding_replay_slots == 0 and sess._outstanding_pinned_bytes == 0
    assert all(
        r["decoded_snaps"] == {("op0", "val"): (42,)} and not r["metadata_overflow"]
        for r in sess._replays
    )
    assert (
        sess.stop_and_export(trace_path=tmp_path / "recycled.json.gz")[
            "metadata_overflow_replays"
        ]
        == 0
    )

    # Without completing/recycling, exceeding metadata_slots=2 overflows cleanly and reports count.
    sess.start()
    for i in range(4):
        _replay_step(sess, f"slot-test:r0:ov{i}", i, cap)
    # Prevent CPU-tensor auto-drain by simulating in-flight CUDA events on first 2 slots.
    sess.abort()
    sess.start()
    for i in range(4):
        _replay_step(
            sess, f"slot-test:r0:ov2_{i}", i, cap, event=_FakeEvent(ready=False)
        )
    assert (
        sess.stop_and_export(trace_path=tmp_path / "overflow.json.gz")[
            "metadata_overflow_replays"
        ]
        == 2
    )


def test_cupti_concurrent_drain_and_finalize_single_release(tmp_path, monkeypatch):
    from tokenspeed_kernel import profile_cupti

    sess, _ = _cupti_session(
        monkeypatch, "race-test", max_metadata_bytes=1 << 20, metadata_slots=4
    )
    orig_decode = profile_cupti._decode_snapshot_values
    decode_lock, decode_calls = threading.Lock(), 0

    def _tracked_decode(host_buf, snapshots):
        nonlocal decode_calls
        time.sleep(0.0005)
        with decode_lock:
            decode_calls += 1
        return orig_decode(host_buf, snapshots)

    monkeypatch.setattr(profile_cupti, "_decode_snapshot_values", _tracked_decode)
    cap_bytes = 600 * 1024
    cap = _fake_replay_capture("race-test", cap_bytes=cap_bytes)
    sess.start()
    try:
        # Keep one sentinel replay pending so any double decrement drops slots to 0 instead of 1.
        _replay_step(sess, "race:r0:sentinel", 0, cap, event=_FakeEvent(ready=False))
        assert (
            sess._outstanding_replay_slots == 1
            and sess._outstanding_pinned_bytes == cap_bytes
        )

        rounds = 40
        for i in range(1, rounds + 1):
            step_id = f"race:r0:s{i}"
            _replay_step(sess, step_id, i, cap, event=_FakeEvent(ready=True))
            assert (
                sess._outstanding_replay_slots == 2
                and sess._outstanding_pinned_bytes == 2 * cap_bytes
            )

            barrier, errors = threading.Barrier(2), []

            def _run(fn):
                try:
                    barrier.wait()
                    fn()
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [
                threading.Thread(target=_run, args=(sess._drain_completed_replays,)),
                threading.Thread(
                    target=_run, args=(partial(sess.finalize_replay_metadata, step_id),)
                ),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert not errors
            assert (
                sess._outstanding_replay_slots == 1
                and sess._outstanding_pinned_bytes == cap_bytes
            )
            assert step_id not in sess._outstanding_replays
            assert sess._replays[-1]["decoded_snaps"] == {("op0", "val"): (42,)}
            assert sess._replays[-1]["host_buf"] is None

        assert decode_calls == rounds
        sess.finalize_replay_metadata("race:r0:sentinel")
        assert (
            sess._outstanding_replay_slots == 0 and sess._outstanding_pinned_bytes == 0
        )
        assert not sess._outstanding_replays and decode_calls == rounds + 1
    finally:
        sess.abort()


def test_cupti_drain_polls_only_outstanding_replays_not_history(tmp_path, monkeypatch):
    class _NoScanList(list):
        def __init__(self, items):
            super().__init__(items)
            self.scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

        def __getitem__(self, idx):
            self.scans += 1
            return super().__getitem__(idx)

    cap_bytes = 64
    cap = _fake_replay_capture("hist-test", cap_bytes=cap_bytes, val=77)
    sess, _ = _cupti_session(
        monkeypatch, "hist-test", max_metadata_bytes=1 << 20, metadata_slots=4
    )
    sess.start()
    for i in range(500):
        _replay_step(sess, f"hist:r0:s{i}", i, cap, finalize=True)
    assert len(sess._replays) == 500 and not sess._outstanding_replays

    pending_ev, ready_ev = _FakeEvent(ready=False), _FakeEvent(ready=True)
    _replay_step(sess, "hist:r0:inflight_pending", 500, cap, event=pending_ev)
    ready_replay = _replay_step(
        sess, "hist:r0:inflight_ready", 501, cap, event=ready_ev
    )
    pending_ev.queries = 0

    tracked_history = _NoScanList(sess._replays)
    sess._replays = tracked_history
    sess._drain_completed_replays()
    assert (
        tracked_history.scans == 0 and ready_ev.queries == 1 and pending_ev.queries == 1
    )
    assert ready_replay["step_id"] not in sess._outstanding_replays
    assert ready_replay["decoded_snaps"] == {("op0", "val"): (77,)}
    assert "hist:r0:inflight_pending" in sess._outstanding_replays
    assert (
        sess._outstanding_replay_slots == 1
        and sess._outstanding_pinned_bytes == cap_bytes
    )

    sess._replays = list(tracked_history)
    summary = sess.stop_and_export(trace_path=tmp_path / "hist.json.gz")
    assert summary["replays"] == 502
    assert sess._outstanding_replay_slots == 0 and sess._outstanding_pinned_bytes == 0


def test_cupti_stop_and_export_disables_native_cupti_on_error(tmp_path, monkeypatch):
    fake_ext = _FakeCuptiExt(strict_active=True)
    saw_active_in_cost_rule: list[bool] = []
    costs = CostRegistry()

    def _failing_cost(_op):
        saw_active_in_cost_rule.append(fake_ext.active)
        raise RuntimeError("custom cost rule failure")

    costs.register("failing_rule", _failing_cost)
    sess, _ = _cupti_session(monkeypatch, "err-test", ext=fake_ext, costs=costs)

    # 1. Custom cost rule raising during eager session.report() must propagate the error
    #    after native CUPTI has already been flushed and disabled.
    sess.start()
    assert fake_ext.active is True

    @profile_function("custom", "fail_impl", profile=OpProfile("failing_rule"))
    def _custom_op(x):
        return x

    eager_session = ProfileSession(
        run_id="err-test:eager:1", model_id="fixture", rank=0, backend="none"
    )
    observer = sess.make_eager_observer()
    with eager_session.observe(observer), eager_session.iteration(iter_id=1):
        _custom_op(torch.zeros(4))
    sess.register_pending_eager(eager_session, observer)
    with pytest.raises(RuntimeError, match="custom cost rule failure"):
        sess.stop_and_export(trace_path=tmp_path / "fail-cost.json.gz")
    assert (
        saw_active_in_cost_rule == [False]
        and fake_ext.active is False
        and fake_ext.stop_calls == 1
    )
    assert sess._active is False and sess._pending_eager == []
    assert sess._outstanding_pinned_bytes == 0 and sess._outstanding_replay_slots == 0

    # 2. Failure before stop_and_flush (e.g. cuda.synchronize) must also disable native CUPTI
    #    and preserve the original exception.
    sess.start()
    assert fake_ext.active is True
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def _boom_sync():
        raise RuntimeError("pre-flush cuda sync failure")

    monkeypatch.setattr(torch.cuda, "synchronize", _boom_sync)
    with pytest.raises(RuntimeError, match="pre-flush cuda sync failure"):
        sess.stop_and_export(trace_path=tmp_path / "fail-sync.json.gz")
    assert (
        fake_ext.active is False and fake_ext.stop_calls == 2 and sess._active is False
    )


def test_review_blocker_and_major_regressions(monkeypatch):
    # 1. BLOCKER-1: watch_module hooks are tagged as read-only profile observers.
    mod = torch.nn.Linear(4, 4)
    session = ProfileSession(run_id="r", model_id="m", rank=0, backend="none")
    with session.watch_module(mod, layer_id=0, name="layers.0"):
        assert mod._forward_pre_hooks and mod._forward_hooks
        assert all(is_profile_observer_hook(h) for h in mod._forward_pre_hooks.values())
        assert all(is_profile_observer_hook(h) for h in mod._forward_hooks.values())
    assert not mod._forward_pre_hooks and not mod._forward_hooks

    # 2. BLOCKER-3: observer_scope preserves root exception without calling _diff()
    #    on an aborted capture stream, and never leaks _observer_depth on snapshot failure.
    class _AbortingNodes:
        def __init__(self):
            self.aborted = self.fail_first = False

        def snapshot(self):
            if self.fail_first:
                raise RuntimeError("snapshot boom")
            if self.aborted:
                raise RuntimeError("Graph capture is not active on this stream")
            return 1, set()

    nodes = _AbortingNodes()
    cap = _make_graph_capture(
        monkeypatch, nodes, session=session, capture_id="c-abort", max_scopes=8
    )
    with pytest.raises(ValueError, match="root capture error"):
        with cap.observer_scope():
            nodes.aborted = True
            raise ValueError("root capture error")
    assert cap._observer_depth == 0

    nodes.aborted, nodes.fail_first = False, True
    with pytest.raises(RuntimeError, match="snapshot boom"), cap.observer_scope():
        pass
    assert cap._observer_depth == 0

    # 3. MAJOR-5: fused gemm+swiglu kernel classifies as gemm, not activation.
    assert (
        classify_moe_kernel_substage("cutlass_90_gemm1_swiglu_quant_fp8_kernel")
        == "gemm"
    )

    # 4. MAJOR-1: GraphReplayCollector has a lock protecting step/record updates.
    collector = GraphReplayCollector()
    collector.record_selected_step()
    collector.emit({"event": "window_started"})
    assert collector.flush_ready()["selected_steps"] == 1
    assert len(collector.drain_records()) == 1 and collector.drain_records() == []


def test_nccl_all_to_all_cost_and_directional_utilization():
    costs = default_cost_registry(hbm_policy="logical_io_once")
    op = record(
        {
            "input": description((16384, 512)),
            "output": description((16384, 512)),
        },
        None,
        {"ranks": tuple(range(8)), "group_name": "ep"},
        {},
        "nccl_all_to_all",
        outputs={},
    )
    cost = costs.get("nccl_all_to_all")(op)
    assert cost.estimated_hbm_bytes is None
    assert cost.communication is not None
    assert cost.communication.collective == "all_to_all"
    assert cost.communication.world_size == 8
    assert cost.communication.total_bytes == 16384 * 512 * 2
    assert cost.communication.bus_bytes == pytest.approx(16384 * 512 * 2 * 7 / 8)

    # Asymmetric splits: 8 ranks, rank 0 receives 700 remote rows (0 sent),
    # rank 1 sends 100 remote rows (0 received).
    row_bytes = 512 * 2
    op_r0 = record(
        {
            "input": description((100, 512)),
            "output": description((800, 512)),
        },
        None,
        {
            "ranks": tuple(range(8)),
            "group_name": "ep",
            "input_split_sizes": (100, 0, 0, 0, 0, 0, 0, 0),
            "output_split_sizes": (100, 100, 100, 100, 100, 100, 100, 100),
            "comm_local_rank": 0,
        },
        {},
        "nccl_all_to_all",
        outputs={},
    )
    cost_r0 = costs.get("nccl_all_to_all")(op_r0)
    assert cost_r0.communication.bus_bytes == pytest.approx(700 * row_bytes)

    op_r1 = record(
        {
            "input": description((100, 512)),
            "output": description((0, 512)),
        },
        None,
        {
            "ranks": tuple(range(8)),
            "group_name": "ep",
            "input_split_sizes": (100, 0, 0, 0, 0, 0, 0, 0),
            "output_split_sizes": (0, 0, 0, 0, 0, 0, 0, 0),
            "comm_local_rank": 1,
        },
        {},
        "nccl_all_to_all",
        outputs={},
    )
    cost_r1 = costs.get("nccl_all_to_all")(op_r1)
    assert cost_r1.communication.bus_bytes == pytest.approx(100 * row_bytes)


def test_nccl_all_to_all_route_leaves_directional_transport_unavailable(
    monkeypatch,
):
    from tokenspeed_kernel import profile_communication as comm

    monkeypatch.setattr(
        comm,
        "_group_observation",
        lambda ranks, group_name: {
            "comm_group": f"nccl:{group_name!r}:{ranks}",
            "comm_world_size": len(ranks),
            "comm_ranks": ranks,
            "comm_rank": 0,
            "comm_topology": "single_node_nvswitch",
            "comm_placement": "single_node",
        },
    )
    meta: dict[str, object] = {}
    monkeypatch.setattr(comm, "current_op_metadata", lambda: meta)
    comm.record_communication_route(
        ranks=(0, 1),
        group_name="ep",
        backend="nccl",
        workspace=None,
        algorithm="all_to_all",
        protocol=None,
    )
    assert meta["comm_backend"] == "nccl"
    assert meta["comm_algorithm"] == "all_to_all"
    assert "comm_transport" not in meta
    assert "comm_payload_model" not in meta


def test_grouped_experts_kernel_routing_divides_by_groups_and_respects_compute_contract():
    from tokenspeed_kernel.profile_costs import diagnostic_grouped_experts_cost

    base_scalars = {
        "route_policy": "kernel_routing",
        "expert_placement": "trivial",
        "enable_eplb": False,
        "redundant_experts": 0,
        "zero_experts": 0,
        "tp_size": 1,
        "dcp_size": 1,
        "all_to_all": False,
        "shared_projection": False,
        "do_finalize": True,
        "hidden_dim": 64,
        "useful_intermediate": 32,
        "allocated_intermediate": 32,
        "local_experts": 4,
        "num_experts": 32,
        "ep_size": 8,
        "ep_rank": 0,
        "group_count": 8,
        "logical_tokens": 8,
        "moe_top_k": 2,
        "weight_format": "unquant",
        "scale_block_shape": None,
    }
    inputs = {
        "hidden_states": description((64, 64)),
        "w13": description((4, 64, 64)),
        "w2": description((4, 64, 32)),
    }
    out = description((64, 64))
    op = record(
        inputs,
        out,
        {**base_scalars, "compute_type": "bf16_tensor"},
        {},
        "diagnostic_grouped_experts",
    )
    cost = diagnostic_grouped_experts_cost(op)
    # 64 group-major rows across 8 groups -> 8 local rows * topk=2 -> 16 routes.
    assert cost.useful_flops == 6 * 16 * 64 * 32
    assert cost.compute_type == "bf16_tensor"

    # Without an explicit compute contract, compute_type must remain None (no fallback).
    op_no_ct = record(inputs, out, base_scalars, {}, "diagnostic_grouped_experts")
    cost_no_ct = diagnostic_grouped_experts_cost(op_no_ct)
    assert cost_no_ct.compute_type is None

    # Autocast must also withhold compute_type.
    op_autocast = replace(op, autocast_enabled=True)
    assert diagnostic_grouped_experts_cost(op_autocast).compute_type is None

    # Non-divisible group-major rows must fail fast.
    bad_inputs = {**inputs, "hidden_states": description((65, 64))}
    op_bad = record(
        bad_inputs,
        description((65, 64)),
        base_scalars,
        {},
        "diagnostic_grouped_experts",
    )
    with pytest.raises(ValueError, match="divisible"):
        diagnostic_grouped_experts_cost(op_bad)


def test_invariant_decode_cost_window_zero_multiquery_dtype_and_eager_seqlens():
    from tokenspeed_kernel.ops.attention.mha._triton.invariant_decode import (
        invariant_decode_attention_fwd,
    )

    costs = default_cost_registry(hbm_policy="logical_io_once")
    q_bf16 = description((4, 8, 64), dtype="torch.bfloat16")
    k_bf16 = description((64, 2, 64), dtype="torch.bfloat16")
    v_bf16 = description((64, 2, 64), dtype="torch.bfloat16")
    o_bf16 = description((4, 8, 64), dtype="torch.bfloat16")

    # window_left=0 with sink=2, max_seqlen_q=4, seq_len=20:
    # row_ends = [17, 18, 19, 20]; each attends to 1 (window_left+1) + 2 (sink) = 3 keys -> 12 total.
    # first_end=17 -> kv_lo=16 -> sink_len=2, kv_rows = 2 + (20 - 16) = 6.
    op_w0 = record(
        {"q": q_bf16, "k_buffer": k_bf16, "v_buffer": v_bf16, "o": o_bf16},
        None,
        {"max_seqlen_q": 4, "window_left": 0, "window_sink": 2},
        {"cache_seqlens": (20,)},
        "invariant_decode",
        outputs={},
    )
    cost_w0 = costs.get("invariant_decode")(op_w0)
    assert cost_w0.useful_flops == 2 * 8 * 12 * (64 + 64)
    assert cost_w0.logical_read_bytes == q_bf16.logical_bytes + 6 * 2 * (
        64 * 2 + 64 * 2
    )
    assert cost_w0.compute_type == "bf16_tensor"

    # FP16 uses fp16_tensor; FP32 and autocast withhold compute_type.
    q_fp16 = description((1, 8, 64), dtype="torch.float16")
    k_fp16 = description((16, 2, 64), dtype="torch.float16")
    v_fp16 = description((16, 2, 64), dtype="torch.float16")
    o_fp16 = description((1, 8, 64), dtype="torch.float16")
    op_fp16 = record(
        {"q": q_fp16, "k_buffer": k_fp16, "v_buffer": v_fp16, "o": o_fp16},
        None,
        {"max_seqlen_q": 1, "window_left": -1, "window_sink": 0},
        {"cache_seqlens": (10,)},
        "invariant_decode",
        outputs={},
    )
    assert costs.get("invariant_decode")(op_fp16).compute_type == "fp16_tensor"
    assert (
        costs.get("invariant_decode")(
            replace(op_fp16, autocast_enabled=True)
        ).compute_type
        is None
    )

    q_fp32 = description((1, 8, 64), dtype="torch.float32")
    op_fp32 = record(
        {"q": q_fp32, "k_buffer": k_fp16, "v_buffer": v_fp16, "o": o_fp16},
        None,
        {"max_seqlen_q": 1, "window_left": -1, "window_sink": 0},
        {"cache_seqlens": (10,)},
        "invariant_decode",
        outputs={},
    )
    assert costs.get("invariant_decode")(op_fp32).compute_type is None

    # Verify eager profiling records cache_seqlens without needing replay step_seq_lens.
    from tokenspeed_kernel.ops.attention.mha._triton import invariant_decode as inv_mod

    class _NoopKernel:
        def __getitem__(self, _grid):
            return lambda *a, **k: None

    orig_kernel = inv_mod._invariant_decode_kernel
    inv_mod._invariant_decode_kernel = _NoopKernel()
    try:
        sess = ProfileSession(run_id="inv-eager", model_id="m", rank=0, backend="none")
        q_t = torch.zeros((2, 8, 64), dtype=torch.bfloat16)
        k_t = torch.zeros((64, 2, 64), dtype=torch.bfloat16)
        v_t = torch.zeros((64, 2, 64), dtype=torch.bfloat16)
        o_t = torch.zeros_like(q_t)
        pt_t = torch.zeros((1, 4), dtype=torch.int32)
        sl_t = torch.tensor([10], dtype=torch.int32)
        with sess.iteration(iter_id=0):
            invariant_decode_attention_fwd(
                q_t, k_t, v_t, o_t, pt_t, sl_t, 2, 16, 0, 1, 1.0
            )
        rep = sess.report(costs=costs)
        assert rep["ops"][0]["tensor_values"]["cache_seqlens"] == (10,)
        assert rep["analysis"]["ops"][0]["cost"]["useful_flops"] == 2 * 8 * 4 * (
            64 + 64
        )
    finally:
        inv_mod._invariant_decode_kernel = orig_kernel


def test_hardware_profile_validates_comm_cuda_and_rejects_unverified_device(
    monkeypatch,
):
    import subprocess

    hw_base = {
        "name": "Test CUDA H200",
        "source": "Test datasheet",
        "device": {
            "vendor": "NVIDIA",
            "sku": "H200",
            "form_factor": "SXM",
            "memory_gb": 141,
            "power_watts": 700,
            "partition": "full_device",
            "match_names": ["NVIDIA H200"],
        },
        "units": {"compute": "FLOP/s", "hbm": "byte/s"},
        "hbm_bytes_per_second": 4.8e12,
        "bandwidth_source_id": "src1",
        "compute_flops_per_second": {"bf16_tensor": 989.5e12},
        "compute_metadata": {
            "bf16_tensor": {
                "precision": "bf16",
                "engine": "tensor",
                "sparsity": "dense",
                "source_id": "src1",
                "published_value": 989.5,
                "published_unit": "TFLOP/s",
                "published_sparsity": "dense",
                "dense_conversion_factor": 1,
            }
        },
        "sources": [
            {
                "id": "src1",
                "title": "Datasheet",
                "url": "https://example.com/spec",
                "accessed": "2026-12-27",
            }
        ],
    }
    # Structured profile fields without device metadata must be rejected.
    with pytest.raises(
        ValueError, match="Structured hardware profile fields require device metadata"
    ):
        HardwareProfile(**{k: v for k, v in hw_base.items() if k != "device"})

    # Omitting explicit published_sparsity / dense_conversion_factor must be rejected
    # so sparse datasheet numbers cannot silently load as dense peaks.
    missing_sparsity_meta = {
        k: v
        for k, v in hw_base["compute_metadata"]["bf16_tensor"].items()
        if k not in ("published_sparsity", "dense_conversion_factor")
    }
    with pytest.raises(
        ValueError, match="Published sparsity requires an explicit dense conversion"
    ):
        HardwareProfile(
            **{
                **hw_base,
                "compute_flops_per_second": {"bf16_tensor": 1979e12},
                "compute_metadata": {
                    "bf16_tensor": {**missing_sparsity_meta, "published_value": 1979}
                },
            }
        )

    # Malformed communication_capacities must fail validation on structured profiles.
    with pytest.raises(ValueError, match="Communication capacity"):
        HardwareProfile(**{**hw_base, "communication_capacities": [{"id": "bad"}]})

    hw = HardwareProfile(**hw_base)
    # Unsupported non-CUDA/non-NPU runtime device must raise instead of fabricating identity.
    with pytest.raises(ValueError, match="unsupported for device type"):
        hw.validate_runtime_device(torch.device("cpu"))

    # CUDA validation populates partition via nvidia-smi and matches cache.
    fake_uuid = "11111111-2222-3333-4444-555555555555"
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(
            name="NVIDIA H200", total_memory=int(141e9), uuid=fake_uuid
        ),
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            stdout=f"GPU 0: NVIDIA H200 (UUID: GPU-{fake_uuid})\n"
        ),
    )
    validated = hw.validate_cuda_device(0)
    assert validated.selection["status"] == "explicit_selection_checked"
    assert validated.matches_validated_cuda_device(0) is True


def test_cupti_eager_discard_defers_without_stream_sync_and_replay_bounds_seq_lens(
    tmp_path, monkeypatch
):
    sess, _ = _cupti_session(
        monkeypatch, "sync-bound-test", max_metadata_bytes=64, metadata_slots=2
    )
    sess.start()
    obs = sess.make_eager_observer(max_metadata_bytes=64)

    class _NoSyncStream:
        def synchronize(self):
            raise AssertionError("discard() must not synchronize CUDA streams")

    created_events: list[_FakeEvent] = []

    class _RecordedFakeEvent(_FakeEvent):
        def __init__(self):
            super().__init__(ready=False)
            self.recorded_on = None
            created_events.append(self)

        def record(self, stream):
            self.recorded_on = stream

    monkeypatch.setattr(torch.cuda, "Event", _RecordedFakeEvent)
    assert sess._reserve_pinned_bytes(32) is True
    obs._pending.append(({}, "x", torch.zeros(32, dtype=torch.uint8), 32))
    obs._pending_bytes = 32
    obs._streams.add(_NoSyncStream())

    # discard() must NOT call stream.synchronize(); it defers until event is ready.
    obs.discard()
    assert len(created_events) == 1
    assert sess._outstanding_pinned_bytes == 32
    sess._drain_completed_replays()
    assert sess._outstanding_pinned_bytes == 32
    created_events[0].ready = True
    sess._drain_completed_replays()
    assert sess._outstanding_pinned_bytes == 0

    # replay_scope() with CUDA-like seq_lens must respect pinned budget and recycle.
    cap_empty = SimpleNamespace(
        used=0, storage=torch.empty(0, dtype=torch.uint8), report=None
    )
    # Build a fake CUDA tensor view by monkeypatching device/is_cuda on a tiny host tensor.
    # Instead, test real CUDA tensor when available, or validate overflow/recycle via pool.
    if torch.cuda.is_available():
        sl = torch.tensor([12, 24], dtype=torch.int32, device="cuda")
        with sess.replay_scope(
            step_id="sl:s0", iter_id=0, capture=cap_empty, geometry={}, seq_lens=sl
        ):
            pass
        assert sess._outstanding_pinned_bytes == 8
        assert sess._outstanding_replay_slots == 1
        sess.finalize_replay_metadata("sl:s0")
        assert sess._outstanding_pinned_bytes == 0
        assert sess._outstanding_replay_slots == 0
        assert sess._replays[-1]["geometry"]["step_seq_lens"] == [12, 24]
    sess.abort()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_dsa_prefill_metadata_handles_strided_slots_negative_prefix_and_empty():
    @profile_function(
        "attention",
        "dsa_prefill_test",
        profile=OpProfile("none", metadata_preparer=_prepare_dsa_prefill_metadata),
    )
    def _dsa_op(topk_slots, topk_lens, kv_cache):
        return topk_slots

    session = ProfileSession(run_id="dsa-meta", model_id="m", rank=0, backend="torch")
    base = torch.tensor(
        [[7, -1, 5, 9], [3, 4, -1, 8]], dtype=torch.int32, device="cuda"
    )
    strided = base[:, :3]
    assert not strided.is_contiguous()
    topk_lens = torch.tensor([2, 5], dtype=torch.int32, device="cuda")
    kv_cache = torch.empty((16, 4), dtype=torch.bfloat16, device="cuda")

    with session.iteration(iter_id=0):
        _dsa_op(strided, topk_lens, kv_cache)
        _dsa_op(
            torch.empty((0, 4), dtype=torch.int32, device="cuda"),
            torch.empty((0,), dtype=torch.int32, device="cuda"),
            kv_cache,
        )
    report = session.report(costs=CostRegistry())
    assert report["ops"][0]["tensor_values"]["dsa_kv_summary"] == (3, 3)
    assert report["ops"][1]["tensor_values"]["dsa_kv_summary"] == (0, 0)


def test_external_registry_impl_does_not_inherit_builtin_engine_contract():
    reg = KernelRegistry()
    ext_spec = KernelSpec(
        family="gemm",
        mode="mm",
        name="triton_mm_fp8_blockscale",
        solution="triton",
        registration_module="external_plugin.custom_gemm",
    )
    assert default_engine_contract(ext_spec) is not None

    def _custom_impl(a, b):
        return a @ b

    _custom_impl.__module__ = "external_plugin.custom_gemm"
    reg.register(ext_spec, _custom_impl, profile=OpProfile("custom_rule"))
    wrapped_ext = reg.get_impl("triton_mm_fp8_blockscale")
    assert wrapped_ext is not None

    builtin_reg = KernelRegistry()
    builtin_spec = KernelSpec(
        family="gemm",
        mode="mm",
        name="triton_mm_fp8_blockscale",
        solution="triton",
        registration_module="tokenspeed_kernel.ops.gemm.triton",
    )

    def _builtin_impl(a, b):
        return a @ b

    _builtin_impl.__module__ = "tokenspeed_kernel.ops.gemm.triton"
    builtin_reg.register(builtin_spec, _builtin_impl, profile=OpProfile("custom_rule"))
    wrapped_builtin = builtin_reg.get_impl("triton_mm_fp8_blockscale")
    assert wrapped_builtin is not None

    session = ProfileSession(run_id="ext-eng", model_id="m", rank=0, backend="none")
    with session.iteration(iter_id=0):
        wrapped_ext(torch.ones((2, 2)), torch.ones((2, 2)))
        wrapped_builtin(torch.ones((2, 2)), torch.ones((2, 2)))
    assert len(session.ops) == 2
    assert session.ops[0].scalar_args["selected_engine_contract_id"] is None
    assert session.ops[1].scalar_args["selected_engine_contract_id"] == (
        "gemm.triton_mm_fp8_blockscale.fp8_e4m3_tensor"
    )


def test_cost_registry_analyze_preserves_layer_occurrence_and_model_name():
    from tokenspeed_kernel.numerics.torch.gemm import torch_mm

    class _MatmulMod(torch.nn.Module):
        def forward(self, a, b):
            return torch_mm(a, b, None, None, torch.bfloat16)

    target_layer = _MatmulMod()
    draft_layer = _MatmulMod()
    session = ProfileSession(run_id="occ", model_id="m", rank=0, backend="none")
    a = torch.ones((4, 4), dtype=torch.bfloat16)
    b = torch.ones((4, 4), dtype=torch.bfloat16)
    with (
        session.watch_module(
            target_layer, layer_id=0, name="model.layers.0", model_name="TargetModel"
        ),
        session.watch_module(
            draft_layer, layer_id=0, name="draft.layers.0", model_name="DraftModel"
        ),
        session.iteration(iter_id=0),
    ):
        target_layer(a, b)
        draft_layer(a, b)
    analysis = default_cost_registry(hbm_policy="logical_io_once").analyze(session)
    assert len(analysis["layers"]) == 2
    assert [
        (ly["layer_id"], ly["occurrence"], ly["model_name"])
        for ly in analysis["layers"]
    ] == [
        (0, 0, "TargetModel"),
        (0, 1, "DraftModel"),
    ]
    assert [op["occurrence"] for op in analysis["ops"]] == [0, 1]


def test_cupti_uncovered_kernels_excludes_skipped_steps_and_keeps_selected_step_unattributed(
    tmp_path, monkeypatch
):
    ext = _FakeCuptiExt(
        kernels=[
            (
                "warmup_kernel",
                0,
                7,
                1000,
                2000,
                101,
                0,
                0,
                1,
                1,
                1,
                128,
                1,
                1,
                32,
                0,
                0,
            ),
            (
                "selected_unattributed_kernel",
                0,
                7,
                3000,
                4000,
                102,
                0,
                0,
                1,
                1,
                1,
                128,
                1,
                1,
                32,
                0,
                0,
            ),
        ],
        external_corrs={102: 1 << 32},
    )
    sess, _ = _cupti_session(monkeypatch, "sel-cov", ext=ext)
    sess.start()
    with sess.selected_step_scope():
        pass
    summary = sess.stop_and_export(trace_path=tmp_path / "trace.json.gz")
    assert summary["uncovered_kernel_count"] == 1
    assert summary["uncovered_kernels"][0]["name"] == "selected_unattributed_kernel"


def test_profiling_start_shape_capture_registers_exit_handlers_once(monkeypatch):
    import atexit

    from tokenspeed_kernel import profiling as prof_mod

    registered: list = []
    monkeypatch.setattr(atexit, "register", lambda fn: registered.append(fn))
    prof_mod.start_shape_capture()
    prof_mod.start_shape_capture()
    prof_mod.ShapeCapture.get().enabled = False
    assert registered == [
        prof_mod._atexit_stop_profiling,
        prof_mod._atexit_stop_shape_capture,
    ]

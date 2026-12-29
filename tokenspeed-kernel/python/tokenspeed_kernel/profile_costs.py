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

"""Explicit cost rules for dense matmul, attention and collective traffic."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import partial
from math import prod
from typing import NoReturn

from tokenspeed_kernel.op_profile import (
    ComputeComponent,
    CostRegistry,
    OpCost,
    OpRecord,
    TensorDescription,
)

_PAIR = ("return[0]", "return[1]")
_HALF_DTYPES = frozenset(("torch.float16", "torch.bfloat16"))
_FLOAT_DTYPES = _HALF_DTYPES | {"torch.float32"}
_INDEX_DTYPES = frozenset(("torch.int32", "torch.int64"))
_FP8_DTYPES = frozenset(("torch.float8_e4m3fn", "torch.float8_e4m3fnuz"))
_NVFP4_DTYPES = frozenset(("torch.uint8", "torch.float4_e2m1fn_x2"))
_FP8_SCALE_DTYPES = frozenset(
    ("torch.float32", "torch.uint8", "torch.int32", "torch.float8_e8m0fnu")
)
_LAUNCH_KEYS = tuple(
    [
        "name",
        "grid",
        "block",
        "registers_per_thread",
        "static_shared_memory",
        "dynamic_shared_memory",
        "cluster",
    ]
)
_HBM_ONCE_DENSE = (
    "HBM estimate assumes one operand read and one final output write; cache reuse, reloads, intermediate buffers and workspace excluded",
)
_FP8_BLOCK_HEAD = (
    "useful matmul FLOPs; quantization, scale arithmetic and padding excluded",
    "activation quantization occurs before this GEMM scope",
)
_FP8_BLOCK_TAIL = (
    "boundary IO read/write once; temporary scale layouts and reloads excluded",
    "logical IO does not establish physical HBM traffic",
)
_DSA_BASE = (
    "useful sparse QK^T and PV matmuls over actual valid selected KV tokens",
    "softmax, scaling and masked padding slots excluded from useful FLOPs",
)
_SMALL_BASE = ("logical boundary tensor regions once; not measured HBM traffic",)
_NO_RELOADS = "logical IO estimate excludes physical reloads and cache effects"
_EXPLICIT_PEAK = (
    "compute peak requires an explicit implementation contract or execution decision"
)
_AR_NORM_BASE = (
    "full RMSNorm epilogue on every rank for both one-shot and two-shot",
    "5*T*H useful FLOPs: residual add plus RMSNorm; per-row scalars and rsqrt excluded",
    "collective reduction arithmetic excluded from model useful FLOPs",
    "normalized AllReduce bus bytes use the original input dtype and full tensor size",
    "bandwidth and MFU divide by the whole scope window, not a communication-only time",
    "logical IO counts boundary tensors once; protocol buffers, cache reuse and reloads excluded",
    "FP32 RMSNorm arithmetic uses the FP32 SIMT reference peak; residual rounding may differ",
)
_POS_EXPERT_KEYS = [
    "hidden_dim",
    "num_experts",
    "local_experts",
    "tp_size",
    "ep_size",
    "dcp_size",
]

_ASSUMPTIONS: dict[str, tuple[str, ...]] = {
    "dense_mm.v1": (
        "unquantized dense A@B without padding or fusion",
        "each operand read once; output written once",
        "logical bytes do not measure HBM traffic",
    ),
    "dense_projection": (
        "useful dense matmul FLOPs only; bias, alpha and dtype conversions excluded",
        "output dtype does not select the compute peak",
        _EXPLICIT_PEAK,
        "logical IO does not establish physical HBM traffic",
    ),
    "dense_mv_split": (
        "useful dense matmul FLOPs only; split-weight decomposition work excluded",
        "output dtype does not select the compute peak",
        _EXPLICIT_PEAK,
        "logical IO counts the 3-plane BF16 split weight read once",
    ),
    "fp8_block_mm.v1": (
        *_FP8_BLOCK_HEAD,
        "FP8 storage does not establish the selected matrix engine; a reviewed mainloop/source-universe contract is required",
        *_FP8_BLOCK_TAIL,
    ),
    "fp8_block_mm.v2": (
        *_FP8_BLOCK_HEAD,
        "FP8 storage does not establish the selected matrix engine; explicit contract required",
        *_FP8_BLOCK_TAIL,
    ),
    "fp8_scaled_mm.v1": (
        "useful matmul FLOPs; quantization, scale/bias epilogue and padding excluded",
        "FP8 storage does not establish the selected matrix engine; explicit contract required",
        "boundary IO read/write once; reloads and workspace excluded",
        "logical IO does not establish physical HBM traffic",
    ),
    "nvfp4_mm.v1": (
        "useful matmul FLOPs use logical unpacked K (2 elements per packed FP4 byte)",
        "dequantization, block scales and alpha arithmetic excluded from useful FLOPs",
        "packed storage does not establish the selected matrix engine; explicit contract required",
        "boundary IO read/write once; reloads and workspace excluded",
    ),
    "grouped_bf16_projection.v1": (
        "useful batched matmul FLOPs 2*G*M*N*K across all groups",
        _EXPLICIT_PEAK,
        "boundary IO read/write once; reloads excluded",
    ),
    "fp8_token_group_128.v1": (
        "one FP32 rescale per input element; amax, scale formation and FP8 conversion excluded",
        "boundary input read and FP8 values/FP32 scales write once",
        "temporary scale layout copies, padded scale storage and physical reloads excluded",
        "FP8 output does not select a Tensor Core compute peak",
    ),
    "mla_nope_prologue.v1": (
        "NoPE copies query tail channels and stores one latent row per token",
        "absorbed query prefix and previously cached tokens are not accessed",
        "slot indices included; cache capacity and index arithmetic excluded",
        "casts, sanitization comparisons and data movement have no model FLOPs",
        "logical IO estimate assumes one read/write of touched slices, excluding cache effects",
    ),
    "mla_cache_copy": (
        "one combined cache row per slot lookup, counting each tensor's storage dtype",
        "destination arguments are writes only; untouched rows and page gaps excluded",
        "slot indices included; repeated slots counted per access without reading their values",
        "casts, sanitization comparisons and index arithmetic have no model FLOPs",
        _NO_RELOADS,
    ),
    "flashmla_decode.v1": (
        "useful QK/PV matmuls with lower-right causal alignment and actual visible lengths",
        "single-token decode uses every visible KV row, without causal halving",
        "softmax, scaling, split/combine arithmetic and padding excluded from useful FLOPs",
        "each request's visible latent rows read once, shared by QK/PV and all query heads/positions",
        "HBM estimate excludes split/combine workspace, tile reloads and cross-request cache reuse",
        "cache/table allocation capacity is not traffic; only referenced logical rows/pages counted",
    ),
    "attention_varlen.v1": (
        "packed native Q/K/V with exact per-request lengths and lower-right causal alignment",
        "useful QK/PV work only; softmax, scaling, softcap and padding excluded",
        "live logical boundary IO counted once, excluding padding; offsets, optional live lengths and returned LSE included",
        "HBM estimate excludes tiling reloads, intermediate workspace and cache effects",
    ),
    "attention_merge_state.v1": (
        "two multiplies and one add per output value with normalized row weights",
        "weight formation, normalization division, exp/log and LSE arithmetic excluded",
        "both partial values and LSEs read once; merged values and LSE written once",
        "in-place output is a write to existing inputs, not an additional read",
        "FP32 weighted value arithmetic selects the FP32 SIMT reference peak",
        _NO_RELOADS,
    ),
    "fused_add_rmsnorm.v1": (
        "5*N nominal fused residual-add + RMSNorm FLOPs",
        "per-row scalars, rsqrt, dtype conversions and reduction padding excluded",
        "FP32 arithmetic selects the FP32 SIMT reference peak",
        "in-place input and residual read once and written once",
    ),
    "dsa_once": (
        *_DSA_BASE,
        "unique referenced KV rows read once under logical_io_once; tile reloads excluded",
    ),
    "dsa_no_hbm": (
        *_DSA_BASE,
        "unique referenced KV row count unavailable past snapshot threshold; HBM traffic unavailable",
    ),
    "mha_decode_with_kvcache.v1": (
        "useful GQA QK^T and PV matmuls over attended window+sink KV tokens per request",
        "softmax, scaling, split-KV reduction and sink logits excluded from useful FLOPs",
        "attended KV cache rows read once per request under logical_io_once",
    ),
    "qkv_split.v1": (
        "pure QKV split/pack copy; zero model FLOPs",
        "live mixed_qkv rows read once and full split output buffers written once",
    ),
    "rmsnorm": (
        "4*N nominal RMSNorm FLOPs: square, sum, normalize and weight multiply",
        "per-row scalars, rsqrt, dtype conversions and reduction padding excluded",
        "FP32 arithmetic selects the FP32 SIMT reference peak, not the storage dtype peak",
        "one input/weight read and output write; in-place output is not an extra input",
        _NO_RELOADS,
    ),
    "causal_conv1d_prefill.v1": (
        "nominal depthwise convolution FLOPs; bias and SiLU excluded",
        "packed channels include all Q/K/V projections",
        "one input/weight read, output write and history read/write per sequence",
        "history estimate assumes initialized nonempty sequences; device masks unknown",
        "cache reuse, tile reloads and indexing metadata excluded from HBM estimate",
        "FP32 accumulation normalized to the FP32 SIMT FMA reference peak",
        "FP16/BF16 products may round before accumulation; MFU is not instruction-pipeline utilization",
    ),
    "gated_delta_prefill.v1": (
        "equivalent recurrence FLOPs; chunk factorization and recomputation excluded",
        "per token/head: K*V decay, 2*K*V prediction, V subtraction, 2*K*V update, 2*K*V readout",
        "normalization, nonlinear gates and featurewise beta scaling excluded",
        "one boundary input read and output write; intermediate chunk buffers excluded",
        "mixed-precision implementation; storage dtype does not select one compute peak",
    ),
    "conv_update": (
        "nominal useful depthwise convolution products; SiLU and indexing excluded",
        "ordinary one-token decode: W-1 initialized history elements per live channel read/write once, not the allocated pool",
        "logical IO policy, not physical HBM traffic; mixed operand-product/accumulation instruction precision remains unproven",
    ),
    "conv_update_bank": (
        "nominal useful depthwise convolution products; bias, SiLU and indexing arithmetic excluded",
        "one-token non-tree output-bank decode; pad_slot_id=-1 reads only its source index and leaves output/history unchanged; negative live destinations suppress history writes",
        "one logical input, weight, bias, index and source-history read; activation and nonnegative destination history written once",
        "aliased x still has a logical read and write; state-pool capacity and stride gaps excluded",
        "logical IO policy, not physical HBM traffic; operand-product/accumulation instruction precision remains unproven",
    ),
    "sampling_broadcast.v1": (
        "sampling support outside Model; Broadcast normalized payload uses its own NCCL-tests factor1, never AllReduce factor",
        "backend transport/placement unproven; no communication capacity normalization",
    ),
    "sampling_stop": (
        "named active sampling support outside Model; no model floating arithmetic",
        "slot-indexed stop-state IO unavailable; recorded bytes only a known index subtotal, never pool capacity",
    ),
    "nccl_collective.v1": (
        "total bytes already include dtype element size",
        "NCCL-tests per-rank normalized bus bytes, not physical link traffic",
        "equal partitions for ReduceScatter and AllGather",
        "reduction arithmetic excluded from model useful FLOPs",
        "collective work must join the timed stream before scope exit",
    ),
    "all_reduce_residual_rmsnorm.v1": _AR_NORM_BASE,
    "all_reduce_residual_rmsnorm_unfused.v1": (
        *_AR_NORM_BASE,
        "unfused NCCL and PyTorch epilogue; intermediate HBM traffic is not modeled",
    ),
    "nccl_all_gather.v1": (
        "NCCL-tests per-rank normalized bus bytes for AllGather",
        "logical boundary input shard read once and gathered output written once",
    ),
    "nccl_reduce_scatter.v1": (
        "NCCL-tests per-rank normalized bus bytes for ReduceScatter",
        "logical boundary full input read once and scattered shard written once",
    ),
    "rsag": (
        "Triton multimem RSAG collective normalized bus bytes",
        "logical boundary input read once and output written once; staging buffer copies excluded",
    ),
    "diagnostic_mla_project_value.v2": (
        "headwise useful value projection matmul; gate nonlinearities excluded",
        "boundary input/weight/gate read and returned output write once",
        "torch.bmm or unproven selected leaf has unknown engine; storage dtype is not instruction evidence",
    ),
    "diagnostic_mla_decode.v2": (
        "full causal DCP1; rank-local heads; useful QK and latent AV products; softmax/exp excluded",
        "logical_request_once.v2: cache union per original request across heads and query rows; metadata per actual interface row",
        "KV prologue writes and absorbed query/value projections outside this boundary are not counted twice",
        "optional enclosed value projection uses boundary IO; internal latent intermediates excluded",
        "actual selected leaf contract only; storage dtype does not identify execution engine",
        "logical IO estimate, not physical HBM traffic",
    ),
    "diagnostic_grouped_experts.v2": (
        "gate/up/down useful matmul FLOPs count local route instances; selected weights/scales count unique local experts",
        "useful intermediate is saved from constructor before padding; allocated intermediate comes from actual weight geometry",
        "global-ID contiguous EP ownership, Z0, expert TP1, no all-to-all, group-major live rows, finalized output",
        "logical boundary input/route metadata/output once; allocated selected weights and actual scale descriptions once",
        "activation quantization, permutation, nonlinearities, internal buffers and communication excluded; not full MoE Layer cost",
        "actual planned apply leaf recorded; private AOT/weight dtype does not prove an execution engine",
    ),
}
_SMALL_EXTRA = {
    "silu_mul.v1": (
        "two useful gate/up products; sigmoid SFU/division implementation excluded; local J from actual x",
    ),
    "vocab_shard_embedding.v1": (
        "actual unique local table-row working set; invalid/nonlocal rows write zero; allocated table capacity excluded",
    ),
    "distributed_argmax.v1": (
        "comparisons/integer IDs are zero model floating arithmetic; NVLS peer/synchronization IO not inferred from buffer capacity",
    ),
    "sampling_support.v1": (
        "named active sampling support outside Model; integer verification/update contributes zero model FLOPs",
    ),
}


def _fail(msg: str) -> NoReturn:
    raise ValueError(msg)


def _check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def launch_signature(kernel):
    if not isinstance(kernel, dict):
        return None
    selected = {k: kernel.get(k) for k in _LAUNCH_KEYS}
    bad = any(
        v is None or (isinstance(v, list) and any(x is None for x in v))
        for v in selected.values()
    )
    return None if bad else selected


def _eager_host_control_input(op_name, implementation, name, tensor):
    """Identify the reviewed prefill descriptor that never reaches CUDA."""
    return (
        op_name == "conv.causal_conv1d_prefill"
        and implementation == "triton_causal_conv1d_prefill"
        and name == "prefill_metadata.cu_seqlens_cpu"
        and tensor["device"] == "cpu"
        and tensor["dtype"] == "torch.int64"
        and tuple(tensor["shape"]) == (2,)
        and tuple(tensor["stride"]) == (1,)
        and tensor.get("storage_offset") == 0
        and tensor["logical_bytes"] == 16
    )


def _tensors(op: OpRecord, role: str, *inputs: str, outputs=("return",)):
    keys = inputs[0].split() if len(inputs) == 1 and " " in inputs[0] else inputs
    try:
        return tuple(op.inputs[k] for k in keys) + tuple(op.outputs[k] for k in outputs)
    except KeyError as exc:
        raise ValueError(f"Missing {role}: {exc}") from exc


def _first_output(op: OpRecord) -> TensorDescription | None:
    return op.outputs.get("return", op.outputs.get("return[0]"))


def _output_and_lse_bytes(op: OpRecord, out: TensorDescription) -> int:
    lse = op.outputs.get("return[1]")
    return out.logical_bytes + (lse.logical_bytes if lse is not None else 0)


def _bytes(*tensors: TensorDescription) -> int:
    return sum(t.logical_bytes for t in tensors)


def _rows_bytes(tensor: TensorDescription, live: int) -> int:
    return live * (tensor.logical_bytes // tensor.shape[0]) if live else 0


def _same_device(first, *others) -> bool:
    return all(t.device == first.device for t in others)


def _same_dtype_device(first, *others) -> bool:
    return all(t.dtype == first.dtype and t.device == first.device for t in others)


def _native_group(first, *others) -> bool:
    return first.dtype in _HALF_DTYPES and _same_dtype_device(first, *others)


def _colocated_dtypes(dev: str, dtypes, *tensors) -> bool:
    return all(t.dtype in dtypes and t.device == dev for t in tensors)


def _is_index(t: TensorDescription, dev: str | None = None, shape=None) -> bool:
    return (
        t.dtype in _INDEX_DTYPES
        and (dev is None or t.device == dev)
        and (shape is None or t.shape == shape)
    )


def _norm_shapes_ok(x, weight, ranks, *others) -> bool:
    return (
        len(x.shape) in ranks
        and min(x.shape) >= 1
        and weight.shape == (x.shape[-1],)
        and all(t.shape == x.shape for t in others)
    )


def _read_bytes(op: OpRecord, names: str) -> int:
    return sum(op.inputs[n].logical_bytes for n in names.split() if n in op.inputs)


def _trait(op: OpRecord, name: str):
    return op.scalar_args.get(name, op.static_traits.get(name))


def _positive_ints(*values) -> bool:
    return all(type(v) is int and v > 0 for v in values)


def _nonneg_int(v) -> bool:
    return type(v) is int and v >= 0


def _valid_ints(vals, lengths=None, *, min_val: int | None = None) -> bool:
    if vals is None or (lengths is not None and len(vals) not in lengths):
        return False
    return all(type(v) is int and (min_val is None or v >= min_val) for v in vals)


def _elem_bytes(tensor: TensorDescription) -> int:
    return tensor.logical_bytes // prod(tensor.shape)


def _element_bytes(tensor: TensorDescription) -> int:
    count, size = prod(tensor.shape), tensor.logical_bytes
    if count <= 0 or size <= 0 or size % count:
        _fail("Invalid logical tensor byte geometry")
    return size // count


def _cost(
    hbm: str,
    flops: int,
    reads: int,
    writes: int,
    rule: str,
    notes: str | tuple[str, ...] | None = None,
    ct: str | None = None,
    *,
    extra: tuple[str, ...] = (),
    components: tuple[ComputeComponent, ...] | None = None,
    comm: CollectiveTraffic | None = None,
    executed: int | None = None,
) -> OpCost:
    base = (
        notes
        if isinstance(notes, tuple)
        else _ASSUMPTIONS[rule if notes is None else notes]
    )
    return OpCost(
        useful_flops=flops,
        executed_flops=executed,
        logical_read_bytes=reads,
        logical_write_bytes=writes,
        estimated_hbm_bytes=reads + writes if hbm == "logical_io_once" else None,
        rule=rule,
        assumptions=base + extra,
        compute_type=ct,
        compute_components=components,
        communication=comm,
    )


def _wrap_rule(fn, hbm_policy: str, rule: str, notes: str | None = None):
    def evaluate(op: OpRecord) -> OpCost:
        res = fn(op)
        if isinstance(res, OpCost):
            return res
        flops, reads, writes, ct = res
        return _cost(hbm_policy, flops, reads, writes, rule, notes, ct)

    return evaluate


_ENGINE_SUFFIXES = ("_tensor", "_simt", "_cube", "_vector", "_mxu")


def _fp32_simt(op: OpRecord, tensor: TensorDescription) -> str | None:
    if op.autocast_enabled:
        return None
    if tensor.device.startswith("cuda:"):
        return "fp32_simt"
    if tensor.device.startswith("npu:"):
        sel = _selected_engine_contract(op)
        return sel[0] if sel is not None else "fp32_vector"
    return None


def _selected_engine_contract(op: OpRecord) -> tuple[str, str] | None:
    """Return (compute_type, contract_id) only for a valid single-leaf declaration."""
    a = op.scalar_args
    ct, cid = a.get("selected_compute_type"), a.get("selected_engine_contract_id")
    if not (
        isinstance(ct, str)
        and ct.endswith(_ENGINE_SUFFIXES)
        and isinstance(cid, str)
        and cid
    ):
        return None
    names = a.get("selected_kernel_names")
    types = a.get("selected_compute_types")
    ids = a.get("selected_engine_contract_ids")
    ok = (
        isinstance(names, (tuple, list))
        and len(names) == 1
        and isinstance(types, (tuple, list))
        and list(types) == [ct]
        and isinstance(ids, (tuple, list))
        and list(ids) == [cid]
    )
    return (ct, cid) if ok else None


def _matmul_compute_type(op: OpRecord, *operands: TensorDescription) -> str | None:
    if (
        op.autocast_enabled
        or not operands
        or any(not t.device.startswith(("cuda:", "npu:")) for t in operands)
    ):
        return None
    ct = _trait(op, "compute_type")
    if ct is None:
        sel = _selected_engine_contract(op)
        return sel[0] if sel is not None else None
    if not isinstance(ct, str) or not ct.endswith(_ENGINE_SUFFIXES):
        _fail("Explicit compute_type must identify precision and engine")
    return ct


def _quantized_gemm_cost(
    op: OpRecord,
    hbm: str,
    flops: int,
    reads: int,
    out: TensorDescription,
    rule: str,
    missing_reason: str,
    *operands: TensorDescription,
) -> OpCost:
    ct = _matmul_compute_type(op, *operands)
    if ct is None:
        comps = (ComputeComponent(flops, None, missing_reason=missing_reason),)
    else:
        sel = _selected_engine_contract(op)
        cid = (
            sel[1]
            if sel is not None and sel[0] == ct
            else op.scalar_args.get("compute_type_source")
        )
        comps = (ComputeComponent(flops, ct, contract_id=cid),)
    return _cost(hbm, flops, reads, out.logical_bytes, rule, ct=ct, components=comps)


@dataclass(frozen=True)
class DenseMatmulCost:
    """Dense A @ B without fusion or padding. Physical HBM traffic is unknown."""

    lhs: str
    rhs: str
    output: str

    def __call__(self, op: OpRecord) -> OpCost:
        lhs, rhs, out = _tensors(
            op, "GEMM tensor role", self.lhs, self.rhs, outputs=(self.output,)
        )
        if (len(lhs.shape), len(rhs.shape)) != (2, 2):
            _fail("DenseMatmulCost requires 2D operands")
        (m, k), (rhs_k, n) = lhs.shape, rhs.shape
        _check(k == rhs_k and out.shape == (m, n), "GEMM shapes do not match")
        flops, r, w = 2 * m * n * k, _bytes(lhs, rhs), out.logical_bytes
        ct = _matmul_compute_type(op, lhs, rhs)
        return _cost("unavailable", flops, r, w, "dense_mm.v1", ct=ct, executed=flops)


def _dense_projection(
    op: OpRecord,
    *,
    ndim: int,
    hbm_policy: str,
    lhs_name: str = "A",
    rhs_name: str = "B",
    allow_mixed_float: bool = False,
    rule: str | None = None,
) -> OpCost:
    """Count lhs @ rhs.transpose(-1, -2) for dense 2D/3D/MV/router GEMMs."""
    lhs, rhs, out = _tensors(op, "dense projection tensor role", lhs_name, rhs_name)
    if (len(lhs.shape), len(rhs.shape)) != (ndim, ndim):
        _fail("Dense projection operand ranks do not match the rule")
    bs = lhs.shape[:-2]
    mixed = (
        allow_mixed_float and lhs.dtype in _FLOAT_DTYPES and rhs.dtype in _FLOAT_DTYPES
    )
    if bs != rhs.shape[:-2] or (lhs.dtype != rhs.dtype and not mixed):
        _fail("Dense projection operands must match dtype and batch")
    (m, k), (n, rhs_k) = lhs.shape[-2:], rhs.shape[-2:]
    if k != rhs_k or out.shape != (*bs, m, n):
        _fail("Dense projection shapes do not match A @ B.transpose(-1, -2)")
    flops = 2 * (lhs.shape[0] if ndim == 3 else 1) * m * n * k
    r, w = _read_bytes(op, f"{lhs_name} {rhs_name} bias alpha"), out.logical_bytes
    rname, hbm = rule or f"dense_projection_{ndim}d.v1", hbm_policy
    ex = _HBM_ONCE_DENSE if hbm == "logical_io_once" else ()
    ct = _matmul_compute_type(op, lhs, rhs)
    return _cost(hbm, flops, r, w, rname, "dense_projection", ct, extra=ex)


_DENSE_MV_KW = dict(
    ndim=2, lhs_name="x", rhs_name="weight", allow_mixed_float=True, rule="dense_mv.v1"
)
_DENSE_ROUTER_KW = dict(
    ndim=2,
    lhs_name="hidden_states",
    rhs_name="weight",
    allow_mixed_float=True,
    rule="dense_router.v1",
)


def _dense_mv(op: OpRecord, *, hbm_policy: str) -> OpCost:
    """Count dense MV or split BF16x3 FP32 MV ``x @ weight.T``."""
    if "weight_split" in op.inputs and "weight" not in op.inputs:
        lhs, split, out = _tensors(op, "BF16x3 dense MV tensor role", "x weight_split")
        if (
            (len(lhs.shape), len(split.shape)) != (2, 3)
            or split.shape[0] != 3
            or not (lhs.dtype == split.dtype == "torch.bfloat16")
            or out.dtype != "torch.float32"
            or not _same_device(lhs, split, out)
        ):
            _fail(
                "BF16x3 MV requires BF16 x[M,K], BF16 weight_split[3,N,K] and FP32 out[M,N]"
            )
        (m, k), (_, n, rhs_k) = lhs.shape, split.shape
        if k != rhs_k or out.shape != (m, n):
            _fail("BF16x3 MV shapes do not match x @ weight.T")
        ex = _HBM_ONCE_DENSE if hbm_policy == "logical_io_once" else ()
        r, w, f = _bytes(lhs, split), out.logical_bytes, 2 * m * n * k
        ct = _matmul_compute_type(op, lhs, split)
        return _cost(hbm_policy, f, r, w, "dense_mv.v1", "dense_mv_split", ct, extra=ex)
    return _dense_projection(op, hbm_policy=hbm_policy, **_DENSE_MV_KW)


_FP8_SPECS = {
    "block_v1": (
        "block-scaled GEMM tensor",
        "fp8_block_mm.v1",
        "FP8 matrix mainloop engine unavailable: reviewed source/fallback universe or matching selected-engine proof required",
        "A B A_scales B_scales",
        frozenset(("torch.float8_e4m3fn",)),
        frozenset(("torch.bfloat16",)),
        frozenset(("torch.float32",)),
        "Expected colocated E4M3 operands, FP32 scales and BF16 output",
    ),
    "block_v2": (
        "block-scaled FP8 GEMM tensor",
        "fp8_block_mm.v2",
        "FP8 block-scaled mainloop engine unavailable: explicit contract required",
        "A B A_scales B_scales alpha",
        _FP8_DTYPES,
        _FLOAT_DTYPES,
        _FP8_SCALE_DTYPES,
        "Expected colocated FP8 operands, block scales and floating output",
    ),
    "scaled_v1": (
        "scaled FP8 GEMM tensor",
        "fp8_scaled_mm.v1",
        "Scaled FP8 matrix engine unavailable: explicit contract required",
        "A B A_scales B_scales alpha bias",
        _FP8_DTYPES,
        _FLOAT_DTYPES,
        frozenset(("torch.float32",)),
        "Expected colocated FP8 operands, FP32 scales and floating output",
    ),
}


def _fp8_matmul(op: OpRecord, *, hbm_policy: str, variant: str) -> OpCost:
    """Count 2D/3D block-scaled, MXFP8, or per-tensor/channel scaled FP8 GEMMs."""
    role, rule, missing, read_keys, a_dt, o_dt, s_dt, dtype_msg = _FP8_SPECS[variant]
    lhs, rhs, ls, rs, out = _tensors(op, role, "A B A_scales B_scales")
    if variant == "block_v1":
        if (len(lhs.shape), len(rhs.shape)) != (2, 2):
            _fail("Block-scaled GEMM requires 2D operands")
        bs, (m, k), (n, rhs_k) = (), lhs.shape, rhs.shape
        bad = (
            min(m, n, k) < 1
            or k != rhs_k
            or k % 128
            or n % 64
            or out.shape != (m, n)
            or ls.shape != (m, k // 128)
            or rs.shape != ((n + 127) // 128, k // 128)
        )
        _check(not bad, "Block-scaled GEMM shapes or 128-wide scales disagree")
    else:
        tag = "Block-scaled FP8" if variant == "block_v2" else "Scaled FP8"
        if len(lhs.shape) not in (2, 3) or len(rhs.shape) != len(lhs.shape):
            _fail(f"{tag} GEMM requires matching 2D or 3D operands")
        bs, (m, k) = lhs.shape[:-2], lhs.shape[-2:]
        if variant == "block_v2":
            n, rhs_k = rhs.shape[-2:]
            if (
                bs != rhs.shape[:-2]
                or min(*bs, m, n, k) < 1
                or k != rhs_k
                or out.shape != (*bs, m, n)
            ):
                _fail("Block-scaled FP8 GEMM operand/output shapes disagree")
        else:
            if (
                len(out.shape) != len(lhs.shape)
                or out.shape[:-2] != bs
                or out.shape[-2] != m
            ):
                _fail("Scaled FP8 GEMM output geometry disagrees with A")
            n, layout = out.shape[-1], _trait(op, "b_layout")
            valid_b = (
                {(n, k)}
                if layout == "NK"
                else {(k, n)} if layout == "KN" else {(k, n), (n, k)}
            )
            if (
                bs != rhs.shape[:-2]
                or min(*bs, m, n, k) < 1
                or rhs.shape[-2:] not in valid_b
            ):
                _fail("Scaled FP8 GEMM weight shape disagrees with A and output")
    if (
        lhs.dtype not in a_dt
        or rhs.dtype != lhs.dtype
        or out.dtype not in o_dt
        or not _colocated_dtypes(lhs.device, s_dt, ls, rs)
        or not _same_device(lhs, rhs, out)
    ):
        _fail(dtype_msg)
    flops, r = 2 * (bs[0] if bs else 1) * m * n * k, _read_bytes(op, read_keys)
    return _quantized_gemm_cost(op, hbm_policy, flops, r, out, rule, missing, lhs, rhs)


def _nvfp4_matmul(op: OpRecord, *, hbm_policy: str) -> OpCost:
    """2D NVFP4 GEMM supporting packed W4A4 and BF16-activation W4A16."""
    lhs, rhs, rhs_scale, out = _tensors(op, "NVFP4 GEMM tensor", "A B B_scales")
    if (len(lhs.shape), len(rhs.shape), len(out.shape)) != (2, 2, 2):
        _fail("NVFP4 GEMM requires 2D operands and output")
    m, n = lhs.shape[0], out.shape[1]
    if out.shape[0] != m or min(m, n) < 1 or rhs.dtype not in _NVFP4_DTYPES:
        _fail("NVFP4 GEMM output or packed weight geometry mismatch")
    if lhs.dtype in _NVFP4_DTYPES:
        lhs_scale = op.inputs.get("A_scales")
        _check(lhs_scale is not None, "W4A4 NVFP4 GEMM requires A_scales")
        kp, k = lhs.shape[1], lhs.shape[1] * 2
        if kp < 1 or rhs.shape not in {(kp, n), (n, kp)}:
            _fail("W4A4 NVFP4 GEMM packed K/N dimensions disagree")
        colocated = (lhs, rhs, lhs_scale, rhs_scale, out)
    elif lhs.dtype in _HALF_DTYPES:
        _check("A_scales" not in op.inputs, "W4A16 NVFP4 GEMM cannot carry A_scales")
        k = lhs.shape[1]
        if k < 2 or k % 2 or rhs.shape not in {(n, k // 2), (k // 2, n)}:
            _fail("W4A16 NVFP4 GEMM K/N dimensions disagree")
        colocated = (lhs, rhs, rhs_scale, out)
    else:
        _fail("NVFP4 GEMM requires packed FP4 or FP16/BF16 activations")
    if out.dtype not in _FLOAT_DTYPES or not _same_device(*colocated):
        _fail("NVFP4 GEMM requires colocated operands and floating output")
    r, f = _read_bytes(op, "A B A_scales B_scales alpha"), 2 * m * n * k
    miss = "NVFP4 matrix engine unavailable: explicit contract required"
    return _quantized_gemm_cost(
        op, hbm_policy, f, r, out, "nvfp4_mm.v1", miss, lhs, rhs
    )


def _grouped_bf16_projection(op: OpRecord):
    x, w, out = _tensors(op, "grouped BF16 projection tensor", "x weight")
    if (len(x.shape), len(w.shape), len(out.shape)) != (3, 3, 3):
        _fail("Grouped BF16 projection requires 3D x, weight and output")
    (m, g, k), (wg, n, wk) = x.shape, w.shape
    ok = min(m, g, n, k) >= 1 and (g, k, out.shape, x.dtype) == (
        wg,
        wk,
        (m, g, n),
        "torch.bfloat16",
    )
    if not ok or not _same_dtype_device(x, w, out):
        _fail("Grouped BF16 projection shapes, dtypes or devices disagree")
    return (
        2 * g * m * n * k,
        _bytes(x, w),
        out.logical_bytes,
        _matmul_compute_type(op, x, w),
    )


def _fp8_token_group_quant(op: OpRecord):
    if (
        _trait(op, "granularity") not in {"token_group", "token_group_128"}
        or _trait(op, "scale_encoding") != "float32"
    ):
        _fail("FP8 quantization cost requires 128-wide groups and FP32 scales")
    x, vals, scales = _tensors(op, "FP8 quantization tensor", "x", outputs=_PAIR)
    if (
        len(x.shape) != 2
        or min(x.shape) < 1
        or x.shape[-1] % 128
        or vals.shape != x.shape
        or scales.shape != (x.shape[0], x.shape[1] // 128)
        or x.dtype not in _HALF_DTYPES
        or vals.dtype != "torch.float8_e4m3fn"
        or scales.dtype != "torch.float32"
        or not _same_device(x, vals, scales)
    ):
        _fail("FP8 quantization requires matching values and [M,K/128] FP32 scales")
    return prod(x.shape), x.logical_bytes, _bytes(vals, scales), _fp32_simt(op, x)


def _mla_nope_prologue(op: OpRecord):
    if any(n.startswith(("rotary.", "expanded.")) for n in op.inputs):
        _fail("MLA NoPE prologue cost excludes RoPE and expanded attention")
    if "cache.write_mask" in op.inputs:
        _fail("MLA prologue masked write count is unavailable")
    q, q_pe, lat, cache, slots, out = _tensors(
        op,
        "MLA NoPE prologue tensor",
        "query q_pe latent_cache cache.kv_cache cache.slots",
        outputs=("return.query",),
    )
    if (len(q.shape), len(q_pe.shape), len(lat.shape)) != (3, 3, 2):
        _fail("MLA prologue requires query/q_pe[T,H,D] and latent[T,D]")
    t, h, d = q.shape
    bad = (
        min(t, h, d) < 1
        or (q_pe.shape[:2], lat.shape, out.shape) != ((t, h), (t, d), q.shape)
        or not 0 <= q_pe.shape[-1] < d
        or not _is_index(slots, shape=(t,))
        or len(cache.shape) not in (3, 4)
        or cache.shape[-2:] != (1, d)
        or prod(cache.shape[:-2]) < t
    )
    if bad:
        _fail("MLA prologue input, cache and output geometry disagree")
    if (
        not _native_group(q, q_pe, lat, out)
        or cache.dtype not in {q.dtype, "torch.bfloat16"}
        or not _same_device(q, cache, slots)
    ):
        _fail("MLA NoPE prologue requires colocated native FP16/BF16 tensors")
    row_bytes = cache.logical_bytes // prod(cache.shape[:-2])
    return 0, _bytes(q_pe, lat, slots), q_pe.logical_bytes + t * row_bytes, None


def _mla_cache_copy(op: OpRecord, *, scatter: bool):
    written_rows: int | None = None
    if scatter and "write_mask" in op.inputs:
        counts = op.tensor_values.get("write_mask_count")
        if not _valid_ints(counts, (1,), min_val=0):
            _fail("MLA cache masked write count is unavailable")
        written_rows = counts[0]
    cache, slots, nope, rope = _tensors(
        op,
        "MLA cache copy tensor",
        "kv_buffer loc cache_k_nope cache_k_rope",
        outputs=(),
    )
    bad_slots = len(slots.shape) != 1 or not _is_index(slots) or slots.stride != (1,)
    bad_cache = len(cache.shape) not in (3, 4) or min(cache.shape) < 1
    if bad_slots or bad_cache or cache.shape[-2] != 1 or cache.stride[-1] != 1:
        _fail("MLA copy requires slot indices and native cache rows")
    rows = slots.shape[0]
    if written_rows is not None and written_rows > rows:
        _fail("MLA cache masked write count exceeds slot count")
    bad = any(
        len(t.shape) not in (2, 3)
        or t.shape[0] != rows
        or prod(t.shape[1:-1]) != 1
        or t.stride[-1] != 1
        for t in (nope, rope)
    )
    if bad or cache.shape[-1] != nope.shape[-1] + rope.shape[-1]:
        _fail("MLA cache copy input/output row geometry disagrees")
    if not _same_device(cache, slots, nope, rope):
        _fail("MLA cache copy requires colocated tensors")
    active = rows if written_rows is None else written_rows
    cache_b = active * (cache.logical_bytes // prod(cache.shape[:-2]))
    split_total = _bytes(nope, rope)
    if scatter and written_rows is not None:
        split_b = 0 if rows == 0 else active * (split_total // rows)
    else:
        split_b = split_total
    if scatter:
        return (
            0,
            split_b + _read_bytes(op, "write_mask") + slots.logical_bytes,
            cache_b,
            None,
        )
    return 0, cache_b + slots.logical_bytes, split_b, None


_FLASH_MLA_SPARSE = tuple(
    [
        "indices",
        "attn_sink",
        "extra_k_cache",
        "extra_indices_in_kvcache",
        "topk_length",
        "extra_topk_length",
    ]
)


def _flash_mla(op: OpRecord):
    if op.scalar_args.get(
        "is_fp8_kvcache"
    ) is not False or not op.inputs.keys().isdisjoint(_FLASH_MLA_SPARSE):
        _fail("Paged MLA cost supports dense, native-cache attention only")
    lengths = op.tensor_values.get("cache_seqlens")
    if lengths is None:
        _fail(
            "cache_seqlens snapshot unavailable; CUDA lengths require an active utilization observer and a small contiguous integer vector"
        )
    causal, vdim = op.scalar_args.get("causal"), op.scalar_args.get("head_dim_v")
    if type(causal) is not bool or not _positive_ints(vdim):
        _fail("Paged MLA requires causal and head_dim_v metadata")
    q, cache, table, seq, out, lse = _tensors(
        op, "paged MLA tensor", "q k_cache block_table cache_seqlens", outputs=_PAIR
    )
    if (len(q.shape), len(cache.shape), len(table.shape)) != (4, 4, 2):
        _fail("Paged MLA requires q[B,Q,H,D], cache[P,S,1,D] and block_table[B,P]")
    (b, ql, h, kd), (p, ps, kvh, cd) = q.shape, cache.shape
    bad = (
        min(*q.shape, *cache.shape) < 1
        or vdim > kd
        or (kvh, cd, table.shape[0], seq.shape, len(lengths)) != (1, kd, b, (b,), b)
        or out.shape != (b, ql, h, vdim)
        or lse.shape != (b, h, ql)
    )
    _check(not bad, "Paged MLA shapes or visible lengths disagree")
    if (
        not _native_group(q, cache, out)
        or lse.dtype != "torch.float32"
        or lse.device != q.device
        or not _colocated_dtypes(q.device, _INDEX_DTYPES, table, seq)
    ):
        _fail(
            "Paged MLA requires colocated matching native tensors and integer metadata"
        )
    flops = cache_rows = used_pages = 0
    mask, max_len = "causal_lower_right" if causal else "full", ps * table.shape[1]
    for length in lengths:
        if type(length) is not int or not 0 <= length <= max_len:
            _fail("Paged MLA shapes or visible lengths disagree")
        flops += _attn_flops(h, ql, length, kd, vdim, mask)
        cache_rows += length
        used_pages += (length + ps - 1) // ps
    reads = (
        _bytes(q, seq)
        + cache_rows * cache.logical_bytes // (p * ps)
        + used_pages * (4 if table.dtype == "torch.int32" else 8)
    )
    return flops, reads, _bytes(out, lse), _matmul_compute_type(op, q, cache)


def _varlen_attention(op: OpRecord):
    win = op.scalar_args.get("window_size")
    if (
        not isinstance(win, (tuple, list))
        or tuple(win) != (-1, -1)
        or op.scalar_args.get("attention_chunk") != 0
        or not op.inputs.keys().isdisjoint(
            ("qv", "q_descale", "k_descale", "v_descale", "sinks")
        )
    ):
        _fail("Variable-length cost supports full or causal native attention only")
    causal = op.scalar_args.get("causal")
    _check(type(causal) is bool, "Variable-length attention requires causal metadata")
    out_key = "return" if "return" in op.outputs else "return[0]"
    q, k, v, out = _tensors(
        op, "variable-length attention tensor", "q k v", outputs=(out_key,)
    )
    if (
        any(len(t.shape) != 3 or min(t.shape) < 1 for t in (q, k, v))
        or k.shape[:2] != v.shape[:2]
        or q.shape[-1] != k.shape[-1]
        or q.shape[1] % k.shape[1]
        or out.shape != (*q.shape[:2], v.shape[-1])
        or not _native_group(q, k, v, out)
    ):
        _fail(
            "Variable-length attention requires matching native packed Q/K/V and output"
        )
    lengths, meta_bytes = [], 0
    for axis, total in (("q", q.shape[0]), ("k", k.shape[0])):
        cname = f"cu_seqlens_{axis}"
        vals = op.tensor_values.get(cname)
        if vals is None:
            _fail(
                f"{cname} snapshot unavailable; CUDA lengths require an active utilization observer"
            )
        desc = op.inputs.get(cname)
        if (
            desc is None
            or not _is_index(desc, shape=(len(vals),))
            or len(vals) < 2
            or not _valid_ints(vals)
        ):
            _fail("Cumulative attention lengths do not partition the packed tensors")
        caps = tuple(b - a for a, b in zip(vals, vals[1:], strict=False))
        if vals[0] != 0 or vals[-1] != total or any(c < 0 for c in caps):
            _fail("Cumulative attention lengths do not partition the packed tensors")
        meta_bytes += desc.logical_bytes
        uname = f"seqused_{axis}"
        used = op.inputs.get(uname)
        if used is not None:
            uvals = op.tensor_values.get(uname)
            if (
                not _valid_ints(uvals, (len(caps),))
                or used.shape != (len(caps),)
                or used.dtype != "torch.int32"
                or used.device != q.device
                or any(not 0 <= x <= c for x, c in zip(uvals, caps, strict=True))
            ):
                _fail(f"{uname} live lengths unavailable or out of bounds")
            meta_bytes += used.logical_bytes
            lengths.append(uvals)
        else:
            lengths.append(caps)
    if len(lengths[0]) != len(lengths[1]):
        _fail("Query and KV cumulative lengths have different request counts")
    mask = "causal_lower_right" if causal else "full"
    flops = sum(
        _attn_flops(q.shape[1], ql, kl, q.shape[2], v.shape[2], mask)
        for ql, kl in zip(*lengths, strict=True)
    )
    live_q, live_k = sum(lengths[0]), sum(lengths[1])
    reads = (
        _rows_bytes(q, live_q)
        + _rows_bytes(k, live_k)
        + _rows_bytes(v, live_k)
        + meta_bytes
    )
    writes, lse_shapes = 0, ((q.shape[1], q.shape[0]), (q.shape[0], q.shape[1]))
    for name, tensor in op.outputs.items():
        if tensor is out or tensor.shape in lse_shapes:
            writes += live_q * (tensor.logical_bytes // q.shape[0])
        else:
            _fail(
                f"Variable-length attention output {name!r} has unsupported shape for live row IO"
            )
    return flops, reads, writes, _matmul_compute_type(op, q, k, v)


def _attention_state_merge(op: OpRecord):
    oa, la, ob, lb, out, lse = _tensors(
        op, "attention merge tensor", "out_a lse_a out_b lse_b", outputs=_PAIR
    )
    if (
        len(oa.shape) != 3
        or min(oa.shape) < 1
        or ob.shape != oa.shape
        or out.shape != oa.shape
        or any(t.shape != oa.shape[:2] for t in (la, lb, lse))
    ):
        _fail("Attention merge requires values[T,H,D] and LSE[T,H]")
    if not _native_group(oa, ob, out) or not _colocated_dtypes(
        oa.device, ("torch.float32",), la, lb, lse
    ):
        _fail("Attention merge requires colocated FP16/BF16 values and FP32 LSE")
    return (
        3 * prod(out.shape),
        _bytes(oa, la, ob, lb),
        _bytes(out, lse),
        _fp32_simt(op, oa),
    )


def _fused_add_rmsnorm(op: OpRecord):
    x, res, weight = _tensors(
        op, "fused add RMSNorm tensor", "input residual weight", outputs=()
    )
    if not _norm_shapes_ok(x, weight, (2, 3), res) or not _native_group(x, res, weight):
        _fail("Fused add RMSNorm requires colocated matching FP16/BF16 tensors")
    return 5 * prod(x.shape), _bytes(x, res, weight), _bytes(x, res), _fp32_simt(op, x)


def _dsa_attention(op: OpRecord, *, decode: bool):
    label, rule = (
        ("DSA decode", "dsa_decode.v1") if decode else ("DSA prefill", "dsa_prefill.v1")
    )
    q, topk_slots = _tensors(op, f"{label} tensor", "q topk_slots", outputs=())
    cache = op.inputs.get("sparse_kv_cache") or op.inputs.get("kv_cache")
    out = _first_output(op)
    if cache is None or out is None:
        _fail(f"{label} requires KV cache and output tensors")
    summary = op.tensor_values.get("dsa_kv_summary")
    if not _valid_ints(summary, (2,)) or summary[0] < 0:
        _fail(f"{label} valid KV count unavailable")
    valid_kv, unique_rows = summary
    latent, rope = (
        op.scalar_args.get("kv_lora_rank"),
        op.scalar_args.get("qk_rope_head_dim"),
    )
    if decode:
        if not _positive_ints(latent) or not _nonneg_int(rope):
            _fail("DSA decode latent/rope dimensions unavailable")
        if len(q.shape) == 4:
            tokens, heads, kdim = q.shape[0] * q.shape[1], q.shape[2], q.shape[3]
            exp_out = (q.shape[0], q.shape[1], heads, latent)
        elif len(q.shape) == 3:
            tokens, heads, kdim = q.shape
            exp_out = (tokens, heads, latent)
        else:
            _fail("DSA decode query rank must be 3 or 4")
        if kdim != latent + rope or out.shape not in (exp_out, (tokens, heads, latent)):
            _fail("DSA decode query/output geometry mismatch")
    else:
        if (
            len(q.shape) != 3
            or not _positive_ints(latent)
            or not _nonneg_int(rope)
            or q.shape[2] != latent + rope
            or out.shape != (q.shape[0], q.shape[1], latent)
        ):
            _fail("DSA prefill query/output geometry mismatch")
        heads, kdim = q.shape[1], latent + rope
    flops = 2 * valid_kv * heads * (kdim + latent)
    _check(len(cache.shape) >= 2, f"{label} requires >=2D KV cache tensor")
    num_rows = prod(cache.shape[:-1])
    _check(num_rows >= 1, f"{label} KV cache row count must be positive")
    ct = _matmul_compute_type(op, q, cache)
    if unique_rows < 0:
        return OpCost(flops, ct, None, None, None, rule, _ASSUMPTIONS["dsa_no_hbm"])
    reads = (
        _bytes(q, topk_slots)
        + _read_bytes(op, "topk_lens")
        + unique_rows * (cache.logical_bytes // num_rows)
    )
    return flops, reads, _output_and_lse_bytes(op, out), ct


def _mha_decode_with_kvcache(op: OpRecord):
    q, k_cache, v_cache = _tensors(
        op, "MHA decode tensor", "q k_cache v_cache", outputs=()
    )
    out = _first_output(op)
    _check(out is not None, "MHA decode requires output tensor")
    kv_sum = op.tensor_values.get("mha_decode_kv_sum")
    if not _valid_ints(kv_sum, (1, 2), min_val=0):
        _fail("MHA decode attended KV length summary unavailable")
    mq = op.scalar_args.get("max_seqlen_q", 1)
    mq = mq if _positive_ints(mq) else 1
    if len(kv_sum) == 2:
        visible_pairs, total_kv = kv_sum
    elif mq > 1:
        _fail("MHA decode causal pair summary unavailable for max_seqlen_q > 1")
    else:
        visible_pairs = total_kv = kv_sum[0]
    if len(q.shape) != 3 or len(k_cache.shape) < 3 or len(v_cache.shape) < 3:
        _fail("MHA decode expects 3D q and >=3D KV cache tensors")
    _, hq, lk = q.shape
    hkv, lv = k_cache.shape[-2], v_cache.shape[-1]
    if k_cache.shape[-1] != lk or v_cache.shape[-2] != hkv:
        _fail("MHA decode KV head/dim geometry mismatch")
    # When block-draft expands query_width rows per request into cache_seqlens,
    # each request's rows share the same KV window under logical_io_once.
    kv_rows, cs = total_kv, op.inputs.get("cache_seqlens")
    lb, qw = op.scalar_args.get("logical_batch"), op.scalar_args.get("query_width")
    if (
        mq == 1
        and cs is not None
        and len(cs.shape) == 1
        and _positive_ints(lb, qw)
        and qw > 1
        and cs.shape[0] == lb * qw
    ):
        kv_rows = total_kv // qw
    reads = (
        q.logical_bytes
        + kv_rows * hkv * (lk * _elem_bytes(k_cache) + lv * _elem_bytes(v_cache))
        + _read_bytes(op, "page_table cache_seqlens sinks")
    )
    return (
        2 * visible_pairs * hq * (lk + lv),
        reads,
        _output_and_lse_bytes(op, out),
        _matmul_compute_type(op, q, k_cache),
    )


def _qkv_split(op: OpRecord):
    if op.scalar_args.get("fuse_l2norm") is True:
        _fail("Fused L2Norm QKV split is not modeled")
    mixed = op.inputs.get("mixed_qkv")
    if mixed is None or not op.outputs or len(mixed.shape) < 1:
        _fail("QKV split input/output metadata unavailable")
    if "valid_tokens" in op.inputs:
        vt = op.tensor_values.get("valid_tokens")
        if not _valid_ints(vt, (1,), min_val=0):
            _fail("QKV split valid_tokens snapshot unavailable")
        mixed_reads = _rows_bytes(mixed, min(vt[0], mixed.shape[0]))
    else:
        mixed_reads = mixed.logical_bytes
    reads = mixed_reads + _read_bytes(op, "replay[1] replay[2] valid_tokens")
    writes = _bytes(*op.outputs.values()) + _read_bytes(op, "replay[0]")
    return 0, reads, writes, None


def _rmsnorm(op: OpRecord, *, parallel: bool):
    if parallel:
        tensors = [
            _tensors(op, "RMSNorm tensor", f"input{i} weight{i} output{i}", outputs=())
            for i in (1, 2)
        ]
        residual = None
        residual_out = None
    else:
        x_name = "input" if "input" in op.inputs or "x" not in op.inputs else "x"
        residual = op.inputs.get("residual")
        if "return" in op.outputs:
            tensors = [_tensors(op, "RMSNorm tensor", f"{x_name} weight")]
            residual_out = None
        elif "return[0]" in op.outputs:
            x, weight, out = _tensors(
                op, "RMSNorm tensor", f"{x_name} weight", outputs=("return[0]",)
            )
            tensors = [(x, weight, out)]
            residual_out = op.outputs.get("return[1]")
        else:
            tensors = [_tensors(op, "RMSNorm tensor", f"{x_name} weight")]
            residual_out = None
    first, valid_ranks = tensors[0][0], (2,) if parallel else (2, 3)
    npu_fp32_ok = first.device.startswith("npu:")
    allowed_dtypes = (
        _HALF_DTYPES | {"torch.float32"} if npu_fp32_ok else _HALF_DTYPES
    )
    elements = reads = writes = 0
    for x, weight, out in tensors:
        if (
            not _norm_shapes_ok(x, weight, valid_ranks, out)
            or x.shape[:-1] != first.shape[:-1]
        ):
            _fail("RMSNorm requires matching rows, output and last-dimension weight")
        if not (
            first.dtype in allowed_dtypes
            and all(
                t.device == first.device
                and (t.dtype == first.dtype or (npu_fp32_ok and t.dtype in allowed_dtypes))
                for t in (x, weight, out)
            )
        ):
            _fail("RMSNorm requires colocated matching FP16/BF16 tensors")
        elements += prod(x.shape)
        reads += _bytes(x, weight)
        writes += out.logical_bytes
    if residual is not None:
        if residual.shape != first.shape or residual.device != first.device:
            _fail("RMSNorm residual shape/device mismatch")
        reads += residual.logical_bytes
        writes += (
            residual_out.logical_bytes
            if residual_out is not None
            else residual.logical_bytes
        )
        return 5 * elements, reads, writes, _fp32_simt(op, first)
    return 4 * elements, reads, writes, _fp32_simt(op, first)


def _history_bytes(state: TensorDescription, channels: int, width: int) -> int:
    return channels * (width - 1) * _elem_bytes(state)


def _causal_conv1d_prefill(op: OpRecord):
    x, weight, bounds, out = _tensors(
        op, "causal convolution tensor", "x weight query_start_loc"
    )
    if (len(x.shape), len(weight.shape)) != (2, 2):
        _fail("Causal convolution requires x[C,T] and weight[C,W]")
    (ch, tokens), (w_ch, width) = x.shape, weight.shape
    if ch != w_ch or width < 1 or out.shape != x.shape:
        _fail("Causal convolution input, weight and output shapes differ")
    if len(bounds.shape) != 1 or bounds.shape[0] < 1:
        _fail("Causal convolution requires sequence boundaries")
    state_bytes, state = 0, op.inputs.get("conv_states")
    if state is not None:
        if (
            len(state.shape) != 3
            or state.shape[1] != ch
            or state.shape[2] < width - 1
            or not prod(state.shape)
        ):
            _fail("Causal convolution state shape does not match")
        state_bytes = (bounds.shape[0] - 1) * _history_bytes(state, ch, width)
    ct = (
        _fp32_simt(op, x)
        if _colocated_dtypes(x.device, _FLOAT_DTYPES, x, weight)
        else None
    )
    reads = _read_bytes(op, "x weight bias") + state_bytes
    return 2 * tokens * ch * width, reads, out.logical_bytes + state_bytes, ct


def _gated_delta_prefill(op: OpRecord):
    q, k, v, state, out, final = _tensors(
        op, "gated-delta tensor", "q k v initial_state", outputs=_PAIR
    )
    if (len(q.shape), len(v.shape)) != (3, 3) or k.shape != q.shape:
        _fail("Gated-delta scan requires packed q/k/v[T,H,D]")
    tokens, heads, kdim = q.shape
    if v.shape[:2] != (tokens, heads) or out.shape != v.shape:
        _fail("Gated-delta value/output shapes do not match")
    vdim = v.shape[2]
    if (
        len(state.shape) != 4
        or state.shape[1:] != (heads, vdim, kdim)
        or final.shape != state.shape
    ):
        _fail("Gated-delta scan requires value-major state[N,H,V,K]")
    reads = _read_bytes(op, "q k v g beta_logits A_log dt_bias initial_state")
    return tokens * heads * (7 * kdim * vdim + vdim), reads, _bytes(out, final), None


def _conv_components(op: OpRecord, flops: int) -> tuple[ComputeComponent, ...]:
    a = op.scalar_args
    proven = (
        a.get("compiled_contract_id") == "causal_conv1d_update.triton.v1"
        and a.get("compiled_target") in {"90", "90a"}
        and a.get("compiled_bf16_mul_fp32_add") is True
        and bool(a.get("compiled_kernel_hash"))
        and all(
            op.inputs[n].dtype == "torch.bfloat16"
            for n in ("x", "weight", "conv_state")
        )
        and not op.autocast_enabled
    )
    reason = (
        None
        if proven
        else "Conv actual launch-returned SM90 BF16-mul/FP32-add artifact proof unavailable"
    )
    cid = "causal_conv1d_update.triton.v1" if proven else None
    return tuple(
        ComputeComponent(flops // 2, k if proven else None, cid, reason)
        for k in ("bf16_simt", "fp32_simt")
    )


@dataclass(frozen=True)
class CausalConv1dUpdateCost:
    hbm_policy: str

    def _finish(
        self,
        op: OpRecord,
        f: int,
        r: int,
        w: int,
        rule: str = "causal_conv1d_update.v3",
        notes: str = "conv_update_bank",
    ) -> OpCost:
        c = _conv_components(op, f)
        return _cost(self.hbm_policy, f, r, w, rule, notes, components=c)

    def __call__(self, op: OpRecord) -> OpCost:
        if (
            op.cost_rule == "causal_conv1d_update.v3"
            and "output_state_indices" in op.inputs
        ):
            return self._output_bank_cost(op)
        try:
            x, weight, state = (op.inputs[n] for n in ("x", "weight", "conv_state"))
            if len(x.shape) != 2 or not op.inputs.keys().isdisjoint(
                ("parent_indices", "output_state_indices", "intermediate_conv_window")
            ):
                _fail("Only ordinary live decode convolution is modeled")
            (b, ch), w = x.shape, weight.shape[1]
            if (
                weight.shape[0] != ch
                or state.shape[-2] != ch
                or state.shape[-1] < w - 1
            ):
                _fail("Convolution history geometry mismatch")
            if "conv_state_indices" in op.inputs:
                idx = op.tensor_values.get("conv_state_indices")
                if idx is None or len(idx) != b or any(i < 0 for i in idx):
                    _fail("Actual nonpadded convolution row indices unavailable")
            hist = b * _history_bytes(state, ch, w)
            r = hist + _read_bytes(op, "x weight bias cache_seqlens conv_state_indices")
            wr = op.outputs["return"].logical_bytes + hist
            rule = (
                "causal_conv1d_update.v3"
                if op.cost_rule == "causal_conv1d_update.v3"
                else "causal_conv1d_update.v2"
            )
            return self._finish(op, 2 * b * ch * w, r, wr, rule, "conv_update")
        except (KeyError, TypeError, IndexError, ZeroDivisionError) as error:
            raise ValueError(
                f"Convolution profile metadata unavailable: {error}"
            ) from error

    def _output_bank_cost(self, op: OpRecord) -> OpCost:
        if (op.op_name, op.implementation) != (
            "conv.causal_conv1d_update",
            "triton_causal_conv1d_update",
        ):
            _fail("Output-bank convolution requires the Triton update leaf")
        if not op.inputs.keys().isdisjoint(
            (
                "parent_indices",
                "intermediate_conv_window",
                "num_accepted_tokens",
                "cache_seqlens",
            )
        ):
            _fail("Only ordinary one-token output-bank convolution is modeled")
        pad_id = op.scalar_args.get("pad_slot_id")
        if type(pad_id) is not int or pad_id != -1:
            _fail("Output-bank convolution requires recorded pad_slot_id=-1")
        x, weight, state, srcs, dsts, out = _tensors(
            op,
            "output-bank convolution tensor",
            "x weight conv_state conv_state_indices output_state_indices",
        )
        if (len(x.shape), len(weight.shape), len(state.shape)) != (2, 2, 3):
            _fail("Output-bank convolution requires x[B,D], weight[D,K], state[P,D,S]")
        (b, ch), (pages, s_ch, s_len), (w_ch, width) = (
            x.shape,
            state.shape,
            weight.shape,
        )
        if (
            min(b, ch, pages) < 1
            or width not in {2, 3, 4}
            or not (w_ch == ch == s_ch)
            or s_len < width - 1
            or (out.shape, out.dtype, out.stride) != (x.shape, x.dtype, x.stride)
        ):
            _fail("Output-bank convolution geometry or return metadata mismatch")
        if not _colocated_dtypes(x.device, _FLOAT_DTYPES, x, weight, state, out):
            _fail("Output-bank convolution requires colocated floating tensors")
        bias = op.inputs.get("bias")
        if bias is not None and (
            bias.shape != (ch,) or not _colocated_dtypes(x.device, _FLOAT_DTYPES, bias)
        ):
            _fail("Output-bank convolution bias metadata mismatch")

        def indices(name, tensor, shape):
            vals = op.tensor_values.get(name)
            if not _is_index(tensor, x.device, shape) or not _valid_ints(vals, (b,)):
                _fail(
                    f"Actual output-bank convolution {name} snapshot unavailable or invalid"
                )
            return vals

        s_rows = indices("conv_state_indices", srcs, (b,))
        d_rows = indices("output_state_indices", dsts, (b, 1))
        if any(r != -1 and not 0 <= r < pages for r in s_rows):
            _fail(
                "Output-bank convolution source is neither pad_slot_id nor a valid page"
            )
        live_rows = [(s, d) for s, d in zip(s_rows, d_rows, strict=True) if s != -1]
        if any(d >= pages for _, d in live_rows):
            _fail("Output-bank convolution destination exceeds the state pool")
        src_counts, written = Counter(s for s, _ in live_rows), set()
        for s, d in live_rows:
            if d < 0:
                continue
            if d in written or (d in src_counts and (d != s or src_counts[d] > 1)):
                _fail(
                    "Output-bank convolution has colliding writes or cross-row history dependencies"
                )
            written.add(d)
        hist, live = _history_bytes(state, ch, width), len(live_rows)
        bias_b = bias.logical_bytes if bias is not None else 0
        live_r = (
            _rows_bytes(x, live)
            + weight.logical_bytes
            + live * hist
            + bias_b
            + _rows_bytes(dsts, live)
        )
        r = srcs.logical_bytes + (live_r if live else 0)
        return self._finish(
            op, 2 * live * ch * width, r, _rows_bytes(out, live) + len(written) * hist
        )


_SAMPLING_SUPPORT_IO = {
    "sampling.verify_chain_greedy": (
        "candidates target_predict",
        "predicts accept_index accept_token_num",
    ),
    "sampling.increment_accept_lengths": ("accept_length", "accept_length"),
}


def _small_op_cost(op: OpRecord, hbm: str) -> OpCost:
    rule, a = op.cost_rule, op.scalar_args
    flops, comps, extra = 0, None, _SMALL_EXTRA.get(rule, ())
    if rule == "silu_mul.v1":
        x, y = op.inputs["x"], op.outputs["return"]
        is_npu = x.device.startswith("npu:")
        if (
            len(x.shape) != 2
            or x.shape[-1] % 2
            or x.dtype not in ({"torch.bfloat16", "torch.float16"} if is_npu else {"torch.bfloat16"})
            or y.shape != (x.shape[0], x.shape[1] // 2)
            or not _same_dtype_device(x, y)
            or a.get("limit") is not None
            or op.autocast_enabled
            or not x.device.startswith(("cuda:", "npu:"))
            or any(al != "return=out" for al in a.get("output_aliases", ()))
        ):
            _fail("Only unclamped CUDA/NPU BF16 SwiGLU with a separate output is modeled")
        flops, r, w = 2 * prod(y.shape), x.logical_bytes, y.logical_bytes
        if is_npu:
            comps = (
                ComputeComponent(flops, "fp32_vector", "ascend.silu_and_mul.v1", None),
            )
        else:
            contract = a.get("activation_engine_contract")
            proven = contract == "flashinfer.silu.float.b2.v1"
            miss = (
                None
                if proven
                else "SwiGLU exact installed source and loaded activation artifact proof unavailable"
            )
            comps = (
                ComputeComponent(flops, "fp32_simt" if proven else None, contract, miss),
            )
    elif rule == "vocab_shard_embedding.v1":
        weight, ids, y = _tensors(op, "embedding tensor", "weight indices")
        values, summary = (
            op.tensor_values.get("indices"),
            op.tensor_values.get("unique_local_rows"),
        )
        (begin, end), (ab, ae), pad = (
            a["org_range"],
            a["added_range"],
            a["num_org_padding"],
        )
        if (
            (len(weight.shape), len(ids.shape)) != (2, 1)
            or y.shape != (*ids.shape, weight.shape[1])
            or not _same_dtype_device(weight, y)
            or not weight.device.startswith(("cuda:", "npu:"))
            or ids.device != weight.device
            or weight.stride[-1] != 1
            or min(begin, ab, pad) < 0
            or end < begin
            or ae < ab
        ):
            _fail("Actual vocabulary shard indices/layout unavailable")
        if values is not None and len(values) == prod(ids.shape):
            off = ab - (end - begin) - pad
            rows = {
                v - begin if begin <= v < end else v - off
                for v in values
                if begin <= v < end or ab <= v < ae
            }
            if any(not 0 <= row < weight.shape[0] for row in rows):
                _fail("Vocabulary row outside recorded table")
            unique_count = len(rows)
        elif _valid_ints(summary, (1,), min_val=0) and summary[0] <= weight.shape[0]:
            unique_count = summary[0]
        else:
            _fail("Actual vocabulary shard indices/layout unavailable")
        r = ids.logical_bytes + unique_count * weight.shape[1] * _elem_bytes(weight)
        w = y.logical_bytes
    elif rule == "distributed_argmax.v1":
        logits, y, ids = _tensors(op, "argmax tensor", "logits", outputs=_PAIR)
        if (
            not (y.shape == ids.shape == (logits.shape[0],))
            or ids.dtype != "torch.int64"
            or a["state.world_size"] < 1
        ):
            _fail("Distributed argmax output/rank metadata mismatch")
        r, w = logits.logical_bytes, _bytes(y, ids)
        if a["state.world_size"] > 1:
            extra += (
                "logical_io_once counts only boundary logits and returned values/IDs; NVLS protocol, synchronization workspace and reload physical traffic excluded",
                "comm_unavailable_reason: distributed argmax NVLS traffic unmodeled; no AllReduce payload inferred",
            )
    elif rule in {"integer_mask_ids.v1", "integer_special_mask.v1"}:
        ids, safe_ids = op.inputs["input_ids"], rule == "integer_mask_ids.v1"
        if safe_ids:
            mask, safe = op.outputs["return[0]"], op.outputs["return[1]"]
            valid = safe.shape == ids.shape and safe.dtype == ids.dtype
            r, w = ids.logical_bytes, _bytes(*op.outputs.values())
        else:
            spec, mask = op.inputs["special_token_ids"], op.outputs["return"]
            valid = len(spec.shape) == 1 and spec.dtype == "torch.int32"
            r, w = _bytes(ids, spec), mask.logical_bytes
        if (
            len(ids.shape) != 1
            or not _is_index(ids)
            or mask.shape != ids.shape
            or mask.dtype != "torch.bool"
            or not valid
            or a["vocab_size"] < 1
        ):
            _fail(
                f"{'Safe-ID' if safe_ids else 'Special-ID mask'} source tensor geometry/dtype mismatch"
            )
    elif rule == "mask_word.v1":
        word, inv = op.inputs["word"], op.inputs["invalid"]
        if (
            len(word.shape) != 2
            or inv.shape != (word.shape[0],)
            or inv.dtype != "torch.bool"
            or word.device != inv.device
        ):
            _fail("Word-mask source tensor geometry/dtype mismatch")
        if "return=word" not in a.get("output_aliases", ()):
            _fail("Mask-word source must return its in-place input")
        r, w = _bytes(word, inv), word.logical_bytes
    elif rule == "sampling_broadcast.v1":
        tensor, ranks = op.inputs["tensor"], a["ranks"]
        if len(set(ranks)) != len(ranks) or a["src"] not in ranks:
            _fail("Sampling broadcast source/group mismatch")
        sz, grp = tensor.logical_bytes, "ranks=" + ",".join(map(str, ranks))
        comm = CollectiveTraffic("broadcast", sz, len(ranks), grp)
        return _cost("unavailable", 0, sz, sz, rule, comm=comm)
    elif rule == "sampling_support.v1":
        if op.op_name == "sampling.apply_stop_conditions":
            r = op.inputs["req_pool_indices"].logical_bytes
            return _cost("unavailable", 0, r, 0, rule, "sampling_stop")
        io_spec = _SAMPLING_SUPPORT_IO.get(op.op_name)
        _check(io_spec is not None, "Unsupported named sampling support source")
        r = sum(op.inputs[n].logical_bytes for n in io_spec[0].split())
        w = sum(op.inputs[n].logical_bytes for n in io_spec[1].split())
    else:
        _fail("Unknown small-op contract")
    return _cost(hbm, flops, r, w, rule, _SMALL_BASE, extra=extra, components=comps)


def _small_op(op: OpRecord, *, hbm_policy: str) -> OpCost:
    """Exact small source boundaries; comparisons/indices have zero model FLOPs."""
    try:
        return _small_op_cost(op, hbm_policy)
    except (KeyError, TypeError, IndexError, ZeroDivisionError) as error:
        raise ValueError(f"Small-op metadata unavailable: {error}") from error


def _check_hbm_policy(hbm_policy: str) -> None:
    if hbm_policy not in {"unavailable", "logical_io_once"}:
        _fail(f"Unsupported HBM policy: {hbm_policy}")


def default_cost_registry(*, hbm_policy: str) -> CostRegistry:
    registry = CostRegistry()
    register_compute_costs(registry, hbm_policy=hbm_policy)
    register_collective_costs(registry, hbm_policy=hbm_policy)
    return registry


def _lamport_a2a_cost(op: OpRecord, *, hbm_policy: str) -> OpCost:
    del hbm_policy
    reads = sum(t.logical_bytes for t in op.inputs.values())
    writes = sum(t.logical_bytes for t in op.outputs.values())
    tp_size = int(
        op.scalar_args.get("state.tp_size")
        or op.scalar_args.get("comm_world_size")
        or 8
    )
    payload_bytes = op.inputs["inputs"].logical_bytes
    if "input_scales" in op.inputs:
        payload_bytes += op.inputs["input_scales"].logical_bytes
    group = op.scalar_args.get("comm_group") or f"lamport_a2a:tp={tp_size}"
    comm = CollectiveTraffic(
        "all_to_all",
        payload_bytes if tp_size > 1 else 0,
        tp_size,
        group,
    )
    return _cost(
        "unavailable",
        0,
        reads,
        writes,
        "lamport_a2a.v1",
        notes=(),
        extra=(
            f"Lamport all-to-all across {tp_size} ranks over NVLink; evaluated by CommAlgBW/CommBusBW/Est.CommBWUtil (not HBM MBU); 64-bit Lamport packets add 2x wire epoch framing",
        ),
        comm=comm,
    )


def _invariant_decode_cost(op: OpRecord, *, hbm_policy: str) -> OpCost:
    q = op.inputs["q"]
    k = op.inputs["k_buffer"]
    v = op.inputs["v_buffer"]
    o = op.inputs["o"]
    total_q, h_q, lk = q.shape
    h_kv = k.shape[-2]
    lv = v.shape[-1]
    q_per_req = int(op.scalar_args.get("max_seqlen_q") or 1)
    bs = max(1, total_q // q_per_req)
    raw_win = op.scalar_args.get("window_left")
    win = -1 if raw_win is None else int(raw_win)
    sink = max(0, int(op.scalar_args.get("window_sink") or 0))
    step_seq_lens = op.scalar_args.get("step_seq_lens")
    if step_seq_lens is None:
        step_seq_lens = op.tensor_values.get("cache_seqlens")
    if isinstance(step_seq_lens, (list, tuple)) and len(step_seq_lens) == bs:
        seq_ends = [max(0, int(x)) for x in step_seq_lens]
    else:
        _fail(
            "invariant_decode requires per-step sequence lengths (step_seq_lens or cache_seqlens)"
        )
    attended = 0
    kv_rows = 0
    for end_l in seq_ends:
        first_end = max(0, end_l - (q_per_req - 1))
        kv_lo = max(0, first_end - (win + 1)) if win >= 0 else 0
        req_sink = min(sink, kv_lo)
        kv_rows += req_sink + max(0, end_l - kv_lo)
        for qi in range(q_per_req):
            row_end = max(0, end_l - (q_per_req - 1 - qi))
            if win >= 0:
                row_start = max(0, row_end - (win + 1))
                attended += min(sink, row_start) + (row_end - row_start)
            else:
                attended += row_end
    flops = 2 * h_q * attended * (lk + lv)
    k_elem = k.logical_bytes // prod(k.shape)
    v_elem = v.logical_bytes // prod(v.shape)
    reads = q.logical_bytes + kv_rows * h_kv * (lk * k_elem + lv * v_elem)
    writes = o.logical_bytes
    ct = _matmul_compute_type(op, q, k, v)
    if (
        ct is None
        and not op.autocast_enabled
        and q.device.startswith("cuda:")
        and _same_device(q, k, v)
    ):
        if q.dtype == "torch.bfloat16":
            ct = "bf16_tensor"
        elif q.dtype == "torch.float16":
            ct = "fp16_tensor"
    return _cost(
        hbm_policy,
        flops,
        reads,
        writes,
        "invariant_decode.v1",
        notes=(),
        ct=ct,
        extra=(
            "Triton invariant decode attention over paged KV cache (Host step_seq_lens)",
        ),
    )


def register_compute_costs(registry: CostRegistry, *, hbm_policy: str) -> None:
    _check_hbm_policy(hbm_policy)
    small = partial(_small_op, hbm_policy=hbm_policy)
    for name in [
        "silu_mul",
        "vocab_shard_embedding",
        "distributed_argmax",
        "integer_mask_ids",
        "integer_special_mask",
        "mask_word",
        "sampling_support",
        "sampling_broadcast",
    ]:
        registry.register(f"{name}.v1", small)
    for name, rule in (
        ("mla_decode.v2", mla_decode_cost),
        ("mla_project_value.v2", mla_projection_cost),
        ("grouped_experts.v2", grouped_expert_cost),
        ("torch_mm.v1", partial(_dense_projection, ndim=2)),
        ("torch_bmm.v1", partial(_dense_projection, ndim=3)),
        ("fp8_block_mm.v1", partial(_fp8_matmul, variant="block_v1")),
        ("fp8_block_mm.v2", partial(_fp8_matmul, variant="block_v2")),
        ("fp8_scaled_mm.v1", partial(_fp8_matmul, variant="scaled_v1")),
        ("nvfp4_mm.v1", _nvfp4_matmul),
        ("dense_mv.v1", _dense_mv),
        ("dense_router.v1", partial(_dense_projection, **_DENSE_ROUTER_KW)),
        ("lamport_a2a.v1", _lamport_a2a_cost),
        ("invariant_decode.v1", _invariant_decode_cost),
    ):
        registry.register(name, partial(rule, hbm_policy=hbm_policy))
    for item in (
        ("grouped_bf16_projection.v1", _grouped_bf16_projection),
        ("fp8_token_group_128.v1", _fp8_token_group_quant),
        ("mla_nope_prologue.v1", _mla_nope_prologue),
        (
            "mla_cache_scatter.v1",
            partial(_mla_cache_copy, scatter=True),
            "mla_cache_copy",
        ),
        (
            "mla_cache_gather.v1",
            partial(_mla_cache_copy, scatter=False),
            "mla_cache_copy",
        ),
        ("flashmla_decode.v1", _flash_mla),
        ("attention_varlen.v1", _varlen_attention),
        ("attention_merge_state.v1", _attention_state_merge),
        ("dsa_prefill.v1", partial(_dsa_attention, decode=False), "dsa_once"),
        ("dsa_decode.v1", partial(_dsa_attention, decode=True), "dsa_once"),
        ("mha_decode_with_kvcache.v1", _mha_decode_with_kvcache),
        ("qkv_split.v1", _qkv_split),
        ("rmsnorm.v1", partial(_rmsnorm, parallel=False), "rmsnorm"),
        ("rmsnorm_fused_parallel.v1", partial(_rmsnorm, parallel=True), "rmsnorm"),
        ("fused_add_rmsnorm.v1", _fused_add_rmsnorm),
        ("causal_conv1d_prefill.v1", _causal_conv1d_prefill),
        ("gated_delta_prefill.v1", _gated_delta_prefill),
    ):
        notes = item[2] if len(item) == 3 else None
        registry.register(item[0], _wrap_rule(item[1], hbm_policy, item[0], notes))
    conv = CausalConv1dUpdateCost(hbm_policy)
    registry.register("causal_conv1d_update.v2", conv)
    registry.register("causal_conv1d_update.v3", conv)


@dataclass(frozen=True)
class CollectiveTraffic:
    collective: str
    total_bytes: int
    world_size: int
    group: str
    explicit_bus_bytes: float | None = None

    def __post_init__(self) -> None:
        if self.collective not in {
            "all_reduce_sum",
            "reduce_scatter_sum",
            "all_gather",
            "all_to_all",
            "broadcast",
        }:
            _fail(f"Unsupported collective: {self.collective}")
        _check(_positive_ints(self.world_size), "world_size must be a positive integer")
        if not _nonneg_int(self.total_bytes):
            _fail("total_bytes must be a nonnegative integer byte count")
        if self.explicit_bus_bytes is not None and (
            type(self.explicit_bus_bytes) not in (int, float)
            or self.explicit_bus_bytes < 0
        ):
            _fail("explicit_bus_bytes must be a nonnegative number")
        _check(bool(self.group.strip()), "Communication group identity is required")

    @property
    def bus_bytes(self) -> float:
        if self.explicit_bus_bytes is not None:
            return float(self.explicit_bus_bytes)
        if self.collective == "broadcast":
            return float(self.total_bytes if self.world_size > 1 else 0)
        phases = 2 if self.collective == "all_reduce_sum" else 1
        return self.total_bytes * phases * (self.world_size - 1) / self.world_size


@dataclass(frozen=True)
class CollectiveCost:
    collective: str
    tensor: str
    tensor_source: str
    world_size: int
    group: str

    def __post_init__(self) -> None:
        CollectiveTraffic(self.collective, 0, self.world_size, self.group)
        if self.tensor_source not in {"input", "output"}:
            _fail("tensor_source must be input or output")

    def __call__(self, op: OpRecord) -> OpCost:
        tensors = op.inputs if self.tensor_source == "input" else op.outputs
        if self.tensor not in tensors:
            _fail(f"Missing collective full-array tensor: {self.tensor}")
        tensor = tensors[self.tensor]
        if (
            self.collective not in {"all_reduce_sum", "broadcast"}
            and prod(tensor.shape) % self.world_size
        ):
            _fail("Full collective array must split evenly across ranks")
        return self._from_bytes(tensor.logical_bytes, "unavailable")

    def _from_bytes(self, total_bytes: int, hbm_policy: str) -> OpCost:
        shard = total_bytes // self.world_size
        ex = (
            (
                "HBM estimate counts one input read and output write; protocol buffers and reloads excluded",
            )
            if hbm_policy == "logical_io_once"
            else ()
        )
        r = shard if self.collective == "all_gather" else total_bytes
        w = shard if self.collective == "reduce_scatter_sum" else total_bytes
        c = CollectiveTraffic(self.collective, total_bytes, self.world_size, self.group)
        return _cost(hbm_policy, 0, r, w, "nccl_collective.v1", extra=ex, comm=c)


def _collective_group(op: OpRecord) -> tuple[tuple[int, ...], str]:
    ranks = op.scalar_args.get("ranks")
    if (
        not isinstance(ranks, tuple)
        or not ranks
        or any(type(r) is not int for r in ranks)
    ):
        _fail("AllReduce requires the participating group ranks")
    _check(len(set(ranks)) == len(ranks), "AllReduce group ranks must be unique")
    return ranks, f"nccl:{op.scalar_args.get('group_name')!r}:{ranks}"


def _nccl_all_reduce(op: OpRecord, *, hbm_policy: str) -> OpCost:
    ranks, group = _collective_group(op)
    if op.scalar_args.get("is_sum") is not True:
        _fail("AllReduce cost currently models SUM only")
    tensors = [
        t
        for n, t in op.inputs.items()
        if n in {"tensor", "first", "second"} or n.startswith("tensor[")
    ]
    _check(bool(tensors), "Missing AllReduce input tensor")
    total = _bytes(*tensors) if len(ranks) > 1 else 0
    return CollectiveCost(
        "all_reduce_sum", "tensor", "input", len(ranks), group
    )._from_bytes(total, hbm_policy)


def _split_remote_bytes(
    tensor: TensorDescription | None,
    splits: object,
    ws: int,
    local_rank: int | None,
) -> tuple[bool, float | None]:
    """Return (is_even_split, remote_bytes) for one side of all_to_all_single."""
    if tensor is None:
        return True, 0.0
    total = tensor.logical_bytes
    if splits is None:
        even = ws == 1 or (total % ws == 0)
        return even, (total * (ws - 1) / ws if ws > 1 else 0.0)
    if (
        not isinstance(splits, (list, tuple))
        or len(splits) != ws
        or any(type(s) is not int or s < 0 for s in splits)
    ):
        return False, None
    rows = tensor.shape[0] if tensor.shape else 0
    if sum(splits) != rows:
        return False, None
    even = len(set(splits)) == 1 and (ws == 1 or total % ws == 0)
    if ws == 1 or rows == 0:
        return even, 0.0
    if local_rank is None or not (0 <= local_rank < ws):
        return even, (total * (ws - 1) / ws if even else None)
    row_bytes = total / rows
    return even, (rows - splits[local_rank]) * row_bytes


def _nccl_all_to_all(op: OpRecord, *, hbm_policy: str) -> OpCost:
    del hbm_policy
    ranks, group = _collective_group(op)
    inp = op.inputs.get("input")
    out = op.inputs.get("output") or op.outputs.get("return")
    if inp is None and out is None:
        _fail("Missing AllToAll input/output tensor")
    in_bytes = inp.logical_bytes if inp is not None else 0
    out_bytes = out.logical_bytes if out is not None else in_bytes
    ws = len(ranks)
    in_splits = op.scalar_args.get("input_split_sizes")
    out_splits = op.scalar_args.get("output_split_sizes")
    local_rank = op.scalar_args.get("comm_local_rank")
    if local_rank is None:
        comm_rank = op.scalar_args.get("comm_rank")
        if type(comm_rank) is int and comm_rank in ranks:
            local_rank = ranks.index(comm_rank)
    in_even, tx_remote = _split_remote_bytes(inp, in_splits, ws, local_rank)
    out_even, rx_remote = _split_remote_bytes(out, out_splits, ws, local_rank)
    symmetric = ws == 1 or (
        in_even and out_even and in_bytes == out_bytes and in_bytes % ws == 0
    )
    payload_bytes = max(in_bytes, out_bytes)
    explicit_bus: float | None = None
    if ws == 1:
        explicit_bus = 0.0
    elif not symmetric:
        if tx_remote is not None and rx_remote is not None:
            explicit_bus = max(tx_remote, rx_remote)
        else:
            _fail("Uneven NCCL all-to-all requires valid split sizes and local rank")
    comm = CollectiveTraffic(
        "all_to_all",
        payload_bytes if ws > 1 else 0,
        ws,
        group,
        explicit_bus_bytes=explicit_bus,
    )
    split_note = (
        "symmetric equal splits"
        if symmetric
        else "asymmetric splits (exact max(remote_tx, remote_rx) bytes)"
    )
    return _cost(
        "unavailable",
        0,
        in_bytes,
        out_bytes,
        "nccl_all_to_all.v1",
        notes=(),
        extra=(
            f"NCCL all-to-all across {ws} ranks ({split_note}); evaluated by CommAlgBW/CommBusBW (directional transport utilization unavailable without verified NCCL transport)",
        ),
        comm=comm,
    )


@dataclass(frozen=True)
class AllReduceRMSNormCost:
    hbm_policy: str

    def __call__(self, op: OpRecord) -> OpCost:
        ranks, group = _collective_group(op)
        a = op.scalar_args
        fused = a.get("fused")
        if type(fused) is not bool:
            _fail("AllReduce RMSNorm requires the actual fusion decision")
        if a.get("block_quant_fp8", False):
            _fail("Quantized AllReduce RMSNorm cost is not modeled")
        if a.get("residual_reduce_scattered", False):
            _fail("Reduce-scattered residual RMSNorm cost is not modeled")
        x, res, weight, out, res_out = _tensors(
            op,
            "AllReduce RMSNorm tensor",
            "input_tensor residual weight",
            outputs=_PAIR,
        )
        if not _norm_shapes_ok(
            x, weight, (2,), res, out, res_out
        ) or not _same_dtype_device(x, res, weight, out, res_out):
            _fail("AllReduce RMSNorm requires matching [T,H] tensors and weight[H]")
        r, w = _bytes(x, res, weight), _bytes(out, res_out)
        if a.get("has_partial_norm_out", False):
            part, rank = op.outputs.get("return[3]"), a.get("rank")
            if type(rank) is not int or not 0 <= rank < len(ranks):
                _fail("Partial RMSNorm output requires the group-local rank")
            rows = x.shape[0] // len(ranks) + int(rank < x.shape[0] % len(ranks))
            if (
                part is None
                or part.shape != (rows, x.shape[1])
                or not _same_dtype_device(x, part)
            ):
                _fail("Partial RMSNorm output shape or dtype does not match")
            if fused:
                w = _bytes(res_out, part)
        rule = (
            "all_reduce_residual_rmsnorm.v1"
            if fused
            else "all_reduce_residual_rmsnorm_unfused.v1"
        )
        hbm = self.hbm_policy if fused else "unavailable"
        ct = _fp32_simt(op, x) if x.dtype in _FLOAT_DTYPES else None
        comm = CollectiveTraffic("all_reduce_sum", x.logical_bytes, len(ranks), group)
        return _cost(hbm, 5 * prod(x.shape), r, w, rule, ct=ct, comm=comm)


def _nccl_all_gather(op: OpRecord, *, hbm_policy: str) -> OpCost:
    ranks, group = _collective_group(op)
    x, out = _tensors(op, "AllGather tensor", "tensor")
    r, w, n = x.logical_bytes, out.logical_bytes, len(ranks)
    comm = CollectiveTraffic("all_gather", w if n > 1 else 0, n, group)
    return _cost(hbm_policy, 0, r, w, "nccl_all_gather.v1", comm=comm)


def _nccl_reduce_scatter(op: OpRecord, *, hbm_policy: str) -> OpCost:
    ranks, group = _collective_group(op)
    x, out = _tensors(op, "ReduceScatter tensor", "tensor")
    r, w, n = x.logical_bytes, out.logical_bytes, len(ranks)
    comm = CollectiveTraffic("reduce_scatter_sum", r if n > 1 else 0, n, group)
    return _cost(hbm_policy, 0, r, w, "nccl_reduce_scatter.v1", comm=comm)


def _rsag_collective(op: OpRecord, *, hbm_policy: str, mode: str) -> OpCost:
    x, out = _tensors(op, "RSAG collective tensor", "hidden_states")
    ws = op.scalar_args.get("state.world_size")
    _check(_positive_ints(ws), "RSAG collective requires positive state.world_size")
    is_rs = mode == "reduce_scatter_sum"
    total = (x.logical_bytes if is_rs else out.logical_bytes) if ws > 1 else 0
    r = x.logical_bytes + (0 if is_rs else _read_bytes(op, "addends[0] addends[1]"))
    rule = "rsag_reduce_scatter.v1" if is_rs else "rsag_all_gather.v1"
    grp = op.scalar_args.get("comm_group") or f"rsag:ws={ws}"
    comm = CollectiveTraffic(mode, total, ws, grp)
    return _cost(hbm_policy, 0, r, out.logical_bytes, rule, "rsag", comm=comm)


def register_collective_costs(registry: CostRegistry, *, hbm_policy: str) -> None:
    _check_hbm_policy(hbm_policy)
    for name, rule in (
        ("nccl_all_reduce_sum.v1", _nccl_all_reduce),
        ("nccl_all_gather.v1", _nccl_all_gather),
        ("nccl_reduce_scatter.v1", _nccl_reduce_scatter),
        ("nccl_all_to_all.v1", _nccl_all_to_all),
        (
            "rsag_reduce_scatter.v1",
            partial(_rsag_collective, mode="reduce_scatter_sum"),
        ),
        ("rsag_all_gather.v1", partial(_rsag_collective, mode="all_gather")),
    ):
        registry.register(name, partial(rule, hbm_policy=hbm_policy))
    registry.register(
        "all_reduce_residual_rmsnorm.v1", AllReduceRMSNormCost(hbm_policy)
    )


def _attn_flops(qh: int, ql: int, kl: int, qkd: int, vd: int, mask: str) -> int:
    tri = min(ql, kl)
    if mask == "full":
        pairs = ql * kl
    elif mask == "causal_upper_left":
        pairs = tri * (tri + 1) // 2 + (ql - tri) * kl
    elif mask == "causal_lower_right":
        pairs = tri * (2 * kl - tri + 1) // 2
    else:
        _fail(f"Unsupported attention mask: {mask}")
    return 2 * qh * pairs * (qkd + vd)


@dataclass(frozen=True)
class AttentionMatmulCost:
    q: str
    k: str
    v: str
    output: str
    mask: str

    def __call__(self, op: OpRecord) -> OpCost:
        q, k, v, out = _tensors(
            op, "attention tensor role", self.q, self.k, self.v, outputs=(self.output,)
        )
        if any(len(t.shape) != 4 for t in (q, k, v, out)):
            _fail("AttentionMatmulCost requires [batch, heads, sequence, dim] tensors")
        (b, qh, ql, qkd), (kb, kvh, kl, kd), (vb, vh, vl, vd) = (
            q.shape,
            k.shape,
            v.shape,
        )
        ok = (
            (b, b, qkd, kvh, kl, out.shape) == (kb, vb, kd, vh, vl, (b, qh, ql, vd))
            and kvh > 0
            and qh % kvh == 0
        )
        _check(ok, "Attention tensor shapes do not match")
        if not _positive_ints(*q.shape, kl, vd):
            _fail("Attention dimensions must be positive integers")
        notes = (
            f"useful QK^T and PV only; mask={self.mask}",
            "FMA counts as two; GQA uses query heads; QK and V dimensions are separate",
            "softmax, scale, projections, padding and recompute excluded",
            "logical tensor IO does not establish HBM traffic or executed FLOPs",
        )
        flops = b * _attn_flops(qh, ql, kl, qkd, vd, self.mask)
        r, w, ct = _bytes(q, k, v), out.logical_bytes, _matmul_compute_type(op, q, k, v)
        return _cost("unavailable", flops, r, w, "attention_matmuls.v1", notes, ct)

    @staticmethod
    def _matmul_flops(
        *,
        query_heads: int,
        query_length: int,
        kv_length: int,
        qk_head_dim: int,
        value_head_dim: int,
        mask: str,
    ) -> int:
        return _attn_flops(
            query_heads, query_length, kv_length, qk_head_dim, value_head_dim, mask
        )


def _require_contract(op, metadata, inputs):
    missing = [n for n in metadata if n not in op.scalar_args] + [
        n for n in inputs if n not in op.inputs
    ]
    _check(not missing, "Missing cost metadata: " + ", ".join(missing))
    return tuple(op.inputs[n] for n in inputs)


def _portable_mla_compute_type(op):
    a = op.scalar_args
    ok = (
        op.inputs["q"].shape[1] == 1
        and _selected_engine_contract(op)
        == ("fp32_simt", "mla.triton_decode.fp32_simt.v1")
        and tuple(a.get("selected_kernel_names") or ())
        == ("triton_mla_decode_with_kvcache",)
        and tuple(a.get("selected_solutions") or ()) == ("triton",)
    )
    return "fp32_simt" if ok else None


def _projection(op, weight, out, tokens, heads, latent):
    if len(weight.shape) != 3 or weight.shape[:2] != (heads, latent):
        _fail("MLA projected-value geometry mismatch")
    val = weight.shape[2]
    _check(out.shape == (tokens, heads * val), "MLA value projection boundary mismatch")
    gate = op.inputs.get("gate")
    if gate is not None and gate.shape != out.shape:
        _fail("MLA projection gate geometry mismatch")
    return 2 * tokens * heads * latent * val, weight.logical_bytes + (
        gate.logical_bytes if gate is not None else 0
    )


def mla_project_value_cost_v2(op):
    attn, weight = _require_contract(op, (), ("attention", "weight"))
    if (len(attn.shape), len(weight.shape)) != (3, 3):
        _fail("MLA value projection requires actual headwise geometry")
    out = op.outputs.get("return")
    _check(out is not None, "MLA value projection output boundary unavailable")
    f, r = _projection(op, weight, out, *attn.shape)
    r, w, ct = (
        r + attn.logical_bytes,
        out.logical_bytes,
        _matmul_compute_type(op, attn, weight),
    )
    return _cost("logical_io_once", f, r, w, "diagnostic_mla_project_value.v2", ct=ct)


def _mla_lengths(a, lengths, shape, batch, width, explicit_mapping):
    layout = a["mla_layout"] if explicit_mapping else None
    if shape == (batch, width) and (not explicit_mapping or layout == "query_axis"):
        final_lengths, per_req = lengths, 1
    elif shape == (batch * width, 1) and (
        not explicit_mapping or layout == "flattened"
    ):
        final_lengths, per_req = lengths[width - 1 :: width], width
        if tuple(lengths) != tuple(
            n - j for n in final_lengths for j in reversed(range(width))
        ):
            _fail("Flattened MLA lengths must follow causal query order")
    else:
        _fail("MLA query geometry disagrees with request mapping")
    if explicit_mapping and (
        tuple(i // per_req for i in range(shape[0])) != tuple(a["mla_row_request_ids"])
        or tuple(i % per_req for i in range(shape[0]))
        != tuple(a["mla_row_query_positions"])
    ):
        _fail("MLA logical request/query mapping mismatch")
    if any(length < width for length in final_lengths):
        _fail("MLA lengths must include the complete current query block")
    kv_rows = sum(final_lengths)
    return kv_rows, width * kv_rows - batch * width * (width - 1) // 2


def mla_decode_cost_v2(op):
    return _mla_decode_cost(op, explicit_mapping=True)


def _mla_decode_cost(op, *, explicit_mapping):
    a = op.scalar_args
    geom = ["logical_batch", "query_width", "attention_tp_size", "dcp_size"]
    mapping: list[str] = []
    if explicit_mapping:
        geom = [f"mla_{k}" for k in geom]
        mapping = [
            "mla_cache_policy",
            "mla_layout",
            "mla_row_request_ids",
            "mla_row_query_positions",
        ]
    meta = (
        *geom,
        *mapping,
        *[
            "kv_lora_rank",
            "qk_rope_head_dim",
            "window_left",
            "noncausal_block_size",
            "return_lse",
        ],
    )
    q, cache, table, seq = _require_contract(
        op, meta, ["q", "kv_cache", "page_table", "cache_seqlens"]
    )
    batch, width, tp, dcp = (a[k] for k in geom)
    if not explicit_mapping and not _positive_ints(batch, width, tp, dcp):
        _fail("Positive actual logical and parallel geometry required")
    lengths = op.tensor_values.get("cache_seqlens")
    _check(lengths is not None, "Actual per-call MLA visible lengths unavailable")
    if (len(q.shape), len(cache.shape), len(table.shape)) != (4, 4, 2):
        _fail("MLA actual tensor geometry unavailable")
    rows, axis, heads, dim = q.shape
    latent, rope_dim = a["kv_lora_rank"], a["qk_rope_head_dim"]
    if not _positive_ints(batch, width, latent, rows, axis, heads):
        _fail("MLA positive static geometry required")
    if dcp != 1 or tp < 1 or a["window_left"] != -1 or a["noncausal_block_size"] != 1:
        _fail("Only rank-local full causal DCP1 MLA is modeled")
    if explicit_mapping and a["mla_cache_policy"] != "logical_request_once.v2":
        _fail("Explicit logical_request_once.v2 cache policy required")
    if (
        not _nonneg_int(rope_dim)
        or cache.shape[2:] != (1, dim)
        or dim != latent + rope_dim
    ):
        _fail("MLA latent/tail/cache dimensions disagree")
    if len(lengths) != rows or seq.shape != (rows,) or table.shape[0] != rows:
        _fail("MLA actual metadata row count mismatch")
    page = cache.shape[1]
    if any(
        type(n) is not int or not axis <= n <= table.shape[1] * page for n in lengths
    ):
        _fail("MLA visible lengths exceed the actual row/page geometry")
    kv_rows, attended = _mla_lengths(
        a, lengths, (rows, axis), batch, width, explicit_mapping
    )
    tokens, f = batch * width, 2 * heads * (dim + latent) * attended
    r = (
        _bytes(q, seq)
        + _element_bytes(cache) * dim * kv_rows
        + _element_bytes(table) * sum((n + page - 1) // page for n in lengths)
    )
    proj, out = op.inputs.get("value_weight"), _first_output(op)
    _check(out is not None, "MLA returned boundary output unavailable")
    if proj is not None:
        _check(not a["return_lse"], "MLA projected-value output boundary mismatch")
        ef, er = _projection(op, proj, out, tokens, heads, latent)
        f, r = f + ef, r + er
    elif out.shape != (rows, axis, heads, latent):
        _fail("MLA latent output boundary mismatch")
    w = out.logical_bytes
    if a["return_lse"]:
        lse = op.outputs.get("return[1]")
        if (
            lse is None
            or _element_bytes(lse) != 4
            or lse.logical_bytes != 4 * tokens * heads
        ):
            _fail("MLA LSE output boundary unavailable")
        w += lse.logical_bytes
    ct = _portable_mla_compute_type(op) if proj is None else None
    return _cost("logical_io_once", f, r, w, "diagnostic_mla_decode.v2", ct=ct)


_EXPERT_FIELDS = {
    "hidden_dim": "self.hidden_size",
    "useful_intermediate": "self.profile_useful_intermediate_size",
    "num_experts": "self.num_experts",
    "local_experts": "self.num_local_experts",
    "ep_rank": "self.ep_rank",
    "ep_size": "self.ep_size",
    "tp_size": "self.tp_size",
    "zero_experts": "self.zero_expert_num",
    "redundant_experts": "self.ep_num_redundant_experts",
    "weight_format": "self._quant_kind",
    "scale_block_shape": "self.profile_scale_block_shape",
    "all_to_all": "self.plan.supports_all_to_all_ep",
    "group_count": "moe_group_count",
    "route_policy": "moe_route_policy",
    "expert_placement": "moe_expert_placement",
    "enable_eplb": "moe_enable_eplb",
}
_EXPERT_INPUTS = {
    "w13": "self.w13_weight",
    "w2": "self.w2_weight",
    "routes": "topk_output.topk_ids",
    "weights": "topk_output.topk_weights",
    "scale13": "self.w13_weight_scale_inv",
    "scale2": "self.w2_weight_scale_inv",
}


def _scale_bytes(op, experts, hidden, allocated, unique):
    a = op.scalar_args
    if a["weight_format"] == "unquant":
        return 0, True
    if a["weight_format"] != "fp8":
        _fail("Expected unquantized or block-scaled FP8 weights")
    block = a["scale_block_shape"]
    if (
        not isinstance(block, (tuple, list))
        or len(block) != 2
        or not _positive_ints(*block)
    ):
        return 0, False
    n, k = block
    shapes = (
        ("scale13", (experts, 2 * ((allocated + n - 1) // n), (hidden + k - 1) // k)),
        ("scale2", (experts, (hidden + n - 1) // n, (allocated + k - 1) // k)),
    )
    size, complete = 0, True
    for name, shape in shapes:
        scale = op.inputs.get(name)
        if scale is None:
            complete = False
            continue
        _check(scale.shape == shape, "Actual FP8 expert scale geometry mismatch")
        _element_bytes(scale)
        size += scale.logical_bytes // experts * unique
    return size, complete


def grouped_experts_cost_v2(op):
    fields = (
        *_EXPERT_FIELDS,
        *[
            "dcp_size",
            "do_finalize",
            "shared_projection",
            "allocated_intermediate",
            "logical_tokens",
        ],
    )
    a = op.scalar_args
    kernel_routing = a.get("route_policy") == "kernel_routing" and (
        "routes" not in op.inputs or "weights" not in op.inputs
    )
    if kernel_routing:
        x, w13, w2 = _require_contract(op, fields, ["hidden_states", "w13", "w2"])
        ids = op.inputs.get("routes")
        weights = op.inputs.get("weights")
    else:
        x, ids, weights, w13, w2 = _require_contract(
            op, fields, ["hidden_states", "routes", "weights", "w13", "w2"]
        )
    routes = op.tensor_values.get("routes")
    route_summary = op.tensor_values.get("local_route_summary")
    if not kernel_routing and routes is None and route_summary is None:
        _fail("Actual per-call routing IDs unavailable")
    if (
        a["route_policy"] not in ("global_expert_id", "kernel_routing")
        or a["expert_placement"] != "trivial"
    ):
        _fail("Require trivial placement with global or kernel expert routing")
    if a["enable_eplb"] or a["redundant_experts"] != 0:
        _fail("Expert redundancy and EPLB are unsupported")
    if (a["zero_experts"], a["tp_size"]) != (0, 1) or a["dcp_size"] < 1:
        _fail("Expected Z0 TP1 expert geometry")
    if a["all_to_all"] or a["shared_projection"] or not a["do_finalize"]:
        _fail("Require local finalized experts without shared fusion")
    hidden, useful, allocated = (
        a["hidden_dim"],
        a["useful_intermediate"],
        a["allocated_intermediate"],
    )
    if type(useful) is not int or not 0 < useful <= allocated:
        _fail("Invalid pre-padding intermediate size")
    experts, total = a["local_experts"], a["num_experts"]
    if (
        not _positive_ints(experts, a["ep_size"], total)
        or type(a["ep_rank"]) is not int
        or experts * a["ep_size"] != total
        or not 0 <= a["ep_rank"] < a["ep_size"]
    ):
        _fail("Invalid contiguous EP ownership")
    if w13.shape != (experts, 2 * allocated, hidden):
        _fail("Expert gate/up weight geometry mismatch")
    if w2.shape != (experts, hidden, allocated):
        _fail("Expert down weight geometry mismatch")
    groups, tokens = a["group_count"], a["logical_tokens"]
    if kernel_routing:
        if len(x.shape) != 2 or x.shape[1] != hidden:
            _fail("Expected 2D hidden_states matching hidden_dim")
        topk = a.get("moe_top_k", a.get("self.top_k"))
        if not _positive_ints(groups, topk):
            _fail("kernel_routing requires positive group_count and top_k")
        x_rows = x.shape[0]
        if groups == a["ep_size"] and x_rows >= 1:
            # Group-major layout: x contains groups * local_rows across all groups,
            # so each EP rank owning one group processes x_rows // groups local rows.
            _check(
                x_rows % groups == 0,
                "kernel_routing group-major rows must be divisible by group_count",
            )
            local_rows = x_rows // groups
            local_count = local_rows * topk
            eff_tokens = local_rows
        else:
            local_count = round(x_rows * topk / a["ep_size"])
            eff_tokens = max(1, round(x_rows / a["ep_size"]))
        # Analytical expected unique local experts under uniform routing occupancy
        p_miss = max(0.0, 1.0 - float(topk) / float(experts)) ** eff_tokens
        unique = min(experts, max(1, round(experts * (1.0 - p_miss))))
        router_bytes = int(a.get("moe_router_logits_bytes") or (x_rows * experts * 4))
        scales, complete_io = _scale_bytes(op, experts, hidden, allocated, unique)
        r = (
            x.logical_bytes
            + router_bytes
            + scales
            + _bytes(w13, w2) // experts * unique
        )
        out = op.outputs.get("return")
        if out is None or out.shape != x.shape:
            _fail("Expected finalized expert output matching input")
        note = (
            "kernel_routing analytical occupancy (exact FLOPs for EP==G; expected unique experts for HBM)"
            if complete_io
            else "kernel_routing; scale descriptions unavailable"
        )
        hbm, f = (
            ("logical_io_once" if complete_io else "unavailable"),
            6 * local_count * hidden * useful,
        )
        ct = _matmul_compute_type(op, w13, w2)
        w = out.logical_bytes
        return _cost(
            hbm, f, r, w, "diagnostic_grouped_experts.v2", ct=ct, extra=(note,)
        )
    if (len(x.shape), len(weights.shape)) != (2, 2) or x.shape[1] != hidden:
        _fail("Expected grouped rows and rectangular top-k weights")
    rows, topk = weights.shape
    if not _positive_ints(groups) or rows != groups * tokens or x.shape[0] != rows:
        _fail("Invalid group-major row geometry")
    _check(ids.shape == (rows * topk,), "Route count disagrees with live row geometry")
    if routes is not None:
        if len(routes) != rows * topk:
            _fail("Route count disagrees with live row geometry")
        if any(type(e) is not int or not 0 <= e < total for e in routes):
            _fail("Expected real global expert IDs without placeholders")
        per_group, rem = divmod(total, groups)
        if rem or any(
            e // per_group != i // (topk * tokens) for i, e in enumerate(routes)
        ):
            _fail("Expert IDs violate group-major row mapping")
        first = a["ep_rank"] * experts
        local = [e for e in routes if first <= e < first + experts]
        local_count, unique = len(local), len(set(local))
    else:
        if (
            not _valid_ints(route_summary, (2,))
            or not 0 <= route_summary[0] <= rows * topk
            or not 0 <= route_summary[1] <= experts
        ):
            _fail("Actual per-call routing IDs unavailable")
        local_count, unique = route_summary
    scales, complete_io = _scale_bytes(op, experts, hidden, allocated, unique)
    r = _bytes(x, ids, weights) + scales + _bytes(w13, w2) // experts * unique
    out = op.outputs.get("return")
    if out is None or out.shape != x.shape:
        _fail("Expected finalized expert output matching input")
    note = (
        "scale descriptions complete"
        if complete_io
        else "scale descriptions unavailable; logical byte subtotal incomplete and Estimated MBU unavailable"
    )
    hbm, f = (
        ("logical_io_once" if complete_io else "unavailable"),
        6 * local_count * hidden * useful,
    )
    w, ct = out.logical_bytes, _matmul_compute_type(op, w13, w2)
    return _cost(hbm, f, r, w, "diagnostic_grouped_experts.v2", ct=ct, extra=(note,))


def _with_hbm(cost, rule, hbm_policy):
    hbm = cost.estimated_hbm_bytes if hbm_policy == "logical_io_once" else None
    return replace(cost, rule=rule, estimated_hbm_bytes=hbm)


def mla_decode_cost(op, *, hbm_policy):
    return _with_hbm(
        _mla_decode_cost(op, explicit_mapping=False), "mla_decode.v2", hbm_policy
    )


def mla_projection_cost(op, *, hbm_policy):
    return _with_hbm(mla_project_value_cost_v2(op), "mla_project_value.v2", hbm_policy)


def _aliased(values, aliases):
    return values | {k: values[v] for k, v in aliases.items() if v in values}


def grouped_expert_cost(op, *, hbm_policy):
    fields = (*_EXPERT_FIELDS.values(), "logical_batch", "dcp_size", "do_finalize")
    kernel_routing = op.scalar_args.get("moe_route_policy") == "kernel_routing" and (
        _EXPERT_INPUTS["routes"] not in op.inputs
        or _EXPERT_INPUTS["weights"] not in op.inputs
    )
    tensors = (
        ("hidden_states", *(_EXPERT_INPUTS[n] for n in ("w13", "w2")))
        if kernel_routing
        else (
            "hidden_states",
            *(_EXPERT_INPUTS[n] for n in ("w13", "w2", "routes", "weights")),
        )
    )
    _require_contract(op, fields, tensors)
    a = _aliased(op.scalar_args, _EXPERT_FIELDS)
    batch, width, tokens = (
        a["logical_batch"],
        a.get("query_width"),
        a.get("logical_tokens"),
    )
    if tokens is None or width is not None:
        if not _positive_ints(batch, width):
            _fail("Actual logical batch/query width unavailable")
        if tokens is not None and tokens != batch * width:
            _fail("Token count differs from logical batch/query width")
        tokens = batch * width
    groups, num_global = (
        a.get("group_count"),
        a.get("profile_argument_num_global_tokens"),
    )
    if (
        _positive_ints(groups, num_global)
        and num_global == op.inputs["hidden_states"].shape[0]
        and num_global % groups == 0
        and (num_global // groups) % tokens == 0
    ):
        tokens = num_global // groups
    if type(a["ep_rank"]) is not int or not _positive_ints(
        batch, tokens, *(a[k] for k in _POS_EXPERT_KEYS)
    ):
        _fail("Invalid logical/expert parallel geometry")
    inputs = _aliased(op.inputs, _EXPERT_INPUTS)
    w2 = inputs["w2"]
    _check(len(w2.shape) == 3, "Actual expert weight geometry unavailable")
    if not kernel_routing:
        ids = inputs["routes"]
        if len(ids.shape) != 2 or ids.stride != (ids.shape[1], 1):
            _fail("Expected a contiguous matrix of live routes")
        inputs["routes"] = replace(ids, shape=(prod(ids.shape),), stride=(1,))
    a.update(
        allocated_intermediate=w2.shape[-1],
        logical_tokens=tokens,
        shared_projection="shared_input" in op.inputs,
    )
    vals = {
        "routes": op.tensor_values.get(_EXPERT_INPUTS["routes"]),
        "local_route_summary": op.tensor_values.get("local_route_summary"),
    }
    record = replace(op, inputs=inputs, scalar_args=a, tensor_values=vals)
    return _with_hbm(grouped_experts_cost_v2(record), "grouped_experts.v2", hbm_policy)

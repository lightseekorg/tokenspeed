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

from dataclasses import dataclass, replace
from functools import partial
from math import prod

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
_LAUNCH_KEYS = (
    "name",
    "grid",
    "block",
    "registers_per_thread",
    "static_shared_memory",
    "dynamic_shared_memory",
    "cluster",
)


def launch_signature(kernel):
    if not isinstance(kernel, dict):
        return None
    selected = {k: kernel.get(k) for k in _LAUNCH_KEYS}
    if any(
        v is None or (isinstance(v, list) and any(x is None for x in v))
        for v in selected.values()
    ):
        return None
    return selected


def _eager_host_control_input(op_name, implementation, source_sha256, name, tensor):
    """Identify the reviewed prefill descriptor that never reaches CUDA."""
    return (
        op_name == "conv.causal_conv1d_prefill"
        and implementation == "triton_causal_conv1d_prefill"
        and source_sha256
        == "ea8392048dfbf8111f5e99f99b9ecf08f8fa9842d5fb6cb85ebd48837146d6d7"
        and name == "prefill_metadata.cu_seqlens_cpu"
        and tensor["device"] == "cpu"
        and tensor["dtype"] == "torch.int64"
        and tuple(tensor["shape"]) == (2,)
        and tuple(tensor["stride"]) == (1,)
        and tensor.get("storage_offset") == 0
        and tensor["logical_bytes"] == 16
    )


def _tensors(op: OpRecord, role: str, *inputs: str, outputs=("return",)):
    try:
        return tuple(op.inputs[k] for k in inputs) + tuple(
            op.outputs[k] for k in outputs
        )
    except KeyError as exc:
        raise ValueError(f"Missing {role}: {exc}") from exc


def _same_device(first, *others) -> bool:
    return all(t.device == first.device for t in others)


def _native_group(first, *others) -> bool:
    return first.dtype in _HALF_DTYPES and all(
        t.dtype == first.dtype and t.device == first.device for t in others
    )


def _read_bytes(op: OpRecord, *names: str) -> int:
    return sum(op.inputs[n].logical_bytes for n in names if n in op.inputs)


def _trait(op: OpRecord, name: str):
    return op.scalar_args.get(name, op.static_traits.get(name))


def _positive_ints(*values) -> bool:
    return all(type(v) is int and v > 0 for v in values)


def _element_bytes(tensor: TensorDescription) -> int:
    count, size = prod(tensor.shape), tensor.logical_bytes
    if count <= 0 or size <= 0 or size % count:
        raise ValueError("Invalid logical tensor byte geometry")
    return size // count


def _logical_cost(
    hbm_policy: str,
    flops: int,
    reads: int,
    writes: int,
    *,
    rule: str,
    assumptions: tuple[str, ...],
    compute_type: str | None = None,
    compute_components: tuple[ComputeComponent, ...] | None = None,
    communication: CollectiveTraffic | None = None,
) -> OpCost:
    return OpCost(
        useful_flops=flops,
        executed_flops=None,
        logical_read_bytes=reads,
        logical_write_bytes=writes,
        estimated_hbm_bytes=reads + writes if hbm_policy == "logical_io_once" else None,
        rule=rule,
        assumptions=assumptions,
        compute_type=compute_type,
        compute_components=compute_components,
        communication=communication,
    )


def _fp32_simt(op: OpRecord, tensor: TensorDescription) -> str | None:
    return (
        "fp32_simt"
        if tensor.device.startswith("cuda:") and not op.autocast_enabled
        else None
    )


def _selected_engine_contract(op: OpRecord) -> tuple[str, str] | None:
    """Return (compute_type, contract_id) only for a valid single-leaf declaration."""
    args = op.scalar_args
    ct, cid = args.get("selected_compute_type"), args.get("selected_engine_contract_id")
    if (
        not isinstance(ct, str)
        or not ct.endswith(("_tensor", "_simt"))
        or not isinstance(cid, str)
        or not cid
    ):
        return None
    names, types, ids = (
        args.get("selected_kernel_names"),
        args.get("selected_compute_types"),
        args.get("selected_engine_contract_ids"),
    )
    if (
        not isinstance(names, (tuple, list))
        or len(names) != 1
        or not isinstance(types, (tuple, list))
        or list(types) != [ct]
        or not isinstance(ids, (tuple, list))
        or list(ids) != [cid]
    ):
        return None
    return ct, cid


def _matmul_compute_type(op: OpRecord, *operands: TensorDescription) -> str | None:
    if (
        op.autocast_enabled
        or not operands
        or any(not t.device.startswith("cuda:") for t in operands)
    ):
        return None
    ct = _trait(op, "compute_type")
    if ct is None:
        sel = _selected_engine_contract(op)
        return sel[0] if sel is not None else None
    if not isinstance(ct, str) or not ct.endswith(("_tensor", "_simt")):
        raise ValueError("Explicit compute_type must identify precision and engine")
    return ct


def _quantized_matmul_engine(
    op: OpRecord, flops: int, missing_reason: str, *operands: TensorDescription
) -> tuple[str | None, tuple[ComputeComponent, ...]]:
    ct = _matmul_compute_type(op, *operands)
    if ct is None:
        return None, (ComputeComponent(flops, None, missing_reason=missing_reason),)
    sel = _selected_engine_contract(op)
    cid = (
        sel[1]
        if sel is not None and sel[0] == ct
        else op.scalar_args.get("compute_type_source")
    )
    return ct, (ComputeComponent(flops, ct, contract_id=cid),)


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
        if len(lhs.shape) != 2 or len(rhs.shape) != 2:
            raise ValueError("DenseMatmulCost requires 2D operands")
        m, k = lhs.shape
        rhs_k, n = rhs.shape
        if k != rhs_k or out.shape != (m, n):
            raise ValueError("GEMM shapes do not match")
        flops = 2 * m * n * k
        return OpCost(
            useful_flops=flops,
            executed_flops=flops,
            logical_read_bytes=lhs.logical_bytes + rhs.logical_bytes,
            logical_write_bytes=out.logical_bytes,
            estimated_hbm_bytes=None,
            rule="dense_mm.v1",
            assumptions=(
                "unquantized dense A@B without padding or fusion",
                "each operand read once; output written once",
                "logical bytes do not measure HBM traffic",
            ),
            compute_type=_matmul_compute_type(op, lhs, rhs),
        )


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
    if len(lhs.shape) != ndim or len(rhs.shape) != ndim:
        raise ValueError("Dense projection operand ranks do not match the rule")
    batch_shape = lhs.shape[:-2]
    if batch_shape != rhs.shape[:-2] or (
        lhs.dtype != rhs.dtype
        and not (
            allow_mixed_float
            and lhs.dtype in _FLOAT_DTYPES
            and rhs.dtype in _FLOAT_DTYPES
        )
    ):
        raise ValueError("Dense projection operands must match dtype and batch")
    m, k = lhs.shape[-2:]
    n, rhs_k = rhs.shape[-2:]
    if k != rhs_k or out.shape != (*batch_shape, m, n):
        raise ValueError("Dense projection shapes do not match A @ B.transpose(-1, -2)")
    assumptions = (
        "useful dense matmul FLOPs only; bias, alpha and dtype conversions excluded",
        "output dtype does not select the compute peak",
        "compute peak requires an explicit implementation contract or execution decision",
        "logical IO does not establish physical HBM traffic",
    ) + (
        (
            "HBM estimate assumes one operand read and one final output write; cache reuse, reloads, intermediate buffers and workspace excluded",
        )
        if hbm_policy == "logical_io_once"
        else ()
    )
    return _logical_cost(
        hbm_policy,
        2 * (lhs.shape[0] if ndim == 3 else 1) * m * n * k,
        _read_bytes(op, lhs_name, rhs_name, "bias", "alpha"),
        out.logical_bytes,
        rule=f"dense_projection_{ndim}d.v1" if rule is None else rule,
        assumptions=assumptions,
        compute_type=_matmul_compute_type(op, lhs, rhs),
    )


def _dense_mv(op: OpRecord, *, hbm_policy: str) -> OpCost:
    """Count dense MV or split BF16x3 FP32 MV ``x @ weight.T``."""
    if "weight_split" in op.inputs and "weight" not in op.inputs:
        lhs, split, out = _tensors(
            op, "BF16x3 dense MV tensor role", "x", "weight_split"
        )
        if (
            len(lhs.shape) != 2
            or len(split.shape) != 3
            or split.shape[0] != 3
            or lhs.dtype != "torch.bfloat16"
            or split.dtype != "torch.bfloat16"
            or out.dtype != "torch.float32"
            or not _same_device(lhs, split, out)
        ):
            raise ValueError(
                "BF16x3 MV requires BF16 x[M,K], BF16 weight_split[3,N,K] and FP32 out[M,N]"
            )
        m, k = lhs.shape
        _, n, rhs_k = split.shape
        if k != rhs_k or out.shape != (m, n):
            raise ValueError("BF16x3 MV shapes do not match x @ weight.T")
        assumptions = (
            "useful dense matmul FLOPs only; split-weight decomposition work excluded",
            "output dtype does not select the compute peak",
            "compute peak requires an explicit implementation contract or execution decision",
            "logical IO counts the 3-plane BF16 split weight read once",
        ) + (
            (
                "HBM estimate assumes one operand read and one final output write; cache reuse, reloads, intermediate buffers and workspace excluded",
            )
            if hbm_policy == "logical_io_once"
            else ()
        )
        return _logical_cost(
            hbm_policy,
            2 * m * n * k,
            lhs.logical_bytes + split.logical_bytes,
            out.logical_bytes,
            rule="dense_mv.v1",
            assumptions=assumptions,
            compute_type=_matmul_compute_type(op, lhs, split),
        )
    return _dense_projection(
        op,
        ndim=2,
        hbm_policy=hbm_policy,
        lhs_name="x",
        rhs_name="weight",
        allow_mixed_float=True,
        rule="dense_mv.v1",
    )


def _block_scaled_matmul(op: OpRecord, *, hbm_policy: str) -> OpCost:
    """E4M3 A @ B.T, including 128-wide FP32 scales and BF16 output."""
    lhs, rhs, lhs_scale, rhs_scale, out = _tensors(
        op, "block-scaled GEMM tensor", "A", "B", "A_scales", "B_scales"
    )
    if len(lhs.shape) != 2 or len(rhs.shape) != 2:
        raise ValueError("Block-scaled GEMM requires 2D operands")
    m, k = lhs.shape
    n, rhs_k = rhs.shape
    if (
        min(m, n, k) < 1
        or k != rhs_k
        or k % 128
        or n % 64
        or out.shape != (m, n)
        or lhs_scale.shape != (m, k // 128)
        or rhs_scale.shape != ((n + 127) // 128, k // 128)
    ):
        raise ValueError("Block-scaled GEMM shapes or 128-wide scales disagree")
    if (
        not (lhs.dtype == rhs.dtype == "torch.float8_e4m3fn")
        or out.dtype != "torch.bfloat16"
        or not (lhs_scale.dtype == rhs_scale.dtype == "torch.float32")
        or not _same_device(lhs, rhs, lhs_scale, rhs_scale, out)
    ):
        raise ValueError(
            "Expected colocated E4M3 operands, FP32 scales and BF16 output"
        )
    flops = 2 * m * n * k
    ct, comps = _quantized_matmul_engine(
        op,
        flops,
        "FP8 matrix mainloop engine unavailable: reviewed source/fallback universe or matching selected-engine proof required",
        lhs,
        rhs,
    )
    return _logical_cost(
        hbm_policy,
        flops,
        sum(t.logical_bytes for t in (lhs, rhs, lhs_scale, rhs_scale)),
        out.logical_bytes,
        rule="fp8_block_mm.v1",
        assumptions=(
            "useful matmul FLOPs; quantization, scale arithmetic and padding excluded",
            "activation quantization occurs before this GEMM scope",
            "FP8 storage does not establish the selected matrix engine; a reviewed mainloop/source-universe contract is required",
            "boundary IO read/write once; temporary scale layouts and reloads excluded",
            "logical IO does not establish physical HBM traffic",
        ),
        compute_type=ct,
        compute_components=comps,
    )


def _block_scaled_matmul_v2(op: OpRecord, *, hbm_policy: str) -> OpCost:
    """2D/3D block-scaled or MXFP8 A @ B.transpose(-1, -2) with FP32/UE8M0 scales."""
    lhs, rhs, lhs_scale, rhs_scale, out = _tensors(
        op, "block-scaled FP8 GEMM tensor", "A", "B", "A_scales", "B_scales"
    )
    if len(lhs.shape) not in (2, 3) or len(rhs.shape) != len(lhs.shape):
        raise ValueError("Block-scaled FP8 GEMM requires matching 2D or 3D operands")
    batch_shape = lhs.shape[:-2]
    m, k = lhs.shape[-2:]
    n, rhs_k = rhs.shape[-2:]
    if (
        batch_shape != rhs.shape[:-2]
        or min(*batch_shape, m, n, k) < 1
        or k != rhs_k
        or out.shape != (*batch_shape, m, n)
    ):
        raise ValueError("Block-scaled FP8 GEMM operand/output shapes disagree")
    if (
        lhs.dtype not in _FP8_DTYPES
        or rhs.dtype != lhs.dtype
        or out.dtype not in _FLOAT_DTYPES
        or lhs_scale.dtype not in _FP8_SCALE_DTYPES
        or rhs_scale.dtype not in _FP8_SCALE_DTYPES
        or not _same_device(lhs, rhs, lhs_scale, rhs_scale, out)
    ):
        raise ValueError(
            "Expected colocated FP8 operands, block scales and floating output"
        )
    flops = 2 * (batch_shape[0] if batch_shape else 1) * m * n * k
    ct, comps = _quantized_matmul_engine(
        op,
        flops,
        "FP8 block-scaled mainloop engine unavailable: explicit contract required",
        lhs,
        rhs,
    )
    return _logical_cost(
        hbm_policy,
        flops,
        _read_bytes(op, "A", "B", "A_scales", "B_scales", "alpha"),
        out.logical_bytes,
        rule="fp8_block_mm.v2",
        assumptions=(
            "useful matmul FLOPs; quantization, scale arithmetic and padding excluded",
            "activation quantization occurs before this GEMM scope",
            "FP8 storage does not establish the selected matrix engine; explicit contract required",
            "boundary IO read/write once; temporary scale layouts and reloads excluded",
            "logical IO does not establish physical HBM traffic",
        ),
        compute_type=ct,
        compute_components=comps,
    )


def _fp8_scaled_matmul(op: OpRecord, *, hbm_policy: str) -> OpCost:
    """2D/3D per-tensor or per-channel scaled FP8 GEMM (NK or KN B layout)."""
    lhs, rhs, lhs_scale, rhs_scale, out = _tensors(
        op, "scaled FP8 GEMM tensor", "A", "B", "A_scales", "B_scales"
    )
    if len(lhs.shape) not in (2, 3) or len(rhs.shape) != len(lhs.shape):
        raise ValueError("Scaled FP8 GEMM requires matching 2D or 3D operands")
    batch_shape = lhs.shape[:-2]
    m, k = lhs.shape[-2:]
    if (
        len(out.shape) != len(lhs.shape)
        or out.shape[:-2] != batch_shape
        or out.shape[-2] != m
    ):
        raise ValueError("Scaled FP8 GEMM output geometry disagrees with A")
    n = out.shape[-1]
    layout = _trait(op, "b_layout")
    valid_b = (
        {(n, k)} if layout == "NK" else {(k, n)} if layout == "KN" else {(k, n), (n, k)}
    )
    if (
        batch_shape != rhs.shape[:-2]
        or min(*batch_shape, m, n, k) < 1
        or rhs.shape[-2:] not in valid_b
    ):
        raise ValueError("Scaled FP8 GEMM weight shape disagrees with A and output")
    if (
        lhs.dtype not in _FP8_DTYPES
        or rhs.dtype != lhs.dtype
        or out.dtype not in _FLOAT_DTYPES
        or not (lhs_scale.dtype == rhs_scale.dtype == "torch.float32")
        or not _same_device(lhs, rhs, lhs_scale, rhs_scale, out)
    ):
        raise ValueError(
            "Expected colocated FP8 operands, FP32 scales and floating output"
        )
    flops = 2 * (batch_shape[0] if batch_shape else 1) * m * n * k
    ct, comps = _quantized_matmul_engine(
        op,
        flops,
        "Scaled FP8 matrix engine unavailable: explicit contract required",
        lhs,
        rhs,
    )
    return _logical_cost(
        hbm_policy,
        flops,
        _read_bytes(op, "A", "B", "A_scales", "B_scales", "alpha", "bias"),
        out.logical_bytes,
        rule="fp8_scaled_mm.v1",
        assumptions=(
            "useful matmul FLOPs; quantization, scale/bias epilogue and padding excluded",
            "FP8 storage does not establish the selected matrix engine; explicit contract required",
            "boundary IO read/write once; reloads and workspace excluded",
            "logical IO does not establish physical HBM traffic",
        ),
        compute_type=ct,
        compute_components=comps,
    )


def _nvfp4_matmul(op: OpRecord, *, hbm_policy: str) -> OpCost:
    """2D NVFP4 GEMM supporting packed W4A4 and BF16-activation W4A16."""
    lhs, rhs, rhs_scale, out = _tensors(op, "NVFP4 GEMM tensor", "A", "B", "B_scales")
    if len(lhs.shape) != 2 or len(rhs.shape) != 2 or len(out.shape) != 2:
        raise ValueError("NVFP4 GEMM requires 2D operands and output")
    m, n = lhs.shape[0], out.shape[1]
    if out.shape[0] != m or min(m, n) < 1 or rhs.dtype not in _NVFP4_DTYPES:
        raise ValueError("NVFP4 GEMM output or packed weight geometry mismatch")
    if lhs.dtype in _NVFP4_DTYPES:
        lhs_scale = op.inputs.get("A_scales")
        if lhs_scale is None:
            raise ValueError("W4A4 NVFP4 GEMM requires A_scales")
        k_packed, k = lhs.shape[1], lhs.shape[1] * 2
        if k_packed < 1 or rhs.shape not in {(k_packed, n), (n, k_packed)}:
            raise ValueError("W4A4 NVFP4 GEMM packed K/N dimensions disagree")
        colocated = (lhs, rhs, lhs_scale, rhs_scale, out)
    elif lhs.dtype in _HALF_DTYPES:
        if "A_scales" in op.inputs:
            raise ValueError("W4A16 NVFP4 GEMM cannot carry A_scales")
        k = lhs.shape[1]
        if k < 2 or k % 2 or rhs.shape not in {(n, k // 2), (k // 2, n)}:
            raise ValueError("W4A16 NVFP4 GEMM K/N dimensions disagree")
        colocated = (lhs, rhs, rhs_scale, out)
    else:
        raise ValueError("NVFP4 GEMM requires packed FP4 or FP16/BF16 activations")
    if out.dtype not in _FLOAT_DTYPES or not _same_device(*colocated):
        raise ValueError("NVFP4 GEMM requires colocated operands and floating output")
    flops = 2 * m * n * k
    ct, comps = _quantized_matmul_engine(
        op,
        flops,
        "NVFP4 matrix engine unavailable: explicit contract required",
        lhs,
        rhs,
    )
    return _logical_cost(
        hbm_policy,
        flops,
        _read_bytes(op, "A", "B", "A_scales", "B_scales", "alpha"),
        out.logical_bytes,
        rule="nvfp4_mm.v1",
        assumptions=(
            "useful matmul FLOPs use logical unpacked K (2 elements per packed FP4 byte)",
            "dequantization, block scales and alpha arithmetic excluded from useful FLOPs",
            "packed storage does not establish the selected matrix engine; explicit contract required",
            "boundary IO read/write once; reloads and workspace excluded",
        ),
        compute_type=ct,
        compute_components=comps,
    )


def _grouped_bf16_projection(op: OpRecord, *, hbm_policy: str) -> OpCost:
    x, weight, out = _tensors(op, "grouped BF16 projection tensor", "x", "weight")
    if len(x.shape) != 3 or len(weight.shape) != 3 or len(out.shape) != 3:
        raise ValueError("Grouped BF16 projection requires 3D x, weight and output")
    m, g, k = x.shape
    wg, n, wk = weight.shape
    if (
        min(m, g, n, k) < 1
        or g != wg
        or k != wk
        or out.shape != (m, g, n)
        or not (x.dtype == weight.dtype == out.dtype == "torch.bfloat16")
        or not _same_device(x, weight, out)
    ):
        raise ValueError("Grouped BF16 projection shapes, dtypes or devices disagree")
    return _logical_cost(
        hbm_policy,
        2 * g * m * n * k,
        x.logical_bytes + weight.logical_bytes,
        out.logical_bytes,
        rule="grouped_bf16_projection.v1",
        assumptions=(
            "useful batched matmul FLOPs 2*G*M*N*K across all groups",
            "compute peak requires an explicit implementation contract or execution decision",
            "boundary IO read/write once; reloads excluded",
        ),
        compute_type=_matmul_compute_type(op, x, weight),
    )


def _fp8_token_group_quant(op: OpRecord, *, hbm_policy: str) -> OpCost:
    if (
        _trait(op, "granularity") not in {"token_group", "token_group_128"}
        or _trait(op, "scale_encoding") != "float32"
    ):
        raise ValueError(
            "FP8 quantization cost requires 128-wide groups and FP32 scales"
        )
    x, values, scales = _tensors(op, "FP8 quantization tensor", "x", outputs=_PAIR)
    if (
        len(x.shape) != 2
        or min(x.shape) < 1
        or x.shape[-1] % 128
        or values.shape != x.shape
        or scales.shape != (x.shape[0], x.shape[1] // 128)
        or x.dtype not in _HALF_DTYPES
        or values.dtype != "torch.float8_e4m3fn"
        or scales.dtype != "torch.float32"
        or not _same_device(x, values, scales)
    ):
        raise ValueError(
            "FP8 quantization requires matching values and [M,K/128] FP32 scales"
        )
    return _logical_cost(
        hbm_policy,
        prod(x.shape),
        x.logical_bytes,
        values.logical_bytes + scales.logical_bytes,
        rule="fp8_token_group_128.v1",
        assumptions=(
            "one FP32 rescale per input element; amax, scale formation and FP8 conversion excluded",
            "boundary input read and FP8 values/FP32 scales write once",
            "temporary scale layout copies, padded scale storage and physical reloads excluded",
            "FP8 output does not select a Tensor Core compute peak",
        ),
        compute_type=_fp32_simt(op, x),
    )


def _mla_nope_prologue(op: OpRecord, *, hbm_policy: str) -> OpCost:
    if any(n.startswith(("rotary.", "expanded.")) for n in op.inputs):
        raise ValueError("MLA NoPE prologue cost excludes RoPE and expanded attention")
    if "cache.write_mask" in op.inputs:
        raise ValueError("MLA prologue masked write count is unavailable")
    q, q_pe, latent, cache, slots, out = _tensors(
        op,
        "MLA NoPE prologue tensor",
        "query",
        "q_pe",
        "latent_cache",
        "cache.kv_cache",
        "cache.slots",
        outputs=("return.query",),
    )
    if len(q.shape) != 3 or len(q_pe.shape) != 3 or len(latent.shape) != 2:
        raise ValueError("MLA prologue requires query/q_pe[T,H,D] and latent[T,D]")
    tokens, heads, width = q.shape
    if (
        min(tokens, heads, width) < 1
        or q_pe.shape[:2] != (tokens, heads)
        or not 0 <= q_pe.shape[-1] < width
        or latent.shape != (tokens, width)
        or out.shape != q.shape
        or slots.shape != (tokens,)
        or slots.dtype not in _INDEX_DTYPES
        or len(cache.shape) not in (3, 4)
        or cache.shape[-2:] != (1, width)
        or prod(cache.shape[:-2]) < tokens
    ):
        raise ValueError("MLA prologue input, cache and output geometry disagree")
    if (
        q.dtype not in _HALF_DTYPES
        or any(t.dtype != q.dtype for t in (q_pe, latent, out))
        or cache.dtype not in {q.dtype, "torch.bfloat16"}
        or not _same_device(q, q_pe, latent, out, cache, slots)
    ):
        raise ValueError(
            "MLA NoPE prologue requires colocated native FP16/BF16 tensors"
        )
    row_bytes = cache.logical_bytes // prod(cache.shape[:-2])
    return _logical_cost(
        hbm_policy,
        0,
        q_pe.logical_bytes + latent.logical_bytes + slots.logical_bytes,
        q_pe.logical_bytes + tokens * row_bytes,
        rule="mla_nope_prologue.v1",
        assumptions=(
            "NoPE copies query tail channels and stores one latent row per token",
            "absorbed query prefix and previously cached tokens are not accessed",
            "slot indices included; cache capacity and index arithmetic excluded",
            "casts, sanitization comparisons and data movement have no model FLOPs",
            "logical IO estimate assumes one read/write of touched slices, excluding cache effects",
        ),
    )


def _mla_cache_copy(op: OpRecord, *, hbm_policy: str, scatter: bool) -> OpCost:
    written_rows: int | None = None
    if scatter and "write_mask" in op.inputs:
        counts = op.tensor_values.get("write_mask_count")
        if (
            counts is None
            or len(counts) != 1
            or type(counts[0]) is not int
            or counts[0] < 0
        ):
            raise ValueError("MLA cache masked write count is unavailable")
        written_rows = counts[0]
    cache, slots, nope, rope = _tensors(
        op,
        "MLA cache copy tensor",
        "kv_buffer",
        "loc",
        "cache_k_nope",
        "cache_k_rope",
        outputs=(),
    )
    if (
        len(slots.shape) != 1
        or slots.dtype not in _INDEX_DTYPES
        or slots.stride != (1,)
        or len(cache.shape) not in (3, 4)
        or min(cache.shape) < 1
        or cache.shape[-2] != 1
        or cache.stride[-1] != 1
    ):
        raise ValueError("MLA copy requires slot indices and native cache rows")
    rows = slots.shape[0]
    if written_rows is not None and written_rows > rows:
        raise ValueError("MLA cache masked write count exceeds slot count")
    if (
        any(
            len(t.shape) not in (2, 3)
            or t.shape[0] != rows
            or prod(t.shape[1:-1]) != 1
            or t.stride[-1] != 1
            for t in (nope, rope)
        )
        or cache.shape[-1] != nope.shape[-1] + rope.shape[-1]
    ):
        raise ValueError("MLA cache copy input/output row geometry disagrees")
    if not _same_device(cache, slots, nope, rope):
        raise ValueError("MLA cache copy requires colocated tensors")
    active_rows = rows if written_rows is None else written_rows
    cache_bytes = active_rows * (cache.logical_bytes // prod(cache.shape[:-2]))
    if scatter and written_rows is not None:
        split_bytes = (
            0
            if rows == 0
            else active_rows * ((nope.logical_bytes + rope.logical_bytes) // rows)
        )
    else:
        split_bytes = nope.logical_bytes + rope.logical_bytes
    reads, writes = (
        (split_bytes + _read_bytes(op, "write_mask"), cache_bytes)
        if scatter
        else (cache_bytes, split_bytes)
    )
    return _logical_cost(
        hbm_policy,
        0,
        reads + slots.logical_bytes,
        writes,
        rule=f"mla_cache_{'scatter' if scatter else 'gather'}.v1",
        assumptions=(
            "one combined cache row per slot lookup, counting each tensor's storage dtype",
            "destination arguments are writes only; untouched rows and page gaps excluded",
            "slot indices included; repeated slots counted per access without reading their values",
            "casts, sanitization comparisons and index arithmetic have no model FLOPs",
            "logical IO estimate excludes physical reloads and cache effects",
        ),
    )


def _flash_mla(op: OpRecord, *, hbm_policy: str) -> OpCost:
    sparse = (
        "indices",
        "attn_sink",
        "extra_k_cache",
        "extra_indices_in_kvcache",
        "topk_length",
        "extra_topk_length",
    )
    if op.scalar_args.get(
        "is_fp8_kvcache"
    ) is not False or not op.inputs.keys().isdisjoint(sparse):
        raise ValueError("Paged MLA cost supports dense, native-cache attention only")
    lengths = op.tensor_values.get("cache_seqlens")
    if lengths is None:
        raise ValueError(
            "cache_seqlens snapshot unavailable; CUDA lengths require an active utilization observer and a small contiguous integer vector"
        )
    causal, vdim = op.scalar_args.get("causal"), op.scalar_args.get("head_dim_v")
    if type(causal) is not bool or type(vdim) is not int or vdim < 1:
        raise ValueError("Paged MLA requires causal and head_dim_v metadata")
    q, cache, table, seq, out, lse = _tensors(
        op,
        "paged MLA tensor",
        "q",
        "k_cache",
        "block_table",
        "cache_seqlens",
        outputs=_PAIR,
    )
    if (len(q.shape), len(cache.shape), len(table.shape)) != (4, 4, 2):
        raise ValueError(
            "Paged MLA requires q[B,Q,H,D], cache[P,S,1,D] and block_table[B,P]"
        )
    batch, qlen, heads, kdim = q.shape
    pages, psize, kv_heads, cdim = cache.shape
    if (
        min(*q.shape, *cache.shape) < 1
        or kv_heads != 1
        or cdim != kdim
        or vdim > kdim
        or table.shape[0] != batch
        or seq.shape != (batch,)
        or out.shape != (batch, qlen, heads, vdim)
        or lse.shape != (batch, heads, qlen)
        or len(lengths) != batch
    ):
        raise ValueError("Paged MLA shapes or visible lengths disagree")
    if (
        q.dtype not in _HALF_DTYPES
        or not (cache.dtype == q.dtype == out.dtype)
        or lse.dtype != "torch.float32"
        or table.dtype not in _INDEX_DTYPES
        or seq.dtype not in _INDEX_DTYPES
        or not _same_device(q, cache, table, seq, out, lse)
    ):
        raise ValueError(
            "Paged MLA requires colocated matching native tensors and integer metadata"
        )
    flops = cache_rows = used_pages = 0
    mask = "causal_lower_right" if causal else "full"
    for length in lengths:
        if type(length) is not int or not 0 <= length <= psize * table.shape[1]:
            raise ValueError("Paged MLA shapes or visible lengths disagree")
        flops += AttentionMatmulCost._matmul_flops(
            query_heads=heads,
            query_length=qlen,
            kv_length=length,
            qk_head_dim=kdim,
            value_head_dim=vdim,
            mask=mask,
        )
        cache_rows += length
        used_pages += (length + psize - 1) // psize
    reads = (
        q.logical_bytes
        + cache_rows * cache.logical_bytes // (pages * psize)
        + used_pages * (4 if table.dtype == "torch.int32" else 8)
        + seq.logical_bytes
    )
    return _logical_cost(
        hbm_policy,
        flops,
        reads,
        out.logical_bytes + lse.logical_bytes,
        rule="flashmla_decode.v1",
        assumptions=(
            "useful QK/PV matmuls with lower-right causal alignment and actual visible lengths",
            "single-token decode uses every visible KV row, without causal halving",
            "softmax, scaling, split/combine arithmetic and padding excluded from useful FLOPs",
            "each request's visible latent rows read once, shared by QK/PV and all query heads/positions",
            "HBM estimate excludes split/combine workspace, tile reloads and cross-request cache reuse",
            "cache/table allocation capacity is not traffic; only referenced logical rows/pages counted",
        ),
        compute_type=_matmul_compute_type(op, q, cache),
    )


def _varlen_attention(op: OpRecord, *, hbm_policy: str) -> OpCost:
    win = op.scalar_args.get("window_size")
    if (
        not isinstance(win, (tuple, list))
        or tuple(win) != (-1, -1)
        or op.scalar_args.get("attention_chunk") != 0
        or not op.inputs.keys().isdisjoint(
            ("qv", "q_descale", "k_descale", "v_descale", "sinks")
        )
    ):
        raise ValueError(
            "Variable-length cost supports full or causal native attention only"
        )
    causal = op.scalar_args.get("causal")
    if type(causal) is not bool:
        raise ValueError("Variable-length attention requires causal metadata")
    q, k, v, out = _tensors(
        op,
        "variable-length attention tensor",
        "q",
        "k",
        "v",
        outputs=("return" if "return" in op.outputs else "return[0]",),
    )
    if (
        any(len(t.shape) != 3 or min(t.shape) < 1 for t in (q, k, v))
        or k.shape[:2] != v.shape[:2]
        or q.shape[-1] != k.shape[-1]
        or q.shape[1] % k.shape[1]
        or out.shape != (*q.shape[:2], v.shape[-1])
        or not _native_group(q, k, v, out)
    ):
        raise ValueError(
            "Variable-length attention requires matching native packed Q/K/V and output"
        )
    lengths, meta_bytes = [], 0
    for axis, total in (("q", q.shape[0]), ("k", k.shape[0])):
        cname = f"cu_seqlens_{axis}"
        vals = op.tensor_values.get(cname)
        if vals is None:
            raise ValueError(
                f"{cname} snapshot unavailable; CUDA lengths require an active utilization observer"
            )
        desc = op.inputs.get(cname)
        if (
            desc is None
            or desc.shape != (len(vals),)
            or desc.dtype not in _INDEX_DTYPES
            or len(vals) < 2
            or any(type(x) is not int for x in vals)
            or vals[0] != 0
            or vals[-1] != total
            or any(left > right for left, right in zip(vals, vals[1:], strict=False))
        ):
            raise ValueError(
                "Cumulative attention lengths do not partition the packed tensors"
            )
        meta_bytes += desc.logical_bytes
        caps = tuple(right - left for left, right in zip(vals, vals[1:], strict=False))
        uname = f"seqused_{axis}"
        used = op.inputs.get(uname)
        if used is not None:
            uvals = op.tensor_values.get(uname)
            if (
                uvals is None
                or used.shape != (len(caps),)
                or used.dtype != "torch.int32"
                or used.device != q.device
                or len(uvals) != len(caps)
                or any(
                    type(x) is not int or not 0 <= x <= c
                    for x, c in zip(uvals, caps, strict=True)
                )
            ):
                raise ValueError(f"{uname} live lengths unavailable or out of bounds")
            meta_bytes += used.logical_bytes
            lengths.append(uvals)
        else:
            lengths.append(caps)
    if len(lengths[0]) != len(lengths[1]):
        raise ValueError(
            "Query and KV cumulative lengths have different request counts"
        )
    flops = sum(
        AttentionMatmulCost._matmul_flops(
            query_heads=q.shape[1],
            query_length=ql,
            kv_length=kl,
            qk_head_dim=q.shape[2],
            value_head_dim=v.shape[2],
            mask="causal_lower_right" if causal else "full",
        )
        for ql, kl in zip(*lengths, strict=True)
    )
    live_q, live_k = sum(lengths[0]), sum(lengths[1])
    read_bytes = (
        live_q * (q.logical_bytes // q.shape[0])
        + live_k * (k.logical_bytes // k.shape[0])
        + live_k * (v.logical_bytes // v.shape[0])
        + meta_bytes
    )
    write_bytes = 0
    for name, tensor in op.outputs.items():
        if tensor is out:
            write_bytes += live_q * (out.logical_bytes // q.shape[0])
        elif tensor.shape in ((q.shape[1], q.shape[0]), (q.shape[0], q.shape[1])):
            write_bytes += live_q * (tensor.logical_bytes // q.shape[0])
        else:
            raise ValueError(
                f"Variable-length attention output {name!r} has unsupported shape for live row IO"
            )
    return _logical_cost(
        hbm_policy,
        flops,
        read_bytes,
        write_bytes,
        rule="attention_varlen.v1",
        assumptions=(
            "packed native Q/K/V with exact per-request lengths and lower-right causal alignment",
            "useful QK/PV work only; softmax, scaling, softcap and padding excluded",
            "live logical boundary IO counted once, excluding padding; offsets, optional live lengths and returned LSE included",
            "HBM estimate excludes tiling reloads, intermediate workspace and cache effects",
        ),
        compute_type=_matmul_compute_type(op, q, k, v),
    )


def _attention_state_merge(op: OpRecord, *, hbm_policy: str) -> OpCost:
    out_a, lse_a, out_b, lse_b, out, lse = _tensors(
        op, "attention merge tensor", "out_a", "lse_a", "out_b", "lse_b", outputs=_PAIR
    )
    if (
        len(out_a.shape) != 3
        or min(out_a.shape) < 1
        or any(t.shape != out_a.shape for t in (out_b, out))
        or any(t.shape != out_a.shape[:2] for t in (lse_a, lse_b, lse))
    ):
        raise ValueError("Attention merge requires values[T,H,D] and LSE[T,H]")
    if (
        out_a.dtype not in _HALF_DTYPES
        or any(t.dtype != out_a.dtype for t in (out_b, out))
        or any(t.dtype != "torch.float32" for t in (lse_a, lse_b, lse))
        or not _same_device(out_a, out_b, out, lse_a, lse_b, lse)
    ):
        raise ValueError(
            "Attention merge requires colocated FP16/BF16 values and FP32 LSE"
        )
    return _logical_cost(
        hbm_policy,
        3 * prod(out.shape),
        sum(t.logical_bytes for t in (out_a, lse_a, out_b, lse_b)),
        out.logical_bytes + lse.logical_bytes,
        rule="attention_merge_state.v1",
        assumptions=(
            "two multiplies and one add per output value with normalized row weights",
            "weight formation, normalization division, exp/log and LSE arithmetic excluded",
            "both partial values and LSEs read once; merged values and LSE written once",
            "in-place output is a write to existing inputs, not an additional read",
            "FP32 weighted value arithmetic selects the FP32 SIMT reference peak",
            "logical IO estimate excludes physical reloads and cache effects",
        ),
        compute_type=_fp32_simt(op, out_a),
    )


def _fused_add_rmsnorm(op: OpRecord, *, hbm_policy: str) -> OpCost:
    x, residual, weight = _tensors(
        op, "fused add RMSNorm tensor", "input", "residual", "weight", outputs=()
    )
    if (
        len(x.shape) not in (2, 3)
        or not all(d > 0 for d in x.shape)
        or residual.shape != x.shape
        or weight.shape != (x.shape[-1],)
        or not _native_group(x, residual, weight)
    ):
        raise ValueError(
            "Fused add RMSNorm requires colocated matching FP16/BF16 tensors"
        )
    return _logical_cost(
        hbm_policy,
        5 * prod(x.shape),
        x.logical_bytes + residual.logical_bytes + weight.logical_bytes,
        x.logical_bytes + residual.logical_bytes,
        rule="fused_add_rmsnorm.v1",
        assumptions=(
            "5*N nominal fused residual-add + RMSNorm FLOPs",
            "per-row scalars, rsqrt, dtype conversions and reduction padding excluded",
            "FP32 arithmetic selects the FP32 SIMT reference peak",
            "in-place input and residual read once and written once",
        ),
        compute_type=_fp32_simt(op, x),
    )


def _dsa_prefill(op: OpRecord, *, hbm_policy: str) -> OpCost:
    q, topk_slots = _tensors(op, "DSA prefill tensor", "q", "topk_slots", outputs=())
    cache = op.inputs.get("sparse_kv_cache") or op.inputs.get("kv_cache")
    out = op.outputs.get("return", op.outputs.get("return[0]"))
    if cache is None or out is None:
        raise ValueError("DSA prefill requires KV cache and output tensors")
    summary = op.tensor_values.get("dsa_kv_summary")
    if (
        summary is None
        or len(summary) != 2
        or any(type(v) is not int for v in summary)
        or summary[0] < 0
    ):
        raise ValueError("DSA prefill valid KV count unavailable")
    valid_kv, unique_rows = summary
    latent = op.scalar_args.get("kv_lora_rank")
    rope = op.scalar_args.get("qk_rope_head_dim")
    if (
        len(q.shape) != 3
        or type(latent) is not int
        or type(rope) is not int
        or latent < 1
        or rope < 0
        or q.shape[2] != latent + rope
        or out.shape != (q.shape[0], q.shape[1], latent)
    ):
        raise ValueError("DSA prefill query/output geometry mismatch")
    heads, kdim = q.shape[1], latent + rope
    flops = 2 * valid_kv * heads * (kdim + latent)
    if len(cache.shape) < 2:
        raise ValueError("DSA prefill requires >=2D KV cache tensor")
    num_cache_rows = prod(cache.shape[:-1])
    if num_cache_rows < 1:
        raise ValueError("DSA prefill KV cache row count must be positive")
    row_bytes = cache.logical_bytes // num_cache_rows
    compute_type = _matmul_compute_type(op, q, cache)
    writes = out.logical_bytes + (
        op.outputs["return[1]"].logical_bytes if "return[1]" in op.outputs else 0
    )
    if unique_rows < 0:
        return OpCost(
            flops,
            compute_type,
            None,
            None,
            None,
            "dsa_prefill.v1",
            (
                "useful sparse QK^T and PV matmuls over actual valid selected KV tokens",
                "softmax, scaling and masked padding slots excluded from useful FLOPs",
                "unique referenced KV row count unavailable past snapshot threshold; HBM traffic unavailable",
            ),
        )
    reads = (
        q.logical_bytes
        + topk_slots.logical_bytes
        + _read_bytes(op, "topk_lens")
        + unique_rows * row_bytes
    )
    return _logical_cost(
        hbm_policy,
        flops,
        reads,
        writes,
        rule="dsa_prefill.v1",
        assumptions=(
            "useful sparse QK^T and PV matmuls over actual valid selected KV tokens",
            "softmax, scaling and masked padding slots excluded from useful FLOPs",
            "unique referenced KV rows read once under logical_io_once; tile reloads excluded",
        ),
        compute_type=compute_type,
    )


def _dsa_decode(op: OpRecord, *, hbm_policy: str) -> OpCost:
    q, topk_slots = _tensors(op, "DSA decode tensor", "q", "topk_slots", outputs=())
    cache = op.inputs.get("sparse_kv_cache") or op.inputs.get("kv_cache")
    out = op.outputs.get("return", op.outputs.get("return[0]"))
    if cache is None or out is None:
        raise ValueError("DSA decode requires KV cache and output tensors")
    summary = op.tensor_values.get("dsa_kv_summary")
    if (
        summary is None
        or len(summary) != 2
        or any(type(v) is not int for v in summary)
        or summary[0] < 0
    ):
        raise ValueError("DSA decode valid KV count unavailable")
    valid_kv, unique_rows = summary
    latent = op.scalar_args.get("kv_lora_rank")
    rope = op.scalar_args.get("qk_rope_head_dim")
    if type(latent) is not int or type(rope) is not int or latent < 1 or rope < 0:
        raise ValueError("DSA decode latent/rope dimensions unavailable")
    if len(q.shape) == 4:
        tokens, heads, kdim = q.shape[0] * q.shape[1], q.shape[2], q.shape[3]
        expected_out = (q.shape[0], q.shape[1], heads, latent)
    elif len(q.shape) == 3:
        tokens, heads, kdim = q.shape
        expected_out = (tokens, heads, latent)
    else:
        raise ValueError("DSA decode query rank must be 3 or 4")
    if kdim != latent + rope or out.shape not in (expected_out, (tokens, heads, latent)):
        raise ValueError("DSA decode query/output geometry mismatch")
    flops = 2 * valid_kv * heads * (kdim + latent)
    if len(cache.shape) < 2:
        raise ValueError("DSA decode requires >=2D KV cache tensor")
    num_cache_rows = prod(cache.shape[:-1])
    if num_cache_rows < 1:
        raise ValueError("DSA decode KV cache row count must be positive")
    row_bytes = cache.logical_bytes // num_cache_rows
    compute_type = _matmul_compute_type(op, q, cache)
    writes = out.logical_bytes + (
        op.outputs["return[1]"].logical_bytes if "return[1]" in op.outputs else 0
    )
    if unique_rows < 0:
        return OpCost(
            flops,
            compute_type,
            None,
            None,
            None,
            "dsa_decode.v1",
            (
                "useful sparse QK^T and PV matmuls over actual valid selected KV tokens",
                "softmax, scaling and masked padding slots excluded from useful FLOPs",
                "unique referenced KV row count unavailable past snapshot threshold; HBM traffic unavailable",
            ),
        )
    reads = (
        q.logical_bytes
        + topk_slots.logical_bytes
        + _read_bytes(op, "topk_lens")
        + unique_rows * row_bytes
    )
    return _logical_cost(
        hbm_policy,
        flops,
        reads,
        writes,
        rule="dsa_decode.v1",
        assumptions=(
            "useful sparse QK^T and PV matmuls over actual valid selected KV tokens",
            "softmax, scaling and masked padding slots excluded from useful FLOPs",
            "unique referenced KV rows read once under logical_io_once; tile reloads excluded",
        ),
        compute_type=compute_type,
    )


def _mha_decode_with_kvcache(op: OpRecord, *, hbm_policy: str) -> OpCost:
    q, k_cache, v_cache = _tensors(
        op, "MHA decode tensor", "q", "k_cache", "v_cache", outputs=()
    )
    out = op.outputs.get("return", op.outputs.get("return[0]"))
    if out is None:
        raise ValueError("MHA decode requires output tensor")
    kv_sum_vals = op.tensor_values.get("mha_decode_kv_sum")
    if (
        kv_sum_vals is None
        or len(kv_sum_vals) not in (1, 2)
        or any(type(v) is not int or v < 0 for v in kv_sum_vals)
    ):
        raise ValueError("MHA decode attended KV length summary unavailable")
    max_seqlen_q = op.scalar_args.get("max_seqlen_q", 1)
    if type(max_seqlen_q) is not int or max_seqlen_q < 1:
        max_seqlen_q = 1
    if len(kv_sum_vals) == 2:
        visible_pairs, total_kv = kv_sum_vals
    else:
        if max_seqlen_q > 1:
            raise ValueError("MHA decode causal pair summary unavailable for max_seqlen_q > 1")
        visible_pairs = total_kv = kv_sum_vals[0]
    if len(q.shape) != 3 or len(k_cache.shape) < 3 or len(v_cache.shape) < 3:
        raise ValueError("MHA decode expects 3D q and >=3D KV cache tensors")
    _, hq, lk = q.shape
    hkv, lv = k_cache.shape[-2], v_cache.shape[-1]
    if k_cache.shape[-1] != lk or v_cache.shape[-2] != hkv:
        raise ValueError("MHA decode KV head/dim geometry mismatch")
    flops = 2 * visible_pairs * hq * (lk + lv)
    k_elem = k_cache.logical_bytes // prod(k_cache.shape)
    v_elem = v_cache.logical_bytes // prod(v_cache.shape)
    # When block-draft expands query_width rows per request into cache_seqlens,
    # each request's rows share the same KV window under logical_io_once.
    kv_read_rows = total_kv
    cache_seqlens = op.inputs.get("cache_seqlens")
    lbatch = op.scalar_args.get("logical_batch")
    qwidth = op.scalar_args.get("query_width")
    if (
        max_seqlen_q == 1
        and cache_seqlens is not None
        and len(cache_seqlens.shape) == 1
        and type(lbatch) is int
        and type(qwidth) is int
        and lbatch > 0
        and qwidth > 1
        and cache_seqlens.shape[0] == lbatch * qwidth
    ):
        kv_read_rows = total_kv // qwidth
    reads = (
        q.logical_bytes
        + kv_read_rows * hkv * (lk * k_elem + lv * v_elem)
        + _read_bytes(op, "page_table", "cache_seqlens", "sinks")
    )
    writes = out.logical_bytes + (
        op.outputs["return[1]"].logical_bytes if "return[1]" in op.outputs else 0
    )
    return _logical_cost(
        hbm_policy,
        flops,
        reads,
        writes,
        rule="mha_decode_with_kvcache.v1",
        assumptions=(
            "useful GQA QK^T and PV matmuls over attended window+sink KV tokens per request",
            "softmax, scaling, split-KV reduction and sink logits excluded from useful FLOPs",
            "attended KV cache rows read once per request under logical_io_once",
        ),
        compute_type=_matmul_compute_type(op, q, k_cache),
    )


def _qkv_split(op: OpRecord, *, hbm_policy: str) -> OpCost:
    if op.scalar_args.get("fuse_l2norm") is True:
        raise ValueError("Fused L2Norm QKV split is not modeled")
    mixed = op.inputs.get("mixed_qkv")
    if mixed is None or not op.outputs or len(mixed.shape) < 1:
        raise ValueError("QKV split input/output metadata unavailable")
    total_rows = mixed.shape[0]
    if "valid_tokens" in op.inputs:
        vt_vals = op.tensor_values.get("valid_tokens")
        if (
            vt_vals is None
            or len(vt_vals) != 1
            or type(vt_vals[0]) is not int
            or vt_vals[0] < 0
        ):
            raise ValueError("QKV split valid_tokens snapshot unavailable")
        live_rows = min(vt_vals[0], total_rows)
        mixed_read_bytes = (
            0 if total_rows == 0 else (mixed.logical_bytes // total_rows) * live_rows
        )
    else:
        mixed_read_bytes = mixed.logical_bytes
    reads = mixed_read_bytes + _read_bytes(op, "replay[1]", "replay[2]", "valid_tokens")
    writes = sum(t.logical_bytes for t in op.outputs.values()) + _read_bytes(
        op, "replay[0]"
    )
    return _logical_cost(
        hbm_policy,
        0,
        reads,
        writes,
        rule="qkv_split.v1",
        assumptions=(
            "pure QKV split/pack copy; zero model FLOPs",
            "live mixed_qkv rows read once and full split output buffers written once",
        ),
    )


def _rmsnorm(op: OpRecord, *, hbm_policy: str, parallel: bool) -> OpCost:
    tensors = (
        [
            _tensors(
                op,
                "RMSNorm tensor",
                f"input{i}",
                f"weight{i}",
                f"output{i}",
                outputs=(),
            )
            for i in (1, 2)
        ]
        if parallel
        else [_tensors(op, "RMSNorm tensor", "input", "weight")]
    )
    first = tensors[0][0]
    elements = reads = writes = 0
    for x, weight, out in tensors:
        if (
            len(x.shape) not in ((2,) if parallel else (2, 3))
            or not all(d > 0 for d in x.shape)
            or weight.shape != (x.shape[-1],)
            or out.shape != x.shape
            or x.shape[:-1] != first.shape[:-1]
        ):
            raise ValueError(
                "RMSNorm requires matching rows, output and last-dimension weight"
            )
        if not _native_group(first, x, weight, out):
            raise ValueError("RMSNorm requires colocated matching FP16/BF16 tensors")
        elements += prod(x.shape)
        reads += x.logical_bytes + weight.logical_bytes
        writes += out.logical_bytes
    return _logical_cost(
        hbm_policy,
        4 * elements,
        reads,
        writes,
        rule="rmsnorm_fused_parallel.v1" if parallel else "rmsnorm.v1",
        assumptions=(
            "4*N nominal RMSNorm FLOPs: square, sum, normalize and weight multiply",
            "per-row scalars, rsqrt, dtype conversions and reduction padding excluded",
            "FP32 arithmetic selects the FP32 SIMT reference peak, not the storage dtype peak",
            "one input/weight read and output write; in-place output is not an extra input",
            "logical IO estimate excludes physical reloads and cache effects",
        ),
        compute_type=_fp32_simt(op, first),
    )


def _history_bytes(state: TensorDescription, channels: int, width: int) -> int:
    return channels * (width - 1) * (state.logical_bytes // prod(state.shape))


def _causal_conv1d_prefill(op: OpRecord, *, hbm_policy: str) -> OpCost:
    x, weight, boundaries, out = _tensors(
        op, "causal convolution tensor", "x", "weight", "query_start_loc"
    )
    if len(x.shape) != 2 or len(weight.shape) != 2:
        raise ValueError("Causal convolution requires x[C,T] and weight[C,W]")
    channels, tokens = x.shape
    w_ch, width = weight.shape
    if channels != w_ch or width < 1 or out.shape != x.shape:
        raise ValueError("Causal convolution input, weight and output shapes differ")
    if len(boundaries.shape) != 1 or boundaries.shape[0] < 1:
        raise ValueError("Causal convolution requires sequence boundaries")
    state_bytes, state = 0, op.inputs.get("conv_states")
    if state is not None:
        if (
            len(state.shape) != 3
            or state.shape[1] != channels
            or state.shape[2] < width - 1
            or not prod(state.shape)
        ):
            raise ValueError("Causal convolution state shape does not match")
        state_bytes = (boundaries.shape[0] - 1) * _history_bytes(state, channels, width)
    ct = (
        _fp32_simt(op, x)
        if weight.device == x.device
        and x.dtype in _FLOAT_DTYPES
        and weight.dtype in _FLOAT_DTYPES
        else None
    )
    return _logical_cost(
        hbm_policy,
        2 * tokens * channels * width,
        _read_bytes(op, "x", "weight", "bias") + state_bytes,
        out.logical_bytes + state_bytes,
        rule="causal_conv1d_prefill.v1",
        assumptions=(
            "nominal depthwise convolution FLOPs; bias and SiLU excluded",
            "packed channels include all Q/K/V projections",
            "one input/weight read, output write and history read/write per sequence",
            "history estimate assumes initialized nonempty sequences; device masks unknown",
            "cache reuse, tile reloads and indexing metadata excluded from HBM estimate",
            "FP32 accumulation normalized to the FP32 SIMT FMA reference peak",
            "FP16/BF16 products may round before accumulation; MFU is not instruction-pipeline utilization",
        ),
        compute_type=ct,
    )


def _gated_delta_prefill(op: OpRecord, *, hbm_policy: str) -> OpCost:
    q, k, v, state, out, final_state = _tensors(
        op, "gated-delta tensor", "q", "k", "v", "initial_state", outputs=_PAIR
    )
    if len(q.shape) != 3 or k.shape != q.shape or len(v.shape) != 3:
        raise ValueError("Gated-delta scan requires packed q/k/v[T,H,D]")
    tokens, heads, kdim = q.shape
    if v.shape[:2] != (tokens, heads) or out.shape != v.shape:
        raise ValueError("Gated-delta value/output shapes do not match")
    vdim = v.shape[2]
    if (
        len(state.shape) != 4
        or state.shape[1:] != (heads, vdim, kdim)
        or final_state.shape != state.shape
    ):
        raise ValueError("Gated-delta scan requires value-major state[N,H,V,K]")
    return _logical_cost(
        hbm_policy,
        tokens * heads * (7 * kdim * vdim + vdim),
        _read_bytes(
            op, "q", "k", "v", "g", "beta_logits", "A_log", "dt_bias", "initial_state"
        ),
        out.logical_bytes + final_state.logical_bytes,
        rule="gated_delta_prefill.v1",
        assumptions=(
            "equivalent recurrence FLOPs; chunk factorization and recomputation excluded",
            "per token/head: K*V decay, 2*K*V prediction, V subtraction, 2*K*V update, 2*K*V readout",
            "normalization, nonlinear gates and featurewise beta scaling excluded",
            "one boundary input read and output write; intermediate chunk buffers excluded",
            "mixed-precision implementation; storage dtype does not select one compute peak",
        ),
    )


def _conv_components(op: OpRecord, flops: int) -> tuple[ComputeComponent, ...]:
    proven = (
        op.scalar_args.get("compiled_contract_id") == "causal_conv1d_update.triton.v1"
        and op.scalar_args.get("compiled_target") in {"90", "90a"}
        and op.scalar_args.get("compiled_bf16_mul_fp32_add") is True
        and bool(op.scalar_args.get("compiled_kernel_hash"))
        and all(
            op.inputs[n].dtype == "torch.bfloat16"
            for n in ("x", "weight", "conv_state")
        )
        and not op.autocast_enabled
    )
    return tuple(
        ComputeComponent(
            flops // 2,
            key if proven else None,
            "causal_conv1d_update.triton.v1" if proven else None,
            (
                None
                if proven
                else "Conv actual launch-returned SM90 BF16-mul/FP32-add artifact proof unavailable"
            ),
        )
        for key in ("bf16_simt", "fp32_simt")
    )


@dataclass(frozen=True)
class CausalConv1dUpdateCost:
    hbm_policy: str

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
                raise ValueError("Only ordinary live decode convolution is modeled")
            batch, channels = x.shape
            width = weight.shape[1]
            if (
                weight.shape[0] != channels
                or state.shape[-2] != channels
                or state.shape[-1] < width - 1
            ):
                raise ValueError("Convolution history geometry mismatch")
            if "conv_state_indices" in op.inputs:
                idx = op.tensor_values.get("conv_state_indices")
                if idx is None or len(idx) != batch or any(i < 0 for i in idx):
                    raise ValueError(
                        "Actual nonpadded convolution row indices unavailable"
                    )
            history = batch * _history_bytes(state, channels, width)
            flops = 2 * batch * channels * width
            return _logical_cost(
                self.hbm_policy,
                flops,
                history
                + _read_bytes(
                    op, "x", "weight", "bias", "cache_seqlens", "conv_state_indices"
                ),
                op.outputs["return"].logical_bytes + history,
                rule=(
                    "causal_conv1d_update.v3"
                    if op.cost_rule == "causal_conv1d_update.v3"
                    else "causal_conv1d_update.v2"
                ),
                assumptions=(
                    "nominal useful depthwise convolution products; SiLU and indexing excluded",
                    "ordinary one-token decode: W-1 initialized history elements per live channel read/write once, not the allocated pool",
                    "logical IO policy, not physical HBM traffic; mixed operand-product/accumulation instruction precision remains unproven",
                ),
                compute_type=None,
                compute_components=_conv_components(op, flops),
            )
        except (KeyError, TypeError, IndexError, ZeroDivisionError) as error:
            raise ValueError(
                f"Convolution profile metadata unavailable: {error}"
            ) from error

    def _output_bank_cost(self, op: OpRecord) -> OpCost:
        if (op.op_name, op.implementation) != (
            "conv.causal_conv1d_update",
            "triton_causal_conv1d_update",
        ):
            raise ValueError("Output-bank convolution requires the Triton update leaf")
        if not op.inputs.keys().isdisjoint(
            (
                "parent_indices",
                "intermediate_conv_window",
                "num_accepted_tokens",
                "cache_seqlens",
            )
        ):
            raise ValueError(
                "Only ordinary one-token output-bank convolution is modeled"
            )
        if (
            type(op.scalar_args.get("pad_slot_id")) is not int
            or op.scalar_args["pad_slot_id"] != -1
        ):
            raise ValueError("Output-bank convolution requires recorded pad_slot_id=-1")
        x, weight, state, sources, destinations, out = _tensors(
            op,
            "output-bank convolution tensor",
            "x",
            "weight",
            "conv_state",
            "conv_state_indices",
            "output_state_indices",
        )
        if len(x.shape) != 2 or len(weight.shape) != 2 or len(state.shape) != 3:
            raise ValueError(
                "Output-bank convolution requires x[B,D], weight[D,K], state[P,D,S]"
            )
        batch, channels = x.shape
        pages, s_ch, s_len = state.shape
        w_ch, width = weight.shape
        if (
            min(batch, channels, pages) < 1
            or width not in {2, 3, 4}
            or not (w_ch == channels == s_ch)
            or s_len < width - 1
            or (out.shape, out.dtype, out.stride) != (x.shape, x.dtype, x.stride)
        ):
            raise ValueError(
                "Output-bank convolution geometry or return metadata mismatch"
            )
        if any(
            t.dtype not in _FLOAT_DTYPES or t.device != x.device
            for t in (x, weight, state, out)
        ):
            raise ValueError(
                "Output-bank convolution requires colocated floating tensors"
            )
        bias = op.inputs.get("bias")
        if bias is not None and (
            bias.shape != (channels,)
            or bias.dtype not in _FLOAT_DTYPES
            or bias.device != x.device
        ):
            raise ValueError("Output-bank convolution bias metadata mismatch")

        def indices(name, tensor, shape):
            vals = op.tensor_values.get(name)
            if (
                tensor.shape != shape
                or tensor.dtype not in _INDEX_DTYPES
                or tensor.device != x.device
                or vals is None
                or len(vals) != batch
                or any(type(v) is not int for v in vals)
            ):
                raise ValueError(
                    f"Actual output-bank convolution {name} snapshot unavailable or invalid"
                )
            return vals

        src_rows = indices("conv_state_indices", sources, (batch,))
        dst_rows = indices("output_state_indices", destinations, (batch, 1))
        if any(r != -1 and not 0 <= r < pages for r in src_rows):
            raise ValueError(
                "Output-bank convolution source is neither pad_slot_id nor a valid page"
            )
        live_rows = [(s, d) for s, d in zip(src_rows, dst_rows, strict=True) if s != -1]
        if any(d >= pages for _, d in live_rows):
            raise ValueError(
                "Output-bank convolution destination exceeds the state pool"
            )
        src_counts: dict[int, int] = {}
        for s, _ in live_rows:
            src_counts[s] = src_counts.get(s, 0) + 1
        written = set()
        for s, d in live_rows:
            if d < 0:
                continue
            if d in written or (d in src_counts and (d != s or src_counts[d] > 1)):
                raise ValueError(
                    "Output-bank convolution has colliding writes or cross-row history dependencies"
                )
            written.add(d)
        hist_row = _history_bytes(state, channels, width)
        live = len(live_rows)
        reads = sources.logical_bytes + (
            (
                x.logical_bytes // batch * live
                + weight.logical_bytes
                + live * hist_row
                + (bias.logical_bytes if bias is not None else 0)
                + destinations.logical_bytes // batch * live
            )
            if live
            else 0
        )
        writes = out.logical_bytes // batch * live + len(written) * hist_row
        flops = 2 * live * channels * width
        return _logical_cost(
            self.hbm_policy,
            flops,
            reads,
            writes,
            rule="causal_conv1d_update.v3",
            assumptions=(
                "nominal useful depthwise convolution products; bias, SiLU and indexing arithmetic excluded",
                "one-token non-tree output-bank decode; pad_slot_id=-1 reads only its source index and leaves output/history unchanged; negative live destinations suppress history writes",
                "one logical input, weight, bias, index and source-history read; activation and nonnegative destination history written once",
                "aliased x still has a logical read and write; state-pool capacity and stride gaps excluded",
                "logical IO policy, not physical HBM traffic; operand-product/accumulation instruction precision remains unproven",
            ),
            compute_components=_conv_components(op, flops),
        )


def _simt_component(flops, contract, proven, missing_reason):
    return (
        ComputeComponent(
            flops,
            "fp32_simt" if proven else None,
            contract,
            None if proven else missing_reason,
        ),
    )


def _small_op(op: OpRecord, *, hbm_policy: str) -> OpCost:
    """Exact small source boundaries; comparisons/indices have zero model FLOPs."""
    try:
        rule, a = op.cost_rule, op.scalar_args
        f, components = 0, None
        assumptions = (
            "logical boundary tensor regions once; not measured HBM traffic",
        )
        if rule == "silu_mul.v1":
            x, y = op.inputs["x"], op.outputs["return"]
            if (
                len(x.shape) != 2
                or x.shape[-1] % 2
                or x.dtype != "torch.bfloat16"
                or y.shape != (x.shape[0], x.shape[1] // 2)
                or y.dtype != x.dtype
                or a.get("limit") is not None
                or op.autocast_enabled
                or not x.device.startswith("cuda:")
                or y.device != x.device
                or any(al != "return=out" for al in a.get("output_aliases", ()))
            ):
                raise ValueError(
                    "Only unclamped CUDA BF16 SwiGLU with a separate output is modeled"
                )
            f, reads, writes = 2 * prod(y.shape), x.logical_bytes, y.logical_bytes
            contract = a.get("activation_engine_contract")
            components = _simt_component(
                f,
                contract,
                contract == "flashinfer.silu.float.b2.v1",
                "SwiGLU exact installed source and loaded activation artifact proof unavailable",
            )
            assumptions += (
                "two useful gate/up products; sigmoid SFU/division implementation excluded; local J from actual x",
            )
        elif rule == "vocab_shard_embedding.v1":
            weight, ids, y = _tensors(op, "embedding tensor", "weight", "indices")
            values = op.tensor_values.get("indices")
            unique_summary = op.tensor_values.get("unique_local_rows")
            (begin, end), (ab, ae), pad = (
                a["org_range"],
                a["added_range"],
                a["num_org_padding"],
            )
            if (
                len(weight.shape) != 2
                or len(ids.shape) != 1
                or y.shape != (*ids.shape, weight.shape[1])
                or weight.dtype != y.dtype
                or not weight.device.startswith("cuda:")
                or not _same_device(weight, ids, y)
                or weight.stride[-1] != 1
                or min(begin, ab, pad) < 0
                or end < begin
                or ae < ab
            ):
                raise ValueError("Actual vocabulary shard indices/layout unavailable")
            if values is not None and len(values) == prod(ids.shape):
                offset = ab - (end - begin) - pad
                rows = {
                    v - begin if begin <= v < end else v - offset
                    for v in values
                    if begin <= v < end or ab <= v < ae
                }
                if any(not 0 <= r < weight.shape[0] for r in rows):
                    raise ValueError("Vocabulary row outside recorded table")
                unique_count = len(rows)
            elif (
                unique_summary is not None
                and len(unique_summary) == 1
                and type(unique_summary[0]) is int
                and 0 <= unique_summary[0] <= weight.shape[0]
            ):
                unique_count = unique_summary[0]
            else:
                raise ValueError("Actual vocabulary shard indices/layout unavailable")
            reads = ids.logical_bytes + unique_count * weight.shape[1] * (
                weight.logical_bytes // prod(weight.shape)
            )
            writes = y.logical_bytes
            assumptions += (
                "actual unique local table-row working set; invalid/nonlocal rows write zero; allocated table capacity excluded",
            )
        elif rule == "distributed_argmax.v1":
            logits, y, ids = _tensors(op, "argmax tensor", "logits", outputs=_PAIR)
            if (
                not (y.shape == ids.shape == (logits.shape[0],))
                or ids.dtype != "torch.int64"
                or a["state.world_size"] < 1
            ):
                raise ValueError("Distributed argmax output/rank metadata mismatch")
            reads, writes = logits.logical_bytes, y.logical_bytes + ids.logical_bytes
            assumptions += (
                "comparisons/integer IDs are zero model floating arithmetic; NVLS peer/synchronization IO not inferred from buffer capacity",
            )
            if a["state.world_size"] > 1:
                assumptions += (
                    "logical_io_once counts only boundary logits and returned values/IDs; NVLS protocol, synchronization workspace and reload physical traffic excluded",
                    "comm_unavailable_reason: distributed argmax NVLS traffic unmodeled; no AllReduce payload inferred",
                )
        elif rule in {"integer_mask_ids.v1", "integer_special_mask.v1"}:
            ids, safe_ids = op.inputs["input_ids"], rule == "integer_mask_ids.v1"
            if safe_ids:
                mask, safe = op.outputs["return[0]"], op.outputs["return[1]"]
                valid = safe.shape == ids.shape and safe.dtype == ids.dtype
                reads, writes = ids.logical_bytes, sum(
                    t.logical_bytes for t in op.outputs.values()
                )
            else:
                special, mask = op.inputs["special_token_ids"], op.outputs["return"]
                valid = len(special.shape) == 1 and special.dtype == "torch.int32"
                reads, writes = (
                    ids.logical_bytes + special.logical_bytes,
                    mask.logical_bytes,
                )
            if (
                len(ids.shape) != 1
                or ids.dtype not in _INDEX_DTYPES
                or mask.shape != ids.shape
                or mask.dtype != "torch.bool"
                or not valid
                or a["vocab_size"] < 1
            ):
                raise ValueError(
                    f"{'Safe-ID' if safe_ids else 'Special-ID mask'} source tensor geometry/dtype mismatch"
                )
        elif rule == "mask_word.v1":
            word, invalid = op.inputs["word"], op.inputs["invalid"]
            if (
                len(word.shape) != 2
                or invalid.shape != (word.shape[0],)
                or invalid.dtype != "torch.bool"
                or word.device != invalid.device
            ):
                raise ValueError("Word-mask source tensor geometry/dtype mismatch")
            if "return=word" not in a.get("output_aliases", ()):
                raise ValueError("Mask-word source must return its in-place input")
            reads, writes = (
                word.logical_bytes + invalid.logical_bytes,
                word.logical_bytes,
            )
        elif rule == "sampling_broadcast.v1":
            tensor, ranks = op.inputs["tensor"], a["ranks"]
            if len(set(ranks)) != len(ranks) or a["src"] not in ranks:
                raise ValueError("Sampling broadcast source/group mismatch")
            return OpCost(
                0,
                None,
                tensor.logical_bytes,
                tensor.logical_bytes,
                None,
                rule,
                (
                    "sampling support outside Model; Broadcast normalized payload uses its own NCCL-tests factor1, never AllReduce factor",
                    "backend transport/placement unproven; no communication capacity normalization",
                ),
                communication=CollectiveTraffic(
                    "broadcast",
                    tensor.logical_bytes,
                    len(ranks),
                    "ranks=" + ",".join(map(str, ranks)),
                ),
            )
        elif rule == "sampling_support.v1":
            if op.op_name == "sampling.verify_chain_greedy":
                reads = sum(
                    op.inputs[n].logical_bytes for n in ("candidates", "target_predict")
                )
                writes = sum(
                    op.inputs[n].logical_bytes
                    for n in ("predicts", "accept_index", "accept_token_num")
                )
            elif op.op_name == "sampling.increment_accept_lengths":
                reads = writes = op.inputs["accept_length"].logical_bytes
            elif op.op_name == "sampling.apply_stop_conditions":
                return OpCost(
                    0,
                    None,
                    op.inputs["req_pool_indices"].logical_bytes,
                    0,
                    None,
                    rule,
                    (
                        "named active sampling support outside Model; no model floating arithmetic",
                        "slot-indexed stop-state IO unavailable; recorded bytes only a known index subtotal, never pool capacity",
                    ),
                )
            else:
                raise ValueError("Unsupported named sampling support source")
            assumptions += (
                "named active sampling support outside Model; integer verification/update contributes zero model FLOPs",
            )
        else:
            raise ValueError("Unknown small-op contract")
        return _logical_cost(
            hbm_policy,
            f,
            reads,
            writes,
            rule=rule,
            assumptions=assumptions,
            compute_components=components,
        )
    except (KeyError, TypeError, IndexError, ZeroDivisionError) as error:
        raise ValueError(f"Small-op metadata unavailable: {error}") from error


def _check_hbm_policy(hbm_policy: str) -> None:
    if hbm_policy not in {"unavailable", "logical_io_once"}:
        raise ValueError(f"Unsupported HBM policy: {hbm_policy}")


def default_cost_registry(*, hbm_policy: str) -> CostRegistry:
    registry = CostRegistry()
    register_compute_costs(registry, hbm_policy=hbm_policy)
    register_collective_costs(registry, hbm_policy=hbm_policy)
    return registry


def register_compute_costs(registry: CostRegistry, *, hbm_policy: str) -> None:
    _check_hbm_policy(hbm_policy)
    small = partial(_small_op, hbm_policy=hbm_policy)
    for name in (
        "silu_mul",
        "vocab_shard_embedding",
        "distributed_argmax",
        "integer_mask_ids",
        "integer_special_mask",
        "mask_word",
        "sampling_support",
        "sampling_broadcast",
    ):
        registry.register(f"{name}.v1", small)
    for name, rule in (
        ("mla_decode.v2", mla_decode_cost),
        ("mla_project_value.v2", mla_projection_cost),
        ("grouped_experts.v2", grouped_expert_cost),
        ("torch_mm.v1", partial(_dense_projection, ndim=2)),
        ("torch_bmm.v1", partial(_dense_projection, ndim=3)),
        ("fp8_block_mm.v1", _block_scaled_matmul),
        ("fp8_block_mm.v2", _block_scaled_matmul_v2),
        ("fp8_scaled_mm.v1", _fp8_scaled_matmul),
        ("nvfp4_mm.v1", _nvfp4_matmul),
        ("dense_mv.v1", _dense_mv),
        (
            "dense_router.v1",
            partial(
                _dense_projection,
                ndim=2,
                lhs_name="hidden_states",
                rhs_name="weight",
                allow_mixed_float=True,
                rule="dense_router.v1",
            ),
        ),
        ("grouped_bf16_projection.v1", _grouped_bf16_projection),
        ("fp8_token_group_128.v1", _fp8_token_group_quant),
        ("mla_nope_prologue.v1", _mla_nope_prologue),
        ("mla_cache_scatter.v1", partial(_mla_cache_copy, scatter=True)),
        ("mla_cache_gather.v1", partial(_mla_cache_copy, scatter=False)),
        ("flashmla_decode.v1", _flash_mla),
        ("attention_varlen.v1", _varlen_attention),
        ("attention_merge_state.v1", _attention_state_merge),
        ("dsa_prefill.v1", _dsa_prefill),
        ("dsa_decode.v1", _dsa_decode),
        ("mha_decode_with_kvcache.v1", _mha_decode_with_kvcache),
        ("qkv_split.v1", _qkv_split),
        ("rmsnorm.v1", partial(_rmsnorm, parallel=False)),
        ("rmsnorm_fused_parallel.v1", partial(_rmsnorm, parallel=True)),
        ("fused_add_rmsnorm.v1", _fused_add_rmsnorm),
        ("causal_conv1d_prefill.v1", _causal_conv1d_prefill),
        ("gated_delta_prefill.v1", _gated_delta_prefill),
    ):
        registry.register(name, partial(rule, hbm_policy=hbm_policy))
    conv = CausalConv1dUpdateCost(hbm_policy)
    registry.register("causal_conv1d_update.v2", conv)
    registry.register("causal_conv1d_update.v3", conv)


@dataclass(frozen=True)
class CollectiveTraffic:
    collective: str
    total_bytes: int
    world_size: int
    group: str

    def __post_init__(self) -> None:
        if self.collective not in {
            "all_reduce_sum",
            "reduce_scatter_sum",
            "all_gather",
            "broadcast",
        }:
            raise ValueError(f"Unsupported collective: {self.collective}")
        if type(self.world_size) is not int or self.world_size < 1:
            raise ValueError("world_size must be a positive integer")
        if type(self.total_bytes) is not int or self.total_bytes < 0:
            raise ValueError("total_bytes must be a nonnegative integer byte count")
        if not self.group.strip():
            raise ValueError("Communication group identity is required")

    @property
    def bus_bytes(self) -> float:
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
            raise ValueError("tensor_source must be input or output")

    def __call__(self, op: OpRecord) -> OpCost:
        tensors = op.inputs if self.tensor_source == "input" else op.outputs
        if self.tensor not in tensors:
            raise ValueError(f"Missing collective full-array tensor: {self.tensor}")
        tensor = tensors[self.tensor]
        if (
            self.collective not in {"all_reduce_sum", "broadcast"}
            and prod(tensor.shape) % self.world_size
        ):
            raise ValueError("Full collective array must split evenly across ranks")
        return self._from_bytes(tensor.logical_bytes, "unavailable")

    def _from_bytes(self, total_bytes: int, hbm_policy: str) -> OpCost:
        shard = total_bytes // self.world_size
        assumptions = (
            "total bytes already include dtype element size",
            "NCCL-tests per-rank normalized bus bytes, not physical link traffic",
            "equal partitions for ReduceScatter and AllGather",
            "reduction arithmetic excluded from model useful FLOPs",
            "collective work must join the timed stream before scope exit",
        ) + (
            (
                "HBM estimate counts one input read and output write; protocol buffers and reloads excluded",
            )
            if hbm_policy == "logical_io_once"
            else ()
        )
        return _logical_cost(
            hbm_policy,
            0,
            shard if self.collective == "all_gather" else total_bytes,
            shard if self.collective == "reduce_scatter_sum" else total_bytes,
            rule="nccl_collective.v1",
            assumptions=assumptions,
            communication=CollectiveTraffic(
                self.collective, total_bytes, self.world_size, self.group
            ),
        )


def _collective_group(op: OpRecord) -> tuple[tuple[int, ...], str]:
    ranks = op.scalar_args.get("ranks")
    if (
        not isinstance(ranks, tuple)
        or not ranks
        or any(type(r) is not int for r in ranks)
    ):
        raise ValueError("AllReduce requires the participating group ranks")
    if len(set(ranks)) != len(ranks):
        raise ValueError("AllReduce group ranks must be unique")
    return ranks, f"nccl:{op.scalar_args.get('group_name')!r}:{ranks}"


def _nccl_all_reduce(op: OpRecord, *, hbm_policy: str) -> OpCost:
    ranks, group = _collective_group(op)
    if op.scalar_args.get("is_sum") is not True:
        raise ValueError("AllReduce cost currently models SUM only")
    tensors = [
        t
        for n, t in op.inputs.items()
        if n in {"tensor", "first", "second"} or n.startswith("tensor[")
    ]
    if not tensors:
        raise ValueError("Missing AllReduce input tensor")
    total = sum(t.logical_bytes for t in tensors) if len(ranks) > 1 else 0
    return CollectiveCost(
        "all_reduce_sum", "tensor", "input", len(ranks), group
    )._from_bytes(total, hbm_policy)


@dataclass(frozen=True)
class AllReduceRMSNormCost:
    hbm_policy: str

    def __call__(self, op: OpRecord) -> OpCost:
        ranks, group = _collective_group(op)
        fused = op.scalar_args.get("fused")
        if type(fused) is not bool:
            raise ValueError("AllReduce RMSNorm requires the actual fusion decision")
        if op.scalar_args.get("block_quant_fp8", False):
            raise ValueError("Quantized AllReduce RMSNorm cost is not modeled")
        if op.scalar_args.get("residual_reduce_scattered", False):
            raise ValueError("Reduce-scattered residual RMSNorm cost is not modeled")
        x, res, weight, out, res_out = _tensors(
            op,
            "AllReduce RMSNorm tensor",
            "input_tensor",
            "residual",
            "weight",
            outputs=_PAIR,
        )
        if (
            len(x.shape) != 2
            or min(x.shape) < 1
            or any(t.shape != x.shape for t in (res, out, res_out))
            or weight.shape != (x.shape[1],)
            or any(
                t.dtype != x.dtype or t.device != x.device
                for t in (res, weight, out, res_out)
            )
        ):
            raise ValueError(
                "AllReduce RMSNorm requires matching [T,H] tensors and weight[H]"
            )
        reads = x.logical_bytes + res.logical_bytes + weight.logical_bytes
        writes = out.logical_bytes + res_out.logical_bytes
        if op.scalar_args.get("has_partial_norm_out", False):
            part, rank = op.outputs.get("return[3]"), op.scalar_args.get("rank")
            if type(rank) is not int or not 0 <= rank < len(ranks):
                raise ValueError("Partial RMSNorm output requires the group-local rank")
            rows = x.shape[0] // len(ranks) + int(rank < x.shape[0] % len(ranks))
            if (
                part is None
                or part.shape != (rows, x.shape[1])
                or part.dtype != x.dtype
                or part.device != x.device
            ):
                raise ValueError("Partial RMSNorm output shape or dtype does not match")
            if fused:
                writes = res_out.logical_bytes + part.logical_bytes
        assumptions = (
            "full RMSNorm epilogue on every rank for both one-shot and two-shot",
            "5*T*H useful FLOPs: residual add plus RMSNorm; per-row scalars and rsqrt excluded",
            "collective reduction arithmetic excluded from model useful FLOPs",
            "normalized AllReduce bus bytes use the original input dtype and full tensor size",
            "bandwidth and MFU divide by the whole scope window, not a communication-only time",
            "logical IO counts boundary tensors once; protocol buffers, cache reuse and reloads excluded",
            "FP32 RMSNorm arithmetic uses the FP32 SIMT reference peak; residual rounding may differ",
        ) + (
            ()
            if fused
            else (
                "unfused NCCL and PyTorch epilogue; intermediate HBM traffic is not modeled",
            )
        )
        return _logical_cost(
            self.hbm_policy if fused else "unavailable",
            5 * prod(x.shape),
            reads,
            writes,
            rule=(
                "all_reduce_residual_rmsnorm.v1"
                if fused
                else "all_reduce_residual_rmsnorm_unfused.v1"
            ),
            assumptions=assumptions,
            compute_type=_fp32_simt(op, x) if x.dtype in _FLOAT_DTYPES else None,
            communication=CollectiveTraffic(
                "all_reduce_sum", x.logical_bytes, len(ranks), group
            ),
        )


def _nccl_all_gather(op: OpRecord, *, hbm_policy: str) -> OpCost:
    ranks, group = _collective_group(op)
    x, out = _tensors(op, "AllGather tensor", "tensor")
    total = out.logical_bytes if len(ranks) > 1 else 0
    return _logical_cost(
        hbm_policy,
        0,
        x.logical_bytes,
        out.logical_bytes,
        rule="nccl_all_gather.v1",
        assumptions=(
            "NCCL-tests per-rank normalized bus bytes for AllGather",
            "logical boundary input shard read once and gathered output written once",
        ),
        communication=CollectiveTraffic("all_gather", total, len(ranks), group),
    )


def _rsag_collective(op: OpRecord, *, hbm_policy: str, mode: str) -> OpCost:
    x, out = _tensors(op, "RSAG collective tensor", "hidden_states")
    ws = op.scalar_args.get("state.world_size")
    if type(ws) is not int or ws < 1:
        raise ValueError("RSAG collective requires positive state.world_size")
    if mode == "reduce_scatter_sum":
        total = x.logical_bytes if ws > 1 else 0
        reads, writes = x.logical_bytes, out.logical_bytes
        rule = "rsag_reduce_scatter.v1"
    else:
        total = out.logical_bytes if ws > 1 else 0
        reads = x.logical_bytes + _read_bytes(op, "addends[0]", "addends[1]")
        writes = out.logical_bytes
        rule = "rsag_all_gather.v1"
    return _logical_cost(
        hbm_policy,
        0,
        reads,
        writes,
        rule=rule,
        assumptions=(
            "Triton multimem RSAG collective normalized bus bytes",
            "logical boundary input read once and output written once; staging buffer copies excluded",
        ),
        communication=CollectiveTraffic(
            mode, total, ws, op.scalar_args.get("comm_group") or f"rsag:ws={ws}"
        ),
    )


def register_collective_costs(registry: CostRegistry, *, hbm_policy: str) -> None:
    _check_hbm_policy(hbm_policy)
    registry.register(
        "nccl_all_reduce_sum.v1", partial(_nccl_all_reduce, hbm_policy=hbm_policy)
    )
    registry.register(
        "nccl_all_gather.v1", partial(_nccl_all_gather, hbm_policy=hbm_policy)
    )
    registry.register(
        "rsag_reduce_scatter.v1",
        partial(_rsag_collective, hbm_policy=hbm_policy, mode="reduce_scatter_sum"),
    )
    registry.register(
        "rsag_all_gather.v1",
        partial(_rsag_collective, hbm_policy=hbm_policy, mode="all_gather"),
    )
    registry.register(
        "all_reduce_residual_rmsnorm.v1", AllReduceRMSNormCost(hbm_policy)
    )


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
            raise ValueError(
                "AttentionMatmulCost requires [batch, heads, sequence, dim] tensors"
            )
        b, qh, ql, qkd = q.shape
        kb, kvh, kl, kd = k.shape
        vb, vh, vl, vd = v.shape
        if not (
            b == kb == vb
            and qkd == kd
            and kvh == vh
            and kvh > 0
            and qh % kvh == 0
            and kl == vl
            and out.shape == (b, qh, ql, vd)
        ):
            raise ValueError("Attention tensor shapes do not match")
        if any(type(d) is not int or d < 1 for d in (*q.shape, kl, vd)):
            raise ValueError("Attention dimensions must be positive integers")
        return OpCost(
            useful_flops=b
            * self._matmul_flops(
                query_heads=qh,
                query_length=ql,
                kv_length=kl,
                qk_head_dim=qkd,
                value_head_dim=vd,
                mask=self.mask,
            ),
            executed_flops=None,
            logical_read_bytes=q.logical_bytes + k.logical_bytes + v.logical_bytes,
            logical_write_bytes=out.logical_bytes,
            estimated_hbm_bytes=None,
            rule="attention_matmuls.v1",
            assumptions=(
                f"useful QK^T and PV only; mask={self.mask}",
                "FMA counts as two; GQA uses query heads; QK and V dimensions are separate",
                "softmax, scale, projections, padding and recompute excluded",
                "logical tensor IO does not establish HBM traffic or executed FLOPs",
            ),
            compute_type=_matmul_compute_type(op, q, k, v),
        )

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
        tri = min(query_length, kv_length)
        if mask == "full":
            pairs = query_length * kv_length
        elif mask == "causal_upper_left":
            pairs = tri * (tri + 1) // 2 + (query_length - tri) * kv_length
        elif mask == "causal_lower_right":
            pairs = tri * (2 * kv_length - tri + 1) // 2
        else:
            raise ValueError(f"Unsupported attention mask: {mask}")
        return 2 * query_heads * pairs * (qk_head_dim + value_head_dim)


def _require_contract(op, metadata, inputs):
    missing = [n for n in metadata if n not in op.scalar_args] + [
        n for n in inputs if n not in op.inputs
    ]
    if missing:
        raise ValueError("Missing cost metadata: " + ", ".join(missing))
    return tuple(op.inputs[n] for n in inputs)


def _portable_mla_compute_type(op):
    a = op.scalar_args
    sel = _selected_engine_contract(op)
    if (
        op.inputs["q"].shape[1] != 1
        or sel != ("fp32_simt", "mla.triton_decode.fp32_simt.v1")
        or tuple(a.get("selected_kernel_names") or ())
        != ("triton_mla_decode_with_kvcache",)
        or tuple(a.get("selected_solutions") or ()) != ("triton",)
    ):
        return None
    return "fp32_simt"


def _projection(op, weight, out, tokens, heads, latent):
    if len(weight.shape) != 3 or weight.shape[:2] != (heads, latent):
        raise ValueError("MLA projected-value geometry mismatch")
    val = weight.shape[2]
    if out.shape != (tokens, heads * val):
        raise ValueError("MLA value projection boundary mismatch")
    gate = op.inputs.get("gate")
    if gate is not None and gate.shape != out.shape:
        raise ValueError("MLA projection gate geometry mismatch")
    return 2 * tokens * heads * latent * val, weight.logical_bytes + (
        gate.logical_bytes if gate is not None else 0
    )


def mla_project_value_cost_v2(op):
    attn, weight = _require_contract(op, (), ("attention", "weight"))
    if len(attn.shape) != 3 or len(weight.shape) != 3:
        raise ValueError("MLA value projection requires actual headwise geometry")
    out = op.outputs.get("return")
    if out is None:
        raise ValueError("MLA value projection output boundary unavailable")
    flops, reads = _projection(op, weight, out, *attn.shape)
    reads += attn.logical_bytes
    return OpCost(
        flops,
        None,
        reads,
        out.logical_bytes,
        reads + out.logical_bytes,
        "diagnostic_mla_project_value.v2",
        (
            "headwise useful value projection matmul; gate nonlinearities excluded",
            "boundary input/weight/gate read and returned output write once",
            "torch.bmm or unproven selected leaf has unknown engine; storage dtype is not instruction evidence",
        ),
        compute_type=_matmul_compute_type(op, attn, weight),
    )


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
            raise ValueError("Flattened MLA lengths must follow causal query order")
    else:
        raise ValueError("MLA query geometry disagrees with request mapping")
    if explicit_mapping and (
        tuple(i // per_req for i in range(shape[0])) != tuple(a["mla_row_request_ids"])
        or tuple(i % per_req for i in range(shape[0]))
        != tuple(a["mla_row_query_positions"])
    ):
        raise ValueError("MLA logical request/query mapping mismatch")
    if any(length < width for length in final_lengths):
        raise ValueError("MLA lengths must include the complete current query block")
    kv_rows = sum(final_lengths)
    return kv_rows, width * kv_rows - batch * width * (width - 1) // 2


def mla_decode_cost_v2(op):
    return _mla_decode_cost(op, explicit_mapping=True)


def _mla_decode_cost(op, *, explicit_mapping):
    a = op.scalar_args
    geom = ("logical_batch", "query_width", "attention_tp_size", "dcp_size")
    mapping = ()
    if explicit_mapping:
        geom = tuple("mla_" + k for k in geom)
        mapping = (
            "mla_cache_policy",
            "mla_layout",
            "mla_row_request_ids",
            "mla_row_query_positions",
        )
    q, cache, table, seq = _require_contract(
        op,
        geom
        + mapping
        + (
            "kv_lora_rank",
            "qk_rope_head_dim",
            "window_left",
            "noncausal_block_size",
            "return_lse",
        ),
        ("q", "kv_cache", "page_table", "cache_seqlens"),
    )
    batch, width, tp, dcp = (a[k] for k in geom)
    if not explicit_mapping and not _positive_ints(batch, width, tp, dcp):
        raise ValueError("Positive actual logical and parallel geometry required")
    lengths = op.tensor_values.get("cache_seqlens")
    if lengths is None:
        raise ValueError("Actual per-call MLA visible lengths unavailable")
    if (len(q.shape), len(cache.shape), len(table.shape)) != (4, 4, 2):
        raise ValueError("MLA actual tensor geometry unavailable")
    rows, axis, heads, dim = q.shape
    latent, rope_dim = a["kv_lora_rank"], a["qk_rope_head_dim"]
    if not _positive_ints(batch, width, latent, rows, axis, heads):
        raise ValueError("MLA positive static geometry required")
    if dcp != 1 or tp < 1 or a["window_left"] != -1 or a["noncausal_block_size"] != 1:
        raise ValueError("Only rank-local full causal DCP1 MLA is modeled")
    if explicit_mapping and a["mla_cache_policy"] != "logical_request_once.v2":
        raise ValueError("Explicit logical_request_once.v2 cache policy required")
    if (
        type(rope_dim) is not int
        or rope_dim < 0
        or cache.shape[2:] != (1, dim)
        or dim != latent + rope_dim
    ):
        raise ValueError("MLA latent/tail/cache dimensions disagree")
    if len(lengths) != rows or seq.shape != (rows,) or table.shape[0] != rows:
        raise ValueError("MLA actual metadata row count mismatch")
    page = cache.shape[1]
    if any(
        type(n) is not int or not axis <= n <= table.shape[1] * page for n in lengths
    ):
        raise ValueError("MLA visible lengths exceed the actual row/page geometry")
    kv_rows, attended = _mla_lengths(
        a, lengths, (rows, axis), batch, width, explicit_mapping
    )
    tokens = batch * width
    flops = 2 * heads * (dim + latent) * attended
    reads = (
        q.logical_bytes
        + _element_bytes(cache) * dim * kv_rows
        + seq.logical_bytes
        + _element_bytes(table) * sum((n + page - 1) // page for n in lengths)
    )
    proj, out = op.inputs.get("value_weight"), op.outputs.get(
        "return", op.outputs.get("return[0]")
    )
    if out is None:
        raise ValueError("MLA returned boundary output unavailable")
    if proj is not None:
        if a["return_lse"]:
            raise ValueError("MLA projected-value output boundary mismatch")
        ef, er = _projection(op, proj, out, tokens, heads, latent)
        flops, reads = flops + ef, reads + er
    elif out.shape != (rows, axis, heads, latent):
        raise ValueError("MLA latent output boundary mismatch")
    writes = out.logical_bytes
    if a["return_lse"]:
        lse = op.outputs.get("return[1]")
        if (
            lse is None
            or _element_bytes(lse) != 4
            or lse.logical_bytes != 4 * tokens * heads
        ):
            raise ValueError("MLA LSE output boundary unavailable")
        writes += lse.logical_bytes
    return OpCost(
        flops,
        None,
        reads,
        writes,
        reads + writes,
        "diagnostic_mla_decode.v2",
        (
            "full causal DCP1; rank-local heads; useful QK and latent AV products; softmax/exp excluded",
            "logical_request_once.v2: cache union per original request across heads and query rows; metadata per actual interface row",
            "KV prologue writes and absorbed query/value projections outside this boundary are not counted twice",
            "optional enclosed value projection uses boundary IO; internal latent intermediates excluded",
            "actual selected leaf contract only; storage dtype does not identify execution engine",
            "logical IO estimate, not physical HBM traffic",
        ),
        _portable_mla_compute_type(op) if proj is None else None,
    )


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
        raise ValueError("Expected unquantized or block-scaled FP8 weights")
    block = a["scale_block_shape"]
    if (
        not isinstance(block, (tuple, list))
        or len(block) != 2
        or not _positive_ints(*block)
    ):
        return 0, False
    n, k = block
    shapes = {
        "scale13": (experts, 2 * ((allocated + n - 1) // n), (hidden + k - 1) // k),
        "scale2": (experts, (hidden + n - 1) // n, (allocated + k - 1) // k),
    }
    size, complete = 0, True
    for name, shape in shapes.items():
        scale = op.inputs.get(name)
        if scale is None:
            complete = False
            continue
        if scale.shape != shape:
            raise ValueError("Actual FP8 expert scale geometry mismatch")
        _element_bytes(scale)
        size += scale.logical_bytes // experts * unique
    return size, complete


def grouped_experts_cost_v2(op):
    fields = (
        *_EXPERT_FIELDS,
        "dcp_size",
        "do_finalize",
        "shared_projection",
        "allocated_intermediate",
        "logical_tokens",
    )
    x, ids, weights, w13, w2 = _require_contract(
        op, fields, ("hidden_states", "routes", "weights", "w13", "w2")
    )
    a, routes = op.scalar_args, op.tensor_values.get("routes")
    route_summary = op.tensor_values.get("local_route_summary")
    if routes is None and route_summary is None:
        raise ValueError("Actual per-call routing IDs unavailable")
    if a["route_policy"] != "global_expert_id" or a["expert_placement"] != "trivial":
        raise ValueError("Require trivial placement with global expert IDs")
    if a["enable_eplb"] or a["redundant_experts"] != 0:
        raise ValueError("Expert redundancy and EPLB are unsupported")
    if (a["zero_experts"], a["tp_size"]) != (0, 1) or a["dcp_size"] < 1:
        raise ValueError("Expected Z0 TP1 expert geometry")
    if a["all_to_all"] or a["shared_projection"] or not a["do_finalize"]:
        raise ValueError("Require local finalized experts without shared fusion")
    hidden, useful, allocated = (
        a["hidden_dim"],
        a["useful_intermediate"],
        a["allocated_intermediate"],
    )
    if type(useful) is not int or not 0 < useful <= allocated:
        raise ValueError("Invalid pre-padding intermediate size")
    experts, total = a["local_experts"], a["num_experts"]
    if (
        not _positive_ints(experts, a["ep_size"], total)
        or type(a["ep_rank"]) is not int
        or experts * a["ep_size"] != total
        or not 0 <= a["ep_rank"] < a["ep_size"]
    ):
        raise ValueError("Invalid contiguous EP ownership")
    if len(x.shape) != 2 or x.shape[1] != hidden or len(weights.shape) != 2:
        raise ValueError("Expected grouped rows and rectangular top-k weights")
    rows, topk = weights.shape
    groups, tokens = a["group_count"], a["logical_tokens"]
    if not _positive_ints(groups) or rows != groups * tokens or x.shape[0] != rows:
        raise ValueError("Invalid group-major row geometry")
    if ids.shape != (rows * topk,):
        raise ValueError("Route count disagrees with live row geometry")
    if w13.shape != (experts, 2 * allocated, hidden):
        raise ValueError("Expert gate/up weight geometry mismatch")
    if w2.shape != (experts, hidden, allocated):
        raise ValueError("Expert down weight geometry mismatch")
    if routes is not None:
        if len(routes) != rows * topk:
            raise ValueError("Route count disagrees with live row geometry")
        if any(type(e) is not int or not 0 <= e < total for e in routes):
            raise ValueError("Expected real global expert IDs without placeholders")
        per_group, rem = divmod(total, groups)
        if rem or any(
            e // per_group != i // (topk * tokens) for i, e in enumerate(routes)
        ):
            raise ValueError("Expert IDs violate group-major row mapping")
        first = a["ep_rank"] * experts
        local = [e for e in routes if first <= e < first + experts]
        local_count, unique = len(local), len(set(local))
    else:
        if (
            len(route_summary) != 2
            or any(type(v) is not int for v in route_summary)
            or not 0 <= route_summary[0] <= rows * topk
            or not 0 <= route_summary[1] <= experts
        ):
            raise ValueError("Actual per-call routing IDs unavailable")
        local_count, unique = route_summary
    scales, complete_io = _scale_bytes(op, experts, hidden, allocated, unique)
    reads = (
        x.logical_bytes
        + ids.logical_bytes
        + weights.logical_bytes
        + scales
        + (w13.logical_bytes + w2.logical_bytes) // experts * unique
    )
    out = op.outputs.get("return")
    if out is None or out.shape != x.shape:
        raise ValueError("Expected finalized expert output matching input")
    return OpCost(
        6 * local_count * hidden * useful,
        None,
        reads,
        out.logical_bytes,
        reads + out.logical_bytes if complete_io else None,
        "diagnostic_grouped_experts.v2",
        (
            "gate/up/down useful matmul FLOPs count local route instances; selected weights/scales count unique local experts",
            "useful intermediate is saved from constructor before padding; allocated intermediate comes from actual weight geometry",
            "global-ID contiguous EP ownership, Z0, expert TP1, no all-to-all, group-major live rows, finalized output",
            "logical boundary input/route metadata/output once; allocated selected weights and actual scale descriptions once",
            "activation quantization, permutation, nonlinearities, internal buffers and communication excluded; not full MoE Layer cost",
            "actual planned apply leaf recorded; private AOT/weight dtype does not prove an execution engine",
            (
                "scale descriptions complete"
                if complete_io
                else "scale descriptions unavailable; logical byte subtotal incomplete and Estimated MBU unavailable"
            ),
        ),
        compute_type=_matmul_compute_type(op, w13, w2),
    )


def _with_hbm_policy(cost, rule, hbm_policy):
    return replace(
        cost,
        rule=rule,
        estimated_hbm_bytes=(
            cost.estimated_hbm_bytes if hbm_policy == "logical_io_once" else None
        ),
    )


def mla_decode_cost(op, *, hbm_policy):
    return _with_hbm_policy(
        _mla_decode_cost(op, explicit_mapping=False), "mla_decode.v2", hbm_policy
    )


def mla_projection_cost(op, *, hbm_policy):
    return _with_hbm_policy(
        mla_project_value_cost_v2(op), "mla_project_value.v2", hbm_policy
    )


def _aliased(values, aliases):
    return values | {k: values[v] for k, v in aliases.items() if v in values}


def grouped_expert_cost(op, *, hbm_policy):
    fields = (*_EXPERT_FIELDS.values(), "logical_batch", "dcp_size", "do_finalize")
    tensors = (
        "hidden_states",
        *(_EXPERT_INPUTS[n] for n in ("w13", "w2", "routes", "weights")),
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
            raise ValueError("Actual logical batch/query width unavailable")
        if tokens is not None and tokens != batch * width:
            raise ValueError("Token count differs from logical batch/query width")
        tokens = batch * width
    groups = a.get("group_count")
    num_global = a.get("profile_argument_num_global_tokens")
    if (
        _positive_ints(groups, num_global)
        and num_global == op.inputs["hidden_states"].shape[0]
        and num_global % groups == 0
        and (num_global // groups) % tokens == 0
    ):
        tokens = num_global // groups
    if type(a["ep_rank"]) is not int or not _positive_ints(
        batch,
        tokens,
        a["hidden_dim"],
        a["num_experts"],
        a["local_experts"],
        a["tp_size"],
        a["ep_size"],
        a["dcp_size"],
    ):
        raise ValueError("Invalid logical/expert parallel geometry")
    inputs = _aliased(op.inputs, _EXPERT_INPUTS)
    ids, w2 = inputs["routes"], inputs["w2"]
    if len(w2.shape) != 3:
        raise ValueError("Actual expert weight geometry unavailable")
    if len(ids.shape) != 2 or ids.stride != (ids.shape[1], 1):
        raise ValueError("Expected a contiguous matrix of live routes")
    inputs["routes"] = replace(ids, shape=(prod(ids.shape),), stride=(1,))
    a.update(
        allocated_intermediate=w2.shape[-1],
        logical_tokens=tokens,
        shared_projection="shared_input" in op.inputs,
    )
    record = replace(
        op,
        inputs=inputs,
        scalar_args=a,
        tensor_values={
            "routes": op.tensor_values.get(_EXPERT_INPUTS["routes"]),
            "local_route_summary": op.tensor_values.get("local_route_summary"),
        },
    )
    return _with_hbm_policy(
        grouped_experts_cost_v2(record), "grouped_experts.v2", hbm_policy
    )

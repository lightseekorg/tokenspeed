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

from dataclasses import dataclass
from functools import partial
from math import prod

from tokenspeed_kernel.op_profile import (
    ComputeComponent,
    CostRegistry,
    OpCost,
    OpRecord,
    TensorDescription,
)


def launch_signature(kernel):
    if not isinstance(kernel, dict):
        return None
    keys = (
        "name",
        "grid",
        "block",
        "registers_per_thread",
        "static_shared_memory",
        "dynamic_shared_memory",
        "cluster",
    )
    selected = {key: kernel.get(key) for key in keys}
    if any(
        value is None or isinstance(value, list) and any(v is None for v in value)
        for value in selected.values()
    ):
        return None
    return selected


def _eager_host_control_input(op_name, implementation, source_sha256, name, tensor):
    """Identify the reviewed prefill descriptor that never reaches CUDA."""
    return (
        op_name == "conv.causal_conv1d_prefill"
        and implementation == "triton_causal_conv1d_prefill"
        and source_sha256
        == "c42179c6e4c51d784ad9dc259094d9b5177b2ac121eae67874dd7cf966b22d5e"
        and name == "prefill_metadata.cu_seqlens_cpu"
        and tensor["device"] == "cpu"
        and tensor["dtype"] == "torch.int64"
        and tuple(tensor["shape"]) == (2,)
        and tuple(tensor["stride"]) == (1,)
        and tensor.get("storage_offset") == 0
        and tensor["logical_bytes"] == 16
    )


_PAIR = ("return[0]", "return[1]")
_HALF_DTYPES = frozenset(("torch.float16", "torch.bfloat16"))
_FLOAT_DTYPES = _HALF_DTYPES | {"torch.float32"}
_INDEX_DTYPES = frozenset(("torch.int32", "torch.int64"))


def _tensors(op: OpRecord, role: str, *inputs: str, outputs=("return",)):
    """Read cost-rule operands in declaration order and identify missing roles."""
    try:
        return tuple(op.inputs[key] for key in inputs) + tuple(
            op.outputs[key] for key in outputs
        )
    except KeyError as exc:
        raise ValueError(f"Missing {role}: {exc}") from exc


def _same_device(first, *others):
    return all(t.device == first.device for t in others)


def _native_group(first, *others):
    return first.dtype in _HALF_DTYPES and all(
        t.dtype == first.dtype and t.device == first.device for t in others
    )


def _read_bytes(op, *names):
    return sum(op.inputs[name].logical_bytes for name in names if name in op.inputs)


def _trait(op, name):
    return op.scalar_args.get(name, op.static_traits.get(name))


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
    """Apply the same optional single-pass IO estimate to logical op costs."""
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
    """For rules that establish FP32 arithmetic independently of storage dtype."""
    return (
        "fp32_simt"
        if tensor.device.startswith("cuda:") and not op.autocast_enabled
        else None
    )


def _matmul_compute_type(op: OpRecord, *operands: TensorDescription) -> str | None:
    """Use an explicit implementation contract or captured execution decision.

    Operand storage dtype alone does not identify Tensor Core/SIMT execution.
    Dynamic metadata takes precedence over the implementation's fixed traits.
    """
    if (
        op.autocast_enabled
        or not operands
        or any(not tensor.device.startswith("cuda:") for tensor in operands)
    ):
        return None
    compute_type = _trait(op, "compute_type")
    if compute_type is None:
        return None
    if not isinstance(compute_type, str) or not compute_type.endswith(
        ("_tensor", "_simt")
    ):
        raise ValueError("Explicit compute_type must identify precision and engine")
    return compute_type


@dataclass(frozen=True)
class DenseMatmulCost:
    """Dense A @ B without fusion or padding. Physical HBM traffic is unknown."""

    lhs: str
    rhs: str
    output: str

    def __call__(self, op: OpRecord) -> OpCost:
        lhs, rhs, output = _tensors(
            op, "GEMM tensor role", self.lhs, self.rhs, outputs=(self.output,)
        )
        if len(lhs.shape) != 2 or len(rhs.shape) != 2:
            raise ValueError("DenseMatmulCost requires 2D operands")

        m, k = lhs.shape
        rhs_k, n = rhs.shape
        if k != rhs_k or output.shape != (m, n):
            raise ValueError("GEMM shapes do not match")

        flops = 2 * m * n * k
        return OpCost(
            useful_flops=flops,
            executed_flops=flops,
            logical_read_bytes=lhs.logical_bytes + rhs.logical_bytes,
            logical_write_bytes=output.logical_bytes,
            estimated_hbm_bytes=None,
            rule="dense_mm.v1",
            assumptions=(
                "unquantized dense A@B without padding or fusion",
                "each operand read once; output written once",
                "logical bytes do not measure HBM traffic",
            ),
            compute_type=_matmul_compute_type(op, lhs, rhs),
        )


def _dense_projection(op: OpRecord, *, ndim: int, hbm_policy: str) -> OpCost:
    """Count A @ B.transpose(-1, -2) for torch_mm and torch_bmm."""
    lhs, rhs, output = _tensors(op, "dense projection tensor role", "A", "B")
    if len(lhs.shape) != ndim or len(rhs.shape) != ndim:
        raise ValueError("Dense projection operand ranks do not match the rule")
    batch_shape = lhs.shape[:-2]
    if lhs.dtype != rhs.dtype or batch_shape != rhs.shape[:-2]:
        raise ValueError("Dense projection operands must match dtype and batch")

    m, k = lhs.shape[-2:]
    n, rhs_k = rhs.shape[-2:]
    if k != rhs_k or output.shape != (*batch_shape, m, n):
        raise ValueError("Dense projection shapes do not match A @ B.transpose(-1, -2)")

    batch_size = lhs.shape[0] if ndim == 3 else 1
    read_bytes = _read_bytes(op, "A", "B", "bias", "alpha")
    assumptions = (
        "useful dense matmul FLOPs only; bias, alpha and dtype conversions excluded",
        "output dtype does not select the compute peak",
        "compute peak requires an explicit implementation contract or execution decision",
        "logical IO does not establish physical HBM traffic",
    )
    if hbm_policy == "logical_io_once":
        assumptions += (
            "HBM estimate assumes one operand read and one final output write; "
            "cache reuse, reloads, intermediate buffers and workspace excluded",
        )
    return _logical_cost(
        hbm_policy,
        2 * batch_size * m * n * k,
        read_bytes,
        output.logical_bytes,
        rule=f"dense_projection_{ndim}d.v1",
        assumptions=assumptions,
        compute_type=_matmul_compute_type(op, lhs, rhs),
    )


@dataclass(frozen=True)
class BlockScaledMatmulCost:
    """E4M3 A @ B.T, including 128-wide FP32 scales and BF16 output."""

    hbm_policy: str

    def __call__(self, op: OpRecord) -> OpCost:
        lhs, rhs, lhs_scale, rhs_scale, output = _tensors(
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
            or output.shape != (m, n)
            or lhs_scale.shape != (m, k // 128)
            or rhs_scale.shape != ((n + 127) // 128, k // 128)
        ):
            raise ValueError("Block-scaled GEMM shapes or 128-wide scales disagree")
        if (
            not (lhs.dtype == rhs.dtype == "torch.float8_e4m3fn")
            or output.dtype != "torch.bfloat16"
            or not (lhs_scale.dtype == rhs_scale.dtype == "torch.float32")
            or not _same_device(lhs, rhs, lhs_scale, rhs_scale, output)
        ):
            raise ValueError(
                "Expected colocated E4M3 operands, FP32 scales and BF16 output"
            )
        reads = sum(t.logical_bytes for t in (lhs, rhs, lhs_scale, rhs_scale))
        return _logical_cost(
            self.hbm_policy,
            2 * m * n * k,
            reads,
            output.logical_bytes,
            rule="fp8_block_mm.v1",
            assumptions=(
                "useful matmul FLOPs; quantization, scale arithmetic and padding excluded",
                "activation quantization occurs before this GEMM scope",
                "FP8 storage does not establish the selected matrix engine; a reviewed mainloop/source-universe contract is required",
                "boundary IO read/write once; temporary scale layouts and reloads excluded",
                "logical IO does not establish physical HBM traffic",
            ),
            compute_components=(
                ComputeComponent(
                    2 * m * n * k,
                    None,
                    missing_reason="FP8 matrix mainloop engine unavailable: reviewed source/fallback universe or matching selected-engine proof required",
                ),
            ),
        )


@dataclass(frozen=True)
class FP8TokenGroupQuantCost:
    """Count one rescale per input and one FP32 scale per group of 128."""

    hbm_policy: str

    def __call__(self, op: OpRecord) -> OpCost:
        granularity = _trait(op, "granularity")
        scale_encoding = _trait(op, "scale_encoding")
        if (
            granularity not in {"token_group", "token_group_128"}
            or scale_encoding != "float32"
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
        writes = values.logical_bytes + scales.logical_bytes
        return _logical_cost(
            self.hbm_policy,
            prod(x.shape),
            x.logical_bytes,
            writes,
            rule="fp8_token_group_128.v1",
            assumptions=(
                "one FP32 rescale per input element; amax, scale formation and FP8 conversion excluded",
                "boundary input read and FP8 values/FP32 scales write once",
                "temporary scale layout copies, padded scale storage and physical reloads excluded",
                "FP8 output does not select a Tensor Core compute peak",
            ),
            compute_type=_fp32_simt(op, x),
        )


@dataclass(frozen=True)
class MLANoPEPrologueCost:
    """Count touched query tails and latent rows without reading device masks."""

    hbm_policy: str

    def __call__(self, op: OpRecord) -> OpCost:
        if any(name.startswith(("rotary.", "expanded.")) for name in op.inputs):
            raise ValueError(
                "MLA NoPE prologue cost excludes RoPE and expanded attention"
            )
        if "cache.write_mask" in op.inputs:
            raise ValueError("MLA prologue masked write count is unavailable")
        query, q_pe, latent, cache, slots, output = _tensors(
            op,
            "MLA NoPE prologue tensor",
            "query",
            "q_pe",
            "latent_cache",
            "cache.kv_cache",
            "cache.slots",
            outputs=("return.query",),
        )
        if len(query.shape) != 3 or len(q_pe.shape) != 3 or len(latent.shape) != 2:
            raise ValueError("MLA prologue requires query/q_pe[T,H,D] and latent[T,D]")
        tokens, heads, width = query.shape
        if (
            min(tokens, heads, width) < 1
            or q_pe.shape[:2] != (tokens, heads)
            or not 0 <= q_pe.shape[-1] < width
            or latent.shape != (tokens, width)
            or output.shape != query.shape
            or slots.shape != (tokens,)
            or slots.dtype not in _INDEX_DTYPES
            or len(cache.shape) not in (3, 4)
            or cache.shape[-2:] != (1, width)
            or prod(cache.shape[:-2]) < tokens
        ):
            raise ValueError("MLA prologue input, cache and output geometry disagree")
        if (
            query.dtype not in _HALF_DTYPES
            or any(t.dtype != query.dtype for t in (q_pe, latent, output))
            or cache.dtype not in {query.dtype, "torch.bfloat16"}
            or not _same_device(query, q_pe, latent, output, cache, slots)
        ):
            raise ValueError(
                "MLA NoPE prologue requires colocated native FP16/BF16 tensors"
            )
        cache_row_bytes = cache.logical_bytes // prod(cache.shape[:-2])
        reads = q_pe.logical_bytes + latent.logical_bytes + slots.logical_bytes
        writes = q_pe.logical_bytes + tokens * cache_row_bytes
        return _logical_cost(
            self.hbm_policy,
            0,
            reads,
            writes,
            rule="mla_nope_prologue.v1",
            assumptions=(
                "NoPE copies query tail channels and stores one latent row per token",
                "absorbed query prefix and previously cached tokens are not accessed",
                "slot indices included; cache capacity and index arithmetic excluded",
                "casts, sanitization comparisons and data movement have no model FLOPs",
                "logical IO estimate assumes one read/write of touched slices, excluding cache effects",
            ),
        )


@dataclass(frozen=True)
class MLACacheCopyCost:
    """Count accessed rows of the split NoPE/RoPE cache, including repeated indices."""

    hbm_policy: str
    scatter: bool

    def __call__(self, op: OpRecord) -> OpCost:
        if self.scatter and "write_mask" in op.inputs:
            raise ValueError("MLA cache masked write count is unavailable")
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
        cache_bytes = rows * (cache.logical_bytes // prod(cache.shape[:-2]))
        split_bytes = nope.logical_bytes + rope.logical_bytes
        reads, writes = (
            (split_bytes, cache_bytes) if self.scatter else (cache_bytes, split_bytes)
        )
        reads += slots.logical_bytes
        return _logical_cost(
            self.hbm_policy,
            0,
            reads,
            writes,
            rule=f"mla_cache_{'scatter' if self.scatter else 'gather'}.v1",
            assumptions=(
                "one combined cache row per slot lookup, counting each tensor's storage dtype",
                "destination arguments are writes only; untouched rows and page gaps excluded",
                "slot indices included; repeated slots counted per access without reading their values",
                "casts, sanitization comparisons and index arithmetic have no model FLOPs",
                "logical IO estimate excludes physical reloads and cache effects",
            ),
        )


def _flash_mla(op: OpRecord, *, hbm_policy: str) -> OpCost:
    """Count causal QK and PV work and visible paged latent rows."""
    sparse_inputs = (
        "indices",
        "attn_sink",
        "extra_k_cache",
        "extra_indices_in_kvcache",
        "topk_length",
        "extra_topk_length",
    )
    if op.scalar_args.get(
        "is_fp8_kvcache"
    ) is not False or not op.inputs.keys().isdisjoint(sparse_inputs):
        raise ValueError("Paged MLA cost supports dense, native-cache attention only")
    lengths = op.tensor_values.get("cache_seqlens")
    if lengths is None:
        raise ValueError(
            "cache_seqlens snapshot unavailable; CUDA lengths require NvtxTimeline and a small contiguous integer vector"
        )
    causal = op.scalar_args.get("causal")
    value_dim = op.scalar_args.get("head_dim_v")
    if type(causal) is not bool or type(value_dim) is not int or value_dim < 1:
        raise ValueError("Paged MLA requires causal and head_dim_v metadata")
    inputs = ("q", "k_cache", "block_table", "cache_seqlens")
    q, cache, table, seq, output, lse = _tensors(
        op, "paged MLA tensor", *inputs, outputs=_PAIR
    )
    if (len(q.shape), len(cache.shape), len(table.shape)) != (4, 4, 2):
        raise ValueError(
            "Paged MLA requires q[B,Q,H,D], cache[P,S,1,D] and block_table[B,P]"
        )
    batch, query_length, heads, key_dim = q.shape
    pages, page_size, kv_heads, cache_dim = cache.shape
    if (
        min(*q.shape, *cache.shape) < 1
        or kv_heads != 1
        or cache_dim != key_dim
        or value_dim > key_dim
        or table.shape[0] != batch
        or seq.shape != (batch,)
        or output.shape != (batch, query_length, heads, value_dim)
        or lse.shape != (batch, heads, query_length)
        or len(lengths) != batch
    ):
        raise ValueError("Paged MLA shapes or visible lengths disagree")
    if (
        q.dtype not in _HALF_DTYPES
        or not (cache.dtype == q.dtype == output.dtype)
        or lse.dtype != "torch.float32"
        or table.dtype not in _INDEX_DTYPES
        or seq.dtype not in _INDEX_DTYPES
        or not _same_device(q, cache, table, seq, output, lse)
    ):
        raise ValueError(
            "Paged MLA requires colocated matching native tensors and integer metadata"
        )
    flops = cache_rows = used_pages = 0
    mask = "causal_lower_right" if causal else "full"
    for length in lengths:
        if type(length) is not int or not 0 <= length <= page_size * table.shape[1]:
            raise ValueError("Paged MLA shapes or visible lengths disagree")
        flops += AttentionMatmulCost._matmul_flops(
            query_heads=heads,
            query_length=query_length,
            kv_length=length,
            qk_head_dim=key_dim,
            value_head_dim=value_dim,
            mask=mask,
        )
        cache_rows += length
        used_pages += (length + page_size - 1) // page_size
    cache_bytes = cache_rows * cache.logical_bytes // (pages * page_size)
    table_bytes = used_pages * (4 if table.dtype == "torch.int32" else 8)
    reads = q.logical_bytes + cache_bytes + table_bytes + seq.logical_bytes
    writes = output.logical_bytes + lse.logical_bytes
    return _logical_cost(
        hbm_policy,
        flops,
        reads,
        writes,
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
    """Count packed QK and PV work from cumulative and used lengths."""
    if (
        op.scalar_args.get("window_size") != (-1, -1)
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
    result = "return" if "return" in op.outputs else "return[0]"
    q, k, v, output = _tensors(
        op, "variable-length attention tensor", "q", "k", "v", outputs=(result,)
    )
    if (
        any(len(t.shape) != 3 or min(t.shape) < 1 for t in (q, k, v))
        or k.shape[:2] != v.shape[:2]
        or q.shape[-1] != k.shape[-1]
        or q.shape[1] % k.shape[1]
        or output.shape != (*q.shape[:2], v.shape[-1])
        or not _native_group(q, k, v, output)
    ):
        raise ValueError(
            "Variable-length attention requires matching native packed Q/K/V and output"
        )
    lengths = []
    metadata_bytes = 0
    for axis, total in (("q", q.shape[0]), ("k", k.shape[0])):
        name = f"cu_seqlens_{axis}"
        values = op.tensor_values.get(name)
        if values is None:
            raise ValueError(
                f"{name} snapshot unavailable; CUDA lengths require NvtxTimeline"
            )
        description = op.inputs.get(name)
        if (
            description is None
            or description.shape != (len(values),)
            or description.dtype not in _INDEX_DTYPES
            or len(values) < 2
            or any(type(value) is not int for value in values)
            or values[0] != 0
            or values[-1] != total
            or any(left > right for left, right in zip(values, values[1:]))
        ):
            raise ValueError(
                "Cumulative attention lengths do not partition the packed tensors"
            )
        metadata_bytes += description.logical_bytes
        capacities = tuple(right - left for left, right in zip(values, values[1:]))
        name = f"seqused_{axis}"
        used = op.inputs.get(name)
        if used is not None:
            values = op.tensor_values.get(name)
            if (
                values is None
                or used.shape != (len(capacities),)
                or used.dtype != "torch.int32"
                or used.device != q.device
                or len(values) != len(capacities)
                or any(
                    type(length) is not int or not 0 <= length <= capacity
                    for length, capacity in zip(values, capacities, strict=True)
                )
            ):
                raise ValueError(f"{name} live lengths unavailable or out of bounds")
            metadata_bytes += used.logical_bytes
            lengths.append(values)
        else:
            lengths.append(capacities)
    if len(lengths[0]) != len(lengths[1]):
        raise ValueError(
            "Query and KV cumulative lengths have different request counts"
        )
    flops = sum(
        AttentionMatmulCost._matmul_flops(
            query_heads=q.shape[1],
            query_length=query_length,
            kv_length=kv_length,
            qk_head_dim=q.shape[2],
            value_head_dim=v.shape[2],
            mask="causal_lower_right" if causal else "full",
        )
        for query_length, kv_length in zip(*lengths, strict=True)
    )
    reads = q.logical_bytes + k.logical_bytes + v.logical_bytes + metadata_bytes
    writes = sum(t.logical_bytes for t in op.outputs.values())
    return _logical_cost(
        hbm_policy,
        flops,
        reads,
        writes,
        rule="attention_varlen.v1",
        assumptions=(
            "packed native Q/K/V with exact per-request lengths and lower-right causal alignment",
            "useful QK/PV work only; softmax, scaling, softcap and padding excluded",
            "logical boundary IO counted once, including offsets, optional live lengths and returned LSE",
            "HBM estimate excludes tiling reloads, intermediate workspace and cache effects",
        ),
        compute_type=_matmul_compute_type(op, q, k, v),
    )


@dataclass(frozen=True)
class AttentionStateMergeCost:
    """Merge two attention outputs and their FP32 log normalizers."""

    hbm_policy: str

    def __call__(self, op: OpRecord) -> OpCost:
        out_a, lse_a, out_b, lse_b, output, lse = _tensors(
            op,
            "attention merge tensor",
            "out_a",
            "lse_a",
            "out_b",
            "lse_b",
            outputs=_PAIR,
        )
        if (
            len(out_a.shape) != 3
            or min(out_a.shape) < 1
            or any(t.shape != out_a.shape for t in (out_b, output))
            or any(t.shape != out_a.shape[:2] for t in (lse_a, lse_b, lse))
        ):
            raise ValueError("Attention merge requires values[T,H,D] and LSE[T,H]")
        if (
            out_a.dtype not in _HALF_DTYPES
            or any(t.dtype != out_a.dtype for t in (out_b, output))
            or any(t.dtype != "torch.float32" for t in (lse_a, lse_b, lse))
            or not _same_device(out_a, out_b, output, lse_a, lse_b, lse)
        ):
            raise ValueError(
                "Attention merge requires colocated FP16/BF16 values and FP32 LSE"
            )
        reads = sum(t.logical_bytes for t in (out_a, lse_a, out_b, lse_b))
        writes = output.logical_bytes + lse.logical_bytes
        return _logical_cost(
            self.hbm_policy,
            3 * prod(output.shape),
            reads,
            writes,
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


@dataclass(frozen=True)
class RMSNormCost:
    """Count logical reads and writes, including aliased outputs."""

    hbm_policy: str
    parallel: bool

    def __call__(self, op: OpRecord) -> OpCost:
        if self.parallel:
            tensors = [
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
        else:
            tensors = [_tensors(op, "RMSNorm tensor", "input", "weight")]
        first = tensors[0][0]
        elements = reads = writes = 0
        for x, weight, output in tensors:
            if (
                len(x.shape) not in ((2,) if self.parallel else (2, 3))
                or not all(dim > 0 for dim in x.shape)
                or weight.shape != (x.shape[-1],)
                or output.shape != x.shape
                or x.shape[:-1] != first.shape[:-1]
            ):
                raise ValueError(
                    "RMSNorm requires matching rows, output and last-dimension weight"
                )
            if not _native_group(first, x, weight, output):
                raise ValueError(
                    "RMSNorm requires colocated matching FP16/BF16 tensors"
                )
            elements += prod(x.shape)
            reads += x.logical_bytes + weight.logical_bytes
            writes += output.logical_bytes
        return _logical_cost(
            self.hbm_policy,
            4 * elements,
            reads,
            writes,
            rule="rmsnorm_fused_parallel.v1" if self.parallel else "rmsnorm.v1",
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
    """One live sequence touches W-1 samples per channel, regardless of pool size."""
    return channels * (width - 1) * (state.logical_bytes // prod(state.shape))


@dataclass(frozen=True)
class CausalConv1dPrefillCost:
    """Count packed rows assuming initialized, nonempty histories. First chunks may cost less."""

    hbm_policy: str

    def __call__(self, op: OpRecord) -> OpCost:
        x, weight, boundaries, output = _tensors(
            op, "causal convolution tensor", "x", "weight", "query_start_loc"
        )
        if len(x.shape) != 2 or len(weight.shape) != 2:
            raise ValueError("Causal convolution requires x[C,T] and weight[C,W]")
        channels, tokens = x.shape
        weight_channels, width = weight.shape
        if channels != weight_channels or width < 1 or output.shape != x.shape:
            raise ValueError(
                "Causal convolution input, weight and output shapes differ"
            )
        if len(boundaries.shape) != 1 or boundaries.shape[0] < 1:
            raise ValueError("Causal convolution requires sequence boundaries")

        state_bytes = 0
        state = op.inputs.get("conv_states")
        if state is not None:
            if (
                len(state.shape) != 3
                or state.shape[1] != channels
                or state.shape[2] < width - 1
                or not prod(state.shape)
            ):
                raise ValueError("Causal convolution state shape does not match")
            state_bytes = (boundaries.shape[0] - 1) * _history_bytes(
                state, channels, width
            )
        read_bytes = _read_bytes(op, "x", "weight", "bias") + state_bytes
        write_bytes = output.logical_bytes + state_bytes
        compute_type = (
            _fp32_simt(op, x)
            if weight.device == x.device
            and x.dtype in _FLOAT_DTYPES
            and weight.dtype in _FLOAT_DTYPES
            else None
        )
        return _logical_cost(
            self.hbm_policy,
            2 * tokens * channels * width,
            read_bytes,
            write_bytes,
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
            compute_type=compute_type,
        )


@dataclass(frozen=True)
class GatedDeltaPrefillCost:
    """Equivalent gated-delta recurrence over value-major [N,H,V,K] state."""

    hbm_policy: str

    def __call__(self, op: OpRecord) -> OpCost:
        q, k, v, state, output, final_state = _tensors(
            op, "gated-delta tensor", "q", "k", "v", "initial_state", outputs=_PAIR
        )
        if len(q.shape) != 3 or k.shape != q.shape or len(v.shape) != 3:
            raise ValueError("Gated-delta scan requires packed q/k/v[T,H,D]")
        tokens, heads, key_dim = q.shape
        if v.shape[:2] != (tokens, heads) or output.shape != v.shape:
            raise ValueError("Gated-delta value/output shapes do not match")
        value_dim = v.shape[2]
        if (
            len(state.shape) != 4
            or state.shape[1:] != (heads, value_dim, key_dim)
            or final_state.shape != state.shape
        ):
            raise ValueError("Gated-delta scan requires value-major state[N,H,V,K]")
        reads = _read_bytes(
            op, "q", "k", "v", "g", "beta_logits", "A_log", "dt_bias", "initial_state"
        )
        writes = output.logical_bytes + final_state.logical_bytes
        return _logical_cost(
            self.hbm_policy,
            tokens * heads * (7 * key_dim * value_dim + value_dim),
            reads,
            writes,
            rule="gated_delta_prefill.v1",
            assumptions=(
                "equivalent recurrence FLOPs; chunk factorization and recomputation excluded",
                "per token/head: K*V decay, 2*K*V prediction, V subtraction, 2*K*V update, 2*K*V readout",
                "normalization, nonlinear gates and featurewise beta scaling excluded",
                "one boundary input read and output write; intermediate chunk buffers excluded",
                "mixed-precision implementation; storage dtype does not select one compute peak",
            ),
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
            x, weight, state = (
                op.inputs[name] for name in ("x", "weight", "conv_state")
            )
            if (
                len(x.shape) != 2
                or "parent_indices" in op.inputs
                or "output_state_indices" in op.inputs
                or "intermediate_conv_window" in op.inputs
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
                indices = op.tensor_values.get("conv_state_indices")
                if (
                    indices is None
                    or len(indices) != batch
                    or any(index < 0 for index in indices)
                ):
                    raise ValueError(
                        "Actual nonpadded convolution row indices unavailable"
                    )
            history = batch * _history_bytes(state, channels, width)
            reads = history + _read_bytes(
                op, "x", "weight", "bias", "cache_seqlens", "conv_state_indices"
            )
            writes = op.outputs["return"].logical_bytes + history
            return _logical_cost(
                self.hbm_policy,
                2 * batch * channels * width,
                reads,
                writes,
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
                compute_components=_conv_components(op, 2 * batch * channels * width),
            )
        except (KeyError, TypeError, IndexError, ZeroDivisionError) as error:
            raise ValueError(
                f"Convolution profile metadata unavailable: {error}"
            ) from error

    def _output_bank_cost(self, op: OpRecord) -> OpCost:
        """Count one-token decode with live rows or the declared pad sentinel.

        Replay binding clears capture-time integers before filling this op's
        snapshots. Missing, stale or dropped snapshots therefore stay unknown.
        A padded source returns before data/output access; negative destinations
        suppress only live-row history writes.
        """
        if (
            op.op_name != "conv.causal_conv1d_update"
            or op.implementation != "triton_causal_conv1d_update"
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
        x, weight, state, sources, destinations, output = _tensors(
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
        pages, state_channels, state_length = state.shape
        weight_channels, width = weight.shape
        if (
            min(batch, channels, pages) < 1
            or width not in {2, 3, 4}
            or not (weight_channels == channels == state_channels)
            or state_length < width - 1
            or (output.shape, output.dtype, output.stride)
            != (x.shape, x.dtype, x.stride)
        ):
            raise ValueError(
                "Output-bank convolution geometry or return metadata mismatch"
            )
        if any(
            tensor.dtype not in _FLOAT_DTYPES or tensor.device != x.device
            for tensor in (x, weight, state, output)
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
            integers = op.tensor_values.get(name)
            if (
                tensor.shape != shape
                or tensor.dtype not in _INDEX_DTYPES
                or tensor.device != x.device
                or integers is None
                or len(integers) != batch
                or any(type(value) is not int for value in integers)
            ):
                raise ValueError(
                    f"Actual output-bank convolution {name} snapshot unavailable or invalid"
                )
            return integers

        source_rows = indices("conv_state_indices", sources, (batch,))
        destination_rows = indices("output_state_indices", destinations, (batch, 1))
        if any(row != -1 and not 0 <= row < pages for row in source_rows):
            raise ValueError(
                "Output-bank convolution source is neither pad_slot_id nor a valid page"
            )
        live_rows = [
            (source, destination)
            for source, destination in zip(source_rows, destination_rows)
            if source != -1
        ]
        if any(destination >= pages for _, destination in live_rows):
            raise ValueError(
                "Output-bank convolution destination exceeds the state pool"
            )
        source_counts = {}
        for source, _ in live_rows:
            source_counts[source] = source_counts.get(source, 0) + 1
        written_rows = set()
        for source, destination in live_rows:
            if destination < 0:
                continue
            if destination in written_rows or (
                destination in source_counts
                and (destination != source or source_counts[destination] > 1)
            ):
                raise ValueError(
                    "Output-bank convolution has colliding writes or cross-row history dependencies"
                )
            written_rows.add(destination)
        history_per_row = _history_bytes(state, channels, width)
        live = len(live_rows)
        reads = sources.logical_bytes
        if live:
            reads += (
                x.logical_bytes // batch * live
                + weight.logical_bytes
                + live * history_per_row
                + (bias.logical_bytes if bias is not None else 0)
                + destinations.logical_bytes // batch * live
            )
        writes = (
            output.logical_bytes // batch * live + len(written_rows) * history_per_row
        )
        return _logical_cost(
            self.hbm_policy,
            2 * live * channels * width,
            reads,
            writes,
            rule="causal_conv1d_update.v3",
            assumptions=(
                "nominal useful depthwise convolution products; "
                "bias, SiLU and indexing arithmetic excluded",
                "one-token non-tree output-bank decode; pad_slot_id=-1 reads only its source index and leaves output/history unchanged; negative live destinations suppress history writes",
                "one logical input, weight, bias, index and source-history read; "
                "activation and nonnegative destination history written once",
                "aliased x still has a logical read and write; "
                "state-pool capacity and stride gaps excluded",
                "logical IO policy, not physical HBM traffic; operand-product/"
                "accumulation instruction precision remains unproven",
            ),
            compute_components=_conv_components(op, 2 * live * channels * width),
        )


def _conv_components(op: OpRecord, flops: int) -> tuple[ComputeComponent, ...]:
    proven = (
        op.scalar_args.get("compiled_contract_id") == "causal_conv1d_update.triton.v1"
        and op.scalar_args.get("compiled_target") in {"90", "90a"}
        and op.scalar_args.get("compiled_bf16_mul_fp32_add") is True
        and bool(op.scalar_args.get("compiled_kernel_hash"))
        and all(
            op.inputs[name].dtype == "torch.bfloat16"
            for name in ("x", "weight", "conv_state")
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


def _simt_component(flops, contract, proven, missing_reason):
    engine = "fp32_simt" if proven else None
    return (
        ComputeComponent(flops, engine, contract, None if proven else missing_reason),
    )


@dataclass(frozen=True)
class SmallOpCost:
    """Exact small source boundaries; comparisons/indices have zero model FLOPs."""

    hbm_policy: str

    def __call__(self, op: OpRecord) -> OpCost:
        try:
            rule, a = op.cost_rule, op.scalar_args
            f = 0
            components = None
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
                    or any(
                        alias != "return=out" for alias in a.get("output_aliases", ())
                    )
                ):
                    raise ValueError(
                        "Only unclamped CUDA BF16 SwiGLU with a separate output is modeled"
                    )
                f = 2 * prod(y.shape)
                reads, writes = x.logical_bytes, y.logical_bytes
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
                begin, end = a["org_range"]
                added_begin, added_end = a["added_range"]
                padding = a["num_org_padding"]
                if (
                    len(weight.shape) != 2
                    or len(ids.shape) != 1
                    or values is None
                    or len(values) != prod(ids.shape)
                    or y.shape != (*ids.shape, weight.shape[1])
                    or weight.dtype != y.dtype
                    or not weight.device.startswith("cuda:")
                    or not _same_device(weight, ids, y)
                    or weight.stride[-1] != 1
                    or min(begin, added_begin, padding) < 0
                    or end < begin
                    or added_end < added_begin
                ):
                    raise ValueError(
                        "Actual vocabulary shard indices/layout unavailable"
                    )
                offset = added_begin - (end - begin) - padding
                rows = {
                    v - begin if begin <= v < end else v - offset
                    for v in values
                    if begin <= v < end or added_begin <= v < added_end
                }
                if any(not 0 <= r < weight.shape[0] for r in rows):
                    raise ValueError("Vocabulary row outside recorded table")
                reads = ids.logical_bytes + len(rows) * weight.shape[1] * (
                    weight.logical_bytes // prod(weight.shape)
                )
                writes = y.logical_bytes
                assumptions += (
                    "actual unique local table-row working set; invalid/nonlocal rows write zero; allocated table capacity excluded",
                )
            elif rule == "distributed_argmax.v1":
                logits, y, ids = _tensors(op, "argmax tensor", "logits", outputs=_PAIR)
                m, _ = logits.shape
                if (
                    not (y.shape == ids.shape == (m,))
                    or ids.dtype != "torch.int64"
                    or a["state.world_size"] < 1
                ):
                    raise ValueError("Distributed argmax output/rank metadata mismatch")
                reads = logits.logical_bytes
                writes = y.logical_bytes + ids.logical_bytes
                assumptions += (
                    "comparisons/integer IDs are zero model floating arithmetic; NVLS peer/synchronization IO not inferred from buffer capacity",
                )
                if a["state.world_size"] > 1:
                    assumptions += (
                        "logical_io_once counts only boundary logits and returned values/IDs; NVLS protocol, synchronization workspace and reload physical traffic excluded",
                        "comm_unavailable_reason: distributed argmax NVLS traffic unmodeled; no AllReduce payload inferred",
                    )
            elif rule in {"integer_mask_ids.v1", "integer_special_mask.v1"}:
                ids = op.inputs["input_ids"]
                safe_ids = rule == "integer_mask_ids.v1"
                if safe_ids:
                    mask, safe = op.outputs["return[0]"], op.outputs["return[1]"]
                    valid = safe.shape == ids.shape and safe.dtype == ids.dtype
                    reads = ids.logical_bytes
                    writes = sum(t.logical_bytes for t in op.outputs.values())
                else:
                    special, mask = op.inputs["special_token_ids"], op.outputs["return"]
                    valid = len(special.shape) == 1 and special.dtype == "torch.int32"
                    reads = ids.logical_bytes + special.logical_bytes
                    writes = mask.logical_bytes
                if (
                    len(ids.shape) != 1
                    or ids.dtype not in _INDEX_DTYPES
                    or mask.shape != ids.shape
                    or mask.dtype != "torch.bool"
                    or not valid
                    or a["vocab_size"] < 1
                ):
                    role = "Safe-ID" if safe_ids else "Special-ID mask"
                    raise ValueError(f"{role} source tensor geometry/dtype mismatch")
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
                reads = word.logical_bytes + invalid.logical_bytes
                writes = word.logical_bytes
            elif rule == "longcat_residual_add.v1":
                x, shared, y = _tensors(op, "residual tensor", "output", "shared")
                if (
                    len(x.shape) != 2
                    or not (x.shape == shared.shape == y.shape)
                    or not (x.dtype == shared.dtype == y.dtype == "torch.bfloat16")
                    or not (x.device == shared.device == y.device)
                    or a.get("output_aliases")
                    or a.get("combine_order") not in {"rank", "slot"}
                    or op.autocast_enabled
                ):
                    raise ValueError(
                        "Routed/shared add requires matching BF16 partial tensors and no alias"
                    )
                f = prod(x.shape)
                reads, writes = x.logical_bytes + shared.logical_bytes, y.logical_bytes
                contract = a.get("pytorch_add_engine_contract")
                components = _simt_component(
                    f,
                    contract,
                    contract == "torch.bf16_add.sm90.vector8.b2.v1"
                    and x.shape == (1, 4096),
                    "BF16 add exact loaded SM90 vector8 source/artifact proof unavailable",
                )
                assumptions += (
                    "one add per actual local element; PyTorch BF16 storage does not establish arithmetic engine",
                )
            elif rule == "sampling_broadcast.v1":
                tensor = op.inputs["tensor"]
                ranks = a["ranks"]
                if len(set(ranks)) != len(ranks) or a["src"] not in ranks:
                    raise ValueError("Sampling broadcast source/group mismatch")
                traffic = CollectiveTraffic(
                    "broadcast",
                    tensor.logical_bytes,
                    len(ranks),
                    "ranks=" + ",".join(str(rank) for rank in ranks),
                )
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
                    communication=traffic,
                )
            elif rule == "sampling_support.v1":
                if op.op_name == "sampling.verify_chain_greedy":
                    reads = sum(
                        op.inputs[n].logical_bytes
                        for n in ("candidates", "target_predict")
                    )
                    writes = sum(
                        op.inputs[n].logical_bytes
                        for n in ("predicts", "accept_index", "accept_token_num")
                    )
                elif op.op_name == "sampling.increment_accept_lengths":
                    reads = writes = op.inputs["accept_length"].logical_bytes
                elif op.op_name == "sampling.apply_stop_conditions":
                    # The slot-indexed source pool is not the working set.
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
                self.hbm_policy,
                f,
                reads,
                writes,
                rule=rule,
                assumptions=assumptions,
                compute_components=components,
            )
        except (KeyError, TypeError, IndexError, ZeroDivisionError) as error:
            raise ValueError(f"Small-op metadata unavailable: {error}") from error


def default_cost_registry(*, hbm_policy: str) -> CostRegistry:
    """Build public CPU-safe rules; callers register trusted model rules explicitly."""
    registry = CostRegistry()
    register_compute_costs(registry, hbm_policy=hbm_policy)
    register_collective_costs(registry, hbm_policy=hbm_policy)
    return registry


def _check_hbm_policy(hbm_policy):
    if hbm_policy not in {"unavailable", "logical_io_once"}:
        raise ValueError(f"Unsupported HBM policy: {hbm_policy}")


def register_compute_costs(registry: CostRegistry, *, hbm_policy: str) -> None:
    """Register CPU cost rules. Only explicit engine evidence selects a compute peak."""
    from tokenspeed_kernel.profile_costs_core_fusion_op import register_graph_costs

    _check_hbm_policy(hbm_policy)
    register_graph_costs(registry, hbm_policy=hbm_policy)
    small = SmallOpCost(hbm_policy)
    for name in (
        "silu_mul",
        "vocab_shard_embedding",
        "distributed_argmax",
        "integer_mask_ids",
        "integer_special_mask",
        "mask_word",
        "longcat_residual_add",
        "sampling_support",
        "sampling_broadcast",
    ):
        registry.register(f"{name}.v1", small)

    conv = CausalConv1dUpdateCost(hbm_policy)
    for name, rule in (
        ("torch_mm.v1", partial(_dense_projection, ndim=2, hbm_policy=hbm_policy)),
        ("torch_bmm.v1", partial(_dense_projection, ndim=3, hbm_policy=hbm_policy)),
        ("fp8_block_mm.v1", BlockScaledMatmulCost(hbm_policy)),
        ("fp8_token_group_128.v1", FP8TokenGroupQuantCost(hbm_policy)),
        ("mla_nope_prologue.v1", MLANoPEPrologueCost(hbm_policy)),
        ("mla_cache_scatter.v1", MLACacheCopyCost(hbm_policy, scatter=True)),
        ("mla_cache_gather.v1", MLACacheCopyCost(hbm_policy, scatter=False)),
        ("flashmla_decode.v1", partial(_flash_mla, hbm_policy=hbm_policy)),
        ("attention_varlen.v1", partial(_varlen_attention, hbm_policy=hbm_policy)),
        ("attention_merge_state.v1", AttentionStateMergeCost(hbm_policy)),
        ("rmsnorm.v1", RMSNormCost(hbm_policy, parallel=False)),
        ("rmsnorm_fused_parallel.v1", RMSNormCost(hbm_policy, parallel=True)),
        ("causal_conv1d_update.v2", conv),
        ("causal_conv1d_update.v3", conv),
        ("causal_conv1d_prefill.v1", CausalConv1dPrefillCost(hbm_policy)),
        ("gated_delta_prefill.v1", GatedDeltaPrefillCost(hbm_policy)),
    ):
        registry.register(name, rule)


@dataclass(frozen=True)
class CollectiveTraffic:
    """NCCL-tests full input (reduction) or full output (gather) bytes for one group."""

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
        """Return per-rank equivalent bytes; divide by seconds to obtain busbw."""
        if self.collective == "broadcast":
            return float(self.total_bytes if self.world_size > 1 else 0)
        phases = 2 if self.collective == "all_reduce_sum" else 1
        return self.total_bytes * phases * (self.world_size - 1) / self.world_size


@dataclass(frozen=True)
class CollectiveCost:
    """Identify the full array by tensor role, including in-place input buffers."""

    collective: str
    tensor: str
    tensor_source: str
    world_size: int
    group: str

    def __post_init__(self) -> None:
        # Validate group metadata before a runtime tensor is available.
        CollectiveTraffic(self.collective, 0, self.world_size, self.group)
        if self.tensor_source not in {"input", "output"}:
            raise ValueError("tensor_source must be input or output")

    def __call__(self, op: OpRecord) -> OpCost:
        tensors = op.inputs if self.tensor_source == "input" else op.outputs
        if self.tensor not in tensors:
            raise ValueError(f"Missing collective full-array tensor: {self.tensor}")
        tensor = tensors[self.tensor]
        numel = prod(tensor.shape)
        if self.collective != "all_reduce_sum" and numel % self.world_size:
            raise ValueError("Full collective array must split evenly across ranks")

        return self._from_bytes(tensor.logical_bytes, "unavailable")

    def _from_bytes(self, total_bytes: int, hbm_policy: str) -> OpCost:
        """Shared boundary accounting, including a grouped tuple of tensors."""
        shard_bytes = total_bytes // self.world_size
        read_bytes = shard_bytes if self.collective == "all_gather" else total_bytes
        write_bytes = (
            shard_bytes if self.collective == "reduce_scatter_sum" else total_bytes
        )
        assumptions = (
            "total bytes already include dtype element size",
            "NCCL-tests per-rank normalized bus bytes, not physical link traffic",
            "equal partitions for ReduceScatter and AllGather",
            "reduction arithmetic excluded from model useful FLOPs",
            "collective work must join the timed stream before scope exit",
        )
        if hbm_policy == "logical_io_once":
            assumptions += (
                "HBM estimate counts one input read and output write; protocol buffers and reloads excluded",
            )
        return _logical_cost(
            hbm_policy,
            0,
            read_bytes,
            write_bytes,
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
    name = op.scalar_args.get("group_name")
    return ranks, f"nccl:{name!r}:{ranks}"


def _nccl_all_reduce(op: OpRecord, *, hbm_policy: str) -> OpCost:
    """Charge all buffers in the recorded SUM group once."""
    ranks, group = _collective_group(op)
    if op.scalar_args.get("is_sum") is not True:
        raise ValueError("AllReduce cost currently models SUM only")
    tensors = [
        tensor
        for name, tensor in op.inputs.items()
        if name in {"tensor", "first", "second"} or name.startswith("tensor[")
    ]
    if not tensors:
        raise ValueError("Missing AllReduce input tensor")
    # Tuple and grouped-pair entries run their reductions in one outer scope.
    total_bytes = sum(t.logical_bytes for t in tensors) if len(ranks) > 1 else 0
    rule = CollectiveCost("all_reduce_sum", "tensor", "input", len(ranks), group)
    return rule._from_bytes(total_bytes, hbm_policy)


@dataclass(frozen=True)
class AllReduceRMSNormCost:
    """TRT-LLM SUM and full-rank residual RMSNorm, including the unfused path."""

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
        x, residual, weight, output, residual_out = _tensors(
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
            or any(t.shape != x.shape for t in (residual, output, residual_out))
            or weight.shape != (x.shape[1],)
            or any(
                t.dtype != x.dtype or t.device != x.device
                for t in (residual, weight, output, residual_out)
            )
        ):
            raise ValueError(
                "AllReduce RMSNorm requires matching [T,H] tensors and weight[H]"
            )
        reads = x.logical_bytes + residual.logical_bytes + weight.logical_bytes
        writes = output.logical_bytes + residual_out.logical_bytes
        if op.scalar_args.get("has_partial_norm_out", False):
            partial = op.outputs.get("return[3]")
            rank = op.scalar_args.get("rank")
            if type(rank) is not int or not 0 <= rank < len(ranks):
                raise ValueError("Partial RMSNorm output requires the group-local rank")
            rows = x.shape[0] // len(ranks) + int(rank < x.shape[0] % len(ranks))
            if (
                partial is None
                or partial.shape != (rows, x.shape[1])
                or partial.dtype != x.dtype
                or partial.device != x.device
            ):
                raise ValueError("Partial RMSNorm output shape or dtype does not match")
            # This fused pattern writes only partial_norm_out, not the allocated
            # norm_out buffer. The fallback instead returns a view of norm_out.
            if fused:
                writes = residual_out.logical_bytes + partial.logical_bytes
        assumptions = (
            "full RMSNorm epilogue on every rank for both one-shot and two-shot",
            "5*T*H useful FLOPs: residual add plus RMSNorm; per-row scalars and rsqrt excluded",
            "collective reduction arithmetic excluded from model useful FLOPs",
            "normalized AllReduce bus bytes use the original input dtype and full tensor size",
            "bandwidth and MFU divide by the whole scope window, not a communication-only time",
            "logical IO counts boundary tensors once; protocol buffers, cache reuse and reloads excluded",
            "FP32 RMSNorm arithmetic uses the FP32 SIMT reference peak; residual rounding may differ",
        )
        if not fused:
            assumptions += (
                "unfused NCCL and PyTorch epilogue; intermediate HBM traffic is not modeled",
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
            compute_type=(_fp32_simt(op, x) if x.dtype in _FLOAT_DTYPES else None),
            communication=CollectiveTraffic(
                "all_reduce_sum", x.logical_bytes, len(ranks), group
            ),
        )


def register_collective_costs(registry: CostRegistry, *, hbm_policy: str) -> None:
    """Register SUM and residual/RMSNorm costs using recorded process-group ranks."""
    _check_hbm_policy(hbm_policy)
    registry.register(
        "nccl_all_reduce_sum.v1", partial(_nccl_all_reduce, hbm_policy=hbm_policy)
    )
    registry.register(
        "all_reduce_residual_rmsnorm.v1", AllReduceRMSNormCost(hbm_policy)
    )


@dataclass(frozen=True)
class AttentionMatmulCost:
    """Fixed [batch, heads, sequence, dim] QK and PV products for the selected mask."""

    q: str
    k: str
    v: str
    output: str
    mask: str

    def __call__(self, op: OpRecord) -> OpCost:
        q, k, v, output = _tensors(
            op, "attention tensor role", self.q, self.k, self.v, outputs=(self.output,)
        )
        if any(len(tensor.shape) != 4 for tensor in (q, k, v, output)):
            raise ValueError(
                "AttentionMatmulCost requires [batch, heads, sequence, dim] tensors"
            )

        batch_size, query_heads, query_length, qk_head_dim = q.shape
        key_batch, kv_heads, kv_length, key_head_dim = k.shape
        value_batch, value_heads, value_length, value_head_dim = v.shape
        if not (
            batch_size == key_batch == value_batch
            and qk_head_dim == key_head_dim
            and kv_heads == value_heads
            and kv_heads > 0
            and query_heads % kv_heads == 0
            and kv_length == value_length
            and output.shape == (batch_size, query_heads, query_length, value_head_dim)
        ):
            raise ValueError("Attention tensor shapes do not match")

        dimensions = (*q.shape, kv_length, value_head_dim)
        if any(type(dim) is not int or dim < 1 for dim in dimensions):
            raise ValueError("Attention dimensions must be positive integers")

        flops = batch_size * self._matmul_flops(
            query_heads=query_heads,
            query_length=query_length,
            kv_length=kv_length,
            qk_head_dim=qk_head_dim,
            value_head_dim=value_head_dim,
            mask=self.mask,
        )
        return OpCost(
            useful_flops=flops,
            executed_flops=None,
            logical_read_bytes=q.logical_bytes + k.logical_bytes + v.logical_bytes,
            logical_write_bytes=output.logical_bytes,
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
        """Count one request's QK/PV work for explicit tensors or a cache view."""
        triangle = min(query_length, kv_length)
        if mask == "full":
            pairs = query_length * kv_length
        elif mask == "causal_upper_left":
            # Row i sees min(i + 1, kv_length) keys.
            pairs = (
                triangle * (triangle + 1) // 2 + (query_length - triangle) * kv_length
            )
        elif mask == "causal_lower_right":
            # Row i sees max(0, kv_length - query_length + i + 1) keys.
            pairs = triangle * (2 * kv_length - triangle + 1) // 2
        else:
            raise ValueError(f"Unsupported attention mask: {mask}")
        return 2 * query_heads * pairs * (qk_head_dim + value_head_dim)

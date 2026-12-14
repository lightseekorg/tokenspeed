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

"""Logical costs for MLA and grouped experts, using live lengths and routes."""

from dataclasses import replace
from functools import partial
from math import prod

from tokenspeed_kernel.op_profile import OpCost


def _positive_ints(*values):
    return all(type(value) is int and value > 0 for value in values)


def _require_contract(op, metadata, inputs):
    missing = [name for name in metadata if name not in op.scalar_args]
    missing += [name for name in inputs if name not in op.inputs]
    if missing:
        raise ValueError("Missing cost metadata: " + ", ".join(missing))
    return tuple(op.inputs[name] for name in inputs)


def _element_bytes(tensor):
    count, size = prod(tensor.shape), tensor.logical_bytes
    if count <= 0 or size <= 0 or size % count:
        raise ValueError("Invalid logical tensor byte geometry")
    return size // count


def _portable_mla_compute_type(op):
    # Only a single proven leaf identifies the arithmetic engine.
    a = op.scalar_args
    engine, contract = "fp32_simt", "mla.triton_decode.fp32_simt.v1"
    if op.inputs["q"].shape[1] != 1 or a.get("selected_compute_type") != engine:
        return None
    if a.get("selected_engine_contract_id") != contract:
        return None
    for key, value in (
        ("selected_kernel_names", "triton_mla_decode_with_kvcache"),
        ("selected_solutions", "triton"),
        ("selected_compute_types", engine),
        ("selected_engine_contract_ids", contract),
    ):
        items = a.get(key)
        if not isinstance(items, (tuple, list)) or tuple(items) != (value,):
            return None
    return engine


def _projection(op, weight, output, tokens, heads, latent):
    """Value projection shared by standalone and fused MLA. The gate adds IO only."""
    if len(weight.shape) != 3 or weight.shape[:2] != (heads, latent):
        raise ValueError("MLA projected-value geometry mismatch")
    value = weight.shape[2]
    if output.shape != (tokens, heads * value):
        raise ValueError("MLA value projection boundary mismatch")
    gate = op.inputs.get("gate")
    if gate is not None and gate.shape != output.shape:
        raise ValueError("MLA projection gate geometry mismatch")
    reads = weight.logical_bytes + (gate.logical_bytes if gate is not None else 0)
    return 2 * tokens * heads * latent * value, reads


def mla_project_value_cost_v2(op):
    attention, weight = _require_contract(op, (), ("attention", "weight"))
    if len(attention.shape) != 3 or len(weight.shape) != 3:
        raise ValueError("MLA value projection requires actual headwise geometry")
    output = op.outputs["return"]
    flops, reads = _projection(op, weight, output, *attention.shape)
    reads += attention.logical_bytes
    writes = output.logical_bytes
    notes = (
        "headwise useful value projection matmul; gate nonlinearities excluded",
        "boundary input/weight/gate read and returned output write once",
        "torch.bmm or unproven selected leaf has unknown engine; storage dtype is not instruction evidence",
    )
    rule = "diagnostic_mla_project_value.v2"
    return OpCost(flops, None, reads, writes, reads + writes, rule, notes)


def _mla_lengths(a, lengths, shape, batch, width, explicit_mapping):
    """Count causal QK pairs per query, but KV reads once per original request."""
    # Registered calls infer layout. Diagnostics also validate explicit row IDs.
    layout = a["mla_layout"] if explicit_mapping else None
    if shape == (batch, width) and (not explicit_mapping or layout == "query_axis"):
        final_lengths, per_request = lengths, 1
    elif shape == (batch * width, 1) and (
        not explicit_mapping or layout == "flattened"
    ):
        final_lengths, per_request = lengths[width - 1 :: width], width
        expected = tuple(n - j for n in final_lengths for j in reversed(range(width)))
        if tuple(lengths) != expected:
            raise ValueError("Flattened MLA lengths must follow causal query order")
    else:
        raise ValueError("MLA query geometry disagrees with request mapping")
    if explicit_mapping:
        ids = tuple(i // per_request for i in range(shape[0]))
        positions = tuple(i % per_request for i in range(shape[0]))
        if ids != tuple(a["mla_row_request_ids"]) or positions != tuple(
            a["mla_row_query_positions"]
        ):
            raise ValueError("MLA logical request/query mapping mismatch")
    if any(length < width for length in final_lengths):
        raise ValueError("MLA lengths must include the complete current query block")
    kv_rows = sum(final_lengths)
    # Each request excludes the strict upper triangle of its query block.
    attended = width * kv_rows - batch * width * (width - 1) // 2
    return kv_rows, attended


def mla_decode_cost_v2(op):
    """Diagnostics supply explicit mappings. Registered calls use rectangular batches."""
    return _mla_decode_cost(op, explicit_mapping=True)


def _mla_decode_cost(op, *, explicit_mapping):
    a = op.scalar_args
    geometry = ("logical_batch", "query_width", "attention_tp_size", "dcp_size")
    mapping = ()
    if explicit_mapping:
        geometry = tuple("mla_" + key for key in geometry)
        mapping = ("mla_cache_policy", "mla_layout")
        mapping += ("mla_row_request_ids", "mla_row_query_positions")
    dims = ("kv_lora_rank", "qk_rope_head_dim")
    flags = ("window_left", "noncausal_block_size", "return_lse")
    inputs = ("q", "kv_cache", "page_table", "cache_seqlens")
    q, cache, table, sequence = _require_contract(
        op, geometry + mapping + dims + flags, inputs
    )
    batch, width, tp, dcp = (a[key] for key in geometry)
    if not explicit_mapping and not _positive_ints(batch, width, tp, dcp):
        raise ValueError("Positive actual logical and parallel geometry required")
    lengths = op.tensor_values.get("cache_seqlens")
    if lengths is None:
        raise ValueError("Actual per-call MLA visible lengths unavailable")
    if (len(q.shape), len(cache.shape), len(table.shape)) != (4, 4, 2):
        raise ValueError("MLA actual tensor geometry unavailable")
    rows, axis, heads, dim = q.shape
    latent = a["kv_lora_rank"]
    if not _positive_ints(batch, width, latent, rows, axis, heads):
        raise ValueError("MLA positive static geometry required")
    if dcp != 1 or tp < 1 or a["window_left"] != -1 or a["noncausal_block_size"] != 1:
        raise ValueError("Only rank-local full causal DCP1 MLA is modeled")
    if explicit_mapping and a["mla_cache_policy"] != "logical_request_once.v2":
        raise ValueError("Explicit logical_request_once.v2 cache policy required")
    if cache.shape[2:] != (1, dim) or dim != latent + a["qk_rope_head_dim"]:
        raise ValueError("MLA latent/tail/cache dimensions disagree")
    if len(lengths) != rows or sequence.shape != (rows,) or table.shape[0] != rows:
        raise ValueError("MLA actual metadata row count mismatch")
    page = cache.shape[1]
    capacity = table.shape[1] * page
    if any(type(n) is not int or not axis <= n <= capacity for n in lengths):
        raise ValueError("MLA visible lengths exceed the actual row/page geometry")

    shape = (rows, axis)
    kv_rows, attended = _mla_lengths(a, lengths, shape, batch, width, explicit_mapping)
    tokens = batch * width
    flops = 2 * heads * (dim + latent) * attended
    reads = q.logical_bytes + _element_bytes(cache) * dim * kv_rows
    pages = sum((length + page - 1) // page for length in lengths)
    reads += sequence.logical_bytes + _element_bytes(table) * pages

    projection = op.inputs.get("value_weight")
    output = op.outputs.get("return", op.outputs.get("return[0]"))
    if output is None:
        raise ValueError("MLA returned boundary output unavailable")
    if projection is not None:
        if a["return_lse"]:
            raise ValueError("MLA projected-value output boundary mismatch")
        extra_flops, extra_reads = _projection(
            op, projection, output, tokens, heads, latent
        )
        flops += extra_flops
        reads += extra_reads
    elif output.shape != (rows, axis, heads, latent):
        raise ValueError("MLA latent output boundary mismatch")
    writes = output.logical_bytes
    if a["return_lse"]:
        lse = op.outputs.get("return[1]")
        size = 4 * tokens * heads
        if lse is None or _element_bytes(lse) != 4 or lse.logical_bytes != size:
            raise ValueError("MLA LSE output boundary unavailable")
        writes += lse.logical_bytes
    notes = (
        "full causal DCP1; rank-local heads; useful QK and latent AV products; softmax/exp excluded",
        "logical_request_once.v2: cache union per original request across heads and query rows; metadata per actual interface row",
        "KV prologue writes and absorbed query/value projections outside this boundary are not counted twice",
        "optional enclosed value projection uses boundary IO; internal latent intermediates excluded",
        "actual selected leaf contract only; storage dtype does not identify execution engine",
        "logical IO estimate, not physical HBM traffic",
    )
    rule = "diagnostic_mla_decode.v2"
    engine = _portable_mla_compute_type(op) if projection is None else None
    return OpCost(flops, None, reads, writes, reads + writes, rule, notes, engine)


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
    """Missing FP8 scales make estimated HBM unavailable. Keep known bytes."""
    a = op.scalar_args
    if a["weight_format"] == "unquant":
        return 0, True
    if a["weight_format"] != "fp8":
        raise ValueError("Expected unquantized or block-scaled FP8 weights")
    block = a["scale_block_shape"]
    if not isinstance(block, (tuple, list)) or len(block) != 2 or min(block) <= 0:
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
    """Count local route instances for FLOPs and distinct local experts for IO."""
    fields = (*_EXPERT_FIELDS, "dcp_size", "do_finalize", "shared_projection")
    fields += ("allocated_intermediate", "logical_tokens")
    inputs = ("hidden_states", "routes", "weights", "w13", "w2")
    x, ids, weights, w13, w2 = _require_contract(op, fields, inputs)
    a = op.scalar_args
    routes = op.tensor_values.get("routes")
    if routes is None:
        raise ValueError("Actual per-call routing IDs unavailable")
    if a["route_policy"] != "global_expert_id" or a["expert_placement"] != "trivial":
        raise ValueError("Require trivial placement with global expert IDs")
    if a["enable_eplb"] or a["redundant_experts"] != 0:
        raise ValueError("Expert redundancy and EPLB are unsupported")
    if (a["zero_experts"], a["tp_size"], a["dcp_size"]) != (0, 1, 1):
        raise ValueError("Expected Z0 TP1 DCP1 expert geometry")
    if a["all_to_all"] or a["shared_projection"] or not a["do_finalize"]:
        raise ValueError("Require local finalized experts without shared fusion")

    hidden, useful = a["hidden_dim"], a["useful_intermediate"]
    allocated = a["allocated_intermediate"]
    if type(useful) is not int or not 0 < useful <= allocated:
        raise ValueError("Invalid pre-padding intermediate size")
    experts, total = a["local_experts"], a["num_experts"]
    if experts * a["ep_size"] != total or not 0 <= a["ep_rank"] < a["ep_size"]:
        raise ValueError("Invalid contiguous EP ownership")
    if len(x.shape) != 2 or x.shape[1] != hidden or len(weights.shape) != 2:
        raise ValueError("Expected grouped rows and rectangular top-k weights")
    rows, topk = weights.shape
    groups, tokens = a["group_count"], a["logical_tokens"]
    if not _positive_ints(groups) or rows != groups * tokens or x.shape[0] != rows:
        raise ValueError("Invalid group-major row geometry")
    if ids.shape != (rows * topk,) or len(routes) != rows * topk:
        raise ValueError("Route count disagrees with live row geometry")
    if w13.shape != (experts, 2 * allocated, hidden):
        raise ValueError("Expert gate/up weight geometry mismatch")
    if w2.shape != (experts, hidden, allocated):
        raise ValueError("Expert down weight geometry mismatch")
    if any(type(e) is not int or not 0 <= e < total for e in routes):
        raise ValueError("Expected real global expert IDs without placeholders")
    experts_per_group, remainder = divmod(total, groups)
    routes_per_group = topk * tokens
    if remainder or any(
        expert // experts_per_group != i // routes_per_group
        for i, expert in enumerate(routes)
    ):
        raise ValueError("Expert IDs violate group-major row mapping")

    first = a["ep_rank"] * experts
    local = [e for e in routes if first <= e < first + experts]
    unique = len(set(local))
    scales, complete_io = _scale_bytes(op, experts, hidden, allocated, unique)
    reads = x.logical_bytes + ids.logical_bytes + weights.logical_bytes + scales
    reads += (w13.logical_bytes + w2.logical_bytes) // experts * unique
    output = op.outputs.get("return")
    if output is None or output.shape != x.shape:
        raise ValueError("Expected finalized expert output matching input")
    writes = output.logical_bytes
    assumptions = (
        "gate/up/down useful matmul FLOPs count local route instances; selected weights/scales count unique local experts",
        "useful intermediate is saved from constructor before padding; allocated intermediate comes from actual weight geometry",
        "global-ID contiguous EP ownership, Z0, expert TP1, DCP1, no all-to-all, group-major live rows, finalized output",
        "logical boundary input/route metadata/output once; allocated selected weights and actual scale descriptions once",
        "activation quantization, permutation, nonlinearities, internal buffers and communication excluded; not full MoE Layer cost",
        "actual planned apply leaf recorded; private AOT/weight dtype does not prove an execution engine",
        (
            "scale descriptions complete"
            if complete_io
            else "scale descriptions unavailable; logical byte subtotal incomplete and Estimated MBU unavailable"
        ),
    )
    flops = 6 * len(local) * hidden * useful
    estimate = reads + writes if complete_io else None
    rule = "diagnostic_grouped_experts.v2"
    return OpCost(flops, None, reads, writes, estimate, rule, assumptions)


def _with_hbm_policy(cost, rule, hbm_policy):
    estimate = cost.estimated_hbm_bytes if hbm_policy == "logical_io_once" else None
    return replace(cost, rule=rule, estimated_hbm_bytes=estimate)


def mla_decode_cost(op, *, hbm_policy):
    cost = _mla_decode_cost(op, explicit_mapping=False)
    return _with_hbm_policy(cost, "mla_decode.v2", hbm_policy)


def mla_projection_cost(op, *, hbm_policy):
    cost = mla_project_value_cost_v2(op)
    return _with_hbm_policy(cost, "mla_project_value.v2", hbm_policy)


def _aliased(values, aliases):
    return values | {k: values[v] for k, v in aliases.items() if v in values}


def grouped_expert_cost(op, *, hbm_policy):
    fields = (*_EXPERT_FIELDS.values(), "logical_batch", "dcp_size", "do_finalize")
    required = ("w13", "w2", "routes", "weights")
    tensors = ("hidden_states", *(_EXPERT_INPUTS[name] for name in required))
    _require_contract(op, fields, tensors)
    a = _aliased(op.scalar_args, _EXPERT_FIELDS)
    batch, width = a["logical_batch"], a.get("query_width")
    tokens = a.get("logical_tokens")
    if tokens is None or width is not None:
        if not _positive_ints(batch, width):
            raise ValueError("Actual logical batch/query width unavailable")
        if tokens is not None and tokens != batch * width:
            raise ValueError("Token count differs from logical batch/query width")
        tokens = batch * width
    parallel = (a["tp_size"], a["ep_size"], a["dcp_size"])
    sizes = (a["hidden_dim"], a["num_experts"], a["local_experts"])
    valid_sizes = _positive_ints(batch, tokens, *sizes, *parallel)
    if type(a["ep_rank"]) is not int or not valid_sizes:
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
    values = {"routes": op.tensor_values.get(_EXPERT_INPUTS["routes"])}
    record = replace(op, inputs=inputs, scalar_args=a, tensor_values=values)
    cost = grouped_experts_cost_v2(record)
    return _with_hbm_policy(cost, "grouped_experts.v2", hbm_policy)


def register_graph_costs(registry, *, hbm_policy):
    for name, rule in (
        ("mla_decode.v2", mla_decode_cost),
        ("mla_project_value.v2", mla_projection_cost),
        ("grouped_experts.v2", grouped_expert_cost),
    ):
        registry.register(name, partial(rule, hbm_policy=hbm_policy))

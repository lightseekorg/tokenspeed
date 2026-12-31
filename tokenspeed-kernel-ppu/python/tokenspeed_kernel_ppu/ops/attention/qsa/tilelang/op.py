"""Run grouped sparse attention directly on TokenSpeed's physical cache slots."""

import logging
import os
from functools import cache, lru_cache, wraps
from importlib.util import find_spec
from pathlib import Path
from weakref import WeakKeyDictionary

import torch

# TVM links each module on its first call on each device. Keep no model or
# tensors alive, and discard the entry when its compiled attention is evicted.
_launched = WeakKeyDictionary()


class TileLangCompileError(RuntimeError):
    """A TileLang QSA specialization failed to build before its launch."""


@cache
def _configure_host_headers():
    # TVM-FFI compiles both the disk cache and the per-device launcher with the
    # host compiler. The launcher links on first use, after the JIT factory returns.
    include = Path(torch.__file__).resolve().parent / "include"
    if not (include / ".ppu_compat/compatible_wrapper.h").is_file():
        return
    paths = os.environ.get("CPLUS_INCLUDE_PATH", "")
    if str(include) not in paths.split(os.pathsep):
        os.environ["CPLUS_INCLUDE_PATH"] = os.pathsep.join(
            filter(None, (paths, str(include)))
        )


@lru_cache(maxsize=256)
def _cached_build(factory, args, device):
    from tilelang.jit.exceptions import EagerJITBuildError, JITNoBuilderError

    _configure_host_headers()
    try:
        return factory(*args), None
    except torch.cuda.OutOfMemoryError:
        raise
    except (
        AssertionError,
        ValueError,
        RuntimeError,
        FileNotFoundError,
        EagerJITBuildError,
        JITNoBuilderError,
    ) as exc:
        error = (
            f"Failed to compile PPU TileLang QSA {factory.__name__} on {device}: {exc}"
        )
        logging.getLogger(__name__).warning(error)
        return None, error


def cached_build(factory):
    """Cache a tensor-free factory (including failures) per specialization and device."""

    @wraps(factory)
    def build(*args, device):
        kernel, error = _cached_build(factory, args, device)
        if error is not None:
            raise TileLangCompileError(error)
        return kernel

    return build


@cached_build
def _build_attention(heads, kv_heads, dim, width, scale, dtype, cfg, wide, q_dtype):
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.attention_kernel import (
        sparse_qsa_attention,
    )

    return sparse_qsa_attention(
        heads,
        kv_heads,
        dim,
        width,
        scale,
        dtype,
        block_q=cfg.block_q,
        stages=cfg.stages,
        block_n=cfg.block_n,
        threads=cfg.threads,
        num_splits=cfg.num_splits,
        int64_kv_addr=wide,
        q_dtype=q_dtype,
    )


def _attention_kernel(q, k, width, scale, config):
    pool, kv_heads, dim = k.shape
    return _build_attention(
        q.shape[1],
        kv_heads,
        dim,
        width,
        scale,
        k.dtype,
        config,
        pool * kv_heads * dim > 2**31 - 1,
        q.dtype,
        device=q.device,
    )


def attention(
    q,
    k,
    v,
    slots,
    *,
    scale,
    queries_per_req,
    batches,
    zeroed_state,
    prefill_metadata=None,
):
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.attention_kernel import (
        split_buffers,
    )
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.heuristics import (
        get_optimal_configs,
    )
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.prepare_indices import (
        prepare_slots,
    )

    rows, width = slots.shape
    heads, dim = q.shape[1:]
    pool, kv_heads = k.shape[:2]
    if not rows or not width:
        return q.new_zeros(q.shape, dtype=torch.bfloat16)
    config = get_optimal_configs(
        heads,
        kv_heads,
        rows,
        k.dtype,
        queries_per_req=queries_per_req,
        slot_width=width,
    )
    kernel = _attention_kernel(q, k, width, scale, config)
    q = q.contiguous()
    if q.data_ptr() % 16:
        # A contiguous slice can start inside a 16-byte vector load.
        q = q.clone()
    if slots.dtype == torch.int64:
        slots = torch.where((slots > 0) & (slots < pool), slots, -1).int()
    slots, masks, counts = prepare_slots(
        slots.contiguous(), pool, config.block_q, batches, prefill_metadata
    )
    partials = split_buffers(
        rows,
        heads,
        kv_heads,
        dim,
        config.block_q,
        config.num_splits,
        q.device,
        zeroed_state=zeroed_state,
    )
    out = q.new_empty(q.shape, dtype=torch.bfloat16)
    kernel(q, k, v, slots, masks, counts, *partials, out)
    return out


def warmup_variant(
    q,
    k,
    v,
    slots,
    *,
    config,
    scale,
    queries_per_req,
    batches,
    zeroed_state,
    prefill_metadata,
):
    """Build and link a selected decode variant once per device and prepare kernel."""
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.prepare_indices import (
        build_prepare,
    )

    rows = batches * queries_per_req
    pool = k.shape[0]
    compiled = _attention_kernel(q, k, slots.shape[1], scale, config)
    prepare = (
        build_prepare(
            slots, pool, config.block_q, batches, prefill_metadata, num_queries=rows
        )
        if config.block_q > 1
        else pool
    )
    launches = _launched.setdefault(compiled, set())
    key = q.device, prepare
    if key in launches:
        return
    if rows > q.shape[0]:
        # Link larger single-query variants from one dummy row.
        q = q[:1].expand(rows, -1, -1)
        slots = slots[:1].expand(rows, -1)
    attention(
        q,
        k,
        v,
        slots,
        scale=scale,
        queries_per_req=queries_per_req,
        batches=batches,
        prefill_metadata=prefill_metadata,
        zeroed_state=zeroed_state,
    )
    launches.add(key)


def warmup_decode(
    inputs,
    query_width,
    sparse_metadata,
    scales,
    solution,
    override,
    *,
    warmup_bounds,
    sparse_override,
    zeroed_state,
    select_kernel,
):
    bounds = warmup_bounds()
    if bounds is None:
        return
    forced = sparse_override(override)
    if forced not in (None, "ppu", "ppu_tilelang_sparse_qsa"):
        return

    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.heuristics import (
        decode_variants,
    )

    q, k, v, slots = inputs
    scale, k_scale, v_scale = scales
    for batch, cfg in decode_variants(
        q,
        k,
        slots,
        max_batch=bounds[0],
        query_width=query_width,
    ):
        rows = batch * query_width
        probe = q[:rows]
        selected = slots[:rows]
        kernel = select_kernel(
            probe,
            k,
            v,
            selected,
            max_seqlen_q=query_width,
            k_scale=k_scale,
            v_scale=v_scale,
            sparse_metadata=sparse_metadata,
            override=override,
            solution=solution,
            scale=scale,
        )
        if kernel.name != "ppu_tilelang_sparse_qsa":
            continue
        try:
            warmup_variant(
                probe,
                k,
                v,
                selected,
                config=cfg,
                scale=scale,
                queries_per_req=query_width,
                batches=batch,
                prefill_metadata=sparse_metadata,
                zeroed_state=zeroed_state,
            )
        except TileLangCompileError:
            if forced is not None:
                raise


def run_sparse_attention(
    q,
    k_cache,
    v_cache,
    selected_slots,
    *,
    scale,
    max_seqlen_q,
    metadata_capacity_rows,
    k_scale,
    v_scale,
    zeroed_state,
    flash_attention,
    allow_compile_fallback,
    q_scale=None,
    sparse_metadata=None,
):
    """Attend to unions of physical cache slots."""
    if q_scale is not None:
        scale *= q_scale
    batches = (
        len(sparse_metadata.query_start_loc) - 1
        if sparse_metadata is not None
        else q.shape[0] // (max_seqlen_q or 1)
    )
    try:
        return attention(
            q,
            k_cache,
            v_cache,
            selected_slots,
            scale=scale,
            queries_per_req=max_seqlen_q,
            batches=batches,
            prefill_metadata=sparse_metadata,
            zeroed_state=zeroed_state,
        )
    except TileLangCompileError:
        if not allow_compile_fallback or find_spec("flash_attn_interface") is None:
            raise
        return flash_attention(
            q,
            k_cache,
            v_cache,
            selected_slots,
            scale=scale,
            max_seqlen_q=max_seqlen_q,
            metadata_capacity_rows=metadata_capacity_rows,
            k_scale=k_scale,
            v_scale=v_scale,
        )

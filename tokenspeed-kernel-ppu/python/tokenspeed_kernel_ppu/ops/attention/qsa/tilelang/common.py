# Adapted from SGLang (Apache-2.0).
"""Shared constants and PPU1.5 TileLang target detection for QSA kernels."""

from __future__ import annotations

import importlib
from functools import lru_cache

import torch

_SMEM_ALIGN = 128
MAX_SLOTS = (1 << 31) - 1  # num_slots is a signed int32 kernel argument.
_PPU_EMITTER_MODULE = "tilelang.ppu.intrinsics.macro.mma_macro_generator"


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def can_group_blocks(metadata, indices, num_slots):
    """Whether a physical page can be mapped as complete indexer blocks."""
    if metadata is None or metadata.block_size <= 1:
        return False
    size, budget = metadata.block_size, metadata.selected_blocks.shape[1]
    return (
        budget > 0
        and indices.shape[1] == budget * size + size - 1
        and metadata.page_size % size == 0
        and num_slots % size == 0
        and all(
            tensor.device == indices.device
            for tensor in (
                metadata.selected_blocks,
                metadata.query_positions,
                metadata.token_to_request,
                metadata.block_table,
            )
        )
    )


@lru_cache(maxsize=1)
def _get_ppu_backend():
    """Detect the PPU TileLang backend lazily on first use."""
    try:
        native = importlib.import_module(_PPU_EMITTER_MODULE)
    except ModuleNotFoundError as error:
        if error.name not in (
            "tilelang",
            "tilelang.ppu",
            "tilelang.ppu.intrinsics",
            "tilelang.ppu.intrinsics.macro",
            _PPU_EMITTER_MODULE,
        ):
            raise
        return {}, None

    from tilelang import tvm

    if (
        not torch.cuda.is_available()
        or tvm.get_global_func("device_api.ppu", allow_missing=True) is None
    ):
        return {}, None
    device = tvm.device(19, torch.cuda.current_device())
    if not device.exist:
        return {}, None

    from tilelang.contrib import hgcc

    version = {"8.0": "1.0", "8.9": "1.5"}.get(
        device.compute_version, device.compute_version
    )
    target = {"kind": "ppu", "arch": hgcc.get_target_arch(version)}
    return target, native.PPUTensorCoreIntrinEmitter


def is_available() -> bool:
    """Whether this process can compile and run PPU 1.5 TileLang QSA kernels."""
    target, emitter = _get_ppu_backend()
    return (
        emitter is not None
        and target.get("kind") == "ppu"
        and target.get("arch") == "ppu_15"
    )

"""Shared MXFP4 intermediate layout and stage-two input operations."""

from dataclasses import dataclass

from lib.tal.host_device import host_device
from tokenspeed_kernel._triton import gl as l
from tokenspeed_kernel._triton import gluon as g


@dataclass(frozen=True)
class _MxFp4ActivationLayout:
    __triton_builtin__ = True
    cache_key = "MxFp4ActivationLayout-v1"

    @host_device
    def ValueBytes(self, rows, inter_dim):
        return rows * inter_dim // 2

    @host_device
    def PaddedScaleRows(self, rows):
        return ((rows + 255) // 256) * 256

    @host_device
    def ScaleCols(self, inter_dim):
        return ((inter_dim // 32 + 7) // 8) * 8

    @host_device
    def ScaleBytes(self, rows, inter_dim):
        return self.PaddedScaleRows(rows) * self.ScaleCols(inter_dim)

    @host_device
    def ScaleOffset(self, row, col, scale_cols):
        return row * scale_cols + col


MxFp4ActivationLayout = _MxFp4ActivationLayout()


from typing import NamedTuple

from lib.gemm.rocm.intrinsics import (
    BufferResource,
    _resource_content,
    llvm_amdgcn_raw_buffer_load_v4i32,
)
from lib.moe.rocm.memory_ops import _load_vector4, _store_vector4
from lib.moe.rocm.ops.stage1_accumulator_lds import (
    StoreStage1AccumulatorLds2D,
    StoreStage1AccumulatorLdsM64,
)
from lib.moe.rocm.quantization import AiterMxFp4Quantization, QuantizeMxFp4
from lib.tal.device import DeviceTemplate, device_method
from lib.tal.tensor_ops import group_gather, group_max


class Quantized(NamedTuple):
    value: object
    scale: object


class MxFp4ActivationQuantizer(DeviceTemplate):
    def __init__(self, Config):
        self._key = Config.cache_key
        self.Config = Config
        self.kRowsPerTile, self.kTileCols = Config.kGroupM, Config.kStage1GroupN
        self.kInputFragments = (
            self.kRowsPerTile * self.kTileCols // (Config.kNumWarps * 64) // 4
        )
        self.kWaveM64 = getattr(Config, "kStage1WaveM64", False)
        self.kQuantizeShmWords = self.kRowsPerTile * self.kTileCols

    @device_method
    def StoreAccumulator(self, shm, h, wid, wtid):
        if self.kWaveM64:
            StoreStage1AccumulatorLdsM64(
                shm, h, wid, wtid, self.kTileCols, self.Config.kNumWarps
            )
        else:
            StoreStage1AccumulatorLds2D(
                shm,
                h,
                wid,
                wtid,
                self.kRowsPerTile,
                self.kTileCols,
                self.Config.kStage1WarpsM,
                self.Config.kStage1WarpsN,
            )

    @device_method
    def Quantize(self, shm, row, col_lane):
        value = _load_vector4(shm + row * self.kTileCols + col_lane * 4)
        max_abs = AiterMxFp4Quantization.MaximumAbs(value)
        max_abs = group_max(max_abs, 8)
        packed, scale = QuantizeMxFp4((value,), max_abs, AiterMxFp4Quantization, 1)
        return Quantized(packed[0], scale)

    @device_method
    def Store(
        self,
        workspace,
        value_base,
        scale_base,
        value_row,
        scale_row,
        tile_n,
        col_lane,
        inter_dim,
        scale_cols,
        quantized,
        kStoreScope: l.constexpr = BufferResource.kNone,
        valid=True,
    ):
        col_local = col_lane * 4
        value_offset = (
            value_row * (inter_dim // 2)
            + tile_n * (self.kTileCols // 2)
            + col_local // 2
        )
        partner = group_gather(quantized.value.to(l.uint32), col_lane ^ 1, 4)
        packed = quantized.value.to(l.uint32) | (partner << 16)
        BufferResource.StoreU32(
            workspace,
            value_offset,
            value_base,
            packed,
            kStoreScope | BufferResource.kNTBit,
            valid & ((col_lane & 1) == 0),
        )
        scale0 = group_gather(quantized.scale, 0, 32)
        scale1 = group_gather(quantized.scale, 8, 32)
        scale2 = group_gather(quantized.scale, 16, 32)
        scale3 = group_gather(quantized.scale, 24, 32)
        packed = scale0 | (scale1 << 8) | (scale2 << 16) | (scale3 << 24)
        scale_col = tile_n * (self.kTileCols // 32) + (col_lane // 32) * 4
        scale_offset = MxFp4ActivationLayout.ScaleOffset(
            scale_row, scale_col, scale_cols
        )
        BufferResource.StoreU32(
            workspace,
            scale_offset,
            scale_base,
            packed,
            kStoreScope,
            valid & ((col_lane & 31) == 0),
        )


class Stage2Prefetch(NamedTuple):
    value: object
    scale: object


class MxFp4InputRegs(NamedTuple):
    x: object
    scale: object


class MxFp4Stage2Input(DeviceTemplate):
    def __init__(self, Config, InputRegs=MxFp4InputRegs, *, pair_scales=False):
        self._key = (Config.cache_key, pair_scales)
        self.kPairScales = pair_scales
        self.InputRegs = InputRegs
        self.kRowsPerTile, self.kGroupDim = Config.kStage2GroupM, Config.kGroupDim
        self.kVectorsPerRow = (self.kGroupDim // 2) // 16
        self.kScaleCols = MxFp4ActivationLayout.ScaleCols(Config.kInterDim)
        self.kLdsStages, self.kLdsVectorsPerRow, self.kInvalidValueOffset = (
            2,
            16,
            0xFFFFFFF0,
        )
        self.kInputShmWords = (
            self.kLdsStages * self.kRowsPerTile * self.kLdsVectorsPerRow * 4
        )

    @device_method
    def LoadTile(
        self,
        workspace,
        value_voffset,
        value_soffset,
        scale_voffset,
        scale_soffset,
        tile_k,
        valid,
        wtid,
        kAux: l.constexpr = BufferResource.kNone,
    ):
        value_offset = l.where(
            valid,
            value_voffset + tile_k * self.kGroupDim // 2,
            self.kInvalidValueOffset,
        )
        value = llvm_amdgcn_raw_buffer_load_v4i32(
            _resource_content(workspace), value_offset, value_soffset, kAux
        )
        return Stage2Prefetch(
            value,
            self.LoadScaleWord(
                workspace, scale_voffset, scale_soffset, tile_k, wtid, kAux
            ),
        )

    @device_method
    def StoreLds(self, shm, value, stage, tid):
        row = tid // self.kVectorsPerRow
        vector = tid % self.kVectorsPerRow
        _store_vector4(
            shm
            + (
                (stage * self.kRowsPerTile + row) * self.kLdsVectorsPerRow
                + (vector ^ (row & 15))
            )
            * 4,
            value,
        )

    @device_method
    def ReadLds(self, shm, stage, scale, wtid):
        x = ()
        for row_group in l.static_range(2):
            for k128 in l.static_range(2):
                row = wtid % 16 + row_group * 16
                vector = wtid // 16 + k128 * 4
                x += (
                    _load_vector4(
                        shm
                        + (
                            (stage * self.kRowsPerTile + row) * self.kLdsVectorsPerRow
                            + (vector ^ (row & 15))
                        )
                        * 4
                    ),
                )
        return MxFp4InputRegs(x, (scale,))

    @device_method
    def LoadScaleWord(
        self, workspace, scale_voffset, scale_soffset, tile_k, wtid, kAux: l.constexpr
    ):
        load_row = wtid & 31
        load_col = tile_k * 8 + (wtid >> 5) * 4
        loaded = BufferResource.LoadU32(
            workspace,
            scale_voffset + load_row * self.kScaleCols + load_col,
            scale_soffset,
            kAux,
        )
        if not self.kPairScales:
            row16 = wtid & 15
            scale4 = wtid >> 4
            shift = scale4 * 8
            return (
                ((group_gather(loaded, row16, 64) >> shift) & 0xFF)
                | (((group_gather(loaded, row16 + 16, 64) >> shift) & 0xFF) << 8)
                | (((group_gather(loaded, row16 + 32, 64) >> shift) & 0xFF) << 16)
                | (((group_gather(loaded, row16 + 48, 64) >> shift) & 0xFF) << 24)
            )

        # For each row modulo 16, transpose four lanes of four scale bytes.
        # Exchange halfwords across K groups, then bytes across row groups.
        peer = group_gather(loaded, wtid ^ 32, 64)
        pairs = l.where(
            (wtid & 32) == 0,
            (loaded & 0xFFFF) | (peer << 16),
            (peer >> 16) | (loaded & 0xFFFF0000),
        )
        other = group_gather(pairs, wtid ^ 16, 64)
        return l.where(
            (wtid & 16) == 0,
            (pairs & 0x00FF00FF) | ((other & 0x00FF00FF) << 8),
            ((other >> 8) & 0x00FF00FF) | (pairs & 0xFF00FF00),
        )

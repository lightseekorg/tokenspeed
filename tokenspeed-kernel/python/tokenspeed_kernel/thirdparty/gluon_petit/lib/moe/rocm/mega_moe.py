"""Native MegaMoE solution registry, launch validation, and input quantizer."""

from dataclasses import dataclass
from functools import cache

import torch
from lib.moe.rocm.fused_moe import (
    FusedMoESolutionId,
    IsGfx950,
    MegaMoEProducerGeometry,
    MegaMoETileShape,
    kFusedMoEErrorInvalidArgument,
    kFusedMoEErrorInvalidSolution,
    kFusedMoEErrorUnsupported,
)
from lib.moe.rocm.mega_moe.mega_moe_two_stage_kernel import (
    MegaMoECombine,
    MegaMoECombineKernel,
    MegaMoEStage1,
    MegaMoEStage2,
    MegaMoETwoStageCommComputeKernel,
    raw_lds_attrs,
)
from lib.moe.rocm.mega_moe.workspace import MegaMoEWorkspace
from lib.moe.rocm.mega_moe_config_selector import (
    MegaMoEConfigSelector,
    MegaMoEStage1M64W4Config,
    MegaMoEStage1M64W8Config,
    kMegaMoETwoStageMxFp4ClampedSiluSolutionId,
    kMegaMoETwoStageMxFp4KimiSituSolutionId,
    kMegaMoETwoStageMxFp4SiluSolutionId,
    kMegaMoETwoStageMxFp4SolutionId,
)
from lib.moe.rocm.quantization import MxFp4Scale, NativeMxFp4Quantization
from tokenspeed_kernel._triton import gl as l
from tokenspeed_kernel._triton import gluon as g


@dataclass
class MegaMoEParams:
    out: object
    output_row_stride: int
    w13: object
    w2: object
    scales_w13: object
    scales_w2: object
    input_tokens: object
    input_topk_ids: object
    input_topk_weights: object
    num_tokens: int
    hidden_size: int
    inter_dim: int
    w13_bias: object
    w2_bias: object
    workspace: object
    rank: int
    # If False, the combine copies each token's routes unsummed into out's
    # [topk, hidden] rows.
    reduce_routes: bool
    stream: object = None


_live_rows_pairs: dict[torch.device, torch.Tensor] = {}


def MegaMoELiveRows(device):
    """Return the int32 (live, padded) pair every launch on ``device`` reads.

    Created as (1, 1) on first use and shared by every caller, so it keeps its
    address for captured graphs. A launch routes only its first
    ``num_tokens * live // padded`` rows; a padded graph replay writes its
    counts before the replay and (1, 1) after it.

    The first use must not be inside a CUDA graph capture: there the (1, 1)
    fill is only recorded, so every launch outside that graph would read
    uninitialized counts (an eager launch after the capture then dispatches
    an arbitrary row count and faults). The workspace build creates the pair
    eagerly; a first use under capture raises instead.
    """
    device = torch.device(device)
    if device.index is None:
        device = torch.device(device.type, torch.cuda.current_device())
    pair = _live_rows_pairs.get(device)
    if pair is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "MegaMoE live-row pair first requested inside a CUDA graph "
                "capture, where its (1, 1) initialization would only run on "
                "replay; create it before capturing (MegaMoELiveRows, which "
                "the workspace build calls)"
            )
        pair = torch.ones(2, dtype=torch.int32, device=device)
        _live_rows_pairs[device] = pair
    return pair


@dataclass(frozen=True)
class MegaMoEWorkspaceInfo:
    barrier_record_bytes: int
    rank_sym_buffer_base: int
    rank_slot_bytes: int
    local_offset: int
    local_bytes: int
    input_tokens_offset: int
    input_topk_expert_id_offset: int
    input_topk_expert_weight_offset: int
    input_token_bytes: int
    max_tokens_per_rank: int
    num_ranks: int
    num_experts: int
    topk: int
    hidden_size: int
    compute_hidden_size: int
    act_dtype: object


@cache
def _MegaMoESolutions():
    entries = []

    def register(base, ranks, experts, topk, hidden, inter, producers):
        for producer in producers:
            solution = base.WithMegaMoEConfig(
                ranks, experts, topk, hidden, inter, producer, MegaMoETileShape.kN256
            )
            entries.append(solution.Repr())

    P = MegaMoEProducerGeometry
    register(
        kMegaMoETwoStageMxFp4KimiSituSolutionId, 8, 896, 16, 3584, 3072, (P.kCta56,)
    )
    for ranks in (2, 4, 8):
        register(kMegaMoETwoStageMxFp4SolutionId, ranks, 32, 4, 2880, 3072, (P.kCta56,))
    register(
        kMegaMoETwoStageMxFp4SolutionId,
        8,
        128,
        4,
        2880,
        3072,
        (P.kCta56, P.kCta64, P.kCta128),
    )
    register(
        kMegaMoETwoStageMxFp4SiluSolutionId,
        8,
        256,
        8,
        7168,
        2048,
        (P.kCta56, P.kCta128, P.kCta192),
    )
    register(
        kMegaMoETwoStageMxFp4SiluSolutionId,
        8,
        384,
        6,
        7168,
        3072,
        (P.kCta56, P.kCta192),
    )
    register(
        kMegaMoETwoStageMxFp4SiluSolutionId,
        8,
        256,
        8,
        4096,
        4096,
        (P.kCta56, P.kCta128, P.kCta192),
    )
    for ranks in (4, 8):
        for experts, topk in ((384, 6), (128, 3)):
            register(
                kMegaMoETwoStageMxFp4ClampedSiluSolutionId,
                ranks,
                experts,
                topk,
                5120,
                2560,
                (P.kCta56, P.kCta64, P.kCta128, P.kCta192),
            )
    return frozenset(entries)


class MegaMoESolutionAdapter:
    def __init__(self, solution):
        self.Config = MegaMoEConfigSelector(solution)
        self.Workspace = MegaMoEWorkspace(self.Config)

    @cache
    def Kernels(self, external, m64, w8, reduce_routes):
        Config = self.Config
        SelectedStage1 = (
            MegaMoEStage1M64W8Config(Config)
            if w8
            else MegaMoEStage1M64W4Config(Config) if m64 else Config
        )
        return (
            MegaMoETwoStageCommComputeKernel(SelectedStage1, external),
            # EP4 Flash benefits on M32, but some M64 prefill routes regress.
            # Reuse the existing tile choice so warmup covers both paths.
            MegaMoETwoStageCommComputeKernel(
                Config,
                external,
                pair_scales=not m64
                and Config.kNumRanks == 4
                and Config.kNumExperts == 384,
            ),
            MegaMoECombineKernel(Config, reduce_routes),
        )

    def GetWorkspaceInfo(self, rank):
        W, C = self.Workspace, self.Config
        # Heap offsets are 64-bit; the local area's helpers count from its start.
        return MegaMoEWorkspaceInfo(
            W.kXGpuBarrierRecordBytes,
            W.kRankSymBufferBase,
            W.kSlotStride,
            W.kLocalOffsetBase,
            W.kLocalBytes,
            W.kLocalOffsetBase + W.InputTokensOffset(),
            W.kLocalOffsetBase + W.InputTokenTopKExpertIDOffset(),
            W.kLocalOffsetBase + W.InputTokenTopKExpertWeightOffset(),
            C.kInputTokenBytes,
            C.kMaxTokensPerRank,
            C.kNumRanks,
            C.kNumExperts,
            C.kTopK,
            C.kHiddenSize,
            C.kComputeHiddenSize,
            C.kActDType,
        )

    def Stage1Tile(self, num_tokens):
        """Return the stage-1 tile flags ``(m64, w8)`` for a per-rank count."""
        C = self.Config
        return num_tokens >= C.kM64MinTokens, num_tokens >= C.kM64W8MinTokens

    def Invoke(self, params, compile_only):
        """Launch the three kernels, or with ``compile_only`` only compile them.

        ``compile_only`` builds exactly the specializations a launch with the
        same params would (tile, producer geometry, rank, Triton's integer
        classes of ``num_tokens``) and launches nothing, so it is not a
        collective and may run on one rank alone.
        """
        C, p = self.Config, params
        external_input_count = sum(
            x is not None
            for x in (p.input_tokens, p.input_topk_ids, p.input_topk_weights)
        )
        if (
            (p.num_tokens != 0 and p.out is None)
            or any(
                x is None for x in (p.w13, p.w2, p.scales_w13, p.scales_w2, p.workspace)
            )
            or p.hidden_size != C.kComputeHiddenSize
            or p.output_row_stride not in (C.kHiddenSize, C.kComputeHiddenSize)
            or p.inter_dim != C.kInterDim
            or external_input_count not in (0, 3)
        ):
            return kFusedMoEErrorInvalidArgument
        stage1, stage2, combine = self.Kernels(
            external_input_count == 3, *self.Stage1Tile(p.num_tokens), p.reduce_routes
        )
        from lib.streams import native_stream

        def Launch(kernel, grid):
            return kernel.warmup if compile_only else kernel[grid]

        live_rows = MegaMoELiveRows(p.workspace.device)

        def Grid(blocks):
            # warmup() takes the grid as a keyword; a launch takes it above.
            return {"grid": blocks} if compile_only else {}

        with torch.cuda.stream(native_stream(p.stream, p.workspace.device)):
            Launch(MegaMoEStage1, (C.kNumSMs,))(
                p.w13,
                p.scales_w13,
                p.num_tokens,
                p.w13_bias,
                p.workspace,
                p.rank,
                p.input_tokens,
                p.input_topk_ids,
                p.input_topk_weights,
                live_rows,
                stage1,
                num_warps=stage1.kNumWarps,
                enable_fp_fusion=False,
                llvm_fn_attrs=raw_lds_attrs(stage1),
                **Grid((C.kNumSMs,)),
            )
            Launch(MegaMoEStage2, (stage2.kStage2GridBlocks,))(
                p.w2,
                p.scales_w2,
                p.w2_bias,
                p.workspace,
                p.rank,
                stage2,
                num_warps=stage2.kNumWarps,
                enable_fp_fusion=False,
                llvm_fn_attrs=raw_lds_attrs(stage2),
                **Grid((stage2.kStage2GridBlocks,)),
            )
            Launch(MegaMoECombine, (combine.kNumSMs,))(
                p.out,
                p.num_tokens,
                p.output_row_stride,
                p.workspace,
                p.rank,
                live_rows,
                combine,
                num_warps=combine.kNumWarps,
                enable_fp_fusion=False,
                **Grid((combine.kNumSMs,)),
            )
        return 0


@cache
def _MegaMoESolution(solution_id):
    """Return the adapter for a registered solution at its encoded token capacity.

    The registry holds solutions without a capacity. Returns None for an
    unregistered solution or one that encodes no capacity; raises
    MegaMoEWorkspaceTooLarge when an area the capacity's workspace addresses
    through one buffer resource reaches 2^32 bytes.
    """
    solution = FusedMoESolutionId.FromRepr(solution_id)
    registered = solution.WithMaxTokensPerRank(0).Repr() in _MegaMoESolutions()
    if not registered or solution.MaxTokensPerRank() == 0:
        return None
    return MegaMoESolutionAdapter(solution)


def MegaMoECompute(params, solution_id, compile_only):
    """Launch MegaMoE, or with ``compile_only`` compile its kernels only."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        return kFusedMoEErrorInvalidSolution
    if not IsGfx950(params.stream, params.workspace.device):
        return kFusedMoEErrorUnsupported
    return adapter.Invoke(params, compile_only)


def MegaMoEStage1Tile(solution_id, num_tokens):
    """Name the stage-1 tile one rank launches for ``num_tokens`` rows."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    m64, w8 = adapter.Stage1Tile(int(num_tokens))
    return "m64_w8" if w8 else "m64_w4" if m64 else "m32"


def GetMegaMoEWorkspaceInfo(rank, solution_id):
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.GetWorkspaceInfo(rank)


@g.jit
def MegaMoEQuantizeMxFp4Kernel(input, output, groups_per_row, input_row_stride):
    groups_per_row = (l.full((), 0, l.uint32) + groups_per_row).to(l.uint32)
    input_row_stride = (l.full((), 0, l.uint32) + input_row_stride).to(l.uint32)
    # Each lane owns one 32-element quantization group, as in the original
    # thread implementation. The trailing dimension stays in lane registers.
    layout: l.constexpr = l.BlockedLayout([1, 4], [64, 1], [1, 1], [1, 0])
    lane = l.arange(0, 64, layout=l.SliceLayout(1, layout))
    word = l.arange(0, 4, layout=l.SliceLayout(0, layout))
    group_col = l.program_id(0) * 64 + lane
    row = l.program_id(1)
    scale_row_stride = (groups_per_row + 15) & 0xFFFFFFF0
    value_row_bytes = groups_per_row * 16
    row_output = output + row * (value_row_bytes + scale_row_stride)
    row_input = (input + row * input_row_stride).to(l.pointer_type(l.uint32))
    valid = group_col < groups_per_row
    values = ()
    for chunk in l.static_range(4):
        packed = l.load(
            row_input + group_col[:, None] * 16 + chunk * 4 + word[None, :],
            mask=valid[:, None],
            other=0,
        )
        even, odd = l.split(packed.reshape([64, 2, 2]))
        x, z = l.split(even)
        y, w = l.split(odd)
        words = (
            l.convert_layout(x, l.SliceLayout(1, layout)),
            l.convert_layout(y, l.SliceLayout(1, layout)),
            l.convert_layout(z, l.SliceLayout(1, layout)),
            l.convert_layout(w, l.SliceLayout(1, layout)),
        )
        pairs = ()
        for i in l.static_range(4):
            pairs += (
                (
                    (words[i] << 16).to(l.float32, bitcast=True),
                    (words[i] & 0xFFFF0000).to(l.float32, bitcast=True),
                ),
            )
        values += (
            (pairs[0][0], pairs[0][1], pairs[1][0], pairs[1][1]),
            (pairs[2][0], pairs[2][1], pairs[3][0], pairs[3][1]),
        )
    max_abs = l.full([64], 0.0, l.float32, l.SliceLayout(1, layout))
    for vector in l.static_range(8):
        max_abs = l.maximum(max_abs, NativeMxFp4Quantization.MaximumAbs(values[vector]))
    required_bits = (max_abs * (1.0 / 6.0)).to(l.uint32, bitcast=True)
    scale_byte = (required_bits >> 23) & 0xFF
    scale_byte += ((scale_byte < 0xFF) & ((required_bits & 0x7FFFFF) != 0)).to(l.uint32)
    scale_byte = l.where(max_abs == 0, 0, scale_byte)
    # A unit scale avoids division by zero for empty groups; their packed
    # representation and scale byte are explicitly zeroed below.
    scale_bits = l.where(max_abs == 0, 127, scale_byte) << 23
    scale = MxFp4Scale(scale_byte, scale_bits.to(l.float32, bitcast=True))
    packed = NativeMxFp4Quantization.Pack(values, scale, 8)
    result = l.join(l.join(packed[0], packed[2]), l.join(packed[1], packed[3]))
    result = l.convert_layout(result.reshape([64, 4]), layout)
    result = l.where((max_abs != 0)[:, None], result, 0)
    l.store(
        row_output.to(l.pointer_type(l.uint32))
        + group_col[:, None] * 4
        + word[None, :],
        result,
        mask=valid[:, None],
    )
    l.store(
        row_output + value_row_bytes + group_col,
        scale_byte,
        mask=group_col < scale_row_stride,
    )


def MegaMoEQuantizeMxFp4(input, output, rows, cols, input_row_stride, stream=None):
    if (
        cols == 0
        or cols % 32
        or input_row_stride < cols
        or input_row_stride % 8
        or (rows and (input is None or output is None))
    ):
        return kFusedMoEErrorInvalidArgument
    if rows == 0:
        return 0
    if not IsGfx950(stream, input.device):
        return kFusedMoEErrorUnsupported
    import torch
    from lib.streams import native_stream

    with torch.cuda.stream(native_stream(stream, input.device)):
        MegaMoEQuantizeMxFp4Kernel[((cols // 32 + 63) // 64, rows)](
            input,
            output,
            cols // 32,
            input_row_stride,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return 0

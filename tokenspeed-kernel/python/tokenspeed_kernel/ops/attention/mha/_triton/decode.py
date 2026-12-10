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

import math

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.warmup import kernel_launcher, register_triton_warmup


@triton.jit
def tanh(x):
    # Tanh is just a scaled sigmoid
    return 2 * tl.sigmoid(2 * x) - 1


# Folded decode: one program per (request, KV head, key split) attends every
# query row of the request, so a request's keys are read once per KV head
# rather than once per query row. Keys are split until the stage-1 grid has
# ``programs_per_cu`` (see ``_folded_tiles``) programs per compute unit, at
# most this many splits. CDNA5 merges every split in one pass, so a short
# batch splits its keys further.
_FOLDED_MAX_KV_SPLITS = 16
_FOLDED_MAX_KV_SPLITS_CDNA5 = 64
# On CDNA5, a stage-1 grid of the K3.1 DSpark draft's KV groups (six 64-dim
# query heads per KV head) that passes ``programs_per_cu`` programs per compute
# unit asks for four waves per SIMD, so its last partial round overlaps the
# first (48 requests x 6 rows: 27.9 -> 24.2 us, 24 requests: 19.6 -> 16.1 us).
_FOLDED_OVERFLOW_WAVES_PER_EU_CDNA5 = 4
# Those grids at most this many splits (two key tiles or more a split) map keys
# without the window-sink selects and pipeline three stages deep (48 requests
# x 6 rows: 19.3 -> 17.1 us, 16 x 6: 10.3 -> 8.9 us, 8 x 8: 7.3 -> 6.7 us);
# one-tile splits keep two stages, which three would slow.
_FOLDED_DEEP_MAX_KV_SPLITS_CDNA5 = 32
_FOLDED_DEEP_NUM_STAGES_CDNA5 = 3
# Grids of at most this many splits, each program walking several 64-key
# tiles of the draft's window, take gfx1250's Gluon stage 1, which gathers
# every tile's keys by TDM ahead of the compute: the same partials, bit for
# bit (K3.1 drafter on MI455X, in-step stage 1 a call: c48's 6 splits
# 20.6-21.1 -> 14.8-15.3 us, c32's 16 splits 10.4-11.2 -> 9.3-9.6 us; at 32
# and 64 splits Triton's single-tile programs were faster).
_FOLDED_GLUON_MAX_KV_SPLITS_CDNA5 = 16


@triton.jit(do_not_specialize=["kv_splits"])
def _fwd_folded_kernel_stage1(
    Q,
    K_Buffer,
    V_Buffer,
    sm_scale_log2,
    page_table,
    cache_seqlens,
    Att_Out,
    Att_Lse,
    kv_splits,
    stride_qbs,
    stride_qh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    stride_buf_kp,
    stride_buf_vp,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    stride_lse_b,
    stride_lse_h,
    page_table_stride_b,
    PAGE_SIZE: tl.constexpr,
    MAX_SEQLEN_Q: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    WINDOW_SINK: tl.constexpr,
    kv_group_num: tl.constexpr,
    ROW_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    logit_cap: tl.constexpr,
    Lk: tl.constexpr,
    Lv: tl.constexpr,
    SINK_FREE: tl.constexpr = False,
):
    """Partial attention of one key split for a block of ``BLOCK_M`` folded
    rows ``(query position, head of the KV group)`` of one request.

    Query position ``t`` of ``MAX_SEQLEN_Q`` sees the request's first
    ``seq_len - (MAX_SEQLEN_Q - 1 - t)`` keys (the last ``WINDOW_LEFT + 1`` of
    them under a sliding window). Writes each row's normalized partial and its
    base-2 log-sum-exp, ``-inf`` for a row that sees no key of the split.
    ``SINK_FREE`` (``WINDOW_SINK`` 0) maps keys without the sink selects and
    loads each tile's values with its keys; the values are the same.
    """
    cur_batch = tl.program_id(0)
    cur_kv_head = tl.program_id(1) // ROW_BLOCKS
    row_block = tl.program_id(1) % ROW_BLOCKS
    split_kv_id = tl.program_id(2)

    rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < MAX_SEQLEN_Q * kv_group_num
    q_pos = rows // kv_group_num
    cur_head = cur_kv_head * kv_group_num + rows % kv_group_num
    # Query rows of one request are contiguous; the token index scales with the batch.
    token = cur_batch.to(tl.int64) * MAX_SEQLEN_Q + q_pos

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lk
    mask_dv = offs_dv < Lv

    seq_len = tl.load(cache_seqlens + cur_batch)
    row_end = tl.maximum(seq_len - (MAX_SEQLEN_Q - 1 - q_pos), 0)
    # Key range of the whole request: from the first row's window start.
    first_end = tl.maximum(seq_len - (MAX_SEQLEN_Q - 1), 0)
    if WINDOW_LEFT >= 0:
        row_start = tl.maximum(row_end - (WINDOW_LEFT + 1), 0)
        kv_lo = tl.maximum(first_end - (WINDOW_LEFT + 1), 0)
    else:
        row_start = tl.zeros([BLOCK_M], dtype=tl.int32)
        kv_lo = 0
    if SINK_FREE:
        visible_len = seq_len - kv_lo
    else:
        sink_len = tl.minimum(WINDOW_SINK, kv_lo)
        visible_len = sink_len + seq_len - kv_lo
    kv_len_per_split = tl.cdiv(tl.cdiv(visible_len, kv_splits), BLOCK_N) * BLOCK_N
    split_start = kv_len_per_split * split_kv_id
    split_end = tl.minimum(split_start + kv_len_per_split, visible_len)

    q = tl.load(
        Q
        + token[:, None] * stride_qbs
        + cur_head[:, None] * stride_qh
        + offs_d[None, :],
        mask=row_ok[:, None] & mask_d[None, :],
        other=0.0,
    )
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    e_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        key_ok = offs_n < split_end
        if SINK_FREE:
            token_indices = kv_lo + offs_n
        else:
            token_indices = tl.where(
                offs_n < sink_len, offs_n, kv_lo + offs_n - sink_len
            )
        page_indices = token_indices // PAGE_SIZE
        physical_pages = tl.load(
            page_table + cur_batch * page_table_stride_b + page_indices,
            mask=key_ok,
            other=0,
        )
        # int64 to avoid address overflow for large (>int32 range) KV caches
        k_loc = (
            physical_pages.to(tl.int64) * stride_buf_kp
            + (token_indices % PAGE_SIZE) * stride_buf_kbs
        )
        v_loc = (
            physical_pages.to(tl.int64) * stride_buf_vp
            + (token_indices % PAGE_SIZE) * stride_buf_vbs
        )
        k = tl.load(
            K_Buffer + k_loc[:, None] + cur_kv_head * stride_buf_kh + offs_d[None, :],
            mask=key_ok[:, None] & mask_d[None, :],
            other=0.0,
        )
        if SINK_FREE:
            v = tl.load(
                V_Buffer
                + v_loc[:, None]
                + cur_kv_head * stride_buf_vh
                + offs_dv[None, :],
                mask=key_ok[:, None] & mask_dv[None, :],
                other=0.0,
            )
        qk = tl.dot(q, tl.trans(k.to(q.dtype)))
        if logit_cap > 0:
            # The cap applies to natural-scale logits; sm_scale_log2 carries log2(e).
            qk = qk * (sm_scale_log2 * 0.6931471805599453)
            qk = logit_cap * tanh(qk / logit_cap) * 1.4426950408889634
        else:
            qk = qk * sm_scale_log2
        if SINK_FREE:
            visible = (
                row_ok[:, None]
                & key_ok[None, :]
                & (token_indices[None, :] >= row_start[:, None])
                & (token_indices[None, :] < row_end[:, None])
            )
        else:
            visible = (
                row_ok[:, None]
                & key_ok[None, :]
                & (
                    (token_indices[None, :] >= row_start[:, None])
                    | (token_indices[None, :] < WINDOW_SINK)
                )
                & (token_indices[None, :] < row_end[:, None])
            )
        qk = tl.where(visible, qk, float("-inf"))
        if not SINK_FREE:
            v = tl.load(
                V_Buffer
                + v_loc[:, None]
                + cur_kv_head * stride_buf_vh
                + offs_dv[None, :],
                mask=key_ok[:, None] & mask_dv[None, :],
                other=0.0,
            )
        n_e_max = tl.maximum(tl.max(qk, 1), e_max)
        # A row that has seen no key yet keeps a -inf max; rescale from 0.
        safe_max = tl.where(n_e_max == float("-inf"), 0.0, n_e_max)
        re_scale = tl.exp2(e_max - safe_max)
        p = tl.exp2(qk - safe_max[:, None])
        acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v)
        e_sum = e_sum * re_scale + tl.sum(p, 1)
        e_max = n_e_max

    has_keys = e_sum > 0.0
    offs_mid = (
        token[:, None] * stride_mid_ob
        + cur_head[:, None] * stride_mid_oh
        + split_kv_id * stride_mid_os
        + offs_dv[None, :]
    )
    tl.store(
        Att_Out + offs_mid,
        tl.where(has_keys[:, None], acc / tl.where(has_keys, e_sum, 1.0)[:, None], 0.0),
        mask=row_ok[:, None] & mask_dv[None, :],
    )
    tl.store(
        Att_Lse + token * stride_lse_b + cur_head * stride_lse_h + split_kv_id,
        tl.where(
            has_keys, e_max + tl.log2(tl.where(has_keys, e_sum, 1.0)), -float("inf")
        ),
        mask=row_ok,
    )


@triton.jit(do_not_specialize=["kv_splits"])
def _fwd_folded_kernel_stage2(
    Mid_O,
    Mid_Lse,
    O,
    Lse,
    kv_splits,
    sink_ptr,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    stride_lse_b,
    stride_lse_h,
    stride_obs,
    stride_oh,
    BLOCK_DV: tl.constexpr,
    Lv: tl.constexpr,
    HAS_SINK: tl.constexpr,
    RETURN_LSE: tl.constexpr,
):
    """Merge the key-split partials of one (query row, head) by their base-2
    log-sum-exp; a row with no key in reach gets a zero output and ``-inf``."""
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lv

    e_max = -float("inf")
    e_sum = 0.0
    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)
    for split_kv_id in range(0, kv_splits):
        lse = tl.load(
            Mid_Lse + cur_q * stride_lse_b + cur_head * stride_lse_h + split_kv_id
        )
        if lse > -float("inf"):
            part = tl.load(
                Mid_O
                + cur_q * stride_mid_ob
                + cur_head * stride_mid_oh
                + split_kv_id * stride_mid_os
                + offs_d,
                mask=mask_d,
                other=0.0,
            )
            n_e_max = tl.maximum(lse, e_max)
            old_scale = tl.exp2(e_max - n_e_max)
            weight = tl.exp2(lse - n_e_max)
            acc = acc * old_scale + weight * part
            e_sum = e_sum * old_scale + weight
            e_max = n_e_max

    if HAS_SINK:
        # Sinks are natural-log logits.
        cur_sink = tl.load(sink_ptr + cur_head).to(tl.float32) * 1.4426950408889634
        sink_max = tl.maximum(e_max, cur_sink)
        acc = acc * tl.exp2(e_max - sink_max)
        e_sum = e_sum * tl.exp2(e_max - sink_max) + tl.exp2(cur_sink - sink_max)
        e_max = sink_max

    has_keys = e_sum > 0.0
    tl.store(
        O + cur_q * stride_obs + cur_head * stride_oh + offs_d,
        tl.where(has_keys, acc / tl.where(has_keys, e_sum, 1.0), 0.0),
        mask=mask_d,
    )
    if RETURN_LSE:
        tl.store(
            Lse + cur_q * tl.num_programs(1) + cur_head,
            tl.where(
                has_keys,
                (e_max + tl.log2(tl.where(has_keys, e_sum, 1.0))) * 0.6931471805599453,
                -float("inf"),
            ),
        )


def _folded_tiles(folded_rows: int, head_dim: int) -> dict:
    """Stage-1 launch config of the folded decode (tuned on gfx950, head_dim
    256, 48 and 96 folded rows): ``block_m`` folded rows per program (one
    MFMA tile at least; up to 128 with 8 warps so a 16-row tree verify reads
    its keys once per KV head), ``block_n``, ``num_warps``, ``num_stages``,
    the AMD ``waves_per_eu`` hint and the stage-1 ``programs_per_cu`` target
    that sets the key-split count."""
    block_n = 32 if head_dim > 128 else 64
    if folded_rows > 64:
        return dict(
            block_m=128,
            block_n=block_n,
            num_warps=8,
            num_stages=2,
            waves_per_eu=1,
            programs_per_cu=1,
        )
    return dict(
        block_m=max(triton.next_power_of_2(folded_rows), 16),
        block_n=block_n,
        num_warps=4,
        num_stages=2,
        waves_per_eu=2,
        programs_per_cu=2,
    )


def _folded_max_kv_splits() -> int:
    return (
        _FOLDED_MAX_KV_SPLITS_CDNA5
        if current_platform().is_cdna5
        else _FOLDED_MAX_KV_SPLITS
    )


def _folded_kv_splits(bs: int, programs_per_split: int, programs_per_cu: int) -> int:
    """Key splits of the folded decode: the batch shape alone decides, so one
    captured graph keeps one count; the count is a runtime argument."""
    target = programs_per_cu * current_platform().sm_count
    return max(
        1,
        min(
            _folded_max_kv_splits(),
            triton.cdiv(target, max(bs * programs_per_split, 1)),
        ),
    )


def _draft_groups_warmup_variants(args: dict) -> tuple[dict, ...]:
    """Every launch option a CDNA5 draft group's stage 1 takes at some request
    count (see decode_attention_fwd_folded): eager rounds decode at their own
    count, so the startup warmup prepares them all."""
    if not (
        current_platform().is_cdna5
        and args["kv_group_num"] == 6
        and args["BLOCK_DMODEL"] == 64
    ):
        return ()
    tiles = _folded_tiles(
        args["MAX_SEQLEN_Q"] * args["kv_group_num"],
        max(args["BLOCK_DMODEL"], args["BLOCK_DV"]),
    )
    waves = (tiles["waves_per_eu"], _FOLDED_OVERFLOW_WAVES_PER_EU_CDNA5)
    variants = [
        {
            "num_stages": (tiles["num_stages"],),
            "SINK_FREE": (False,),
            "waves_per_eu": waves,
        }
    ]
    if args["WINDOW_SINK"] == 0:
        variants.append(
            {
                "num_stages": (_FOLDED_DEEP_NUM_STAGES_CDNA5,),
                "SINK_FREE": (True,),
                "waves_per_eu": waves,
            }
        )
    return tuple(variants)


register_triton_warmup(
    _fwd_folded_kernel_stage1, variants=_draft_groups_warmup_variants
)


def decode_attention_fwd_folded(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    o: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_q: int,
    page_size: int,
    window_left: int,
    window_sink: int,
    sm_scale: float,
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
    lse_out: torch.Tensor | None = None,
) -> None:
    """Decode ``max_seqlen_q`` causal query rows per request with every row of
    a request and its KV group folded into one program per key split.

    Args:
        q: ``[bs * max_seqlen_q, num_q_heads, Lk]`` queries.
        k_buffer: ``[slots, num_kv_heads, Lk]`` token rows of the paged cache.
        v_buffer: ``[slots, num_kv_heads, Lv]`` value rows.
        o: ``[bs * max_seqlen_q, num_q_heads, Lv]`` output, written in place.
        page_table: ``[bs, max_pages]`` int32 page ids.
        cache_seqlens: ``[bs]`` int32 keys per request, the query rows included.
        max_seqlen_q: query rows per request.
        page_size: tokens per page.
        window_left: exclusive left sliding window, ``-1`` for full attention.
        sm_scale: softmax scale applied to ``q . k``.
        logit_cap: soft cap on the scaled logits, ``0`` for none.
        sinks: ``[num_q_heads]`` attention sink logits, or ``None``.
        lse_out: ``[bs * max_seqlen_q, num_q_heads]`` float32 natural-log
            log-sum-exp output, or ``None``.
    """
    bs = cache_seqlens.shape[0]
    total_q, head_num, lk = q.shape
    lv = v_buffer.shape[-1]
    kv_head_num = k_buffer.shape[-2]
    kv_group_num = head_num // kv_head_num
    folded_rows = max_seqlen_q * kv_group_num
    block_dmodel = triton.next_power_of_2(lk)
    block_dv = triton.next_power_of_2(lv)
    tiles = _folded_tiles(folded_rows, max(block_dmodel, block_dv))
    block_m, block_n = tiles["block_m"], tiles["block_n"]
    row_blocks = triton.cdiv(folded_rows, block_m)

    splits = _folded_kv_splits(bs, kv_head_num * row_blocks, tiles["programs_per_cu"])
    att_out = torch.empty(
        (total_q, head_num, splits, lv), dtype=torch.float32, device=q.device
    )
    # Sized for the most splits whatever the count, so its strides (kernel
    # arguments) stay fixed and never fall into Triton's stride-1 specialization.
    att_lse = torch.empty(
        (total_q, head_num, _folded_max_kv_splits()),
        dtype=torch.float32,
        device=q.device,
    )
    extra_kargs = {}
    num_stages = tiles["num_stages"]
    gluon_stage1 = False
    gluon_supported = False
    if current_platform().is_amd:
        waves_per_eu = tiles["waves_per_eu"]
        draft_groups = (
            current_platform().is_cdna5 and kv_group_num == 6 and block_dmodel == 64
        )
        if (
            draft_groups
            and bs * kv_head_num * row_blocks * splits
            > tiles["programs_per_cu"] * current_platform().sm_count
        ):
            waves_per_eu = _FOLDED_OVERFLOW_WAVES_PER_EU_CDNA5
        extra_kargs = {
            "waves_per_eu": waves_per_eu,
            "matrix_instr_nonkdim": 16,
        }
        if (
            draft_groups
            and window_sink == 0
            and splits <= _FOLDED_DEEP_MAX_KV_SPLITS_CDNA5
        ):
            num_stages = _FOLDED_DEEP_NUM_STAGES_CDNA5
            extra_kargs["SINK_FREE"] = True
        if draft_groups and (
            splits <= _FOLDED_GLUON_MAX_KV_SPLITS_CDNA5 or is_warming_up()
        ):
            from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.folded_stage1 import (
                gluon_mha_folded_stage1_supported_gfx1250,
            )

            gluon_supported = gluon_mha_folded_stage1_supported_gfx1250(
                q,
                k_buffer,
                v_buffer,
                block_m=block_m,
                window_left=window_left,
                window_sink=window_sink,
                logit_cap=logit_cap,
            )
            gluon_stage1 = (
                gluon_supported and splits <= _FOLDED_GLUON_MAX_KV_SPLITS_CDNA5
            )
    if bs > 0 and gluon_supported:
        from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.folded_stage1 import (
            launch_gluon_mha_folded_stage1_gfx1250,
        )

        # A warmup batch that the Triton stage 1 serves also compiles the
        # Gluon stage 1 that larger batches take.
        launch_gluon_mha_folded_stage1_gfx1250(
            q,
            k_buffer,
            v_buffer,
            page_table,
            cache_seqlens,
            att_out,
            att_lse,
            splits,
            sm_scale_log2=sm_scale * 1.4426950408889634,
            max_seqlen_q=max_seqlen_q,
            page_size=page_size,
            window_left=window_left,
            kv_group_num=kv_group_num,
            row_blocks=row_blocks,
            block_m=block_m,
            compile_only=not gluon_stage1,
        )
    if bs > 0 and not gluon_stage1:
        kernel_launcher(
            _fwd_folded_kernel_stage1, (bs, kv_head_num * row_blocks, splits)
        )(
            q,
            k_buffer,
            v_buffer,
            sm_scale * 1.4426950408889634,
            page_table,
            cache_seqlens,
            att_out,
            att_lse,
            splits,
            q.stride(0),
            q.stride(1),
            k_buffer.stride(-3),
            k_buffer.stride(-2),
            v_buffer.stride(-3),
            v_buffer.stride(-2),
            (
                k_buffer.stride(0)
                if k_buffer.ndim == 4
                else k_buffer.stride(0) * page_size
            ),
            (
                v_buffer.stride(0)
                if v_buffer.ndim == 4
                else v_buffer.stride(0) * page_size
            ),
            att_out.stride(0),
            att_out.stride(1),
            att_out.stride(2),
            att_lse.stride(0),
            att_lse.stride(1),
            page_table.stride(0),
            PAGE_SIZE=page_size,
            MAX_SEQLEN_Q=max_seqlen_q,
            WINDOW_LEFT=window_left,
            WINDOW_SINK=window_sink,
            kv_group_num=kv_group_num,
            ROW_BLOCKS=row_blocks,
            BLOCK_M=block_m,
            BLOCK_DMODEL=block_dmodel,
            BLOCK_DV=block_dv,
            BLOCK_N=block_n,
            logit_cap=logit_cap,
            Lk=lk,
            Lv=lv,
            num_warps=tiles["num_warps"],
            num_stages=num_stages,
            **extra_kargs,
        )
    if total_q > 0 and current_platform().is_cdna5:
        from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.folded_merge import (
            launch_gluon_mha_folded_merge_gfx1250,
        )

        launch_gluon_mha_folded_merge_gfx1250(
            att_out, att_lse, o, lse_out, sinks, splits
        )
    elif total_q > 0:
        _fwd_folded_kernel_stage2[(total_q, head_num)](
            att_out,
            att_lse,
            o,
            lse_out,
            splits,
            sinks,
            att_out.stride(0),
            att_out.stride(1),
            att_out.stride(2),
            att_lse.stride(0),
            att_lse.stride(1),
            o.stride(0),
            o.stride(1),
            BLOCK_DV=block_dv,
            Lv=lv,
            HAS_SINK=sinks is not None,
            RETURN_LSE=lse_out is not None,
            num_warps=4,
        )


def _triton_mha_decode_with_kvcache_impl(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_k: int,
    max_seqlen_q: int = 1,
    window_left: int = -1,
    window_sink: int = 0,
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
    softmax_scale: float | None = None,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    enable_pdl: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(q.shape[-1])
    out = torch.empty_like(q)
    # Every decode folds a request's query rows (speculative verify: several;
    # plain decode: one) and its KV group into one program per KV head and
    # key split: a single-row decode over a long context then spreads its
    # keys over the compute units too.
    if return_lse and sinks is not None:
        raise ValueError("the log-sum-exp of a decode with sinks is undefined")
    lse = (
        torch.empty(q.shape[:2], dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    decode_attention_fwd_folded(
        q,
        k_cache,
        v_cache,
        out,
        page_table,
        cache_seqlens,
        max_seqlen_q,
        k_cache.shape[1],
        window_left,
        window_sink,
        sm_scale=softmax_scale,
        logit_cap=logit_cap,
        sinks=sinks,
        lse_out=lse,
    )
    return (out, lse) if return_lse else out

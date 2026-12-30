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

"""The greedy target LM head (Muse Spark) in one launch across 8 TP8 ranks."""

from __future__ import annotations

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import assert_no_triton_compile, file_rendezvous, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.model.muse_spark.monokernel import (  # noqa: E402
    muse_spark_target_head_decode,
    muse_spark_target_head_scratch_pairs,
    prepare_muse_spark_draft_head,
    prepare_muse_spark_target_head,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import (  # noqa: E402
    draft_head,
    target_head,
)

WORLD = int(target_head.WORLD)
HIDDEN = int(target_head.HIDDEN)
SHARD = int(target_head.SHARD)
VOCAB = int(target_head.VOCAB)
SCALE = 0.17677669529663687
SOFTCAP = 20.0


def _global_ref_argmax(x: torch.Tensor, w_shard: torch.Tensor) -> torch.Tensor:
    logits = torch.matmul(x, w_shard.T)
    scaled = (logits.float() * SCALE).to(torch.bfloat16).float()
    logits = ((2 * torch.sigmoid(2 * (scaled / SOFTCAP)) - 1) * SOFTCAP).to(
        torch.bfloat16
    )
    local_max, local_lid = torch.max(logits, dim=-1)
    all_max = [torch.empty_like(local_max) for _ in range(WORLD)]
    all_lid = [torch.empty_like(local_lid) for _ in range(WORLD)]
    dist.all_gather(all_max, local_max)
    dist.all_gather(all_lid, local_lid)
    max_cat = torch.stack(all_max, dim=0)
    lid_cat = torch.stack(all_lid, dim=0)
    rows = x.shape[0]
    ref = torch.empty((rows,), dtype=torch.int64, device=x.device)
    for r in range(rows):
        best_v = float("-inf")
        best_id = 1 << 30
        for p in range(WORLD):
            v = float(max_cat[p, r].item())
            gid = p * SHARD + int(lid_cat[p, r].item())
            if v > best_v or (v == best_v and gid < best_id):
                best_v = v
                best_id = gid
        ref[r] = best_id
    return ref


def _draft_head(w_shard: torch.Tensor, rank: int):
    """A packed draft head on ``w_shard``, the owner of the target head's
    weights."""
    codebook = torch.zeros(
        VOCAB, int(draft_head.RANK_DIM), device=w_shard.device, dtype=torch.bfloat16
    )
    head = prepare_muse_spark_draft_head(
        tensors={
            "lm_head": w_shard,
            "hidden_proj": torch.zeros(
                int(draft_head.RANK_DIM),
                HIDDEN,
                device=w_shard.device,
                dtype=torch.bfloat16,
            ),
            "pred_codebook": codebook,
            "succ_codebook": codebook,
        },
        rank=rank,
        max_rows=draft_head.STEPS,
        scale=1.0,
        softcap=30.0,
        solution="gluon",
    )
    assert head is not None
    return head


def _worker(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="nccl",
        init_method=rendezvous,
        world_size=WORLD,
        rank=rank,
        timeout=timedelta(seconds=180),
    )
    try:
        ctx = get_or_create_context(heap_size=64 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, dev)
        bases = group.bases.to(dev)

        gen = torch.Generator(device=dev).manual_seed(2026 + rank)
        w_shard = (
            torch.randn(SHARD, HIDDEN, device=dev, dtype=torch.bfloat16, generator=gen)
            * 0.02
        ).contiguous()

        d_head = _draft_head(w_shard, rank)

        for rows in target_head.SUPPORTED_ROWS:
            sp = muse_spark_target_head_scratch_pairs(max_rows=rows, solution="gluon")
            assert (
                sp is not None
                and sp == target_head.target_head_plan(rows).scratch_pairs
            )

            head = prepare_muse_spark_target_head(
                draft_head=d_head,
                scale=SCALE,
                softcap=SOFTCAP,
                max_rows=rows,
                solution="gluon",
            )
            assert head is not None
            # The draft head's tensor, not a copy.
            assert head.weights.lm_head is d_head.weights.lm_head
            assert head.scratch_pairs == sp

            scratch = ctx.zeros((sp,), dtype=torch.int64)
            step = torch.zeros((1,), dtype=torch.int32, device=dev)
            out_ids = torch.empty((rows,), dtype=torch.int64, device=dev)

            # Compile on all ranks, barrier, then launch
            x0 = (
                torch.randn(
                    rows,
                    HIDDEN,
                    device=dev,
                    dtype=torch.bfloat16,
                    generator=torch.Generator(device=dev).manual_seed(100 + rows),
                )
                * 0.5
            ).contiguous()
            muse_spark_target_head_decode(
                head,
                x=x0,
                out_ids=out_ids,
                scratch=scratch,
                step=step,
                peer_bases=bases,
                compile_only=True,
            )
            dist.barrier()

            # Random input exact match + no recompile on second call
            step.add_(1)
            muse_spark_target_head_decode(
                head,
                x=x0,
                out_ids=out_ids,
                scratch=scratch,
                step=step,
                peer_bases=bases,
                compile_only=False,
            )
            torch.cuda.synchronize()
            ref0 = _global_ref_argmax(x0, w_shard)
            assert torch.equal(
                out_ids, ref0
            ), f"rank {rank} rows={rows}: {out_ids} != {ref0}"

            x1 = (
                torch.randn(
                    rows,
                    HIDDEN,
                    device=dev,
                    dtype=torch.bfloat16,
                    generator=torch.Generator(device=dev).manual_seed(200 + rows),
                )
                * 0.5
            ).contiguous()
            with assert_no_triton_compile():
                step.add_(1)
                muse_spark_target_head_decode(
                    head,
                    x=x1,
                    out_ids=out_ids,
                    scratch=scratch,
                    step=step,
                    peer_bases=bases,
                    compile_only=False,
                )
                torch.cuda.synchronize()
            ref1 = _global_ref_argmax(x1, w_shard)
            assert torch.equal(out_ids, ref1), f"rank {rank} rows={rows} x1 mismatch"

        # Cross-rank tie-breaking test (rows=8):
        # Rank 5 wins before softcapping. Both values round to the cap, so
        # rank 2's lower global id (2 * SHARD + 17) must win on every rank.
        w_tie = torch.zeros(SHARD, HIDDEN, device=dev, dtype=torch.bfloat16)
        if rank == 2:
            w_tie[17, :16] = 128.0
        elif rank == 5:
            w_tie[3, :16] = 256.0
        head_tie = prepare_muse_spark_target_head(
            draft_head=_draft_head(w_tie, rank),
            scale=SCALE,
            softcap=SOFTCAP,
            max_rows=8,
            solution="gluon",
        )
        assert head_tie is not None
        x_tie = torch.zeros(8, HIDDEN, device=dev, dtype=torch.bfloat16)
        x_tie[:, :16] = 1.0
        scratch_tie = ctx.zeros((head_tie.scratch_pairs,), dtype=torch.int64)
        step_tie = torch.ones((1,), dtype=torch.int32, device=dev)
        out_tie = torch.empty((8,), dtype=torch.int64, device=dev)
        dist.barrier()
        muse_spark_target_head_decode(
            head_tie,
            x=x_tie,
            out_ids=out_tie,
            scratch=scratch_tie,
            step=step_tie,
            peer_bases=bases,
            compile_only=False,
        )
        torch.cuda.synchronize()
        assert torch.equal(out_tie, _global_ref_argmax(x_tie, w_tie))
        expected_tie = torch.full((8,), 2 * SHARD + 17, dtype=torch.int64, device=dev)
        assert torch.equal(
            out_tie, expected_tie
        ), f"rank {rank} tie mismatch: {out_tie}"

        # Masked greedy tests (rows=8):
        # Row 0: single allowed token on rank 1's shard start (gid=25256, bit 8 of word 789)
        # Row 1: single allowed token on rank 7's last vocab id (gid=202047)
        # Row 2: fully masked row (all 0s) -> must return global id 0
        # Row 3: all unmasked + x=NaN -> all-NaN row must return -1
        # Row 4: all masked (0s) + x=NaN -> banned tokens become -inf FIRST -> global id 0
        # Row 5: single allowed token on rank 3 (gid=3*SHARD+1234) with negative finite logit
        # Row 6..7: all allowed (all -1 words) -> match unmasked reference
        mask_words = (VOCAB + 31) // 32
        mask = torch.zeros((8, mask_words), dtype=torch.int32, device=dev)
        for row_idx, gid in ((0, SHARD), (1, VOCAB - 1), (5, 3 * SHARD + 1234)):
            bit = gid % 32
            mask[row_idx, gid // 32] = -0x80000000 if bit == 31 else (1 << bit)
        mask[3, :] = -1
        mask[6, :] = -1
        mask[7, :] = -1

        x_mask = (
            torch.randn(
                8,
                HIDDEN,
                device=dev,
                dtype=torch.bfloat16,
                generator=torch.Generator(device=dev).manual_seed(303),
            )
            * 0.5
        ).contiguous()
        x_mask[3, :] = float("nan")
        x_mask[4, :] = float("nan")

        head_m = prepare_muse_spark_target_head(
            draft_head=d_head,
            scale=SCALE,
            softcap=SOFTCAP,
            max_rows=8,
            solution="gluon",
        )
        assert head_m is not None
        scratch_m = ctx.zeros((head_m.scratch_pairs,), dtype=torch.int64)
        step_m = torch.zeros((1,), dtype=torch.int32, device=dev)
        out_m = torch.empty((8,), dtype=torch.int64, device=dev)
        muse_spark_target_head_decode(
            head_m,
            x=x_mask,
            out_ids=out_m,
            scratch=scratch_m,
            step=step_m,
            peer_bases=bases,
            compile_only=True,
            vocab_mask=mask,
        )
        dist.barrier()
        step_m.add_(1)
        muse_spark_target_head_decode(
            head_m,
            x=x_mask,
            out_ids=out_m,
            scratch=scratch_m,
            step=step_m,
            peer_bases=bases,
            compile_only=False,
            vocab_mask=mask,
        )
        torch.cuda.synchronize()
        ref_unmasked = _global_ref_argmax(x_mask[6:8], w_shard)
        expected_m = torch.tensor(
            [
                SHARD,
                VOCAB - 1,
                0,
                -1,
                0,
                3 * SHARD + 1234,
                int(ref_unmasked[0].item()),
                int(ref_unmasked[1].item()),
            ],
            dtype=torch.int64,
            device=dev,
        )
        assert torch.equal(
            out_m, expected_m
        ), f"rank {rank} masked mismatch: {out_m} != {expected_m}"

        # Non-contiguous row stride on vocab_mask must NOT trigger JIT recompile
        mask_padded = torch.zeros((8, mask_words + 16), dtype=torch.int32, device=dev)
        mask_padded[:, :mask_words].copy_(mask)
        mask_strided = mask_padded[:, :mask_words]
        with assert_no_triton_compile():
            step_m.add_(1)
            muse_spark_target_head_decode(
                head_m,
                x=x_mask,
                out_ids=out_m,
                scratch=scratch_m,
                step=step_m,
                peer_bases=bases,
                compile_only=False,
                vocab_mask=mask_strided,
            )
            torch.cuda.synchronize()
        assert torch.equal(
            out_m, expected_m
        ), f"rank {rank} strided mask mismatch: {out_m} != {expected_m}"
    finally:
        dist.destroy_process_group()


def test_muse_spark_target_head_gfx950() -> None:
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"{WORLD} GPUs required")
    with file_rendezvous() as rendezvous:
        mp.spawn(_worker, args=(rendezvous,), nprocs=WORLD)

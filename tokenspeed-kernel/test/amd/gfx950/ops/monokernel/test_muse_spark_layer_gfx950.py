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

"""A whole Muse Spark decode layer as one persistent launch per TP8 rank,
for one decode row or a speculative verify's chained rows."""

from __future__ import annotations

import dataclasses
import itertools
import os
import subprocess
import sys
import textwrap
from datetime import timedelta

import muse_spark_reference as ref
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.benchmark import muse_spark_monokernel as inputs
from tokenspeed_kernel.benchmark import muse_spark_monokernel_gluon as gluon_inputs
from tokenspeed_kernel.numerics.torch.moe import torch_grouped_sigmoid_topk
from tokenspeed_kernel.numerics.torch.residual import torch_post_norm_residual_pre_norm
from utils import assert_no_triton_compile, file_rendezvous, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

import muse_spark_standins as standins  # noqa: E402
from monokernel_testing import payloads, words  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import stuck  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import (  # noqa: E402
    attention,
    attn_tail,
    draft_context,
    draft_head,
    draft_layer,
    front,
    layer,
    moe_experts,
    moe_tail,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark.qkvg import (  # noqa: E402
    PROJ_WORDS,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark.weights import (  # noqa: E402
    FrontWeights,
    pack_front,
    pack_layer,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import launch_tag  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import (  # noqa: E402
    bf16_tiles,
)

WORLD, HIDDEN, POOLED, OWNED, EXPERTS = 8, 8192, 4096, 1024, 16
QKVG, Q = 2304, 1024


def _all_experts(t: torch.Tensor) -> torch.Tensor:
    """``t`` (the test's 16 experts) in a tensor of all 256 experts with the
    same strides, as the packer requires: the bias routes only to the first
    16, so the others are never read."""
    if t.stride(0) != max(t.stride()):
        raise AssertionError("experts are not the outer dimension")
    full = torch.empty_strided(
        (256, *t.shape[1:]), t.stride(), dtype=t.dtype, device=t.device
    )
    full.zero_()
    full[: t.shape[0]].copy_(t)
    return full


@dataclasses.dataclass(frozen=True)
class _Shards:
    """The test model's shards for the ranks in ``present``.

    With every rank present it is the test model as is. With two present,
    it is a zero-shard model: every weight shard of the other ranks is
    zero, and so is every column those ranks own (the residual's, and the
    present ranks' o-projection rows and expert w2 rows that would write
    them). Each absent rank then puts exactly zero (plus the launch's tag)
    in every peer region, which the host writes for it before a launch
    (``muse_spark_standins.standin_fill(..., zero=True)``)."""

    present: tuple[int, ...]

    def absent_columns(self, n: int, owner_width: int) -> torch.Tensor:
        """Which of ``n`` columns an absent rank owns (``owner_width`` a
        rank)."""
        return standins.absent_columns(n, owner_width, self.present)

    def shared(self, seed: int, length: int, rows: int) -> dict:
        sh = inputs.layer_shared(seed, length, rows)
        sh["h"][:, self.absent_columns(HIDDEN, OWNED)] = 0
        return sh

    def rank_weights(self, rank: int, length: int) -> dict:
        w = dict(inputs.layer_rank_weights(rank, length))
        if rank not in self.present:
            for k in ("w_qkvg", "w_o", "w_pool", "w_post"):
                w[k] = torch.zeros_like(w[k])
        else:
            w["w_o"] = w["w_o"].clone()
            w["w_o"][self.absent_columns(HIDDEN, OWNED)] = 0
        return w

    def raw_experts(self, rank: int) -> tuple:
        w13, s13, w2, s2 = inputs.raw_experts(rank, EXPERTS)
        if rank not in self.present:
            # E2M1 code 0 is +0 whatever the scale.
            w13, w2 = torch.zeros_like(w13), torch.zeros_like(w2)
        else:
            w2 = w2.clone()
            w2[:, self.absent_columns(POOLED, POOLED // WORLD)] = 0
        return w13, s13, w2, s2


FULL_MODEL = _Shards(tuple(range(WORLD)))


def _front_reference(
    sh, length, full, shards, cache_end, *, kv_dtype, long_splits
) -> tuple[torch.Tensor, ...]:
    """The layer before its experts, as :func:`_reference` takes its
    arguments: each row's FP32 residual ``h'``, the size of what the attention
    gate adds to it, the BF16 pooled row, and the routes' expert ids and
    weights."""
    rows = sh["a_in"].shape[0]
    end = length + rows - 1
    window = 0 if full else layer.WINDOW
    cs = ref.rope_table(end + 1)
    b = torch.zeros(rows, HIDDEN)
    for r in range(WORLD):
        w = shards.rank_weights(r, cache_end)
        qkvg = (sh["a_in"].float() @ w["w_qkvg"].float().T).to(torch.bfloat16)
        z, _, _, _, _, _ = ref.attention_z(
            qkvg,
            w["k_cache"].to(kv_dtype),
            w["v_cache"].to(kv_dtype),
            sh["table"],
            length,
            window,
            cs[length - 1 : end],
            long_splits=long_splits,
        )
        b = b + (z.float() @ w["w_o"].float().T).to(torch.bfloat16).float()
    # The attention boundary: h' = alpha1 h + beta1 norm(b), then the
    # pre-expert norm u (the shared reference, FP64).
    hp, u, _ = _boundary(sh, "1", sh["h"], b.to(torch.bfloat16), None, sh["pre_gain"])
    gated1 = (hp - sh["alpha1"].double() * sh["h"].double()).abs().float()
    hp, u = hp.float(), u.float()
    w_pool = torch.cat(
        [shards.rank_weights(r, cache_end)["w_pool"] for r in range(WORLD)]
    )
    pooled = (u.to(torch.bfloat16).float() @ w_pool.float().T).to(torch.bfloat16)
    # The router: sigmoid scores, the bias picks, unbiased weights (one group).
    logits = (u.double() @ sh["router"].double().T) * 0.17677669529663687
    ids, route_weights = torch_grouped_sigmoid_topk(logits, sh["bias"], 8, 1, 1, 1.0)
    return hp, gated1, pooled, ids, route_weights


def _reference(
    sh,
    length,
    full,
    kernel_pooled,
    kernel_hp,
    dev,
    shards,
    cache_end,
    *,
    kv_dtype,
    long_splits,
):
    """Each row's pooled row, FP32 residual ``h''`` and next BF16 attention
    input (``[rows, ...]``) of one request. ``cache_end``: the length the
    KV cache was made for (:func:`inputs.layer_rank_weights`). ``kv_dtype``:
    the cache's dtype. ``long_splits``: as :func:`ref.attention_z` takes it.

    MXFP4 quantization is discontinuous: a pooled value one BF16 step from
    the reference's can quantize one E2M1 step away and move every expert
    output a little. So the pooled rows are checked on their own, and the
    expert math downstream of them starts from the kernel's
    ``kernel_pooled``. In the same way the FFN residual gate starts from the
    kernel's ``h'`` (``kernel_hp``), which is checked on its own.
    """
    rows = sh["a_in"].shape[0]
    hp, gated1, pooled, ids, route_weights = _front_reference(
        sh,
        length,
        full,
        shards,
        cache_end,
        kv_dtype=kv_dtype,
        long_splits=long_splits,
    )
    w_post = torch.cat(
        [shards.rank_weights(r, cache_end)["w_post"] for r in range(WORLD)]
    )
    h2 = torch.empty(rows, HIDDEN)
    a = torch.empty(rows, HIDDEN, dtype=torch.bfloat16)
    gated = torch.empty(rows, HIDDEN)
    # The experts on the worker's GPU, every row at once.
    routes = torch.zeros(rows, 8, POOLED)
    for r in range(WORLD):
        routes += (
            ref.expert_partials_of(
                shards.raw_experts(r),
                kernel_pooled.to(dev),
                sh["pre_exp_gain"],
                ids.to(dev),
            )
            .float()
            .cpu()
        )
    for t in range(rows):
        weights = route_weights[t]
        p = routes[t].to(torch.bfloat16).float() * sh["pen_gain"]
        p = p * torch.rsqrt(p.pow(2).mean(1, keepdim=True) + 1e-8)
        combined = (p * weights[:, None]).sum(0).to(torch.bfloat16)
        y = (combined.float() @ w_post.float().T).to(torch.bfloat16)
        # The FFN boundary from the kernel's h' (the shared reference).
        stream, _, a_t = _boundary(
            sh, "2", kernel_hp[t : t + 1], y[None], sh["post_gain"], sh["in_gain"]
        )
        h2[t], a[t] = stream[0].float(), a_t[0]
        gated[t] = (stream[0] - sh["alpha2"].double() * kernel_hp[t].double()).abs()
    return pooled, hp, gated1, h2, a, gated


def _boundary(sh, which, stream, branch, post_gain, pre_gain):
    """A layer boundary of the shared inputs ``sh`` with gate ``which`` ("1":
    attention, "2": FFN), by the shared reference: ``alpha stream + beta
    norm(branch * post_gain)``, then its norm times ``pre_gain``.

    Returns:
        ``(stream FP64, pre FP64, pre BF16)``.
    """
    return torch_post_norm_residual_pre_norm(
        stream=stream,
        branch=branch,
        post_weight=post_gain,
        post_eps=1e-8,
        post_weight_offset=0.0,
        alpha=sh["alpha" + which],
        beta=sh["beta" + which],
        pre_weight=pre_gain,
        pre_eps=1e-5,
        pre_weight_offset=0.0,
        enable_pdl=False,
        branch_sentinel=None,
        branch_ranks=1,
    )


def _pack(
    rank: int,
    dev: torch.device,
    sh: dict,
    length: int,
    full: bool,
    shards: _Shards,
):
    """Pack ``rank``'s layer from the regular path's tensors (``length``: the
    last row's length)."""
    return pack_layer(**_layer_tensors(rank, dev, sh, length, full, shards))


def _layer_tensors(
    rank: int,
    dev: torch.device,
    sh: dict,
    length: int,
    full: bool,
    shards: _Shards,
) -> dict:
    """The packer's tensors by role (:func:`pack_layer`'s arguments, which the
    kernel boundary's ``prepare_muse_spark_layer`` takes as ``tensors``)."""
    w = shards.rank_weights(rank, length)
    w13, w13s, w2, w2s = gluon_inputs.preprocess_experts(
        tuple(t.to(dev) for t in shards.raw_experts(rank))
    )
    experts = tuple(_all_experts(t) for t in (w13, w13s, w2, w2s))
    # The packer takes the regular path's tensors: the replicated pooler
    # and post-expert weights, and the router as the regular path stores
    # it (logits are x @ router); it slices this rank's part.
    return dict(
        rank=rank,
        full=full,
        qkvg=w["w_qkvg"].to(dev),
        o=w["w_o"].to(dev),
        alpha1=sh["alpha1"].to(dev),
        beta1=sh["beta1"].to(dev),
        pre_gain=sh["pre_gain"].to(dev),
        router=sh["router"].t().to(dev),
        router_bias=sh["bias"].to(dev),
        pool=torch.cat(
            [shards.rank_weights(r, length)["w_pool"] for r in range(WORLD)]
        ).to(dev),
        experts=experts,
        pre_exp_gain=sh["pre_exp_gain"].to(dev),
        pen_gain=sh["pen_gain"].to(dev),
        post=torch.cat(
            [shards.rank_weights(r, length)["w_post"] for r in range(WORLD)]
        ).to(dev),
        post_gain=sh["post_gain"].to(dev),
        alpha2=sh["alpha2"].to(dev),
        beta2=sh["beta2"].to(dev),
        in_gain=sh["in_gain"].to(dev),
    )


def _worker(
    rank: int,
    init_method: str,
    length: int,
    full: bool,
    rows: int,
    requests: int,
    kv_dtype: torch.dtype,
) -> None:
    """``requests`` requests (1 or 2) of ``rows`` rows each in one launch on a
    ``kv_dtype`` cache. Request ``b`` is at length ``length + 100 b``: request
    0 is layer_shared's, request 1 has inputs and pages of its own (as in
    _two_requests_worker)."""
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{rank}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, dev)
        n = requests * rows
        plan = layer.layer_plan(
            full=full,
            rows=n,
            chain=rows,
            warm_next=True,
            own_qkvg=True,
            next_qkvg=False,
            check_parity=False,
        )
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        # A draft's taps: each rank's launch stores the whole residual rows
        # into slot 3 of its own copy.
        tap = ctx.zeros((n, 5, HIDDEN), dtype=torch.bfloat16)
        lengths = [length + 100 * b for b in range(requests)]
        ends = [m + rows - 1 for m in lengths]
        sh = inputs.layer_shared(42, length, rows)
        shs = [sh]
        g = torch.Generator().manual_seed(7)
        for b in range(1, requests):
            shs.append(
                dict(
                    sh,
                    a_in=torch.randn(rows, HIDDEN, generator=g).to(torch.bfloat16),
                    h=torch.randn(rows, HIDDEN, generator=g) * 2,
                    table=(
                        int(sh["table"].max())
                        + 1
                        + torch.randperm((ends[b] + 63) // 64, generator=g)
                    ).to(torch.int32),
                )
            )
        # The cache holds every request's pages.
        cache_end = ends[0] if requests == 1 else 3 * max(ends)
        w = inputs.layer_rank_weights(rank, cache_end)
        weights = _pack(rank, dev, sh, ends[0], full, FULL_MODEL)
        own = slice(rank * OWNED, (rank + 1) * OWNED)
        k_cache, v_cache = (w[k].to(kv_dtype).to(dev) for k in ("k_cache", "v_cache"))
        h_in = torch.cat([s["h"][:, own] for s in shs]).contiguous().to(dev)
        a_in = torch.cat([s["a_in"] for s in shs]).to(dev)
        width = max(len(s["table"]) for s in shs)
        table = torch.zeros(requests, width, dtype=torch.int32)
        for b, s in enumerate(shs):
            table[b, : len(s["table"])] = s["table"]
        h_next = torch.empty(n, OWNED, device=dev)
        h_whole = torch.empty(n, HIDDEN, device=dev)
        a_out = torch.empty(n, HIDDEN, dtype=torch.bfloat16, device=dev)

        def launch(
            index: int, step: int, shift: int, compile_only: bool, whole_rows=False
        ) -> None:
            # Each request's rows at its length moved by ``shift``.
            pos = torch.cat(
                [torch.arange(m - 1 + shift, m - 1 + shift + rows) for m in lengths]
            )
            slots = torch.cat(
                [
                    s["table"][p // 64].long() * 64 + p % 64
                    for s, p in zip(shs, pos.view(requests, rows))
                ]
            )
            layer.launch_gluon_muse_spark_layer_gfx950(
                weights,
                h=h_in,
                a=a_in,
                h_out=h_whole if whole_rows else h_next,
                a_out=a_out,
                seq_len=(pos + 1).to(torch.int32).to(dev),
                slot=slots.to(dev),
                page_table=table.to(dev),
                k_cache=k_cache,
                v_cache=v_cache,
                cos_sin=ref.rope_table(max(ends) + 1).to(dev),
                scratch=scratch,
                step=torch.full((1,), step, dtype=torch.int32, device=dev),
                peer_bases=group.bases,
                layer=index,
                chain=rows,
                whole_rows=whole_rows,
                tap=tap,
                tap_slot=3,
                # The warm stage reads weights only: it runs here (on the
                # layer's own QKVG weights) and changes no output.
                warm_next=weights,
                proj_in=None,
                proj_out=None,
                trace_buf=None,
                stuck_rec=None,
                # Launches repeat a layer between barriers, which the check
                # cannot tell from overlapping launches (the qnext chain
                # test checks).
                check_parity=False,
                compile_only=compile_only,
            )

        group.finish_prepare()
        lay = 1 if full else 2
        # Compiling alone runs nothing: the outputs and the scratch keep
        # their fill (until every rank has checked: a peer's launch puts
        # into this scratch). The launch then runs the binary it compiled.
        h_next.fill_(float("nan"))
        launch(lay, 3, 0, compile_only=True)
        torch.cuda.synchronize()
        assert torch.isnan(h_next).all()
        assert not scratch.any()
        dist.barrier()
        with assert_no_triton_compile(layer.gluon_muse_spark_layer_gfx950):
            launch(lay, 3, 0, compile_only=False)
            torch.cuda.synchronize()
        dist.barrier()
        tag = launch_tag(3, lay)
        kernel_pooled = torch.stack(
            [
                payloads(scratch, plan, "cg", POOLED // 2, tag, row=t, copy=lay & 1)
                .view(torch.bfloat16)
                .cpu()
                for t in range(n)
            ]
        )
        hp_own = torch.stack(
            [
                payloads(scratch, plan, "hp", OWNED, tag, row=t)
                .view(torch.float32)
                .cpu()
                for t in range(n)
            ]
        )
        slices = [torch.empty_like(hp_own) for _ in range(WORLD)]
        dist.all_gather(slices, hp_own)
        kernel_hp = torch.cat(slices, dim=1)
        # Each request's rows against the regular path's math of that request.
        refs = [
            _reference(
                s,
                m,
                full,
                kernel_pooled[b * rows : (b + 1) * rows],
                kernel_hp[b * rows : (b + 1) * rows],
                dev,
                FULL_MODEL,
                cache_end,
                kv_dtype=kv_dtype,
                long_splits=full and rows == 8 and requests == 1,
            )
            for b, (s, m) in enumerate(zip(shs, lengths))
        ]
        pooled, hp, gated1, h2, a, gated = (torch.cat(t) for t in zip(*refs))
        # h' sums 8 ranks' BF16 partials: where they cancel, a step of one
        # partial is an absolute error at the row's scale, which the norm
        # carries into beta b.
        err1 = (hp_own - hp[:, own]).abs()
        bound1 = 2**-7 * hp[:, own].abs() + 2**-6 * gated1.amax(-1, keepdim=True)
        assert torch.all(err1 <= bound1), float(err1.max())
        # The pooled row is the BF16 projection of bf16(u), which carries the
        # attention tail's BF16 steps: up to two steps, and near zero an
        # absolute error of the row's scale (the sum cancels).
        for t in range(n):
            atol = 2**-9 * float(pooled[t].float().abs().max())
            torch.testing.assert_close(
                kernel_pooled[t].float(), pooled[t].float(), rtol=2**-6, atol=atol
            )
        # The tap on every rank: each rank's owned h'' in its columns, rounded
        # once to BF16, the other slots untouched.
        parts = [torch.empty_like(h_next.cpu()) for _ in range(WORLD)]
        dist.all_gather(parts, h_next.cpu())
        torch.cuda.synchronize()
        dist.barrier()
        got_tap = tap.cpu()
        assert torch.equal(got_tap[:, 3], torch.cat(parts, dim=1).to(torch.bfloat16))
        assert not got_tap[:, [0, 1, 2, 4]].any()
        err = (h_next.cpu() - h2[:, own]).abs()
        # In the same way, a BF16 step of the projection is an absolute
        # error at the scale of beta y.
        bound = 2**-7 * h2[:, own].abs() + 2**-6 * gated.amax(-1, keepdim=True)
        assert torch.all(err <= bound), float(err.max())
        # The next input is BF16 of h'' after a norm: the same row-scale error.
        for t in range(n):
            atol = 2**-8 * float(a[t].float().abs().max())
            torch.testing.assert_close(
                a_out[t].float().cpu(), a[t].float(), rtol=2**-6, atol=atol
            )
        # Before a regular layer, every rank stores whole residual rows: the
        # gather of the owned columns, bit for bit, and the same next input.
        owned_a_out = a_out.cpu()
        launch(lay, 4, 0, compile_only=True, whole_rows=True)
        torch.cuda.synchronize()
        dist.barrier()
        launch(lay, 4, 0, compile_only=False, whole_rows=True)
        torch.cuda.synchronize()
        dist.barrier()
        assert torch.equal(h_whole.cpu(), torch.cat(parts, dim=1))
        assert torch.equal(a_out.cpu(), owned_a_out)
        dist.barrier()
        # Serving moves the layer index, the step and the length every
        # launch; they are runtime arguments: one binary serves them all.
        # Each step flips the peer copy (layer & 1), as serving does.
        with assert_no_triton_compile(layer.gluon_muse_spark_layer_gfx950):
            for step, (index, shift) in enumerate(
                ((lay + 1, 0), (lay + 18, -1), (lay + 35, -70)), start=4
            ):
                launch(index, step, shift, compile_only=False)
            torch.cuda.synchronize()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_the_kernel_boundary_refuses_experts_of_another_layout():
    """Experts that a regular MoE kernel with another weight layout prepared
    (here the Triton MXFP4 one) are not the layer kernel's: packing them
    raises instead of reading the wrong layout."""
    from tokenspeed_kernel.ops.model.muse_spark.monokernel import (
        prepare_muse_spark_layer,
    )

    dev = torch.device("cuda:0")
    tensors = _layer_tensors(
        0, dev, inputs.layer_shared(42, 3000, 1), 3000, False, FULL_MODEL
    )
    tensors["experts_kernel"] = "triton_mxfp4_precomputed_moe_apply"
    with pytest.raises(ValueError, match="triton_mxfp4_precomputed_moe_apply"):
        prepare_muse_spark_layer(tensors=tensors, max_rows=layer.MAX_ROWS)


# Each kind of layer and each way of selecting the solution, once.
@pytest.mark.parametrize(
    "full, solution",
    [
        pytest.param(False, None, id="False-None"),
        pytest.param(True, "gluon", id="True-gluon"),
    ],
)
def test_the_kernel_boundary_packs_a_layer_for_its_launches(full, solution):
    """The runtime packs a layer through the kernel boundary
    (``prepare_muse_spark_layer``). A forced solution selects the layer's
    prepare and decode kernels each of its own op: the gluon prepare packs
    the layer, and the gluon layer launch runs it."""
    from tokenspeed_kernel.ops.model.muse_spark.monokernel import (
        FusedDecodeLayer,
        prepare_muse_spark_layer,
    )

    dev = torch.device("cuda:0")
    tensors = _layer_tensors(
        0, dev, inputs.layer_shared(42, 3000, 1), 3000, full, FULL_MODEL
    )
    tensors["experts_kernel"] = "gluon_mxfp4_precomputed_moe_apply"
    fused = prepare_muse_spark_layer(
        tensors=tensors, max_rows=layer.MAX_ROWS, solution=solution
    )

    assert isinstance(fused, FusedDecodeLayer)
    assert fused.weights.full is full and fused.weights.rank == 0
    assert fused.decode.name == "gluon_muse_spark_layer_gfx950"


def test_one_binary_serves_every_layer_step_and_length():
    """What serving changes from launch to launch (the layer index, the step,
    the lengths, page-table widths and the KV slots) reaches the kernel at
    runtime: compiling the launches for one GPU's rank finds the first
    launch's binary. A new row count is a new plan, which the guard must
    see compile. A sliding layer: a full one takes the same runtime
    arguments and reads fewer of them (no RoPE)."""
    full, rows, length = False, 8, 900
    end = length + rows - 1
    dev = torch.device("cuda:0")
    sh = inputs.layer_shared(42, length, rows)
    w = inputs.layer_rank_weights(0, end)
    weights = _pack(0, dev, sh, end, full, FULL_MODEL)
    k_cache, v_cache = w["k_cache"].to(dev), w["v_cache"].to(dev)
    # Compiling alone reads none of these: plain device memory stands in for
    # the symmetric heap and the peers.
    widest = layer.layer_plan(
        full=full,
        rows=rows,
        chain=rows,
        warm_next=True,
        own_qkvg=True,
        next_qkvg=False,
        check_parity=False,
    )
    scratch = torch.zeros(widest.scratch_pairs, dtype=torch.int64, device=dev)
    peer_bases = torch.zeros(WORLD, dtype=torch.int64, device=dev)

    def compile_launch(
        index: int, step: int, seq_len: int, rows: int, width: int
    ) -> None:
        pos = torch.arange(seq_len - 1, seq_len - 1 + rows)
        slots = sh["table"][pos // 64].long() * 64 + pos % 64
        table = torch.zeros(1, width, dtype=torch.int32)
        table[0, : len(sh["table"])] = sh["table"]
        layer.launch_gluon_muse_spark_layer_gfx950(
            weights,
            h=torch.zeros(rows, OWNED, device=dev),
            a=torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device=dev),
            h_out=torch.empty(rows, OWNED, device=dev),
            a_out=torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=dev),
            seq_len=(pos + 1).to(torch.int32).to(dev),
            slot=slots.to(dev),
            page_table=table.to(dev),
            k_cache=k_cache,
            v_cache=v_cache,
            cos_sin=ref.rope_table(end + 1).to(dev),
            scratch=scratch,
            step=torch.full((1,), step, dtype=torch.int32, device=dev),
            peer_bases=peer_bases,
            layer=index,
            chain=rows,
            whole_rows=False,
            tap=torch.zeros(rows, 5, HIDDEN, dtype=torch.bfloat16, device=dev),
            tap_slot=3,
            warm_next=weights,
            proj_in=None,
            proj_out=None,
            trace_buf=None,
            stuck_rec=None,
            check_parity=False,
            compile_only=True,
        )

    lay = 1 if full else 2
    compile_launch(lay, 3, length, rows, 16)
    # Widths cross Triton's divisibility-by-16 specialization boundary.
    with assert_no_triton_compile(layer.gluon_muse_spark_layer_gfx950):
        for step, (index, seq_len, width) in enumerate(
            (
                (lay + 1, length, 16),
                (lay + 18, length - 1, 17),
                (lay + 35, length - 70, 31),
                (lay + 36, length, 48),
            ),
            start=4,
        ):
            compile_launch(index, step, seq_len, rows, width)
    # The guard is live: a row count the server did not warm compiles.
    with pytest.raises(AssertionError, match="compiled 1 new"):
        with assert_no_triton_compile(layer.gluon_muse_spark_layer_gfx950):
            compile_launch(lay, 8, length, rows - 1, 16)


# Serving admits a request's verify of 1 to 8 rows (any draft width): 2 to 4
# rows pad the 16 MFMA rows in several blocks, 5 to 7 in one.
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 6, 8])
@pytest.mark.parametrize("full", [False, True])
def test_layer_matches_the_regular_path_math(full, rows):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(
            _worker,
            args=(init_method, 3000, full, rows, 1, torch.bfloat16),
            nprocs=WORLD,
            join=True,
        )


def _front_worker(
    rank: int,
    init_method: str,
    length: int,
    full: bool,
    rows: int,
    kv_dtype: torch.dtype,
) -> None:
    """One request of ``rows`` rows through a sliding layer's launch that
    projects the next layer's q | k | v, then through the front launch of a
    boundary layer (``full``: its attention) with and without that
    projection."""
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{rank}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, dev)
        end = length + rows - 1
        plan = layer.layer_plan(
            full=full,
            rows=rows,
            chain=rows,
            warm_next=False,
            own_qkvg=True,
            next_qkvg=False,
            check_parity=False,
        )
        # A front shares the layers' scratch, in the same places.
        for own_qkvg in (True, False):
            other = front.front_plan(
                full=full, rows=rows, chain=rows, own_qkvg=own_qkvg
            )
            assert other.scratch_pairs == plan.scratch_pairs
            assert _layout(other) == _layout(plan)
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        sh = inputs.layer_shared(42, length, rows)
        w = inputs.layer_rank_weights(rank, end)
        tensors = _layer_tensors(rank, dev, sh, end, full, FULL_MODEL)
        packed = pack_layer(**tensors)
        names = {f.name for f in dataclasses.fields(FrontWeights)}
        fused = pack_front(**{k: v for k, v in tensors.items() if k in names})
        own = slice(rank * OWNED, (rank + 1) * OWNED)
        proj = torch.zeros(rows, int(PROJ_WORDS), dtype=torch.int32, device=dev)
        table, cos_sin = sh["table"][None].to(dev), ref.rope_table(end + 1).to(dev)
        fresh = [w[k].to(kv_dtype).to(dev) for k in ("k_cache", "v_cache")]

        def positions(shift: int) -> dict[str, torch.Tensor]:
            pos = torch.arange(length - 1 + shift, end + shift)
            slot = sh["table"][pos // 64].long() * 64 + pos % 64
            return dict(seq_len=(pos + 1).to(torch.int32).to(dev), slot=slot.to(dev))

        def step_of(step: int) -> torch.Tensor:
            return torch.full((1,), step, dtype=torch.int32, device=dev)

        def meet() -> None:
            torch.cuda.synchronize()
            dist.barrier()

        def launch_layer(index, weights, h, a, caches, proj_out):
            h_out = torch.empty(rows, OWNED, device=dev)
            a_out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
            layer.launch_gluon_muse_spark_layer_gfx950(
                weights,
                h=h,
                a=a,
                h_out=h_out,
                a_out=a_out,
                **positions(0),
                page_table=table,
                k_cache=caches[0],
                v_cache=caches[1],
                cos_sin=cos_sin,
                scratch=scratch,
                step=step_of(3),
                peer_bases=group.bases,
                layer=index,
                chain=rows,
                whole_rows=False,
                tap=None,
                tap_slot=None,
                warm_next=None if proj_out is None else packed,
                proj_in=None,
                proj_out=proj_out,
                trace_buf=None,
                stuck_rec=None,
                check_parity=False,
                compile_only=False,
            )
            meet()
            return h_out, a_out

        def launch_front(
            index, h, a, caches, proj_in, *, step=3, shift=0, compile_only=False
        ):
            out = dict(
                h_mid_out=torch.full((rows, HIDDEN), float("nan"), device=dev),
                pooled_out=torch.zeros(rows, POOLED, dtype=torch.bfloat16, device=dev),
                topk_ids_out=torch.full((rows, 8), -1, dtype=torch.int32, device=dev),
                topk_weights_out=torch.zeros(rows, 8, device=dev),
            )
            at = positions(shift)
            front.launch_gluon_muse_spark_front_gfx950(
                scratch=scratch,
                step=step_of(step),
                layer=index,
                peer_bases=group.bases,
                attn_ops=(
                    fused.qkvg,
                    a,
                    at["seq_len"],
                    at["slot"],
                    table,
                    *caches,
                    cos_sin,
                    fused.o,
                    h,
                    fused.alpha1,
                    fused.beta1,
                    fused.pre_gain,
                ),
                table_stride=table.stride(0),
                router_w=fused.router,
                router_bias=fused.router_bias,
                w_pool=fused.pool,
                pre_exp_gain=fused.pre_exp_gain,
                **out,
                proj_in=proj_in,
                full=full,
                rows=rows,
                chain=rows,
                rank=rank,
                own_qkvg=proj_in is None,
                compile_only=compile_only,
            )
            meet()
            return {k: v.cpu() for k, v in out.items()}

        group.finish_prepare()
        h_in, a_in = sh["h"][:, own].contiguous().to(dev), sh["a_in"].to(dev)

        # Compiling alone runs nothing.
        launch_front(1, h_in, a_in, fresh, None, compile_only=True)
        assert not scratch.any()
        dist.barrier()
        caches = [c.clone() for c in fresh]
        got = launch_front(1, h_in, a_in, caches, None)

        # Against the regular path's math, with the bounds of _worker.
        hp, gated1, pooled, ids, route_weights = _front_reference(
            sh,
            length,
            full,
            FULL_MODEL,
            end,
            kv_dtype=kv_dtype,
            long_splits=full and rows == 8,
        )
        err = (got["h_mid_out"] - hp).abs()
        bound = 2**-7 * hp.abs() + 2**-6 * gated1.amax(-1, keepdim=True)
        assert torch.all(err <= bound), float(err.max())
        # Two scores one rounding apart may come in either order.
        ids, order = ids.long().sort(-1)
        got_ids, got_order = got["topk_ids_out"].long().sort(-1)
        assert torch.equal(got_ids, ids)
        torch.testing.assert_close(
            got["topk_weights_out"].gather(-1, got_order),
            route_weights.float().gather(-1, order),
            rtol=2**-6,
            atol=0,
        )
        p = pooled.float()
        expert_input = (
            p * torch.rsqrt(p.pow(2).mean(1, keepdim=True) + 1e-5) * sh["pre_exp_gain"]
        )
        for t in range(rows):
            atol = 2**-9 * float(expert_input[t].abs().max())
            torch.testing.assert_close(
                got["pooled_out"][t].float(), expert_input[t], rtol=2**-6, atol=atol
            )

        # The layer's own launch has the same residual after attention and
        # writes the same cache rows, bit for bit.
        layer_caches = [c.clone() for c in fresh]
        launch_layer(2, packed, h_in, a_in, layer_caches, None)
        hp_own = torch.stack(
            [
                payloads(scratch, plan, "hp", OWNED, launch_tag(3, 2), row=t)
                .view(torch.float32)
                .cpu()
                for t in range(rows)
            ]
        )
        assert torch.equal(got["h_mid_out"][:, own], hp_own)
        for mine, theirs, before in zip(caches, layer_caches, fresh):
            assert torch.equal(mine, theirs)
            assert not torch.equal(mine, before)

        # One binary serves every layer index, step and length.
        with assert_no_triton_compile(front.gluon_muse_spark_front_gfx950):
            launch_front(19, h_in, a_in, caches, None, step=4, shift=-1)
            launch_front(36, h_in, a_in, caches, None, step=5, shift=-70)

        # A front that takes the projection of the launch before gives the
        # bits of one that projects its own rows. (A launch of one row
        # projects no next layer.)
        if rows > 1:
            before = dataclasses.replace(packed, full=False)
            h, a = launch_layer(3, before, h_in, a_in, [c.clone() for c in fresh], proj)
            handed = [c.clone() for c in fresh]
            own_caches = [c.clone() for c in fresh]
            got = launch_front(4, h, a, handed, proj)
            want = launch_front(5, h, a, own_caches, None)
            for name, value in want.items():
                assert torch.equal(got[name], value), name
            for mine, theirs in zip(handed, own_caches):
                assert torch.equal(mine, theirs)
    finally:
        dist.destroy_process_group()


# Every row count of a sliding and a full layer. Then the FP8 cache that is
# served, with keys enough for each way a full launch divides one long
# request's attention.
@pytest.mark.parametrize(
    "full, rows, length, kv_dtype",
    [
        (full, rows, 3000, torch.bfloat16)
        for full in (False, True)
        for rows in range(1, 9)
    ]
    + [
        (full, rows, length, torch.float8_e4m3fn)
        for full, rows, length in (
            (False, 1, 3000),
            (False, 8, 3000),
            (True, 8, 3000),
            (True, 8, int(attention.LONG_KEYS) + 1),
            (True, 8, int(attention.LONG_SPLIT_KEYS) + 1),
        )
    ],
)
def test_front_matches_the_regular_path_math(full, rows, length, kv_dtype):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(
            _front_worker,
            args=(init_method, length, full, rows, kv_dtype),
            nprocs=WORLD,
            join=True,
        )


# 3000 and 8191 keys give an attn task of a full launch of two requests of 8
# rows one chunk of keys (and request 1, at 8291, two).
@pytest.mark.parametrize("length", [3000, 8191])
def test_two_requests_of_8_rows_in_a_full_launch_match_the_regular_path_math(
    length,
):
    """Such a launch runs two splits an attn task, one task a CTA. Each
    request's rows are checked against the regular path's math, as one
    request's are."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(
            _worker,
            args=(init_method, length, True, 8, 2, torch.bfloat16),
            nprocs=WORLD,
            join=True,
        )


# 8191 keys give an attn task of a full launch of one request of 8 rows one
# chunk of keys (64 a key group), 9000 two. At 3000
# (test_layer_matches_the_regular_path_math) a task's keys fit in key group
# 0, and group 1 holds only the last task's launch tokens. Past LONG_KEYS an
# FP8 cache's keys take FP8 products. Past WIDE_KEYS, and with an FP8 cache past
# LONG_SPLIT_KEYS, the attn_wide tasks run too, on the CTAs of the launch's qkvg
# and gate tasks.
@pytest.mark.parametrize(
    "length, kv_dtype",
    [
        (8191, torch.bfloat16),
        (9000, torch.bfloat16),
        (int(attention.WIDE_KEYS) + 1, torch.bfloat16),
        (int(attention.LONG_KEYS) + 1, torch.float8_e4m3fn),
        (int(attention.LONG_SPLIT_KEYS) + 1, torch.float8_e4m3fn),
    ],
)
def test_a_request_of_8_rows_in_a_full_launch_matches_the_regular_path_math(
    length, kv_dtype
):
    """Such a launch keeps FULL_SPLITS splits, two an attn task (one a key
    group, each over its half of every chunk) or one a CTA, so its sums run
    in another order than those of a launch of fewer rows. Its rows are
    checked against the regular path's math, as those of every other launch
    are."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(
            _worker,
            args=(init_method, length, True, 8, 1, kv_dtype),
            nprocs=WORLD,
            join=True,
        )


def _tap_context_worker(rank: int, init_method: str) -> None:
    """Five launches store a draft's five taps, then the draft's context write
    reads them; the same write on the taps the regular capture would hand it
    (each launch's whole h'' rows, rounded once to BF16) gives the same draft
    cache bytes."""
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{rank}")
        ctx = get_or_create_context(heap_size=512 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, dev)
        rows, length, taps_n = 8, 3000, 5
        plans = [
            layer.layer_plan(
                full=full,
                rows=rows,
                chain=rows,
                warm_next=True,
                own_qkvg=True,
                next_qkvg=False,
                check_parity=False,
            )
            for full in (False, True)
        ]
        scratch = ctx.zeros((max(p.scratch_pairs for p in plans),), dtype=torch.int64)
        tap = ctx.zeros((rows, taps_n, HIDDEN), dtype=torch.bfloat16)
        c_plan = draft_context.context_plan(rows)
        c_scratch = ctx.zeros((c_plan.scratch_pairs,), dtype=torch.int64)
        group.finish_prepare()
        own = slice(rank * OWNED, (rank + 1) * OWNED)
        end = length + rows - 1
        captured = []
        # The served draft's taps follow sliding and full layers alike.
        for slot, full in enumerate((False, True, False, True, False)):
            sh = inputs.layer_shared(40 + slot, length, rows)
            w = inputs.layer_rank_weights(rank, end)
            weights = _pack(rank, dev, sh, end, full, FULL_MODEL)
            h_next = torch.empty(rows, OWNED, device=dev)
            pos = torch.arange(length - 1, length - 1 + rows)
            slots = sh["table"][pos // 64].long() * 64 + pos % 64
            for compile_only in (True, False):
                layer.launch_gluon_muse_spark_layer_gfx950(
                    weights,
                    h=sh["h"][:, own].contiguous().to(dev),
                    a=sh["a_in"].to(dev),
                    h_out=h_next,
                    a_out=torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=dev),
                    seq_len=(pos + 1).to(torch.int32).to(dev),
                    slot=slots.to(dev),
                    page_table=sh["table"].to(dev),
                    k_cache=w["k_cache"].to(dev),
                    v_cache=w["v_cache"].to(dev),
                    cos_sin=ref.rope_table(end + 1).to(dev),
                    scratch=scratch,
                    step=torch.full((1,), 3 + slot, dtype=torch.int32, device=dev),
                    peer_bases=group.bases,
                    layer=1 + slot,
                    chain=rows,
                    whole_rows=False,
                    tap=tap,
                    tap_slot=slot,
                    warm_next=weights,
                    proj_in=None,
                    proj_out=None,
                    trace_buf=None,
                    stuck_rec=None,
                    check_parity=False,
                    compile_only=compile_only,
                )
                torch.cuda.synchronize()
                dist.barrier()
            # What the regular capture hands the draft for this tap: the
            # whole h'' rows entering the next layer, rounded once to BF16.
            parts = [torch.empty_like(h_next.cpu()) for _ in range(WORLD)]
            dist.all_gather(parts, h_next.cpu())
            captured.append(torch.cat(parts, dim=1).to(torch.bfloat16))
        regular = torch.stack(captured, dim=1)  # [rows, taps, 8192]
        assert torch.equal(tap.cpu(), regular)

        # The draft's context write on the stored taps and on the captured
        # ones: the same kernel on the same bytes writes the same cache rows.
        g = torch.Generator(device=dev).manual_seed(7)

        def randn(*shape, std, gen=g):
            return (torch.randn(*shape, generator=gen, device=dev) * std).to(
                torch.bfloat16
            )

        fc = randn(HIDDEN, taps_n * HIDDEN, std=0.005)
        mine = torch.Generator(device=dev).manual_seed(700 + rank)
        weights = draft_context.pack_draft_context(
            {
                "fc": fc[rank * HIDDEN // WORLD : (rank + 1) * HIDDEN // WORLD],
                "hidden_norm": (1 + randn(HIDDEN, std=0.1).float()).to(torch.bfloat16),
                **{
                    f"qkv_{i}": randn(1280, HIDDEN, std=0.01, gen=mine)
                    for i in range(5)
                },
                **{
                    f"k_norm_{i}": (1 + randn(128, std=0.1, gen=mine).float()).to(
                        torch.bfloat16
                    )
                    for i in range(5)
                },
            },
            rank,
        )
        positions = torch.arange(length, length + rows, dtype=torch.int32, device=dev)
        cache_slots = torch.arange(100, 100 + rows, dtype=torch.int32, device=dev)
        # The draft's RoPE table is FP32 [positions, 128] (128-wide heads),
        # not the target layer's 64-wide one.
        inv = 1.0 / (500000.0 ** (torch.arange(0, 128, 2, device=dev).float() / 128))
        angle = torch.arange(length + rows + 1, device=dev).float()[:, None] * inv
        cos_sin = torch.cat([angle.cos(), angle.sin()], dim=-1)
        written = []
        for step, taps in (
            (3, tap.view(rows, -1)),
            (4, regular.to(dev).view(rows, -1)),
        ):
            k_caches = tuple(
                torch.zeros(512, 1, 128, dtype=torch.bfloat16, device=dev)
                for _ in range(5)
            )
            v_caches = tuple(torch.zeros_like(k) for k in k_caches)
            for compile_only in (True, False):
                draft_context.launch_gluon_muse_spark_draft_context_gfx950(
                    weights,
                    taps=taps.contiguous(),
                    positions=positions,
                    slots=cache_slots,
                    k_caches=k_caches,
                    v_caches=v_caches,
                    cos_sin=cos_sin,
                    scratch=c_scratch,
                    step=torch.full((1,), step, dtype=torch.int32, device=dev),
                    peer_bases=group.bases,
                    trace_buf=None,
                    compile_only=compile_only,
                )
                torch.cuda.synchronize()
                dist.barrier()
            written.append([c.cpu() for c in k_caches + v_caches])
        for stored, captured_ in zip(*written):
            assert torch.equal(stored, captured_)
        assert any(c.any() for c in written[0])
    finally:
        dist.destroy_process_group()


def _zero_shard_worker(
    me: int, init_method: str, length: int, full: bool, rows: int, present
) -> None:
    """Process ``me`` runs rank program ``present[me]`` of the zero-shard
    model (:class:`_Shards`) with the other process; the host writes the
    absent ranks' exact puts (zeros) before the launch. Checks the present
    ranks' outputs against the reference as :func:`_worker` does, and that
    the columns the absent ranks own stay zero."""
    torch.cuda.set_device(me)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=me,
        world_size=len(present),
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{me}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, me, dev)
        rank = present[me]
        shards = _Shards(present)
        plan = layer.layer_plan(
            full=full,
            rows=rows,
            chain=rows,
            warm_next=False,
            own_qkvg=True,
            next_qkvg=False,
            check_parity=False,
            standins=standins.absent_ranks(present),
        )
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        ghost = torch.zeros_like(scratch)
        bases = standins.peer_bases(group.bases, present, me, scratch, ghost)
        end = length + rows - 1
        sh = shards.shared(42, length, rows)
        w = shards.rank_weights(rank, end)
        weights = _pack(rank, dev, sh, end, full, shards)
        own = slice(rank * OWNED, (rank + 1) * OWNED)
        h_next = torch.empty(rows, OWNED, device=dev)
        a_out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
        pos = torch.arange(length - 1, length - 1 + rows)
        slots = sh["table"][pos // 64].long() * 64 + pos % 64
        lay, step = (1 if full else 2), 3
        group.finish_prepare()
        standins.standin_fill(
            scratch,
            plan,
            present,
            [(0, t) for t in range(rows)],
            step,
            lay,
            lay & 1,
            True,
        )
        layer.launch_gluon_muse_spark_layer_gfx950(
            weights,
            h=sh["h"][:, own].contiguous().to(dev),
            a=sh["a_in"].to(dev),
            h_out=h_next,
            a_out=a_out,
            seq_len=(pos + 1).to(torch.int32).to(dev),
            slot=slots.to(dev),
            page_table=sh["table"].to(dev),
            k_cache=w["k_cache"].to(dev),
            v_cache=w["v_cache"].to(dev),
            cos_sin=ref.rope_table(end + 1).to(dev),
            scratch=scratch,
            step=torch.full((1,), step, dtype=torch.int32, device=dev),
            peer_bases=bases,
            layer=lay,
            chain=rows,
            whole_rows=False,
            tap=None,
            tap_slot=None,
            warm_next=None,
            proj_in=None,
            proj_out=None,
            trace_buf=None,
            stuck_rec=None,
            check_parity=False,
            compile_only=False,
            standins=standins.absent_ranks(present),
        )
        torch.cuda.synchronize()
        dist.barrier()
        tag = launch_tag(step, lay)
        kernel_pooled = torch.stack(
            [
                payloads(scratch, plan, "cg", POOLED // 2, tag, row=t, copy=lay & 1)
                .view(torch.bfloat16)
                .cpu()
                for t in range(rows)
            ]
        )
        hp_own = torch.stack(
            [
                payloads(scratch, plan, "hp", OWNED, tag, row=t)
                .view(torch.float32)
                .cpu()
                for t in range(rows)
            ]
        )
        # The absent ranks' h' columns are zero in this model.
        slices = [torch.empty_like(hp_own) for _ in present]
        dist.all_gather(slices, hp_own)
        kernel_hp = torch.zeros(rows, HIDDEN)
        for r, part in zip(present, slices):
            kernel_hp[:, r * OWNED : (r + 1) * OWNED] = part
        pooled, hp, gated1, h2, a, gated = _reference(
            sh,
            length,
            full,
            kernel_pooled,
            kernel_hp,
            dev,
            shards,
            end,
            kv_dtype=torch.bfloat16,
            long_splits=full and rows == 8,
        )
        # The model is what the stand-ins claim: the absent ranks' columns of
        # the reference's results are zero, and so are the kernel's.
        absent_cols = shards.absent_columns(HIDDEN, OWNED)
        absent_pooled = shards.absent_columns(POOLED, POOLED // WORLD)
        assert not hp[:, absent_cols].any() and not h2[:, absent_cols].any()
        assert not pooled[:, absent_pooled].float().any()
        assert not kernel_pooled[:, absent_pooled].float().any()
        assert not a_out.cpu()[:, absent_cols].float().any()
        # The routes reach the present ranks' expert shards.
        assert pooled[:, ~absent_pooled].float().abs().amax() > 0
        # As _worker: h', the pooled row, h'' and the next input, bounded.
        err1 = (hp_own - hp[:, own]).abs()
        bound1 = 2**-7 * hp[:, own].abs() + 2**-6 * gated1.amax(-1, keepdim=True)
        assert torch.all(err1 <= bound1), float(err1.max())
        # The pooled row follows from the kernel's own MoE input (as the MoE
        # tail's test checks h'' from the kernel's combined row), link by
        # link, each with a derived bound. The eight-GPU check's tolerance,
        # rtol 2^-6 plus 2^-9 of the row's largest value, assumes a row of
        # 4096 non-zero values: here 1024 are, so its largest value sits
        # ~11 % lower against the same per-value error (measured on 8 and 2
        # GPUs) and the check fails on that alone.
        # u, the MoE input every rank published (xin), from the kernel's h':
        # one BF16 rounding of the FP32 norm (whose FP32 slack is far below
        # 2^-10 of it).
        u_k = torch.stack(
            [
                words(scratch, plan, "xin", HIDDEN // 2, row=t, copy=lay & 1)
                .view(torch.bfloat16)
                .cpu()
                for t in range(rows)
            ]
        )
        hp64 = kernel_hp.double()
        u64 = (
            hp64
            * torch.rsqrt(hp64.pow(2).mean(-1, keepdim=True) + 1e-5)
            * sh["pre_gain"].double()
        )
        err = (u_k.double() - u64).abs()
        assert torch.all(err <= 2**-8 * u64.abs() * (1 + 2**-10)), float(err.max())
        # The pooled row: the BF16 GEMM of that u by the pooler's rows.
        w_pool = torch.cat(
            [shards.rank_weights(r, end)["w_pool"] for r in range(WORLD)]
        )
        want, bound = ref.bf16_gemm(u_k, w_pool)
        err = (kernel_pooled.double() - want).abs()
        assert torch.all(err <= bound), float((err / bound.clamp_min(1e-30)).max())
        err = (h_next.cpu() - h2[:, own]).abs()
        bound = 2**-7 * h2[:, own].abs() + 2**-6 * gated.amax(-1, keepdim=True)
        assert torch.all(err <= bound), float(err.max())
        for t in range(rows):
            atol = 2**-8 * float(a[t].float().abs().max())
            torch.testing.assert_close(
                a_out[t].float().cpu(), a[t].float(), rtol=2**-6, atol=atol
            )
    finally:
        dist.destroy_process_group()


def test_the_launches_taps_feed_the_draft_context_as_the_capture_would():
    """The served draft's taps (rows of the residual entering layers 2, 17,
    31, 45 and 60) come from the launches' tap stores; the draft's context
    write must see exactly the bytes the regular capture would give it."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(_tap_context_worker, args=(init_method,), nprocs=WORLD, join=True)


def _two_gpu_cases(first: tuple, second: tuple) -> list:
    """``(full, rows, present)`` of a two-GPU layer test: pairs 01 and 45 run
    the two ``(full, rows)`` of ``first``, pairs 23 and 67 those of
    ``second``. Each holds both kinds of layer and both row counts, so every
    rank program runs both, and every ``(full, rows)`` runs on four rank
    programs. The two tests below swap ``first`` and ``second``: between
    them every rank program runs every ``(full, rows)``."""
    return [
        pytest.param(full, rows, present, id=f"{full}-{rows}-{pair_id}")
        for i, (present, pair_id) in enumerate(zip(standins.PAIRS, standins.PAIR_IDS))
        for full, rows in (first if i % 2 == 0 else second)
    ]


# One decode row, or a verify's 8 rows; a sliding or a full layer.
_SLIDING_DECODE_FULL_VERIFY = ((False, 1), (True, 8))
_SLIDING_VERIFY_FULL_DECODE = ((False, 8), (True, 1))


@pytest.mark.parametrize(
    "full, rows, present",
    _two_gpu_cases(_SLIDING_DECODE_FULL_VERIFY, _SLIDING_VERIFY_FULL_DECODE),
)
def test_zero_shard_layer_matches_the_regular_path_math_on_two_gpus(
    full, rows, present
):
    """The production TP8 rank programs ``present`` on two GPUs, in a
    zero-shard model (:class:`_Shards`) whose six other ranks put exactly
    zero, which the host writes for them: the present ranks' h', pooled
    row, h'' and next input match the reference within the bounds of
    :func:`test_layer_matches_the_regular_path_math`, and the absent
    ranks' columns stay zero. With two non-zero terms per sum it cannot
    check the rank order of a sum over eight ranks (see
    :mod:`muse_spark_standins`)."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires 2 GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(
            _zero_shard_worker,
            args=(init_method, 3000, full, rows, present),
            nprocs=2,
            join=True,
        )


def _two_requests_worker(
    rank: int, init_method: str, full: bool, rows: int, present
) -> None:
    """``rows``: each request's rows (1: a decode token, 8: a verify of 7
    draft tokens). ``present``: None for the whole TP8 group, one process a
    rank; or the two rank programs that run (process ``i`` runs
    ``present[i]``) while the host writes the other ranks' puts as keyed
    stand-ins (:func:`muse_spark_standins.standin_fill`)."""
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=WORLD if present is None else len(present),
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{rank}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, dev)
        me = rank
        absent = ()
        if present is not None:
            rank = present[me]  # the rank program this process runs
            absent = standins.absent_ranks(present)
        plan = layer.layer_plan(
            full=full,
            rows=2 * rows,
            chain=rows,
            warm_next=False,
            own_qkvg=True,
            next_qkvg=False,
            check_parity=False,
        )
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        if present is None:
            bases = group.bases
        else:
            ghost = torch.zeros_like(scratch)
            bases = standins.peer_bases(group.bases, present, me, scratch, ghost)
        own = slice(rank * OWNED, (rank + 1) * OWNED)
        lengths = (3000, 3100)
        ends = [n + rows - 1 for n in lengths]
        # Request 0 is layer_shared's; request 1 has inputs and pages of its own.
        sh = inputs.layer_shared(42, lengths[0], rows)
        g = torch.Generator().manual_seed(7)
        reqs = [
            dict(a=sh["a_in"], h=sh["h"], table=sh["table"]),
            dict(
                a=torch.randn(rows, HIDDEN, generator=g).to(torch.bfloat16),
                h=torch.randn(rows, HIDDEN, generator=g) * 2,
                table=(
                    int(sh["table"].max())
                    + 1
                    + torch.randperm((ends[1] + 63) // 64, generator=g)
                ).to(torch.int32),
            ),
        ]
        w = inputs.layer_rank_weights(rank, 3 * max(ends))
        weights = _pack(rank, dev, sh, ends[1], full, FULL_MODEL)
        cos_sin = ref.rope_table(max(ends) + 1).to(dev)
        for b, r in enumerate(reqs):
            pos = torch.arange(lengths[b] - 1, lengths[b] - 1 + rows)
            r["seq_len"] = (pos + 1).to(torch.int32)
            r["slot"] = r["table"][pos // 64].long() * 64 + pos % 64

        def launch(rs, step, k_cache, v_cache):
            n = len(rs) * rows
            if present is not None:
                # The same stand-ins for a request's rows wherever they sit.
                keys = [(b, i) for b, _ in rs for i in range(rows)]
                launch_plan = layer.layer_plan(
                    full=full,
                    rows=n,
                    chain=rows,
                    warm_next=False,
                    own_qkvg=True,
                    next_qkvg=False,
                    check_parity=False,
                    standins=absent,
                )
                lay = 1 if full else 2
                standins.standin_fill(
                    scratch, launch_plan, present, keys, step, lay, lay & 1, False
                )
            h_out = torch.empty(n, OWNED, device=dev)
            a_out = torch.empty(n, HIDDEN, dtype=torch.bfloat16, device=dev)
            rs = [r for _, r in rs]
            width = max(len(r["table"]) for r in rs)
            table = torch.zeros(len(rs), width, dtype=torch.int32)
            for b, r in enumerate(rs):
                table[b, : len(r["table"])] = r["table"]
            layer.launch_gluon_muse_spark_layer_gfx950(
                weights,
                h=torch.cat([r["h"][:, own] for r in rs]).contiguous().to(dev),
                a=torch.cat([r["a"] for r in rs]).to(dev),
                h_out=h_out,
                a_out=a_out,
                seq_len=torch.cat([r["seq_len"] for r in rs]).to(dev),
                slot=torch.cat([r["slot"] for r in rs]).to(dev),
                page_table=table.to(dev),
                k_cache=k_cache,
                v_cache=v_cache,
                cos_sin=cos_sin,
                scratch=scratch,
                step=torch.full((1,), step, dtype=torch.int32, device=dev),
                peer_bases=bases,
                layer=1 if full else 2,
                chain=rows,
                whole_rows=False,
                tap=None,
                tap_slot=None,
                warm_next=None,
                proj_in=None,
                proj_out=None,
                trace_buf=None,
                stuck_rec=None,
                # Repeats one layer between barriers (see _worker).
                check_parity=False,
                compile_only=False,
                standins=absent,
            )
            torch.cuda.synchronize()
            dist.barrier()
            return h_out.cpu(), a_out.cpu()

        group.finish_prepare()
        caches = [w["k_cache"].to(dev), w["v_cache"].to(dev)]
        apart = [c.clone() for c in caches]
        one = [launch([(b, r)], 3 + b, *apart) for b, r in enumerate(reqs)]
        together = [c.clone() for c in caches]
        h2, a2 = launch(list(enumerate(reqs)), 5, *together)
        # The caches are the same bits: the cache writes do not read the
        # attention.
        assert torch.equal(together[0], apart[0])
        assert torch.equal(together[1], apart[1])
        # Every row's arithmetic is its own: the same values as each
        # request in a launch of its own. A row's FP32 sums reduce across
        # lanes in a tree that the launch's row count shapes, so the FP32
        # residual may differ by a rounding step of a row factor (an
        # absolute error at the row's scale), and the next input, its BF16
        # norm, may then round a value the other way.
        want = torch.cat([o[0] for o in one])
        scale = want.abs().amax(dim=1, keepdim=True)
        want_a = torch.cat([o[1] for o in one]).float()
        assert torch.all((h2 - want).abs() <= 2**-21 * scale)
        assert torch.all((a2.float() - want_a).abs() <= 2**-7 * want_a.abs())
    finally:
        dist.destroy_process_group()


# Rows a request: serving admits two requests of 1 to 8 rows each; the odd
# counts make launches that pad to a power of two.
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("full", [False, True])
def test_two_requests_in_one_launch_match_their_own_launches(full, rows):
    """The verify rows of two requests (their own lengths and page tables)
    in one launch give what each request's own launch gives: the same
    caches, and the same h and a."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(
            _two_requests_worker,
            args=(init_method, full, rows, None),
            nprocs=WORLD,
            join=True,
        )


@pytest.mark.parametrize(
    "full, rows, present",
    _two_gpu_cases(_SLIDING_VERIFY_FULL_DECODE, _SLIDING_DECODE_FULL_VERIFY),
)
def test_two_requests_in_one_launch_match_their_own_launches_on_two_gpus(
    full, rows, present
):
    """As :func:`test_two_requests_in_one_launch_match_their_own_launches`,
    with two rank programs (the production TP8 binaries) on two GPUs and
    the host writing the other six ranks' puts as stand-ins keyed by
    request and row, so the launch of both requests and each request's own
    launch read the same values. Checks the present ranks' arithmetic and
    their exchange over the GPU links, not the absent ranks' (see
    :mod:`muse_spark_standins` for what two GPUs cannot check)."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires 2 GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(
            _two_requests_worker,
            args=(init_method, full, rows, present),
            nprocs=2,
            join=True,
        )


def _shift_worker(
    rank: int, init_method: str, kinds: tuple[bool, ...], requests: int, chain: int
) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{rank}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, dev)
        # Requests of ``chain`` rows (verifies of chain - 1 draft tokens), each
        # its own length and pages; two of 8 rows make a launch of 16.
        rows = chain * requests
        lengths = (3000, 3100)[:requests]
        ends = [n + chain - 1 for n in lengths]
        plan = layer.layer_plan(
            full=False,
            rows=rows,
            chain=chain,
            warm_next=False,
            own_qkvg=True,
            next_qkvg=False,
            check_parity=True,
        )
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        # Request 0 is layer_shared's; request 1 has inputs and pages of its
        # own (as in _two_requests_worker).
        sh = inputs.layer_shared(42, lengths[0], chain)
        g = torch.Generator().manual_seed(7)
        reqs = [dict(a=sh["a_in"], h=sh["h"], table=sh["table"])]
        for b in range(1, requests):
            reqs.append(
                dict(
                    a=torch.randn(chain, HIDDEN, generator=g).to(torch.bfloat16),
                    h=torch.randn(chain, HIDDEN, generator=g) * 2,
                    table=(
                        int(sh["table"].max())
                        + 1
                        + torch.randperm((ends[b] + 63) // 64, generator=g)
                    ).to(torch.int32),
                )
            )
        w = inputs.layer_rank_weights(rank, 3 * max(ends))
        packed = _pack(rank, dev, sh, max(ends), kinds[0], FULL_MODEL)
        # Each layer its own kind and q | k | v | gate weights: a launch
        # must project with the next layer's weights, not its own.
        layers = []
        for i, full in enumerate(kinds):
            g = torch.Generator().manual_seed(2000 + 10 * rank + i)
            qkvg = (torch.randn(QKVG, HIDDEN, generator=g) / HIDDEN**0.5).to(
                torch.bfloat16
            )
            layers.append(
                dataclasses.replace(packed, full=full, qkvg=bf16_tiles(qkvg.to(dev)))
            )
        own = slice(rank * OWNED, (rank + 1) * OWNED)
        seq_len, slots = [], []
        for b, r in enumerate(reqs):
            pos = torch.arange(lengths[b] - 1, lengths[b] - 1 + chain)
            seq_len.append((pos + 1).to(torch.int32))
            slots.append(r["table"][pos // 64].long() * 64 + pos % 64)
        seq_len, slots = torch.cat(seq_len).to(dev), torch.cat(slots).to(dev)
        table = torch.zeros(
            requests, max(len(r["table"]) for r in reqs), dtype=torch.int32
        )
        for b, r in enumerate(reqs):
            table[b, : len(r["table"])] = r["table"]
        table = table.to(dev)
        cos_sin = ref.rope_table(max(ends) + 1).to(dev)
        proj = torch.zeros(2, rows, int(PROJ_WORDS), dtype=torch.int32, device=dev)

        # Layer index ``index`` (the tag and the peer copy) moves on every
        # launch, as in serving: the second pass goes on from the first.
        def launch(i, index, h, a, step, caches, proj_in, proj_out):
            h_out = torch.empty(rows, OWNED, device=dev)
            a_out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
            layer.launch_gluon_muse_spark_layer_gfx950(
                layers[i],
                h=h,
                a=a,
                h_out=h_out,
                a_out=a_out,
                seq_len=seq_len,
                slot=slots,
                page_table=table,
                k_cache=caches[0],
                v_cache=caches[1],
                cos_sin=cos_sin,
                scratch=scratch,
                step=torch.full((1,), step, dtype=torch.int32, device=dev),
                peer_bases=group.bases,
                layer=index,
                chain=chain,
                whole_rows=False,
                tap=None,
                tap_slot=None,
                warm_next=None if proj_out is None else layers[i + 1],
                proj_in=proj_in,
                proj_out=proj_out,
                trace_buf=None,
                stuck_rec=None,
                check_parity=True,
                compile_only=False,
            )
            torch.cuda.synchronize()
            dist.barrier()
            return h_out, a_out

        group.finish_prepare()
        n = len(kinds)
        caches = [[w["k_cache"].to(dev), w["v_cache"].to(dev)] for _ in range(n)]
        regular = [[c.clone() for c in cs] for cs in caches]
        shifted = [[c.clone() for c in cs] for cs in caches]
        h0 = torch.cat([r["h"][:, own] for r in reqs]).contiguous().to(dev)
        a0 = torch.cat([r["a"] for r in reqs]).to(dev)
        h, a = h0, a0
        want = []
        for i in range(n):
            h, a = launch(i, i + 1, h, a, 3, regular[i], None, None)
            want.append((h.cpu(), a.cpu()))
        # The first launch projects its own q | k | v and the next layer's;
        # the others read theirs from the previous launch; the last projects
        # no next one.
        h, a = h0, a0
        for i in range(n):
            h, a = launch(
                i,
                n + i + 1,
                h,
                a,
                4,
                shifted[i],
                None if i == 0 else proj[i % 2],
                None if i == n - 1 else proj[(i + 1) % 2],
            )
            assert torch.equal(h.cpu(), want[i][0]), f"layer {i}: residual"
            assert torch.equal(a.cpu(), want[i][1]), f"layer {i}: next input"
            assert torch.equal(shifted[i][0], regular[i][0]), f"layer {i}: k cache"
            assert torch.equal(shifted[i][1], regular[i][1]), f"layer {i}: v cache"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("requests, chain", [(1, 8), (2, 8), (1, 2)])
@pytest.mark.parametrize(
    "kinds", [(True, False, False), (False, False, True), (False, True, False)]
)
def test_launches_that_project_the_next_layer_match_the_regular_order(
    kinds, requests, chain
):
    """A launch that ends with the next layer's q | k | v projection (qnext),
    and a launch that reads it instead of projecting its own, give the same
    bits as launches that each project their own: a full layer before two
    sliding ones, a sliding one between a sliding and a full one, and a
    full one between two sliding ones (a full launch that reads its
    projection and projects the next layer's); one request's 8 rows, two
    requests' 16, and one request's 2."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(
            _shift_worker,
            args=(init_method, kinds, requests, chain),
            nprocs=WORLD,
            join=True,
        )


def _serving_order_worker(rank: int, init_method: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{rank}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, dev)
        rows, length = 8, 3000
        end = length + rows - 1
        plan = layer.layer_plan(
            full=False,
            rows=rows,
            chain=rows,
            warm_next=False,
            own_qkvg=True,
            next_qkvg=False,
            check_parity=True,
        )
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        sh = inputs.layer_shared(42, length, rows)
        w = inputs.layer_rank_weights(rank, end)
        packed = _pack(rank, dev, sh, end, False, FULL_MODEL)
        # A step's last two launching layers, then the next step's first two:
        # (layer index, step offset, full). Serving launches layers 1-60
        # every step, so the parity (layer & 1) alternates across the step
        # boundary too: 59, 60, then 1, 2.
        order = [(59, 0, False), (60, 0, True), (1, 1, False), (2, 1, False)]
        layers = []
        for i, (_, _, full) in enumerate(order):
            g = torch.Generator().manual_seed(3000 + 10 * rank + i)
            qkvg = (torch.randn(QKVG, HIDDEN, generator=g) / HIDDEN**0.5).to(
                torch.bfloat16
            )
            layers.append(
                dataclasses.replace(packed, full=full, qkvg=bf16_tiles(qkvg.to(dev)))
            )
        own = slice(rank * OWNED, (rank + 1) * OWNED)
        pos = torch.arange(length - 1, length - 1 + rows)
        slots = sh["table"][pos // 64].long() * 64 + pos % 64
        seq_len = (pos + 1).to(torch.int32).to(dev)
        slot = slots.to(dev)
        page_table = sh["table"].to(dev)
        cos_sin = ref.rope_table(end + 1).to(dev)
        proj = torch.zeros(2, rows, int(PROJ_WORDS), dtype=torch.int32, device=dev)
        fused = {index for index, _, _ in order}

        def run(first_step: int, caches, barriered: bool):
            # The step counter is a device tensor that moves once per step on
            # the stream, after the step's last launch, as in serving.
            step = torch.full((1,), first_step, dtype=torch.int32, device=dev)
            h, a = sh["h"][:, own].contiguous().to(dev), sh["a_in"].to(dev)
            out = []
            for i, (index, offset, _) in enumerate(order):
                if i and offset != order[i - 1][1]:
                    step.add_(1)
                # The serving handoff of the next layer's projection.
                proj_in = proj[index & 1] if index - 1 in fused else None
                proj_out = proj[(index + 1) & 1] if index + 1 in fused else None
                h_out = torch.empty(rows, OWNED, device=dev)
                a_out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
                layer.launch_gluon_muse_spark_layer_gfx950(
                    layers[i],
                    h=h,
                    a=a,
                    h_out=h_out,
                    a_out=a_out,
                    seq_len=seq_len,
                    slot=slot,
                    page_table=page_table,
                    k_cache=caches[i][0],
                    v_cache=caches[i][1],
                    cos_sin=cos_sin,
                    scratch=scratch,
                    step=step,
                    peer_bases=group.bases,
                    layer=index,
                    chain=rows,
                    whole_rows=False,
                    tap=None,
                    tap_slot=None,
                    warm_next=None if proj_out is None else layers[i + 1],
                    proj_in=proj_in,
                    proj_out=proj_out,
                    trace_buf=None,
                    stuck_rec=None,
                    # Traps if two launches in a row share a parity.
                    check_parity=True,
                    compile_only=False,
                )
                if barriered:
                    torch.cuda.synchronize()
                    dist.barrier()
                out.append((h_out, a_out))
                h, a = h_out, a_out
            torch.cuda.synchronize()
            dist.barrier()
            return [(h.cpu(), a.cpu()) for h, a in out]

        group.finish_prepare()
        caches = [[w["k_cache"].to(dev), w["v_cache"].to(dev)] for _ in order]
        barriered = [[c.clone() for c in cs] for cs in caches]
        unbarriered = [[c.clone() for c in cs] for cs in caches]
        want = run(3, barriered, True)
        # The same launches back to back with nothing between them, under the
        # next steps' tags: a rank may start the next step's first launch
        # while its peers still finish the last one.
        got = run(5, unbarriered, False)
        for i, (index, _, _) in enumerate(order):
            assert torch.equal(got[i][0], want[i][0]), f"layer {index}: residual"
            assert torch.equal(got[i][1], want[i][1]), f"layer {index}: next input"
            for c in range(2):
                assert torch.equal(
                    unbarriered[i][c], barriered[i][c]
                ), f"layer {index}: cache {c}"
    finally:
        dist.destroy_process_group()


def test_launches_across_a_step_boundary_run_unbarriered():
    """Serving runs the launches back to back, with no synchronization
    between them: layer 60 of one step and layer 1 of the next run under
    alternating parity and give the same bits as the same launches with a
    barrier after each (the parity check traps on a repeated parity)."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(_serving_order_worker, args=(init_method,), nprocs=WORLD, join=True)


def _graph_worker(rank: int, init_method: str, length: int) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{rank}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, dev)
        plan = layer.layer_plan(
            full=False,
            rows=1,
            chain=1,
            warm_next=False,
            own_qkvg=True,
            next_qkvg=False,
            check_parity=False,
        )
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        sh = inputs.layer_shared(42, length, 1)
        weights = _pack(rank, dev, sh, length, False, FULL_MODEL)
        w = inputs.layer_rank_weights(rank, length)
        own = slice(rank * OWNED, (rank + 1) * OWNED)
        k_cache, v_cache = w["k_cache"].to(dev), w["v_cache"].to(dev)
        h_in = sh["h"][:, own].contiguous().to(dev)
        a_in = sh["a_in"].to(dev)
        h_out = torch.empty(1, OWNED, device=dev)
        a_out = torch.empty(1, HIDDEN, dtype=torch.bfloat16, device=dev)
        # The per-step operands are device tensors that the decode metadata
        # refreshes in place, as in serving.
        step = torch.zeros(1, dtype=torch.int32, device=dev)
        seq_len = torch.empty(1, dtype=torch.int32, device=dev)
        slot = torch.empty(1, dtype=torch.int64, device=dev)
        page_table = sh["table"].to(dev)
        cos_sin = ref.rope_table(length + 1).to(dev)

        def forward() -> None:
            layer.launch_gluon_muse_spark_layer_gfx950(
                weights,
                h=h_in,
                a=a_in,
                h_out=h_out,
                a_out=a_out,
                seq_len=seq_len,
                slot=slot,
                page_table=page_table,
                k_cache=k_cache,
                v_cache=v_cache,
                cos_sin=cos_sin,
                scratch=scratch,
                step=step,
                peer_bases=group.bases,
                layer=2,
                chain=1,
                whole_rows=False,
                tap=None,
                tap_slot=None,
                warm_next=None,
                proj_in=None,
                proj_out=None,
                trace_buf=None,
                stuck_rec=None,
                # Graph replays and eager launches repeat layer 2 between barriers.
                check_parity=False,
                compile_only=False,
            )
            # The seam moves the tag base once per forward, in the graph.
            step.add_(1)

        def refresh(n: int) -> None:
            pos = n - 1
            seq_len.fill_(n)
            slot.fill_(int(sh["table"][pos // 64]) * 64 + pos % 64)

        group.finish_prepare()
        refresh(length)
        forward()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            forward()
        dist.barrier()
        for k, n in enumerate((length, length - 1, length - 70)):
            refresh(n)
            graph.replay()
            torch.cuda.synchronize()
            assert int(step) == 2 + 2 * k
            replayed = h_out.clone(), a_out.clone()
            dist.barrier()
            # An eager launch of the same step (under the next tag) gives
            # the same bits.
            forward()
            torch.cuda.synchronize()
            assert torch.equal(h_out, replayed[0])
            assert torch.equal(a_out, replayed[1])
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_graph_replays_match_eager_launches():
    """The decode graph captures the launch: a replay reads the step, the
    length and the write slot from device tensors, so each replay with
    refreshed values equals an eager launch of the same step."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(_graph_worker, args=(init_method, 3000), nprocs=WORLD, join=True)


# (rows, chain) of the launches of _widths_worker, back to back on one
# scratch, the kinds of layer alternating: two requests' 16 rows, one's 8, one
# decode row. The fixed regions (layer.FIXED) do not move with the rows, so
# each launch finds ffz, rz and cmbz zeroed by its predecessor. Consecutive
# 16-row launches reuse both halves of cmbz before and after a width change.
# The sums stay in ffzs until this launch's comb1 zeroes them.
_WIDTHS = ((16, 8), (16, 8), (8, 8), (16, 8), (1, 1), (16, 8), (16, 8))
# Launches of 2 to 8 rows (rz partials) that ex2 pads to a power of two, each
# padding row then a row of a later launch of up to 8 rows; then 16 rows.
_PAD_WIDTHS = ((3, 3), (6, 3), (5, 5), (8, 8), (6, 6), (8, 8), (7, 7), (8, 8), (16, 8))


def _widths_worker(
    rank: int, init_method: str, first_full: bool, out: str, widths=_WIDTHS
) -> None:
    """Run the launches of ``widths`` twice on every rank: each alone on a
    zeroed scratch, with barriers around it; then all back to back on one
    scratch with nothing between them, so a rank may start the next launch
    while its peers still finish the last. Past one row a launch ends with
    the next layer's projection (qnext, 8 out tasks a row that publish), as
    served; a decode row has 16 out tasks a row. Each launch's outputs and
    KV cache writes must match. Saves rank 0's scratch after the back to
    back launches to ``out`` (the stale-sums fault of
    test_launches_of_every_width_back_to_back_match_fresh_scratch).
    ``widths``: (rows, chain) a launch, _WIDTHS by default. The last has 16
    rows: the check of the fixed regions after the launches needs them."""
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{rank}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, dev)
        widest = max(rows for rows, _ in widths)
        lengths = (3000, 3100)  # request b's length before its rows
        ends = [n + widest - 1 for n in lengths]
        sh = inputs.layer_shared(42, lengths[0], widest)
        packs = {
            full: _pack(rank, dev, sh, max(ends), full, FULL_MODEL)
            for full in (False, True)
        }
        w = inputs.layer_rank_weights(rank, 3 * max(ends))
        cos_sin = ref.rope_table(max(ends) + 1).to(dev)
        own = slice(rank * OWNED, (rank + 1) * OWNED)
        proj = torch.zeros(2, widest, int(PROJ_WORDS), dtype=torch.int32, device=dev)
        launches = []
        for i, (rows, chain) in enumerate(widths):
            requests = rows // chain
            g = inputs.layer_shared(100 + i, lengths[0], rows)
            # Request b's pages follow request b - 1's.
            tables, first = [], 1
            for b in range(requests):
                pages = (lengths[b] + chain - 1 + 63) // 64
                tables.append(torch.arange(first, first + pages, dtype=torch.int32))
                first += pages
            table = torch.zeros(
                requests, max(len(t) for t in tables), dtype=torch.int32
            )
            for b, t in enumerate(tables):
                table[b, : len(t)] = t
            pos = torch.cat(
                [
                    torch.arange(lengths[b] - 1, lengths[b] - 1 + chain)
                    for b in range(requests)
                ]
            )
            slot = torch.cat(
                [
                    t[q // 64].long() * 64 + q % 64
                    for t, q in zip(tables, pos.view(requests, chain))
                ]
            )
            launches.append(
                dict(
                    rows=rows,
                    chain=chain,
                    full=first_full == (i % 2 == 0),
                    layer=i + 1,  # the peer regions' parity alternates
                    h=g["h"][:, own].contiguous().to(dev),
                    a=g["a_in"].to(dev),
                    seq_len=(pos + 1).to(torch.int32).to(dev),
                    slot=slot.to(dev),
                    page_table=table.to(dev),
                )
            )
        plan = layer.layer_plan(
            full=first_full,
            rows=widest,
            chain=8,
            warm_next=False,
            own_qkvg=True,
            next_qkvg=True,
            check_parity=True,
        )
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)

        def launch(x, step, caches, compile_only=False):
            qnext = x["rows"] > 1
            h_out = torch.empty(x["rows"], OWNED, device=dev)
            a_out = torch.empty(x["rows"], HIDDEN, dtype=torch.bfloat16, device=dev)
            layer.launch_gluon_muse_spark_layer_gfx950(
                packs[x["full"]],
                h=x["h"],
                a=x["a"],
                h_out=h_out,
                a_out=a_out,
                seq_len=x["seq_len"],
                slot=x["slot"],
                page_table=x["page_table"],
                k_cache=caches[0],
                v_cache=caches[1],
                cos_sin=cos_sin,
                scratch=scratch,
                step=step,
                peer_bases=group.bases,
                layer=x["layer"],
                chain=x["chain"],
                whole_rows=False,
                tap=None,
                tap_slot=None,
                # qnext projects with this layer's weights: nothing reads it.
                warm_next=packs[x["full"]] if qnext else None,
                proj_in=None,
                proj_out=proj[x["layer"] & 1] if qnext else None,
                trace_buf=None,
                stuck_rec=None,
                check_parity=True,
                compile_only=compile_only,
            )
            return h_out, a_out

        def fresh_caches():
            return [[w["k_cache"].to(dev), w["v_cache"].to(dev)] for _ in launches]

        group.finish_prepare()
        step = torch.full((1,), 3, dtype=torch.int32, device=dev)
        # Every rank compiles before any launches (a launch polls its peers).
        for x, caches in zip(launches, fresh_caches()):
            launch(x, step, caches, compile_only=True)
        torch.cuda.synchronize()
        dist.barrier()
        alone_caches, want = fresh_caches(), []
        for x, caches in zip(launches, alone_caches):
            scratch.zero_()
            torch.cuda.synchronize()
            dist.barrier()
            want.append(launch(x, step, caches))
            torch.cuda.synchronize()
            dist.barrier()
        scratch.zero_()
        torch.cuda.synchronize()
        dist.barrier()
        # Back to back under the next step's tags.
        step.fill_(4)
        chained_caches = fresh_caches()
        got = [launch(x, step, c) for x, c in zip(launches, chained_caches)]
        torch.cuda.synchronize()
        dist.barrier()
        for i, x in enumerate(launches):
            name = f"launch {i}: {x['rows']} rows, full {x['full']}"
            assert torch.equal(got[i][0], want[i][0]), f"{name}: residual"
            assert torch.equal(got[i][1], want[i][1]), f"{name}: next input"
            for c in range(2):
                assert torch.equal(chained_caches[i][c], alone_caches[i][c]), name
        # Out zeroed every ffz word it read and, at 8 and 16 rows, every
        # cmbz word. The comb tasks of the launches of 2 to 8 rows zeroed every
        # rz word (no launch leaves a word of these sets, not even for the MFMA
        # rows that pad its rows to a power of two); the last launch's 16 rows
        # of ffzs hold the sums.
        words = scratch.view(torch.int32)
        for region in moe_tail.FIXED_PEERS + moe_tail.RZ_PEERS + moe_tail.CMBZ_PEERS:
            n = moe_tail.fixed_row_words(region)
            at = 2 * plan.offset(region)
            held = words[at : at + layer.MAX_ROWS * n].view(-1, n)
            if region == "ffzs":
                assert torch.all(held != 0), int((held == 0).sum())
            else:
                assert not held.any(), (region, int(held.count_nonzero()))
        if rank == 0:
            torch.save(scratch.cpu(), os.path.join(out, "scratch0.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


# The stale-sums fault of
# test_launches_of_every_width_back_to_back_match_fresh_scratch: the out
# tasks of the next 16-row launch on rank 0's scratch as the back to back
# launches left it (the sums of the last launch still in ffzs), with alpha h'
# of every row in ffz (tail2's, which comes before comb1) but no p word.
# The out tasks must not complete: their spin waits for p, so they trap and
# record the p words they waited for.
_STALE_SUMS = textwrap.dedent("""
    import sys
    import torch
    from tokenspeed_kernel_amd._extern import extern_compile_options
    from tokenspeed_kernel_amd._triton import gl, gluon
    from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, stuck
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import (
        attn_tail,
        layer,
        moe_tail,
    )

    @gluon.jit
    def _out_kernel(scratch, step_ptr, rec, gains, a_out, h_next, PLAN: gl.constexpr):
        mb = mailbox.Mailbox(
            scratch, mailbox.launch_tag(step_ptr, 6), PLAN, None, None, rec
        )
        task, active = schedule.stage_task(PLAN, "out")
        if active:
            moe_tail.out_stage(
                mb, task, gains, gains, gains, a_out, h_next, h_next, 0, 0,
                0, False, False, 8, True, "out",
            )

    full = sys.argv[3] == "1"
    plan = layer.layer_plan(
        full=full, rows=16, chain=8, warm_next=False, own_qkvg=True,
        next_qkvg=True, check_parity=True, poll_check=64, poll_timeout_shift=10,
    ).only(("out",))
    scratch = torch.load(sys.argv[2]).cuda()
    words = scratch.view(torch.int32)
    n = int(attn_tail.FFZ_ROW_WORDS)
    ffz = 2 * plan.offset("ffz")
    for row in range(16):
        # alpha h' (1.0) of every column: zero-sentinel words, ~1.0f.
        at = ffz + row * n + int(attn_tail.FFZ_AH_AT)
        words[at : at + 8192] = ~torch.ones(8192, device="cuda").view(torch.int32)
    buf = stuck.stuck_buffer(plan.grid, 8, sys.argv[1], scratch.data_ptr(), 0)
    gains = torch.ones(8192, device="cuda")
    a_out = torch.zeros(16, 8192, dtype=torch.bfloat16, device="cuda")
    h_next = torch.zeros(16, 1024, device="cuda")
    step = torch.full((1,), 7, dtype=torch.int32, device="cuda")
    _out_kernel[(plan.grid,)](
        scratch, step, buf.tensor, gains, a_out, h_next, plan.key, num_warps=8,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    print("the out tasks returned")
    """)


@pytest.mark.parametrize(
    "first_full", [False, True], ids=["sliding_first", "full_first"]
)
def test_launches_of_every_width_back_to_back_match_fresh_scratch(tmp_path, first_full):
    """Launches of 16, 8, 16, 1 and 16 rows, the kinds of layer alternating,
    run back to back on one scratch with nothing between them, give the
    bits of each launch alone on a zeroed scratch (:func:`_widths_worker`).
    Then the stale-sums fault (_STALE_SUMS): out tasks that find the last
    launch's sums and this launch's alpha h' but no p word must wait for p
    and trap, not complete with the old sums."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(
            _widths_worker,
            args=(init_method, first_full, str(tmp_path)),
            nprocs=WORLD,
            join=True,
        )
    script = tmp_path / "stale_sums.py"  # a JIT function needs a file
    script.write_text(_STALE_SUMS)
    record = tmp_path / "stale_sums.rec"
    # The last launch of _WIDTHS (16 rows) has the first kind.
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            str(record),
            str(tmp_path / "scratch0.pt"),
            "1" if first_full else "0",
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode != 0, result.stdout
    assert "the out tasks returned" not in result.stdout
    plan = layer.layer_plan(
        full=first_full,
        rows=16,
        chain=8,
        warm_next=False,
        own_qkvg=True,
        next_qkvg=True,
        check_parity=True,
        poll_check=64,
        poll_timeout_shift=10,
    ).only(("out",))
    t = stuck.read_file(str(record))
    recs = stuck.records(t)
    assert recs, result.stderr
    scratch_ptr = stuck.header(t)["scratch_ptr"]
    n = int(attn_tail.FFZ_ROW_WORDS)
    for rec in recs:
        # Every wait is for a p word of ffz, none for alpha h' or the sums.
        word, rem = divmod(rec["address"] - scratch_ptr - 8 * plan.offset("ffz"), 4)
        assert rem == 0 and 0 <= word < layer.MAX_ROWS * n, rec
        assert word % n < int(attn_tail.FFZ_AH_AT), (word // n, word % n)
        assert rec["observed"] == 0 and rec["expected"] == launch_tag(7, 6), rec
    lines = stuck.decode(t, lambda lay: [plan] if lay == 6 else [])
    assert all("stage out waited for region ffz word" in line for line in lines)


@pytest.mark.parametrize("rows, chain", [(3, 3), (5, 5), (6, 6), (6, 3), (7, 7)])
@pytest.mark.parametrize(
    "first_full", [False, True], ids=["sliding_first", "full_first"]
)
def test_padded_widths_leave_rz_zero(tmp_path, first_full, rows, chain):
    """A launch of 2 to 8 rows that are not a power of two (ex2's MFMA rows
    past them repeat its last row's picks), then one of 16 rows (partials in
    rr), run by :func:`_widths_worker`: no rz word is set after them. rz holds
    zero-sentinel words, so a later launch of more rows would take a word
    left there as its own."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(
            _widths_worker,
            args=(init_method, first_full, str(tmp_path), ((rows, chain), (16, 8))),
            nprocs=WORLD,
            join=True,
        )


@pytest.mark.parametrize(
    "first_full", [False, True], ids=["sliding_first", "full_first"]
)
def test_launches_of_padded_widths_back_to_back_match_fresh_scratch(
    tmp_path, first_full
):
    """The launches of _PAD_WIDTHS, back to back on one scratch, give the
    bits of each launch alone on a zeroed scratch (:func:`_widths_worker`):
    a launch of more rows after a padded one finds no rz word set for the
    padded launch's padding rows."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(
            _widths_worker,
            args=(init_method, first_full, str(tmp_path), _PAD_WIDTHS),
            nprocs=WORLD,
            join=True,
        )


# (warm, own q | k | v, next layer's q | k | v) of the sliding and the full
# plan: the warm stage or not (the last fused layer has none), and past one
# row the launches of a run that hand the projection on (qnext).
_VARIANTS = [
    ((False, True, False), (False, True, False)),
    ((False, True, False), (True, True, False)),
    ((True, True, False), (False, True, False)),
    ((False, True, True), (False, False, True)),
    ((False, False, True), (False, False, False)),
    ((False, False, False), (False, True, True)),
]
# Row counts by placement and region set: one row (BASES), up to 8 rows
# (CHAINED_BASES), past 8 rows (WIDE, WIDE_SLIDING, and the flag poll
# loop), and the ends of each.
_PLAN_ROWS = [1, 2, 8, 9, layer.MAX_ROWS]


@pytest.mark.parametrize(
    "variants, check_parity",
    # The parity check appends one region to both kinds' regions, whatever
    # their stages: one variant runs with it.
    [pytest.param(v, False, id=f"False-variants{i}") for i, v in enumerate(_VARIANTS)]
    + [pytest.param(_VARIANTS[0], True, id="True-variants0")],
)
@pytest.mark.parametrize("rows", _PLAN_ROWS)
def test_both_kinds_of_layer_lay_the_scratch_out_alike(
    rows: int, variants, check_parity
):
    """Sliding and full launches share one scratch and alternate the peer
    regions' copies. A rank a launch ahead must then put only into the copy
    no slower rank still reads, which holds only if both plans place every
    region, and both copies of each peer region, at the same pairs, whatever
    their stages (the warm stage, qkvg or qnext)."""
    if rows == 1 and any(v[2] for v in variants):
        pytest.skip("qnext runs past one row")
    sliding, full = (
        layer.layer_plan(
            full=kind,
            rows=rows,
            chain=rows,
            warm_next=warm_next,
            own_qkvg=own_qkvg,
            next_qkvg=next_qkvg,
            check_parity=check_parity,
        )
        for kind, (warm_next, own_qkvg, next_qkvg) in zip((False, True), variants)
    )
    assert sliding.regions == full.regions
    assert sliding.peers == full.peers
    assert sliding.row_pairs == full.row_pairs
    assert sliding.fixed == full.fixed
    for name, _ in sliding.regions + sliding.fixed:
        assert sliding.offset(name) == full.offset(name), name
    for name in sliding.peers:
        if not sliding.is_fixed(name):  # a fixed peer region has one copy
            assert sliding.peer_copy(name) == full.peer_copy(name), name


def _launch_shapes() -> list[tuple[int, int]]:
    """(rows, chain) of the launches serving runs: one request of 1 to
    MAX_ROWS tokens, or two of half as many."""
    shapes = []
    for rows in range(1, layer.MAX_ROWS + 1):
        shapes.append((rows, rows))
        if rows % 2 == 0:
            shapes.append((rows, rows // 2))
    return shapes


@pytest.mark.parametrize("check_parity", [False, True])
@pytest.mark.parametrize("full", [False, True])
def test_every_layer_plan_places_the_fixed_regions_past_every_plans_rows(
    full: bool, check_parity: bool
):
    """One scratch serves launches of every row count. Every plan, whatever
    its stages, places the fixed regions (layer.FIXED) at the same pairs,
    from layer.FIXED_BASE on, past the rows of the largest plan: a region
    that grows moves FIXED_BASE, so no fixed region overlaps any plan's
    rows. The scratch holds them. On a sliding layer the attention hands
    off through zero-sentinel words from chains of 3 tokens up to 8 rows,
    the rows part_zs holds; a full layer keeps the flag. The MoE tail hands
    p, alpha h' and the sums to the out tasks through ffz and ffzs, and from
    2 to 8 rows ex2 hands its partials to comb1 through rz (rr otherwise):
    fixed peer regions of MAX_ROWS rows."""
    largest = 0
    for rows, chain in _launch_shapes():
        for warm_next, own_qkvg, next_qkvg in itertools.product(
            (False, True), repeat=3
        ):
            if next_qkvg and (rows == 1 or warm_next):
                continue
            plan = layer.layer_plan(
                full=full,
                rows=rows,
                chain=chain,
                warm_next=warm_next,
                own_qkvg=own_qkvg,
                next_qkvg=next_qkvg,
                check_parity=check_parity,
            )
            assert plan.fixed == layer.FIXED
            assert plan.fixed_base == layer.FIXED_BASE
            assert plan.peers[-4:] == (
                moe_tail.FIXED_PEERS + moe_tail.RZ_PEERS + moe_tail.CMBZ_PEERS
            )
            assert rows * plan.row_pairs <= layer.FIXED_BASE
            largest = max(largest, rows * plan.row_pairs)
            assert plan.offset("part_zs") == layer.FIXED_BASE
            for name, pairs in plan.fixed:
                assert plan.offset(name) >= rows * plan.row_pairs
                assert plan.offset(name) + pairs <= plan.scratch_pairs
            zs = not full and chain >= 3 and rows <= 8
            assert ("part_zs" in plan.stage("attn").writes) == zs
            assert ("part_zs" in plan.stage("merge").reads) == zs
            assert ("pflag" in plan.stage("attn").writes) != zs
            partials = ("rz",) if 1 < rows <= 8 else ("rr",)
            assert plan.stage("ex2").writes == partials
            assert plan.stage("comb1").reads == partials + ("route",)
    # The serving layout (no parity pair) fits below the bench's.
    if check_parity:
        assert largest == layer.FIXED_BASE
    words = 2 * dict(layer.FIXED)["part_zs"]
    assert words == attention.ZS_ROWS * layer.FULL_SPLITS * 2 * 8 * 64
    # A row of ffz: p's BF16 pairs, then alpha h' (FP32), a word a column;
    # of ffzs: the 4 sums of every rank's 64 unpool tasks.
    assert 2 * dict(layer.FIXED)["ffz"] == layer.MAX_ROWS * (HIDDEN // 2 + HIDDEN)
    assert 2 * dict(layer.FIXED)["ffzs"] == layer.MAX_ROWS * WORLD * 64 * 4
    # Of rz: every source rank's BF16 pairs of the rank's 512 pooled columns
    # for each of the 8 routes; past ffzs, so no other fixed region moves.
    assert 2 * dict(layer.FIXED)["rz"] == layer.MAX_ROWS * WORLD * 8 * 512 // 2
    # cmbz (zero-sentinel cmb at 8 and 16 rows) comes past rz.
    assert [name for name, _ in layer.FIXED][-4:] == ["ffz", "ffzs", "rz", "cmbz"]


def _layout(plan) -> tuple:
    """Where ``plan`` places every pair of its scratch buffer."""
    regions = plan.regions + plan.fixed
    offsets = tuple((name, plan.offset(name), pairs) for name, pairs in regions)
    return plan.row_pairs, offsets, plan.peers, plan.flags


@pytest.mark.parametrize("check_parity", [False, True])
def test_every_layer_plan_places_the_regions_alike(check_parity: bool):
    """The launches of all layers and row counts share one scratch buffer. A
    tag, or a zero, guards a word only while each place belongs to one region
    in all of them, and the attention hands its LSE over in one of two
    regions: plain words in lse, or tagged pairs in lse_zs. A plain word can
    have the bits of a tag, so the two must not overlap. (The parity check of
    tests and benches adds a region, so it has a layout of its own.)"""
    layouts = set()
    shapes = [
        (rows, chain)
        for rows in range(1, layer.MAX_ROWS + 1)
        for chain in range(1, rows + 1)
        if rows % chain == 0
    ]
    for rows, chain in shapes:
        for full, own_qkvg, next_qkvg in itertools.product((False, True), repeat=3):
            if next_qkvg and rows == 1:
                continue
            plan = layer.layer_plan(
                full=full,
                rows=rows,
                chain=chain,
                warm_next=False,
                own_qkvg=own_qkvg,
                next_qkvg=next_qkvg,
                check_parity=check_parity,
            )
            layouts.add(_layout(plan))
            attn, merge = plan.stage("attn"), plan.stage("merge")
            zs = "part_zs" in attn.writes
            lse, other = ("lse_zs", "lse") if zs else ("lse", "lse_zs")
            for used in (attn.writes, merge.reads):
                assert lse in used and other not in used, (rows, chain, full)
    ((_, offsets, _, _),) = layouts
    spans = {name: (at, at + pairs) for name, at, pairs in offsets}
    (first, end), (after, _) = sorted((spans["lse"], spans["lse_zs"]))
    assert first < end <= after


def _draft_plans() -> dict[str, list]:
    """The draft's launches by scratch buffer: its layer, context and head
    launches keep one each."""
    return {
        "layer": [
            draft_layer.layer_plan(r, last) for r in (8, 16) for last in (False, True)
        ],
        "context": [
            draft_context.context_plan(r) for r in range(1, layer.MAX_ROWS + 1)
        ],
        "head": [draft_head.head_plan(r) for r in (8, 16)],
    }


def test_every_draft_plan_of_a_scratch_places_the_regions_alike():
    """One layout for all row counts of the launches that share a scratch."""
    for plans in _draft_plans().values():
        assert len({_layout(plan) for plan in plans}) == 1


def _every_layer_plan(check_parity: bool):
    """The plans of every launch shape of a layer: 1 to MAX_ROWS rows of
    equal chains, sliding and full, each qkvg and warm variant, with and
    without stand-ins."""
    for rows in range(1, layer.MAX_ROWS + 1):
        chains = [c for c in range(1, rows + 1) if rows % c == 0]
        for chain, full, warm, own, nxt, absent in itertools.product(
            chains, *[(False, True)] * 4, [(), (2, 3, 4, 5, 6, 7)]
        ):
            if nxt and (rows == 1 or warm):
                continue
            yield layer.layer_plan(
                full=full,
                rows=rows,
                chain=chain,
                warm_next=warm,
                own_qkvg=own,
                next_qkvg=nxt,
                check_parity=check_parity,
                standins=absent,
            )


_FORMATS = ("pairs", "words", "zero-sentinel")


def _mixed_formats(plans) -> set[str]:
    """The regions of ``plans`` with a scratch pair that another region, or
    the same region in another plan, declares in another format
    (Plan.word_format). A plan that does not declare its formats fails."""
    plans = {
        (p.rows, p.row_pairs, p.regions, p.peers, p.fixed, p.fixed_base, p.words): p
        for p in plans
    }.values()
    held = torch.zeros(max(p.scratch_pairs for p in plans), dtype=torch.uint8)
    mixed = set()
    for plan in plans:
        spans = [(name, plan.offset(name), n) for name, n in plan.fixed]
        for name, n in plan.regions:
            # A peer region has a copy for each launch parity.
            copies = (0, plan.peer_copy(name)) if plan.is_peer(name) else (0,)
            spans += [
                (name, plan.offset(name) + copy + row * plan.row_pairs, n)
                for copy in copies
                for row in range(plan.rows)
            ]
        for name, at, n in spans:
            mark = 1 + _FORMATS.index(plan.word_format(name))
            span = held[at : at + n]
            if torch.any((span != 0) & (span != mark)):
                mixed.add(name)
            span.fill_(mark)
    return mixed


@pytest.mark.parametrize(
    "plans",
    [
        lambda: _every_layer_plan(False),
        # The parity check of tests and benches: a layout and a scratch of
        # their own.
        lambda: _every_layer_plan(True),
        lambda: _draft_plans()["layer"],
        lambda: _draft_plans()["context"],
        lambda: _draft_plans()["head"],
    ],
    ids=["layer", "layer-parity", "draft-layer", "draft-context", "draft-head"],
)
def test_launches_that_share_a_scratch_give_each_pair_one_format(plans):
    """Every scratch pair holds tagged pairs, plain words or zero-sentinel
    words in all launches that share the buffer: a plain word can have the
    bits of a later launch's tag. The kernels keep to the formats that the
    plans declare, or they do not compile (Plan.words)."""
    assert _mixed_formats(plans()) == set()


def test_a_region_in_two_formats_is_found():
    """The attention once put its LSE into one region as tagged pairs in the
    launches of 3 to 8 rows of a sliding layer, and as plain words in the
    others. Plans that declare that have a pair in two formats."""

    def shared_lse(plan):
        if "part_zs" not in plan.stage("attn").writes:
            return plan
        return dataclasses.replace(
            plan, words=tuple(w for w in plan.words if w != "lse")
        )

    plans = [shared_lse(plan) for plan in _every_layer_plan(False)]
    assert _mixed_formats(plans) == {"lse"}


@pytest.mark.parametrize(
    "rows,chain,merge_heads",
    [(16, 8, 2), (16, 16, 1), (9, 9, 1), (2, 2, 1), (8, 2, 1), (8, 8, 2)],
)
def test_the_zero_sentinel_hand_off_refuses_launches_part_zs_does_not_hold(
    rows: int, chain: int, merge_heads: int
):
    """part_zs holds the words of 8 rows, each word in one lane of its attn
    task, for merge tasks of one q head: the attention's stages refuse the
    handoff past 8 rows (a 16-row launch would index past part_zs), for
    chains of 1 or 2 tokens and for merge tasks of 2 q heads."""
    bases = {"head": 0, "attn": 32, "merge": 128}
    with pytest.raises(ValueError, match="zero-sentinel"):
        attention.stages(
            bases,
            layer.FULL_SPLITS,
            rows,
            chain,
            True,
            merge_heads,
            zs=True,
            paired=False,
        )


@pytest.mark.parametrize("rows", [8, 16])
def test_two_splits_an_attn_task_halve_the_attn_tasks(rows: int):
    """With paired an attn task takes two splits of its request's KV head, one
    a key group: half the attn tasks, which write the same words and flags;
    head and merge do not change."""
    bases = {"head": 0, "attn": 128, "merge": 128}
    args = (bases, 64, rows, 8, False, layer._merge_heads(rows))
    one = attention.stages(*args, zs=False, paired=False)
    two = attention.stages(*args, zs=False, paired=True)
    assert 2 * two[1].tasks == one[1].tasks == rows // 8 * 2 * 64
    assert two[1].writes == one[1].writes == ("part", "lse", "pflag")
    assert (two[0], two[-1]) == (one[0], one[-1])
    # One request's attn_wide tasks: as many, past the attn stage's CTAs.
    wide = [(s.tasks, s.base) for s in two[2:-1]]
    attn = two[1]
    assert wide == ([(attn.tasks, attn.base + attn.tasks)] if rows == 8 else [])


@pytest.mark.parametrize("splits,zs", [(63, False), (64, True)])
def test_two_splits_an_attn_task_refuses_odd_splits_and_zero_sentinel_words(
    splits: int, zs: bool
):
    """Two splits a task need an even split count, and they hand their
    outputs on as plain words and flags."""
    bases = {"head": 0, "attn": 32, "merge": 128}
    with pytest.raises(ValueError, match="two splits an attn task"):
        attention.stages(bases, splits, 8, 8, True, 1, zs=zs, paired=True)


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rows", _PLAN_ROWS)
def test_peer_regions_split_into_rank_ordered_blocks_without_gaps(
    rows: int, full: bool
):
    """A launch with absent ranks (the layer bench's --gpus 1, 2 or 4) fills
    their share of every peer region from :func:`moe_tail.rank_blocks`: the
    blocks must cover each region's row exactly once, in order, and split
    evenly over the ranks, or the present ranks poll pairs nobody writes.
    A fixed peer region's blocks count words (moe_tail.fixed_row_words a
    row), and a rank's share is whole pairs (the bench writes pairs)."""
    plan = layer.layer_plan(
        full=full,
        rows=rows,
        chain=rows,
        warm_next=False,
        own_qkvg=True,
        next_qkvg=False,
        check_parity=False,
    )
    sizes = dict(plan.regions)
    for name in plan.peers:
        fixed = plan.is_fixed(name)
        size = moe_tail.fixed_row_words(name) if fixed else sizes[name]
        unit = 2 * WORLD if fixed else WORLD
        at = 0
        for start, n in moe_tail.rank_blocks(name, size):
            assert start == at, (name, start, at)
            assert n > 0 and n % unit == 0, (name, start, n)
            at = start + n
        assert at == size, (name, at, size)


@pytest.mark.parametrize("full", [False, True])
def test_out_tasks_read_the_sums_after_p_words_of_fixed_peer_regions(full: bool):
    """An out task reads its row's sums in ffzs after one spin on its ffz
    words, and only a p word there shows that the sums are this launch's:
    an unpool task puts p after its poll of cmb (cmbz at 8 or 16 rows), which
    comes after the row's comb1 tasks zeroed the sums (moe_tail). tail2 puts
    alpha h' before comb1, so alpha h' proves nothing. So every lane of every
    out task's spin must hold a p word of the row whose sums it reads, in
    every layer plan: the test lists each out task with a lane that holds
    none (moe_tail.out_pairs and out_spin_index: lane j holds pair
    t out_pairs + j mod out_pairs). With stand-ins the host writes the
    absent ranks' p words, so out also polls its own rank's comb1 pairs
    (ss3), at every row count: the plan reads them."""
    n, ah = int(attn_tail.FFZ_ROW_WORDS), int(attn_tail.FFZ_AH_AT)
    lanes = torch.arange(64 * layer.WAVES)
    without = []
    for rows, chain in _launch_shapes():
        for warm_next, own_qkvg, next_qkvg in itertools.product(
            (False, True), repeat=3
        ):
            if next_qkvg and (rows == 1 or warm_next):
                continue
            plan = layer.layer_plan(
                full=full,
                rows=rows,
                chain=chain,
                warm_next=warm_next,
                own_qkvg=own_qkvg,
                next_qkvg=next_qkvg,
                check_parity=False,
            )
            names = [stage.name for stage in plan.stages]
            order = [names.index(x) for x in ("tail2", "comb1", "comb2", "unpool")]
            assert order == sorted(order) and order[-1] < names.index("out")
            assert [x for x in names if plan.stage(x).rearms] == ["comb1"]
            assert plan.stage("comb1").rearms == ("ffzs",)
            clears = {x: plan.stage(x).clears for x in names if plan.stage(x).clears}
            assert clears.pop("merge", ("part_zs",)) == ("part_zs",)
            comb2 = {"comb2": ("rz",)} if moe_experts.zs_partials(rows) else {}
            # Out clears comb2's words after unpool has published all of the
            # row's sums.
            use_cmbz = rows in (8, 16)
            cleared = ("ffz", "cmbz") if use_cmbz else ("ffz",)
            assert clears == comb2 | {"out": cleared}
            cmb = "cmbz" if use_cmbz else "cmb"
            assert plan.stage("comb2").writes == (cmb,)
            assert cmb in plan.stage("unpool").reads
            writers = {
                r: [x for x in names if r in plan.stage(x).writes]
                for r in moe_tail.FIXED_PEERS
            }
            assert writers == {"ffz": ["tail2", "unpool"], "ffzs": ["unpool"]}
            out = plan.stage("out")
            assert out.reads == moe_tail.FIXED_PEERS
            per_row = out.tasks // rows
            pairs = moe_tail.out_pairs(per_row)
            for task in range(out.tasks):
                row, t = divmod(task, per_row)
                i = t * pairs + lanes % pairs
                p_at = row * n + i  # out_spin_index's p words
                if not torch.all((p_at >= row * n) & (p_at < row * n + ah)):
                    without.append((rows, chain, warm_next, own_qkvg, next_qkvg, task))
    assert not without, without
    for rows in (1, 8, 16):
        flags = dict(
            full=full,
            rows=rows,
            chain=rows,
            warm_next=False,
            own_qkvg=True,
            next_qkvg=False,
            check_parity=False,
        )
        every = layer.layer_plan(**flags)
        absent = layer.layer_plan(**flags, standins=(2, 3, 4, 5, 6, 7))
        assert absent.stage("out").reads == moe_tail.FIXED_PEERS + ("ss3",)
        # Nothing else differs: the tests on fewer GPUs run the served stages.
        served = every.stage("out")
        assert absent.stages == tuple(
            (
                dataclasses.replace(s, reads=absent.stage("out").reads)
                if s == served
                else s
            )
            for s in every.stages
        )
        assert _layout(absent) == _layout(every)


@pytest.mark.parametrize("next_qkvg", [False, True])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 3, 8, 9, layer.MAX_ROWS])
def test_ex1_splits_k_for_exr_only_up_to_ksplit_rows(rows: int, full: bool, next_qkvg):
    """Up to moe_experts.KSPLIT_ROWS rows ex1 publishes K-quarter partials
    and exr sums them into h1; past them ex1 sums the whole K and writes h1
    itself, and no launch (qnext or not) has an exr stage. The slot table
    stage comes with the K split and past 8 rows; without it ex1 reads the
    routes alone."""
    if rows == 1 and next_qkvg:
        pytest.skip("qnext runs past one row")
    plan = layer.layer_plan(
        full=full,
        rows=rows,
        chain=rows,
        warm_next=False,
        own_qkvg=True,
        next_qkvg=next_qkvg,
        check_parity=False,
    )
    split = rows <= moe_experts.KSPLIT_ROWS
    table = split or rows > 8
    assert plan.has_stage("exr") == split
    assert plan.has_stage("slt") == table
    assert plan.stage("ex1").writes == (("p1",) if split else ("h1",))
    assert plan.stage("ex1").reads == (("slt", "sltf") if table else ()) + (
        "xq",
        "xqf",
        "route",
    )
    assert plan.stage("ex2").reads == ("route", "h1")


@pytest.mark.parametrize("own_qkvg", [False, True])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 4, 8, 9, layer.MAX_ROWS])
def test_the_flag_poll_loop_stays_off_up_to_8_rows(
    rows: int, full: bool, own_qkvg: bool
):
    """Flag polls wait in the tagged polls' loop past 8 rows, sliding or full,
    and in gl.atomic_poll up to 8 rows (one request or several); the plan key
    names the choice only where it is on."""
    for chain in sorted({1, rows}):
        plan = layer.layer_plan(
            full=full,
            rows=rows,
            chain=chain,
            warm_next=False,
            own_qkvg=own_qkvg,
            next_qkvg=rows > 1,
            check_parity=False,
        )
        on = rows > 8
        assert plan.flag_poll_loop is on
        assert ("flag_poll_loop" in plan.key) is on
        assert plan.only(("ex1",)).flag_poll_loop is on


def test_the_expert_stages_take_exr_parts_only_with_the_k_split():
    """exr's parts select its placement: they come with the K split and only
    with it, never a default."""
    bases = dict.fromkeys(moe_experts.stage_names(False, 8), 0)
    with pytest.raises(ValueError):
        moe_experts.stages(bases, 8, False, int(moe_experts.EXR_PARTS))
    bases = dict.fromkeys(moe_experts.stage_names(True, 2), 0)
    with pytest.raises(ValueError):
        moe_experts.stages(bases, 2, True, None)


def _placement_plan(rows: int, full: bool, next_qkvg: bool, own_qkvg: bool = True):
    """The plan of a launch of ``rows`` rows whose placement tests check
    (``own_qkvg`` False: a launch that reads the previous one's projection)."""
    return layer.layer_plan(
        full=full,
        rows=rows,
        # The widest launch: two requests' verifies of 8 rows.
        chain=8 if rows == layer.MAX_ROWS else rows,
        warm_next=False,
        own_qkvg=own_qkvg,
        next_qkvg=next_qkvg,
        check_parity=False,
    )


def _ctas(plan, stage) -> set[int]:
    """The CTAs that run ``stage``'s tasks."""
    return {(stage.base + t) % plan.grid for t in range(stage.tasks)}


@pytest.mark.parametrize("next_qkvg", [False, True])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rows", _PLAN_ROWS)
def test_the_merge_stays_off_the_output_projections_ctas(
    rows: int, full: bool, next_qkvg: bool
):
    """oproj issues its weight stream at its start: a merge task ahead of it
    on the same CTA would hold that stream back to the merge's end. At every
    width the merge's tasks take CTAs oproj does not, and between them they
    merge every row's 16 q heads, a task's heads of one KV head."""
    if rows == 1 and next_qkvg:
        pytest.skip("qnext runs past one row")
    plan = _placement_plan(rows, full, next_qkvg)
    merge, oproj = plan.stage("merge"), plan.stage("oproj")

    assert merge.tasks <= plan.grid
    assert not _ctas(plan, merge) & _ctas(plan, oproj)
    heads = 16 * rows // merge.tasks
    assert heads * merge.tasks == 16 * rows
    assert heads in (1, 2)


@pytest.mark.parametrize("next_qkvg", [False, True])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rows", [1, 5, 6, 8, 9, layer.MAX_ROWS])
def test_xq_stays_off_the_pool_and_output_projections_ctas(
    rows: int, full: bool, next_qkvg: bool
):
    """Behind a pool task an xq poll also waits for that task's cg puts to
    land (vmcnt counts stores in order), and on oproj's CTAs 0 .. 15 xq runs
    ahead of ex1's lone items, ex2's lane 0 and comb. At every width but 2
    to 4 rows (16 tasks, no wrap) xq's tasks take CTAs that run no pool and
    no oproj task: from 5 to 8 rows its 32 tasks from CTA 240 would run
    behind pool tasks and wrap onto CTAs 0 .. 15."""
    if rows == 1 and next_qkvg:
        pytest.skip("qnext runs past one row")
    plan = _placement_plan(rows, full, next_qkvg)
    xq = _ctas(plan, plan.stage("xq"))

    assert not xq & _ctas(plan, plan.stage("pool"))
    assert not xq & _ctas(plan, plan.stage("oproj"))


@pytest.mark.parametrize("own_qkvg", [False, True])
@pytest.mark.parametrize("next_qkvg", [False, True])
@pytest.mark.parametrize("rows, chain", [s for s in _launch_shapes() if s[0] > 8])
def test_past_8_rows_a_sliding_launchs_route_stays_off_oproj_and_tail_ctas(
    rows: int, chain: int, next_qkvg: bool, own_qkvg: bool
):
    """Past 8 rows a sliding launch's attention tail runs behind oproj and the
    router, topk, pool, slt and xq tasks on the other CTAs: no router task
    wraps behind oproj, no pool task follows a wrapped router task. So does a
    full launch of two requests of 8 rows (_paired_splits: its attn tasks run
    in one round). Other full launches keep WIDE."""

    def plan(full: bool):
        return layer.layer_plan(
            full=full,
            rows=rows,
            chain=chain,
            warm_next=False,
            own_qkvg=own_qkvg,
            next_qkvg=next_qkvg,
            check_parity=False,
        )

    def check_route(p):
        ctas = {
            n: _ctas(p, p.stage(n))
            for n in ("oproj", "tail1", "tail2", "router", "topk", "pool", "slt", "xq")
        }
        front = ctas["oproj"] | ctas["tail1"] | ctas["tail2"]
        for n in ("router", "topk", "pool", "slt", "xq"):
            assert not ctas[n] & front, n
        assert ctas["tail1"] <= ctas["oproj"] and ctas["tail2"] <= ctas["oproj"]
        assert ctas["topk"] <= ctas["router"] and ctas["slt"] <= ctas["router"]
        assert not ctas["pool"] & (ctas["topk"] | ctas["xq"])

    check_route(plan(False))
    f = plan(True)
    if layer._paired_splits(True, rows, chain):
        check_route(f)
        return
    wide = {**layer.CHAINED_BASES, **layer.WIDE}
    for n, key in (
        ("tail1", "tail"),
        ("router", "router"),
        ("topk", "topk"),
        ("pool", "pool"),
    ):
        assert f.stage(n).base == wide[key], n


@pytest.mark.parametrize("own_qkvg", [False, True])
@pytest.mark.parametrize("next_qkvg", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 3, 5, 8])
def test_a_sliding_requests_head_stays_off_its_attention_ctas(
    rows: int, next_qkvg: bool, own_qkvg: bool
):
    """An attention task behind a head task on its CTA starts at the head
    task's end. A sliding launch of one request (up to 8 rows) runs its
    head tasks on CTAs its attention tasks do not take, and from 3 rows on
    the CTAs right past them."""
    if rows == 1 and next_qkvg:
        pytest.skip("qnext runs past one row")
    plan = _placement_plan(rows, False, next_qkvg, own_qkvg)
    head, attn = plan.stage("head"), plan.stage("attn")

    assert not _ctas(plan, head) & _ctas(plan, attn)
    if rows > 2:
        assert head.base == (attn.base + attn.tasks) % plan.grid


@pytest.mark.parametrize("next_qkvg", [False, True])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rows", [2, 8, 9, layer.MAX_ROWS])
def test_past_8_rows_a_handed_on_full_launch_reads_its_code_off_the_gate_ctas(
    rows: int, full: bool, next_qkvg: bool
):
    """The code tasks run first. Past 8 rows a full launch that reads a
    handed-on projection runs them on CTAs that run no gate task (unless gate
    splits over every CTA: one request on a full layer) and no head task;
    every XCD still reads the whole code (tasks a multiple of 8). Other
    launches, and a full launch of requests of 8 rows (its attn tasks also
    take the CTAs past gate's), keep CODE_TASKS tasks from CTA 0."""
    for own_qkvg in (True, False):
        plan = _placement_plan(rows, full, next_qkvg, own_qkvg=own_qkvg)
        code = plan.stage("code")
        assert plan.stages[0].name == "code"
        assert code.tasks % 8 == 0
        paired = layer._paired_splits(full, rows, plan.chain)
        if own_qkvg or rows <= 8 or not full or paired:
            assert (code.tasks, code.base) == (layer.CODE_TASKS, 0)
            continue
        ctas = _ctas(plan, code)
        gate = _ctas(plan, plan.stage("gate"))
        assert len(gate) == plan.grid or not ctas & gate
        assert not ctas & _ctas(plan, plan.stage("head"))


@pytest.mark.parametrize("own_qkvg", [False, True])
@pytest.mark.parametrize("next_qkvg", [False, True])
@pytest.mark.parametrize("requests", [1, 2])
def test_a_full_launch_of_requests_of_8_rows_runs_its_attn_in_one_round(
    requests: int, next_qkvg: bool, own_qkvg: bool
):
    """A full layer's launch of requests of 8 rows runs two of a request's
    FULL_SPLITS splits an attn task, in one round on the grid's last CTAs: at
    one request 128 tasks on CTAs 128 .. 255, off the gate, code (CTAs 0 ..
    63) and head (16 a request from CTA 64, after gate) tasks; at two one
    task on every CTA. Gate keeps a task a block, and the merge keeps CTAs
    128 .. 255, past oproj's."""
    rows = 8 * requests
    plan = _placement_plan(rows, True, next_qkvg, own_qkvg)
    attn = plan.stage("attn")

    # A request x 2 KV heads x 128 splits, two a task.
    splits = layer.attn_splits(True)
    assert attn.tasks == requests * int(attention.KV_HEADS) * splits // 2
    assert attn.writes == ("part", "lse", "pflag")
    assert _ctas(plan, attn) == set(range(256 - 128 * requests, 256))
    # One request's attn_wide tasks take the CTAs without an attn task.
    assert plan.has_stage("attn_wide") == (requests == 1)
    if requests == 1:
        assert not _ctas(plan, attn) & _ctas(plan, plan.stage("gate"))
        wide = _ctas(plan, plan.stage("attn_wide"))
        assert wide == set(range(256)) - _ctas(plan, attn)
    assert layer._gate_halves(True, rows, 8) == 1
    assert _ctas(plan, plan.stage("code")) == set(range(64))
    assert _ctas(plan, plan.stage("head")) == set(range(64, 64 + 16 * requests))
    assert _ctas(plan, plan.stage("merge")) == set(range(128, 256))
    assert _front(plan) == ["head", "attn", "merge"]


@pytest.mark.parametrize(
    "full,rows,chain",
    [
        (True, 7, 7),
        (True, 8, 4),
        (True, 14, 7),
        (True, 16, 16),
        (False, 16, 8),
        (True, 1, 1),
    ],
)
def test_other_launches_keep_one_attn_task_a_split(full: bool, rows: int, chain: int):
    """Every other launch keeps one split an attn task, at FULL_SPLITS or
    SLIDING_SPLITS: a request's tasks in rounds past 256. A full launch of
    one request has an attn task on every CTA, so gate runs two tasks a
    block there."""
    plan = layer.layer_plan(
        full=full,
        rows=rows,
        chain=chain,
        warm_next=False,
        own_qkvg=True,
        next_qkvg=False,
        check_parity=False,
    )
    splits = layer.attn_splits(full)
    assert splits == (layer.FULL_SPLITS if full else layer.SLIDING_SPLITS)
    assert plan.stage("attn").tasks == rows // chain * int(attention.KV_HEADS) * splits
    assert layer._gate_halves(full, rows, chain) == (2 if full and rows == chain else 1)


def _front(plan) -> list[str]:
    """The order of the attention stages in ``plan``."""
    return [s.name for s in plan.stages if s.name in ("head", "attn", "merge")]


@pytest.mark.parametrize("next_qkvg", [False, True])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rows", [2, 8, 9, layer.MAX_ROWS])
def test_past_8_rows_a_handed_on_sliding_launch_runs_head_after_attn(
    rows: int, full: bool, next_qkvg: bool
):
    """Nothing in a launch reads its head tasks' KV writes when the launch
    reads a handed-on projection: past 8 rows on a sliding layer the head
    runs after attn, from CTA HANDED_ON_HEAD_BASE, on CTAs that run no attn
    and no gate task. Up to 8 rows, on a full layer, and in a launch that
    projects its own q | k | v (head and attn poll that projection) the head
    keeps its place before attn."""
    own = _placement_plan(rows, full, next_qkvg, own_qkvg=True)
    assert _front(own) == ["head", "attn", "merge"]
    plan = _placement_plan(rows, full, next_qkvg, own_qkvg=False)
    if full or rows <= 8:
        assert _front(plan) == ["head", "attn", "merge"]
        assert plan.stage("head").base == own.stage("head").base
        return
    assert _front(plan) == ["attn", "head", "merge"]
    assert plan.stage("head").base == layer.HANDED_ON_HEAD_BASE
    head = _ctas(plan, plan.stage("head"))
    gate = _ctas(plan, plan.stage("gate"))
    assert not head & (_ctas(plan, plan.stage("attn")) | gate)


# Every count of present GPUs with every launch width (one row, a request's
# 8 rows, two requests' 16 rows), the kinds of layer alternating: both lay
# the scratch out alike (see
# test_both_kinds_of_layer_lay_the_scratch_out_alike).
@pytest.mark.parametrize(
    "rows, requests, full, gpus",
    [
        (1, 1, False, 1),
        (8, 1, True, 1),
        (16, 2, False, 1),
        (1, 1, True, 2),
        (8, 1, False, 2),
        (16, 2, True, 2),
        (1, 1, False, 4),
        (8, 1, True, 4),
        (16, 2, True, 4),
    ],
)
def test_the_bench_stands_in_for_the_absent_ranks_flags_as_raised(
    gpus: int, full: bool, rows: int, requests: int
):
    """The layer bench writes ``payload | tag << 32`` into the absent ranks'
    segments (``tokenspeed_kernel.benchmark.muse_spark_monokernel_gluon``)
    of every peer region before a launch. A flag pair there must read
    exactly ``(tag << 32) | 1``, as ``raise_flag_peers`` writes it, from
    the first launch on: ``Mailbox.poll_flags`` waits for that value, so a
    ghost flag of payload 0 stops the launch. A word of a fixed peer region
    that the launch reads (ffz, ffzs, rz from 2 to 8 rows and cmbz at 8 or 16
    rows: zero-sentinel words, one copy) must read all ones, a word of value 0,
    whatever the payloads and the tag: a zero word there would read as not yet written,
    and its readers would wait for it."""
    plan = layer.layer_plan(
        full=full,
        rows=rows,
        chain=rows // requests,
        warm_next=False,
        own_qkvg=True,
        next_qkvg=False,
        check_parity=False,
        standins=tuple(range(gpus, WORLD)),
    )
    assert plan.flags == ("xflag",)
    tag = 0x1234ABCD
    sizes = dict(plan.regions)
    for parity in (0, 1):
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64)
        # The fill kernel's store, before the first launch and after settling.
        for payloads in (
            None,
            torch.full_like(gluon_inputs.absent_index(plan, parity, gpus), 7),
        ):
            ghost = gluon_inputs.ghost_payloads(plan, parity, gpus, payloads)
            scratch[gluon_inputs.absent_index(plan, parity, gpus)] = ghost | (tag << 32)
            for name in plan.flags:
                for row in range(rows):
                    base = (
                        plan.offset(name)
                        + parity * plan.peer_copy(name)
                        + row * plan.row_pairs
                    )
                    for start, pairs in moe_tail.rank_blocks(name, sizes[name]):
                        seg = pairs // WORLD
                        for rank in range(gpus, WORLD):
                            at = base + start + rank * seg
                            assert torch.all(
                                scratch[at : at + seg] == (tag << 32) | 1
                            ), (name, row, rank)
            words = scratch.view(torch.int32)
            read = {r for stage in plan.stages for r in stage.reads}
            fixed = moe_tail.FIXED_PEERS + moe_tail.RZ_PEERS + moe_tail.CMBZ_PEERS
            for name in fixed:
                if name not in read:
                    # rz at one row and past 8 rows, cmbz except at 8 and 16
                    continue
                n = moe_tail.fixed_row_words(name)
                for row in range(rows):
                    base = 2 * plan.offset(name) + row * n
                    for start, count in moe_tail.rank_blocks(name, n):
                        seg = count // WORLD
                        for rank in range(WORLD):
                            at = base + start + rank * seg
                            got = words[at : at + seg]
                            if rank < gpus:  # the present ranks' own puts
                                assert not got.any(), (name, row, rank)
                            else:
                                assert torch.all(got == -1), (name, row, rank)


# Every width: one row and 16 rows (two requests of 8), which do not read rz,
# and 2 to 8 rows, which do; both kinds of layer.
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 7, 8, 16])
def test_the_standins_set_fixed_words_only_where_the_launch_reads_them(
    rows: int, full: bool
):
    """The two-GPU tests' stand-ins for the absent ranks
    (standins.standin_fill, before each launch) set a fixed peer region's
    words only where a stage of the launch reads that region: there every
    absent rank's words of every row of the launch are set, and no other
    word. A reader zeroes the words it read, so a word that no stage of the
    launch reads would stay set past the launch, and a later launch that
    reads it would take it as written (rz at one row, which reads rr)."""
    present = (0, 1)
    chain = rows if rows <= 8 else 8
    plan = layer.layer_plan(
        full=full,
        rows=rows,
        chain=chain,
        warm_next=False,
        own_qkvg=True,
        next_qkvg=False,
        check_parity=False,
        standins=standins.absent_ranks(present),
    )
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64)
    rows_of = [(t // chain, t % chain) for t in range(rows)]
    standins.standin_fill(scratch, plan, present, rows_of, 5, 1, 1, False)
    words = scratch.view(torch.int32)
    read = {r for stage in plan.stages for r in stage.reads}
    for name, pairs in plan.fixed:
        if not plan.is_peer(name):
            continue
        n = moe_tail.fixed_row_words(name)
        at = 2 * plan.offset(name)
        held = words[at : at + 2 * pairs].view(-1, n)
        if name not in read:
            assert not held.any(), (name, "not read", int(held.count_nonzero()))
            continue
        assert not held[rows:].any(), (name, "rows past the launch's")
        for start, count in moe_tail.rank_blocks(name, n):
            seg = count // WORLD
            for rank in range(WORLD):
                got = held[:rows, start + rank * seg : start + (rank + 1) * seg]
                if rank in present:
                    assert not got.any(), (name, rank)
                else:
                    assert torch.all(got != 0), (name, rank)


def _absent_ranks_plan(full: bool, rows: int, requests: int, gpus: int):
    """The plan of :func:`_absent_ranks_worker`'s launches."""
    return layer.layer_plan(
        full=full,
        rows=requests * rows,
        chain=rows,
        warm_next=False,
        own_qkvg=True,
        next_qkvg=False,
        check_parity=False,
        standins=tuple(range(gpus, WORLD)),
    )


def _absent_ranks_worker(
    rank: int,
    init_method: str,
    gpus: int,
    full: bool,
    rows: int,
    requests: int,
    records: str,
) -> None:
    """Ranks 0 to ``gpus - 1`` (one process each) launch the TP8 layer
    through the public launcher while the host stands in for the other
    ranks: their heap bases point at a local ghost buffer, and before each
    launch their segment of every peer region holds the launch's tag (flags
    raised), as ``muse_spark_monokernel_gluon`` writes it for the layer
    bench. The present ranks' puts to each other cross the GPU links."""
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=gpus,
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{rank}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, dev)
        n = requests * rows
        plan = _absent_ranks_plan(full, rows, requests, gpus)
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        ghost = torch.zeros_like(scratch)
        bases = torch.empty(WORLD, dtype=torch.int64, device=dev)
        bases[:gpus] = group.bases.to(dev)
        bases[gpus:] = int(group.bases[rank]) + (ghost.data_ptr() - scratch.data_ptr())
        index = [gluon_inputs.absent_index(plan, p, gpus).to(dev) for p in (0, 1)]
        bits = [gluon_inputs.ghost_payloads(plan, p, gpus).to(dev) for p in (0, 1)]
        record = os.path.join(records, f"rank{rank}.rec")
        buf = stuck.stuck_buffer(256, 8, record, scratch.data_ptr(), rank)
        own = slice(rank * OWNED, (rank + 1) * OWNED)
        # Request b at length 3000 + 100 b, each with pages of its own.
        lengths = [3000 + 100 * b for b in range(requests)]
        ends = [length + rows - 1 for length in lengths]
        sh = inputs.layer_shared(42, lengths[0], n)
        tables, first = [], 1
        for end in ends:
            pages = (end + 63) // 64
            tables.append(torch.arange(first, first + pages, dtype=torch.int32))
            first += pages
        table = torch.zeros(requests, max(len(t) for t in tables), dtype=torch.int32)
        for b, t in enumerate(tables):
            table[b, : len(t)] = t
        pos = torch.cat([torch.arange(m - 1, m - 1 + rows) for m in lengths])
        slot = torch.cat(
            [
                t[q // 64].long() * 64 + q % 64
                for t, q in zip(tables, pos.view(requests, rows))
            ]
        )
        w = inputs.layer_rank_weights(rank, 64 * first)
        weights = _pack(rank, dev, sh, max(ends), full, FULL_MODEL)
        step = torch.full((1,), 5, dtype=torch.int32, device=dev)
        group.finish_prepare()
        # Two launches, so both copies of the peer regions are read.
        for lay in (1, 2):
            step.add_(1)
            gluon_inputs.fill_absent_ranks(
                scratch, index[lay & 1], bits[lay & 1], step, lay
            )
            layer.launch_gluon_muse_spark_layer_gfx950(
                weights,
                h=sh["h"][:, own].contiguous().to(dev),
                a=sh["a_in"].to(dev),
                h_out=torch.empty(n, OWNED, device=dev),
                a_out=torch.empty(n, HIDDEN, dtype=torch.bfloat16, device=dev),
                seq_len=(pos + 1).to(torch.int32).to(dev),
                slot=slot.to(dev),
                page_table=table.to(dev),
                k_cache=w["k_cache"].to(dev),
                v_cache=w["v_cache"].to(dev),
                cos_sin=inputs.rope_table(max(ends) + 1).to(dev),
                scratch=scratch,
                step=step,
                peer_bases=bases,
                layer=lay,
                chain=rows,
                whole_rows=False,
                tap=None,
                tap_slot=None,
                warm_next=None,
                proj_in=None,
                proj_out=None,
                trace_buf=None,
                stuck_rec=buf.tensor,
                check_parity=False,
                compile_only=False,
                standins=plan.standins,
            )
            torch.cuda.synchronize()
        stuck.close(buf, remove=False)
    finally:
        dist.destroy_process_group()


# ut-tokenspeed-kernel-amd-2gpu selects the gpus2 cases by this id.
@pytest.mark.parametrize("gpus", [1, 2], ids=["gpus1", "gpus2"])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rows, requests", [(1, 1), (8, 1), (8, 2)])
def test_launches_with_absent_ranks_reach_every_peer_segment(
    tmp_path, gpus: int, full: bool, rows: int, requests: int
):
    """With ``gpus`` GPUs present and the host standing in for the other
    ranks of the TP8 group, every launch must find every pair it polls:
    those the present ranks put to each other (across the GPU links when
    ``gpus`` is 2) and those the absent ranks would have written (each peer
    region's rank-ordered blocks, the words of the fixed peer regions, every
    row).
    Otherwise a poll gives up, records what it waited for and stops the
    kernel. This checks that the launches complete, not their values: the
    absent ranks' payloads are placeholders."""
    if torch.cuda.device_count() < gpus:
        pytest.skip(f"requires {gpus} GPUs")
    # A poll that gives up stops its worker; its record outlives it.
    try:
        with file_rendezvous() as init_method:
            mp.spawn(
                _absent_ranks_worker,
                args=(init_method, gpus, full, rows, requests, str(tmp_path)),
                nprocs=gpus,
                join=True,
            )
    finally:
        plan = _absent_ranks_plan(full, rows, requests, gpus)
        for rank in range(gpus):
            record = str(tmp_path / f"rank{rank}.rec")
            if os.path.exists(record):
                t = stuck.read_file(record)
                assert not stuck.records(t), "\n".join(
                    stuck.summarize(t, lambda index: [plan])
                )


@pytest.mark.parametrize("scales", ["past_a_word", "two_dims", "wider_elements"])
def test_the_packer_names_every_tensor_of_another_layout(scales: str):
    """The regular path may hold the fused projection of every rank (rank
    major) and stores the router transposed; the packer reports each such
    tensor instead of tiling the wrong rows. It also reports w2 scales that
    ex2's word loads cannot read: a byte past a word, or not three
    dimensions of bytes."""
    f32, bf16 = torch.float32, torch.bfloat16
    row = torch.empty(HIDDEN, dtype=f32)
    pooled = torch.empty(POOLED, dtype=f32)
    small = torch.empty(256, 1)
    s2 = {
        "past_a_word": torch.empty(256 * 128 * 512 + 1, dtype=torch.uint8)[1:]
        .view(256, 128, 512)
        .mT,
        "two_dims": torch.empty(256, 512, dtype=torch.uint8),
        "wider_elements": torch.empty(256, 128, 512, dtype=torch.int32).mT,
    }[scales]
    with pytest.raises(ValueError) as error:
        pack_layer(
            rank=0,
            full=False,
            qkvg=torch.empty(WORLD * QKVG, HIDDEN, dtype=bf16),
            o=torch.empty(HIDDEN, Q, dtype=bf16),
            alpha1=row,
            beta1=row,
            pre_gain=row,
            router=torch.empty(256, HIDDEN, dtype=f32),
            router_bias=torch.empty(256, dtype=f32),
            pool=torch.empty(POOLED, HIDDEN, dtype=bf16),
            experts=(small, small, small, s2),
            pre_exp_gain=pooled,
            pen_gain=pooled,
            post=torch.empty(HIDDEN, POOLED, dtype=bf16),
            post_gain=row,
            alpha2=row,
            beta2=row,
            in_gain=row,
        )
    assert str(error.value) == (
        f"qkvg: expected torch.bfloat16 ({QKVG}, {HIDDEN}), got torch.bfloat16 "
        f"({WORLD * QKVG}, {HIDDEN}); router: expected torch.float32 ({HIDDEN}, "
        f"256), got torch.float32 (256, {HIDDEN}); experts: w2 scales are not "
        "word-aligned swizzled scales"
    )


def test_the_packer_refuses_experts_past_a_buffer_loads_offset():
    """The expert stages address the expert tensors with 32-bit buffer-load
    offsets: a tensor whose bytes reach past 2^31 is refused, the last byte
    of one that ends exactly there is accepted."""
    f32, bf16, u8 = torch.float32, torch.bfloat16, torch.uint8
    row = torch.empty(HIDDEN, dtype=f32)
    pooled = torch.empty(POOLED, dtype=f32)
    small = torch.empty(256, 1, dtype=u8, device="meta")
    s2 = torch.empty(256, 128, 512, dtype=u8, device="meta").mT
    # 256 experts of 2^23 bytes end exactly at 2^31; one more byte is past it.
    at_bound = torch.empty(256, 1 << 23, dtype=u8, device="meta")
    past = torch.empty(256, (1 << 23) + 1, dtype=u8, device="meta")

    def refusal(w13):
        try:
            pack_layer(
                rank=0,
                full=False,
                qkvg=torch.empty(QKVG, HIDDEN, dtype=bf16, device="meta"),
                o=torch.empty(HIDDEN, Q, dtype=bf16, device="meta"),
                alpha1=row,
                beta1=row,
                pre_gain=row,
                # Transposed on purpose: the packer always refuses, before it
                # tiles anything, and lists every tensor it refuses.
                router=torch.empty(256, HIDDEN, dtype=f32),
                router_bias=torch.empty(256, dtype=f32),
                pool=torch.empty(POOLED, HIDDEN, dtype=bf16, device="meta"),
                experts=(w13, small, small, s2),
                pre_exp_gain=pooled,
                pen_gain=pooled,
                post=torch.empty(HIDDEN, POOLED, dtype=bf16, device="meta"),
                post_gain=row,
                alpha2=row,
                beta2=row,
                in_gain=row,
            )
        except ValueError as error:
            return str(error)
        return ""

    assert "w13 spans past 2^31 bytes" in refusal(past)
    assert "experts" not in refusal(at_bound)


def test_the_launcher_refuses_a_stuck_buffer_without_a_record_per_wave():
    """A stuck-poll buffer must hold a record for every wave of the launch
    (256 CTAs of 8 waves) and the header row: a buffer one row short is
    refused before anything compiles."""
    rows = layer.STUCK_ROWS - 1
    f32, bf16, i32 = torch.float32, torch.bfloat16, torch.int32
    with pytest.raises(ValueError, match="stuck_rec"):
        layer.launch_gluon_muse_spark_layer_gfx950(
            None,
            h=torch.zeros(1, 1024, dtype=f32),
            a=torch.zeros(1, 8192, dtype=bf16),
            h_out=torch.zeros(1, 1024, dtype=f32),
            a_out=torch.zeros(1, 8192, dtype=bf16),
            seq_len=torch.ones(1, dtype=i32),
            slot=torch.zeros(1, dtype=torch.int64),
            page_table=torch.zeros(1, 16, dtype=i32),
            k_cache=torch.zeros(16, 64, 2, 64, dtype=bf16),
            v_cache=torch.zeros(16, 64, 2, 64, dtype=bf16),
            cos_sin=torch.zeros(64, 64, dtype=f32),
            scratch=None,
            step=None,
            peer_bases=None,
            layer=1,
            chain=1,
            whole_rows=False,
            tap=None,
            tap_slot=None,
            warm_next=None,
            proj_in=None,
            proj_out=None,
            trace_buf=None,
            stuck_rec=torch.zeros(rows, 8, dtype=torch.int64),
            check_parity=False,
            compile_only=True,
        )

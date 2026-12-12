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

"""The gfx950 KVP8 decode value tail on eight GPUs.

Against the projection-first FP32 reference (its contract: max error within
2^-7 of the output's maximum, cosine above 0.9999) and against the current
merge-then-project path (``combine_dcp_attention_partials`` then
``mla_project_value``) on the same inputs, for records and partials, gated
and not, eagerly and under graph replay; a replay repeats the eager bits.
The two paths round at different points (each source's projection, or the
merged latent), so against each other they agree within 2^-6 of the
output's maximum with cosine above 0.99999.
"""

import math
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import is_cdna4

pytestmark = pytest.mark.skipif(not is_cdna4(), reason="gfx950 only")

WORLD, HEADS, LATENT, VALUE = 8, 12, 512, 128
ROWS = (1, 12, 72, 288)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _inputs(rows, seed, rank, device):
    """Build every rank's partials, W_UV, and this rank's gate.

    A fifth of each rank's rows own no key and therefore have negative-infinity
    LSE.
    """
    g = torch.Generator(device=device).manual_seed(seed)
    xs, lses = [], []
    for _ in range(WORLD):
        x = (
            torch.randn((rows, WORLD * HEADS, LATENT), generator=g, device=device) * 0.5
        ).bfloat16()
        lse = torch.randn((rows, WORLD * HEADS), generator=g, device=device) * 2 + 3
        empty = torch.randperm(rows, generator=g, device=device)[: rows // 5]
        lse[empty] = -math.inf
        x[empty] = 0
        xs.append(x)
        lses.append(lse)
    w_uv = (
        torch.randn((WORLD * HEADS, LATENT, VALUE), generator=g, device=device) * 0.05
    ).bfloat16()
    gate = (
        torch.randn((rows, 2 * HEADS * VALUE), generator=g, device=device) * 3
    ).bfloat16()
    # A column view of a wider row, as the decode projection's split gives it.
    return xs, lses, w_uv, gate[:, HEADS * VALUE :]


def _records(x, lse):
    rows = x.shape[0]
    words = LATENT // 2
    rec = torch.empty(
        (WORLD, rows, HEADS, words + 1), dtype=torch.int32, device=x.device
    )
    rec[..., :words] = (
        x.view(rows, WORLD, HEADS, LATENT)
        .transpose(0, 1)
        .contiguous()
        .view(torch.int32)
    )
    rec[..., words] = (
        lse.view(rows, WORLD, HEADS).transpose(0, 1).contiguous().view(torch.int32)
    )
    return rec


def _reference(xs, lses, w_uv, gate, rank):
    heads = slice(rank * HEADS, (rank + 1) * HEADS)
    values = [
        torch.bmm(x[:, heads].float().transpose(0, 1), w_uv[heads].float())
        .transpose(0, 1)
        .bfloat16()
        .float()
        for x in xs
    ]
    lse = torch.stack([lse_item[:, heads] for lse_item in lses])
    lse = torch.where(lse == math.inf, -math.inf, lse)
    peak = lse.amax(0)
    peak = torch.where(peak == -math.inf, torch.zeros_like(peak), peak)
    scaled = torch.exp(lse - peak)
    weight = scaled / scaled.sum(0).clamp_min(torch.finfo(torch.float32).tiny)
    acc = torch.zeros_like(values[0])
    for r in range(WORLD):
        acc = (
            acc
            + torch.where(lse[r][..., None] == -math.inf, 0.0, values[r])
            * weight[r][..., None]
        )
    out = acc.bfloat16().flatten(1)
    if gate is not None:
        out = (out.float() * torch.sigmoid(gate.float())).bfloat16()
    return out


def _current(xs, lses, w_uv, gate, rank):
    from tokenspeed_kernel.ops.attention.mla import mla_project_value
    from tokenspeed_kernel.ops.attention.mla._triton.dcp import (
        combine_dcp_attention_partials,
    )

    received = torch.stack(
        [_records(x, lse_item)[rank] for x, lse_item in zip(xs, lses, strict=True)]
    )
    latent = combine_dcp_attention_partials(
        received,
        head_dim=LATENT,
        partial_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        sink=None,
    )
    w_vc = (
        w_uv[rank * HEADS : (rank + 1) * HEADS]
        .transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
    )
    out = torch.empty(
        (latent.shape[0], HEADS * VALUE), dtype=torch.bfloat16, device=latent.device
    )
    return mla_project_value(latent, w_vc, gate=gate, out=out)


def _close(got, want, bound, cosine):
    got, want = got.float(), want.float()
    err = (got - want).abs().max().item()
    scale = want.abs().max().item()
    cos = torch.nn.functional.cosine_similarity(
        got.flatten(), want.flatten(), dim=0
    ).item()
    return (
        bool(torch.isfinite(got).all()) and err <= scale * bound and cos > cosine,
        err,
        scale,
        cos,
    )


def _worker(rank, port, errors):
    try:
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        dist.init_process_group(
            "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
        )
        from tokenspeed_kernel_amd.ops.gfx950.attention.mla.dcp_value import (
            GluonDcpValueTail,
        )

        tail = GluonDcpValueTail(
            dist.new_group(backend="gloo"),
            rank,
            device,
            heads=HEADS,
            max_rows=max(ROWS),
        )
        for index, rows in enumerate(ROWS):
            gated = index % 2 == 0
            xs, lses, w_uv, gate = _inputs(rows, 17 * rows + gated, rank, device)
            gate = gate if gated else None
            weight = w_uv.transpose(1, 2).contiguous()
            want = _reference(xs, lses, w_uv, gate, rank)
            current = _current(xs, lses, w_uv, gate, rank)
            records = _records(xs[rank], lses[rank])
            for layout in ("records", "partials"):
                out = torch.full(
                    (rows, HEADS * VALUE),
                    math.nan,
                    dtype=torch.bfloat16,
                    device=device,
                )

                def call(
                    layout=layout,
                    records=records,
                    xs=xs,
                    lses=lses,
                    weight=weight,
                    gate=gate,
                    out=out,
                ):
                    if layout == "records":
                        tail.project_records(records, weight, gate, out)
                    else:
                        tail.project_partials(xs[rank], lses[rank], weight, gate, out)

                call()
                torch.cuda.synchronize()
                eager = out.clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    call()
                out.fill_(math.nan)
                graph.replay()
                torch.cuda.synchronize()
                tag = f"rows {rows} gated {gated} {layout}"
                ok, err, scale, cos = _close(eager, want, 2**-7, 0.9999)
                if not ok:
                    errors[f"{rank} {tag}"] = (
                        f"reference: err {err:.4g} scale {scale:.4g} cos {cos:.7f}"
                    )
                ok, err, scale, cos = _close(eager, current, 2**-6, 0.99999)
                if not ok:
                    errors[f"{rank} {tag} current"] = (
                        f"err {err:.4g} scale {scale:.4g} cos {cos:.7f}"
                    )
                if not torch.equal(out, eager):
                    errors[f"{rank} {tag} replay"] = (
                        "graph replay differs from the eager call"
                    )
        dist.barrier()
        dist.destroy_process_group()
    except Exception as exc:
        errors[rank] = repr(exc)


def test_dcp_value_tail_eight_ranks():
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    errors = mp.Manager().dict()
    mp.spawn(_worker, args=(_free_port(), errors), nprocs=WORLD, join=True)
    assert not errors, "\n".join(
        f"{k}: {v}" for k, v in sorted(errors.items(), key=str)
    )


def test_dcp_value_tail_declines_what_its_control_block_cannot_hold():
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.dcp_value import (
        dcp_value_tail_supported,
    )

    # Start words run out past 1790 rows at 12 heads and 1279 at 16; from 17
    # heads the projection flags would reach the counter.
    assert dcp_value_tail_supported(HEADS, 1790)
    assert not dcp_value_tail_supported(HEADS, 1791)
    assert dcp_value_tail_supported(16, 1279)
    assert not dcp_value_tail_supported(16, 1280)
    assert not dcp_value_tail_supported(17, 1)


def test_dcp_value_tail_compiles_for_every_rank():
    """Each rank's program compiles for gfx950 without a GPU."""
    from tokenspeed_kernel_amd._extern import extern_compile_options
    from tokenspeed_kernel_amd._triton import gluon, triton
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla import dcp_value

    fn = dcp_value.gluon_mla_dcp_value_gfx950
    for rank, gated in ((0, False), (7, True)):
        constants = {
            "RANK": rank,
            "WORLD_SIZE": WORLD,
            "HEADS": HEADS,
            "MAX_ROWS": max(ROWS),
            "SLOT_BYTES": dcp_value._slot_bytes(HEADS, max(ROWS)),
            "GATED": gated,
            "MIN_NORMAL": torch.finfo(torch.float32).tiny,
            "NUM_WARPS": 4,
        }
        pointers = {
            "x_ptr": "*bf16",
            "lse_ptr": "*fp32",
            "weight_ptr": "*bf16",
            "gate_ptr": "*bf16",
            "out_ptr": "*bf16",
        }
        signature = {
            name: pointers.get(name, "i32")
            for name in fn.arg_names
            if name not in constants
        }
        signature["peers"] = ("i64",) * WORLD
        source = gluon._runtime.GluonASTSource(fn, signature, constexprs=constants)
        kernel = triton.compile(
            source,
            target=triton.backends.compiler.GPUTarget("hip", "gfx950", 64),
            options={"num_warps": 4, **extern_compile_options()},
        )
        assert "v_mfma_f32_16x16x32_bf16" in kernel.asm["amdgcn"]

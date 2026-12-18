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

"""Time one Qwen4-Exp decode monokernel layer launch on one GPU.

The layer has random weights of the real shapes of ``--geometry``
(Qwen3.8-Flash-Next or Qwen4-35B-A3B; MXFP4 or BF16 experts) and
the caches of ``--requests`` requests at ``--lengths`` tokens each: shuffled
KV pages, compressed keys and recent ring of the QSA indexer, or the Gated
DeltaNet conv and SSM state pages. Each request runs ``--chain`` rows: 1 for
a decode or MTP draft step (``--draft`` stages the index keys in the draft
scratch), ``k + 1`` for a target verify of ``k`` drafts (verify staging and
replay buffers).

A CUDA graph holds ``LAUNCHES`` launches of the layer (layer slots 0 ..
``LAUNCHES - 1``); its first node moves the step on, so no replay's polls
see an earlier replay's mailbox pairs. ``cold`` flushes the caches (a
512 MiB write, more than L2 and the 256 MB MALL) before each launch and
subtracts a graph of the flushes alone: in serving, each layer's weights
and caches come from HBM. The median replay over ``--replays`` gives the
time per launch.

With ``--trace``, one more cold launch records the stage timeline: for each
stage, the first and last time (us, from the launch's first event) at which
a wave starts, has its inputs, has computed and ends.

Run from the repository root, for example::

    B=tokenspeed-kernel/benchmarks/amd/gfx950/qwen4_exp/monokernel
    python $B/layer_bench.py --kind qsa --chain 4 --lengths 8192 262144
    python $B/layer_bench.py --kind qsa --draft --lengths 100000 --trace
    python $B/layer_bench.py --kind delta --requests 2 --chain 4
"""

from __future__ import annotations

import argparse
import dataclasses

import torch
from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import (
    prepare_qwen4_exp_delta_layer,
    prepare_qwen4_exp_qsa_layer,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.fp8.weight_preprocess import (
    pack_fp8_weight_n16k32,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import (
    preprocess_n16_mxfp4_weights,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import trace as trace_mod
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import layer

# Each geometry's dimensions: hidden, low rank, experts, top k, expert
# intermediate, GDN key / value heads (of 128), attention heads (of 256).
GEOMETRIES = {
    "flash-next": (2560, 320, 512, 10, 640, 16, 48, 24),
    "qwen4-35b": (2048, 256, 256, 8, 512, 16, 32, 16),
}


@dataclasses.dataclass(frozen=True)
class Geometry:
    """The benchmarked layer's dimensions (a ``GEOMETRIES`` entry) and the
    longest context the QSA layer is packed for (``--max-positions``)."""

    hidden: int
    lowrank: int
    experts: int
    top_k: int
    inter: int
    key_heads: int
    value_heads: int
    heads: int
    max_positions: int

    @property
    def width(self) -> int:
        """The four hyper-connection streams' width."""
        return 4 * self.hidden

    @property
    def key(self) -> int:
        """The Gated DeltaNet key width."""
        return self.key_heads * 128

    @property
    def value(self) -> int:
        """The Gated DeltaNet value width."""
        return self.value_heads * 128

    @property
    def qkv(self) -> int:
        """The Gated DeltaNet conv channels (q | k | v)."""
        return 2 * self.key + self.value


KV_DTYPES = {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}
LAUNCHES = 24
POINTS = ("start", "ready", "computed", "end")
TICK_US = trace_mod.TICK_NS / 1000


def _bf16(g, *shape, scale):
    return (torch.randn(*shape, generator=g, device="cuda") * scale).bfloat16()


def _mxfp4(g, *shape):
    """Random MXFP4 codes and UE8M0 scales of a ``[..., n, k]`` weight."""
    *lead, n, k = shape
    codes = torch.randint(0, 256, (*lead, n, k // 2), generator=g, device="cuda")
    scales = torch.randint(116, 121, (*lead, n, k // 32), generator=g, device="cuda")
    return codes.to(torch.uint8), scales.to(torch.uint8)


def _dense(weight: torch.Tensor, weights: str):
    """A projection as the prepare ops take it: the BF16 weight, or for
    ``weights`` "fp8" its weight-only FP8 form (E4M3 rows, FP32 row scales),
    as the AttnFP8 checkpoint holds the attention and GDN projections."""
    if weights == "bf16":
        return weight
    scale = (weight.float().abs().amax(1) / 448.0).clamp(min=1e-12)
    codes = (weight.float() / scale[:, None]).to(torch.float8_e4m3fn)
    return codes.contiguous(), scale


def _mixer(g, geo: Geometry):
    """A random ``GatedResidualSimple`` as the prepare ops take it."""
    width, lowrank = geo.width, geo.lowrank
    inject = _bf16(g, 4, width, scale=0.01)
    return (
        _bf16(g, width, scale=0.1),
        torch.cat(
            [_bf16(g, lowrank, width, scale=0.01), inject, torch.zeros_like(inject)]
        ),
        _bf16(g, width, lowrank, scale=0.05),
    )


def _block_fp8(g, *shape, scale):
    """Random E4M3 weights of ``shape`` and their 128 x 128 blocks' FP32
    inverse scales, which put the weights at about ``scale``."""
    codes = torch.randn(*shape, generator=g, device="cuda").to(torch.float8_e4m3fn)
    blocks = (*shape[:-2], shape[-2] // 128, shape[-1] // 128)
    return codes, scale * (0.5 + torch.rand(*blocks, generator=g, device="cuda"))


def _moe(g, experts: str, geo: Geometry) -> dict:
    """A random sparse MoE block with a shared expert (the prepare ops' MoE
    tensors), MXFP4 (the target's layers), BF16 (the MTP draft layer), or
    128 x 128 block-FP8 routed experts with a BF16 shared expert (the FP8
    checkpoint's), row-major ("fp8") or in N16/K32 tiles ("fp8n16k32")."""
    hidden, num_experts, inter = geo.hidden, geo.experts, geo.inter
    tensors = {
        "router_w": _bf16(g, num_experts, hidden, scale=0.02),
        "shared_gate_w": _bf16(g, 1, hidden, scale=0.02),
        "experts": experts,
        "top_k": geo.top_k,
    }
    if experts in ("fp8", "fp8n16k32"):
        packed = experts == "fp8n16k32"
        w13, s13 = _block_fp8(g, num_experts, 2 * inter, hidden, scale=0.02)
        w2, s2 = _block_fp8(g, num_experts, hidden, inter, scale=0.04)
        tensors.update(
            experts="fp8",
            w13=pack_fp8_weight_n16k32(w13) if packed else w13,
            s13=s13,
            w2=pack_fp8_weight_n16k32(w2) if packed else w2,
            s2=s2,
            shared_gu=_bf16(g, 2 * inter, hidden, scale=0.02),
            shared_dn=_bf16(g, hidden, inter, scale=0.04),
            n16k32=packed,
        )
        return tensors
    if experts == "bf16":
        tensors["w13"] = _bf16(g, num_experts, 2 * inter, hidden, scale=0.02)
        tensors["w2"] = _bf16(g, num_experts, hidden, inter, scale=0.04)
        tensors["shared_gu"] = _bf16(g, 2 * inter, hidden, scale=0.02)
        tensors["shared_dn"] = _bf16(g, hidden, inter, scale=0.04)
        return tensors
    bank = torch.nn.Module()
    w13, s13 = _mxfp4(g, num_experts, 2 * inter, hidden)
    w2, s2 = _mxfp4(g, num_experts, hidden, inter)
    for name, value in (
        ("w13_weight", w13),
        ("w13_weight_scale", s13),
        ("w2_weight", w2),
        ("w2_weight_scale", s2),
    ):
        bank.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
    preprocess_n16_mxfp4_weights(bank)
    tensors["banks"] = (
        bank.w13_weight,
        bank.w13_weight_scale,
        bank.w2_weight,
        bank.w2_weight_scale,
    )
    tensors["shared_gu"] = _mxfp4(g, 2 * inter, hidden)
    tensors["shared_dn"] = _mxfp4(g, hidden, inter)
    return tensors


def _qsa_tensors(g, experts: str, final: bool, weights: str, geo: Geometry) -> dict:
    hidden, heads = geo.hidden, geo.heads
    tensors = {
        "attn_mixer": _mixer(g, geo),
        "qkv": _dense(_bf16(g, (2 * heads + 4) * 256, hidden, scale=0.02), weights),
        "index_qk": _dense(_bf16(g, 640, hidden, scale=0.02), weights),
        "q_norm_w": _bf16(g, 256, scale=0.1),
        "k_norm_w": _bf16(g, 256, scale=0.1),
        "iq_norm_w": _bf16(g, 128, scale=0.1),
        "ik_norm_w": _bf16(g, 128, scale=0.1),
        "index_compress": 4,
        "index_topk_blocks": 512,
        "index_max_positions": geo.max_positions,
        "out": _dense(_bf16(g, hidden, heads * 256, scale=0.02), weights),
        "mlp_mixer": _mixer(g, geo),
        **_moe(g, experts, geo),
    }
    if final:
        norm_w, projection, up = _mixer(g, geo)
        tensors["final_mixer"] = (norm_w, projection[: geo.lowrank], up)
    return tensors


def _delta_tensors(g, experts: str, weights: str, geo: Geometry) -> dict:
    hidden, value_heads = geo.hidden, geo.value_heads
    return {
        "attn_mixer": _mixer(g, geo),
        "qkvzba": _dense(
            _bf16(g, geo.qkv + geo.value + 2 * value_heads, hidden, scale=0.02), weights
        ),
        "conv_w": _bf16(g, geo.qkv, 4, scale=0.5),
        "a_log": torch.randn(value_heads, generator=g, device="cuda") * 0.5,
        "dt_bias": torch.randn(value_heads, generator=g, device="cuda") * 0.5,
        "norm_w": (1 + _bf16(g, 128, scale=0.1).float()).bfloat16(),
        "out": _dense(_bf16(g, hidden, geo.value, scale=0.02), weights),
        "mlp_mixer": _mixer(g, geo),
        **_moe(g, experts, geo),
    }


def _tables(requests: int, pages: int) -> torch.Tensor:
    """Disjoint shuffled page tables ``[requests, pages]`` (page 0 unused)."""
    g = torch.Generator().manual_seed(pages)
    perm = torch.randperm(requests * pages, generator=g) + 1
    return perm.view(requests, pages).int().cuda()


def qsa_launcher(args, length: int, g, geo: Geometry):
    """``(launch(layer, trace_buf), plan)`` of a QSA layer at ``length``."""
    requests, chain, page = args.requests, args.chain, args.page
    rows = requests * chain
    fused = prepare_qwen4_exp_qsa_layer(
        max_rows=rows,
        tensors=_qsa_tensors(g, args.experts, args.final, args.weights, geo),
        dense_tiled=False,
    )
    kv_dtype = KV_DTYPES[args.kv_dtype]
    # Every request's last token at length - 1, its tokens at length - chain ..
    lengths = torch.full((requests,), length, dtype=torch.int32, device="cuda")
    pos = (
        lengths[:, None].long() - chain + torch.arange(chain, device="cuda")
    ).flatten()
    full_pages = -(-length // page) + 1
    full_table = _tables(requests, full_pages)
    slots = (requests * full_pages + 1) * page
    k_cache = torch.randn(slots, 2, 256, device="cuda", generator=g).to(kv_dtype)
    v_cache = torch.randn(slots, 2, 256, device="cuda", generator=g).to(kv_dtype)
    q_pages, r_pages = -(-length // 256) + 1, -(-length // 64) + 1
    qsa_table, recent_table = (
        _tables(requests, q_pages),
        _tables(requests, r_pages),
    )
    compressed = (
        torch.randn(requests * q_pages + 1, 64, 1, 128, device="cuda", generator=g)
        * 0.1
    ).bfloat16()
    raw_key = torch.randn(
        requests * r_pages + 1, 4, 1, 128, device="cuda", generator=g
    ).bfloat16()
    rope_position = torch.zeros(requests * r_pages + 1, 3, dtype=torch.int64).cuda()
    staging = draft = None
    if chain > 1:
        staging = (
            torch.zeros(rows, 128, dtype=torch.bfloat16, device="cuda"),
            torch.zeros(rows, 3, dtype=torch.int64, device="cuda"),
            torch.zeros(rows, dtype=torch.int64, device="cuda"),
            torch.zeros(rows, dtype=torch.int64, device="cuda"),
        )
    elif args.draft:
        draft = (
            torch.zeros(rows, 4, 1, 128, dtype=torch.bfloat16, device="cuda"),
            torch.zeros(rows, 3, dtype=torch.int64, device="cuda"),
            torch.full((rows, 4), -1, dtype=torch.int64, device="cuda"),
        )
    scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device="cuda")
    h = (torch.randn(rows, geo.width, device="cuda", generator=g) * 3).bfloat16()
    h_out = torch.empty_like(h)
    mixed = torch.empty(rows, geo.hidden, dtype=torch.bfloat16, device="cuda")
    cos_sin = torch.randn(length + chain, 64, device="cuda", generator=g)
    positions = pos[None].expand(3, -1).contiguous()
    step = torch.zeros(2, dtype=torch.int32, device="cuda")

    def launch(lay: int, trace_buf=None) -> None:
        layer.launch_gluon_qwen4_exp_qsa_layer_gfx950(
            h,
            h_out,
            fused.weights,
            chain=chain,
            cos_sin=cos_sin,
            positions=positions,
            seq_len=lengths,
            full_table=full_table,
            page_size=page,
            k_cache=k_cache,
            v_cache=v_cache,
            qsa_table=qsa_table,
            recent_table=recent_table,
            compressed=compressed,
            raw_key=raw_key,
            rope_position=rope_position,
            staging=staging,
            draft=draft,
            accepted=None,
            scratch=scratch,
            step=step,
            layer=lay,
            mixed_out=mixed if args.final else None,
            advance_step=False,
            trace_buf=trace_buf,
        )

    plan = layer.qsa_plan(
        fused.weights.dims,
        args.final,
        rows,
        chain,
        layer.experts_format(fused.weights),
        False,
    )
    return launch, step, plan


def delta_launcher(args, length: int, g, geo: Geometry):
    """``(launch(layer, trace_buf), plan)`` of a Gated DeltaNet layer (its
    work does not depend on ``length``)."""
    del length
    requests, chain = args.requests, args.chain
    rows = requests * chain
    fused = prepare_qwen4_exp_delta_layer(
        max_rows=rows,
        tensors=_delta_tensors(g, args.experts, args.weights, geo),
        dense_tiled=False,
    )
    pages = 2 * requests + 1
    conv = torch.randn(pages, geo.qkv, 3, device="cuda", generator=g).bfloat16()
    ssm = (
        torch.randn(pages, geo.value_heads, 128, 128, device="cuda", generator=g) * 0.1
    )
    state_in = torch.arange(requests, dtype=torch.int32, device="cuda") * 2 + 1
    if chain == 1:
        state_out, conv_out, conv_rows, replay = state_in + 1, conv, state_in + 1, None
    else:
        state_out = torch.full_like(state_in, -1)
        conv_out = torch.zeros(rows, geo.qkv, 3, dtype=torch.bfloat16, device="cuda")
        conv_rows = torch.arange(rows, dtype=torch.int32, device="cuda")
        replay = torch.zeros(
            rows,
            geo.qkv - geo.key + 2 * geo.value_heads,
            dtype=torch.bfloat16,
            device="cuda",
        )
    scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device="cuda")
    h = (torch.randn(rows, geo.width, device="cuda", generator=g) * 3).bfloat16()
    h_out = torch.empty_like(h)
    step = torch.zeros(2, dtype=torch.int32, device="cuda")

    def launch(lay: int, trace_buf=None) -> None:
        layer.launch_gluon_qwen4_exp_delta_layer_gfx950(
            h,
            h_out,
            fused.weights,
            chain=chain,
            conv_state=conv,
            ssm_state=ssm,
            state_in=state_in,
            state_out=state_out,
            conv_out=conv_out,
            conv_out_rows=conv_rows,
            replay=replay,
            scratch=scratch,
            step=step,
            layer=lay,
            trace_buf=trace_buf,
            ple_step=None,
            warm=None,
        )

    plan = layer.delta_plan(
        fused.weights.dims, False, rows, chain, layer.experts_format(fused.weights)
    )
    return launch, step, plan


def _median_us(graph, replays: int) -> float:
    """Median time of one replay, per launch."""
    graph.replay()
    torch.cuda.synchronize()
    start = [torch.cuda.Event(enable_timing=True) for _ in range(replays)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(replays)]
    for i in range(replays):
        start[i].record()
        graph.replay()
        end[i].record()
        # A deep unsynced queue of graph replays can crash the host on gfx950.
        if i % 16 == 15:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(start, end))
    return times[replays // 2] * 1e3 / LAUNCHES


def print_trace(t: torch.Tensor, names: list[str]) -> None:
    t = t.double()
    base = t[t > 0].min()
    for i, name in enumerate(names):
        cells = []
        for pt, label in enumerate(POINTS):
            v = t[:, 4 * i + pt, :]
            v = v[v > 0]
            if v.numel():
                lo = (v.min() - base).item() * TICK_US
                hi = (v.max() - base).item() * TICK_US
                cells.append(f"{label} {lo:6.1f}-{hi:6.1f}")
        print(f"  {name:4s} " + " | ".join(cells))


def run(args, length: int, geo: Geometry) -> None:
    g = torch.Generator(device="cuda").manual_seed(1)
    make = qsa_launcher if args.kind == "qsa" else delta_launcher
    launch, step, plan = make(args, length, g, geo)
    flush = torch.zeros(1 << 29, dtype=torch.int8, device="cuda")

    def launches(cold: bool, work: bool) -> None:
        step.add_(1)
        for lay in range(LAUNCHES):
            if cold:
                flush.zero_()
            if work:
                launch(lay)

    # Compile and warm up outside the graphs.
    launches(False, True)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    graphs = {}
    with torch.cuda.stream(stream):
        for name, cold, work in (
            ("warm", False, True),
            ("cold", True, True),
            ("flush", True, False),
        ):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                launches(cold, work)
            graphs[name] = graph
    torch.cuda.synchronize()
    us = {name: _median_us(graph, args.replays) for name, graph in graphs.items()}
    rows = args.requests * args.chain
    what = "draft" if args.draft else ("verify" if args.chain > 1 else "decode")
    print(
        f"{args.kind} {what} {args.requests}x{args.chain} rows, {length} tokens, "
        f"{args.kv_dtype} KV, {args.weights} projections, {args.experts} experts: "
        f"warm {us['warm']:.1f} us, "
        f"cold {us['cold'] - us['flush']:.1f} us per launch ({rows} rows)",
        flush=True,
    )
    if args.trace:
        buf = torch.zeros(
            layer.GRID, int(trace_mod.EVENTS), layer.NUM_WARPS, dtype=torch.int64
        ).cuda()
        step.add_(1)
        flush.zero_()
        launch(0, buf)
        torch.cuda.synchronize()
        print_trace(buf.cpu(), [s.name for s in plan.stages])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--kind", choices=("qsa", "delta"), default="qsa")
    p.add_argument("--geometry", choices=tuple(GEOMETRIES), default="flash-next")
    p.add_argument("--lengths", type=int, nargs="+", default=[8192])
    p.add_argument(
        "--max-positions",
        type=int,
        default=262144,
        help="longest context the QSA layer serves (it sizes the block "
        "selection's chunks)",
    )
    p.add_argument("--requests", type=int, default=1)
    p.add_argument("--chain", type=int, default=1, help="rows per request")
    p.add_argument("--draft", action="store_true", help="an MTP draft step")
    p.add_argument("--kv-dtype", choices=tuple(KV_DTYPES), default="fp8")
    p.add_argument(
        "--experts", choices=("mxfp4", "bf16", "fp8", "fp8n16k32"), default="mxfp4"
    )
    p.add_argument(
        "--weights",
        choices=("bf16", "fp8"),
        default="bf16",
        help="attention / GDN projections: BF16, or weight-only FP8 (AttnFP8)",
    )
    p.add_argument("--final", action="store_true", help="with the final mixer")
    p.add_argument("--page", type=int, default=64, help="KV page size")
    p.add_argument("--replays", type=int, default=50)
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    geo = Geometry(*GEOMETRIES[args.geometry], max_positions=args.max_positions)
    if args.draft and args.chain != 1:
        p.error("a draft step has one row per request")
    for length in args.lengths:
        run(args, length, geo)


if __name__ == "__main__":
    main()

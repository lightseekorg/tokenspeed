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
"""One rank's GLM-5.3 attention operands, the launch on them, and FP64 math.

The references take the launch's own inputs of a stage where a tight tolerance
needs it: E4M3 activations put 2.6% of error on a projection, so two correct
paths differ by that much a stage.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
    attn_core,
    attn_layer,
    attn_proj,
    attn_words,
    dims,
)

# What takes dimensions here has these as its default. TP4 differs in attn and
# world.
D = dims.GLM53_TP8
H = D.hidden
Q, KL, PE, KD, NOPE = 2048, 512, 64, 576, 192
TOPK, PAGE = 2048, 64
SCALE = 256**-0.5
INPUT_EPS, LATENT_EPS = 1e-5, 1e-6
THETA = 8e6
MAX_POSITIONS = 1 << 20
# The error of a projection on the inputs it got. Its partial sums round to
# BF16 (0.0017 a row), and where a group's maximum is a multiple of 7, an
# activation can lie exactly between two codes, which the launch's reciprocal
# and FP64 then break differently: one large activation moves a row to 0.0055.
PROJECTION = 0.006
BF16, E4M3 = torch.bfloat16, torch.float8_e4m3fn


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def error(got: torch.Tensor, want: torch.Tensor) -> float:
    """The largest relative RMS error of a row."""
    d = (got.double() - want.double()).flatten(1).square().sum(1)
    return float((d / want.double().flatten(1).square().sum(1)).sqrt().max())


def rotary_table(device) -> torch.Tensor:
    """FP32 ``[positions, 64]``: 32 cosines, then 32 sines."""
    steps = torch.arange(0, PE, 2, device=device, dtype=torch.float64) / PE
    angle = torch.arange(MAX_POSITIONS, device=device)[:, None] / THETA**steps
    return torch.cat((angle.cos(), angle.sin()), -1).float()


def _fp8_weight(shape, g, device):
    """E4M3 codes of a unit Gaussian in 128 x 128 blocks, and block scales
    that give a projection of unit inputs unit outputs."""
    n, k = shape
    w = torch.randn(n, k, generator=g, device=device)
    blocks = w.unflatten(0, (-1, 128)).unflatten(2, (-1, 128))
    scale = blocks.abs().amax(dim=(1, 3)) / 448
    codes = (blocks / scale[:, None, :, None]).flatten(2, 3).flatten(0, 1).to(E4M3)
    return codes, scale * k**-0.5


@dataclass
class Layer:
    """A layer's weights as the launch takes them."""

    in_norm: torch.Tensor
    qkv: tuple[torch.Tensor, torch.Tensor]
    q_norm: torch.Tensor
    kv_norm: torch.Tensor
    q_b: tuple[torch.Tensor, torch.Tensor]
    w_kc: torch.Tensor  # [heads, 512, 192]
    w_vc: torch.Tensor  # [heads, 256, 512]
    o: tuple[torch.Tensor, torch.Tensor]

    @classmethod
    def random(cls, rank: int, device, d: dims.Dims = D) -> Layer:
        own = torch.Generator(device).manual_seed(1000 + rank)
        every = torch.Generator(device).manual_seed(77)

        def norm(n):
            return (1 + torch.randn(n, generator=every, device=device) / 8).bfloat16()

        def bf16(*shape):
            return (torch.randn(*shape, generator=own, device=device) / 20).bfloat16()

        return cls(
            in_norm=norm(H),
            qkv=_fp8_weight((2688, H), every, device),
            q_norm=norm(Q),
            kv_norm=norm(KL),
            q_b=_fp8_weight((d.attn, Q), own, device),
            w_kc=bf16(d.attn // 256, KL, NOPE),
            w_vc=bf16(d.attn // 256, 256, KL),
            o=_fp8_weight((H, d.attn), own, device),
        )


# --- FP64 math ---------------------------------------------------------------


def weight(codes, scales):
    """The FP64 values of a block-scaled weight."""
    s = scales.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
    return codes.double() * s


def quantized(x):
    """FP64 rows after the E4M3 activation quantizer (a scale a group of
    128)."""
    g = x.unflatten(-1, (-1, 128))
    s = g.abs().amax(-1, keepdim=True).clamp(min=1e-10) / 448
    return ((g / s).float().to(E4M3).double() * s).flatten(-2)


def same(x):
    return x


def rmsnorm(x, w, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w.double()


def turned(x, positions, table):
    """``x [rows, ..., 64]`` with its pairs turned to the rows' positions."""
    t = table[positions].double().view(len(positions), *[1] * (x.ndim - 2), PE)
    cos, sin = t.chunk(2, -1)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2)


def latents(layer, x, act):
    """The q and kv latents ``[rows, 2624]`` of the layer input ``x``."""
    normed = rmsnorm(x.double(), layer.in_norm, INPUT_EPS)
    return (act(normed) @ weight(*layer.qkv).T)[:, : Q + KD]


def new_keys(layer, lat, positions, table):
    kv = rmsnorm(lat[:, Q : Q + KL], layer.kv_norm, LATENT_EPS)
    return torch.cat((kv, turned(lat[:, Q + KL :], positions, table)), 1)


def query_columns(layer, lat, act):
    """q_b's output ``[rows, heads, 256]``."""
    q = rmsnorm(lat[:, :Q], layer.q_norm, LATENT_EPS)
    return (act(q) @ weight(*layer.q_b).T).view(len(lat), -1, 256)


def absorbed(layer, columns, positions, table):
    """The core's query ``[rows, heads, 576]``."""
    lat = torch.einsum("rhk,hnk->rhn", columns[..., :NOPE], layer.w_kc.double())
    return torch.cat((lat, turned(columns[..., NOPE:], positions, table)), -1)


def attended(layer, query, keys_of):
    """The value rows ``[rows, attn]``; ``keys_of[r]`` holds the row's
    selected keys ``[n, 576]``."""
    out = []
    for q, keys in zip(query.double(), keys_of, strict=True):
        p = torch.softmax(q @ keys.double().T * SCALE, -1)
        lat = p @ keys[:, :KL].double()
        out.append(torch.einsum("hk,hnk->hn", lat, layer.w_vc.double()).flatten())
    return torch.stack(out)


def assert_rounded(codes: torch.Tensor, exact: torch.Tensor) -> None:
    """E4M3 ``codes`` of FP64 values that went through BF16: half an E4M3 step
    away at most, and half a BF16 step (2^-8) of the value and of what it is
    made of: a product's inputs, or a turned pair, which can be several times
    the row's RMS where the value is small."""
    got, exact = codes.double().flatten(1), exact.flatten(1)
    size = torch.maximum(got.abs(), exact.abs())
    step = torch.exp2(torch.floor(torch.log2(size.clamp(min=2**-6))) - 3)
    slack = 2**-8 * size + 2**-6 * exact.square().mean(1, keepdim=True).sqrt()
    assert ((got - exact).abs() <= step / 2 + slack).all()


def assert_projections(layer, batch, table, lat, columns, keys, query) -> None:
    """The stages up to the core's query, each on the inputs it really got."""
    at = batch.positions
    assert error(lat, latents(layer, batch.x, quantized)) < PROJECTION
    lat, columns = lat.double(), columns.double()
    assert error(columns, query_columns(layer, lat, quantized)) < PROJECTION
    assert_rounded(keys, new_keys(layer, lat, at, table))
    assert_rounded(query, absorbed(layer, columns, at, table))


# --- A batch -----------------------------------------------------------------


@dataclass
class Batch:
    """The rows of a launch: ``len(contexts)`` requests of ``chain`` tokens
    after ``contexts`` cached ones, and the slots that each row selected.

    A row selects its own token and every token of its request before it in
    the launch, whose keys the launch itself computes, up to 63 more of the
    newest and random older ones, all in random order. A shorter context is
    selected whole. Past a row's count lie slots of the pool, and numbers that
    are no slot.
    """

    x: torch.Tensor
    slots: torch.Tensor
    lens: torch.Tensor
    locs: torch.Tensor
    positions: torch.Tensor
    pool: torch.Tensor  # E4M3 [slots, 576] what the cache holds before
    chain: int

    @property
    def rows(self) -> int:
        return len(self.lens)

    def selected(self, r: int) -> torch.Tensor:
        return self.slots[r, : int(self.lens[r])].long()


def make_batch(x, contexts, chain, *, seed) -> Batch:
    device = x.device
    g = torch.Generator().manual_seed(seed)
    rows = len(contexts) * chain
    assert rows == len(x)
    pages = [-(-(n + chain) // PAGE) for n in contexts]
    order = torch.randperm(sum(pages) + 1, generator=g)
    of_request = order[: sum(pages)].split(pages)
    slots, lens, locs = [], [], []
    for n, page in zip(contexts, of_request, strict=True):
        slot = (page[:, None] * PAGE + torch.arange(PAGE)).flatten()
        for t in range(chain):
            limit = n + t + 1
            newest = torch.arange(max(limit - 64, 0), limit)
            older = torch.randperm(limit - len(newest), generator=g)
            pick = torch.cat((newest, older[: TOPK - len(newest)]))
            pick = pick[torch.randperm(len(pick), generator=g)]
            row = torch.randint(0, len(order) * PAGE, (TOPK,), generator=g)
            row[1::3] = 2**31 - 1
            row[2::3] = -(2**31)
            row[: len(pick)] = slot[pick]
            slots.append(row)
            lens.append(len(pick))
            locs.append(int(slot[limit - 1]))
    gd = torch.Generator(device).manual_seed(seed)
    pool = torch.randn(len(order) * PAGE, KD, generator=gd, device=device)
    start = [n + t for n in contexts for t in range(chain)]
    return Batch(
        x=x,
        slots=torch.stack(slots).int().to(device),
        lens=torch.tensor(lens, dtype=torch.int32, device=device),
        locs=torch.tensor(locs, device=device),
        positions=torch.tensor(start, device=device),
        pool=pool.to(E4M3),
        chain=chain,
    )


# --- The launch --------------------------------------------------------------


class Launcher:
    """The launch's persistent state on one rank. Without a group it runs
    every stage before ``o``, whose reduction needs the other ranks."""

    def __init__(self, rank: int, group, heap, d: dims.Dims = D):
        self.rank, self.group, self.dims = rank, group, d
        self.device = torch.device("cuda", torch.cuda.current_device())
        plan = self.plan(4, 4)
        n = attn_layer.peer_table(d).words
        kw = dict(dtype=torch.int64, device=self.device)
        self.local = torch.zeros(attn_words.buffer_words(plan), **kw)
        self.counts = torch.zeros(dims.GRID, dtype=torch.int32, device=self.device)
        if group is None:
            self.words = torch.zeros(n, **kw)
            self.bases = torch.zeros(d.world, **kw)
        else:
            self.words = heap.zeros((n,), dtype=torch.int64)
            self.bases = group.bases
        self.table = rotary_table(self.device)
        if group is not None:
            n_back = attn_words.buffer_words(attn_layer.back_plan(d, 4, 4))
            self.back = (
                torch.zeros(n_back, **kw),
                heap.zeros((n,), dtype=torch.int64),
                torch.zeros_like(self.counts),
            )

    def plan(self, rows: int, chain: int):
        plan = attn_layer.attn_plan(self.dims, rows, chain)
        if self.group is None:
            plan = plan.only(tuple(s for s in attn_layer.ORDER if s != "o"))
        return plan

    def run(
        self, layer: Layer, batch: Batch, cache=None, table=None, out=None
    ) -> Result:
        """Launch on a copy of the batch's cache, or on ``cache``, an E4M3
        ``[slots, 576]`` that it then writes. ``table`` and ``out`` replace the
        rotary table and the buffer of the output rows."""
        cache = batch.pool.clone() if cache is None else cache
        table = self.table if table is None else table
        out = torch.empty_like(batch.x) if out is None else out
        out.fill_(3)
        self.launch(layer, batch, cache, table, out)
        torch.cuda.synchronize()
        plan = self.plan(batch.rows, batch.chain)
        return Result(plan, batch, cache, out, self._words(plan))

    def launch(self, layer: Layer, batch: Batch, cache, table, out) -> None:
        """Issue one launch, which a graph can capture."""
        plan = self.plan(batch.rows, batch.chain)
        # The fields of ProjOps, CoreOps and OutOps in order.
        proj = (
            batch.x, layer.in_norm, *layer.qkv, layer.q_norm, layer.kv_norm,
            *layer.q_b, layer.w_kc, cache, batch.locs, batch.positions, table,
        )  # fmt: skip
        core = (
            cache, batch.slots, batch.lens, batch.locs, layer.w_vc, layer.qkv[0],
        )  # fmt: skip
        attn_layer.launch_gluon_glm5_attn_gfx950(
            plan,
            (
                self.local, self.words, self.counts, self.bases, proj, core,
                (batch.x, *layer.o, out),
            ),
            None,
            rank=self.rank,
            softmax_scale=SCALE,
            input_eps=INPUT_EPS,
            latent_eps=LATENT_EPS,
        )  # fmt: skip

    def launch_back(self, layer: Layer, batch: Batch, query, cache, out) -> None:
        """Issue one launch from the core on."""
        core = (
            cache, batch.slots, batch.lens, batch.locs, layer.w_vc, layer.qkv[0],
        )  # fmt: skip
        attn_layer.launch_gluon_glm5_attn_back_gfx950(
            attn_layer.back_plan(self.dims, batch.rows, batch.chain),
            (*self.back, self.bases, query, core, (batch.x, *layer.o, out)),
            None,
            rank=self.rank,
            softmax_scale=SCALE,
        )

    def _words(self, plan):
        """The payloads of the last launch's words, by region."""
        copy = (int(self.counts[0]) - 1) % 2
        block = self.local.view(2, dims.MAX_ROWS, -1)[copy, : plan.rows]
        d = self.dims
        sizes = dict(attn_proj.regions(d) + attn_core.regions(d))
        out = {}
        for name, n in sizes.items():
            w = block[:, plan.offset(name) : plan.offset(name) + n]
            if name == "nkey":  # a plain copy, with a word of its own to wait on
                out[name] = w.clone()
                continue
            assert (w != 0).all(), f"{name}: a word is missing"
            out[name] = ~w
        return out


class Result:
    """A launch's outputs, and what its stages handed over, in FP32."""

    def __init__(self, plan, batch, cache, out, words):
        self.batch, self.cache, self.out = batch, cache, out
        self._raw = words
        rows = plan.rows
        sx = words["rx"].contiguous().view(torch.float32)[:, :1]
        parts = words["lat"].contiguous().view(BF16).float().view(rows, 3, 82, 32)
        self.latents = parts.sum(1).flatten(1) * sx
        factor = words["fq"].contiguous().view(torch.float32)[:, :1]
        columns = words["qp"].contiguous().view(BF16).float().view(rows, 4, -1)
        self.columns = (columns.sum(1) * factor).view(rows, -1, 256)
        self.query = words["qry"].contiguous().view(E4M3).view(rows, -1, KD)
        self.new_keys = words["nkey"].contiguous().view(E4M3)
        self.value = words["val"].contiguous().view(BF16)

    def row_bits(self, r: int) -> torch.Tensor:
        """Every bit that row ``r`` leaves: its hand-offs, key and output."""
        own = [w[r] for w in self._raw.values()]
        key = self.cache[self.batch.locs[r]]
        return torch.cat([bits(t) for t in (*own, key, self.out[r])])

    def keys(self, r: int) -> torch.Tensor:
        """The keys that row ``r`` had to attend."""
        return self.cache[self.batch.selected(r)]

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
"""The operands of a GLM-5.3 indexer layer, its front launch, and FP64 math."""

from __future__ import annotations

from dataclasses import dataclass

import glm5_attention_reference as ref
import torch
from glm5_attention_reference import (
    BF16,
    E4M3,
    INPUT_EPS,
    KD,
    LATENT_EPS,
    PAGE,
    PE,
    D,
    H,
    Q,
)
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
    attn_proj,
    attn_words,
    dims,
    index_front,
    index_proj,
    topk_score,
)

INDEX_HEADS, DIM = 32, 128
TASKS = 256  # score tasks of a selection
PAGE_BYTES = PAGE * (DIM + 4)
KEY_EPS = 1e-6


@gluon.jit
def _deal(out, steps):
    """Every task's positions, ``out[task, j]``."""
    j = gl.arange(0, 256, gl.BlockedLayout([1], [64], [4], [0]))
    task = gl.program_id(0)
    for step in range(steps):
        at = step * 256 + j
        position = topk_score.position(
            at // topk_score.STEP, at % topk_score.STEP, task
        )
        gl.store(out + task * steps * 256 + at, position)


def dealt(length: int, device) -> torch.Tensor:
    """The positions that the selection deals to each score task, ``[task,
    key]``, past ``length`` too."""
    steps = -(-length // (TASKS * 256))
    out = torch.empty((TASKS, steps * 256), dtype=torch.int32, device=device)
    _deal[(TASKS,)](out, steps, num_warps=4)
    return out


@dataclass
class IndexLayer:
    """The weights of an indexer layer: its attention and its indexer."""

    attn: ref.Layer
    wq_b: tuple[torch.Tensor, torch.Tensor]  # E4M3 [4096, 2048], FP32 [32, 16]
    wk: torch.Tensor  # BF16 [160, hidden]: the key, then the head weights
    gain: torch.Tensor  # FP32 [128] the key norm's weight
    bias: torch.Tensor  # and bias

    @classmethod
    def random(cls, seed: int, device, d: dims.Dims = D) -> IndexLayer:
        g = torch.Generator(device).manual_seed(500 + seed)
        wk = torch.randn(DIM + INDEX_HEADS, H, generator=g, device=device)
        return cls(
            attn=ref.Layer.random(seed, device, d),
            wq_b=ref._fp8_weight((INDEX_HEADS * DIM, Q), g, device),
            wk=(wk * H**-0.5).bfloat16(),
            gain=1 + torch.randn(DIM, generator=g, device=device) / 8,
            bias=torch.randn(DIM, generator=g, device=device) / 8,
        )


def inside(rows: torch.Tensor) -> torch.Tensor:
    """The same rows, one row after the start of an allocation."""
    return torch.cat((rows[:1], rows))[1:]


def random_plane(batch: ref.Batch, seed: int) -> torch.Tensor:
    """An index plane of the batch's pages, every byte random."""
    g = torch.Generator(batch.x.device).manual_seed(seed)
    shape = (len(batch.pool) // PAGE, PAGE_BYTES)
    return torch.randint(
        0, 256, shape, generator=g, dtype=torch.uint8, device=batch.x.device
    )


def plane_rows(plane: torch.Tensor, slots: torch.Tensor):
    """The E4M3 codes ``[n, 128]`` and FP32 scales ``[n]`` at ``slots``."""
    page, place = slots // PAGE, slots % PAGE
    codes = plane[:, : PAGE * DIM].view(-1, PAGE, DIM)[page, place]
    scales = plane[:, PAGE * DIM :].contiguous().view(torch.float32)[page, place]
    return codes.contiguous().view(E4M3), scales


@dataclass
class Front:
    """What a front leaves: the caches after it and the selection's and the
    core's inputs."""

    cache: torch.Tensor  # E4M3 [slots, 576]
    plane: torch.Tensor  # uint8 [pages, PAGE_BYTES]
    query: torch.Tensor  # E4M3 [rows, heads, 576] the core's
    q: torch.Tensor  # E4M3 [rows, 32, 128] the index query
    q_scales: torch.Tensor  # FP32 [rows, 32]
    weights: torch.Tensor  # BF16 [rows, 32]

    def index_query(self) -> torch.Tensor:
        return self.q.double() * self.q_scales.double()[..., None]


# --- FP64 math ---------------------------------------------------------------


def index_columns(layer: IndexLayer, lat, act):
    """wq_b's output ``[rows, 32, 128]``, before its channels turn."""
    q = ref.rmsnorm(lat[:, :Q], layer.attn.q_norm, LATENT_EPS)
    out = act(q) @ ref.weight(*layer.wq_b).T
    return out.view(len(lat), INDEX_HEADS, DIM)


def turned_head(x, positions, table):
    """The first 64 of each 128 channels turned."""
    return torch.cat((ref.turned(x[..., :PE], positions, table), x[..., PE:]), -1)


def key_and_weights(layer: IndexLayer, x):
    """The key before its norm, and the head weights."""
    normed = ref.rmsnorm(x.double(), layer.attn.in_norm, INPUT_EPS)
    return (normed @ layer.wk.double().T).split([DIM, INDEX_HEADS], 1)


def index_keys(layer: IndexLayer, key, positions, table):
    d = key - key.mean(1, keepdim=True)
    d = d * torch.rsqrt(d.square().mean(1, keepdim=True) + KEY_EPS)
    normed = d * layer.gain.double() + layer.bias.double()
    return turned_head(normed, positions, table)


# --- The launch --------------------------------------------------------------


class Launcher:
    """The front launch's persistent state."""

    def __init__(self, d: dims.Dims = D):
        self.dims = d
        self.device = torch.device("cuda", torch.cuda.current_device())
        n = attn_words.buffer_words(self.plan(4, 4))
        self.local = torch.zeros(n, dtype=torch.int64, device=self.device)
        self.counts = torch.zeros(dims.GRID, dtype=torch.int32, device=self.device)
        self.table = ref.rotary_table(self.device)

    def plan(self, rows: int, chain: int):
        return index_front.index_front_plan(self.dims, rows, chain)

    def outputs(self, batch: ref.Batch, plane: torch.Tensor) -> Front:
        """Outputs to launch into, with a copy of the batch's cache and of
        ``plane``."""
        rows, device = batch.rows, self.device
        return Front(
            cache=batch.pool.clone(),
            plane=plane.clone(),
            query=torch.zeros(
                rows, self.dims.attn // 256, KD, dtype=E4M3, device=device
            ),
            q=torch.zeros(rows, INDEX_HEADS, DIM, dtype=E4M3, device=device),
            q_scales=torch.zeros(rows, INDEX_HEADS, device=device),
            weights=torch.zeros(rows, INDEX_HEADS, dtype=BF16, device=device),
        )

    def operands(self, layer: IndexLayer, batch, out: Front) -> tuple[tuple, tuple]:
        """The fields of a launch's ProjOps and IndexOps in order."""
        w = layer.attn
        proj = (
            batch.x, w.in_norm, *w.qkv, w.q_norm, w.kv_norm, *w.q_b, w.w_kc,
            out.cache, batch.locs, batch.positions, self.table,
        )  # fmt: skip
        index = (
            *layer.wq_b, layer.wk, layer.gain, layer.bias, out.plane, batch.locs,
            batch.positions, self.table, out.q, out.q_scales, out.weights,
        )  # fmt: skip
        return proj, index

    def launch(self, layer: IndexLayer, batch, out: Front) -> None:
        """Issue one launch, which a graph can capture."""
        proj, index = self.operands(layer, batch, out)
        index_front.launch_gluon_glm5_index_front_gfx950(
            self.plan(batch.rows, batch.chain),
            (self.local, self.counts, proj, index, out.query),
            None,
            input_eps=INPUT_EPS,
            latent_eps=LATENT_EPS,
            key_eps=KEY_EPS,
        )

    def run(self, layer: IndexLayer, batch, plane) -> Result:
        out = self.outputs(batch, plane)
        self.launch(layer, batch, out)
        torch.cuda.synchronize()
        return Result(batch, out, self._words(batch))

    def _words(self, batch):
        """The payloads of the last launch's words, by region."""
        plan = self.plan(batch.rows, batch.chain)
        copy = (int(self.counts[0]) - 1) % 2
        block = self.local.view(2, dims.MAX_ROWS, -1)[copy, : batch.rows]
        d = self.dims
        size = dict(attn_proj.regions(d) + index_proj.regions())
        out = {}
        for name, _ in plan.regions:
            first = plan.offset(name)
            w = block[:, first : first + size[name]].contiguous()
            assert (w != 0).all(), f"{name}: a word is missing"
            out[name] = ~w
        return out


class Result:
    """A launch's outputs, and what its stages handed over, in FP32."""

    def __init__(self, batch, out: Front, words):
        self.batch, self.out, self._raw = batch, out, words
        rows = batch.rows
        sx = words["rx"].view(torch.float32)[:, :1]
        parts = words["lat"].view(BF16).float().view(rows, 3, 82, 32)
        self.latents = parts.sum(1).flatten(1) * sx
        factor = words["fq"].view(torch.float32)[:, :1]
        columns = words["qp"].view(BF16).float().view(rows, 4, -1)
        self.columns = (columns.sum(1) * factor).view(rows, -1, 256)
        columns = words["iqp"].view(BF16).float().view(rows, 4, INDEX_HEADS * DIM)
        self.index_columns = (columns.sum(1) * factor).view(rows, INDEX_HEADS, DIM)
        # A slice: the key's words, then two halves of pairs of head weights.
        key, heads = words["ikp"].view(rows, 6, 48).split([32, 16], -1)
        key = key.contiguous().view(BF16).float()
        heads = heads.contiguous().view(torch.float32).view(rows, 6, 2, 8, 2)
        parts = torch.cat((key, heads.transpose(2, 3).flatten(2)), -1)
        self.key_weights = (parts.sum(1) * sx).bfloat16()

    def row_bits(self, r: int) -> torch.Tensor:
        """Every bit that row ``r`` leaves: its hand-offs, keys and outputs."""
        o, slot = self.out, self.batch.locs[r : r + 1]
        own = [w[r] for w in self._raw.values()]
        own += [o.cache[slot], *plane_rows(o.plane, slot)]
        own += [o.query[r], o.q[r], o.q_scales[r], o.weights[r]]
        return torch.cat([ref.bits(t).flatten() for t in own])

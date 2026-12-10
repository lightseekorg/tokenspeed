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

"""The MLA prologue riding gfx1250's index-logits launch: the same query and
latent cache bytes as the fused index-K write that otherwise makes it."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna5

if not is_cdna5():
    pytest.skip(
        "AMD CDNA5 is required for gfx1250 Gluon DSA index-logits tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.attention.dsv41.triton import (  # noqa: E402
    index_k_layernorm_scatter_and_pack_query,
)
from tokenspeed_kernel.ops.embedding import FusedMLASetKVBufferArg  # noqa: E402
from tokenspeed_kernel.ops.embedding.triton import (  # noqa: E402
    mla_rope_set_kv_buffer_args,
)
from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa import (  # noqa: E402
    owned_rows_logits,
)

_PAGE = 64
_HEADS = 12
_SLOTS = 1 << 12


def _plane(pages: int) -> torch.Tensor:
    cache = torch.randint(0, 256, (pages * _PAGE, 68), device="cuda", dtype=torch.uint8)
    words = cache.view(-1, _PAGE * 68)
    words[:, _PAGE * 64 :] = torch.randint(
        119, 131, (words.shape[0], _PAGE * 4), device="cuda", dtype=torch.uint8
    )
    return cache


def _scorer(requests: int, group: int, owned: bool, keys: int):
    """An index-logits launch of ``requests`` x ``group`` rows: owned pages
    (balanced ring) or a block table (strided at one request, else balanced)."""
    rows = requests * group
    per = -(-(keys + group) // _PAGE)
    plane = _plane(requests * per + 1)
    q = torch.randint(0, 256, (rows, 32, 64), device="cuda", dtype=torch.uint8)
    q_scales = (
        torch.randint(119, 131, (rows, 32, 4), device="cuda", dtype=torch.uint8)
        .view(torch.int32)
        .view(rows, 32)
    )
    weights = torch.randn(rows, 32, device="cuda") * 0.25
    order = torch.randperm(requests * per, device="cuda").to(torch.int32) + 1
    kw = dict(page_size=_PAGE, softmax_scale=0.1)
    if owned:
        pages = torch.zeros(rows, per + 3, device="cuda", dtype=torch.int32)
        for r in range(requests):
            pages[r * group : (r + 1) * group, :per] = order[r * per : (r + 1) * per]
        lengths = (
            keys + torch.arange(rows, device="cuda", dtype=torch.int32) % group
        ).to(torch.int32)
        args = (q, q_scales, weights, plane, pages, lengths)
        kw.update(query_group_size=group)
        launch = owned_rows_logits.launch_gluon_dsa_owned_rows_logits_gfx1250
        visible = lengths.long()
    else:
        table = torch.zeros(requests, per + 3, device="cuda", dtype=torch.int32)
        for r in range(requests):
            table[r, :per] = order[r * per : (r + 1) * per]
        seq = (keys + 5 * torch.arange(requests, device="cuda", dtype=torch.int32)).to(
            torch.int32
        )
        args = (q, q_scales, weights, plane, table, seq)
        kw.update(q_len_per_req=group)
        launch = owned_rows_logits.launch_gluon_dsa_decode_rows_logits_gfx1250
        visible = (
            seq.long()[:, None] - (group - 1) + torch.arange(group, device="cuda")[None]
        ).reshape(-1)
    return lambda **extra: launch(*args, **kw, **extra), visible


# The MLA prologue's tensors as glm5's _index_launch_prologue lays them out: q
# [T, 12 x 192] split into q_nope / q_pe views, latent rows [T, 576] split into
# k_nope / k_rope, the FP8 cache at random slots, the BF16 query [T, 12, 576]
# (absorbed query first, q_pe in the last 64 columns). Latent rows carry NaN,
# +-inf and values past FP8's 448 for the sanitize.
@pytest.mark.parametrize(
    ("requests", "group", "owned", "absorb", "sanitize", "masked"),
    [
        (1, 8, False, True, True, False),
        (1, 8, False, False, False, False),
        (2, 8, False, True, True, False),
        (8, 8, True, True, True, True),
        (8, 8, True, False, True, True),
    ],
)
def test_prologue_riding_the_logits_launch_matches_the_fused_index_k_write(
    requests, group, owned, absorb, sanitize, masked
):
    torch.manual_seed(requests * 16 + group + 2 * owned + absorb)
    rows = requests * group
    score, visible = _scorer(requests, group, owned, keys=3000)
    q = torch.randn(rows, _HEADS * 192, device="cuda", dtype=torch.bfloat16)
    q_nope, q_pe = q.view(-1, _HEADS, 192).split([128, 64], dim=-1)
    latent_rows = torch.randn(rows, 576, device="cuda", dtype=torch.bfloat16) * 64
    latent_rows[0, 3] = float("nan")
    latent_rows[rows - 1, 520] = -float("inf")
    latent_rows[rows // 2, 11] = 1000.0
    latent = latent_rows.unsqueeze(1)
    loc = torch.randperm(_SLOTS, device="cuda")[:rows].to(torch.int64)
    write_mask = (torch.arange(rows, device="cuda") % 3 != 1) if masked else None
    w_kc = (
        torch.randn(_HEADS, 512, 128, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        * 0.05
    )

    def prologue():
        kv = torch.zeros(_SLOTS, 576, device="cuda", dtype=torch.float8_e4m3fn)
        query = torch.full(
            (rows, _HEADS, 576), float("nan"), device="cuda", dtype=torch.bfloat16
        )
        write = mla_rope_set_kv_buffer_args(
            positions=loc,
            q_rope=q_pe,
            k_rope=latent[..., 512:],
            cos_sin_cache=None,
            is_neox=False,
            fused_mla_set_kv_buffer_arg=FusedMLASetKVBufferArg(
                k_nope=latent[..., :512],
                kv_buffer=kv,
                cache_loc=loc,
                q_nope=None,
                sanitize=sanitize,
                write_mask=write_mask,
            ),
            q_rope_out=query[..., 512:],
        )
        return kv, query, write, (q_nope, w_kc, query[..., :512]) if absorb else None

    kv_ref, query_ref, write_ref, absorb_ref = prologue()
    index_k_layernorm_scatter_and_pack_query(
        torch.zeros(_SLOTS, 68, device="cuda", dtype=torch.uint8),
        torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16),
        torch.ones(128, device="cuda", dtype=torch.bfloat16),
        torch.zeros(128, device="cuda", dtype=torch.bfloat16),
        loc,
        torch.randn(rows, 32, 128, device="cuda", dtype=torch.bfloat16),
        eps=1e-6,
        page_size=_PAGE,
        write_mask=None,
        mla_rope=write_ref,
        mla_absorb=absorb_ref,
    )
    kv, query, write, absorb_new = prologue()
    logits = score(mla_rope=write, mla_absorb=absorb_new)
    plain = score()

    assert torch.equal(query.view(torch.int16), query_ref.view(torch.int16))
    assert torch.equal(kv.view(torch.uint8), kv_ref.view(torch.uint8))
    width = int(visible.max())
    live = torch.arange(width, device="cuda")[None] < visible[:, None]
    assert torch.equal(
        torch.where(live, logits[:, :width], 0.0).view(torch.int32),
        torch.where(live, plain[:, :width], 0.0).view(torch.int32),
    )

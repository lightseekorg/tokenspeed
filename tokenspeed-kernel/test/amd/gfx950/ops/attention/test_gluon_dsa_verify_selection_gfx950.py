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


"""What GLM-5.3's MTP verify and draft decode select on gfx950 across the
serving benchmark's shapes: K + 1 = 4, 6 or 8 query rows a request (one for
the draft steps after the first), 1 to 64 requests, and 16 heads (attention
TP4) or 8 (TP8) over 2048 selected slots of an FP8 latent cache. Every such
batch keeps the decode leaves and their dense cores; none takes a prefill
path or a portable fallback."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("the decode selection pinned here is gfx950's", allow_module_level=True)

from tokenspeed_kernel.ops.attention.dsa import (  # noqa: E402
    _projected_value_traits,
)
from tokenspeed_kernel.ops.attention.mla import (  # noqa: E402
    mla_absorb_prologue_folds,
)
from tokenspeed_kernel.selection import (  # noqa: E402
    NoKernelFoundError,
    select_kernel,
)
from tokenspeed_kernel.signature import (  # noqa: E402
    dense_tensor_format,
    format_signature,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (  # noqa: E402
    attention as gfx950_dsa,
)

_TOPK = 2048
_NOPE = 192
_ROPE = 64
_RANK = 512
_VALUE = 256
_FP8 = torch.float8_e4m3fn
_SIGNATURE = format_signature(q=dense_tensor_format(_FP8))
_REQUESTS = range(1, 65)
# The measured fastest (FP8 output) core, key splits and KV stages of
# the projected decode up to each row count, for 16 heads (attention TP4) and
# 8 (TP8): the 32-key-tile dense core below 8 rows, the 128-key-tile decode
# core from 8 (one program a CU with two KV stages up to 128 rows, then two
# programs a CU).
_PROJECTED_PLANS = (
    (7, ("dense", 32, 1)),
    (16, ("decode_fp8", 16, 2)),
    (32, ("decode_fp8", 8, 2)),
    (64, ("decode_fp8", 4, 2)),
    (128, ("decode_fp8", 2, 2)),
)


def _projected_plan(tokens: int) -> tuple[str, int, int]:
    for max_tokens, plan in _PROJECTED_PLANS:
        if tokens <= max_tokens:
            return plan
    return ("decode_fp8", 2, 1)


def _decode_kernel(q_len: int, slot_order: str) -> str:
    return select_kernel(
        "attention",
        "dsa_decode",
        _SIGNATURE,
        traits={
            "q_len": q_len,
            "qk_nope_head_dim": _NOPE,
            "kv_lora_rank": _RANK,
            "qk_rope_head_dim": _ROPE,
            "page_size": 64,
            "topk": _TOPK,
            "has_kv_cache": True,
            "has_sparse_kv_cache": False,
            "logit_cap": False,
            "return_lse": False,
            "topk_layout": "global_slots",
            "slot_order": slot_order,
        },
    ).name


@pytest.mark.parametrize("heads", (16, 8))
@pytest.mark.parametrize("q_len", (1, 4, 6, 8))
def test_verify_decode_projects_through_a_dense_decode_core(
    q_len: int, heads: int
) -> None:
    # The unprojected decode (past 256 rows) keeps the gfx950 decode leaf.
    for slot_order in ("selection", "sorted"):
        assert _decode_kernel(q_len, slot_order) == "gluon_dsa_decode_gfx950"
    for requests in _REQUESTS:
        tokens = q_len * requests
        traits = _projected_value_traits(
            tokens=tokens,
            heads=heads,
            topk=_TOPK,
            q_dtype=_FP8,
            kv_dtype=_FP8,
            kv_lora_rank=_RANK,
            qk_rope_head_dim=_ROPE,
            value_head_dim=_VALUE,
            q_len_per_req=q_len,
            gated=False,
        )
        # Past 256 rows the plain decode then a library GEMM projects faster.
        if tokens > 256:
            with pytest.raises(NoKernelFoundError):
                select_kernel(
                    "attention", "dsa_decode_projected_value", _SIGNATURE, traits=traits
                )
            continue
        kernel = select_kernel(
            "attention", "dsa_decode_projected_value", _SIGNATURE, traits=traits
        )
        assert kernel.name == "gluon_dsa_decode_projected_value_gfx950"
        plan = gfx950_dsa._projected_value_plan(
            tokens=tokens,
            heads=heads,
            topk=_TOPK,
            q_dtype=_FP8,
            kv_dtype=_FP8,
            qk_rope_head_dim=_ROPE,
            value_head_dim=_VALUE,
            kv_lora_rank=_RANK,
        )
        assert tuple(plan) == _projected_plan(tokens), (tokens, heads)


@pytest.mark.parametrize("heads", (16, 8))
@pytest.mark.parametrize("q_len", (1, 4, 6, 8))
def test_verify_prologue_absorbs_in_the_latent_write(q_len: int, heads: int) -> None:
    # GLM-5.3's q_b rows (NoPE then RoPE part a head) and its w_kc.
    w_kc = torch.empty((heads, _NOPE, _RANK), dtype=torch.bfloat16, device="meta")
    for requests in _REQUESTS:
        tokens = q_len * requests
        q = torch.empty(
            (tokens, heads, _NOPE + _ROPE), dtype=torch.bfloat16, device="meta"
        )
        # GLM-5.3 is NoPE.
        assert mla_absorb_prologue_folds(
            q[..., :_NOPE], w_kc, rotary=False, solution=None, override=None
        ), (tokens, heads)

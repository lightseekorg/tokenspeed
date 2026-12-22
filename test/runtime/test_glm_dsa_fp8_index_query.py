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

"""A GLM-DSA decode round's FP8 index query, quantized in the index-K write.

With ``index_query_fp8`` a decode round (``forward_dsa_core`` with no prefill
rows and no KV placement) writes its index keys and quantizes its rotated
index query in one launch. The decode top-k receives the
E4M3 query and per-head scales the pool's
``set_index_k_buffer_rotate_and_quantize_query`` returns, over the same plane
bytes the rotating write leaves. Without it, and under the bitwise envelope,
the round hands the top-k the rotated BF16 query. A bf16 plane, which the
rotating write does not take, keeps the indexer's own LayerNorm and RoPE.
"""

from __future__ import annotations

from test.ci_system.ci_register import register_cuda_ci
from test.runtime.dsa_index_k_test_utils import empty_index_k_plane, index_k_pool
from types import SimpleNamespace

import pytest
import torch

from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.layernorm import LayerNorm
from tokenspeed.runtime.layers.rotary_embedding import get_rope
from tokenspeed.runtime.models.glm5 import (
    GlmDsaIndexerOutput,
    GlmDsaSparseAttentionMixin,
)
from tokenspeed.runtime.utils.cuda_stream import StreamFork
from tokenspeed.runtime.utils.env import global_server_args_dict

register_cuda_ci(est_time=5, suite="runtime-1gpu")

if not torch.cuda.is_available():
    pytest.skip("requires a GPU", allow_module_level=True)

HEAD_DIM = 128
HEADS = 32
PAGE = 64
REQUESTS = 2
Q_LEN = 4
ROWS = REQUESTS * Q_LEN


class _AfterTopK(Exception):
    """Raised by ``q_b_proj``, the first step past the decode top-k."""


def _decode_round(
    index_query_fp8: bool, index_k_format: str = "fp8_scaled"
) -> tuple[GlmDsaIndexerOutput, torch.Tensor]:
    """One decode round of ``forward_dsa_core`` up to its decode top-k.

    Returns the indexer output the top-k received and the index-K plane.
    """
    generator = torch.Generator(device="cuda").manual_seed(11)
    norm = LayerNorm(HEAD_DIM, eps=1e-6).cuda()
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5, generator=generator)
        norm.bias.normal_(0.0, 0.1, generator=generator)
    rope = get_rope(
        64, rotary_dim=64, max_position=8192, base=8_000_000, is_neox_style=False
    ).cuda()
    keys = torch.randn(ROWS, HEAD_DIM, device="cuda", generator=generator)
    query = torch.randn(ROWS, HEADS, HEAD_DIM, device="cuda", generator=generator)
    weights = torch.randn(ROWS, HEADS, device="cuda", generator=generator)
    positions = torch.arange(500, 500 + ROWS, device="cuda")
    loc = torch.randperm(4 * PAGE, device="cuda", generator=generator)[:ROWS]

    class Indexer:
        weights_softmax_scale = 0.125

        def forward_unrotated(self, hidden_states, q_norm, positions, q_lora_fp8=None):
            return GlmDsaIndexerOutput(
                query=query.bfloat16(),
                key=keys.bfloat16(),
                weights=weights.bfloat16(),
                key_norm=norm,
                key_rope=rope.as_rotary(positions),
            )

        def __call__(self, hidden_states, q_norm, positions, q_lora_fp8=None):
            # The keys and query as GlmDsaIndexer.forward leaves them: normed
            # and rotated, here stand-ins.
            return GlmDsaIndexerOutput(
                query=query.bfloat16(),
                key=keys.bfloat16(),
                weights=weights.bfloat16(),
            )

    received = []

    def compute_decode_topk(indexer_output, ctx, *, query_rider, rider_ready):
        received.append(indexer_output)
        return None

    def q_b_proj(q_norm):
        raise _AfterTopK

    core = object.__new__(GlmDsaSparseAttentionMixin)
    core.attn_mqa = SimpleNamespace(layer_id=0)
    core.skip_indexer_topk = False
    core.is_nextn = False
    core.index_k_write_rotates = True
    core.index_query_fp8 = index_query_fp8
    core.indexer = Indexer()
    core.decode_topk_fork = StreamFork(None)
    core._compute_decode_topk_indices = compute_decode_topk
    core.q_b_proj = q_b_proj
    plane = empty_index_k_plane(
        index_k_format, head_dim=HEAD_DIM, slots=4 * PAGE, device="cuda"
    )
    pool = index_k_pool(plane, head_dim=HEAD_DIM, page_size=PAGE)
    pool.index_k_format = index_k_format
    backend = SimpleNamespace(
        sparse_topk=SimpleNamespace(prefill=None, decode=None),
        write_locations=lambda layer, mode: loc,
        cache_placement=lambda layer: None,
        forward_decode_metadata=SimpleNamespace(
            num_extends=0,
            seq_lens_k=torch.full((REQUESTS,), 600, device="cuda"),
            page_table=torch.zeros((REQUESTS, 10), device="cuda"),
        ),
        spec_num_tokens=Q_LEN,
    )
    ctx = ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=pool,
        bs=REQUESTS,
        num_extends=0,
        input_num_tokens=ROWS,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, REQUESTS, Q_LEN),
    )
    comm = SimpleNamespace(
        pre_attn_comm=lambda hidden_states, ctx: hidden_states,
        needs_pre_attn_all_gather=lambda: False,
    )
    hidden = torch.zeros(ROWS, 16, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(_AfterTopK):
        core.forward_dsa_core(
            positions,
            hidden,
            torch.zeros(ROWS, 8, device="cuda", dtype=torch.bfloat16),
            torch.zeros(ROWS, 10, device="cuda", dtype=torch.bfloat16),
            ctx,
            comm,
        )
    (output,) = received
    # The same write through the pool, for the expected bytes and queries.
    expected_plane = torch.zeros_like(plane)
    expected_pool = index_k_pool(expected_plane, head_dim=HEAD_DIM, page_size=PAGE)
    expected_pool.index_k_format = index_k_format
    if index_k_format == "bf16":
        plain = Indexer()(None, None, positions)
        expected_pool.set_index_k_buffer(0, loc, plain.key, write_mask=None)
        assert torch.equal(plane, expected_plane)
        return output, plain.query
    unrotated = Indexer().forward_unrotated(None, None, positions)
    expected = (
        expected_pool.set_index_k_buffer_rotate_and_quantize_query(
            0,
            loc,
            unrotated.key,
            write_mask=None,
            key_norm=norm,
            rotary=unrotated.key_rope,
            query=unrotated.query,
        )
        if index_query_fp8 and global_server_args_dict["numerics"] != "rl-bitwise"
        else expected_pool.set_index_k_buffer_and_rotate_query(
            0,
            loc,
            unrotated.key,
            write_mask=None,
            key_norm=norm,
            rotary=unrotated.key_rope,
            query=unrotated.query,
        )
    )
    assert torch.equal(plane, expected_plane)
    return output, expected


def test_decode_round_quantizes_the_index_query_in_the_write() -> None:
    output, (codes, scales) = _decode_round(index_query_fp8=True)

    assert output.key_norm is None and output.key_rope is None
    inputs = output.decode_topk_inputs
    assert inputs.weights is output.weights
    assert inputs.softmax_scale == 0.125
    assert inputs.q.dtype == torch.float8_e4m3fn
    assert inputs.q_scales.dtype == torch.float32
    assert torch.equal(inputs.q.view(torch.uint8), codes.view(torch.uint8))
    assert torch.equal(inputs.q_scales, scales)


@pytest.mark.parametrize("numerics", ["auto", "rl-bitwise"])
def test_decode_round_hands_the_rotated_bf16_query_otherwise(
    monkeypatch, numerics
) -> None:
    monkeypatch.setitem(global_server_args_dict, "numerics", numerics)
    output, rotated = _decode_round(index_query_fp8=numerics == "rl-bitwise")

    assert output.decode_topk_inputs is None
    assert output.query.dtype == torch.bfloat16
    assert torch.equal(output.query, rotated)


def test_bf16_plane_keeps_the_indexers_own_layernorm_and_rope() -> None:
    output, query = _decode_round(index_query_fp8=False, index_k_format="bf16")

    assert output.decode_topk_inputs is None
    assert torch.equal(output.query, query)

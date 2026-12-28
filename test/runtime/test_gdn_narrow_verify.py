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

"""A batch's narrower tree verify through GdnAttnBackend
(``packed_tree_verify_supported``)."""

from __future__ import annotations

import os
import sys

import pytest
import torch

# CI Registration (parsed via AST, runtime no-op)
_TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TEST_DIR)
sys.path.insert(0, os.path.dirname(_TEST_DIR))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from test.runtime.test_gdn_state_paging import _ContractPool
from test.runtime.test_qwen35_gdn_replay import (
    BATCH,
    DEVICE,
    HEAD_K_DIM,
    HEAD_V_DIM,
    KEY_DIM,
    VALUE_DIM,
    _config,
    _initial_pools,
    _inputs,
    _tree_verify_inputs,
)

from tokenspeed_kernel.ops.attention.gdn import (
    gdn_replay_commit_supported,
    gdn_tree_verify_needs_node_states,
)
from tokenspeed_kernel.ops.sampling.eagle_harness import (
    eagle_harness_device_chain_available,
)

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.state.gdn import GdnAttnBackend


def _verify_requests(backend, pool, inputs, width, nodes):
    """Verify each of ``BATCH`` requests' leading ``width`` window nodes,
    gathered request-major from ``inputs``' ``nodes``-node windows as
    EAGLE-Harness's narrow verify gathers them."""
    bs = BATCH
    backend.refresh_decode_metadata(
        bs,
        bs,
        torch.arange(bs, dtype=torch.int32, device=DEVICE),
        torch.tensor([4 + nodes, 9 + nodes], dtype=torch.int32, device=DEVICE),
        forward_mode=ForwardMode.DECODE,
        block_tables={
            "linear_attention": torch.tensor(
                [[1, 5], [2, 6]], dtype=torch.int32, device=DEVICE
            )
        },
    )

    def leading(t):
        return t.view(bs, nodes, *t.shape[1:])[:, :width].reshape(-1, *t.shape[1:])

    if width != nodes:
        tree = backend.tree_verify
        for buf in (tree.mask, tree.parent.view(-1)):
            buf[: bs * width] = (
                buf[: bs * nodes].clone().view(bs, nodes)[:, :width].flatten()
            )
        backend.set_verify_query_width(width)
    return backend.forward_decode(
        None,
        None,
        None,
        layer=None,
        out_cache_loc=None,
        token_to_kv_pool=pool,
        bs=bs,
        mixed_qkv=leading(inputs["mixed_qkv"]).clone(),
        conv_weights=inputs["conv_weights"],
        bias=None,
        activation="silu",
        key_dim=KEY_DIM,
        value_dim=VALUE_DIM,
        attention_tp_size=1,
        head_k_dim=HEAD_K_DIM,
        head_v_dim=HEAD_V_DIM,
        a=leading(inputs["a"]),
        b=leading(inputs["b"]),
        A_log=inputs["A_log"],
        dt_bias=inputs["dt_bias"],
        layer_id=0,
        seq_len=bs * width,
    )


@pytest.mark.parametrize(
    ("nodes", "rows"), [(32, 1), (32, 8), (32, 16), (16, 1), (16, 8)]
)
@pytest.mark.parametrize("replay", [False, True])
def test_a_narrower_tree_verify_of_a_batch_matches_the_padded_windows(
    replay, nodes, rows
):
    """Two requests verifying the first ``rows`` nodes of their trees,
    request-major, output those rows of the full verify and commit the same
    accepted paths; their roots alone (an EAGLE-Harness W=0 round) run the
    plain decode step."""
    if replay and not gdn_replay_commit_supported(
        torch.bfloat16, num_householder=1, decay_lower_bound=None
    ):
        pytest.skip("GDN ReplaySSM kernel unavailable on this platform")
    if (
        replay
        and not gdn_tree_verify_needs_node_states(
            nodes, state_dtype=torch.float32, q_dtype=torch.bfloat16
        )
        and eagle_harness_device_chain_available()
    ):
        pytest.skip("device-side graph launch verifies the full window only")
    # Request 0: a binary tree, accept 0 -> 1 -> 3 -> 7; request 1: a chain,
    # accept 0 -> 1 -> 2 (each its nodes below ``rows``).
    tree = _tree_verify_inputs(
        [[-1] + [(i - 1) // 2 for i in range(1, nodes)], list(range(-1, nodes - 1))]
    )
    conv, recurrent = _initial_pools(state_dtype=torch.float32)
    inputs = _inputs(seed=7, draft_tokens=nodes)
    outputs, states = [], []
    for width in (nodes, rows):
        pool = _ContractPool({0: ("linear_attention", conv.clone(), recurrent.clone())})
        backend = GdnAttnBackend(
            *_config(replay=replay, draft_tree=replay, draft_tokens=nodes),
            writes_state_checkpoints_in_forward=False,
            defer_recurrent_state=False,
        )
        backend.set_kv_pool(pool)
        backend.init_cuda_graph_state(BATCH)
        assert backend.packed_tree_verify_supported()
        backend.bind_tree_verify(tree)
        backend.preallocate_verify_workspace(BATCH, nodes)
        assert backend._decodes_root_verify(BATCH, width) is (width == 1)
        out = _verify_requests(backend, pool, inputs, width, nodes)
        outputs.append(out.reshape(BATCH, width, -1)[:, :rows])
        accepts = [[n for n in a if n < rows] for a in ((0, 1, 3, 7), (0, 1, 2))]
        path = torch.full((BATCH, nodes), -1, dtype=torch.int32, device=DEVICE)
        for i, accept in enumerate(accepts):
            path[i, : len(accept)] = torch.tensor(accept, dtype=torch.int32)
        backend.commit_verified_state(
            torch.tensor([len(a) for a in accepts], dtype=torch.int32, device=DEVICE),
            accepted_path=path,
        )
        torch.cuda.synchronize()
        states.append(
            tuple(
                pool.get_component(0, c)[[5, 6]]
                for c in ("conv_state", "recurrent_state")
            )
        )
    # A ReplaySSM verify with node states and a chunked one round differently.
    tol = dict(atol=1e-4, rtol=2**-7) if replay else dict(atol=0.0, rtol=0.0)
    torch.testing.assert_close(outputs[1], outputs[0], **tol)
    torch.testing.assert_close(states[1][0], states[0][0], atol=0.0, rtol=0.0)
    torch.testing.assert_close(states[1][1], states[0][1], atol=1e-6, rtol=1e-5)
    assert not torch.equal(states[0][1], recurrent[[5, 6]])


@pytest.mark.parametrize("replay", [False, True])
def test_one_backend_verifies_its_widths_in_turn(replay):
    """One backend verifying 32 -> 8 -> 1 -> 16 -> 32 leading nodes of its
    requests' trees (the drafter's widths: 8, 16, ... below the window, the
    window, and the root alone), round after round (each round's trees laid
    out afresh, as the drafter does), outputs and commits each round as a
    fresh full-window verify of the same requests and accepted paths does: no
    width leaves the next one stale state (payload width, gathered rows, node
    states)."""
    nodes, widths = 32, (32, 8, 1, 16, 32)
    if replay and not gdn_replay_commit_supported(
        torch.bfloat16, num_householder=1, decay_lower_bound=None
    ):
        pytest.skip("GDN ReplaySSM kernel unavailable on this platform")
    if (
        replay
        and not gdn_tree_verify_needs_node_states(
            nodes, state_dtype=torch.float32, q_dtype=torch.bfloat16
        )
        and eagle_harness_device_chain_available()
    ):
        pytest.skip("device-side graph launch verifies the full window only")
    tree = _tree_verify_inputs(
        [[-1] + [(i - 1) // 2 for i in range(1, nodes)], list(range(-1, nodes - 1))]
    )
    mask, parent = tree.mask.clone(), tree.parent.clone()
    conv, recurrent = _initial_pools(state_dtype=torch.float32)
    # The model's weights stay (ReplaySSM copies A_log and dt_bias once per
    # layer); each round draws new activations.
    weights = {
        k: v
        for k, v in _inputs(seed=7, draft_tokens=nodes).items()
        if k in ("conv_weights", "A_log", "dt_bias")
    }

    def new_backend():
        pool = _ContractPool({0: ("linear_attention", conv.clone(), recurrent.clone())})
        backend = GdnAttnBackend(
            *_config(replay=replay, draft_tree=replay, draft_tokens=nodes),
            writes_state_checkpoints_in_forward=False,
            defer_recurrent_state=False,
        )
        backend.set_kv_pool(pool)
        backend.init_cuda_graph_state(BATCH)
        backend.bind_tree_verify(tree)
        backend.preallocate_verify_workspace(BATCH, nodes)
        return backend, pool

    def verify(backend, pool, width, seed, accept_below):
        tree.mask.copy_(mask)
        tree.parent.copy_(parent)
        inputs = {**_inputs(seed=seed, draft_tokens=nodes), **weights}
        out = _verify_requests(backend, pool, inputs, width, nodes)
        accepts = [
            [n for n in a if n < accept_below] for a in ((0, 1, 3, 7), (0, 1, 2))
        ]
        path = torch.full((BATCH, nodes), -1, dtype=torch.int32, device=DEVICE)
        for i, accept in enumerate(accepts):
            path[i, : len(accept)] = torch.tensor(accept, dtype=torch.int32)
        backend.commit_verified_state(
            torch.tensor([len(a) for a in accepts], dtype=torch.int32, device=DEVICE),
            accepted_path=path,
        )
        torch.cuda.synchronize()
        states = tuple(
            pool.get_component(0, c)[[5, 6]].clone()
            for c in ("conv_state", "recurrent_state")
        )
        return out.reshape(BATCH, width, -1), states

    backend, pool = new_backend()
    tol = dict(atol=1e-4, rtol=2**-7) if replay else dict(atol=0.0, rtol=0.0)
    for round_, width in enumerate(widths):
        out, states = verify(backend, pool, width, 7 + round_, accept_below=width)
        ref_out, ref_states = verify(
            *new_backend(), nodes, 7 + round_, accept_below=width
        )
        torch.testing.assert_close(out, ref_out[:, :width], **tol)
        torch.testing.assert_close(states[0], ref_states[0], atol=0.0, rtol=0.0)
        torch.testing.assert_close(states[1], ref_states[1], atol=1e-6, rtol=1e-5)

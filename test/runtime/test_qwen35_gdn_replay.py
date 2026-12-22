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

"""Qwen3.5 GDN ReplaySSM integration through MambaAttnBackend."""

from __future__ import annotations

import os
import sys

import pytest
import torch

# CI Registration (parsed via AST, runtime no-op)
# ``test/`` (for ``ci_system``) and the repo root (for ``test.runtime.*``
# absolute imports) both need to be importable when run_ci_suite executes
# this file as a standalone script.
_TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TEST_DIR)
sys.path.insert(0, os.path.dirname(_TEST_DIR))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="runtime-1gpu")

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from test.runtime.test_gdn_state_paging import (
    _ContractPool,
    _mamba_config_pair,
)

from tokenspeed_kernel.ops.attention.gdn import (
    GDN_CHAIN_VERIFY_MAX_TOKENS,
    GDN_TREE_VERIFY_CHUNKED_MAX_NODES,
    gdn_replay_commit_supported,
    gdn_tree_verify_chunked_min_nodes,
    gdn_tree_verify_needs_node_states,
)
from tokenspeed_kernel.ops.sampling.eagle_harness import (
    eagle_harness_device_chain_available,
)

from tokenspeed.runtime.execution.drafter.eagle_harness.verify_graphs import (
    BATCH_MIN_VERIFY_WIDTH,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.state.mamba import (
    MambaAttnBackend,
)
from tokenspeed.runtime.layers.attention.configs.linear_attn import (
    packed_tree_verify,
    tree_node_state_nodes,
)
from tokenspeed.runtime.utils.server_args import ServerArgs

BATCH = 2
DRAFT_TOKENS = 3
NUM_K_HEADS = 2
NUM_V_HEADS = 4
HEAD_K_DIM = 32
HEAD_V_DIM = 24
CONV_WIDTH = 4
KEY_DIM = NUM_K_HEADS * HEAD_K_DIM
VALUE_DIM = NUM_V_HEADS * HEAD_V_DIM
CONV_DIM = 2 * KEY_DIM + VALUE_DIM
DEVICE = "cuda"


def _config(
    *,
    replay: bool,
    draft_tree: bool = False,
    draft_tokens=DRAFT_TOKENS,
    packed_tree_verify=None,
):
    """(AttnConfig, primary spec) with replay_ssm on the linear component."""
    return _mamba_config_pair(
        torch,
        heads=NUM_K_HEADS,
        head_dim=HEAD_K_DIM,
        spec_tokens=draft_tokens,
        device=DEVICE,
        replay_ssm=replay,
        draft_tree=draft_tree,
        packed_tree_verify=packed_tree_verify,
    )


def _make_backend(
    conv_state,
    recurrent_state,
    *,
    replay: bool,
    draft_tree=False,
    draft_tokens=DRAFT_TOKENS,
    packed_tree_verify=None,
):
    if replay and not gdn_replay_commit_supported(
        torch.bfloat16, num_householder=1, decay_lower_bound=None
    ):
        pytest.skip("GDN ReplaySSM kernel unavailable on this platform")
    pool = _ContractPool({0: ("linear_attention", conv_state, recurrent_state)})
    backend = MambaAttnBackend(
        *_config(
            replay=replay,
            draft_tree=draft_tree,
            draft_tokens=draft_tokens,
            packed_tree_verify=packed_tree_verify,
        )
    )
    backend.set_kv_pool(pool)
    # The persistent decode buffers exist from construction, as at the
    # wrapper (the verify refresh writes into them).
    backend.init_cuda_graph_state(BATCH)
    return backend, pool


def _inputs(seed=11, draft_tokens=DRAFT_TOKENS):
    torch.manual_seed(seed)
    return dict(
        mixed_qkv=torch.randn(
            BATCH * draft_tokens,
            CONV_DIM,
            device=DEVICE,
            dtype=torch.bfloat16,
        ),
        a=torch.randn(
            BATCH * draft_tokens,
            NUM_V_HEADS,
            device=DEVICE,
            dtype=torch.bfloat16,
        ),
        b=torch.randn(
            BATCH * draft_tokens,
            NUM_V_HEADS,
            device=DEVICE,
            dtype=torch.bfloat16,
        ),
        conv_weights=torch.randn(
            CONV_DIM,
            CONV_WIDTH,
            device=DEVICE,
            dtype=torch.bfloat16,
        )
        * 0.1,
        A_log=torch.randn(NUM_V_HEADS, device=DEVICE, dtype=torch.float32) * 0.1,
        dt_bias=torch.randn(NUM_V_HEADS, device=DEVICE, dtype=torch.float32) * 0.1,
    )


def _forward_verify(backend, pool, inputs, *, layer_id=0):
    return backend.forward_decode(
        None,
        None,
        None,
        layer=None,
        out_cache_loc=None,
        token_to_kv_pool=pool,
        bs=BATCH,
        mixed_qkv=inputs["mixed_qkv"].clone(),
        conv_weights=inputs["conv_weights"],
        bias=None,
        activation="silu",
        key_dim=KEY_DIM,
        value_dim=VALUE_DIM,
        attention_tp_size=1,
        head_k_dim=HEAD_K_DIM,
        head_v_dim=HEAD_V_DIM,
        a=inputs["a"],
        b=inputs["b"],
        A_log=inputs["A_log"],
        dt_bias=inputs["dt_bias"],
        layer_id=layer_id,
        seq_len=inputs["mixed_qkv"].shape[0],
    )


def _prepare_verify(backend, pool, inputs):
    tables = torch.tensor([[1, 5], [2, 6]], dtype=torch.int32, device=DEVICE)
    # Four committed tokens ahead of the verify window.
    seq_len = 4 + inputs["mixed_qkv"].shape[0] // BATCH
    backend.refresh_decode_metadata(
        BATCH,
        BATCH,
        torch.tensor([0, 1], dtype=torch.int32, device=DEVICE),
        torch.tensor([seq_len, seq_len], dtype=torch.int32, device=DEVICE),
        forward_mode=ForwardMode.DECODE,
        block_tables={"linear_attention": tables},
    )
    return _forward_verify(backend, pool, inputs)


def _initial_pools(seed=23, state_dtype=torch.float32):
    torch.manual_seed(seed)
    conv = (
        torch.randn(
            8,
            CONV_DIM,
            CONV_WIDTH - 1,
            device=DEVICE,
            dtype=torch.bfloat16,
        )
        * 0.02
    )
    recurrent = (
        torch.randn(
            8,
            NUM_V_HEADS,
            HEAD_V_DIM,
            HEAD_K_DIM,
            device=DEVICE,
            dtype=state_dtype,
        )
        * 0.02
    )
    return conv, recurrent


def _tree_verify_inputs(parents: list[list[int]]):
    """TreeVerifyInputs of per-request parent lists, with their ancestor-or-self bits."""
    from tokenspeed.runtime.layers.attention.backends.paged.tree_verify import (
        TreeVerifyInputs,
    )

    bits = []
    for tree in parents:
        for node in range(len(tree)):
            bits.append(0)
            while node >= 0:
                bits[-1] |= 1 << node
                node = tree[node]
    return TreeVerifyInputs(
        torch.tensor(bits, dtype=torch.int64, device=DEVICE),
        len(parents[0]),
        parent=torch.tensor(parents, dtype=torch.int32, device=DEVICE),
    )


def test_qwen_verify_caches_kv_without_draft_recurrent_states():
    conv, recurrent = _initial_pools()
    backend, pool = _make_backend(conv, recurrent, replay=True)
    rows = BATCH * (DRAFT_TOKENS + 1)
    expected_conv_workspace = rows * conv[0].nbytes
    payload_row_width = KEY_DIM + VALUE_DIM + 2 * NUM_V_HEADS
    expected_replay_workspace = (
        BATCH * DRAFT_TOKENS * payload_row_width * conv.element_size()
        + 2 * NUM_V_HEADS * torch.float32.itemsize
    )

    assert backend.preallocate_verify_workspace(BATCH, DRAFT_TOKENS) == (
        expected_conv_workspace + expected_replay_workspace
    )
    conv_scratch, recurrent_scratch = backend._verify_scratch[0]
    assert conv_scratch.shape[0] == rows
    assert recurrent_scratch is None

    before = recurrent.clone()
    inputs = _inputs()
    _prepare_verify(backend, pool, inputs)
    torch.cuda.synchronize()

    torch.testing.assert_close(recurrent, before)
    workspace = backend._gdn_replay
    assert workspace is not None
    payload = workspace.payload[0]
    a = payload[:, KEY_DIM + VALUE_DIM : -NUM_V_HEADS]
    b = payload[:, -NUM_V_HEADS:]
    key = payload[:, :KEY_DIM]
    value = payload[:, KEY_DIM : KEY_DIM + VALUE_DIM]
    assert key.shape == (BATCH * DRAFT_TOKENS, KEY_DIM)
    assert value.shape == (BATCH * DRAFT_TOKENS, VALUE_DIM)
    torch.testing.assert_close(a, inputs["a"])
    torch.testing.assert_close(b, inputs["b"])
    assert workspace.initialized_layers == {0}
    torch.testing.assert_close(workspace.parameters[0, 0], inputs["A_log"])
    torch.testing.assert_close(workspace.parameters[0, 1], inputs["dt_bias"])


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_qwen_replay_commit_matches_per_position_scratch_fallback(state_dtype):
    conv, recurrent = _initial_pools(state_dtype=state_dtype)
    replay_backend, replay_pool = _make_backend(
        conv.clone(), recurrent.clone(), replay=True
    )
    scratch_backend, scratch_pool = _make_backend(
        conv.clone(), recurrent.clone(), replay=False
    )
    inputs = _inputs()

    replay_out = _prepare_verify(replay_backend, replay_pool, inputs)
    scratch_out = _prepare_verify(scratch_backend, scratch_pool, inputs)
    accepted = torch.tensor([1, 3], dtype=torch.int32, device=DEVICE)
    replay_backend.commit_verified_state(accepted, accepted_path=None)
    scratch_backend.commit_verified_state(accepted, accepted_path=None)
    torch.cuda.synchronize()

    torch.testing.assert_close(replay_out, scratch_out, atol=0.0, rtol=0.0)
    replay_conv = replay_pool.get_component(0, "conv_state")
    scratch_conv = scratch_pool.get_component(0, "conv_state")
    replay_state = replay_pool.get_component(0, "recurrent_state")
    scratch_state = scratch_pool.get_component(0, "recurrent_state")
    committed_pages = torch.tensor([5, 6], device=DEVICE)
    torch.testing.assert_close(
        replay_conv[committed_pages],
        scratch_conv[committed_pages],
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(
        replay_state[committed_pages],
        scratch_state[committed_pages],
        atol=1e-6,
        rtol=1e-5,
    )
    assert replay_backend._verify_commit_ctx is None


@pytest.mark.parametrize(
    ("parents", "paths"),
    (
        # Request 0 accepts the branch 0 -> 2; request 1 the whole chain 0 -> 1 -> 2.
        ([[-1, 0, 0], [-1, 0, 1]], [[0, 2], [0, 1, 2]]),
        # Verified in the chunked form: the branch 0 -> 2 -> 5 -> 8, and a whole chain.
        (
            [[-1, 0, 0, 1, 1, 2, 2, 3, 5], list(range(-1, 8))],
            [[0, 2, 5, 8], list(range(9))],
        ),
        # A 32-node tree (chunked on gfx950): the branch 0 -> 2 -> 7 -> 22, and a whole chain.
        (
            [[-1] + [(t - 1) // 3 for t in range(1, 32)], list(range(-1, 31))],
            [[0, 2, 7, 22], list(range(32))],
        ),
    ),
)
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_qwen_replay_tree_matches_staged_tree(state_dtype, parents, paths):
    """A ReplaySSM draft tree verifies like the per-node staged tree, never
    writes the pool during verify, and commits the accepted path's state."""
    tree = _tree_verify_inputs(parents)
    conv, recurrent = _initial_pools(state_dtype=state_dtype)
    replay_backend, replay_pool = _make_backend(
        conv.clone(),
        recurrent.clone(),
        replay=True,
        draft_tree=True,
        draft_tokens=tree.num_nodes,
    )
    staged_backend, staged_pool = _make_backend(
        conv.clone(), recurrent.clone(), replay=False, draft_tokens=tree.num_nodes
    )
    for backend in (replay_backend, staged_backend):
        backend.bind_tree_verify(tree)
    inputs = _inputs(draft_tokens=tree.num_nodes)
    before = replay_pool.get_component(0, "recurrent_state").clone()

    replay_out = _prepare_verify(replay_backend, replay_pool, inputs)
    staged_out = _prepare_verify(staged_backend, staged_pool, inputs)
    torch.cuda.synchronize()
    assert (replay_backend._tree_node_states is not None) == bool(
        tree_node_state_nodes(
            tree.num_nodes,
            packed_verify=True,
            state_dtype=state_dtype,
            q_dtype=torch.bfloat16,
        )
    )
    tol = dict(atol=0.0, rtol=0.0)
    if not gdn_tree_verify_needs_node_states(
        tree.num_nodes, state_dtype=state_dtype, q_dtype=torch.bfloat16
    ):
        # The chunked ReplaySSM verify and the step-by-step staged one round differently.
        tol = dict(atol=1e-4, rtol=2**-7)
    torch.testing.assert_close(replay_out, staged_out, **tol)
    torch.testing.assert_close(
        replay_pool.get_component(0, "recurrent_state"), before, atol=0.0, rtol=0.0
    )

    path = torch.full((BATCH, tree.num_nodes), -1, dtype=torch.int32, device=DEVICE)
    for row, nodes in zip(path, paths):
        row[: len(nodes)] = torch.tensor(nodes, dtype=torch.int32)
    accepted = torch.tensor(
        [len(nodes) for nodes in paths], dtype=torch.int32, device=DEVICE
    )
    replay_backend.commit_verified_state(accepted, accepted_path=path)
    staged_backend.commit_verified_state(accepted, accepted_path=path)
    torch.cuda.synchronize()

    committed_pages = torch.tensor([5, 6], device=DEVICE)
    torch.testing.assert_close(
        replay_pool.get_component(0, "conv_state")[committed_pages],
        staged_pool.get_component(0, "conv_state")[committed_pages],
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(
        replay_pool.get_component(0, "recurrent_state")[committed_pages],
        staged_pool.get_component(0, "recurrent_state")[committed_pages],
        # The staged tree rounds a branch's parent state to the pool dtype; replay carries fp32.
        **(
            dict(atol=1e-3, rtol=1.6e-2)
            if state_dtype == torch.bfloat16
            else dict(atol=1e-6, rtol=1e-5)
        ),
    )


@pytest.mark.parametrize("parents", [None, [[-1, 0, 0], [-1, 0, 1]]])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_staged_verify_reading_committed_state_matches_seeded_scratch(
    state_dtype, parents
):
    """A staged verify that reads the committed state in place (no seed copy
    into the scratch) and q/k/v as packed conv-output views (no split copy)
    verifies and commits exactly like the seeded scratch and split inputs."""
    draft_tokens = DRAFT_TOKENS if parents is None else len(parents[0])
    conv, recurrent = _initial_pools(state_dtype=state_dtype)
    results = []
    for in_place in (False, True):
        backend, pool = _make_backend(
            conv.clone(), recurrent.clone(), replay=False, draft_tokens=draft_tokens
        )
        backend._verify_reads_committed_recurrent_state = in_place
        backend._verify_packed_qkv_views = in_place
        if parents is not None:
            backend.bind_tree_verify(_tree_verify_inputs(parents))
        out = _prepare_verify(backend, pool, _inputs(draft_tokens=draft_tokens))
        accepted = torch.tensor([2, 3], dtype=torch.int32, device=DEVICE)
        path = (
            None
            if parents is None
            else torch.tensor([[0, 2, -1], [0, 1, 2]], dtype=torch.int32, device=DEVICE)
        )
        backend.commit_verified_state(accepted, accepted_path=path)
        torch.cuda.synchronize()
        results.append((out, pool.get_component(0, "recurrent_state").clone()))
    (seeded_out, seeded_state), (in_place_out, in_place_state) = results
    torch.testing.assert_close(in_place_out, seeded_out, atol=0.0, rtol=0.0)
    torch.testing.assert_close(in_place_state, seeded_state, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_chain_verify_conv_rows_match_the_split(state_dtype, replay):
    """A chain verify whose conv update writes dense q/k/v rows and the
    ReplaySSM payload, with the gates left as projection views, verifies and
    commits exactly like the split of the convolved projection."""
    conv, recurrent = _initial_pools(state_dtype=state_dtype)
    inputs = _inputs()
    # The model hands over views into one projection row: q | k | v | z | b | a.
    projection = torch.cat(
        (
            inputs["mixed_qkv"],
            torch.zeros_like(inputs["mixed_qkv"][:, :VALUE_DIM]),
            inputs["b"],
            inputs["a"],
        ),
        dim=-1,
    )
    inputs = dict(
        inputs,
        mixed_qkv=projection[:, :CONV_DIM],
        b=projection[:, -2 * NUM_V_HEADS : -NUM_V_HEADS],
        a=projection[:, -NUM_V_HEADS:],
    )
    accepted = torch.tensor([1, 3], dtype=torch.int32, device=DEVICE)
    results = []
    for conv_rows in (False, True):
        backend, pool = _make_backend(conv.clone(), recurrent.clone(), replay=replay)
        backend._verify_conv_writes_rows = conv_rows
        out = _prepare_verify(backend, pool, inputs)
        backend.commit_verified_state(accepted, accepted_path=None)
        torch.cuda.synchronize()
        results.append(
            (
                out,
                pool.get_component(0, "conv_state").clone(),
                pool.get_component(0, "recurrent_state").clone(),
            )
        )
    for split, rows in zip(*results):
        torch.testing.assert_close(rows, split, atol=0.0, rtol=0.0)


def test_gdn_backend_resolves_verify_state_path_from_the_kernel():
    """GdnAttnBackend reads the committed state in place and the packed q/k/v
    views exactly where the selected verify kernel accepts them."""
    from tokenspeed_kernel.ops.attention.gdn import gdn_decode_supports

    from tokenspeed.runtime.layers.attention.backends.state.gdn import (
        GdnAttnBackend,
    )

    conv, recurrent = _initial_pools()
    pool = _ContractPool({0: ("linear_attention", conv, recurrent)})
    backend = GdnAttnBackend(
        *_config(replay=False),
        writes_state_checkpoints_in_forward=False,
        defer_recurrent_state=False,
    )
    backend.set_kv_pool(pool)

    def supports(op, trait):
        traits = {"head_dim": HEAD_K_DIM, "value_head_dim": HEAD_V_DIM}
        if op == "gdn_decode_mtp":
            traits.update(
                verify_tokens=DRAFT_TOKENS,
                output_only=False,
                tree=False,
            )
        return gdn_decode_supports(
            op,
            torch.bfloat16,
            state_dtype=recurrent.dtype,
            traits=traits,
            trait=trait,
            solution=None,
        )

    assert backend._verify_reads_committed_recurrent_state == supports(
        "gdn_decode_mtp", "separate_output_state"
    )
    assert backend._verify_packed_qkv_views == supports("gdn_decode_mtp", "strided_qkv")
    assert backend._decode_packed_qkv_views == supports(
        "gdn_decode_step", "strided_qkv"
    )


@pytest.mark.parametrize("draft_tokens", [3, GDN_CHAIN_VERIFY_MAX_TOKENS])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_qwen_replay_chain_matches_staged_verify(state_dtype, draft_tokens):
    """Unsupported WY geometry retains exact chain outputs and read-only state."""
    conv, recurrent = _initial_pools(state_dtype=state_dtype)
    replay_backend, replay_pool = _make_backend(
        conv.clone(), recurrent.clone(), replay=True, draft_tokens=draft_tokens
    )
    scratch_backend, scratch_pool = _make_backend(
        conv, recurrent, replay=False, draft_tokens=draft_tokens
    )
    inputs = _inputs(draft_tokens=draft_tokens)

    before = replay_pool.get_component(0, "recurrent_state").clone()
    replay_out = _prepare_verify(replay_backend, replay_pool, inputs)
    scratch_out = _prepare_verify(scratch_backend, scratch_pool, inputs)
    assert torch.equal(replay_pool.get_component(0, "recurrent_state"), before)
    torch.testing.assert_close(replay_out, scratch_out, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "size", ["3", "packed", "below", "min", "16", "17", "max", "above"]
)
@pytest.mark.parametrize("packed", [True, False])
def test_qwen_replay_tree_keeps_node_states_for_its_step_by_step_widths(
    state_dtype, size, packed
):
    """A tree verified step by step keeps its nodes' states; a chunked one
    those of its packed width-4 verify where that one runs step by step, only
    where a batch may verify packed (EAGLE-Harness trees; none where
    device-side graph launch verifies the full window only, nor for other
    draft trees, e.g. EAGLE3 with topk > 1)."""
    low = gdn_tree_verify_chunked_min_nodes(state_dtype, torch.bfloat16)
    draft_tokens = {
        "3": 3,
        "packed": BATCH_MIN_VERIFY_WIDTH,
        "below": low - 1,
        "min": low,
        "16": 16,
        "17": 17,
        "max": GDN_TREE_VERIFY_CHUNKED_MAX_NODES,
        "above": GDN_TREE_VERIFY_CHUNKED_MAX_NODES + 1,
    }[size]

    def chunked(nodes):
        return low <= nodes <= GDN_TREE_VERIFY_CHUNKED_MAX_NODES

    node_states = 0 if chunked(draft_tokens) else draft_tokens
    if (
        packed
        and chunked(draft_tokens)
        and draft_tokens > BATCH_MIN_VERIFY_WIDTH
        and not chunked(BATCH_MIN_VERIFY_WIDTH)
        and not eagle_harness_device_chain_available()
    ):
        node_states = BATCH_MIN_VERIFY_WIDTH
    conv, recurrent = _initial_pools(state_dtype=state_dtype)
    backend, _ = _make_backend(
        conv,
        recurrent,
        replay=True,
        draft_tree=True,
        draft_tokens=draft_tokens,
        packed_tree_verify=packed,
    )
    backend.preallocate_verify_workspace(BATCH, draft_tokens)
    if node_states == 0:
        assert backend._tree_node_states is None
        return
    assert backend._tree_node_states.shape[:2] == (BATCH, node_states)


# An EAGLE-Harness tree of 16 nodes; its verify samples with tree rejection.
_HARNESS_TREE = dict(
    model="test/model",
    speculative_algorithm="EAGLE4",
    speculative_eagle_topk=4,
    speculative_num_steps=12,
    speculative_num_draft_tokens=16,
    speculative_exec_mode=0,
    speculative_data_path="/cost/data",
    sampling_backend="triton",
    max_num_seqs=4,
)


@pytest.mark.parametrize(
    ("overrides", "packed"),
    [
        ({}, True),
        ({"enforce_eager": True}, False),
        # Batches past the capture size verify packed eagerly.
        ({"cudagraph_capture_sizes": [1]}, True),
        ({"max_cudagraph_capture_size": 1}, True),
        (
            {
                "speculative_compute_intensity": "chain_intensity",
                "speculative_eagle_topk": 1,
                "speculative_num_steps": 15,
                "max_num_seqs": 64,
            },
            False,
        ),
        (
            {
                "speculative_algorithm": "EAGLE3",
                "speculative_exec_mode": -1,
                "speculative_num_steps": 4,
            },
            False,
        ),
    ],
)
def test_a_tree_verifies_packed_only_with_decode_graphs(overrides, packed):
    """A decode graph's replay and an eager decode past the capture size both
    narrow a batch's verify, so only a server without decode graphs
    (``--enforce-eager``) never packs and keeps no width-4 node states;
    neither do chains or other trees."""
    server_args = ServerArgs(**{**_HARNESS_TREE, **overrides})
    assert packed_tree_verify(server_args) is packed


def _root_verify_decodes(backend):
    """A one-row verify as served with W=0 rounds (the executor's
    ``set_root_verify_decode``): the plain decode step writes the live state
    pages and the commit has nothing left to write."""
    backend.set_root_verify_decode(True)
    assert backend._decodes_root_verify(1)


def _verify_one_request(backend, pool, inputs, rows):
    """Verify the first ``rows`` nodes of request 0's window (four committed
    tokens ahead of a window of the backend's draft tokens)."""
    seq_len = 4 + backend.speculative_num_draft_tokens
    backend.refresh_decode_metadata(
        1,
        1,
        torch.tensor([0], dtype=torch.int32, device=DEVICE),
        torch.tensor([seq_len], dtype=torch.int32, device=DEVICE),
        forward_mode=ForwardMode.DECODE,
        block_tables={
            "linear_attention": torch.tensor([[1, 5]], dtype=torch.int32, device=DEVICE)
        },
    )
    if rows != backend.speculative_num_draft_tokens:
        backend.set_verify_query_width(rows)
    return backend.forward_decode(
        None,
        None,
        None,
        layer=None,
        out_cache_loc=None,
        token_to_kv_pool=pool,
        bs=1,
        mixed_qkv=inputs["mixed_qkv"][:rows].clone(),
        conv_weights=inputs["conv_weights"],
        bias=None,
        activation="silu",
        key_dim=KEY_DIM,
        value_dim=VALUE_DIM,
        attention_tp_size=1,
        head_k_dim=HEAD_K_DIM,
        head_v_dim=HEAD_V_DIM,
        a=inputs["a"][:rows],
        b=inputs["b"][:rows],
        A_log=inputs["A_log"],
        dt_bias=inputs["dt_bias"],
        layer_id=0,
        seq_len=rows,
    )


@pytest.mark.parametrize("rows", [1, 4, 8, 16])
@pytest.mark.parametrize("replay", [False, True])
def test_a_narrower_tree_verify_matches_the_padded_window(replay, rows):
    """One request verifying the first ``rows`` nodes of a 32-node tree (the
    EAGLE-Harness verify width buckets; one row: a W=0 round's root, on the
    plain decode step as served) outputs those rows of the full
    verify and commits the same accepted path: the nodes come in tree order,
    so none of the first ``rows`` reads a later one."""
    nodes = 32
    # A binary tree: node i's parent is (i - 1) // 2; accept 0 -> 1 -> 3 -> 7
    # (its nodes below ``rows``).
    tree = _tree_verify_inputs([[-1] + [(i - 1) // 2 for i in range(1, nodes)]] * 2)
    conv, recurrent = _initial_pools(state_dtype=torch.float32)
    inputs = _inputs(seed=5, draft_tokens=nodes)
    outputs, states = [], []
    for width in (nodes, rows):
        backend, pool = _make_backend(
            conv.clone(),
            recurrent.clone(),
            replay=replay,
            draft_tree=replay,
            draft_tokens=nodes,
        )
        backend.bind_tree_verify(tree)
        backend.preallocate_verify_workspace(BATCH, nodes)
        if width == 1:
            _root_verify_decodes(backend)
        outputs.append(_verify_one_request(backend, pool, inputs, width)[:, :rows])
        # The accepted path never leaves the verified rows.
        accept = [n for n in (0, 1, 3, 7) if n < rows]
        path = torch.full((1, nodes), -1, dtype=torch.int32, device=DEVICE)
        path[0, : len(accept)] = torch.tensor(accept, dtype=torch.int32)
        backend.commit_verified_state(
            torch.tensor([len(accept)], dtype=torch.int32, device=DEVICE),
            accepted_path=path,
        )
        torch.cuda.synchronize()
        states.append(
            tuple(
                pool.get_component(0, c)[5] for c in ("conv_state", "recurrent_state")
            )
        )
    # The 32-node ReplaySSM verify keeps node states, the narrower one is chunked:
    # they round differently.
    tol = dict(atol=1e-4, rtol=2**-7) if replay else dict(atol=0.0, rtol=0.0)
    torch.testing.assert_close(outputs[1], outputs[0], **tol)
    torch.testing.assert_close(states[1][0], states[0][0], atol=0.0, rtol=0.0)
    torch.testing.assert_close(states[1][1], states[0][1], atol=1e-6, rtol=1e-5)


def _verify_requests(backend, pool, inputs, width, nodes):
    """Verify each of ``BATCH`` requests' leading ``width`` window nodes
    (gathered request-major from ``inputs``' ``nodes``-node windows), with
    four and nine committed tokens ahead of their windows."""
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
        backend.tree_verify.pack(bs, width)
        backend.set_verify_query_width(width)
    try:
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
    finally:
        backend.tree_verify.unpack()


@pytest.mark.parametrize(
    ("nodes", "rows"), [(32, 1), (32, 4), (32, 8), (32, 16), (16, 1), (16, 4), (8, 4)]
)
@pytest.mark.parametrize("replay", [False, True])
def test_a_narrower_tree_verify_of_a_batch_matches_the_padded_windows(
    replay, nodes, rows
):
    """Two requests verifying the first ``rows`` nodes of their ``nodes``-node
    trees, request-major (the EAGLE-Harness verify width buckets at bs>1),
    output those rows of the full verify and commit the same accepted
    paths: the scratch rows keep the window's spacing, the ReplaySSM payload
    the narrower one. A chunked tree's width-4 verify runs step by step."""
    if replay and not gdn_tree_verify_needs_node_states(
        nodes, state_dtype=torch.float32, q_dtype=torch.bfloat16
    ):
        if eagle_harness_device_chain_available():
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
        backend, pool = _make_backend(
            conv.clone(),
            recurrent.clone(),
            replay=replay,
            draft_tree=replay,
            draft_tokens=nodes,
        )
        backend.bind_tree_verify(tree)
        backend.preallocate_verify_workspace(BATCH, nodes)
        if width == 1:
            _root_verify_decodes(backend)
        out = _verify_requests(backend, pool, inputs, width, nodes)
        outputs.append(out.reshape(BATCH, width, -1)[:, :rows])
        # The accepted paths never leave the verified rows.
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
    tol = dict(atol=1e-4, rtol=2**-7) if replay else dict(atol=0.0, rtol=0.0)
    torch.testing.assert_close(outputs[1], outputs[0], **tol)
    torch.testing.assert_close(states[1][0], states[0][0], atol=0.0, rtol=0.0)
    torch.testing.assert_close(states[1][1], states[0][1], atol=1e-6, rtol=1e-5)
    # The committed states moved off the initial ones.
    assert not torch.equal(states[0][1], recurrent[[5, 6]])


def test_qwen_replay_payload_and_commit_survive_cuda_graph_replay():
    conv, recurrent = _initial_pools()
    backend, pool = _make_backend(conv, recurrent, replay=True)
    backend.preallocate_verify_workspace(BATCH, DRAFT_TOKENS)
    inputs = _inputs(seed=37)

    # Eager warmup compiles every kernel before stream capture.
    _prepare_verify(backend, pool, inputs)
    torch.cuda.synchronize()

    req_pool_indices = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    seq_lens = torch.tensor([7, 7], dtype=torch.int32, device=DEVICE)
    backend.init_forward_metadata_capture_cuda_graph(
        BATCH,
        req_pool_indices,
        seq_lens,
        ForwardMode.DECODE,
    )
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        _forward_verify(backend, pool, inputs)
    torch.cuda.current_stream().wait_stream(side_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = _forward_verify(backend, pool, inputs)

    workspace = backend._gdn_replay
    assert workspace is not None
    payload = workspace.payload[0]
    payload_ptr = payload.data_ptr()
    captured_key = payload[:, :KEY_DIM].clone()
    tables = torch.tensor([[1, 5], [2, 6]], dtype=torch.int32, device=DEVICE)
    backend.refresh_decode_metadata(
        BATCH,
        BATCH,
        req_pool_indices,
        seq_lens,
        forward_mode=ForwardMode.DECODE,
        for_graph_replay=True,
        block_tables={"linear_attention": tables},
    )
    inputs["mixed_qkv"].normal_(mean=0.5, std=0.2)
    inputs["a"].normal_(mean=-0.5, std=0.2)
    inputs["b"].normal_(mean=0.25, std=0.2)
    recurrent[torch.tensor([5, 6], device=DEVICE)].fill_(float("nan"))
    graph.replay()
    backend.commit_verified_state(
        torch.tensor([1, 3], dtype=torch.int32, device=DEVICE), accepted_path=None
    )
    torch.cuda.synchronize()

    assert payload.data_ptr() == payload_ptr
    assert not torch.equal(payload[:, :KEY_DIM], captured_key)
    assert bool(torch.isfinite(output).all())
    assert bool(torch.isfinite(recurrent[torch.tensor([5, 6], device=DEVICE)]).all())


@pytest.mark.parametrize(
    "parents",
    ([[-1, 0, 0], [-1, 0, 1]], [[-1, 0, 0, 1, 1, 2, 2, 3, 5], list(range(-1, 8))]),
)
def test_qwen_replay_tree_graph_reads_the_tree_written_after_capture(parents):
    """A captured tree verify replays with whatever tree the executor writes into the bound buffers."""
    tree = _tree_verify_inputs(parents)
    n = tree.num_nodes
    conv, recurrent = _initial_pools()
    backend, pool = _make_backend(
        conv.clone(), recurrent.clone(), replay=True, draft_tree=True, draft_tokens=n
    )
    backend.bind_tree_verify(tree)
    backend.preallocate_verify_workspace(BATCH, n)
    inputs = _inputs(seed=41, draft_tokens=n)
    _prepare_verify(backend, pool, inputs)
    torch.cuda.synchronize()

    req_pool_indices = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    seq_lens = torch.tensor([4 + n, 4 + n], dtype=torch.int32, device=DEVICE)
    backend.init_forward_metadata_capture_cuda_graph(
        BATCH, req_pool_indices, seq_lens, ForwardMode.DECODE
    )
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        _forward_verify(backend, pool, inputs)
    torch.cuda.current_stream().wait_stream(side_stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = _forward_verify(backend, pool, inputs)
    backend.refresh_decode_metadata(
        BATCH,
        BATCH,
        req_pool_indices,
        seq_lens,
        forward_mode=ForwardMode.DECODE,
        for_graph_replay=True,
        block_tables={
            "linear_attention": torch.tensor(
                [[1, 5], [2, 6]], dtype=torch.int32, device=DEVICE
            )
        },
    )
    captured_tree = _forward_verify(backend, pool, inputs)

    # The next round's tree: request 0 a chain, request 1 all roots.
    next_tree = _tree_verify_inputs([list(range(-1, n - 1)), [-1] * n])
    tree.mask.copy_(next_tree.mask)
    tree.parent.copy_(next_tree.parent)
    graph.replay()
    torch.cuda.synchronize()
    fresh, fresh_pool = _make_backend(
        conv, recurrent, replay=True, draft_tree=True, draft_tokens=n
    )
    fresh.bind_tree_verify(next_tree)
    expected = _prepare_verify(fresh, fresh_pool, inputs)
    torch.cuda.synchronize()

    assert not torch.equal(expected, captured_tree)
    torch.testing.assert_close(output, expected, atol=0.0, rtol=0.0)


def test_qwen_replay_commits_all_layers_with_one_kernel_call(monkeypatch):
    conv0, recurrent0 = _initial_pools(seed=73)
    conv1, recurrent1 = _initial_pools(seed=79)

    def make_backend(replay, conv_states, recurrent_states):
        pool = _ContractPool(
            {
                layer_id: (
                    "linear_attention",
                    conv_state,
                    recurrent_state,
                )
                for layer_id, (conv_state, recurrent_state) in enumerate(
                    zip(conv_states, recurrent_states)
                )
            },
        )
        if replay and not gdn_replay_commit_supported(
            torch.bfloat16, num_householder=1, decay_lower_bound=None
        ):
            pytest.skip("GDN ReplaySSM kernel unavailable on this platform")
        backend = MambaAttnBackend(*_config(replay=replay))
        backend.set_kv_pool(pool)
        backend.init_cuda_graph_state(BATCH)
        return backend, pool

    replay_backend, replay_pool = make_backend(
        True,
        (conv0.clone(), conv1.clone()),
        (recurrent0.clone(), recurrent1.clone()),
    )
    scratch_backend, scratch_pool = make_backend(
        False,
        (conv0.clone(), conv1.clone()),
        (recurrent0.clone(), recurrent1.clone()),
    )
    inputs = (_inputs(seed=83), _inputs(seed=89))

    _prepare_verify(replay_backend, replay_pool, inputs[0])
    _forward_verify(replay_backend, replay_pool, inputs[1], layer_id=1)
    _prepare_verify(scratch_backend, scratch_pool, inputs[0])
    _forward_verify(scratch_backend, scratch_pool, inputs[1], layer_id=1)

    from tokenspeed.runtime.layers.attention.backends.state import mamba as backend_ops

    original = backend_ops.gdn_replay_commit
    launch_calls = 0

    def counted_commit(*args, **kwargs):
        nonlocal launch_calls
        launch_calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(backend_ops, "gdn_replay_commit", counted_commit)
    accepted = torch.tensor([1, 3], dtype=torch.int32, device=DEVICE)
    replay_backend.commit_verified_state(accepted, accepted_path=None)
    scratch_backend.commit_verified_state(accepted, accepted_path=None)
    torch.cuda.synchronize()

    assert launch_calls == 1
    workspace = replay_backend._gdn_replay
    assert workspace is not None
    packed = workspace.payload
    assert packed.shape[:2] == (2, BATCH * DRAFT_TOKENS)
    assert packed.is_contiguous()

    committed_pages = torch.tensor([5, 6], device=DEVICE)
    for layer_id in (0, 1):
        torch.testing.assert_close(
            replay_pool.get_component(layer_id, "conv_state")[committed_pages],
            scratch_pool.get_component(layer_id, "conv_state")[committed_pages],
            atol=0.0,
            rtol=0.0,
        )
        torch.testing.assert_close(
            replay_pool.get_component(layer_id, "recurrent_state")[committed_pages],
            scratch_pool.get_component(layer_id, "recurrent_state")[committed_pages],
            atol=1e-6,
            rtol=1e-5,
        )


@pytest.mark.parametrize("replay", [False, True])
def test_rebinding_the_pool_retargets_the_verify_copy_tables(replay):
    """The copy tables hold the pool's data_ptrs, so a rebind must rebuild them."""
    backend, _ = _make_backend(*_initial_pools(), replay=replay)
    backend.preallocate_verify_workspace(BATCH, DRAFT_TOKENS)
    stale = backend._verify_copy_tables_get()

    replacement = _ContractPool({0: ("linear_attention", *_initial_pools(seed=29))})
    backend.forward_metadata = object()
    backend._replay_state_tapes = {1: object()}
    backend.set_kv_pool(replacement)
    assert backend._gdn_replay is None
    assert backend._replay_state_tapes == {}
    assert backend.forward_metadata is None
    backend.init_cuda_graph_state(BATCH)
    assert len(backend.query_start_loc_list) == BATCH
    backend.preallocate_verify_workspace(BATCH, DRAFT_TOKENS)
    assert (backend._gdn_replay is not None) == replay
    tables = backend._verify_copy_tables_get()
    conv, ssm = backend._state_components(0)
    assert tables["conv_comp"][0].item() == conv.data_ptr()
    assert tables["ssm_comp"][0].item() == ssm.data_ptr()
    assert tables["conv_comp"][0].item() != stale["conv_comp"][0].item()


def test_rebinding_a_pool_with_other_state_component_shapes_is_rejected():
    backend, original = _make_backend(*_initial_pools(), replay=False)
    conv, _ = _initial_pools(seed=29)
    recurrent = torch.zeros(
        8,
        NUM_V_HEADS * 2,
        HEAD_V_DIM // 2,
        HEAD_K_DIM,
        device=DEVICE,
        dtype=torch.float32,
    )
    with pytest.raises(RuntimeError, match="different state geometry"):
        backend.set_kv_pool(_ContractPool({0: ("linear_attention", conv, recurrent)}))
    assert backend.kv_pool is original


def test_rebinding_rejects_geometry_change_in_a_nonfirst_state_layer():
    """Geometry validation must cover every layer, not only min(layer_id)."""
    conv, recurrent = _initial_pools(seed=37)
    original = _ContractPool(
        {
            0: ("linear_attention", conv.clone(), recurrent.clone()),
            1: ("linear_attention", conv.clone(), recurrent.clone()),
        },
    )
    backend = MambaAttnBackend(*_config(replay=False))
    backend.set_kv_pool(original)

    changed_recurrent = torch.zeros(
        recurrent.shape[0],
        recurrent.shape[1] * 2,
        recurrent.shape[2] // 2,
        recurrent.shape[3],
        device=DEVICE,
        dtype=recurrent.dtype,
    )
    changed = _ContractPool(
        {
            0: ("linear_attention", conv.clone(), recurrent.clone()),
            1: ("linear_attention", conv.clone(), changed_recurrent),
        },
    )

    with pytest.raises(RuntimeError, match="different state geometry"):
        backend.set_kv_pool(changed)

    assert backend.kv_pool is original


def test_rebinding_a_pool_whose_state_layers_moved_is_rejected():
    """Equal shapes on shifted layer ids are a different geometry."""
    conv, recurrent = _initial_pools(seed=41)

    def pool(*layers):
        return _ContractPool(
            {
                layer: ("linear_attention", conv.clone(), recurrent.clone())
                for layer in layers
            },
        )

    original = pool(0, 1)
    backend = MambaAttnBackend(*_config(replay=False))
    backend.set_kv_pool(original)

    with pytest.raises(RuntimeError, match="different state geometry"):
        backend.set_kv_pool(pool(1, 2))

    assert backend.kv_pool is original


def test_rebinding_a_pool_of_different_state_geometry_is_rejected():
    backend, original = _make_backend(*_initial_pools(), replay=False)
    backend.set_cache_pool(original)
    with pytest.raises(RuntimeError, match="different state geometry"):
        backend.set_cache_pool(
            _ContractPool(
                {
                    0: (
                        "linear_attention",
                        *_initial_pools(state_dtype=torch.bfloat16),
                    )
                }
            )
        )

    assert backend.kv_pool is original
    assert backend.cache_pool is original


def test_rebinding_a_state_backend_clears_sparse_metadata():
    backend, _ = _make_backend(*_initial_pools(), replay=False)
    share = backend.sparse_topk
    share.prefill = share.decode = share.qsa_metadata = object()

    backend.set_cache_pool(
        _ContractPool({0: ("linear_attention", *_initial_pools(seed=31))})
    )
    assert share.prefill is None
    assert share.decode is None
    assert share.qsa_metadata is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

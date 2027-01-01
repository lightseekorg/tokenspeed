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
(``packed_tree_verify_supported``), eager and from captured graphs."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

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

from test.runtime.test_gdn_state_paging import _ContractPool, _mamba_config_pair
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

import tokenspeed_kernel.ops.attention.gdn.triton as gdn_triton
from tokenspeed_kernel.ops.attention.gdn import (
    gdn_replay_commit_supported,
    gdn_tree_verify_needs_node_states,
)
from tokenspeed_kernel.ops.sampling.eagle_harness import (
    eagle_harness_device_chain_available,
)

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.base import tree_verify_query_width
from tokenspeed.runtime.layers.attention.backends.state.gdn import GdnAttnBackend


def _refresh(backend, nodes, *, bs=BATCH, for_graph_replay=False):
    """The decode metadata refresh of the first ``bs`` requests' verify:
    ``nodes``-node windows past 4 and 9 committed tokens, state pages 1, 2
    committed and 5, 6 live."""
    backend.refresh_decode_metadata(
        bs,
        bs,
        torch.arange(bs, dtype=torch.int32, device=DEVICE),
        torch.tensor([4 + nodes, 9 + nodes][:bs], dtype=torch.int32, device=DEVICE),
        forward_mode=ForwardMode.DECODE,
        for_graph_replay=for_graph_replay,
        block_tables={
            "linear_attention": torch.tensor(
                [[1, 5], [2, 6]][:bs], dtype=torch.int32, device=DEVICE
            )
        },
    )


def _leading(t, width, nodes, bs=BATCH):
    """The first ``bs`` requests' leading ``width`` rows of ``t``'s ``BATCH``
    ``nodes``-row windows, request-major."""
    return t.view(BATCH, nodes, *t.shape[1:])[:bs, :width].reshape(-1, *t.shape[1:])


def _gather_tree(tree, width, nodes, bs=BATCH):
    """Lead the bound mask words and parents with each request's first
    ``width`` nodes, request-major, as EAGLE-Harness's narrow verify gathers
    them."""
    for buf in (tree.mask, tree.parent.view(-1)):
        buf[: bs * width] = (
            buf[: bs * nodes].clone().view(bs, nodes)[:, :width].flatten()
        )


def _forward(backend, pool, inputs, width, bs=BATCH):
    """Verify ``width`` rows per request; ``inputs``' mixed_qkv, a and b hold
    them request-major."""
    return backend.forward_decode(
        None,
        None,
        None,
        layer=None,
        out_cache_loc=None,
        token_to_kv_pool=pool,
        bs=bs,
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
        layer_id=0,
        seq_len=bs * width,
    )


def _verify_requests(backend, pool, inputs, width, nodes, *, declared=True, bs=BATCH):
    """Verify each of ``bs`` requests' leading ``width`` window nodes,
    gathered request-major from ``inputs``' ``nodes``-node windows as
    EAGLE-Harness's narrow verify gathers them (``declared``: the width,
    which a narrower verify declares after the refresh, or the one given)."""
    _refresh(backend, nodes, bs=bs)
    if width != nodes:
        _gather_tree(backend.tree_verify, width, nodes, bs)
        if declared is not False:
            backend.set_verify_query_width(width if declared is True else declared)
    rows = {k: _leading(inputs[k], width, nodes, bs) for k in ("mixed_qkv", "a", "b")}
    return _forward(backend, pool, {**inputs, **rows}, width, bs)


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


@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("bs", [1, BATCH])
@pytest.mark.parametrize("replay", [False, True])
def test_one_backend_verifies_its_widths_in_turn(replay, bs, graphs):
    """One backend verifying 32 -> 8 -> 1 -> 16 -> 32 leading nodes of its
    requests' trees (the drafter's widths: 8, 16, ... below the window, the
    window, and the root alone), round after round (each round's trees laid
    out afresh, as the drafter does), eagerly or by replaying a verify graph
    captured at each width with the width declared as the forward step
    declares it (``tree_verify_query_width``: one request's narrower rows as
    the window's), outputs and commits each round as a fresh eager
    full-window verify of the same requests and accepted paths does: no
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

    def round_inputs(seed):
        tree.mask.copy_(mask)
        tree.parent.copy_(parent)
        return {**_inputs(seed=seed, draft_tokens=nodes), **weights}

    def commit(backend, pool, accept_below):
        accepts = [
            [n for n in a if n < accept_below] for a in ((0, 1, 3, 7), (0, 1, 2))
        ][:bs]
        path = torch.full((bs, nodes), -1, dtype=torch.int32, device=DEVICE)
        for i, accept in enumerate(accepts):
            path[i, : len(accept)] = torch.tensor(accept, dtype=torch.int32)
        backend.commit_verified_state(
            torch.tensor([len(a) for a in accepts], dtype=torch.int32, device=DEVICE),
            accepted_path=path,
        )
        torch.cuda.synchronize()
        return tuple(
            pool.get_component(0, c)[[5, 6][:bs]].clone()
            for c in ("conv_state", "recurrent_state")
        )

    def verify(backend, pool, width, seed, accept_below):
        inputs = round_inputs(seed)
        out = _verify_requests(backend, pool, inputs, width, nodes, bs=bs)
        return out.reshape(bs, width, -1), commit(backend, pool, accept_below)

    backend, pool = new_backend()
    if graphs:
        # Eager rounds compile every kernel before stream capture.
        for width in set(widths):
            verify(backend, pool, width, 0, accept_below=width)
        # The graphs read these buffers; each replay copies its round's rows in.
        buffers = {
            k: torch.zeros_like(_leading(v, nodes, nodes, bs))
            for k, v in round_inputs(0).items()
            if k in ("mixed_qkv", "a", "b")
        }
        captured = {}
        for width in sorted(set(widths), reverse=True):
            backend.init_forward_metadata_capture_cuda_graph(
                bs,
                torch.arange(bs, dtype=torch.int32, device=DEVICE),
                torch.tensor(
                    [4 + nodes, 9 + nodes][:bs], dtype=torch.int32, device=DEVICE
                ),
                ForwardMode.DECODE,
            )
            rows = {**weights, **{k: b[: bs * width] for k, b in buffers.items()}}
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                _forward(backend, pool, rows, width, bs)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = _forward(backend, pool, rows, width, bs)
            captured[width] = graph, out

    tol = dict(atol=1e-4, rtol=2**-7) if replay else dict(atol=0.0, rtol=0.0)
    for round_, width in enumerate(widths):
        if graphs:
            inputs = round_inputs(7 + round_)
            _refresh(backend, nodes, bs=bs, for_graph_replay=True)
            _gather_tree(tree, width, nodes, bs)
            # A replay runs no backend Python: the forward step declares its
            # width after the refresh.
            backend.set_verify_query_width(tree_verify_query_width(bs, width, nodes))
            for k, buf in buffers.items():
                buf[: bs * width].copy_(_leading(inputs[k], width, nodes, bs))
            graph, out = captured[width]
            graph.replay()
            out, states = out.reshape(bs, width, -1), commit(backend, pool, width)
        else:
            out, states = verify(backend, pool, width, 7 + round_, accept_below=width)
        ref_out, ref_states = verify(
            *new_backend(), nodes, 7 + round_, accept_below=width
        )
        torch.testing.assert_close(out, ref_out[:, :width], **tol)
        torch.testing.assert_close(states[0], ref_states[0], atol=0.0, rtol=0.0)
        torch.testing.assert_close(states[1], ref_states[1], atol=1e-6, rtol=1e-5)


def test_a_narrow_verify_needing_node_states_a_chunked_window_lacks_is_refused():
    """A 16-node ReplaySSM window verifies chunked, so its workspace holds no
    node states; a 4-node verify of it (below the chunked minimum) needs them
    and is refused explicitly instead of reaching the kernel without them."""
    nodes, rows = 16, 4
    if not gdn_replay_commit_supported(
        torch.bfloat16, num_householder=1, decay_lower_bound=None
    ):
        pytest.skip("GDN ReplaySSM kernel unavailable on this platform")
    needs = [
        gdn_tree_verify_needs_node_states(
            n, state_dtype=torch.float32, q_dtype=torch.bfloat16
        )
        for n in (nodes, rows)
    ]
    if needs != [False, True]:
        pytest.skip(f"no chunked {nodes}-node window with a stepped {rows}-node verify")
    if eagle_harness_device_chain_available():
        pytest.skip("device-side graph launch verifies the full window only")
    tree = _tree_verify_inputs(
        [[-1] + [(i - 1) // 2 for i in range(1, nodes)], list(range(-1, nodes - 1))]
    )
    conv, recurrent = _initial_pools(state_dtype=torch.float32)
    pool = _ContractPool({0: ("linear_attention", conv, recurrent)})
    backend = GdnAttnBackend(
        *_config(replay=True, draft_tree=True, draft_tokens=nodes),
        writes_state_checkpoints_in_forward=False,
        defer_recurrent_state=False,
    )
    backend.set_kv_pool(pool)
    backend.init_cuda_graph_state(BATCH)
    backend.bind_tree_verify(tree)
    backend.preallocate_verify_workspace(BATCH, nodes)
    assert backend._tree_node_states is None
    inputs = _inputs(seed=7, draft_tokens=nodes)
    with pytest.raises(ValueError, match="needs per-node states"):
        _verify_requests(backend, pool, inputs, rows, nodes)


@pytest.mark.parametrize(
    ("rows", "declared", "error"),
    [
        (1, False, "declared width None"),
        (8, False, "declared width None"),
        (8, None, "declared width None"),
        (8, 16, "declared width 16"),
        (1, 8, "declared width 8"),
    ],
)
def test_a_verify_of_another_width_than_declared_is_refused(rows, declared, error):
    """An eager narrower or one-row verify with no width declared since its
    refresh, or another width than declared, is refused before it runs: its
    commit would read the payload at the wrong spacing, or commit a root
    verify's state again, rather than fail. (A replay runs no Python: its
    forward step declares the width where it picks the graph's rows.)"""
    nodes = 16
    tree = _tree_verify_inputs(
        [[-1] + [(i - 1) // 2 for i in range(1, nodes)], list(range(-1, nodes - 1))]
    )
    conv, recurrent = _initial_pools(state_dtype=torch.float32)
    pool = _ContractPool({0: ("linear_attention", conv, recurrent.clone())})
    backend = GdnAttnBackend(
        *_config(replay=False, draft_tree=False, draft_tokens=nodes),
        writes_state_checkpoints_in_forward=False,
        defer_recurrent_state=False,
    )
    backend.set_kv_pool(pool)
    backend.init_cuda_graph_state(BATCH)
    backend.bind_tree_verify(tree)
    backend.preallocate_verify_workspace(BATCH, nodes)
    inputs = _inputs(seed=7, draft_tokens=nodes)
    with pytest.raises(RuntimeError, match=error):
        _verify_requests(backend, pool, inputs, rows, nodes, declared=declared)
    assert torch.equal(pool.get_component(0, "recurrent_state"), recurrent)


def _kernel_test_utils():
    """tokenspeed-kernel's test helpers (``assert_no_triton_compile``,
    ``recorded_triton_launches``)."""
    helper = Path(__file__).resolve().parents[2] / "tokenspeed-kernel/test/utils.py"
    spec = importlib.util.spec_from_file_location("kernel_test_utils", helper)
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils


@pytest.mark.parametrize(("nodes", "widths"), [(16, (8, 4, 2)), (32, (16, 8, 2))])
def test_a_bf16_states_narrower_commits_replay_on_the_windows_kernel(nodes, widths):
    """A BF16 state's commits of a batch's narrower verifies launch the replay
    kernel the window's commit launched and compile nothing: the replay picks
    its kernel from the window, not the width. (On NVIDIA, aligned BF16 rows
    of up to 8 tokens have a pipelined replay kernel, which the commit of a
    window past 8 never compiles.) The geometry is one that kernel covers
    (128-wide keys and values); the verify forward is left out, since the
    commit alone picks the kernel."""
    if not gdn_replay_commit_supported(
        torch.bfloat16, num_householder=1, decay_lower_bound=None
    ):
        pytest.skip("GDN ReplaySSM kernel unavailable on this platform")
    utils = _kernel_test_utils()
    # Four heads keep a BF16 payload row 16-byte aligned (2,064 bytes; two
    # heads give 1,032), so the pipelined kernel is open to widths up to 8.
    heads, head_dim = 4, 128
    conv = torch.zeros(8, 3 * heads * head_dim, 3, dtype=torch.bfloat16, device=DEVICE)
    recurrent = torch.zeros(
        8, heads, head_dim, head_dim, dtype=torch.bfloat16, device=DEVICE
    )
    pool = _ContractPool({0: ("linear_attention", conv, recurrent)})
    backend = GdnAttnBackend(
        *_mamba_config_pair(
            torch,
            heads=heads,
            head_dim=head_dim,
            spec_tokens=nodes,
            device=DEVICE,
            replay_ssm=True,
            draft_tree=True,
        ),
        writes_state_checkpoints_in_forward=False,
        defer_recurrent_state=False,
    )
    backend.set_kv_pool(pool)
    backend.init_cuda_graph_state(BATCH)
    backend.bind_tree_verify(_tree_verify_inputs([list(range(-1, nodes - 1))] * BATCH))
    backend.preallocate_verify_workspace(BATCH, nodes)
    # Zero rows stand in for a verify forward's payload.
    backend._gdn_replay.payload.zero_()
    backend._gdn_replay.parameters.zero_()

    def commit(width):
        """Commit each request's chain verified ``width`` rows wide, all
        accepted; the replay kernels it launched."""
        _refresh(backend, nodes)
        if width != nodes:
            backend.set_verify_query_width(width)
        path = torch.full((BATCH, nodes), -1, dtype=torch.int32, device=DEVICE)
        path[:, :width] = torch.arange(width, dtype=torch.int32, device=DEVICE)
        with utils.recorded_triton_launches() as names:
            backend.commit_verified_state(
                torch.full((BATCH,), width, dtype=torch.int32, device=DEVICE),
                accepted_path=path,
            )
        torch.cuda.synchronize()
        return [name for name in names if "replay_commit" in name]

    window_kernels = commit(nodes)
    assert window_kernels
    # Read from the module: another test may reload it, replacing its kernels.
    with utils.assert_no_triton_compile(
        gdn_triton._gdn_replay_commit_kernel, gdn_triton._gdn_replay_commit_ring_kernel
    ):
        for width in widths:
            assert commit(width) == window_kernels, width

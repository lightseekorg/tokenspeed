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

"""GPU release/resume checks for the prefill graph's retained attention state.

The GDN capacity metadata, the QSA indexer's fixed rows and the PLE index are
read by captured graphs at fixed addresses. After a drained ``weights``
release, ordinary Torch allocator segments must hold 0 bytes; a resume must
restore the same addresses and contents, and the metadata must refresh in
place and grow for later shapes, over repeated cycles. Each check runs in a
child process under the memory saver's hooks.
"""

import os
import sys
from dataclasses import fields, is_dataclass, replace
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.memory_saver_gpu import (
    CHECK_NOT_APPLICABLE,
    ordinary_bytes,
    run_in_saver_child,
    segment_pools,
)

import pytest
import torch

register_cuda_ci(
    est_time=120,
    suite="runtime-1gpu",
    exclusive_gpu="compares device free memory around a release",
)

CYCLES = 3


def _saver():
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    global_server_args_dict["enable_memory_saver"] = True
    return TorchMemorySaverAdapter.create(enable=True, device="cuda")


def _tensors(value, found: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
    """The CUDA tensors reachable from tensors, containers and dataclasses."""
    if isinstance(value, torch.Tensor):
        if value.is_cuda and value.numel():
            found[value.untyped_storage().data_ptr()] = value
    elif isinstance(value, dict):
        for item in value.values():
            _tensors(item, found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _tensors(item, found)
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            _tensors(getattr(value, field.name), found)
    return found


def _storage_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """A host copy of the tensor's whole storage, as raw bytes."""
    raw = torch.empty(0, dtype=torch.uint8, device=tensor.device)
    return raw.set_(tensor.untyped_storage()).cpu()


def _release_and_resume(saver, retained: dict[int, torch.Tensor]) -> None:
    """One drained release and resume of the retained tensors.

    Checks that ordinary allocator segments hold nothing while released and
    that every retained tensor keeps its address and bytes afterwards.
    """
    torch.cuda.synchronize()
    before = {
        pointer: (tensor, _storage_bytes(tensor))
        for pointer, tensor in retained.items()
    }
    torch.cuda.empty_cache()
    free_before = torch.cuda.mem_get_info()[0]
    saver.pause()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    assert torch.cuda.mem_get_info()[0] > free_before
    assert ordinary_bytes() == 0, ordinary_bytes()
    saver.resume()
    for pointer, (tensor, expected) in before.items():
        assert tensor.untyped_storage().data_ptr() == pointer
        assert torch.equal(_storage_bytes(tensor), expected)


def _check_ple_prefill_index_survives_release() -> None:
    """PLE: the fixed index keeps its place, refreshes in place and regrows."""
    from test.runtime.test_qwen4_exp_ple_backend import _extend, _make_backend

    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

    saver = _saver()
    with saver.named_region("attention_state"):
        backend = _make_backend(3, False, "cuda")
        backend.init_prefill_graph_state(16, 4)
    # The persistent pool the attention-state region allocates in.
    with saver.named_region("attention_state"):
        probe = torch.empty(1, device="cuda")
    pools = segment_pools([probe.data_ptr()])
    storage = backend._prefill_index_storage
    assert (
        segment_pools([t.data_ptr() for t in _tensors(storage, {}).values()]) == pools
    )

    def prepare(prefixes, lengths, tables, bucket, slots, capture):
        # Capture-time metadata is built in the attention-state region.
        with saver.named_region("attention_state"):
            _extend(backend, prefixes, lengths, tables)
            assert backend.prepare_prefill_metadata(
                bucket, slots, ForwardMode.EXTEND, capture=capture
            )
        index = backend.prefill_index()
        return {
            name: getattr(index, name).tolist() for name in index.__dataclass_fields__
        }

    first = prepare([4, 0], [3, 5], [[1, 2], [5, 6]], 12, 4, True)
    retained = _tensors(storage, {})
    for _ in range(CYCLES):
        _release_and_resume(saver, retained)
        # The shape's index refreshes in place with a new batch ...
        again = prepare([4, 0], [3, 5], [[1, 2], [5, 6]], 12, 4, False)
        assert again == first
        assert backend._prefill_index_storage is storage
    # ... and a later, wider shape inside the storage's capacity works too.
    wide = prepare([0], [14], [[3, 4]], 16, 2, True)
    assert wide["lengths"] == [14, 0]
    assert wide["live_rows"] == [14]
    _release_and_resume(saver, retained)
    assert prepare([0], [14], [[3, 4]], 16, 2, False) == wide
    # A recapture after a resume (a graph rebuild) sizes new storage in the region.
    with saver.named_region("attention_state"):
        backend.init_prefill_graph_state(32, 4)
    grown = backend._prefill_index_storage
    assert grown is not storage and grown.req.shape[0] == 32
    assert segment_pools([t.data_ptr() for t in _tensors(grown, {}).values()]) == pools
    del storage
    retained = _tensors(grown, {})
    backend.forward_metadata = None
    _release_and_resume(saver, retained)


def _check_qsa_prefill_rows_survive_release() -> None:
    """QSA: the bucket's fixed rows keep their place and are rewritten in place."""
    from test.runtime.cache_pool_test_utils import make_qsa_pool_for_layers
    from test.runtime.test_qsa_backend import _qsa_config, _root_with_indexer

    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
    from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (
        QWEN4_EXP_QSA_CACHE_GROUP,
        QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
    )

    saver = _saver()
    bucket, slots = 32, 4
    spec = MHAConfig(
        backend_name="mha",
        num_attention_heads=2,
        num_kv_heads=1,
        head_dim=128,
        attn_tp_size=1,
        cache_layer_types=(),
        sliding_window_tokens=None,
    )
    config = replace(
        _qsa_config(max_bs=slots, is_draft=False, device="cuda"), components=(spec,)
    )
    # The arena places its own regions.
    pool = make_qsa_pool_for_layers(
        device="cuda",
        layer_ids=(1,),
        field_layer_offset=0,
        num_layers=2,
        num_lcm_blocks=8,
        kv_head_dim=128,
        enable_memory_saver=True,
    )
    with saver.named_region("attention_state"):
        root, indexer = _root_with_indexer(config, pool)
        root.init_cuda_graph_state(slots)
        root.init_prefill_graph_state(bucket, slots)
        probe = torch.empty(1, device="cuda")
    if not indexer.admits_prefill_graph(bucket, slots, ForwardMode.EXTEND):
        # The selected QSA kernels do not read their bounds on device.
        sys.exit(CHECK_NOT_APPLICABLE)
    pools = segment_pools([probe.data_ptr()])
    storage = indexer._prefill_row_storage
    assert (
        segment_pools([t.data_ptr() for t in _tensors(storage, {}).values()]) == pools
    )

    def rows(batch, capture):
        """The fixed rows of a live ``(prefix, new tokens)`` batch, as lists."""
        bs = len(batch)
        prefixes = torch.tensor([p for p, _ in batch], dtype=torch.int32)
        lengths = torch.tensor([n for _, n in batch], dtype=torch.int32)
        pages = torch.arange(1, bs + 1, dtype=torch.int32).unsqueeze(1)
        with saver.named_region("attention_state"):
            indexer.init_forward_metadata(
                bs,
                bs,
                torch.arange(bs, device="cuda"),
                (prefixes + lengths).to("cuda"),
                ForwardMode.EXTEND,
                block_tables={
                    gid: pages.to("cuda")
                    for gid in (
                        QWEN4_EXP_QSA_CACHE_GROUP,
                        QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
                    )
                },
                extend_seq_lens=lengths.to("cuda"),
                extend_seq_lens_cpu=lengths,
                extend_prefix_lens=prefixes.to("cuda"),
                extend_prefix_lens_cpu=prefixes,
                extend_replay_lens_cpu=torch.zeros_like(prefixes),
                extend_prompt_lens_cpu=prefixes + lengths,
                extend_with_prefix=bool(prefixes.any()),
                query_shard=None,
            )
            assert indexer.prepare_prefill_metadata(
                bucket, slots, ForwardMode.EXTEND, capture=capture
            )
        current = indexer.prefill_rows()
        return {
            name: getattr(current, name).tolist()
            for name in current.__dataclass_fields__
        }

    batch = [(5, 1), (700, 13), (0, 3)]
    first = rows(batch, True)
    # Padding rows follow the live ones: position -1, request 0.
    assert first["logical_positions"][17:] == [-1] * (bucket - 17)
    retained = _tensors(storage, {})
    for _ in range(CYCLES):
        _release_and_resume(saver, retained)
        assert rows(batch, False) == first
        assert indexer._prefill_row_storage is storage
    # A different live batch refreshes the same rows in place.
    other = rows([(0, 30)], False)
    assert other != first
    assert rows(batch, False) == first
    # Recapture after a resume (a graph rebuild): new storage lands in the region.
    with saver.named_region("attention_state"):
        root.init_prefill_graph_state(bucket, slots)
    grown = indexer._prefill_row_storage
    assert grown is not storage
    assert segment_pools([t.data_ptr() for t in _tensors(grown, {}).values()]) == pools
    del storage, retained
    retained = _tensors(grown, {})
    assert rows(batch, True) == first
    _release_and_resume(saver, retained)
    assert rows(batch, False) == first


def _check_gdn_retained_capacity_survives_release() -> None:
    """GDN: retained capacity metadata and the checkpoint scratch stay put."""
    from test.runtime.execution.test_gdn_prefill_capture import (
        PAGE,
        _backend,
        _source,
    )

    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

    saver = _saver()
    backend = _backend(writes_state_checkpoints_in_forward=False)
    # The attention-state region holds what a captured graph reads.
    with saver.named_region("attention_state"):
        probe = torch.empty(1, device="cuda")
    pools = segment_pools([probe.data_ptr()])
    backend.cache_pool = object()
    if not backend.admits_prefill_graph(2 * PAGE, 4, ForwardMode.EXTEND):
        # The selected GDN scan is not graph-capturable here.
        sys.exit(CHECK_NOT_APPLICABLE)

    def prepare(lengths, bucket, slots, capture):
        # Scheduler metadata is per forward, an ordinary allocation; hold it
        # in the region so that nothing ordinary outlives the check's pause.
        with saver.named_region("attention_state"):
            backend.forward_metadata = _source(lengths, [0] * len(lengths), 0)
        assert backend.prepare_prefill_metadata(
            bucket, slots, ForwardMode.EXTEND, capture=capture
        )
        metadata = backend.forward_metadata
        return metadata, {
            name: getattr(metadata, name).tolist()
            for name in ("query_start_loc", "scan_query_start_loc")
        }

    # Capture is at the full request count; later forwards pad to it.
    small, _ = prepare([50, 40, 30, 20], 2 * PAGE, 4, True)
    first = prepare([100, 60], 2 * PAGE, 4, False)[1]
    retained_metadata = backend._prefill_metadata[(2 * PAGE, 4)]
    assert backend.prefill_metadata_is_capture_ready
    retained = _tensors(retained_metadata, {})
    # The retained shape's own storage is in the persistent pool.
    assert segment_pools([t.data_ptr() for t in retained.values()]) == pools
    for _ in range(CYCLES):
        _release_and_resume(saver, retained)
        again, values = prepare([100, 60], 2 * PAGE, 4, False)
        assert again is retained_metadata and values == first
    # A different batch of the same shape refreshes in place.
    _, other = prepare([7, 9, 11], 2 * PAGE, 4, False)
    assert other != first
    # A wider shape captured after a resume lands in the region too.
    wide, _ = prepare([300, 20, 10, 5], 4 * PAGE, 4, True)
    assert backend._prefill_metadata[(4 * PAGE, 4)] is wide
    grown = _tensors(wide, {})
    assert segment_pools([t.data_ptr() for t in grown.values()]) == pools
    retained.update(grown)
    scratch = backend._checkpoint_states
    if scratch is not None:
        retained.update(_tensors(scratch, {}))
        assert segment_pools([scratch.data_ptr()]) == pools
    backend.forward_metadata = None
    _release_and_resume(saver, retained)
    again, values = prepare([300, 20], 4 * PAGE, 4, False)
    assert again is wide


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize(
    "check",
    [
        "_check_gdn_retained_capacity_survives_release",
        "_check_qsa_prefill_rows_survive_release",
        "_check_ple_prefill_index_survives_release",
    ],
)
def test_prefill_state_survives_release_and_resume(check: str) -> None:
    run_in_saver_child(
        f"test.runtime.execution.test_prefill_state_memory_saver:{check}()"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([os.path.abspath(__file__), "-v"]))

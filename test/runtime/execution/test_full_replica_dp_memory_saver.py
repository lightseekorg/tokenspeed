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

"""GPU release/resume checks for the prefill graphs an attention-DP rank that
holds a full replica captures.

Such a rank does not keep its forwards in step with its peers
(``ModelExecutorConfig.coordinated_dp_size`` is 1), so it captures the prefill
graphs a lone replica captures, at its own share of ``max_num_seqs``. After a
drained release, ordinary Torch allocator segments must hold 0 bytes; after the
resume, the captured graphs must replay the eager forward's rows, over repeated
cycles. One rank is enough: the rank runs no collective with its peers. Each
check runs in a child process under the memory saver's hooks.
"""

import gc
import sys
from pathlib import Path
from test.runtime.memory_saver_gpu import ordinary_bytes, run_in_saver_child

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=120, suite="runtime-1gpu")

CYCLES = 3
# (tokens, requests) of the extends replayed around each release.
ROUNDS = ((15, 1), (32, 2), (17, 1), (16, 2))


def _check_prefill_graphs_survive_release(data_parallel_size: int) -> None:
    """Capture, then release and resume with a replay of every round between."""
    from test.runtime.execution.test_prefill_history_embedding import (
        _config,
        _ModelConfig,
        _NoAttention,
        _Runner,
        _TextModel,
    )

    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.memory_delta import NULL_MEMORY_DELTA_OBSERVER
    from tokenspeed.runtime.execution.prefill_graph import PrefillGraph
    from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena
    from tokenspeed.runtime.layers.attention.kv_cache.mha import MHATokenToKVPool
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
        CacheFieldSpec,
        pack,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
        CacheGroupSpec,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    global_server_args_dict["enable_memory_saver"] = True
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")

    lone = _config()
    config = _config()
    config.enable_memory_saver = True
    # The rank's share of max_num_seqs equals the lone replica's whole.
    config.max_num_seqs = lone.max_num_seqs * data_parallel_size
    config.data_parallel_size = data_parallel_size
    assert not config.requires_forward_coordination
    assert config.coordinated_dp_size == 1

    with saver.region(tag="weights", enable_cpu_backup=True):
        model = _TextModel()
    group = CacheGroupSpec(
        group_id="full_attention",
        attn_kind="full_history",
        rows_per_page=16,
        entry_stride_tokens=1,
        replayable=False,
    )
    fields = tuple(
        CacheFieldSpec(f"layer.0.{part}", part, (16, 1, 8), "float32")
        for part in ("k", "v")
    )
    arena = CacheArena(
        pack([(group, fields)], prefix_granularity=16).bind(4),
        "cuda",
        cache_group_specs=(group,),
        enable_memory_saver=True,
    )
    pool = MHATokenToKVPool(arena, torch.float32, 1, 8, 1, 0)
    with saver.named_region("executor_inputs"):
        buffers = InputBuffers(2, 32, 4)
    with saver.named_region("attention_state"):
        backend = _NoAttention()
    owner = PrefillGraph(
        _Runner(model, _ModelConfig(False)),
        backend,
        pool,
        buffers,
        config,
        memory_saver_adapter=saver,
        num_warmup=1,
    )
    # The lone replica's ladder: the peers add no rank-uniform restriction.
    assert owner.capture_plan
    assert set(owner.capture_plan["prefill"]) >= {(16, None), (32, None)}
    owner.capture(entries=None, observer=NULL_MEMORY_DELTA_OBSERVER)

    @torch.inference_mode()
    def replay_rounds() -> None:
        """Every round replays a captured bucket and matches the eager rows."""
        for round_index, (tokens, requests) in enumerate(ROUNDS):
            ctx = owner.make_dummy_batch(tokens, requests)
            ids = buffers.input_ids_buf[:tokens]
            ids.copy_((torch.arange(tokens) + round_index) % 32)
            expected = model(ctx, ids, buffers.positions_buf[:tokens]).cpu()
            buckets = owner.select_buckets(ctx)
            assert buckets is not None and buckets[0] is not None
            actual = owner.replay(ctx, ids, buckets=buckets).cpu()
            torch.testing.assert_close(actual[:tokens], expected, rtol=0, atol=0)

    replay_rounds()
    weight = model.model.embed_tokens.weight
    pointer = weight.data_ptr()
    reference = weight.cpu()
    for _ in range(CYCLES):
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        saver.pause()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        assert ordinary_bytes() == 0, ordinary_bytes()
        saver.resume()
        assert weight.data_ptr() == pointer
        torch.testing.assert_close(weight.cpu(), reference, rtol=0, atol=0)
        replay_rounds()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("data_parallel_size", [1, 2])
def test_prefill_graphs_of_a_full_replica_dp_rank_survive_release(
    data_parallel_size,
) -> None:
    """The rank's graphs (2) hold what a lone replica's (1) hold: nothing in
    ordinary allocator segments after a release, and a correct replay after
    every resume."""
    run_in_saver_child(
        "test.runtime.execution.test_full_replica_dp_memory_saver:"
        f"_check_prefill_graphs_survive_release({data_parallel_size})"
    )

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

"""GPU release/resume check for the input buffers' padding-tail reset.

The input buffers record their padding tails once (``PaddingTails``): a small
device tensor of buffer addresses that every step's reset launch reads. It is
allocated with the buffers, inside the executor's ``executor_inputs`` region,
so a ``weights`` release leaves no ordinary allocator segment behind and a
resume brings the buffers back at the addresses it recorded.
"""

from test.ci_system.ci_register import register_cuda_ci
from test.runtime.memory_saver_gpu import ordinary_bytes, run_in_saver_child

import pytest
import torch

register_cuda_ci(est_time=30, suite="runtime-1gpu")

MAX_BS, MAX_TOKENS, PAD_POOL, VOCAB_SIZE = 8, 64, 5, 512


def _check_padding_tails_survive_release() -> None:
    """Fill, release and resume, then fill a smaller step: the tails are reset."""
    from tokenspeed_engine.scheduler import (
        AttnKind,
        CacheGroupConfig,
        RequestSpec,
        Scheduler,
        SchedulerConfig,
    )

    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    global_server_args_dict["enable_memory_saver"] = True
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.named_region("runtime_states"):
        runtime = RuntimeStates(
            req_pool_size=8,
            input_vocab_size=VOCAB_SIZE,
            vocab_size=VOCAB_SIZE,
            output_length=1,
            device="cuda",
        )
    # As the executor builds them: the buffers and the record of their tails.
    with saver.named_region("executor_inputs"):
        ib = InputBuffers(
            max_bs=MAX_BS,
            max_num_tokens=MAX_TOKENS,
            state_write_padding_pool_index=PAD_POOL,
            device="cuda",
            reads_state_checkpoints=False,
        )

    config = SchedulerConfig()
    config.max_batch_size = PAD_POOL - 1
    config.max_resident_requests = PAD_POOL - 1
    config.max_scheduled_tokens = 12
    config.prefix_granularity = 4
    config.num_device_pages = 128
    config.num_snapshot_pages = 1
    config.enable_mixed_prefill_decode = False
    config.cache_groups = [
        CacheGroupConfig(
            group_id="full_attention",
            block_granularity=4,
            total_pages=128,
            attn_kind=AttnKind.Full,
        )
    ]
    scheduler = Scheduler(config)
    spec = RequestSpec()
    spec.request_id = "a"
    prompt = list(range(300, 328))
    spec.tokens = prompt
    scheduler.submit_requests([spec])

    tails = (
        (ib.input_ids_buf, "tokens", 1),
        (ib.positions_buf, "tokens", 0),
        (ib.mrope_positions_buf, "tokens", 0),
        (ib.input_lengths_buf, "requests", 0),
        (ib.req_pool_indices_buf, "requests", 0),
        (ib.state_write_req_pool_indices_buf, "requests", PAD_POOL),
        (ib.seq_lens_buf, "requests", 1),
    )

    def fill_next_chunk(start: int, tokens: int) -> None:
        """One extend step of the request; every tail holds its padding value."""
        op = scheduler.next_execution_plan().forward[0]
        assert len(op.request_ids) == 1 and sum(op.input_lengths) == tokens
        runtime.reset_states(
            torch.tensor(op.request_pool_indices, dtype=torch.int64, device="cuda"),
            torch.tensor(op.extend_prefix_lens, dtype=torch.int32, device="cuda"),
        )
        ib.fill_input_buffers(op, runtime, tokens)
        assert ib.input_ids_buf[:tokens].tolist() == prompt[start : start + tokens]
        for buffer, live, value in tails:
            tail = buffer[..., tokens if live == "tokens" else 1 :]
            assert tail.eq(value).all(), (live, value, tail.tolist())

    # The 28-token prompt runs as steps of 12, 12 and 4 tokens: each later
    # step is no larger than the one before the release.
    fill_next_chunk(0, 12)
    for start, tokens in ((12, 12), (24, 4)):
        # What a larger step leaves past this step's live rows.
        for buffer, _, _ in tails:
            buffer.fill_(-99)
        snapshots = [
            (buffer, buffer.data_ptr(), buffer.cpu()) for buffer, _, _ in tails
        ]
        for _ in range(3):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            saver.pause()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            assert ordinary_bytes() == 0, ordinary_bytes()
            saver.resume()
            for buffer, pointer, reference in snapshots:
                assert buffer.data_ptr() == pointer
                torch.testing.assert_close(buffer.cpu(), reference, rtol=0, atol=0)
        fill_next_chunk(start, tokens)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_padding_tails_are_reset_after_release_and_resume() -> None:
    run_in_saver_child(
        "test.runtime.test_input_buffer_memory_saver:"
        "_check_padding_tails_survive_release()"
    )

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

"""The GLM-5.3-Flash draft's whole token table stays in the weights region.

The draft keeps its own replicated copy of the token table (a model
parameter, like every loaded weight). A memory release unmaps only the
memory saver's regions, so the table, the eh_proj shard and the norms must
sit in the weights region, and the front's launches (the gather-and-norm,
the projection) must leave nothing persistent in ordinary Torch allocator
segments (``segment_pool_id == (0, 0)``). ``torch_memory_saver`` has no ROCm
build, so a private memory pool stands in for its ``weights`` region and the
check asserts the placement a release relies on, over repeated eager and
graph runs with the table's address and contents unchanged. The zero rows
that every NextN draft hands its decoder as the first residual are a buffer of
the same region.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu")


def _ordinary_bytes() -> int:
    """Bytes held by ordinary Torch allocator segments on this device."""
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _pools(tensors) -> set[tuple[int, int]]:
    """Allocator pool ids of the segments holding ``tensors``."""
    pointers = [t.data_ptr() for t in tensors]
    pools = set()
    for segment in torch.cuda.memory_snapshot():
        first = segment["address"]
        if any(first <= p < first + segment["total_size"] for p in pointers):
            pools.add(tuple(segment["segment_pool_id"]))
    return pools


@torch.no_grad()
def _check_front_placement() -> None:
    from test.runtime.models.test_glm53_flash_models import _tiny_config

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
    from tokenspeed.runtime.models.glm53_flash_nextn import (
        Glm53FlashForConditionalGenerationNextN,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    mapping = Mapping(rank=0, world_size=1)
    global_server_args_dict.update(
        mapping=mapping, attention_backend="dsa", ep_num_redundant_experts=0
    )
    config = _tiny_config()
    config.text_config.hidden_size = 4096
    weights_pool = torch.cuda.MemPool()
    inputs_pool = torch.cuda.MemPool()
    generator = torch.Generator(device="cuda").manual_seed(0)
    # The weights region: construction and loading.
    with torch.cuda.use_mem_pool(weights_pool):
        with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
            model = Glm53FlashForConditionalGenerationNextN(config, mapping).model
        for param in (
            model.embed_tokens.weight,
            model.enorm.weight,
            model.hnorm.weight,
            model.eh_proj.weight,
        ):
            param.copy_(torch.randn(param.shape, device="cuda", generator=generator))
    weights = (
        model.embed_tokens.weight,
        model.enorm.weight,
        model.hnorm.weight,
        model.eh_proj.weight,
    )
    assert _pools(weights) == {weights_pool.id}
    # Host copies: the check's own bookkeeping holds no device memory.
    retained = [(t.data_ptr(), t.cpu()) for t in weights]

    # Executor inputs live in their own persistent region.
    with torch.cuda.use_mem_pool(inputs_pool):
        vocab = model.embed_tokens.weight.shape[0]
        ids = torch.randint(0, vocab, (4,), device="cuda", generator=generator)
        captured = torch.randn(4, 4096, device="cuda", generator=generator).bfloat16()
        graph = torch.cuda.CUDAGraph()

    expected = model.project_embedding_and_hidden(ids, captured, ctx=None)[0].cpu()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        model.project_embedding_and_hidden(ids, captured, ctx=None)
        with torch.cuda.graph(graph, stream=stream):
            replayed = model.project_embedding_and_hidden(ids, captured, ctx=None)[0]
    torch.cuda.current_stream().wait_stream(stream)

    for _ in range(3):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        # What a release would leave mapped: nothing outside the regions.
        assert _ordinary_bytes() == 0, _ordinary_bytes()
        for tensor, (pointer, value) in zip(weights, retained):
            assert tensor.data_ptr() == pointer and torch.equal(tensor.cpu(), value)
        got = model.project_embedding_and_hidden(ids, captured, ctx=None)[0].cpu()
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        graph.replay()
        torch.testing.assert_close(replayed.cpu(), expected, rtol=0, atol=0)


def _check_zero_residual_placement() -> None:
    """One rank of a TP4 draft, built as the loader builds it."""
    from test.runtime.distributed.test_nextn_input_projection import (
        HIDDEN,
        _draft_model,
    )

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
    from tokenspeed.runtime.utils.env import global_server_args_dict

    mapping = Mapping(rank=0, world_size=4)
    global_server_args_dict.update(
        mapping=mapping,
        attention_backend="dsa",
        ep_num_redundant_experts=0,
        tp_batch_invariant="none",
        numerics="auto",
    )
    weights_pool = torch.cuda.MemPool()
    models = []
    with torch.cuda.use_mem_pool(weights_pool):
        with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
            for kind in HIDDEN:
                models.append(_draft_model(kind, mapping))
    zeros = [model.zero_residual for model in models]
    assert _pools(zeros) == {weights_pool.id}
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    assert _ordinary_bytes() == 0, _ordinary_bytes()
    rows = global_server_args_dict["comm_fusion_max_num_tokens"]
    for zero, hidden_size in zip(zeros, HIDDEN.values()):
        assert zero.shape == (rows, hidden_size) and zero.dtype == torch.bfloat16
        assert not zero.any()


@pytest.mark.parametrize(
    "check", ["_check_front_placement", "_check_zero_residual_placement"]
)
def test_nextn_draft_buffers_stay_in_the_weights_region(check: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    # A fresh process, so no earlier test's allocations are counted.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from test.runtime.test_glm53_flash_draft_front_memory import "
            f"{check}; {check}()",
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        timeout=600,
    )

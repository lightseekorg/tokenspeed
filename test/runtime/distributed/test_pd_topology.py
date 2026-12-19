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

from types import SimpleNamespace

import pytest

from tokenspeed.runtime.pd.topology import PDParallelTopology


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"tp_size": 0}, "tp_size must be greater than 0"),
        ({"dp_size": 0}, "dp_size must be greater than 0"),
        ({"tp_rank": -1}, "tp_rank must be in \\[0, 2\\)"),
        ({"tp_rank": 2}, "tp_rank must be in \\[0, 2\\)"),
        ({"dp_rank": -1}, "dp_rank must be in \\[0, 4\\)"),
        ({"dp_rank": 4}, "dp_rank must be in \\[0, 4\\)"),
        ({"world_size": 7}, "world_size must equal tp_size \\* dp_size"),
        ({"global_rank": -1}, "global_rank must be in \\[0, 8\\)"),
        ({"global_rank": 8}, "global_rank must be in \\[0, 8\\)"),
    ],
)
def test_direct_constructor_rejects_invalid_topology(
    override: dict[str, int], match: str
) -> None:
    values = {
        "tp_size": 2,
        "tp_rank": 1,
        "dp_size": 4,
        "dp_rank": 1,
        "world_size": 8,
        "global_rank": 7,
    }
    values.update(override)

    with pytest.raises(ValueError, match=match):
        PDParallelTopology(**values)


def _mapping(
    *,
    tp_size: int,
    dp_size: int,
    world_size: int,
    global_rank: int,
) -> SimpleNamespace:
    tp_rank = global_rank % tp_size
    dp_rank = global_rank // tp_size % dp_size
    return SimpleNamespace(
        rank=global_rank,
        world_size=world_size,
        attn=SimpleNamespace(
            tp_size=tp_size,
            tp_rank=tp_rank,
            dp_size=dp_size,
            dp_rank=dp_rank,
        ),
    )


def test_topology_preserves_typed_attention_coordinates() -> None:
    mapping = _mapping(
        tp_size=2,
        dp_size=4,
        world_size=8,
        global_rank=3,
    )

    topology = PDParallelTopology.from_mapping(mapping)

    assert topology == PDParallelTopology(
        tp_size=2,
        tp_rank=1,
        dp_size=4,
        dp_rank=1,
        world_size=8,
        global_rank=3,
    )


def test_cache_pd_accepts_heterogeneous_tp() -> None:
    topology = PDParallelTopology.from_mapping(
        _mapping(
            tp_size=4,
            dp_size=2,
            world_size=8,
            global_rank=7,
        )
    )

    assert (topology.tp_size, topology.tp_rank) == (4, 3)

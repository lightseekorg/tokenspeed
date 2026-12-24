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


"""Communication state of a saved tensor-parallel CUDA graph."""

import json
import re
import struct
from pathlib import Path

_COLLECTIVE = re.compile(
    "nccl|nvshmem|mnnvl|all.?reduce|all.?gather|reduce.?scatter|all.?to.?all|"
    "broadcast|multicast|lamport|oneshot|shard.?exchange",
    re.IGNORECASE,
)
_MNNVL_ALLREDUCE = re.compile(
    r"mnnvl_allreduce_fusion_kernel_(?:oneshot|twoshot)(?=I|$)"
)


def _mnnvl_workspace(params: dict) -> list[int] | None:
    # Only these two kernels take MnnvlCommArgs as their second argument
    # (trtllm_mnnvl_allreduce_fusion.cuh). The new worker fills the peer table.
    if not _MNNVL_ALLREDUCE.search(params["function_name"]):
        return None
    match params["kernelParams"]:
        case [_, {"index": 1, "size": 32, "value_hex": value}]:
            return list(struct.unpack("<4Q", bytes.fromhex(value)))
    return None


def captured_workspace(root: Path, paths: list[str | None]) -> list[int] | None:
    """Return the MNNVL pointers, [] for no collective, or None for a required capture."""
    workspace = []
    for path in paths:
        if path is None:
            continue
        for node in json.loads((root / path).read_bytes())["nodes"]:
            if node["type"] in ("EmptyNode", "MemsetNode", "MemcpyNode"):
                continue
            if node["type"] != "KernelNode":
                return None
            params = node["params"]
            if not _COLLECTIVE.search(params["function_name"]):
                continue
            pointers = _mnnvl_workspace(params)
            if pointers is None or (workspace and workspace != pointers):
                return None
            workspace = pointers
    return workspace


def capture_prefix(
    workspaces: list[list[int] | None],
    live: list[int] | None,
    *,
    eager_indices: set[int],
) -> int:
    """Capture through the last incompatible variant to preserve allocation order."""
    for i in reversed(range(len(workspaces))):
        # workspaces.json has three cases. Even an eager SUM cannot make a
        # captured event, unsupported collective or stale peer mapping safe.
        match workspaces[i]:
            case [] if i in eager_indices:
                continue
            case [_, _, _, _] as pointers if pointers == live:
                continue
            case _:
                return i + 1
    return 0

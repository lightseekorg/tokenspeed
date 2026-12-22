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

"""Multi-wave KVP pulls must acquire in every wave that reads cached data."""

import re

import pytest
import torch
from iris_dist_utils import require_iris
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_amd, reason="Iris requires AMD ROCm"
)


def _check_wave32_acquire(llir):
    # Rank 3 of 4 has exactly peers 0..2. In optimized LLVM the branch into
    # the acquire must test (thread_id & 31) < 3, with no wave-id predicate.
    # Counting atomics in the ISA alone would also pass a wave-0-only acquire.
    thread = re.search(r"(%\S+) = .*@llvm\.amdgcn\.workitem\.id\.x\(\)", llir)
    assert thread
    lane = re.search(rf"(%\S+) = and i32 {re.escape(thread[1])}, 31\b", llir)
    assert lane
    peers = re.search(
        rf"(%\S+) = icmp (?:samesign )?ult i32 {re.escape(lane[1])}, 3\b", llir
    )
    assert peers
    acquire = re.search(r"atomicrmw .* i32 0 acquire\b", llir)
    assert acquire
    block = re.findall(r"^([\w.-]+):", llir[: acquire.start()], re.MULTILINE)[-1]
    assert (
        f"br i1 {peers[1]}, label %{block}," in llir
    ), "the acquire must cover peers 0..2 in every wave"


@pytest.mark.parametrize("arch", ("gfx950", "gfx1250"))
@pytest.mark.parametrize("op", ("exchange", "combine"))
def test_iris_pull_multiwave_handshake(arch, op):
    require_iris()
    from test_iris_k3_codegen import _backedge_cycles, _compile
    from tokenspeed_kernel.ops.communication._iris import pull_exchange as pull

    if op == "exchange":
        name = "_iris_pull_exchange"
        warps, iters = pull._launch_shape(32768)
        params = dict(WORLD=4, ITERS=iters)
    else:
        name = "_iris_pull_combine_records"
        warps = pull._combine_warps(64)
        params = dict(
            WORLD=4, WORDS=256, BLOCK=256, MIN_NORMAL=torch.finfo(torch.float32).tiny
        )
    assert warps > 1
    kernel = _compile(arch, "pull_exchange", name, warps, params, rank=3, world_size=4)
    lines = kernel.asm["amdgcn"].splitlines()
    system = "SCOPE_SYS" if arch == "gfx1250" else "sc1"
    loads = [i for i, line in enumerate(lines) if "buffer_load_" in line]
    polls = [i for i in loads if system in lines[i]]
    payload = [i for i in loads if system not in lines[i]]
    assert len(polls) == 2 and payload
    cycles = _backedge_cycles(lines)
    for poll in polls:
        assert any(start <= poll <= end for start, end in cycles), lines[poll]
    assert polls[0] < payload[0] <= payload[-1] < polls[1]
    if arch == "gfx1250":
        _check_wave32_acquire(kernel.asm["llir"])
        assert all("th:" not in lines[i] for i in payload)
        before_read = "\n".join(lines[polls[0] : payload[0]])
        assert re.search(r"global_atomic_\w+.*SCOPE_SYS[\s\S]*global_inv", before_read)
    else:
        assert all(re.search(r"\bnt\b", lines[i]) for i in payload)
        assert not re.search(r"atomicrmw .* acquire\b", kernel.asm["llir"])

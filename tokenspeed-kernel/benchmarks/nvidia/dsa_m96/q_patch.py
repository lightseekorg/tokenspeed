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

"""M96 capture-only experiment for the pinned Kimi 3.1 overlay."""

import hashlib
import sys
from pathlib import Path

INDEXER = "tokenspeed/runtime/layers/attention/dcp/indexer.py"
SHA256 = "c62d67ac198e0557461df5929672f356ce21cdd4b4ba97677fef4101d959708b"
ANCHOR = "        local, gather = prepare_score_gather((rows, topk), score_dtype, q, group, rider)"
HOOK = """        early = _q96(group, rows, topk, score_dtype, rider, rider_ready)
        if early is None:
            local, gather = prepare_score_gather((rows, topk), score_dtype, q, group, rider)
        else:
            local, gather = early"""
HELPER = """

_q96_reported = False


def _q96(group, rows, topk, dtype, rider, ready):
    global _q96_reported
    if (rows != 96 or topk != 2048 or len(group) != 4 or dtype != torch.bfloat16
            or rider is None or rider.shape != (96, 24 * 576) or ready is None
            or not torch.cuda.is_current_stream_capturing()):
        return None
    from copy import copy
    from tokenspeed.runtime.utils.cuda_stream import StreamFork
    from tokenspeed.runtime.distributed.comm_ops import get_global_backend
    from tokenspeed_kernel.ops.communication.cute_dsl import cute_dsl_ll_all_gather_floats
    fork = getattr(ready, "__self__", None)
    if not isinstance(fork, StreamFork) or ready != fork.join or not fork._active or not fork._overlap:
        return None
    state = getattr(get_global_backend(), "_small_exchanges", {}).get(group)
    if state is None or not state.serves(rows * topk * 2 + rider.nbytes, floats=True):
        return None
    assert rider.is_contiguous() and rider.dtype == torch.uint8 and rider.data_ptr() % 16 == 0
    # Same symmetric state and device epoch, with a smaller grid for the
    # query only. Existing rider_ready() joins this branch before gather().
    early = copy(state)
    early.sms = 96
    with fork.branch():
        heads = rider.new_empty(rows, len(group), rider.shape[1])
        early.launch(rider[:0], heads[:0], gather=True, floats=True, query=(rider, heads))
    local = rider.new_empty((rows, topk), dtype=dtype)

    def gather():
        scores = local.new_empty((len(group), rows, topk))
        cute_dsl_ll_all_gather_floats(state, local, scores)
        return scores, heads.transpose(0, 1)

    if not _q96_reported:
        print(f"EARLY_Q96_CAPTURE {torch.distributed.get_rank()} CTA96", flush=True)
        _q96_reported = True
    return local, gather
"""


def apply(root, check=False):
    path = root / INDEXER
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA256
    text = path.read_text()
    assert text.count(ANCHOR) == 1
    result = text.replace(ANCHOR, HOOK) + HELPER
    compile(result, INDEXER, "exec")
    if not check:
        assert root.resolve().parent == Path("/tmp") and root.name.startswith(
            "ts-main."
        )
        assert path.resolve().is_relative_to(root.resolve())
        path.write_text(result)


if __name__ == "__main__":
    apply(Path(sys.argv[1]))

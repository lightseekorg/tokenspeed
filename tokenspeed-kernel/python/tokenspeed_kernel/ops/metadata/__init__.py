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

"""Generic CUDA-graph replay metadata prep (the "prep tape")."""

from tokenspeed_kernel.ops.metadata.accepted_frontier import advance_accepted_frontier
from tokenspeed_kernel.ops.metadata.accepted_rows import gather_last_accepted_rows
from tokenspeed_kernel.ops.metadata.block_lengths import broadcast_block_lengths
from tokenspeed_kernel.ops.metadata.block_table_rows import (
    BLOCK_TABLE_ROW_FIELDS,
    expand_block_table_rows,
)
from tokenspeed_kernel.ops.metadata.decode_input_ids import gather_decode_input_ids
from tokenspeed_kernel.ops.metadata.draft_round import prepare_draft_round
from tokenspeed_kernel.ops.metadata.k_row_lengths import (
    expand_k_row_lengths,
    expand_k_row_requests,
)
from tokenspeed_kernel.ops.metadata.padding_tails import PaddingTails, TailLength
from tokenspeed_kernel.ops.metadata.prep_tape import PrepTape, Reg
from tokenspeed_kernel.ops.metadata.stop_conditions import (
    REQUEST_ENDED,
    apply_stop_conditions,
)
from tokenspeed_kernel.ops.metadata.stopped_rows import pad_stopped_table_rows

__all__ = [
    "BLOCK_TABLE_ROW_FIELDS",
    "PaddingTails",
    "PrepTape",
    "REQUEST_ENDED",
    "Reg",
    "TailLength",
    "advance_accepted_frontier",
    "apply_stop_conditions",
    "broadcast_block_lengths",
    "expand_block_table_rows",
    "expand_k_row_lengths",
    "expand_k_row_requests",
    "gather_decode_input_ids",
    "gather_last_accepted_rows",
    "pad_stopped_table_rows",
    "prepare_draft_round",
]

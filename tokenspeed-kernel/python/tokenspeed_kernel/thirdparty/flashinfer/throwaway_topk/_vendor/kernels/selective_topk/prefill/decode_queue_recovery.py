# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Queue arguments shared by the candidate selectors."""

# Modified for TokenSpeed Kimi prefill. See the adjacent NOTICE.


import cutlass
import cutlass.cute as cute


@cute.jit
def enqueue_request(row, next_n, marks, request_queue):
    request = row // next_n
    prior = cute.arch.atomic_cas(
        (marks.iterator + request).llvm_ptr,
        cmp=cutlass.Int32(0),
        val=cutlass.Int32(1),
        sem="relaxed",
        scope="gpu",
    )
    if prior == 0:
        slot = cute.arch.atomic_add(
            request_queue.iterator.llvm_ptr,
            cutlass.Int32(1),
            sem="relaxed",
            scope="gpu",
        )
        request_queue[slot + 1] = request


@cute.jit
def enqueue_failed_row(row, row_queue, request_queue, request_marks, next_n):
    """Publish a row and, when present, its deduplicated request."""
    position = cute.arch.atomic_add(
        row_queue.iterator.llvm_ptr,
        cutlass.Int32(1),
        sem="relaxed",
        scope="gpu",
    )
    row_queue[position + 1] = row
    if cutlass.const_expr(request_queue is not None):
        enqueue_request(row, next_n, request_marks, request_queue)


def request_recovery_arguments(row_queue):
    """Use independent request extents for the optional selector queue ABI."""

    def vector():
        return cute.runtime.make_fake_compact_tensor(
            cutlass.Int32,
            (cute.sym_int(),),
            stride_order=(0,),
            assumed_align=16,
        )

    return row_queue, vector(), vector(), cutlass.Int32(0)

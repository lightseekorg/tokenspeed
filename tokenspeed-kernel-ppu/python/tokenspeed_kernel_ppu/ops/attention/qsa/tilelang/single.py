"""Compact one-query tiles, using TokenSpeed's reserved finite slot for padding."""

from tokenspeed_kernel_ppu._triton import tl, triton


@triton.jit
def _compact(
    rows,
    slots,
    counts,
    stride,
    width: tl.constexpr,
    capacity: tl.constexpr,
    num_slots,
    block: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x = tl.arange(0, block)
    idx = tl.load(rows + row * stride + x, x < width, -1)
    valid = (idx > 0) & (idx < num_slots)
    count = tl.sum(valid.to(tl.int32))
    if tl.max(tl.where(valid, x + 1, 0)) == count:
        # A dense prefix can retain its input positions. A hole needs a stable scan.
        tl.store(slots + row * capacity + x, idx, x < count)
    else:
        dest = tl.cumsum(valid.to(tl.int32)) - 1
        tl.store(slots + row * capacity + dest, idx, valid)
    # The attention ring fetches four adjacent int32 slots per vector.
    tl.store(slots + row * capacity + x, 1, (x >= count) & (x < (count + 3) // 4 * 4))
    tl.store(counts + row, count)


def compact_single_row(rows, slots, counts, num_slots):
    _compact[(rows.shape[0],)](
        rows,
        slots,
        counts,
        rows.stride(0),
        rows.shape[1],
        slots.shape[1],
        num_slots,
        triton.next_power_of_2(slots.shape[1]),
    )

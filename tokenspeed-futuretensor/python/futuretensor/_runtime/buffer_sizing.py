"""Choose the sizes of a load's host staging buffer and device buffer."""

from typing import NamedTuple

from futuretensor._C import TENSOR_ALIGNMENT

MIB = 1 << 20
# Coalesce to amortize per-entry costs while keeping several entries in flight per stage.
MAX_ENTRY_SIZE = 64 * MIB
ENTRIES_PER_BUFFER = 8
DEFAULT_STAGING_BYTES_PER_HOST = 40 << 30
# Limit automatic growth to two rounds of 1 GiB reads from 16 ranks.
MAX_MOONCAKE_WINDOW = 32 << 30


class BufferSizes(NamedTuple):
    """Host and device capacities and the largest aligned tensor size in bytes."""

    staging_buffer_size: int
    device_buffer_size: int
    largest_aligned_tensor: int


def align_down(size, unit):
    return size // unit * unit


def align_up(size, unit):
    return -(-size // unit) * unit


def entry_size_limit(staging_buffer_size, device_buffer_size):
    """The size up to which tensors are coalesced for buffers of these sizes."""
    return min(MAX_ENTRY_SIZE, staging_buffer_size // ENTRIES_PER_BUFFER, device_buffer_size // ENTRIES_PER_BUFFER)


def _size_at_byte_quantile(sizes):
    """The smallest size such that tensors up to it hold at least 90% of all bytes."""
    remaining = sum(sizes) // 10
    for size in sorted(sizes, reverse=True):
        if size > remaining:
            return size
        remaining -= size


def _desired_staging_size(sizes, page_size, chunk_size, io_depth, local_ranks):
    """Staging that lets every reader have a typical tensor of its own in flight."""
    cap = align_down(DEFAULT_STAGING_BYTES_PER_HOST // local_ranks, page_size)
    return min(max(_size_at_byte_quantile(sizes), chunk_size) * io_depth, cap)


def _check(name, size, unit, smallest, budget, purpose=""):
    if size < smallest:
        raise ValueError(f"Invalid {name}={size}, must be at least {smallest}{purpose}")
    if size > budget:
        raise ValueError(f"Invalid {name}={size}, exceeds resource budget={budget}")
    if size % unit:
        raise ValueError(f"Invalid {name}={size}, must be a multiple of {unit}")


def resolve_buffer_sizes(sizes, largest_span, *, page_size, chunk_size, io_depth, max_local_world_size, mooncake_ranks,
                         memory_fraction, staging_budget, device_budget, staging_buffer_size, device_buffer_size):
    """Return the sizes to load tensors with; a size passed as None gets its default.

    ``sizes`` are the bytes of each non-empty tensor some rank selected, and ``largest_span`` the most bytes from
    the beginning of a tensor's first page to its end.
    """
    smallest_staging = align_up(largest_span, page_size)
    if staging_buffer_size is None:
        desired = _desired_staging_size(sizes, page_size, chunk_size, io_depth, max_local_world_size) if sizes else 0
        staging_buffer_size = align_down(min(max(align_up(desired, page_size), smallest_staging), staging_budget),
                                         page_size)
    _check("staging_buffer_size", staging_buffer_size, page_size, smallest_staging, staging_budget)

    # The escape region and the common region must each fit the largest tensor.
    largest_tensor = align_up(max(sizes, default=TENSOR_ALIGNMENT), TENSOR_ALIGNMENT)
    smallest_device = 2 * largest_tensor
    if device_buffer_size is None:
        if device_budget < smallest_device:
            raise ValueError(f"Device resource budget={device_budget} is smaller than the minimum "
                             f"device_buffer_size={smallest_device}")
        spare = ENTRIES_PER_BUFFER * MAX_ENTRY_SIZE if sizes else 0
        desired_device = smallest_device + spare
        if mooncake_ranks > 1:
            # Receive the next round while forwarding the last, up to one rank's share of the checkpoint.
            per_reader = min(staging_buffer_size, io_depth * chunk_size)
            total = sum(sizes)
            window = min(2 * mooncake_ranks * per_reader, total // mooncake_ranks, MAX_MOONCAKE_WINDOW)
            # If the checkpoint fits on each device, the caller may retain all copies until close.
            if int(total * memory_fraction) <= device_budget:
                window = min(window, device_budget - total)
            desired_device = max(desired_device, window)
        device_buffer_size = align_down(min(desired_device, device_budget), TENSOR_ALIGNMENT)
    _check("device_buffer_size", device_buffer_size, TENSOR_ALIGNMENT, smallest_device, device_budget,
           ": room for the largest tensor in each of its two regions")
    return BufferSizes(staging_buffer_size, device_buffer_size, largest_tensor)

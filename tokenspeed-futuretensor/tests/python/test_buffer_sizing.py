"""Staging and device buffer sizing under host and device limits."""

# pylint: disable=protected-access

import os

import pytest

from futuretensor import Backend
from futuretensor._runtime.buffer_sizing import ENTRIES_PER_BUFFER
from futuretensor._runtime.buffer_sizing import entry_size_limit
from futuretensor._runtime.buffer_sizing import MAX_ENTRY_SIZE
from futuretensor._runtime.buffer_sizing import resolve_buffer_sizes
from futuretensor._runtime.buffer_sizing import TENSOR_ALIGNMENT

from support import byte_tensors
from support import write_safetensors

PAGE, KIB, MIB, GIB = 4096, 1 << 10, 1 << 20, 1 << 30


def resolve(sizes, *, offset=PAGE, **settings):
    """Sizes for tensors of `sizes` bytes that one rank selected, each starting `offset` bytes into its file."""
    settings = dict(page_size=PAGE,
                    chunk_size=PAGE,
                    io_depth=2,
                    max_local_world_size=1,
                    mooncake_ranks=0,
                    memory_fraction=0.5,
                    staging_budget=GIB,
                    device_budget=GIB,
                    staging_buffer_size=None,
                    device_buffer_size=None) | settings
    page_size = settings["page_size"]
    largest_span = max([page_size, *(offset % page_size + size for size in sizes)])
    return resolve_buffer_sizes(sizes, largest_span, **settings)


@pytest.mark.parametrize(
    "sizes, settings, staging_buffer_size",
    [
        # Nine tenths of the bytes are in tensors of at most three pages: room for io_depth of those.
        ([2 * PAGE] * 18 + [3 * PAGE, 4 * PAGE], {}, 6 * PAGE),
        # The largest tensor alone holds exactly a tenth of the bytes.
        ([2 * PAGE] * 18 + [4 * PAGE], {}, 4 * PAGE),
        ([PAGE + 1], {}, 3 * PAGE),
        ([256 * KIB], dict(chunk_size=8 * MIB, io_depth=32), 256 * MIB),
        ([4 * MIB], dict(chunk_size=2 * MIB, io_depth=4), 16 * MIB),
        ([GIB], dict(io_depth=64, staging_budget=64 * GIB, device_budget=4 * GIB), 40 * GIB),
        ([GIB], dict(io_depth=64, staging_budget=64 * GIB, device_budget=4 * GIB,
                     max_local_world_size=3), 40 * GIB // 3 // PAGE * PAGE),
        ([GIB], dict(io_depth=64, staging_budget=64 * GIB, device_budget=4 * GIB, max_local_world_size=8), 5 * GIB),
        ([6 * GIB], dict(max_local_world_size=8, staging_budget=8 * GIB, device_budget=16 * GIB), 6 * GIB),
        ([4 * PAGE], dict(staging_budget=20000), 4 * PAGE),
        ([], dict(staging_budget=PAGE), PAGE),
    ])
def test_default_staging_buffer(sizes, settings, staging_buffer_size):
    assert resolve(sizes, **settings).staging_buffer_size == staging_buffer_size


@pytest.mark.parametrize("sizes, device_budget, aligned_maximum_tensor_size, device_buffer_size", [
    ([2 * PAGE, 4 * PAGE], GIB, 4 * PAGE, 8 * PAGE + 512 * MIB),
    ([1], 100, TENSOR_ALIGNMENT, 96),
    ([], GIB, TENSOR_ALIGNMENT, 2 * TENSOR_ALIGNMENT),
    ([], 2 * TENSOR_ALIGNMENT, TENSOR_ALIGNMENT, 2 * TENSOR_ALIGNMENT),
    ([1], 2 * TENSOR_ALIGNMENT, TENSOR_ALIGNMENT, 2 * TENSOR_ALIGNMENT),
])
def test_default_device_buffer(sizes, device_budget, aligned_maximum_tensor_size, device_buffer_size):
    sizes = resolve(sizes, device_budget=device_budget)
    assert sizes.largest_aligned_tensor == aligned_maximum_tensor_size
    assert sizes.device_buffer_size == device_buffer_size


def test_mooncake_window_scales_with_readers_within_the_shared_budget():
    settings = dict(chunk_size=8 * MIB, io_depth=128, mooncake_ranks=8)
    sizes = [GIB] * 256
    assert resolve(sizes, device_budget=32 * GIB, **settings).device_buffer_size == 16 * GIB
    assert resolve([GIB] * 95, device_budget=50 * GIB, **settings).device_buffer_size == 2 * GIB + 512 * MIB
    assert resolve(sizes, device_budget=7 * GIB + 1, **settings).device_buffer_size == 7 * GIB
    assert resolve(sizes, device_budget=32 * GIB, device_buffer_size=4 * GIB, **settings).device_buffer_size == 4 * GIB


def test_explicit_sizes_are_taken_as_they_are():
    sizes = resolve([16], staging_buffer_size=2 * PAGE, device_buffer_size=96)
    assert (sizes.staging_buffer_size, sizes.device_buffer_size) == (2 * PAGE, 96)
    assert resolve([17], device_buffer_size=64).largest_aligned_tensor == 32
    crowded = dict(max_local_world_size=8, staging_budget=8 * GIB, device_budget=16 * GIB)
    assert resolve([6 * GIB], staging_buffer_size=7 * GIB, **crowded).staging_buffer_size == 7 * GIB


@pytest.mark.parametrize("sizes, settings, reason", [
    ([6 * GIB], dict(staging_budget=6 * GIB - 1, device_budget=16 * GIB), "staging_buffer_size=.*must be at least"),
    ([PAGE], dict(offset=PAGE - 1, staging_buffer_size=PAGE), "staging_buffer_size=4096, must be at least 8192"),
    ([17], dict(device_buffer_size=48), "must be at least 64: room for the largest tensor in each"),
    ([16], dict(device_buffer_size=GIB + 16), "Invalid device_buffer_size=.*, exceeds resource budget"),
    ([16], dict(staging_buffer_size=2 * PAGE + 1), "staging_buffer_size=8193, must be a multiple of 4096"),
    ([16], dict(device_buffer_size=97), "device_buffer_size=97, must be a multiple"),
    *(pytest.param(sizes,
                   dict(staging_budget=PAGE, device_budget=2 * TENSOR_ALIGNMENT - 1),
                   "device_buffer_size",
                   id=f"{sizes}, no room for two tensors") for sizes in ([], [1])),
    *(pytest.param([], {name: 0}, name.split("_")[0], id=f"no tensors, {name}=0")
      for name in ("staging_buffer_size", "device_buffer_size", "staging_budget", "device_budget")),
])
def test_size_that_cannot_work_is_refused(sizes, settings, reason):
    with pytest.raises(ValueError, match=reason):
        resolve(sizes, **settings)


def round_up(size, unit):
    return -(-size // unit) * unit


def random_sizing(rng):
    """Arguments of resolve_buffer_sizes for tensors anywhere in their pages, with budgets that may not fit them."""

    def up_to(bits):
        """A size of any magnitude below 2**bits, so that small and large ones are equally likely."""
        return rng.randint(1, 1 << rng.randint(0, bits))

    def requested(budget, unit):
        """No size, or one near the budget that is usually a multiple of the unit."""
        if rng.random() < 0.6:
            return None
        size = rng.randint(0, budget + budget // 4)
        return size if rng.random() < 0.1 else size // unit * unit

    page_size = rng.choice((4096, 16384, 65536))
    sizes = [up_to(rng.choice((12, 24, 36))) for _ in range(rng.choice((0, 1, 2, 8, 64)))]
    largest_span = max([page_size, *(rng.randrange(page_size) + size for size in sizes)])
    staging_budget, device_budget = (rng.choice((up_to(46), largest_span * rng.randint(1, 64))) for _ in range(2))
    return sizes, largest_span, dict(page_size=page_size,
                                     chunk_size=min(page_size * up_to(14), GIB),
                                     io_depth=up_to(10),
                                     max_local_world_size=rng.randint(1, 16),
                                     mooncake_ranks=rng.choice((0, 0, 1, 2, 8, 64)),
                                     memory_fraction=rng.choice((1.0, 0.5, rng.uniform(0.01, 1.0))),
                                     staging_budget=staging_budget,
                                     device_budget=device_budget,
                                     staging_buffer_size=requested(staging_budget, page_size),
                                     device_buffer_size=requested(device_budget, TENSOR_ALIGNMENT))


def test_sizes_are_refused_or_fit_the_native_loader(rng):
    """The native loader does not check the sizes again: each buffer must be aligned and hold the largest entry.

    Nothing is said here about which sizes the defaults choose within those bounds.
    """
    resolved = refused = 0
    for _ in range(3000):
        sizes, largest_span, settings = random_sizing(rng)
        case = dict(sizes=sizes, largest_span=largest_span, **settings)
        page_size, staging_budget, device_budget = (
            settings[name] for name in ("page_size", "staging_budget", "device_budget"))
        smallest_staging = round_up(largest_span, page_size)
        largest_tensor = round_up(max(sizes, default=1), TENSOR_ALIGNMENT)

        def works(requested, unit, smallest, budget):
            """Whether the requested size can be used, or any size if none is requested."""
            if requested is None:
                return smallest <= budget // unit * unit
            return smallest <= requested <= budget and requested % unit == 0

        can_work = (works(settings["staging_buffer_size"], page_size, smallest_staging, staging_budget) and
                    works(settings["device_buffer_size"], TENSOR_ALIGNMENT, 2 * largest_tensor, device_budget))
        try:
            staging, device, largest = resolve_buffer_sizes(sizes, largest_span, **settings)
        except ValueError:
            assert not can_work, case
            refused += 1
            continue
        resolved += 1
        assert can_work, case
        assert settings["staging_buffer_size"] in (None, staging), case
        assert settings["device_buffer_size"] in (None, device), case
        # Whole pages that hold the pages of any one tensor, within the budget.
        assert staging % page_size == 0 and smallest_staging <= staging <= staging_budget, case
        # The escape region and the common region are each aligned and hold the largest tensor.
        assert largest == largest_tensor, case
        assert device % TENSOR_ALIGNMENT == 0 and 2 * largest <= device <= device_budget, case
        # Entries coalesced up to the limit leave room for several in each buffer and fit a region of the device's.
        limit = entry_size_limit(staging, device)
        assert limit <= MAX_ENTRY_SIZE and ENTRIES_PER_BUFFER * limit <= min(staging, device), case
        assert 2 * round_up(limit, TENSOR_ALIGNMENT) <= device, case
    assert min(resolved, refused) > 300, (resolved, refused)


def prepare_adjacent_tensors(machine, tmp_path, **settings):
    """A loader for two tensors that are coalesced into one entry of 496 bytes, which begins 96 bytes before a page."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    path = write_safetensors(tmp_path / "adjacent.safetensors",
                             byte_tensors({
                                 "before": 96,
                                 "after": 400
                             }),
                             header_size=page_size - 96 - 8,
                             hole=496)
    loader = machine.prepare(path, backend=Backend.MMAP, **settings)
    assert loader._plan.targeted_sizes() == [496]
    return loader, page_size


def test_coalesced_entry_fits_both_buffers(machine, tmp_path):
    loader, page_size = prepare_adjacent_tensors(machine, tmp_path)
    assert round_up(loader._plan.largest_span(page_size), page_size) <= loader.staging_buffer_size
    assert 2 * round_up(loader._plan.largest_targeted_size, TENSOR_ALIGNMENT) <= loader.device_buffer_size


@pytest.mark.xfail(strict=True,
                   reason="tensors of at most a page are coalesced across a page boundary "
                   "although the staging buffer holds one page")
def test_coalesced_entry_fits_a_staging_buffer_of_one_page(machine, tmp_path):
    loader, page_size = prepare_adjacent_tensors(machine, tmp_path, staging_buffer_size=os.sysconf("SC_PAGE_SIZE"))
    assert round_up(loader._plan.largest_span(page_size), page_size) <= loader.staging_buffer_size


def test_only_tensors_some_rank_selected_count(machine, tmp_path):
    page_size = os.sysconf("SC_PAGE_SIZE")
    path = write_safetensors(tmp_path / "two.safetensors",
                             byte_tensors({
                                 "small": PAGE,
                                 "large": GIB // 2
                             }),
                             header_size=page_size - 8,
                             hole=PAGE + GIB // 2)
    settings = dict(tensor_filter=["small"], backend=Backend.MMAP, chunk_size=2 * MIB, io_depth=1)
    loader = machine.prepare(path, **settings)
    assert loader.staging_buffer_size == page_size
    assert loader.device_buffer_size == resolve([PAGE]).device_buffer_size
    explicit = machine.prepare(path, staging_buffer_size=2 * page_size, **settings)
    assert explicit.staging_buffer_size == 2 * page_size


def test_file_without_tensors_adds_nothing(machine, tmp_path):
    paths = [
        write_safetensors(tmp_path / name, byte_tensors(tensors), header_size=header_size, hole=24)
        for name, tensors, header_size in (("a", {}, 120), ("b", {
            "w": 24
        }, 248), ("c", {}, 504))
    ]
    loader = machine.prepare(paths)
    assert loader.keys() == ["w"]
    assert loader._plan.targeted_sizes() == [24]

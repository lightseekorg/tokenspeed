"""Tensor delivery, failure propagation and window reuse across ranks."""

# pylint: disable=protected-access

from contextlib import nullcontext
import os
import sys
import tempfile
import time
from unittest import mock

import pytest
from safetensors.torch import save_file
import torch
import torch.distributed as dist

from futuretensor import Backend
from futuretensor import safe_open
from futuretensor._runtime import control_link
from futuretensor._runtime import loading as loader_module
from futuretensor._runtime.control_link import ControlChannel

from support import gpus
from support import rank_of_group
from support import run_ranks

SELECTIONS = {
    "overlap": lambda index, rank, ranks: index % ranks != rank or index % 3 == 0,
    "exclusive": lambda index, rank, ranks: index % ranks == rank,
    "exclusive-failure": lambda index, rank, ranks: index % ranks == rank,
    "one-shared": lambda index, rank, ranks: index % ranks == rank or index == 3,
    "empty-coordinator": lambda index, rank, ranks: rank != 0,
    "forced-wrap": lambda index, rank, ranks: rank != 0,
    "empty-last-rank": lambda index, rank, ranks: rank != ranks - 1,
    "all-empty": lambda index, rank, ranks: False,
}
WITHOUT_TRANSFERS = {"exclusive", "exclusive-failure", "all-empty"}
FAILED_OPENS = {"init-failure": 0}
FAILED_LOADS = {"failure", "exclusive-failure"}
FAILURE_NOTICES = ("injected distributed failure", "Fail to load tensors on rank=", "Fail to run TCP control transport",
                   "Fail to init distributed loader", "Fail to connect to TCP peer rank=")
WITH_VIEWS = {"early-close", "forced-wrap"}
NO_HOST_RMA = "SKIP: NCCL host RMA unavailable"


@gpus(3)
def test_ranks_select_different_tensors(uring_path):
    output = run_ranks(load_as_three,
                       uring_path,
                       "overlap",
                       "exclusive",
                       "one-shared",
                       "empty-coordinator",
                       "empty-last-rank",
                       "early-close",
                       "all-empty",
                       "subgroup",
                       "forced-wrap",
                       "init-failure",
                       "failure",
                       ranks=3,
                       timeout=120)
    if NO_HOST_RMA in output:
        pytest.skip("this communicator has no NCCL host RMA")


@gpus(3)
def test_load_without_transfers_fails_on_every_rank(uring_path):
    run_ranks(load_as_three, uring_path, "exclusive-failure", ranks=3, timeout=120)


def load_as_three(directory, *scenarios):
    """Run the scenarios in order as one of three ranks. A failed load has to be the last: it aborts the group."""
    torch.set_num_threads(1)
    with rank_of_group("nccl", timeout=None) as (world_rank, device):
        # The loader needs exclusive use of the NCCL communicator.
        side = dist.new_group(backend="gloo")
        sizes = [11000, 0, 1, 96000, 47, 21000, 23000, 45000] * 3
        tensors = {f"t{index:02}": torch.full((size,), index, dtype=torch.int32) for index, size in enumerate(sizes)}
        path = os.path.join(directory, f"rank{world_rank}.safetensors")
        save_file(tensors, path)
        for scenario in scenarios:
            group = dist.new_group([0, 2], backend="nccl") if scenario == "subgroup" else dist.group.WORLD
            if scenario != "subgroup" or world_rank != 1:
                if not load(scenario, group, side, device, path, tensors):
                    print(NO_HOST_RMA, flush=True)
                    break
                if scenario == "subgroup":
                    dist.destroy_process_group(group=group)
            if scenario == "init-failure" and world_rank == 0:
                save_file(tensors, path)
            dist.barrier(side)


def ranks_answering(group, device):
    answers = torch.tensor(1, device=device)
    dist.all_reduce(answers, group=group)
    return answers.item()


def rank_1_starting_last(rank):
    """Rank 1 joins the load after the others, and so takes its first tensor from a later one."""
    start = ControlChannel.start

    def start_late(transport, native_loader):
        if rank == 1:
            time.sleep(1)
        start(transport, native_loader)

    return mock.patch.object(ControlChannel, "start", start_late)


def inject_failure(rank, side, native_loader):
    dist.barrier(side)
    if rank == 0:
        native_loader.fail("injected distributed failure")


def load(scenario, group, side, device, path, tensors):
    """Load as a rank of `group` and check what this rank and the group saw. False: the communicator cannot do it."""
    rank, ranks = dist.get_rank(group), dist.get_world_size(group)
    selects = SELECTIONS.get(scenario, lambda index, rank, ranks: True)
    names = [name for index, name in enumerate(tensors) if selects(index, rank, ranks)]
    page, largest = os.sysconf("SC_PAGE_SIZE"), max(tensor.nbytes for tensor in tensors.values())
    loader = safe_open(path,
                       device,
                       process_group=group,
                       tensor_filter=names,
                       backend=Backend.URING,
                       copy=scenario not in WITH_VIEWS,
                       io_depth=4,
                       chunk_size=24576,
                       load_now=False,
                       device_buffer_size=2 * largest,
                       staging_buffer_size=(largest // page + 2) * page)
    if scenario == "init-failure":
        if rank == 0:
            os.truncate(path, 0)
        dist.barrier(group)

    failed = False
    try:
        start = rank_1_starting_last(rank) if scenario == "forced-wrap" else nullcontext()
        watch_abort = mock.patch.object(ControlChannel, "abort", autospec=True, side_effect=ControlChannel.abort)
        with start, watch_abort as abort:
            with loader:
                transport, native_loader = loader._transport, loader._native_loader
                assert len(transport.endpoints) == ranks
                assert transport.nccl_backend is group._get_backend(device)
                assert transport.communicator == transport.nccl_backend._comm_ptr()
                if scenario == "failure":
                    inject_failure(rank, side, native_loader)
                taken = set()
                for item_name, item_tensor in loader.tensors():
                    if scenario == "exclusive-failure" and not taken:
                        # Wait for every non-root rank to receive a claim reply while other entries await delivery.
                        inject_failure(rank, side, native_loader)
                    assert torch.equal(tensors[item_name], item_tensor.cpu()), item_name
                    taken.add(item_name)
                    if scenario not in WITH_VIEWS:
                        item_tensor.fill_(-1)
                    if scenario == "early-close" and rank == 0:
                        break
                else:
                    assert taken == set(names)
    except RuntimeError as error:
        if scenario == "overlap" and "host RMA" in str(error):
            assert ranks_answering(group, device) == ranks
            return False
        if scenario not in FAILED_LOADS and scenario not in FAILED_OPENS:
            raise
        assert FAILED_OPENS.get(scenario) == rank or any(notice in str(error) for notice in FAILURE_NOTICES), error
        failed = True

    if scenario in FAILED_LOADS:
        assert failed and abort.called and loader.load_stats() is not None
    elif failed:
        assert ranks_answering(group, device) == ranks
    else:
        assert scenario not in FAILED_OPENS
        stats = loader.load_stats()
        assert stats["control_frames_sent"] > 0 and stats["control_frames_received"] > 0
        assert stats["control_bytes_sent"] > 0 and stats["control_bytes_received"] > 0
        assert stats["control_handshake_count"] > 0
        assert stats["control_outgoing_connections"] > 0 and stats["control_incoming_connections"] > 0
        assert stats["control_submitted_queue_peak"] >= 1
        assert stats["control_sent_claim"] > 0 and stats["control_received_claim"] > 0
        assert stats["drain_count"] > 0
        totals = torch.tensor([
            stats["copied_bytes"], stats["put_count"], stats["put_bytes"], stats["wait_count"], stats["received_bytes"]
        ],
                              device=device)
        dist.all_reduce(totals, group=group)
        read_bytes, puts, put_bytes, waits, received_bytes = totals.tolist()
        assert read_bytes == sum(loader._plan.targeted_sizes())
        assert (puts, put_bytes) == (waits, received_bytes)
        assert (puts > 0) == (scenario not in WITHOUT_TRANSFERS)
    return True


@gpus(2)
def test_loader_dropped_unfinished_fails_the_load_on_the_other_rank():
    output = run_ranks(drop_unfinished, timeout=120)
    assert "rank 1: dropped" in output and "Fail to load tensors on rank=1" in output, output


def drop_unfinished():
    torch.set_num_threads(1)
    with rank_of_group("nccl", timeout=None) as (rank, device), tempfile.TemporaryDirectory() as tmp:
        page = os.sysconf("SC_PAGE_SIZE")
        size = 24 * page
        path = os.path.join(tmp, "unfinished.safetensors")
        save_file({f"t{index:02}": torch.full((size // 4,), index, dtype=torch.int32) for index in range(24)}, path)
        loader = safe_open(path,
                           device,
                           process_group=dist.group.WORLD,
                           chunk_size=4 * page,
                           io_depth=3,
                           staging_buffer_size=99 * page,
                           device_buffer_size=4 * size + 16)
        if rank == 1:
            tensors = loader.tensors()
            next(tensors)
            del tensors, loader
            print("rank 1: dropped", flush=True)
        else:
            try:
                with loader:
                    for _ in loader.tensors():
                        pass
                print("rank 0: finished", flush=True)
            except RuntimeError as error:
                print(f"rank 0: {error}", flush=True)
        # Process group teardown cannot destroy an aborted communicator.
        sys.stdout.flush()
        os._exit(0)


@gpus(2)
def test_load_adopts_the_transfer_window_the_previous_one_kept():
    output = run_ranks(load_three_times, timeout=120)
    assert output.count("registered, kept: [(True, 1), (False, 0), (True, 0)]") == 2, output


def load_three_times():
    torch.set_num_threads(1)
    with rank_of_group("nccl", timeout=None) as (_, device), tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "shared.safetensors")
        tensors = {f"t{index}": torch.full((1 << 18,), index, dtype=torch.int32) for index in range(8)}
        save_file(tensors, path)
        loads = []
        for keep in (True, False, False):
            with safe_open(path, device, process_group=dist.group.WORLD, keep_transfer_window=keep) as loader:
                assert all(torch.equal(tensor.cpu(), tensors[name]) for name, tensor in loader.tensors())
            loads.append((loader.load_stats()["register_window_ns"] > 0, len(loader_module._kept_transfer_windows)))
        print("registered, kept:", loads, flush=True)


@gpus(2)
def test_deferred_loaders_reuse_or_replace_the_window_kept_when_they_open():
    output = run_ranks(load_around_deferred_opens, timeout=240)
    expected = ("[(True, 1), 1, (False, 1), (False, 1), (False, 1), (False, 1), 'unbound', 1, 'unbuilt', 1, "
                "(False, 1), (True, 1), (True, 1, True), (True, 1), 'unreleased', 0, (True, 1), (True, 1, True), "
                "'disagree', (False, 0)]")
    assert output.count(f"registered, kept: {expected}") == 2, output


class WatchedWindow:
    """A kept window that records its release, and then fails it if asked to."""

    def __init__(self, window, fail):
        self.window, self.size, self.fail, self.released = window, window.size, fail, False

    def release(self):
        self.window.release()
        self.released = True
        if self.fail:
            raise RuntimeError("injected release failure")


def load_around_deferred_opens():
    torch.set_num_threads(1)
    with rank_of_group("nccl", timeout=None) as (rank, device), tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "shared.safetensors")
        tensors = {f"t{index}": torch.full((1 << 18,), index, dtype=torch.int32) for index in range(8)}
        save_file(tensors, path)
        windows = loader_module._kept_transfer_windows
        other_size = 4 << 20

        def prepare(**arguments):
            return safe_open(path, device, process_group=dist.group.WORLD, **arguments)

        def load(loader):
            with loader:
                assert all(torch.equal(tensor.cpu(), tensors[name]) for name, tensor in loader.tensors())
            return loader.load_stats()["register_window_ns"] > 0, len(windows)

        def watch(fail=False):
            (address, kept), = windows.items()
            windows[address] = WatchedWindow(kept, fail)
            return windows[address]

        def refused(loader, outcome):
            try:
                with loader:
                    pass
            except RuntimeError:
                loads.append(outcome)

        loads = [load(prepare(keep_transfer_window=True))]
        metadata_only = prepare(load_now=False)
        assert sorted(metadata_only.keys()) == sorted(tensors)
        del metadata_only
        loads.append(len(windows))
        # A load in between adopts the window and keeps it again, first of shared tensors, then of disjoint ones.
        for selection in (None, [f"t{index}" for index in range(rank, 8, 2)]):
            deferred = prepare(load_now=False, keep_transfer_window=True)
            loads.append(load(prepare(tensor_filter=selection, keep_transfer_window=True)))
            loads.append(load(deferred))
        # A control listener that cannot bind on one rank fails the open on all and leaves the window cached.
        deferred = prepare(load_now=False)
        with mock.patch.object(control_link, "_listen", side_effect=OSError("injected")) if rank else nullcontext():
            refused(deferred, "unbound")
        loads.append(len(windows))
        # A native loader that cannot open on one rank fails the open on all, and each rank caches the window again.
        deferred = prepare(load_now=False)
        if rank == 1:
            os.truncate(path, 0)
        refused(deferred, "unbuilt")
        save_file(tensors, path)
        loads.append(len(windows))
        loads.append(load(prepare(keep_transfer_window=True)))
        # A load in between keeps a window of another size, which the deferred open releases before registering.
        deferred = prepare(load_now=False, keep_transfer_window=True)
        assert deferred.device_buffer_size != other_size
        loads.append(load(prepare(keep_transfer_window=True, device_buffer_size=other_size)))
        replaced = watch()
        loads.append((*load(deferred), replaced.released))
        # A release that fails on one rank fails the open on all.
        deferred = prepare(load_now=False, keep_transfer_window=True)
        loads.append(load(prepare(keep_transfer_window=True, device_buffer_size=other_size)))
        watch(fail=rank == 1)
        refused(deferred, "unreleased")
        loads.append(len(windows))
        # A close that keeps its window releases one cached while it loaded.
        loads.append(load(prepare(keep_transfer_window=True)))
        (address, kept), = windows.items()
        del windows[address]
        keeping = prepare(load_now=False, keep_transfer_window=True)
        with keeping:
            windows[address] = cached = WatchedWindow(kept, False)
            assert all(torch.equal(tensor.cpu(), tensors[name]) for name, tensor in keeping.tensors())
        loads.append((keeping.load_stats()["register_window_ns"] > 0, len(windows), cached.released))
        # Ranks that no longer agree on the kept window refuse the open instead of registering apart.
        deferred = prepare(load_now=False)
        (address, kept), = windows.items()
        if rank == 1:
            del windows[address]
        try:
            with deferred:
                pass
        except ValueError as error:
            loads.append("disagree" if "differ across ranks" in str(error) else str(error))
        windows[address] = kept
        loads.append(load(prepare()))
        print("registered, kept:", loads, flush=True)

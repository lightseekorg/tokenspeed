"""Coordinate safetensors loading and delivery across CUDA or NPU ranks."""

import atexit
import enum
import fnmatch
import functools
import hashlib
import json
import os
import re
import struct
import sys
import traceback
from typing import Callable, Iterator, Optional, Sequence, Union
import warnings
import weakref

import torch  # Before futuretensor._C, which needs the libraries torch loads.
import torch.distributed as dist

import futuretensor._C as _C
from futuretensor._runtime import buffer_sizing
from futuretensor._runtime import npu_shmem
from futuretensor._runtime.budget_plan import collect_records
from futuretensor._runtime.budget_plan import settle_resources
from futuretensor._runtime.control_link import communicator_address
from futuretensor._runtime.control_link import ControlChannel
from futuretensor._runtime.devices import device_module
from futuretensor._runtime.devices import fallback_device
from futuretensor._runtime.devices import usable_device
from futuretensor._runtime.mooncake import MooncakeBackend

DeviceLike = Union[int, str, torch.device]
TensorSpec = tuple[torch.dtype, torch.Size]


class Backend(enum.Enum):
    """How storage is read. The values are those of the native enum."""
    URING = 1
    MMAP = 2


# The 50% cutoff is approximate because the MMAP break-even point depends on storage.
PAGE_CACHE_THRESHOLD = 0.5
MAX_IO_DEPTH = int(_C.MAX_IO_DEPTH)
MAX_CHUNK_SIZE = int(_C.MAX_CHUNK_SIZE)
DEFAULT_FREE_MEMORY_FRACTION = 0.5
MIB = 1 << 20
ROW_RANGE_PART_SIZE = 256 * MIB
# Copy half a typical buffer at a time, plus the entry that crosses the target.
COPY_BATCH_BYTES = buffer_sizing.ENTRIES_PER_BUFFER * buffer_sizing.MAX_ENTRY_SIZE // 2


def _page_bytes():
    return os.sysconf("SC_PAGE_SIZE")


def _torch_dtypes(torch_names_by_dtype):
    """Map each safetensors dtype to the first of its torch names that this PyTorch has, if any."""
    dtypes = {}
    for safetensors_dtype, torch_names in torch_names_by_dtype.items():
        present = [getattr(torch, name) for name in torch_names.split() if hasattr(torch, name)]
        if present:
            dtypes[safetensors_dtype] = present[0]
    return dtypes


SAFETENSORS_TO_TORCH_DTYPE = _torch_dtypes({
    "F64": "float64",
    "F32": "float32",
    "F16": "float16",
    "BF16": "bfloat16",
    "I64": "int64",
    "I32": "int32",
    "I16": "int16",
    "I8": "int8",
    "U64": "uint64",
    "U32": "uint32",
    "U16": "uint16",
    "U8": "uint8",
    "BOOL": "bool",
    "C64": "complex64",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E4M3FNUZ": "float8_e4m3fnuz",
    "F8_E5M2": "float8_e5m2",
    "F8_E5M2FNUZ": "float8_e5m2fnuz",
    "F8_E8M0": "float8_e8m0fnu float8_e8m0fnuz",
    "F4": "float4_e2m1fn_x2",
})

atexit.register(_C.release_process_resources)

_open_distributed_loaders = weakref.WeakSet()
# The next load on a communicator can adopt its retained window.
_kept_transfer_windows = {}


@atexit.register
def _drop_open_loaders():
    # Native loaders can only abort communicators before interpreter finalization.
    for loader in list(_open_distributed_loaders):
        try:
            loader._drop()  # pylint: disable=protected-access
        except Exception:  # pylint: disable=broad-exception-caught
            traceback.print_exc()


def select_io_backend(requested: Optional[Backend], files_in_memory: bool, uring_unavailable, budget) -> Backend:
    if budget.can_uring and not budget.in_memory_files:
        return Backend.URING
    if budget.can_mmap:
        if requested is None and not files_in_memory:
            reason = uring_unavailable or "URING is not available on every rank"
            message = f"Fall back to backend=MMAP: {reason}"
            if sys.version_info >= (3, 12):
                warnings.warn(message, RuntimeWarning, skip_file_prefixes=(os.path.dirname(__file__),))
            else:
                # Count back to safe_open's caller, including the device guard around _prepare.
                warnings.warn(message, RuntimeWarning, stacklevel=6)
        return Backend.MMAP
    if requested is Backend.URING and files_in_memory:
        raise RuntimeError("Unsupported backend=URING for files in memory, use Backend.MMAP")
    if requested is Backend.URING and uring_unavailable:
        raise RuntimeError(f"Fail to use backend=URING: {uring_unavailable}")
    raise RuntimeError("Fail to select a storage backend usable by all ranks")


def compile_name_matcher(name_patterns: Optional[list[str]]) -> Optional[Callable[[str], bool]]:
    """Return a glob matcher for tensor names, or None when no filter was supplied."""
    if name_patterns is None:
        return None
    if not isinstance(name_patterns, list) or not all(isinstance(pattern, str) for pattern in name_patterns):
        raise TypeError("tensor_filter must be a list of str")

    # Most filters are long lists of literal names.
    globs = [pattern for pattern in name_patterns if re.search(r"[*?[]", pattern)]
    plain_names = frozenset(name_patterns).difference(globs)
    if not globs:
        return plain_names.__contains__
    match_glob = re.compile("|".join(map(fnmatch.translate, globs))).match
    return lambda name: name in plain_names or match_glob(name) is not None


def _checked_row_ranges(row_ranges):
    if row_ranges is None:
        return {}
    if not isinstance(row_ranges, dict):
        raise TypeError(f"row_ranges must be a dict, got {type(row_ranges).__name__}")
    for name, rows in row_ranges.items():
        valid = isinstance(name, str) and isinstance(rows, tuple) and len(rows) == 2
        # Row indices exclude bool and other int subclasses.
        if not valid or type(rows[0]) is not int or type(rows[1]) is not int:  # pylint: disable=unidiomatic-typecheck
            raise TypeError("row_ranges must map each tensor name (str) to a tuple of two integers")
    return dict(row_ranges)


def _explicit_buffer_size(name, size):
    if size is None:
        return None
    size = int(size)
    # Ranks exchange signed 64-bit sizes with -1 for omitted values.
    if not 0 < size < 1 << 63:
        raise ValueError(f"Invalid {name}={size}, must be in (0, 2^63)")
    return size


def _check_positive_int(name, value):
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"Invalid {name}={value}, must be positive")


def _all_in_memory(paths):
    """Whether the files are in memory (tmpfs, ramfs); raises ValueError unless all or none of them are."""
    in_memory = [_C.is_file_in_memory(path) for path in paths]
    if len(set(in_memory)) > 1:
        raise ValueError(f"Files must be all in memory or all on storage: '{paths[in_memory.index(True)]}' is in "
                         f"memory, '{paths[in_memory.index(False)]}' is not")
    return in_memory[0]


def _mostly_in_page_cache(paths):
    cached_bytes, total_bytes, on_block_device = _C.page_cache_bytes(paths)
    return total_bytes > 0 and cached_bytes >= (PAGE_CACHE_THRESHOLD if on_block_device else 1) * total_bytes


def _failure_of(action):
    """Defer a local failure until all ranks have reported their status."""
    try:
        action()
    except Exception as error:  # pylint: disable=broad-exception-caught
        return error
    return None


def on_loader_device(method):

    @functools.wraps(method)
    def invoke_with_device(self, *args, **kwargs):
        device = self._device  # pylint: disable=protected-access
        with device_module(device).device(device):
            return method(self, *args, **kwargs)

    return invoke_with_device


class safe_open:  # pylint: disable=invalid-name
    """Load safetensors files onto a GPU. The ranks of a process group read each tensor from storage once.

    Use as a context manager. Leaving it early finishes outstanding loading and waits for the other ranks.

    Args:
        paths: Path of a safetensors file, or several, loaded in sorted order.
        process_group: Its members all enter with identical files and configuration, except for tensor
            selections and GPU indices. Its NCCL communicator (2.29 or newer, with symmetric windows and host
            RMA) is borrowed until close; a failed load aborts it and so invalidates the group. On Ascend NPUs
            the group is torch_npu's HCCL group and the ranks share reads through ACLSHMEM, which needs the
            cann-shmem package. The first transfer load initializes it for the process, with a heap that fits the
            device buffer. Set ``FUTURETENSOR_SHMEM_HEAP_BYTES`` for later loads that need a larger one.
        staging_buffer_size: Bytes of pinned host staging, a multiple of the page size.
        device_buffer_size: Bytes of device buffer: a multiple of 16 that fits the largest tensor twice.
            Distributed Mooncake loads with identical whole-tensor selections can grow the default up to
            32 GiB within the shared budget unless keeping the window or loading onto Ascend NPUs, whose
            ACLSHMEM heap is never released. Once ACLSHMEM is initialized, later shared NPU loads size the
            device buffer within the existing symmetric buffer without charging free memory, capping a
            default size to that buffer and failing only when an explicit size or twice the largest tensor
            exceeds it. An explicit size overrides the default policy.
        chunk_size: Largest storage read in bytes, rounded up to a page, at most 1 GiB.
        io_depth: Maximum outstanding storage reads on this rank, at most 1024; the worker count for MMAP.
        free_memory_fraction: Fraction of the free host and device memory the buffers may use (default 0.5).
            Of cgroup limits only those of cgroup v2 are seen. On Ascend NPUs, later shared loads reuse the
            initialized ACLSHMEM symmetric buffer instead of charging free device memory again.
        load_now: False defers loading to context entry.
        copy: True returns tensors of their own memory; small neighbours in a file share one allocation of up to
            64 MiB, which lives as long as any of them. False returns read-only views into the loader's buffer,
            each valid until the iterator advances; writing to one can corrupt what other ranks receive.
        tensor_filter: Glob patterns, each matched against an entire name; None selects all, [] none.
        row_ranges: ``{name: (begin, end)}``, the rows this rank takes of a tensor, whatever ``tensor_filter``
            says of it. The names are the same on every rank, the rows may differ and may be none. ``parts()``
            yields parts of up to 256 MiB unless a single row is larger. Rows are never split.
        backend: Defaults to URING, or to MMAP for files in memory or mostly in the page cache on every rank and,
            with a warning, where io_uring is unavailable. Pass an open MooncakeBackend for Store reads.
        keep_transfer_window: After a load that did not fail, leaves the device buffer and its registered window
            allocated for the next safe_open on the same process group and device, which adopts them if its
            tensors fit and so skips the collective registration. The same on every rank. A load without it
            releases what it adopted; that has to happen before the process group is destroyed. NPU transfers
            always reuse the process-wide symmetric buffer, independent of this setting.

    The attributes ``backend``, ``chunk_size``, ``io_depth``, ``staging_buffer_size`` and ``device_buffer_size``
    hold the settings in effect, ``selected_tensor_size`` the total bytes this rank selected.

    Raises ValueError or TypeError for an unusable argument or file, on the rank that has it, and RuntimeError
    when loading failed on this rank or another.
    """

    def __init__(self,
                 paths: Union[str, os.PathLike, Sequence[Union[str, os.PathLike]]],
                 device: DeviceLike,
                 process_group=None,
                 *,
                 tensor_filter: Optional[list[str]] = None,
                 row_ranges: Optional[dict[str, tuple[int, int]]] = None,
                 backend: Optional[Union[Backend, MooncakeBackend]] = None,
                 load_now: bool = True,
                 copy: bool = True,
                 io_depth: Optional[int] = None,
                 chunk_size: Optional[int] = None,
                 staging_buffer_size: Optional[int] = None,
                 free_memory_fraction: Optional[float] = None,
                 device_buffer_size: Optional[int] = None,
                 keep_transfer_window: bool = False):
        self._native_loader = None
        self._transport = self._reader = None
        self._closed = self._iteration_started = False
        self._borrowed_stream = None
        self._keep_transfer_window = bool(keep_transfer_window)
        self._communicator_address = self._adopted_window = None
        self._kept_window_size = 0
        self._load_stats = None
        self._copy = copy
        self._mooncake_records = None
        self._pending_copies = None
        self._world_size = 1 if process_group is None else dist.get_world_size(process_group)
        self._process_group = None if self._world_size == 1 else process_group
        self._rank = 0 if self._process_group is None else dist.get_rank(self._process_group)
        self._device = None
        self._paths = []
        self._row_ranges = {}

        local_error = matches_tensor = None
        try:
            self._device = usable_device(device)
            matches_tensor = compile_name_matcher(tensor_filter)
            self._row_ranges = _checked_row_ranges(row_ranges)
            self._paths = sorted(map(os.fspath, [paths] if isinstance(paths, (str, os.PathLike)) else paths))
            if not self._paths:
                raise ValueError("paths must contain at least one path")
            staging_buffer_size = _explicit_buffer_size("staging_buffer_size", staging_buffer_size)
            device_buffer_size = _explicit_buffer_size("device_buffer_size", device_buffer_size)
        except Exception as error:  # pylint: disable=broad-exception-caught
            if self._process_group is None:
                raise
            # Report local validation failures in the first collective so peers can exit.
            local_error = error
            if self._device is None:
                self._device = fallback_device(device)

        self._prepare(matches_tensor, local_error, chunk_size, io_depth, free_memory_fraction, backend,
                      staging_buffer_size, device_buffer_size)
        if load_now:
            self._open()

    @on_loader_device
    def _prepare(self, matches_tensor, local_error, chunk_size, io_depth, free_memory_fraction, backend,
                 requested_staging_buffer_size, requested_device_buffer_size):
        budget, memory_fraction = self._negotiate_io_settings(chunk_size, io_depth, free_memory_fraction, backend,
                                                              local_error)
        kept = None
        if self._process_group is not None:
            # The negotiation collectives create the communicator.
            self._communicator_address = communicator_address(self._process_group, self._device)
            kept = _kept_transfer_windows.get(self._communicator_address)
            self._kept_window_size = 0 if kept is None else kept.size

        self._raise_if_any_rank_failed(_failure_of(self._index_tensors), "Fail to read safetensors metadata")
        matching = None if matches_tensor is None else bytes(map(matches_tensor, self._names))
        selection = self._index.select(matching)
        self._remaining_tensors = selection.count(1)
        self.selected_tensor_size = self._index.selected_size(selection)

        # Selection records have equal lengths only after ranks agree on the tensor index.
        self.staging_buffer_size = -1 if requested_staging_buffer_size is None else requested_staging_buffer_size
        self.device_buffer_size = -1 if requested_device_buffer_size is None else requested_device_buffer_size
        same_selection = self._check_open_params_match_across_ranks(selection)
        if same_selection:
            selections = selection * self._world_size
        else:
            selections = b"".join(collect_records(selection, self._process_group, self._device))
        self._plan = _C.LoadPlan(self._index, selections, self._world_size)

        page_bytes = _page_bytes()
        mooncake = isinstance(self.backend, MooncakeBackend)
        # On NPU the window is part of the ACLSHMEM heap, which the process keeps until it exits: only an explicit
        # device_buffer_size makes it larger than the default.
        grow_window = (mooncake and same_selection and not self._keep_transfer_window and not self._row_ranges and
                       self._device.type != "npu")
        resolve = functools.partial(buffer_sizing.resolve_buffer_sizes,
                                    self._plan.targeted_sizes(),
                                    self._plan.largest_span(page_bytes),
                                    page_size=page_bytes,
                                    chunk_size=self.chunk_size,
                                    io_depth=self.io_depth,
                                    max_local_world_size=budget.local_ranks,
                                    mooncake_ranks=self._world_size if grow_window else 0,
                                    memory_fraction=memory_fraction,
                                    staging_budget=budget.allow_host,
                                    staging_buffer_size=requested_staging_buffer_size)
        shmem_capacity = 0
        if self._process_group is not None and self._device.type == "npu" and self._plan.needs_transfers:
            shmem_capacity = npu_shmem.reusable_buffer_bytes(self._process_group, self._device, self._rank,
                                                             self._world_size)
        sizes = None
        if kept is not None:
            # Release is collective, so all ranks must make the same adoption decision.
            if requested_device_buffer_size in (None, kept.size):
                try:
                    # The retained window is already charged to this rank.
                    sizes = resolve(device_budget=budget.allow_gpu + kept.size, device_buffer_size=kept.size)
                    self._adopted_window = kept
                except ValueError:
                    pass
            if self._adopted_window is None:
                del _kept_transfer_windows[self._communicator_address]
                kept.release()
        elif shmem_capacity:
            try:
                # The symmetric buffer is already allocated in the ACLSHMEM heap, so reuse does not take free memory.
                sizes = resolve(device_budget=shmem_capacity, device_buffer_size=requested_device_buffer_size)
            except ValueError:
                pass
        if sizes is None:
            sizes = resolve(device_budget=budget.allow_gpu, device_buffer_size=requested_device_buffer_size)
        self.staging_buffer_size, self.device_buffer_size, self._aligned_maximum_tensor_size = sizes
        self._plan.coalesce_entries(buffer_sizing.entry_size_limit(self.staging_buffer_size, self.device_buffer_size))
        if requested_staging_buffer_size is None:
            self.staging_buffer_size = self._plan.staging_bytes_up_to(self.staging_buffer_size)
        self._aligned_maximum_tensor_size = max(
            self._aligned_maximum_tensor_size,
            buffer_sizing.align_up(self._plan.largest_targeted_size, _C.TENSOR_ALIGNMENT))

        if (mooncake and self._copy and not self._row_ranges and
                budget.allow_gpu - self.device_buffer_size >= COPY_BATCH_BYTES + self._aligned_maximum_tensor_size):
            self._pending_copies = []

    def _negotiate_io_settings(self, chunk_size, io_depth, free_memory_fraction, backend, local_error):
        """Set the IO settings and return the resource budget all ranks use.

        What is wrong with this rank's arguments or files, ``local_error`` included, is raised only after the
        collective that tells the other ranks.
        """
        in_memory = ask_page_cache = in_page_cache = False
        uring_unavailable = ""
        try:
            if local_error is not None:
                raise local_error
            if isinstance(backend, MooncakeBackend):
                self._mooncake_records = backend.records(self._paths, self._device)
            elif backend is not None and not isinstance(backend, Backend):
                raise TypeError(f"backend must be a Backend, got {type(backend).__name__}")
            if chunk_size is not None:
                _check_positive_int("chunk_size", chunk_size)
                page_size = _page_bytes()
                chunk_size = -(-chunk_size // page_size) * page_size
                if chunk_size > MAX_CHUNK_SIZE:
                    raise ValueError(f"Invalid chunk_size={chunk_size} after page alignment, "
                                     f"must be at most {MAX_CHUNK_SIZE}")
            if io_depth is not None:
                _check_positive_int("io_depth", io_depth)
                if io_depth > MAX_IO_DEPTH:
                    raise ValueError(f"Invalid io_depth={io_depth}, must be at most {MAX_IO_DEPTH}")
            in_memory = self._mooncake_records is None and _all_in_memory(self._paths)
            ask_page_cache = backend is None and not in_memory
            in_page_cache = ask_page_cache and _mostly_in_page_cache(self._paths)
            if free_memory_fraction is None:
                free_memory_fraction = DEFAULT_FREE_MEMORY_FRACTION
            free_memory_fraction = float(free_memory_fraction)
            if self._mooncake_records is None:
                uring_unavailable = _C.uring_unavailable_reason()
        except Exception as error:  # pylint: disable=broad-exception-caught
            if self._process_group is None:
                raise
            local_error, free_memory_fraction = error, DEFAULT_FREE_MEMORY_FRACTION

        budget = settle_resources(self._process_group,
                                  device=self._device,
                                  memory_fraction=free_memory_fraction,
                                  in_memory_files=in_memory or in_page_cache,
                                  can_uring=backend is not Backend.MMAP and not in_memory and not uring_unavailable,
                                  can_mmap=backend is not Backend.URING,
                                  local_error=local_error)
        if ask_page_cache:
            in_memory = budget.in_memory_files

        if self._mooncake_records is not None:
            self.backend = backend
        else:
            self.backend = select_io_backend(backend, in_memory, uring_unavailable, budget)
        uses_mmap = self.backend is Backend.MMAP
        if chunk_size is None:
            chunk_size = 2 * MIB if uses_mmap else 8 * MIB
        if io_depth is None and uses_mmap:
            # Reserve four CPUs for polling. Disk-backed MMAP readers block on page faults, so on
            # multi-rank Ascend loads a second reader per remaining CPU keeps more reads in flight.
            readers = budget.allow_cpus - 4
            if budget.in_memory_files:
                readers = min(readers, budget.allow_cpus * 2 // 3)
            elif self._device.type == "npu" and self._world_size > 1:
                readers *= 2
            io_depth = max(min(32, readers), 1)
        elif io_depth is None:
            io_depth = max(512 // budget.local_ranks, 3)
        self.chunk_size = chunk_size
        self.io_depth = io_depth
        return budget, free_memory_fraction

    def _index_tensors(self):
        self._index = _C.TensorIndex(self._paths, [(name, *rows) for name, rows in self._row_ranges.items()],
                                     ROW_RANGE_PART_SIZE, list(SAFETENSORS_TO_TORCH_DTYPE))
        self._names = self._index.names()
        self._dtypes = [SAFETENSORS_TO_TORCH_DTYPE[dtype] for dtype in self._index.data_types()]
        self._tensor_indices = None

    def _raise_if_any_rank_failed(self, error, message):
        """Raise ``error`` on this rank, or ``message`` if another rank has an error, after all ranks have said."""
        if self._world_size > 1:
            every_rank_succeeded = torch.tensor(int(error is None), dtype=torch.int32, device=self._device)
            dist.all_reduce(every_rank_succeeded, op=dist.ReduceOp.MIN, group=self._process_group)
            if error is None and not every_rank_succeeded.item():
                raise RuntimeError(message + " on another rank")
        if error is not None:
            raise error

    def _check_open_params_match_across_ranks(self, selection):
        """Raise unless the ranks have the same settings and tensors; return whether they select the same."""
        if self._world_size == 1:
            return True
        backend_id = self.backend.value
        if isinstance(self.backend, MooncakeBackend):
            # Include the ordered Store keys in the existing backend agreement word.
            digests = "".join(digest for _, digest in self._mooncake_records)
            backend_id = int.from_bytes(hashlib.sha256(digests.encode()).digest()[:8], "big", signed=True)
        params = [
            ("page_size", _page_bytes()),
            ("device_buffer_size", self.device_buffer_size),
            ("chunk_size", self.chunk_size),
            ("io_depth", self.io_depth),
            ("backend", backend_id),
            *(("tensors", word) for word in self._index.fingerprint),
            ("max_entry_size", buffer_sizing.MAX_ENTRY_SIZE),
            ("staging_buffer_size", self.staging_buffer_size),
            ("keep_transfer_window", int(self._keep_transfer_window)),
            ("kept_transfer_window_size", self._kept_window_size),
            # Matching digests let ranks skip exchanging full selections.
            ("selection", int.from_bytes(hashlib.sha256(selection).digest()[:8], "big", signed=True)),
        ]
        names, values = zip(*params)
        words = struct.Struct(f"!{len(values)}q")
        first, *others = map(words.unpack, collect_records(words.pack(*values), self._process_group, self._device))
        differing = dict.fromkeys(name for other in others for name, a, b in zip(names, first, other) if a != b)
        same_selection = "selection" not in differing
        differing.pop("selection", None)
        if differing:
            raise ValueError("Loader open parameters differ across ranks: " + ", ".join(differing))
        return same_selection

    @on_loader_device
    def _open(self):
        """Start loading. A rank that fails says so in each collective, so that all ranks leave it and fail."""
        handed_over = None
        try:
            error = _failure_of(self._connect)
            if self._process_group is not None and self._device.type == "npu":
                self._raise_if_any_rank_failed(error, "Fail to init distributed loader")
            elif self._process_group is not None:
                # The kept window leaves the cache only once every rank's control channel and reader are ready.
                handed_over = self._adopted_window = self._claim_kept_window(error)
            elif error is not None:
                raise error
            self._raise_if_any_rank_failed(_failure_of(self._create_native_loader), "Fail to init distributed loader")
            # Every rank's native loader now owns the window.
            handed_over = None
            if self._transport is None:
                return
            try:
                # Overlap control connection setup with window registration.
                self._transport.start(self._native_loader)
            finally:
                # Window registration is collective even if transport startup fails.
                self._native_loader.start_transfers()
        except BaseException as open_error:
            returned = handed_over if self._native_loader is None else None
            try:
                if self._native_loader is not None:
                    self._native_loader.cancel_open()
                    if handed_over is not None:
                        # A cancelled open gives the adopted window back.
                        returned = self._native_loader.take_kept_window()
            except BaseException as error:  # pylint: disable=broad-exception-caught
                open_error.add_note(f"Fail to cancel the native loader: {error}")
            finally:
                self._native_loader = None
                if returned is not None:
                    # No rank's loader took the window for good, so every rank caches it again.
                    _kept_transfer_windows[self._communicator_address] = returned
                if self._transport is not None:
                    try:
                        self._transport.close()
                    except BaseException as error:  # pylint: disable=broad-exception-caught
                        open_error.add_note(f"Fail to close the transport: {error}")
            raise

    def _connect(self):
        """Set up this rank's control channel and Store reader, which the native loader takes."""
        if self._world_size > 1:
            self._transport = ControlChannel(self._process_group, self._device)
        if isinstance(self.backend, MooncakeBackend):
            self._reader = self.backend.reader(self._paths, self._mooncake_records)
        if self._transport is not None or self._reader is not None:
            _open_distributed_loaders.add(self)

    def _claim_kept_window(self, error):
        """Agree on every rank's setup and kept window; take it at the device buffer size, else release it."""
        kept = _kept_transfer_windows.get(self._communicator_address)
        words = struct.Struct("!qq")
        record = words.pack(int(error is None), 0 if kept is None else kept.size)
        ready, sizes = zip(*map(words.unpack, collect_records(record, self._process_group, self._device)))
        if error is not None:
            raise error
        if not all(ready):
            raise RuntimeError("Fail to init distributed loader on another rank")
        if len(set(sizes)) > 1:
            raise ValueError("Kept transfer window sizes differ across ranks")
        if kept is None:
            return None
        del _kept_transfer_windows[self._communicator_address]
        if kept.size == self.device_buffer_size:
            return kept
        # Every rank holds a window of this size, so all of them release it together.
        self._raise_if_any_rank_failed(_failure_of(kept.release), "Fail to release the kept transfer window")
        return None

    def _create_native_loader(self):
        shmem = None
        if self._device.type == "npu":
            runtime = _C.Runtime.ASCEND
            communicator = 0
            if self._plan.needs_transfers:
                shmem = npu_shmem.ensure_initialized(self._process_group, self._device, self._rank, self._world_size,
                                                     self.device_buffer_size)
        else:
            runtime = _C.Runtime.HIP if torch.version.hip else _C.Runtime.CUDA
            communicator = 0 if self._transport is None else self._transport.communicator
        self._native_loader = _C.Loader(self._plan,
                                        self._device.index,
                                        self._rank,
                                        self._world_size,
                                        communicator,
                                        self.staging_buffer_size,
                                        self.device_buffer_size,
                                        self._aligned_maximum_tensor_size,
                                        self.chunk_size,
                                        self.io_depth,
                                        self.backend.value,
                                        runtime=runtime,
                                        shmem=shmem,
                                        adopted_window=self._adopted_window,
                                        keep_window=self._keep_transfer_window and
                                        self._communicator_address is not None,
                                        mooncake_reader=self._reader)
        self._adopted_window = self._reader = None

    def __enter__(self) -> "safe_open":
        if self._native_loader is None:
            self._open()
        return self

    def __exit__(self, *_exception) -> None:
        self._close()

    def __del__(self):
        self._drop()

    def _drop(self):
        if getattr(self, "_native_loader", None) is None or self._closed:
            return
        if self._transport is not None and self._remaining_tensors:
            # Peers may be waiting for tensors or memory that this consumer abandoned.
            self._native_loader.fail("Loader is dropped before every tensor is taken")
        self._close()

    @on_loader_device
    def _close(self):
        if self._closed:
            return
        self._closed = True
        self._pending_copies = None
        _open_distributed_loaders.discard(self)
        try:
            # Reads of a borrowed view end before its memory is released.
            current_stream = device_module(self._device).current_stream(self._device)
            if self._borrowed_stream is not None and self._borrowed_stream != current_stream:
                self._borrowed_stream.synchronize()
            current_stream.synchronize()
        finally:
            try:
                # Ctrl-C can interrupt the wait for all ranks to drain.
                self._native_loader.close()
                if self._keep_transfer_window and self._communicator_address is not None:
                    kept = self._native_loader.take_kept_window()
                    if kept is not None:
                        # A loader that opened after this one may have kept its window first.
                        replaced = _kept_transfer_windows.pop(self._communicator_address, None)
                        if replaced is not None:
                            replaced.release()
                        _kept_transfer_windows[self._communicator_address] = kept
            except BaseException as close_error:
                self._finish_close(close_error)
                raise
            else:
                self._finish_close()

    def _finish_close(self, close_error=None):
        try:
            self._load_stats = self._native_loader.load_stats()
            if os.environ.get("FUTURETENSOR_DEBUG") == "1":
                self._print_load_stats()
        except BaseException as error:  # pylint: disable=broad-exception-caught
            if close_error is None:
                raise
            close_error.add_note(f"Fail to report load stats: {error}")
        finally:
            if self._transport is not None:
                try:
                    self._transport.close()
                except BaseException as error:  # pylint: disable=broad-exception-caught
                    if close_error is None:
                        raise
                    close_error.add_note(f"Fail to close the transport: {error}")

    def _print_load_stats(self):
        settings = {
            name: getattr(self, name)
            for name in ("chunk_size", "io_depth", "staging_buffer_size", "device_buffer_size", "selected_tensor_size")
        }
        report = {"rank": self._rank, "ranks": self._world_size, "backend": self.backend.name} | settings
        try:
            # One write: the ranks may share the stream.
            sys.stderr.write(f"FUTURETENSOR_LOAD {json.dumps(report | self._load_stats)}\n")
            sys.stderr.flush()
        except Exception as error:  # pylint: disable=broad-exception-caught
            warnings.warn(f"Fail to print the load stats: {error}")

    def tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield ``(name, tensor)`` pairs of the selected tensors in readiness
        order, which can differ between ranks and between runs. Callable once,
        and not with ``row_ranges``, whose parts ``parts()`` yields.

        With ``copy=False`` the loader synchronizes only the device stream current
        at delivery before reusing the buffer: finish reads on other streams
        before taking the next tensor or leaving the context.
        """
        if self._row_ranges:
            raise RuntimeError("Unsupported row_ranges in tensors(), use parts() to get row offsets")
        for name, _, tensor in self.parts():
            yield name, tensor

    def _next_copy(self):
        module = device_module(self._device)
        stream = module.current_stream(self._device)
        if not self._pending_copies:
            # A consumer can retain outputs after the initial memory negotiation.
            free, _ = module.mem_get_info(self._device)
            fits = free >= COPY_BATCH_BYTES + self._aligned_maximum_tensor_size
            limit = buffer_sizing.ENTRIES_PER_BUFFER if fits else 1
            batch = self._native_loader.next_batch(self._plan, limit, COPY_BATCH_BYTES)
            self._borrowed_stream = stream
            copies = [(torch.from_dlpack(capsule).clone(), parts, stream) for _, capsule, parts in batch]
            stream.synchronize()
            for index, _, _ in batch:
                self._native_loader.release(index)
            self._borrowed_stream = None
            copies.reverse()
            self._pending_copies = copies
        entry, parts, copy_stream = self._pending_copies.pop()
        if stream != copy_stream:
            entry.record_stream(stream)
        return entry, parts

    def parts(self) -> Iterator[tuple[str, int, torch.Tensor]]:
        """Yield ``(name, first_row, tensor)`` like ``tensors()``, in its place.

        A tensor of ``row_ranges`` comes as several parts, in no order: each
        holds the rows of the range from ``first_row`` on that lie in one part
        of the tensor. A whole tensor comes once, with ``first_row`` 0.
        """
        if self._closed:
            raise RuntimeError("tensors() called after safe_open was closed")
        if self._iteration_started:
            raise RuntimeError("tensors() may be iterated only once")
        self._iteration_started = True
        while self._remaining_tensors:
            skipped = 0
            if self._pending_copies is not None:
                entry, parts = self._next_copy()
            else:
                entry_index, capsule, parts = self._native_loader.next(self._plan)
                entry = torch.from_dlpack(capsule)
                # A part can extend beyond this rank's row range.
                if len(parts) == 1:
                    _, _, begin, end, _, _ = parts[0]
                    if end - begin != entry.shape[0]:
                        entry, skipped = entry[begin:end], begin
                delivery_stream = device_module(self._device).current_stream(self._device)
                if self._copy:
                    # Copy the whole entry once to amortize the cost across tensors.
                    entry = entry.clone()
                    delivery_stream.synchronize()
                    self._native_loader.release(entry_index)
                else:
                    self._borrowed_stream = delivery_stream
            typed = {}
            for tensor_index, first_row, begin, _, shape, strides in parts:
                dtype = self._dtypes[tensor_index]
                elements = typed.get(dtype)
                if elements is None:
                    # A trailing tensor of a smaller dtype can leave a partial element.
                    whole = entry.shape[0] // dtype.itemsize * dtype.itemsize
                    elements = typed[dtype] = (entry if whole == entry.shape[0] else entry[:whole]).view(dtype)
                self._remaining_tensors -= 1
                yield (self._names[tensor_index], first_row,
                       torch.as_strided(elements, shape, strides,
                                        elements.storage_offset() + (begin - skipped) // dtype.itemsize))
                if self._closed:
                    raise RuntimeError("tensors() called after safe_open was closed")
            if not self._copy:
                delivery_stream.synchronize()
                self._native_loader.release(entry_index)
                self._borrowed_stream = None

    def load_stats(self) -> dict[str, int] | None:
        """What this rank's load measured, by name; ``None`` until the loader has closed. A failed load has it too.

        A name ends in its unit (``_ns``, ``_bytes``) or says what it counts. ``FUTURETENSOR_DEBUG=1`` prints them,
        with the settings in effect, as one line of JSON on stderr when a loader closes.
        """
        return self._load_stats

    def keys(self) -> list[str]:
        """All tensor names in file-offset order, independent of ``tensor_filter``."""
        return list(self._names)

    def checkpoint_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return the logical shapes in the file headers before filtering, row selection or F4 packing."""
        packed = SAFETENSORS_TO_TORCH_DTYPE.get("F4")
        shapes = {}
        for index, name in enumerate(self._names):
            shape = self._index.shape(index)
            if self._dtypes[index] is packed:
                shape[-1] *= 2
            shapes[name] = tuple(shape)
        return shapes

    def get_tensor_metadata(self, tensor_name: str) -> TensorSpec:
        """Return the dtype and shape of one tensor."""
        if self._tensor_indices is None:
            self._tensor_indices = {name: index for index, name in enumerate(self._names)}
        tensor_index = self._tensor_indices[tensor_name]
        return self._dtypes[tensor_index], torch.Size(self._index.shape(tensor_index))

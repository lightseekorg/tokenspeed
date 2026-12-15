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

"""Breakable CUDA graph capture for variable-shape (prefill / extend) forwards.

A *breakable* CUDA graph captures a forward as an ordered list of zero-arg
callables -- each is either a captured ``CUDAGraph.replay`` (a "graph segment")
or an eager Python function (a "break"). At designated break points (attention /
KV-cache ops, whose metadata is data-dependent and cannot be captured) the
current stream capture is ended, the op runs eagerly, and a fresh segment begins
capturing the remainder. Replay simply calls each segment in order.

This is the ``torch.compile``-free alternative to piecewise CUDA graphs. The
design is gratefully adapted from vLLM and SGLang, who pioneered the breakable
prefill graph: vLLM's ``BreakableCUDAGraphWrapper`` (the homogeneous segment-list
structure + the ``set_forward_context``/``get_forward_context`` ambient pattern we
mirror in :func:`active_forward`/:func:`current_forward_ctx`) and SGLang's
breakable prefill graph (the eager-copy output handoff at each break). Unlike a
full prefill graph, attention and request-shaped state updates stay eager, so
live lengths and cache addresses never enter a captured segment. A KV-cache
read or write in an eager break waits for its layer's Host load there; one a
captured segment makes (an attention prologue's KV write, an inline KDA
layer's state read) cannot hold that wait, so the capture notes the highest
layer each segment's accesses ask that wait for
(:meth:`BreakableCapture.wait_before_segment`) and
:meth:`BreakableCapture.replay` waits for it before replaying the segment.

Address-stability contract (the load-bearing invariant):

* All segments share one CUDA mempool, so graph-allocated intermediates keep
  stable device addresses across replays.
* The runner must copy live inputs into the *same* static input buffers used at
  capture before calling :meth:`BreakableCapture.replay`.
* Break-point outputs must land at the *same* address each replay. We achieve
  this by allocating a destination buffer in the captured segment (pool-pinned)
  and copying the eager op's result into it; the next segment reads that address.
"""

from __future__ import annotations

import dataclasses
import functools
import gc
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

import torch
from tokenspeed_kernel.ops.transform.weak_ref import weak_ref_tensor as _kernel_weak_ref
from tokenspeed_kernel.workspace import capture_session

from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

__all__ = [
    "BreakableCapture",
    "HandoffSlot",
    "active_forward",
    "break_here",
    "break_point",
    "capture_live_rows",
    "current_forward_ctx",
    "current_valid_rows",
    "is_breakable_capture_active",
    "run_eager",
    "scrub_padding_tail",
    "slice_to_real_tokens",
    "weak_ref_tensor",
]


# A leaf's shape, optional strides, dtype, device, and occurrence ordinal.
HandoffKey = tuple[
    tuple[int, ...], tuple[int, ...] | None, torch.dtype, torch.device, int
]
# Trailing shape, optional layout tag, dtype, device, and handoff ordinal.
HandoffSlot = tuple[
    tuple[int, ...], tuple[Any, ...] | None, torch.dtype, torch.device, int
]
BreakOutput = torch.Tensor | tuple["BreakOutput", ...] | None

# Ambient per-forward ctx; plain module state (one launch thread per rank).
_ambient_ctx: Any = None
# Real leading rows of the replay in progress; see current_valid_rows.
_replay_valid_rows: int | None = None
# A capture's live-row count outside padded replays: every row is real.
_ALL_ROWS = (1 << 31) - 1
# Row extent of the padded eager forward in progress; see eager_padded_forward.
_eager_padded_rows: int | None = None
# Inside a padded eager forward's break, nested breaks are plain calls, as in a
# replayed break.
_in_eager_padded_break = False


@contextmanager
def active_forward(ctx: Any) -> Generator[None]:
    """Publish ``ctx`` as the ambient forward context for the enclosed block.

    An eager break runs once at capture and again on every replay, and the args
    it closed over at capture are the *dummy* batch's, hence stale. Rather than
    thread the live context through ``replay()`` (which would conflate graph
    mechanics with forward semantics), the runner wraps capture and each replay
    in this, and breaks rebind their captured context arg to the ambient one by
    identity (see :func:`break_here`) -- so break bodies read live ``ctx``
    fields exactly like the eager path. Re-entrant (saves/restores the
    previous value).
    """
    global _ambient_ctx
    prev = _ambient_ctx
    _ambient_ctx = ctx
    try:
        yield
    finally:
        _ambient_ctx = prev


def current_forward_ctx() -> Any:
    """The ambient forward context, or ``None`` outside an :func:`active_forward`."""
    return _ambient_ctx


def current_valid_rows() -> int | None:
    """Real leading row count of the replay in progress, or ``None`` when unpadded.

    A padded-bucket replay hands every break ``bucket`` rows whose tail is filler.
    Breaks whose kernels are indexed by the live metadata's token count -- and so
    would read past the real batch -- narrow their token-shaped inputs to this
    prefix via :func:`slice_to_real_tokens`. ``None`` during capture and on the
    eager path, where the rows already are exactly the real ones, except under
    :func:`eager_padded_forward`.
    """
    return _replay_valid_rows


def _set_replay_valid_rows(valid_rows: int | None) -> None:
    global _replay_valid_rows
    _replay_valid_rows = valid_rows


@contextmanager
def eager_padded_forward(valid_rows: int, padded_rows: int) -> Generator[None]:
    """Run an eager forward over ``padded_rows`` rows under the padded-replay contract.

    The leading ``valid_rows`` rows are real and the tail is filler (zero
    embeddings, position 0, dummy KV slot), as in a padded bucket replay.
    Breaks narrow their inputs to :func:`current_valid_rows` exactly as they do
    at replay, and each break's output is landed back at ``padded_rows`` rows
    with a zero tail, as a replay's handoff buffer and scrub leave it, so the
    graph-side code between breaks sees the same rows either way.
    """
    global _eager_padded_rows, _in_eager_padded_break
    if not 0 < valid_rows <= padded_rows:
        raise ValueError(f"valid rows {valid_rows} outside (0, {padded_rows}]")
    if is_breakable_capture_active() or _replay_valid_rows is not None:
        raise RuntimeError("a padded eager forward cannot nest in a capture or replay")
    _set_replay_valid_rows(valid_rows)
    _eager_padded_rows = padded_rows
    try:
        yield
    finally:
        _set_replay_valid_rows(None)
        _eager_padded_rows = None
        _in_eager_padded_break = False


def _run_eager_padded_break(
    method: Callable, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> BreakOutput:
    """Run an outermost break of a padded eager forward and land its output."""
    global _in_eager_padded_break
    _in_eager_padded_break = True
    try:
        result = method(*args, **kwargs)
    finally:
        _in_eager_padded_break = False
    return _land_eager_padded(result)


def _land_eager_padded(result: BreakOutput) -> BreakOutput:
    """Land an eager break's output at the padded forward's rows, tail zeroed."""
    valid_rows = _replay_valid_rows
    padded_rows = _eager_padded_rows

    def land(leaf: torch.Tensor) -> torch.Tensor:
        if leaf.dim() == 0:
            return leaf
        if leaf.shape[0] == padded_rows:
            leaf[valid_rows:].zero_()
            return leaf
        if leaf.shape[0] != valid_rows:
            return leaf
        landed = leaf.new_zeros((padded_rows, *leaf.shape[1:]))
        landed[:valid_rows].copy_(leaf)
        return landed

    return _map_output(land, result)


def weak_ref_tensor(t: Any) -> Any:
    """Reference a replayed tensor without pinning its graph-pool block.

    CUDA tensors are wrapped in a non-owning view (``tokenspeed_kernel``
    ``ops.transform.weak_ref``) so captures can release their pool blocks and graph
    memory stays ~peak-live instead of scaling with the bucket sum. Safe when
    the aliased memory is owned elsewhere for the graph's lifetime (static
    input buffers, weights) or is rewritten by the captured segment before the
    consumer reads it on every replay (replay is stream-ordered). Non-tensors
    and CPU tensors pass through.
    """
    if isinstance(t, torch.Tensor) and t.is_cuda:
        return _kernel_weak_ref(t)
    return t


def _weak_ref_arg(a: Any) -> Any:
    """Hold break arg ``a`` without pinning its graph-pool blocks.

    A CUDA tensor becomes a :func:`weak_ref_tensor` view. A frozen dataclass
    (MLA's ``MLAPrologueOutput``, KDA's ``KdaOutputNorm``) becomes a copy with
    each tensor field so viewed and every other field kept as is, like a loose
    scalar arg; the copy is built field by field, without running the class's
    ``__init__``, since this happens during capture. Anything else is returned
    as is, so tuples, lists and mutable dataclasses keep holding their tensors.
    """
    if (
        dataclasses.is_dataclass(a)
        and not isinstance(a, type)
        and a.__dataclass_params__.frozen
    ):
        held = object.__new__(type(a))
        for f in dataclasses.fields(a):
            v = getattr(a, f.name)
            if isinstance(v, torch.Tensor):
                v = weak_ref_tensor(v)
            object.__setattr__(held, f.name, v)
        return held
    return weak_ref_tensor(a)


class BreakableCapture:
    """Context manager that captures a breakable graph.

    Usage::

        cap = BreakableCapture(pool=shared_pool, memory_saver_adapter=adapter)
        with cap:
            model_forward(...)        # attention calls hit break_here()
        # later, after copying live inputs into the static buffers:
        cap.replay()

    Args:
        pool: An optional CUDA mempool id (as returned by
            ``torch.cuda.graph_pool_handle()`` or ``CUDAGraph.pool()``) shared by
            all segments. If ``None``, the first segment allocates a fresh pool
            and the rest reuse it.
        stream: An optional dedicated capture stream. CUDA forbids stream capture
            on the default stream; if ``None``, a single class-level side stream is
            (lazily) created and SHARED by all captures. Sharing one capture stream
            is load-bearing for memory: the caching allocator's pool blocks are
            stream-keyed, so captures on different streams can never reuse each
            other's freed blocks -- a fresh stream per capture makes graph-pool
            memory grow with the SUM of bucket sizes instead of the max (measured:
            2478MB -> 564MB for buckets [8192,4096,2048,1024] on the repro). This
            mirrors ``torch.cuda.graph``'s shared ``default_capture_stream`` and
            its documented "pass the same stream for effective memory sharing".
        handoff_storage: An optional handoff storage map shared with captures that
            never replay while this one's handoffs are live; see ``_handoff_view``.
        memory_saver_adapter: The executor's allocation owner, when captures must
            survive memory release. Handoffs retain CPU-backed storage while
            segment scratch follows the discardable ``cuda_graph`` region.
            Standalone captures without a lifecycle owner use Torch allocation.
        run_segments_while_capturing: Whether each segment runs once as soon
            as it is captured, before the break that follows it (default
            False). A capture records a segment's kernels without running
            them, so without this a break that runs during the capture reads
            whatever the pool held for the tensors the segment computes, and
            one that indexes with such a tensor can fault. Replays are
            unaffected. The drafter's extend captures need it: their breaks
            index with the top-k rows the narrowing gathers and with positions
            a captured step advances.
        live_rows: Whether the capture keeps a device count of a replay's
            real leading rows for its segments' kernels (see
            :func:`capture_live_rows`); once a kernel took it, every replay
            writes it first.
    """

    _active: BreakableCapture | None = None
    _default_capture_stream: torch.cuda.Stream | None = None
    # Without ``live_rows`` a capture keeps no count.
    live_rows: torch.Tensor | None = None
    _live_rows_taken = False

    def __init__(
        self,
        pool: Any | None = None,
        stream: torch.cuda.Stream | None = None,
        handoff_storage: dict[HandoffSlot, torch.Tensor] | None = None,
        *,
        run_segments_while_capturing: bool = False,
        memory_saver_adapter: TorchMemorySaverAdapter,
        live_rows: bool = False,
    ) -> None:
        self.pool = pool
        self.memory_saver_adapter = memory_saver_adapter
        self._run_segments_while_capturing = run_segments_while_capturing
        if live_rows:
            # One int32 outside the graph pool: the real row count of the
            # replay in progress, or _ALL_ROWS (capture, unpadded replays).
            self.live_rows = torch.full(
                (1,), _ALL_ROWS, dtype=torch.int32, device="cuda"
            )
        self.segments: list[Callable[[], Any]] = []
        # Per entry of ``segments``, the (wait, layer) calls a replay makes
        # before it: a captured segment's cache accesses hold no layerwise
        # Host-load wait, so the capture notes the highest layer each segment
        # asks each wait for (see wait_before_segment); breaks wait themselves.
        self.segment_waits: list[tuple[tuple[Callable[[int], None], int], ...]] = []
        self._current_waits: dict[Callable[[int], None], int] = {}
        self._current_graph: torch.cuda.CUDAGraph | None = None
        self._graph_context: AbstractContextManager | None = None
        self._capturing = False
        if stream is None:
            if BreakableCapture._default_capture_stream is None:
                BreakableCapture._default_capture_stream = torch.cuda.Stream()
            stream = BreakableCapture._default_capture_stream
        self._stream = stream
        self._stream_ctx: Any | None = None
        # Kernel state the segments' launches need zeroed; it lives as long as
        # this capture, which holds the segments.
        self._capture_session: AbstractContextManager[None] | None = None
        # Break-output handoff buffers keyed by (shape, dtype, device); see break_point.
        self._handoff: dict[HandoffKey, torch.Tensor] = {}
        self._handoff_storage: dict[HandoffSlot, torch.Tensor] = (
            {} if handoff_storage is None else handoff_storage
        )

    @property
    def stream(self) -> torch.cuda.Stream:
        """The stream used for warmup and capture."""
        return self._stream

    @classmethod
    def current(cls) -> BreakableCapture | None:
        return cls._active

    # -- capture lifecycle -------------------------------------------------

    def __enter__(self) -> BreakableCapture:
        if BreakableCapture.current() is not None:
            raise RuntimeError("Nested BreakableCapture is not supported.")
        # A GC run during capture invalidates it: destructors of collected
        # CUDA graphs call reset, which is illegal while a stream is capturing.
        # Clear pending garbage, then keep automatic GC off for the whole
        # capture window (restored in __exit__).
        gc.collect()
        self._gc_was_enabled = gc.isenabled()
        gc.disable()
        # The capture stream must observe prior entry-stream work (warmup, buffers).
        self._stream.wait_stream(torch.cuda.current_stream())
        self._stream_ctx = torch.cuda.stream(self._stream)
        self._stream_ctx.__enter__()
        BreakableCapture._active = self
        self._capture_session = capture_session(self)
        self._capture_session.__enter__()
        self._begin_segment()
        return self

    def __exit__(self, *exc: object) -> bool:
        try:
            self._end_segment()
        finally:
            if self._capture_session is not None:
                self._capture_session.__exit__(*exc)
                self._capture_session = None
            BreakableCapture._active = None
            if self._stream_ctx is not None:
                self._stream_ctx.__exit__(*exc)
                self._stream_ctx = None
            # Eager breaks ran on the side stream; entry stream must observe them.
            torch.cuda.current_stream().wait_stream(self._stream)
            if self._gc_was_enabled:
                gc.enable()
        return False

    def _begin_segment(self) -> None:
        assert not self._capturing
        graph = torch.cuda.CUDAGraph()
        # No segment is capturing here: the saver's public context may collect
        # garbage or synchronize before entering its tagged graph pool.
        # Thread-local capture: CUDA calls on other threads, such as the pinned
        # Host allocator's background event queries
        # (pinned_use_background_threads), must not invalidate the segment.
        self._graph_context = self.memory_saver_adapter.capture_segment(
            graph,
            pool=self.pool,
            stream=self._stream,
            tag="cuda_graph",
            capture_error_mode="thread_local",
        )
        self._graph_context.__enter__()
        self._current_graph = graph
        self._current_waits = {}
        self._capturing = True

    def _end_segment(self) -> None:
        if not self._capturing:
            return
        assert self._current_graph is not None
        assert self._graph_context is not None
        self._graph_context.__exit__(None, None, None)
        self._graph_context = None
        self.segments.append(self._current_graph.replay)
        self.segment_waits.append(tuple(self._current_waits.items()))
        # All segments share one pool so intermediate addresses stay stable.
        if self.pool is None:
            self.pool = self._current_graph.pool()
        self._current_graph = None
        self._capturing = False

    def add_eager(self, fn: Callable[[], Any]) -> Any:
        """End the current segment, run ``fn`` eagerly, record it, start a new one.

        ``fn`` is a zero-arg callable that performs the break-point op and writes
        its result into a stable (pool-pinned) address. It is stored verbatim and
        re-invoked on every :meth:`replay`.
        """
        assert self._capturing, "add_eager called outside an active capture"
        self._end_segment()
        if self._run_segments_while_capturing:
            # The segment just captured recorded its kernels without running them.
            self.segments[-1]()
        result = fn()
        self.segments.append(fn)
        self.segment_waits.append(())
        self._begin_segment()
        return result

    def wait_before_segment(self, wait: Callable[[int], None], layer: int) -> None:
        """Make every replay call ``wait(layer)`` before the segment being captured.

        ``wait``'s layers must complete in order (a layerwise Host-load
        wait): the segment keeps only the highest layer noted per wait.
        """
        assert self._capturing, "wait_before_segment called outside a segment"
        self._current_waits[wait] = max(layer, self._current_waits.get(wait, layer))

    # -- replay ------------------------------------------------------------

    def replay(
        self, valid_rows: int | None = None, *, noted_waits_done: bool = False
    ) -> None:
        """Replay all segments in order, each behind the waits its capture noted.

        Breaks read the live forward context from the ambient :func:`active_forward`
        scope (the runner wraps replay in it).

        Args:
            valid_rows: Number of valid leading rows in a padded replay. After
                each eager break, handoff rows beyond this prefix are cleared
                before the following graph segment consumes them. ``None``
                leaves handoff buffers unchanged.
            noted_waits_done: The current stream has already waited for
                everything the noted waits wait for (a prefill graph's wait
                for the whole Host load), so the replay skips them.
        """
        if self._live_rows_taken:
            self.live_rows.fill_(_ALL_ROWS if valid_rows is None else valid_rows)
        previous_valid_rows = _replay_valid_rows
        _set_replay_valid_rows(valid_rows)
        try:
            for waits, run in zip(self.segment_waits, self.segments, strict=True):
                if not noted_waits_done:
                    for wait, layer in waits:
                        wait(layer)
                run()
        finally:
            _set_replay_valid_rows(previous_valid_rows)

    @property
    def num_segments(self) -> int:
        return len(self.segments)


def is_breakable_capture_active() -> bool:
    """True while a :class:`BreakableCapture` is open AND currently capturing."""
    cap = BreakableCapture.current()
    return cap is not None and cap._capturing


def capture_live_rows() -> torch.Tensor | None:
    """The capturing segment's device count of real leading rows, or ``None``.

    A capture made with ``live_rows`` keeps one int32; once taken here, every
    replay sets it to the replay's real row count (past every row when
    unpadded) before the first segment, so a captured kernel can store the
    zero results of the filler rows past it without reading them. ``None``
    off a capture and in captures without the count.
    """
    cap = BreakableCapture.current()
    if cap is None or not cap._capturing or cap.live_rows is None:
        return None
    cap._live_rows_taken = True
    return cap.live_rows


def run_eager(fn: Callable[[], Any]) -> Any:
    """Call ``fn()``; under a breakable capture, also on every replay.

    For a side-effecting step whose effect a captured segment cannot carry:
    one that updates host-side state later breaks read (a backend's published
    write window, a per-forward memo), or whose device writes land at
    addresses that host state picks per forward. Under a capture the current
    segment ends, ``fn`` runs and is recorded as a break, and the next segment
    starts; :meth:`BreakableCapture.replay` re-invokes it in order. ``fn``
    binds its arguments at capture time, so a tensor it reads must keep its
    address across replays (a static buffer, or a graph tensor the closure
    holds and an earlier segment rewrites). Outside a capture -- eager, or a
    plain ``torch.cuda.graph`` capture -- it is a direct call.

    Returns:
        ``fn``'s result from this call.
    """
    cap = BreakableCapture.current()
    if cap is None or not cap._capturing:
        return fn()
    return cap.add_eager(fn)


def _record_break(
    cap: BreakableCapture,
    fn: Callable[..., BreakOutput],
    resolve_dst: Callable[[BreakOutput], BreakOutput],
    args: tuple,
    kwargs: dict,
) -> BreakOutput:
    """Record ``fn(*args, **kwargs)`` as an eager break on ``cap`` (the one closure
    builder shared by :func:`break_here` and :func:`break_point`).

    Args/kwargs are bound once at capture time, with two live exceptions: (1) CUDA
    tensor args, bare or as the tensor fields of a frozen dataclass, carry live
    values at replay because their addresses are stable: storage owned elsewhere
    (the static input buffers, weights) or graph-pool intermediates the captured
    segment rewrites before the break on every replay. The closure holds them as
    non-owning views (:func:`_weak_ref_arg`), so later segments and later captures
    sharing the pool reuse their blocks; ``fn`` must finish reading them before it
    returns and keep none of them. (2) The
    per-forward ``ForwardContext`` is rebound by identity to the live ambient
    context each replay (see :func:`active_forward`), so ``fn`` may read live
    ``ctx`` fields exactly like the eager path. **Other (loose) non-tensor scalars
    are frozen** to their capture-time value -- route per-request quantities
    through ``ctx`` / ``forward_*_metadata`` rather than a bare scalar arg.

    ``resolve_dst(result)`` maps the break's first output to its stable handoff
    buffer; it is called once (on the capture-time invocation) and the buffer is
    reused verbatim on every replay, where the (possibly shorter, see
    :func:`_land_in`) live result is copied into it.
    """
    # Capture-time ambient ctx (the dummy batch's), rebound live at replay; it
    # is kept as is so the identity check below still finds it.
    captured_ctx = current_forward_ctx()

    def hold(a: Any) -> Any:
        return a if a is captured_ctx else _weak_ref_arg(a)

    weak_args = tuple(hold(a) for a in args)
    weak_kwargs = {k: hold(v) for k, v in kwargs.items()}
    state: dict[str, BreakOutput] = {}

    def replay_fn() -> BreakOutput:
        live_ctx = current_forward_ctx()

        def sub(a: Any) -> Any:
            return live_ctx if a is captured_ctx else a

        result = fn(
            *(sub(a) for a in weak_args),
            **{k: sub(v) for k, v in weak_kwargs.items()},
        )
        if "dst" not in state:
            state["dst"] = resolve_dst(result)
        dst = state["dst"]
        _land_in(dst, result)
        if _replay_valid_rows is not None:
            scrub_padding_tail(_replay_valid_rows, dst)
        return dst

    return cap.add_eager(replay_fn)


def _leaf_strides(leaf: torch.Tensor) -> tuple[int, ...] | None:
    """Returns explicit strides for non-contiguous leaves, or None."""
    return None if leaf.is_contiguous() else tuple(leaf.stride())


def _slot_layout(
    shape: tuple[int, ...], strides: tuple[int, ...] | None
) -> tuple[Any, ...] | None:
    """Normalizes layout identity so aligned MN-major scales share slots."""
    if strides is None:
        return None
    if shape and len(strides) == len(shape) and strides[0] == 1 and len(shape) >= 2:
        tail_strides = [st for dim, st in zip(shape[1:], strides[1:]) if dim > 1]
        if tail_strides:
            base = min(tail_strides)
            if (
                base >= shape[0]
                and base > 0
                and all(st % base == 0 for st in strides[1:])
            ):
                return ("mn_major", tuple(st // base for st in strides[1:]))
    return ("strided", strides)


def _strided_storage_numel(shape: tuple[int, ...], strides: tuple[int, ...]) -> int:
    """Minimum flat element span backing ``(shape, strides)``."""
    if any(dim == 0 for dim in shape):
        return 0
    return sum((dim - 1) * st for dim, st in zip(shape, strides)) + 1


def _handoff_view(cap: BreakableCapture, key: HandoffKey) -> torch.Tensor:
    """Leading rows (or flat strided span) of the shared slot for ``key``.

    The slot is the trailing shape, layout tag, dtype, and device plus how many
    of this capture's handoffs already have them, so distinct shapes or layouts
    (contiguous vs MN-major TMA-aligned FP8 scales) stay in distinct storage.
    Storage too short for ``key`` is replaced; captures holding old storage
    keep it alive.
    """
    shape, strides, dtype, device, _ = key
    if not shape:
        with cap.memory_saver_adapter.named_region("workspace"):
            return torch.empty(shape, dtype=dtype, device=device)
    layout = _slot_layout(shape, strides)
    trailing = (shape[1:], layout, dtype, device)
    rank = sum(
        1
        for s, st, d, v, _ in cap._handoff
        if s and (s[1:], _slot_layout(s, st), d, v) == trailing
    )
    slot = (*trailing, rank)
    storage = cap._handoff_storage.get(slot)
    if strides is None:
        if storage is None or storage.shape[0] < shape[0]:
            with cap.memory_saver_adapter.named_region("workspace"):
                storage = cap._handoff_storage[slot] = torch.empty(
                    shape, dtype=dtype, device=device
                )
        return storage[: shape[0]]
    needed = _strided_storage_numel(shape, strides)
    if storage is None or storage.numel() < needed:
        # Zero-init once so TMA alignment gaps beyond shape[0] never hold NaNs.
        with cap.memory_saver_adapter.named_region("workspace"):
            storage = cap._handoff_storage[slot] = torch.zeros(
                needed, dtype=dtype, device=device
            )
    return storage[:needed].as_strided(shape, strides)


def break_here(
    fn: Callable[..., BreakOutput],
    dst: BreakOutput,
    *args: Any,
    **kwargs: Any,
) -> BreakOutput:
    """Run ``fn(*args, **kwargs)`` as an eager break, landing its result in ``dst``.

    The low-level explicit-destination primitive underneath :func:`break_point`
    (which is the decorator every model actually uses -- prefer it; this exists
    for callers that must control the handoff buffer's placement themselves, e.g.
    a pool-pinned ``dst`` allocated in the current captured segment, and for
    exercising the break mechanics directly in unit tests).

    ``dst`` must have a replay-stable address (pool-pinned or persistently owned).
    At capture and on every replay, ``fn`` runs eagerly and its result is copied
    into ``dst`` (unless ``fn`` already wrote ``dst`` in place and returned it);
    the following graph segment reads ``dst``. Outside an active capture this is
    a transparent pass-through. Argument binding/freezing semantics are those of
    :func:`_record_break`.

    Returns:
        ``dst`` (the stable handoff buffer).
    """
    cap = BreakableCapture.current()
    if cap is None or not cap._capturing:
        _land_in(dst, fn(*args, **kwargs))
        return dst
    weak_dst = _map_output(weak_ref_tensor, dst)
    return _record_break(cap, fn, lambda _result: weak_dst, args, kwargs)


def break_point(method: Callable | None = None) -> Callable:
    """Mark a sequence-mixing method as an eager breakable-graph break point.

    Decorate a sequence-mixing method (attention / MLA / linear-mixer / sparse
    indexer ``forward``) and it runs as an eager break under a breakable capture --
    the surrounding token-shaped compute (norms, MoE, projections, collectives) is
    captured around it automatically, while everything inside the method stays
    eager -- or a direct call when not capturing (inside
    :func:`eager_padded_forward`, one whose output lands at the padded rows). This
    is the one decorator every model uses to mark a break. Use it bare:
    ``@break_point``.

    The handoff buffer's shape/dtype/device are **inferred from the method's actual
    output** at capture time (the break runs during capture regardless), so no
    output spec is needed -- it works uniformly for breaks whose output matches no
    input (MLA: ``[tokens, heads*v_head_dim]`` vs ``q``'s ``[tokens, heads*qk_head_dim]``)
    and for one wrapper that returns different shapes per call (e.g. hybrid full-attn
    q-shaped vs GDN z-shaped). Plain tuples may nest tensor and None outputs;
    their structure is fixed at capture. Same-shaped leaves of one tuple own
    independent buffers. Buffers live in a per-capture shape-keyed cache
    (:attr:`BreakableCapture._handoff`), shared across same-shape breaks. That
    sharing relies on break outputs having strictly sequential lifetimes -- break
    K's output is consumed by K's following segment before break K+1 runs (true
    for transformer topology, where attention output feeds the adjacent
    o-proj/residual). A model whose break output is read by a LATER segment must
    not share its shape with an intervening break, or replay silently corrupts.

    Inside the method ``ctx`` is live (rebound by identity at replay), so write the
    body exactly like the eager path. Loose non-tensor scalar args are frozen to
    their capture-time value -- route per-request quantities through ``ctx`` / metadata.
    Tensor args, bare or as the tensor fields of a frozen dataclass (e.g.
    ``MLAPrologueOutput``), are held without owning their memory (see
    :func:`_record_break`): finish reading them before the method returns and keep
    none of them for a later break.
    The decorator never skips the method: 0-row / idle batches remain each decorated
    model method's own explicit guard, on the eager path and under capture alike.
    """

    def decorator(method: Callable) -> Callable:
        @functools.wraps(method)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Off the capture path a direct call (no 0-row skipping here), except the
            # outermost break of an eager_padded_forward, whose output it lands.
            if not is_breakable_capture_active():
                if _eager_padded_rows is None or _in_eager_padded_break:
                    return method(*args, **kwargs)
                return _run_eager_padded_break(method, args, kwargs)
            cap = BreakableCapture.current()

            def resolve_dst(result: BreakOutput) -> BreakOutput:
                occurrences: dict[
                    tuple[
                        tuple[int, ...],
                        tuple[int, ...] | None,
                        torch.dtype,
                        torch.device,
                    ],
                    int,
                ] = {}

                def resolve_leaf(leaf: torch.Tensor) -> torch.Tensor:
                    # Handoff buffer inferred from capture shape and layout.
                    shape_key = (
                        tuple(leaf.shape),
                        _leaf_strides(leaf),
                        leaf.dtype,
                        leaf.device,
                    )
                    occurrence = occurrences.get(shape_key, 0)
                    occurrences[shape_key] = occurrence + 1
                    key = (*shape_key, occurrence)
                    dst = cap._handoff.get(key)
                    if dst is None:
                        dst = cap._handoff[key] = _handoff_view(cap, key)
                    return dst

                return _map_output(resolve_leaf, result)

            return _record_break(cap, method, resolve_dst, args, kwargs)

        return wrapper

    return decorator(method) if method is not None else decorator


# -- padded-input helpers (the two strategies of the prefill padding contract) --


def scrub_padding_tail(num_real_tokens: int, *tensors: BreakOutput) -> None:
    """Zero the padded tail rows ``[num_real_tokens:]`` of token-shaped tensors in place.

    Under a padded-bucket replay, an eager break receives ``bucket`` rows whose
    tail holds garbage (it grows across layers and can overflow to NaN through
    projections / FP8 quantize). Zeroing suits breaks whose kernel honors the
    live cu-seqlens but whose surrounding ops (varlen attention read, recurrent
    scan writeback, FP8 quantize) would otherwise touch the garbage rows. Pass
    the real token count from the live metadata's CPU mirror (sync-free on the
    launch thread); a no-op on unpadded forwards, and ``None`` tensors are
    skipped.
    """
    for t in tensors:
        if type(t) is tuple:
            scrub_padding_tail(num_real_tokens, *t)
        elif t is not None and t.ndim > 0 and num_real_tokens < t.shape[0]:
            t[num_real_tokens:].zero_()


def slice_to_real_tokens(num_real_tokens: int, *tensors: torch.Tensor | None):
    """Return ``tensors`` (in order) each sliced to the real leading rows ``[:num_real_tokens]``.

    The slice-strategy counterpart to :func:`scrub_padding_tail`, for coarse breaks whose
    kernel asserts the input row count equals the live metadata token count (e.g. DSA
    sparse attention). A tensor already the right length (or ``None``) is returned
    unchanged.
    """
    return tuple(
        t[:num_real_tokens] if (t is not None and num_real_tokens < t.shape[0]) else t
        for t in tensors
    )


def _map_output(
    fn: Callable[[torch.Tensor], torch.Tensor], result: BreakOutput
) -> BreakOutput:
    """Map tensor leaves while preserving plain tuple and optional output structure."""
    if isinstance(result, torch.Tensor):
        return fn(result)
    if type(result) is tuple:
        return tuple(_map_output(fn, leaf) for leaf in result)
    if result is None:
        return None
    raise TypeError("Break outputs must be tensors, plain tuples, or None")


def _matching_output_leaves(
    dst: BreakOutput, result: BreakOutput
) -> Generator[tuple[torch.Tensor, torch.Tensor]]:
    """Validate the captured output contract before copying any tensor leaves."""
    if type(dst) is tuple:
        if type(result) is not tuple or len(result) != len(dst):
            raise ValueError("Break output structure changed after capture")
        for destination, leaf in zip(dst, result, strict=True):
            yield from _matching_output_leaves(destination, leaf)
        return
    if dst is None and result is None:
        return
    if not isinstance(dst, torch.Tensor) or not isinstance(result, torch.Tensor):
        raise ValueError("Break output structure changed after capture")
    if (
        result.dtype != dst.dtype
        or result.device != dst.device
        or result.ndim != dst.ndim
        or result.shape[1:] != dst.shape[1:]
        or (result.ndim > 0 and result.shape[0] > dst.shape[0])
    ):
        raise ValueError("Break output shape, dtype, or device changed after capture")
    yield dst, result


def _land_in(dst: BreakOutput, result: BreakOutput) -> None:
    """Copy ``result`` into ``dst`` at a stable address.

    ``dst`` is the (possibly token-padded) handoff buffer the next graph segment
    reads. ``result`` may cover only the real (unpadded) leading rows -- e.g. a
    varlen attention kernel writes only ``sum(cu_seqlens_q)`` rows -- so we copy
    into the matching leading slice. Padded rows are otherwise left as-is;
    :meth:`BreakableCapture.replay` clears them before the following graph segment
    when it is given the valid prefix length. No-op when the op already wrote
    ``dst`` in place.
    """
    if type(dst) is tuple:
        _land_tuple(dst, result)
        return
    if result is dst:
        return
    if result.shape == dst.shape:
        dst.copy_(result)
    else:
        dst.narrow(0, 0, result.shape[0]).copy_(result)


def _land_tuple(dst: tuple[BreakOutput, ...], result: BreakOutput) -> None:
    """Land a tuple result leaf by leaf once every leaf matches the captured
    structure; a result view aliasing another leaf's handoff is cloned first."""
    pairs = list(_matching_output_leaves(dst, result))
    sources = [
        (
            source.clone()
            if any(
                source.untyped_storage().data_ptr()
                == other.untyped_storage().data_ptr()
                for other, _ in pairs
                if other is not destination
            )
            else source
        )
        for destination, source in pairs
    ]
    for (destination, _), source in zip(pairs, sources, strict=True):
        _land_in(destination, source)

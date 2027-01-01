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

"""Full garbage collections of a rank's data plane, out of the way of serving.

The control plane runs in Rust (``ts-host``); the rank's interpreter runs
the data plane, and startup leaves millions of long-lived Python objects
there: imported modules, the model's modules and parameters, captured graphs,
kernel and compile caches. A full (generation 2) collection walks all of
them, which takes hundreds of milliseconds while holding the GIL, so the
forward thread stops launching and the control thread's completion queries
wait. CPython starts one whenever enough objects have survived the young
generations -- on each rank at its own moment. Every round waits on the whole
parallel group, so each rank's pause stalls every rank.

``freeze_startup_heap`` runs once, at the end of startup. It moves the startup
objects into the permanent generation (``gc.freeze``), which no collection
walks, and raises the generation-2 threshold far enough that CPython does not
start full collections by itself while the data plane runs its own.
``GcHooks`` makes one due every ``FULL_COLLECTION_INTERVAL`` forwarded rounds
and runs it on the forward thread in the next round with a prefill, so that it
does not interrupt a running decode. An engine that never prefills, the decode
role of a disaggregated deployment, runs it as soon as it is due. Both the count
and the prefill are the same on every rank, so all ranks collect in the same
round, and each collection walks only the objects serving keeps alive. The young
generations keep their automatic collections.
"""

from __future__ import annotations

import gc
import logging
from contextlib import contextmanager
from contextvars import ContextVar

__all__ = [
    "FULL_COLLECTION_INTERVAL",
    "GcHooks",
    "freeze_startup_heap",
    "freeze_gc",
    "keep_capture_heap_frozen",
]

logger = logging.getLogger(__name__)

# Forwarded rounds until the next full collection is due: about 15 s of decoding
# at a 15 ms step; longer on an EPD encode rank, whose vision-tower batches take
# longer. With the startup objects frozen, one collection walks only what
# serving keeps alive in Python: each admitted request's sampling parameters,
# stop criteria and multimodal inputs. Its tokens live in the Rust control
# plane, so the walk does not grow with the requests' lengths.
FULL_COLLECTION_INTERVAL = 1024

# Intervals after which an engine that prefills collects even without a prefill.
# What a collection frees comes mostly from admitted requests, and each of them
# brings a prefill, so little piles up while none arrives.
_MAX_INTERVALS_WITHOUT_PREFILL = 8

# The generation-2 threshold while serving: how many generation-1 collections
# CPython lets pass before it starts a full collection (10 by default). The
# hooks' collections reset that count long before it gets here; this bound only
# matters for a process that keeps allocating without forwarding.
_SERVING_GEN2_THRESHOLD = 10_000


def freeze_startup_heap() -> None:
    """End startup for the garbage collector; call once, before serving.

    Collects first, so that no startup garbage is frozen, then freezes what
    is left and leaves full collections to ``GcHooks``.
    """
    gc.collect()
    gc.freeze()
    threshold0, threshold1, _ = gc.get_threshold()
    gc.set_threshold(threshold0, threshold1, _SERVING_GEN2_THRESHOLD)
    logger.info(
        f"Froze {gc.get_freeze_count():d} startup objects out of garbage "
        "collection; full collections now run between rounds"
    )


# On a reload, capture hands the frozen heap directly back to serving.
# Ordinary startup still unfreezes it between the probe and final capture.
_keep_frozen = ContextVar("keep_capture_heap_frozen", default=False)


@contextmanager
def keep_capture_heap_frozen():
    """Let the final serving collection walk only what capture created."""
    token = _keep_frozen.set(True)
    try:
        yield
    finally:
        _keep_frozen.reset(token)


@contextmanager
def freeze_gc(enable_cudagraph_gc: bool):
    """
    Optimize garbage collection during CUDA graph capture.
    Clean up, then freeze all remaining objects from being included
    in future collections if GC is disabled during capture.
    """
    gc.collect()
    should_freeze = not enable_cudagraph_gc
    if should_freeze:
        gc.freeze()
    try:
        yield
    finally:
        if should_freeze:
            if not _keep_frozen.get():
                gc.unfreeze()
            gc.collect()


class GcHooks:
    """Runs a full garbage collection about every N forwarded rounds.

    Self-contained: it depends only on its arguments. The data plane calls
    ``note_round`` on the forward thread with flags that are the same on
    every rank, so every rank collects in the same round: a language-model
    rank after it launches each round's forward (a real or a DP-idle one, as
    the expert rebalance counts), an EPD encode rank after each vision-tower
    batch, which every rank of its group forms alike.
    """

    def __init__(
        self, *, full_collection_interval: int, wait_for_prefill: bool
    ) -> None:
        """
        Args:
            full_collection_interval: Forwarded rounds until a collection is due.
            wait_for_prefill: Whether a due collection waits for a round with
                a prefill. False on an engine that never prefills: requests
                still arrive there, by remote admission.
        """
        if full_collection_interval < 1:
            raise ValueError(
                f"full_collection_interval must be positive, got "
                f"{full_collection_interval:d}"
            )
        self._full_collection_interval = full_collection_interval
        self._max_rounds = full_collection_interval * (
            _MAX_INTERVALS_WITHOUT_PREFILL if wait_for_prefill else 1
        )
        self._rounds_since_collection = 0

    def note_round(self, *, forwarded: bool, prefilled: bool) -> None:
        """Count a round that forwarded; run a due collection behind a prefill.

        Args:
            forwarded: Whether any rank forwarded a batch this round.
            prefilled: Whether any rank's batch had a prefill row. The
                collection then overlaps the prefill on the device. It can
                delay that request's first token, and the tokens of a step
                still in flight, by at most its own length.
        """
        if not forwarded:
            return
        self._rounds_since_collection += 1
        due = self._full_collection_interval if prefilled else self._max_rounds
        if self._rounds_since_collection >= due:
            gc.collect()
            self._rounds_since_collection = 0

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

"""Development: bring edited forward code into every serving rank in lockstep, then warm its kernels and recapture the graphs."""

from __future__ import annotations

import gc
import hashlib
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import psutil
import torch.distributed as dist
from tokenspeed_kernel.compile_monitor import (
    compile_stats,
    mark_serving,
    reopen_startup,
)
from tokenspeed_kernel.hot_reload import (
    ModuleSource,
    ReloadReport,
    SourceTracker,
    dependent_modules,
    reload_modules,
)

from tokenspeed.runtime.engine.gc_hooks import freeze_startup_heap
from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.common import maybe_inference_mode

logger = get_colorful_logger(__name__)

# Packages a reload re-executes: the code one forward runs.
RELOADABLE_PACKAGES = (
    "tokenspeed.runtime.models",
    "tokenspeed.runtime.layers",
    "tokenspeed.runtime.moe",
    "tokenspeed.runtime.sampling",
    "tokenspeed_kernel.ops",
    "tokenspeed_kernel.thirdparty",
)
# Packages watched for edits; an edited module outside RELOADABLE_PACKAGES needs a restart.
TRACKED_PACKAGES = ("tokenspeed.runtime", "tokenspeed_kernel")


def _reloadable(name: str) -> bool:
    return any(
        name == package or name.startswith(f"{package}.")
        for package in RELOADABLE_PACKAGES
    )


def _digest(text: bytes) -> str:
    return hashlib.sha256(text).hexdigest()


@dataclass(frozen=True)
class ReloadPlan:
    """What every rank re-executes, as the planning rank read it."""

    sources: list[ModuleSource]
    changed: list[str]
    restart_required: list[str]
    refusal: str | None = None
    # With keep_previous: the sources are the code of the version kept beside the serving one, so serve it again instead of reloading.
    switch: bool = False
    # With keep_previous: the sources are the code the serving version runs, so the kept version stays.
    unchanged: bool = False


class ForwardGraphs(Protocol):
    """The executor's captured graphs, as a reload replaces them."""

    def recapture(self) -> None:
        """Drop the graphs and capture them again from the current code."""

    def detach(self) -> object:
        """Take the graphs out of service, keeping them and their memory pool alive; none serve until attach()."""

    def capture(self) -> None:
        """Capture the current code's graphs into the pool that detached graphs share."""

    def attach(self, graphs: object) -> None:
        """Serve ``graphs`` that detach() returned, dropping the graphs attached now, if any."""

    def moved(self, graphs: object) -> str | None:
        """Why detached ``graphs`` read other metadata tensors than the attached graphs do, or None when they read the same."""


@dataclass
class _Kept:
    """The version a reload replaced, with its graphs, while the next version serves."""

    graphs: object
    # Puts this version's definitions back on the objects the reload between the two versions changed.
    restore: Callable[[], None]
    # Records the serving version of those objects, as the closure that puts it back.
    record: Callable[[], Callable[[], None]]
    # On the planning rank, the digest of every forward module's source this version runs; None elsewhere.
    sources: dict[str, str] | None


class ForwardReloader:
    """Reloads edited forward code on every rank in the same order and recaptures the graphs, restoring the old code on failure.

    With ``keep_previous``, a reload captures the new graphs beside the serving
    ones and keeps those, with the definitions they ran, as the previous
    version. A failed capture then leaves the old graphs serving without a
    recapture, and a later reload whose sources are the previous version's
    switches back to it: no module re-executes, no kernel warms, no graph is
    captured.
    """

    def __init__(
        self,
        *,
        group: dist.ProcessGroup | None,
        planner_rank: int,
        is_planner: bool,
        keep_previous: bool,
    ) -> None:
        self._group = group
        self._planner_rank = planner_rank
        self._is_planner = is_planner
        self._keep_previous = keep_previous
        self._tracker = SourceTracker(
            TRACKED_PACKAGES, loaded_at=psutil.Process().create_time()
        )
        self._kept: _Kept | None = None
        # On the planning rank with keep_previous: the digest of every forward module's source the serving version runs.
        self._sources: dict[str, str] | None = None
        if is_planner:
            # What the running sources bind, so a reload sees the names an edit drops.
            self._tracker.remember_bindings(RELOADABLE_PACKAGES)
            if keep_previous:
                names = [
                    name for name, _ in self._tracker.modules() if _reloadable(name)
                ]
                self._sources = {
                    source.name: _digest(source.text)
                    for source in self._tracker.read(names)
                }

    def reload(
        self,
        modules: Sequence[str] | None,
        *,
        warm: Callable[[], None],
        graphs: ForwardGraphs,
    ) -> tuple[bool, str]:
        """Reload ``modules`` (every changed module when None), ``warm`` the kernels, then capture the ``graphs``; returns the outcome and a report."""
        started = time.perf_counter()
        plan = self._broadcast(self._safe_plan(modules) if self._is_planner else None)
        if plan.refusal is not None:
            return False, f"forward reload refused: {plan.refusal}"
        if plan.switch:
            return self._switch(plan, graphs, started)
        report, error = self._agree(lambda: reload_modules(plan.sources))
        if error is not None:
            if report is not None:
                # This rank reloaded where a peer could not: every rank keeps the old code.
                report.revert()
            return False, (
                f"forward reload failed and the previous definitions were restored "
                f"(top-level side effects of the failed source are not undone): {error}"
            )
        before = compile_stats()
        reopen_startup(report.modules)
        # Startup froze the old graphs out of collection; their pools free only once collectable.
        gc.unfreeze()
        kept: str | None = None
        try:
            warm_started = time.perf_counter()
            # Warmup refreshes buffers retained by serving forwards. Graph
            # capture still allocates its buffers under its own startup policy.
            _, error = self._agree(maybe_inference_mode()(warm))
            if error is not None:
                self._restore(report)
                return False, (
                    f"warming the reloaded code failed, the previous code serves on "
                    f"with its graphs: {error}"
                )
            capture_started = time.perf_counter()
            if self._keep_previous:
                error, kept = self._capture_beside(plan, report, graphs)
                if error is not None:
                    return False, error
            else:
                _, error = self._agree(graphs.recapture)
                if error is not None:
                    self._restore(report)
                    _, again = self._agree(graphs.recapture)
                    if again is not None:
                        raise RuntimeError(
                            f"recapture failed with the reloaded code ({error}) and again "
                            f"with the restored code ({again})"
                        )
                    return False, (
                        f"capturing the reloaded code failed, the previous code serves on "
                        f"with recaptured graphs: {error}"
                    )
            finished = time.perf_counter()
        finally:
            mark_serving()
            freeze_startup_heap()
        self._tracker.mark_loaded(plan.sources)
        message = _summary(
            plan,
            report,
            before,
            reload_seconds=warm_started - started,
            warm_seconds=capture_started - warm_started,
            capture_seconds=finished - capture_started,
        )
        if kept is not None:
            message = f"{message}; {kept}"
        if self._is_planner:
            logger.info(f"forward reload: {message}")
        return True, message

    def _capture_beside(
        self, plan: ReloadPlan, report: ReloadReport, graphs: ForwardGraphs
    ) -> tuple[str | None, str]:
        """Capture the reloaded code's graphs beside the serving ones, which become the previous version.

        Returns the failure, after which the previous code serves on with its
        graphs, and what became of the replaced version.
        """
        replaced = graphs.detach()
        _, error = self._agree(graphs.capture)
        if error is not None:
            # Dropping the partial capture: the replaced graphs never stopped being valid.
            graphs.attach(replaced)
            self._restore(report)
            return (
                f"capturing the reloaded code failed, the previous code serves on "
                f"with its graphs: {error}"
            ), ""
        if plan.unchanged:
            if self._kept is None:
                return None, "no previous version is resident"
            return None, "the previous version stays resident with its graphs"
        reason, error = self._agree(lambda: graphs.moved(replaced))
        moved = error if error is not None else self._first_reason(reason)
        if moved is not None:
            self._kept = None
            return None, f"the replaced version's graphs were dropped: {moved}"
        self._kept = _Kept(
            graphs=replaced,
            restore=report.before(),
            record=report.record,
            sources=self._sources,
        )
        if self._is_planner:
            self._sources = self._target(plan.sources)
        return None, (
            "the replaced version stays resident with its graphs: reloading its "
            "sources switches back to it"
        )

    def _switch(
        self, plan: ReloadPlan, graphs: ForwardGraphs, started: float
    ) -> tuple[bool, str]:
        """Serve the kept version again, keeping the serving one, its definitions and graphs, in its place."""
        kept = self._kept
        record: Callable[[], None] | None = None
        replaced: object | None = None

        def switch() -> None:
            nonlocal record, replaced
            record = kept.record()
            kept.restore()
            replaced = graphs.detach()
            graphs.attach(kept.graphs)

        def back() -> None:
            if replaced is not None:
                graphs.attach(replaced)
            if record is not None:
                record()

        _, error = self._agree(switch)
        if error is not None:
            _, again = self._agree(back)
            if again is not None:
                raise RuntimeError(
                    f"switching to the previous version failed ({error}) and so did "
                    f"switching back ({again})"
                )
            return False, (
                f"switching to the previous version failed, the current code serves "
                f"on: {error}"
            )
        self._kept = _Kept(
            graphs=replaced, restore=record, record=kept.record, sources=self._sources
        )
        if self._is_planner:
            self._sources = kept.sources
        self._tracker.mark_loaded(plan.sources)
        parts = [
            f"switched to the previous version of {', '.join(plan.changed)} and its "
            f"resident graphs in {(time.perf_counter() - started) * 1e3:.0f} ms; "
            f"nothing re-executed, warmed or captured"
        ]
        if plan.restart_required:
            parts.append(
                f"NOT reloaded, outside the forward code (restart to apply): "
                f"{', '.join(plan.restart_required)}"
            )
        message = "; ".join(parts)
        if self._is_planner:
            logger.info(f"forward reload: {message}")
        return True, message

    def _target(self, sources: Sequence[ModuleSource]) -> dict[str, str]:
        """The digests of the forward sources once ``sources`` run."""
        return {**self._sources, **{s.name: _digest(s.text) for s in sources}}

    def _safe_plan(self, modules: Sequence[str] | None) -> ReloadPlan:
        """Plan on this rank; a failure becomes a refusal every rank receives instead of an exception its peers wait on."""
        try:
            return self._plan(modules)
        except Exception as exc:
            return ReloadPlan([], [], [], refusal=_describe_error(exc))

    def _plan(self, modules: Sequence[str] | None) -> ReloadPlan:
        if modules is None:
            changed = self._tracker.stale()
            reloadable = [name for name in changed if _reloadable(name)]
        else:
            missing = [name for name in modules if name not in sys.modules]
            if missing:
                return ReloadPlan([], [], [], refusal=f"not loaded: {missing}")
            changed = list(modules)
            reloadable = changed
        restart_required = [name for name in changed if name not in reloadable]
        names = dependent_modules(reloadable, RELOADABLE_PACKAGES) if reloadable else []
        sources = self._tracker.read(names)
        if self._sources is None:
            return ReloadPlan(sources, reloadable, restart_required)
        target = self._target(sources)
        # Naming modules forces their re-execution, so only an edit switches.
        switch = (
            self._kept is not None
            and modules is None
            and bool(sources)
            and target == self._kept.sources
        )
        return ReloadPlan(
            sources,
            reloadable,
            restart_required,
            switch=switch,
            unchanged=target == self._sources,
        )

    def _restore(self, report: ReloadReport) -> None:
        """Undo this rank's reload with every peer; a rank that cannot is fatal."""
        _, error = self._agree(report.revert)
        if error is not None:
            raise RuntimeError(f"restoring the previous code failed: {error}")

    def _broadcast(self, plan: ReloadPlan | None) -> ReloadPlan:
        if self._group is None:
            return plan
        box = [plan]
        dist.broadcast_object_list(box, src=self._planner_rank, group=self._group)
        return box[0]

    def _agree(self, step: Callable[[], object]) -> tuple[object, str | None]:
        """Run ``step`` on this rank and return its result with the first rank's error, so every rank takes the same branch."""
        result = None
        error = None
        try:
            result = step()
        except Exception as exc:
            logger.exception("forward reload step failed")
            error = _describe_error(exc)
        return result, self._first_reason(error)

    def _first_reason(self, reason: str | None) -> str | None:
        """The first rank's ``reason``, prefixed with the rank, or None when no rank has one."""
        if self._group is None:
            return reason
        reasons: list[str | None] = [None] * dist.get_world_size(self._group)
        dist.all_gather_object(reasons, reason, group=self._group)
        failed = [
            f"rank {rank}: {message}"
            for rank, message in enumerate(reasons)
            if message is not None
        ]
        return failed[0] if failed else None


def _describe_error(exc: BaseException) -> str:
    """The exception with the innermost frame of the code that raised it."""
    frames = traceback.extract_tb(exc.__traceback__)
    where = f" at {frames[-1].filename}:{frames[-1].lineno}" if frames else ""
    return f"{type(exc).__name__}: {exc}{where}"


def _summary(
    plan: ReloadPlan,
    report: ReloadReport,
    before,
    *,
    reload_seconds: float,
    warm_seconds: float,
    capture_seconds: float,
) -> str:
    dependents = len(report.modules) - len(plan.changed)
    if plan.changed:
        parts = [
            f"reloaded {', '.join(plan.changed)} and {dependents} dependent "
            f"module(s), {report.patched} object(s) patched in {reload_seconds:.2f} s"
        ]
    else:
        parts = ["no reloadable module changed"]
    parts.append(f"warmed in {warm_seconds:.1f} s")
    parts.append(f"recaptured in {capture_seconds:.1f} s")
    after = compile_stats()
    if before is not None and after is not None:
        compiles = after.startup_compiles - before.startup_compiles
        seconds = after.startup_seconds - before.startup_seconds
        parts.append(f"JIT-compiled {compiles} kernel(s) in {seconds:.1f} s")
    if plan.restart_required:
        parts.append(
            f"NOT reloaded, outside the forward code (restart to apply): "
            f"{', '.join(plan.restart_required)}"
        )
    if report.redirected:
        parts.append(f"redirected to new definitions: {', '.join(report.redirected)}")
    if report.reset:
        parts.append(
            f"module state returned to its import-time value: {', '.join(report.reset)}"
        )
    if report.stale:
        parts.append(
            f"left stale where referenced before the reload: {', '.join(report.stale)}"
        )
    return "; ".join(parts)

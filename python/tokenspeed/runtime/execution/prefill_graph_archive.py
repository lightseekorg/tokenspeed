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

"""Startup-only persistence of target prefill graphs and their eager boundaries."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from typing import TYPE_CHECKING, TypedDict

import torch
import torch.distributed as dist

from tokenspeed.runtime.execution.breakable_cuda_graph import BreakableCapture
from tokenspeed.runtime.execution.prefill_archive_ranks import (
    agree_on_archive,
    check_archive_ranks,
)
from tokenspeed.runtime.execution.prefill_graph_callbacks import (
    NCCL_SUM,
    call_name,
    check_match,
    describe_call,
    normalize_break_names,
    restore_call,
    tensor_layout,
)
from tokenspeed.runtime.utils import get_colorful_logger

if TYPE_CHECKING:
    from tokenspeed_kernel.graph_archive import GraphArchive

_Outputs = tuple[torch.Tensor, list[torch.Tensor] | None]
logger = get_colorful_logger(__name__)


class _Variant(TypedDict):
    tokens: int
    bs: int
    begin: int


class _RecordedVariant(_Variant):
    prepared: dict
    calls: list[dict]
    recorded: int
    paths: list[str | None]


class _ArchiveStep(_RecordedVariant):
    end: int


class _Warmup(BreakableCapture):
    """Run real eager calls on the final warmup, without recording CUDA work."""

    def __init__(self, cap: BreakableCapture):
        super().__init__(
            stream=cap.stream,
            handoff_storage=cap._handoff_storage,
            memory_saver_adapter=cap.memory_saver_adapter,
        )
        self.eager_nccl_sum = cap.eager_nccl_sum

    def _begin_segment(self) -> None:
        self._capturing = True

    def _end_segment(self) -> None:
        self._capturing = False
        if self._current_waits:
            raise ValueError("Cannot archive segments with layerwise waits")


class _ArchiveCapture(BreakableCapture):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.backend = None
        self.graphs = []

    @contextmanager
    def recording(self, backend):
        # Replay owns the graph methods, not the loader's build state.
        self.backend = backend
        try:
            yield
        finally:
            self.graphs.clear()
            self.backend = None

    def _new_graph(self):
        graph = self.backend.new_graph()
        self.graphs.append(graph)
        return graph

    def eager_calls(self, module_paths: dict[int, str]) -> list[dict]:
        # Even an empty graph occupies a slot before, between and after breaks.
        check_match(len(self.segments), 2 * len(self.graphs) - 1, "segment count")
        return [
            describe_call(fn, module_paths=module_paths) for fn in self.segments[1::2]
        ]


class PrefillArchive:
    """One ordered capture plan. Only the current process supplies Python objects."""

    def __init__(
        self,
        archive: GraphArchive,
        model,
        inputs,
        plan,
        warmups,
        *,
        group: dist.ProcessGroup | None = None,
    ):
        self.target = archive
        self.group = group
        self.run_id: str | None = None
        self.restore_start = 0
        self.eager_indices: set[int] = set()
        self.module_paths = {id(m): name for name, m in model.named_modules()}
        self.layout = {
            "inputs": tensor_layout(inputs),
            "plan": [list(key) for key in plan],
            "warmups": warmups,
            "tensors": {
                name: tensor_layout(t)
                for seq in (model.named_parameters(), model.named_buffers())
                for name, t in seq
                if t.is_cuda
            },
        }
        self.variant_index = 0
        self.steps: list[_ArchiveStep] = []
        self.backend = None

    @property
    def loading(self) -> bool:
        return self.target.loading

    def _open(self, stream):
        run_id = None
        start = 0
        with check_archive_ranks(self.group, "layout selection"):
            backend = self.target.segments(stream, layout=self.layout)
            if self.loading:
                saved = json.loads((backend.root / "prefill.json").read_bytes())
                check_match(
                    self.layout, saved["layout"], "model, inputs or capture plan"
                )
                self.steps = saved["steps"]
                check_match(len(self.steps), len(self.layout["plan"]), "variant count")
                if self.group is not None:
                    run_id = saved["run_id"]
                    normalize_break_names(self.steps)
                    self.eager_indices = {
                        i
                        for i, step in enumerate(self.steps)
                        if NCCL_SUM in step["prepared"]["breaks"]
                    }
                    start = backend.restore_start(
                        len(self.steps), eager_indices=self.eager_indices
                    )
        if self.group is not None:
            self.run_id, self.restore_start = agree_on_archive(
                self.group,
                run_id if self.loading else uuid.uuid4().hex,
                self.layout["plan"],
                self.layout["warmups"],
                start,
                loading=self.loading,
            )
        if self.loading:
            logger.info(
                f"Selected prefill graph archive {backend.root.name} "
                f"at allocation offset {backend.offset()}"
            )
        return backend

    def begin(
        self, bucket: int, bs: int, **options
    ) -> tuple[_ArchiveCapture, _Warmup, _Variant]:
        cap = _ArchiveCapture(**options)
        if self.backend is None:
            self.backend = self._open(cap.stream)
        # Old archives keep their original break order, including on recapture.
        cap.eager_nccl_sum = self.group is not None and (
            not self.loading or self.variant_index in self.eager_indices
        )
        variant = _Variant(tokens=bucket, bs=bs, begin=self.backend.offset())
        if self.loading:
            with check_archive_ranks(self.group, "before warmup"):
                saved = self.steps[self.variant_index]
                for key, value in variant.items():
                    check_match(
                        value, saved[key], f"variant {self.variant_index} {key}"
                    )
        return cap, _Warmup(cap), variant

    def capture_or_restore(
        self,
        cap: _ArchiveCapture,
        warmup: _Warmup,
        variant: _Variant,
        outputs: list[torch.Tensor],
        record: Callable[[], _Outputs],
        observer: AbstractContextManager[None],
    ) -> tuple[_Outputs, _RecordedVariant]:
        prepared = {
            "offset": self.backend.offset(),
            "outputs": [tensor_layout(t) for t in outputs],
            "breaks": [call_name(call) for call in warmup.segments],
        }
        step = self.steps[self.variant_index] if self.loading else None
        if step is not None:
            # All ranks must pass warmup validation before recording a collective.
            with check_archive_ranks(self.group, "warmup and restore"):
                check_match(
                    prepared, step["prepared"], f"variant {self.variant_index} warmup"
                )
                if self.variant_index == self.restore_start:
                    self._prepare_load()
                if self.variant_index >= self.restore_start:
                    with observer:
                        self._restore(cap, step, warmup)
                    views = [buf[: step["tokens"]] for buf in outputs]
                    return (views[0], views[1:] or None), step

        with cap.recording(self.backend):
            with observer:
                output = record()
            with check_archive_ranks(self.group, "capture"):
                if step is not None:
                    self.backend.release_snapshots(cap.graphs)
                    check_match(self.backend.offset(), step["recorded"], "recapture")
                    return output, step
                return output, self._save(cap, variant, prepared)

    def _save(
        self, cap: _ArchiveCapture, variant: _Variant, prepared: dict
    ) -> _RecordedVariant:
        if any(cap.segment_waits):
            raise ValueError("Cannot archive segments with layerwise waits")
        calls = cap.eager_calls(self.module_paths)
        check_match([c["name"] for c in calls], prepared["breaks"], "eager break order")
        return {
            **variant,
            "prepared": prepared,
            "calls": calls,
            "recorded": self.backend.offset(),
            "paths": self.backend.save(cap.graphs, self.variant_index),
        }

    def _prepare_load(self) -> None:
        # The freshly recorded prefix already owns its part of the graph pool.
        paths = [
            path
            for step in self.steps[self.restore_start :]
            for path in step["paths"]
            if path is not None
        ]
        self.backend.prepare_load(
            paths, self.steps[-1]["end"], restore_start=self.restore_start
        )

    def _restore(
        self, cap: BreakableCapture, step: _ArchiveStep, warmup: _Warmup
    ) -> None:
        check_match(len(step["paths"]), len(warmup.segments) + 1, "segment count")
        segments = self.backend.load(step["paths"])
        check_match(
            self.backend.offset(),
            step["recorded"],
            f"variant {self.variant_index} capture",
        )
        view = self.backend.views()
        for replay, call, saved in zip(
            segments[:-1], warmup.segments, step["calls"], strict=True
        ):
            restored = restore_call(call, saved, view, module_paths=self.module_paths)
            cap.append_graph(replay, ())
            cap.append_break(restored)
        cap.append_graph(segments[-1], ())

    def complete(self, step: _RecordedVariant) -> None:
        """Commit this variant only after its smoke replay succeeds."""
        end = self.backend.offset()
        if self.loading:
            with check_archive_ranks(self.group, "smoke replay"):
                check_match(
                    end,
                    self.steps[self.variant_index]["end"],
                    f"variant {self.variant_index} smoke replay",
                )
        else:
            self.steps.append({**step, "end": end})
        self.variant_index += 1

    def finish(self) -> None:
        check_match(
            self.variant_index, len(self.layout["plan"]), "completed variant count"
        )
        if self.loading:
            self.backend.finish()
        else:
            with check_archive_ranks(self.group, "publish"):
                data = {"layout": self.layout, "steps": self.steps}
                if self.group is not None:
                    data["run_id"] = self.run_id
                (self.backend.root / "prefill.json").write_text(json.dumps(data))
                self.backend.finish()

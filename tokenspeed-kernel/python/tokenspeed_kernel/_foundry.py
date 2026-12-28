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

"""Foundry 0.1 segment persistence for a single CUDA process."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from tokenspeed_kernel._foundry_communication import (
    capture_prefix,
    captured_workspace,
    peer_memory_ranges,
    track_peer_memory,
)
from tokenspeed_kernel.graph_archive import (
    GraphArchive,
    build_package_versions,
    cuda_driver_version,
)

_BASE = 0x3F0000000000

try:
    import foundry
except ModuleNotFoundError as exc:
    if exc.name != "foundry":
        raise
    raise RuntimeError(
        "Prefill graph archives require tokenspeed-kernel[foundry]"
    ) from exc


def initialize(archive: GraphArchive, launch: dict) -> None:
    if foundry.__version__ != "0.1.0":
        raise RuntimeError(
            f"Prefill graph archives require foundry-core 0.1.0, got {foundry.__version__}"
        )
    hook = Path(foundry.__file__).with_name("libcuda_hook.so")
    preload = os.environ.get("LD_PRELOAD", "").replace(":", " ").split()
    if (
        hook.resolve() not in {Path(path).resolve() for path in preload}
        or str(hook.resolve()) not in Path("/proc/self/maps").read_text()
    ):
        raise RuntimeError(f"Start the worker with LD_PRELOAD={hook}")
    foundry.set_pack_fatbins_on_exit(False)
    archive.open(
        {
            "version": 2,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "driver": cuda_driver_version(),
            "device": torch.cuda.get_device_name(),
            "foundry": foundry.__version__,
            "packages": build_package_versions(),
            "launch": launch,
        }
    )
    if archive.rank is not None and not archive.loading:
        track_peer_memory()
    if archive.loading:
        foundry.set_skip_fatbin_processing(True)
        if not archive.needs_layout_selection:
            foundry.load_cuda_modules_and_libraries(str(archive.root))
    if not foundry.set_allocation_region(_BASE, foundry.parse_size("1024GB")):
        raise RuntimeError("Could not reserve the prefill graph address range")
    foundry.reserve_rng_pool()


def _release_capture_snapshots(graph: foundry.CUDAGraph) -> None:
    # Foundry 0.1.0 saves the entire allocator state before each segment.
    # Keeping the snapshots after capture would take quadratic space.
    graph._blocks_before.clear()
    graph._rng_live_before.clear()


class FoundrySegments:
    def __init__(
        self,
        archive: GraphArchive,
        stream: torch.cuda.Stream,
        layout: dict,
    ) -> None:
        self.archive = archive
        foundry.graph.default_capture_stream = stream
        self._pending = None
        self._build_index = 0
        self._workspaces: list[list[int] | None] = []
        offset = self.offset()
        ranges = foundry.ops.get_live_region_ranges()
        self.root = archive.select_layout(layout, offset=offset, ranges=ranges)
        if archive.needs_layout_selection:
            foundry.load_cuda_modules_and_libraries(str(self.root))
            if self.offset() != offset or sorted(
                foundry.ops.get_live_region_ranges()
            ) != sorted(ranges):
                raise ValueError(
                    "Loading CUDA modules changed the selected prefill graph layout"
                )

    new_graph = foundry.CUDAGraph
    offset = staticmethod(foundry.get_current_alloc_offset)

    def save(self, graphs: list, variant_index: int) -> list[str | None]:
        paths = []
        for i, graph in enumerate(graphs):
            path = None
            if graph.has_nodes:
                path = f"graph-{variant_index}-{i}.json"
                graph.save(str(self.root / path))
            _release_capture_snapshots(graph)
            paths.append(path)
        if self.archive.rank is not None:
            self._workspaces.append(
                captured_workspace(self.root, paths, peer_ranges=peer_memory_ranges())
            )
        return paths

    def restore_start(self, variants: int, *, eager_indices: set[int]) -> int:
        from tokenspeed_kernel.ops.communication.trtllm import mnnvl_graph_workspace

        workspaces = json.loads((self.root / "workspaces.json").read_bytes())
        if len(workspaces) != variants:
            raise ValueError("Incomplete prefill graph communication plan")
        self._workspaces = workspaces
        return capture_prefix(
            workspaces, mnnvl_graph_workspace(), eager_indices=eager_indices
        )

    @staticmethod
    def release_snapshots(graphs: list) -> None:
        for graph in graphs:
            _release_capture_snapshots(graph)

    def finish(self) -> None:
        if self.archive.loading:
            # Each replay now owns its graph. Drop the batch of allocator events.
            self._pending = None
            return
        if self.archive.rank is not None:
            (self.root / "workspaces.json").write_text(json.dumps(self._workspaces))
        foundry.pack_fatbins_to_folder(str(self.root))
        for name in ("fatbin_entrypoint_packed.txt", "fatbin_image_packed.img"):
            if not (self.root / name).stat().st_size:
                raise RuntimeError(f"Empty Foundry device image file {name}")
        self.archive.publish()

    def prepare_load(self, paths: list[str], end: int, *, restore_start: int) -> None:
        # A peer may have extended the recaptured prefix. Only the remaining
        # graphs need to keep their original communication workspace alive.
        if self.archive.rank is not None:
            from tokenspeed_kernel.ops.communication.trtllm import (
                pin_mnnvl_graph_workspace,
            )

            for pointers in self._workspaces[restore_start:]:
                if pointers:
                    pin_mnnvl_graph_workspace(pointers)
                    break
        # Back graph-pool addresses before replaying any saved allocator events.
        start = self.offset()
        if end < start or (
            end > start
            and not foundry.ops.preallocate_ranges([(start, end - start)], end)
        ):
            raise RuntimeError("Cannot map prefill graph allocation range")
        self._pending = foundry.CUDAGraph.start_graph_builds(
            [str(self.root / path) for path in paths]
        )

    def load(self, paths: list[str | None]) -> list:
        segments = []
        for path in paths:
            if path is None:
                segments.append(_empty_segment)
                continue
            graph, outputs = foundry.CUDAGraph.finish_one_graph_load(
                self._pending, self._build_index
            )
            self._build_index += 1
            if outputs:
                raise RuntimeError("Unexpected outputs in a prefill graph segment")
            segments.append(graph.replay)
        return segments

    def views(self):
        """Only graph intermediates in already mapped device ranges may move."""
        ranges = [
            (_BASE + start, _BASE + start + size)
            for start, size in foundry.ops.get_live_region_ranges()
        ]
        limit = _BASE + self.offset()

        def view(t: torch.Tensor, address: int) -> torch.Tensor:
            span = (
                1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride(), strict=True))
            ) * t.element_size()
            if (
                not t.is_cuda
                or not t.numel()
                or address % t.element_size()
                or address + span > limit
                or not any(lo <= address and address + span <= hi for lo, hi in ranges)
            ):
                raise ValueError("Invalid prefill graph tensor address")
            storage = torch._C._construct_storage_from_data_pointer(
                address, t.device, span
            )
            return torch.empty(0, device=t.device, dtype=t.dtype).set_(
                storage, 0, t.shape, t.stride()
            )

        return view


def _empty_segment() -> None:
    pass

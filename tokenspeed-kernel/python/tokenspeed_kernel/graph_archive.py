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

"""Persistence of graph segments. The optional backend is loaded only at worker startup."""

from __future__ import annotations

import ctypes
import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.platform import current_platform

if TYPE_CHECKING:
    from tokenspeed_kernel._foundry import FoundrySegments

_BUILD_PACKAGES = (
    "tokenspeed-kernel",
    "tokenspeed-mla",
    "flashinfer-python",
    "flashinfer-cubin",
    "flashinfer-jit-cache",
    "tokenspeed-triton",
    "triton",
    "nvidia-cutlass-dsl",
    "nvidia-cutlass-dsl-libs-cu13",
)


def cuda_driver_version() -> str | None:
    """Return the active NVIDIA driver version string, or None when unavailable."""
    for path, prefix in (
        (Path("/sys/module/nvidia/version"), ""),
        (Path("/proc/driver/nvidia/version"), "NVRM version:"),
    ):
        try:
            for line in path.read_text().splitlines():
                if not prefix:
                    version = line.strip()
                    if version:
                        return version
                elif line.startswith(prefix):
                    return line.strip()
        except OSError:
            continue
    try:
        version = ctypes.c_int()
        if ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(version)) == 0:
            return str(version.value)
    except (AttributeError, OSError):
        pass
    return None


def build_package_versions() -> dict[str, str]:
    """Return installed versions of kernel and compiler packages that emit device code."""
    versions: dict[str, str] = {}
    for name in _BUILD_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _checksums(root: Path) -> dict[str, str]:
    files = {}
    for path in root.rglob("*"):
        if path.is_file() and path != root / "manifest.json":
            with path.open("rb") as stream:
                files[str(path.relative_to(root))] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    return files


class GraphArchive:
    """Save or load one worker's ordered, trusted graph archive.

    Args:
        root: New directory for saving or a published archive or its parent for loading.
        loading: True to restore graphs, False to record them.
        rank: Global rank for a tensor-parallel archive. Single workers use the root directly.
    """

    def __init__(self, root: Path, *, loading: bool, rank: int | None = None) -> None:
        self.rank = rank
        self.root = root if rank is None else root / f"rank-{rank}"
        self.loading = loading
        self._manifest = self.root / "manifest.json"
        self._layout_key: str | None = None
        self._launch: dict | None = None
        self._candidates: dict[str, list[Path]] = {}

    def initialize(self, launch: dict) -> None:
        """Open the archive and reserve addresses before communication and model setup.

        Args:
            launch: Model and worker settings that must match across runs.

        Raises:
            ValueError: Graph persistence is unavailable on the current platform.
        """
        if not current_platform().is_nvidia:
            raise ValueError("Prefill graph archives require an NVIDIA GPU")

        from tokenspeed_kernel._foundry import initialize

        initialize(self, launch)

    def open(self, launch: dict) -> None:
        """Create an archive, verify a single archive or index published layouts.

        TP workers defer file checks to select_layout, after group setup.

        Args:
            launch: Worker settings and device metadata supplied by the backend.

        Raises:
            FileExistsError: The save directory already exists.
            FileNotFoundError: The requested archive has no published manifest.
            ValueError: The launch settings or file checksums differ.
        """
        self._launch = launch
        if self.rank is not None:
            return
        if (
            not self.loading
            or self._manifest.is_file()
            or (self.root / "launch.json").exists()
        ):
            self._open_root()
            return
        # Only direct children with a published manifest can participate.
        manifests = sorted(self.root.glob("*/manifest.json"))
        if not manifests:
            raise FileNotFoundError(
                f"No published prefill graph archive in {self.root}"
            )
        self._candidates.clear()
        for path in manifests:
            manifest = json.loads(path.read_bytes())
            key = manifest.get("layout_key")
            if manifest["launch"] == launch and key is not None:
                self._candidates.setdefault(key, []).append(path.parent)
        if not self._candidates:
            raise ValueError(
                "No indexed prefill graph archive matches this launch configuration"
            )

    def _open_root(self) -> None:
        if self._launch is None:
            raise RuntimeError("Prefill graph archive has not been opened")
        if self.loading:
            self._layout_key = self._verify(self.root)
        else:
            self.root.mkdir(mode=0o700, parents=True)
            (self.root / "launch.json").write_text(json.dumps(self._launch))

    def _verify(self, root: Path) -> str | None:
        manifest = json.loads((root / "manifest.json").read_bytes())
        if self._launch != manifest["launch"]:
            raise ValueError("Incompatible prefill graph launch configuration")
        if manifest["files"] != _checksums(root):
            raise ValueError("Prefill graph archive file mismatch")
        return manifest.get("layout_key")

    @property
    def needs_layout_selection(self) -> bool:
        """Whether device images must wait until the prefill layout is known."""
        return bool(self._candidates) or (self.loading and self.rank is not None)

    def select_layout(
        self, layout: dict, *, offset: int, ranges: list[tuple[int, int]]
    ) -> Path:
        """Record the writer's layout key or verify the one matching archive.

        Args:
            layout: Static tensor layouts, capture plan and warmup count.
            offset: Allocation cursor before the first prefill warmup.
            ranges: Live virtual memory ranges as (offset, size) pairs.

        Returns:
            Directory for this layout. The caller still checks the full plan,
            allocation cursor, tensor views and callbacks of each step.
        """
        if self.rank is not None:
            self._open_root()
        state = [layout, offset, sorted(ranges)]
        key = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        if not self.loading:
            self._layout_key = key
            return self.root
        if not self._candidates:
            # Original single archives predate the collection index.
            if self._layout_key is not None and self._layout_key != key:
                raise ValueError(f"Prefill graph layout mismatch at offset {offset}")
            return self.root
        matches = self._candidates.get(key, [])
        if len(matches) != 1:
            raise ValueError(
                f"Expected one prefill graph archive for layout {key} at offset "
                f"{offset}, found {len(matches)}"
            )
        root = matches[0]
        if self._verify(root) != key:
            raise ValueError("Prefill graph layout changed during startup")
        return root

    def publish(self) -> None:
        """Publish the manifest last, after writing all segments and device code."""
        pending = self.root / "manifest.tmp"
        pending.write_text(
            json.dumps(
                {
                    "launch": json.loads((self.root / "launch.json").read_bytes()),
                    "layout_key": self._layout_key,
                    "files": _checksums(self.root),
                }
            )
        )
        pending.replace(self._manifest)

    def segments(self, stream: torch.cuda.Stream, *, layout: dict) -> FoundrySegments:
        """Bind a series of captures to the worker's capture stream.

        Args:
            stream: Stream shared by warmup and capture.
            layout: Static layouts and capture plan before the first warmup.

        Returns:
            The backend that saves or restores segments in capture order.
        """
        from tokenspeed_kernel._foundry import FoundrySegments

        return FoundrySegments(self, stream, layout)

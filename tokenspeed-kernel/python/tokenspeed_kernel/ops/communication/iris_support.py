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

"""Which devices build TokenSpeed's Iris kernels, importable without Gluon.

The runtime asks this before it touches the Iris modules, which need Gluon
and so cannot be imported on every platform. The Iris policy table
asserts at import that it covers exactly ``IRIS_ARCHES``.
"""

import os
from dataclasses import dataclass

from tokenspeed_kernel.platform import ArchVersion, PlatformInfo

# Architectures with an IrisArchPolicy (_iris/all_reduce.py).
IRIS_ARCHES = frozenset({ArchVersion(9, 5), ArchVersion(12, 5)})
# Independent of generic collectives: a new target needs its own K3 launch table.
K3_ARCHES = frozenset({ArchVersion(9, 5), ArchVersion(12, 5)})

_ROW_SHARD = "TOKENSPEED_KIMI_K3_MOE_ROW_SHARD_MIN_TOKENS"


@dataclass(frozen=True)
class IrisSettings:
    """Choices that affect symmetric allocation order and collective entry."""

    row_shard_min_tokens: int


_settings: IrisSettings | None = None


def local_iris_settings(platform: PlatformInfo) -> dict[str, str]:
    """Return this rank's raw settings with defaults for ``platform``.

    Defer parsing until all ranks have reported, even for invalid input.
    """
    return {_ROW_SHARD: os.getenv(_ROW_SHARD) or ("129" if platform.is_cdna5 else "40")}


def _parse_settings(values: dict[str, str]) -> IrisSettings:
    return IrisSettings(row_shard_min_tokens=int(values[_ROW_SHARD]))


def bind_iris_settings(reports: list[dict[str, str]]) -> None:
    """Validate rank-ordered ``reports`` and freeze settings before sizing buffers."""
    global _settings
    first = _parse_settings(reports[0])
    for rank, values in enumerate(reports[1:], 1):
        if _parse_settings(values) != first:
            raise RuntimeError(
                f"Iris settings disagree: rank 0 {reports[0]}, rank {rank} {values}"
            )
    _settings = first


def iris_settings(platform: PlatformInfo) -> IrisSettings:
    """Return the agreed settings, or local ones for ``platform`` before discovery."""
    return _settings or _parse_settings(local_iris_settings(platform))


def iris_kernels_supported(platform: PlatformInfo) -> bool:
    """Whether Iris's collective kernels build for ``platform``.

    gfx950 (CDNA4) and gfx1250 (CDNA5), the ``IRIS_ARCHES``.
    """
    return platform.is_amd and platform.arch_version in IRIS_ARCHES


def iris_pull_group_size_supported(world_size: int) -> bool:
    """Whether a pull exchange can address all ranks of this group."""
    return 2 <= world_size <= 8


def k3_kernels_supported(platform: PlatformInfo) -> bool:
    """Whether K3 row-sharded and AttnRes kernels build for this target."""
    return platform.is_amd and platform.arch_version in K3_ARCHES

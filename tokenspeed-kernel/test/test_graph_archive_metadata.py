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

"""Archive admission and layout selection without loading a graph backend."""

from dataclasses import replace

import pytest
from tokenspeed_kernel.graph_archive import (
    GraphArchive,
    build_package_versions,
    cuda_driver_version,
)
from tokenspeed_kernel.platform import Platform


@pytest.mark.parametrize("vendor", ["amd", "ascend"])
@pytest.mark.parametrize("loading", [False, True])
def test_archive_requires_nvidia_before_opening_files(tmp_path, vendor, loading):
    root = tmp_path / "graphs"
    host = Platform.get()
    try:
        Platform.override(replace(host, vendor=vendor))
        with pytest.raises(ValueError, match="NVIDIA"):
            GraphArchive(root, loading=loading).initialize({})
        assert not root.exists()
    finally:
        Platform.override(host)


def test_reader_requires_complete_matching_archive(tmp_path):
    root = tmp_path / "graphs"
    writer = GraphArchive(root, loading=False)
    reader = GraphArchive(root, loading=True)
    launch = {"model": "small"}
    writer.open(launch)
    with pytest.raises(FileExistsError):
        writer.open(launch)
    (root / "segment.bin").write_bytes(b"graph")
    with pytest.raises(FileNotFoundError):
        reader.open(launch)
    writer.publish()
    reader.open(launch)
    with pytest.raises(ValueError, match="configuration"):
        reader.open({"model": "different"})
    (root / "segment.bin").write_bytes(b"stale")
    with pytest.raises(ValueError, match="file mismatch"):
        reader.open(launch)


def test_collection_selects_exact_layout_before_reading_segments(tmp_path):
    launch = {"model": "small"}
    layout = {"inputs": {"address": 12}, "plan": [[8, None]]}
    ranges = [(0, 16), (32, 8)]

    def record(name, offset, regions, config):
        writer = GraphArchive(tmp_path / name, loading=False)
        writer.open(config)
        root = writer.select_layout(layout, offset=offset, ranges=regions)
        (root / "graph.json").write_text(name)
        writer.publish()
        return root

    small = record("a", 64, ranges, launch)
    large = record("b", 80, ranges, launch)
    moved = record("c", 64, [(0, 16), (48, 8)], launch)
    record("other", 64, ranges, {"model": "other"})
    GraphArchive(tmp_path / "incomplete", loading=False).open(launch)
    reader = GraphArchive(tmp_path, loading=True)
    reader.open(launch)
    assert reader.select_layout(layout, offset=64, ranges=ranges[::-1]) == small
    assert reader.select_layout(layout, offset=80, ranges=ranges) == large
    assert reader.select_layout(layout, offset=64, ranges=[(0, 16), (48, 8)]) == moved
    with pytest.raises(ValueError, match="found 0"):
        reader.select_layout({**layout, "plan": [[4, None]]}, offset=64, ranges=ranges)
    with pytest.raises(ValueError, match="found 0"):
        reader.select_layout(layout, offset=96, ranges=ranges)
    (small / "graph.json").write_text("damaged")
    with pytest.raises(ValueError, match="file mismatch"):
        reader.select_layout(layout, offset=64, ranges=ranges)
    assert reader.select_layout(layout, offset=80, ranges=ranges) == large
    record("duplicate", 80, ranges, launch)
    reader.open(launch)
    with pytest.raises(ValueError, match="found 2"):
        reader.select_layout(layout, offset=80, ranges=ranges)


def test_archive_rejects_changed_build_or_driver(tmp_path):
    root = tmp_path / "graphs"
    driver = cuda_driver_version()
    packages = build_package_versions()
    assert driver is None or isinstance(driver, str)
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in packages.items())

    launch = {
        "version": 2,
        "driver": driver or "580.0.0",
        "packages": {**packages, "tokenspeed-kernel": "0.1.0"},
        "launch": {"tokenspeed": "0.1.1", "model": "small"},
    }
    writer = GraphArchive(root, loading=False)
    writer.open(launch)
    writer.publish()

    reader = GraphArchive(root, loading=True)
    reader.open(launch)
    with pytest.raises(ValueError, match="configuration"):
        reader.open({**launch, "driver": "580.99.99"})
    with pytest.raises(ValueError, match="configuration"):
        reader.open(
            {
                **launch,
                "packages": {**launch["packages"], "tokenspeed-kernel": "0.1.1"},
            }
        )
    with pytest.raises(ValueError, match="configuration"):
        reader.open(
            {
                **launch,
                "launch": {**launch["launch"], "tokenspeed": "0.1.2"},
            }
        )

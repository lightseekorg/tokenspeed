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

"""Real Prometheus files across independently owned writer directories."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from prometheus_client import CollectorRegistry
from prometheus_client.mmap_dict import MmapedDict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.metrics.multiprocess import (  # noqa: E402
    MultiProcessCollector,
    mark_process_dead,
)

_WRITER = """
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1])
placement, amount = sys.argv[2], int(sys.argv[3])
if placement == 'rust':
    directory = root / 'rust' / f'{os.getpid()}-0'
elif placement == 'root':
    directory = root
else:
    directory = root / placement
directory.mkdir(parents=True, exist_ok=True)
os.environ['PROMETHEUS_MULTIPROC_DIR'] = str(directory)
from prometheus_client import Counter, Gauge, Histogram
Counter('writer_probe', 'Independent counter').inc(amount)
Gauge('writer_live', 'Live maximum', multiprocess_mode='livemax').set(amount)
Gauge('writer_identity', 'Historical process identity', multiprocess_mode='all').set(amount)
Histogram('writer_latency', 'One observation', buckets=[0.25, 0.75]).observe(amount / 10)
print(json.dumps({'pid': os.getpid(), 'directory': str(directory)}))
"""


def _write(root, placement, amount):
    completed = subprocess.run(
        [sys.executable, "-c", _WRITER, str(root), placement, str(amount)],
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    return json.loads(completed.stdout)


def _samples(collector):
    return {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in collector.collect()
        for sample in family.samples
    }


def test_empty_directory_configuration_does_not_collect_the_working_directory():
    with pytest.raises(ValueError, match="must be a directory"):
        MultiProcessCollector(None, path="")


def test_dynamic_writers_merge_once_without_accumulating_histograms_twice(tmp_path):
    registry = CollectorRegistry()
    collector = MultiProcessCollector(registry, path=tmp_path)
    assert _samples(collector) == {}
    python = _write(tmp_path, "root", 3)
    assert _samples(collector)["writer_probe_total", ()] == 3
    first = _write(tmp_path, "rust", 5)
    second = _write(tmp_path, "rust", 7)
    # These are outside the owned single-level Rust writer layout.
    _write(tmp_path, "unrelated", 100)
    _write(tmp_path, "rust/not-a-writer", 100)
    _write(tmp_path, "rust/1-0/nested", 100)
    samples = _samples(collector)
    assert samples["writer_probe_total", ()] == 15
    assert samples["writer_live", ()] == 7
    assert samples["writer_latency_count", ()] == 3
    assert samples["writer_latency_sum", ()] == pytest.approx(1.5)
    assert samples["writer_latency_bucket", (("le", "0.25"),)] == 0
    assert samples["writer_latency_bucket", (("le", "0.75"),)] == 3
    assert samples["writer_latency_bucket", (("le", "+Inf"),)] == 3
    for writer in (python, first, second):
        assert samples["writer_identity", (("pid", str(writer["pid"])),)] in (3, 5, 7)
    assert _samples(collector) == samples
    # Registry collection has one family, rather than one per directory.
    assert sum(family.name == "writer_probe" for family in registry.collect()) == 1


def test_confirmed_death_removes_only_its_live_gauges_and_keeps_history(tmp_path):
    python = _write(tmp_path, "root", 3)
    retired = _write(tmp_path, "rust", 9)
    remaining = _write(tmp_path, "rust", 7)
    collector = MultiProcessCollector(None, path=tmp_path)
    before = _samples(collector)
    assert before["writer_live", ()] == 9
    histories = set(tmp_path.rglob("counter_*.db")) | set(
        tmp_path.rglob("histogram_*.db")
    )
    mark_process_dead(retired["pid"], path=tmp_path)
    after = _samples(collector)
    assert after["writer_live", ()] == 7
    assert not list(Path(retired["directory"]).glob("gauge_livemax_*.db"))
    assert list(Path(remaining["directory"]).glob("gauge_livemax_*.db"))
    assert list(tmp_path.glob(f"gauge_livemax_{python['pid']}.db"))
    assert all(path.exists() for path in histories)
    for key, value in before.items():
        if key[0] != "writer_live":
            assert after[key] == value
    mark_process_dead(retired["pid"], path=tmp_path)
    mark_process_dead(python["pid"], path=tmp_path)
    assert _samples(collector)["writer_live", ()] == 7
    assert all(path.exists() for path in histories)


def test_a_corrupt_owned_file_is_reported_instead_of_skipped(tmp_path):
    directory = tmp_path / "rust" / "123-0"
    directory.mkdir(parents=True)
    broken = MmapedDict(str(directory / "counter_123.db"))
    try:
        broken.write_value("not a JSON sample key", 1, 0)
    finally:
        broken.close()
    with pytest.raises(json.JSONDecodeError):
        list(MultiProcessCollector(None, path=tmp_path).collect())


def test_import_before_directory_configuration_keeps_python_multiprocess_writes(
    tmp_path,
):
    # Exercise the launcher's real import order in a fresh interpreter. A
    # premature prometheus_client import would bind in-memory values instead.
    source = """
import os, sys
from tokenspeed.runtime.metrics.multiprocess import MultiProcessCollector
os.environ['PROMETHEUS_MULTIPROC_DIR'] = sys.argv[1]
from prometheus_client import Counter
Counter('late_directory_probe', 'Configured after process-wrapper import').inc(4)
values = [s.value for f in MultiProcessCollector(None, path=sys.argv[1]).collect()
          for s in f.samples if s.name == 'late_directory_probe_total']
assert values == [4], values
"""
    env = os.environ.copy()
    env.pop("PROMETHEUS_MULTIPROC_DIR", None)
    env.pop("prometheus_multiproc_dir", None)
    subprocess.run(
        [sys.executable, "-c", source, str(tmp_path)], env=env, check=True, timeout=10
    )
    assert list(tmp_path.glob("counter_*.db"))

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

"""Scheduler construction and interpreter shutdown regressions."""

import gc
import subprocess
import sys

import numpy as np
import pytest
from conftest import _make_k3_config
from tokenspeed_scheduler import RequestSpec, Scheduler


def test_scheduler_requires_explicit_config():
    with pytest.raises(TypeError, match="config"):
        Scheduler()


def test_scheduler_accepts_keyword_config():
    scheduler = Scheduler(config=_make_k3_config())
    assert scheduler.waiting_size() == 0


def test_plan_batch_views_keep_plan_and_arrays_alive():
    scheduler = Scheduler(config=_make_k3_config())
    spec = RequestSpec()
    spec.request_id = "view-life"
    spec.tokens = [10, 11, 12, 13, 14, 15]
    spec.max_new_tokens = 4
    scheduler.submit_requests([spec])

    plan = scheduler.next_execution_plan()
    batch = plan.forward[0]
    input_ids = batch.input_ids
    tables = batch.block_tables_arrays()
    expected_ids = np.array(input_ids, copy=True)
    expected_tables = {gid: np.array(arr, copy=True) for gid, arr in tables.items()}

    # Drop the ExecutionPlan and force GC; views and ndarrays must stay valid.
    del plan
    gc.collect()
    assert batch.request_ids == ["view-life"]
    assert np.array_equal(input_ids, expected_ids)
    for gid, expected in expected_tables.items():
        assert np.array_equal(tables[gid], expected)

    # Drop the ForwardBatch view too; ndarrays must still keep backing storage alive.
    del batch
    gc.collect()
    assert np.array_equal(input_ids, expected_ids)
    for gid, expected in expected_tables.items():
        assert np.array_equal(tables[gid], expected)


@pytest.mark.parametrize("freeze_gc", [False, True])
def test_import_does_not_leak_at_shutdown(freeze_gc):
    # Freezing GC exposes references retained by bound default arguments.
    # A child process is necessary to observe nanobind's shutdown diagnostics.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import gc\n"
            "import tokenspeed_scheduler\n"
            "gc.collect()\n"
            f"if {freeze_gc}: gc.freeze()\n",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "nanobind: leaked" not in result.stderr, result.stderr

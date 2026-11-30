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

from datetime import datetime, timezone

import pytest
from nvidia_kernel_schedule import should_run


def test_default_schedule_survives_delayed_execution():
    delayed = datetime(2026, 12, 1, 15, 30, tzinfo=timezone.utc)
    assert should_run("schedule", "0 0,6,9,12,15,18 * * *", "", delayed)
    assert not should_run("schedule", "7 * * * *", "", delayed)


def test_custom_hours_replace_defaults_and_follow_pacific_time():
    summer_six = datetime(2026, 7, 1, 13, 7, tzinfo=timezone.utc)
    winter_six = datetime(2026, 12, 1, 14, 7, tzinfo=timezone.utc)
    winter_seven = datetime(2026, 12, 1, 15, 7, tzinfo=timezone.utc)
    assert should_run("schedule", "7 * * * *", "0,6,12,18", summer_six)
    assert should_run("schedule", "7 * * * *", "0,6,12,18", winter_six)
    assert not should_run("schedule", "7 * * * *", "0,6,12,18", winter_seven)
    assert not should_run("schedule", "0 0,6,9,12,15,18 * * *", "0,6,12,18", winter_six)
    with pytest.raises(ValueError):
        should_run("schedule", "7 * * * *", "24", winter_six)


def test_manual_dispatch_is_not_restricted_by_scheduled_hours():
    now = datetime(2026, 12, 1, 15, 30, tzinfo=timezone.utc)
    assert should_run("workflow_dispatch", "", "0,6,12,18", now)
    assert should_run("workflow_dispatch", "", "", now)

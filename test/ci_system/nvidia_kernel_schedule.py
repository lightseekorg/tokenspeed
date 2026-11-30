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

"""Select NVIDIA kernel library runs from the configured Pacific hours."""

import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

DEFAULT_SCHEDULE = "0 0,6,9,12,15,18 * * *"
CUSTOM_SCHEDULE = "7 * * * *"


def should_run(event_name: str, schedule: str, hours: str, now: datetime) -> bool:
    """Keep default/manual runs, or select a custom hour using an aware time."""
    if event_name != "schedule":
        return True
    if not hours:
        return schedule == DEFAULT_SCHEDULE
    if schedule != CUSTOM_SCHEDULE:
        return False
    selected_hours = {int(hour) for hour in hours.split(",")}
    if not all(0 <= hour <= 23 for hour in selected_hours):
        raise ValueError("Scheduled hours must be between 0 and 23.")
    return now.astimezone(ZoneInfo("America/Los_Angeles")).hour in selected_hours


if __name__ == "__main__":
    selected = should_run(
        os.environ["GITHUB_EVENT_NAME"],
        os.environ["SCHEDULE"],
        os.environ["NVIDIA_KERNEL_LIBRARY_SCHEDULE_HOURS"],
        datetime.now(timezone.utc),
    )
    print(f"run={str(selected).lower()}")

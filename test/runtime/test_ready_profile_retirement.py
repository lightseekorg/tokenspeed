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

"""Ready retirement must not wait behind an unbounded profile STOP/export."""

import pytest

from tokenspeed.runtime.engine.profiler import Profiler
from tokenspeed.runtime.utils.server_args import ServerArgs


@pytest.mark.parametrize("engine_role", ["peer-decode", "local-decode", "prefill"])
@pytest.mark.parametrize("activities", [None, ["CPU"], ["CPU", "GPU"], ["MEM"]])
@pytest.mark.parametrize("profile_by_stage", [False, True])
def test_ready_refuses_synchronous_profiling_before_mutating_state(
    tmp_path, activities, profile_by_stage, engine_role
):
    args = ServerArgs(
        model="profile-fixture",
        disaggregation_mode="prefill" if engine_role == "prefill" else "decode",
        decode_consumption="peer" if engine_role == "peer-decode" else "local",
        decode_ready_config=(
            str(tmp_path / "pool.json") if engine_role == "peer-decode" else None
        ),
        decode_retraction_policy=(
            "disabled" if engine_role == "peer-decode" else "capacity"
        ),
        request_admission_session_config=(
            None if engine_role == "peer-decode" else str(tmp_path / "sessions.json")
        ),
    )
    args.mapping.rank = 0
    profiler = Profiler(
        server_args=args,
        device=None,
        attn_mapping=args.mapping.attn,
        sync_size=1,
        sync_group=None,
        host_spans=None,
    )
    result = profiler.init_profile(
        str(tmp_path / "traces"),
        None,
        3,
        activities,
        False,
        False,
        profile_by_stage,
        "ready-retirement",
    )
    assert not result.success
    assert "Ready" in result.message and "2-second" in result.message
    assert not profiler.profile_in_progress
    assert profiler.torch_profiler is None
    assert profiler.profiler_activities is None
    assert not (tmp_path / "traces").exists()

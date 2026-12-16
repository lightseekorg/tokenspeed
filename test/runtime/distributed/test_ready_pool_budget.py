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

"""Pool budgets emitted by the cross-host harness use native per-peer shares."""

import json
from test.runtime.distributed.test_pd_wire_crosshost_ready import (
    actor_command,
    load_plan,
)

import pytest

from tokenspeed.runtime.pd.decode_ready import ReadyPool

MIB = 1 << 20
QWEN_PARENT_BYTES = 9 * MIB


def plan_for(tmp_path):
    actors = {}
    for role in ("p", "d1", "d2"):
        actors[role] = {
            "host": "192.0.2.11" if role != "d2" else "192.0.2.12",
            "gpu": {"p": "0", "d1": "1,2", "d2": "0,1"}[role],
            "attention_tp": 1,
            "attention_dp": 1 if role == "p" else 2,
            "expert_parallel": 1,
            "python": "/test/venv/bin/python",
            "pythonpath": "/test/runtime",
            "model": "/test/model",
            "work_dir": str(tmp_path / role),
            "engine_args": [],
        }
    return {
        "actors": actors,
        "execution": "cuda_graph",
        "controller_host": "192.0.2.11",
        "frontend_port_base": 28000,
        "bootstrap_port": 28020,
        "d1_control_port": 28030,
        "d2_control_port": 28040,
        "control_key": "00" * 32,
        "startup_timeout_s": 60,
        "test_timeout_s": 60,
        "actor_timeout_s": 180,
    }


@pytest.mark.parametrize("role", ["d1", "d2"])
def test_explicit_qwen_budget_covers_real_parent_after_native_pool_division(
    tmp_path, role
):
    plan = plan_for(tmp_path)
    plan["ready_pool_max_transfer_bytes"] = 256 * MIB
    actor_command(plan, role, dist_init_port=28100, http_port=28101)
    pool = ReadyPool.load(str(tmp_path / role / "pool.json"))
    assert pool.transfer_share >= QWEN_PARENT_BYTES
    assert pool.max_transfer_bytes == 256 * MIB
    assert pool.transfer_share == 32 * MIB


def test_legacy_fixture_budget_does_not_fit_qwen_parent(tmp_path):
    plan = plan_for(tmp_path)
    actor_command(plan, "d1", dist_init_port=28100, http_port=28101)
    pool = ReadyPool.load(str(tmp_path / "d1/pool.json"))
    assert pool.max_transfer_bytes == 64 * MIB
    assert pool.transfer_share == 8 * MIB < QWEN_PARENT_BYTES


@pytest.mark.parametrize("budget", [0, -1, True, "268435456", 2**63, 7])
def test_plan_rejects_invalid_or_zero_per_direction_budget(tmp_path, budget):
    plan = plan_for(tmp_path)
    plan["ready_pool_max_transfer_bytes"] = budget
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="transfer budget"):
        load_plan(path)

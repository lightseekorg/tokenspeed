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

"""How ``ProcessGroupManager`` creates device groups: split off the bound world
everywhere but gfx1250, where each initializes its own communicator.

CPU-only: ``dist.new_group`` and the default group are fakes.
"""

import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.distributed import process_group_manager as pgm  # noqa: E402

DEVICE = torch.device("cuda", 3)


@pytest.fixture
def fake_world(monkeypatch):
    default_pg = SimpleNamespace(bound_device_id=DEVICE)
    calls = []

    def new_group(ranks, **kwargs):
        calls.append((ranks, kwargs, default_pg.bound_device_id))
        return object()

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed.distributed_c10d, "_get_default_group", lambda: default_pg
    )
    monkeypatch.setattr(torch.distributed, "new_group", new_group)
    return default_pg, calls


@pytest.mark.parametrize("cdna5", [False, True])
def test_device_group_splits_off_the_world_except_on_gfx1250(
    monkeypatch, fake_world, cdna5
):
    default_pg, calls = fake_world
    monkeypatch.setattr(
        pgm, "current_platform", lambda: SimpleNamespace(is_cdna5=cdna5)
    )

    pgm.ProcessGroupManager()._new_device_group((0, 1, 2, 3), timeout=None)

    ((ranks, kwargs, bound_during_creation),) = calls
    assert ranks == (0, 1, 2, 3)
    assert kwargs["backend"] == "nccl"
    if cdna5:
        # No bound world to split from; the group binds the device itself,
        # so its communicator initializes eagerly.
        assert bound_during_creation is None
        assert kwargs["device_id"] == DEVICE
    else:
        assert bound_during_creation == DEVICE
        assert "device_id" not in kwargs
    assert default_pg.bound_device_id == DEVICE


def test_unbound_world_creates_groups_without_probing_the_platform(
    monkeypatch, fake_world
):
    default_pg, calls = fake_world
    default_pg.bound_device_id = None

    def unprobed():
        raise AssertionError("an unbound world has no split to skip")

    monkeypatch.setattr(pgm, "current_platform", unprobed)

    pgm.ProcessGroupManager()._new_device_group((0, 1), timeout=None)

    ((ranks, kwargs, bound_during_creation),) = calls
    assert ranks == (0, 1)
    assert bound_during_creation is None
    assert "device_id" not in kwargs

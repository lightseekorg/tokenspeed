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

"""CPU checks for allocation ownership when CUDA and cuBLAS are unavailable."""

from contextlib import contextmanager, nullcontext

import pytest
import torch
from tokenspeed_kernel import workspace


class CpuWorkspaceOwner:
    def __init__(self):
        self.active = False
        self.tensors = []
        self.managed = []

    @contextmanager
    def region(self):
        assert not self.active
        self.active = True
        try:
            yield
        finally:
            self.active = False

    def prepare(self):
        self.tensors.append(torch.tensor([19, 71], dtype=torch.int64))
        self.managed.append(self.active)


@pytest.fixture
def owner(monkeypatch):
    value = CpuWorkspaceOwner()
    monkeypatch.setattr(workspace, "_workspace_region_factory", value.region)
    monkeypatch.setattr(torch.version, "cuda", "unavailable-in-cpu-test")
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    # Only the GPU-native preparation is replaced; the owner and Torch tensors are real.
    from tokenspeed_kernel.thirdparty.cuda import blas_workspace

    monkeypatch.setattr(blas_workspace, "prepare", value.prepare)
    return value


def test_blas_workspace_is_owned_by_registered_cpu_backed_region(owner):
    workspace.prepare_torch_blas_workspace(torch.device("cuda", 0))
    assert owner.managed == [True]
    assert not owner.active
    assert torch.equal(owner.tensors[0], torch.tensor([19, 71]))
    # The math and ordinary output allocation remain outside the preparation scope.
    result = torch.ones(2, 2) @ torch.ones(2, 2)
    assert not owner.active and torch.equal(result, torch.full((2, 2), 2.0))


def test_cpu_execution_does_not_allocate_blas_workspaces(owner):
    workspace.prepare_torch_blas_workspace(torch.device("cpu"))
    assert owner.tensors == []


def test_unregistered_standalone_execution_does_not_allocate(owner, monkeypatch):
    monkeypatch.setattr(workspace, "_workspace_region_factory", None)
    workspace.prepare_torch_blas_workspace(torch.device("cuda", 0))
    assert owner.tensors == []


def test_capture_reuses_prepared_workspaces_without_switching_allocator(
    owner, monkeypatch
):
    workspace.prepare_torch_blas_workspace(torch.device("cuda", 0))
    pointer = owner.tensors[0].data_ptr()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    workspace.prepare_torch_blas_workspace(torch.device("cuda", 0))
    assert len(owner.tensors) == 1 and owner.tensors[0].data_ptr() == pointer
    assert not owner.active

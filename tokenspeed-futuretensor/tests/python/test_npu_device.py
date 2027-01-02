"""Device selection: CUDA and Ascend NPU devices, and torch.npu in place of torch.cuda."""

import contextlib
from unittest import mock

import pytest
import torch

from futuretensor._runtime import devices

from support import run_ranks


class FakeNpu:
    """What device selection asks of ``torch.npu``, answered for a host with two devices."""

    def __init__(self, current):
        self.current = current
        self.available = True
        self.entered = []

    def is_available(self):
        return self.available

    def current_device(self):
        return self.current

    @contextlib.contextmanager
    def device(self, device):
        if device.index >= 2:
            raise RuntimeError("Invalid device ID.\nCheck the device count.")
        self.entered.append(device)
        yield


@contextlib.contextmanager
def npu_host(current):
    """Make this process one of a host with Ascend NPUs, as under torch_npu; yields its ``torch.npu``.

    Stock PyTorch knows "npu" devices once its PrivateUse1 backend has that name. The name cannot be taken
    back, so a check that needs it runs in a process of its own.
    """
    torch.utils.rename_privateuse1_backend("npu")
    npu = FakeNpu(current)
    with mock.patch.object(torch, "npu", npu, create=True):
        yield npu


def test_cuda_device_is_selected(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    assert devices.device_module("cuda:0") is torch.cuda
    assert devices.usable_device(devices.supported_device("cuda:0")) == torch.device("cuda:0")
    # A device without an index is the current one.
    assert devices.usable_device(devices.supported_device("cuda")) == torch.device("cuda:1")


def test_device_other_than_cuda_or_npu_is_rejected():
    with pytest.raises(ValueError, match="^Unsupported device='cpu'"):
        devices.supported_device("cpu")


def test_npu_device_is_selected():
    run_ranks(select_npu_devices, ranks=1)


def select_npu_devices():
    with npu_host(current=1) as npu:
        assert devices.device_module("npu:0") is npu
        assert devices.device_module("cuda:0") is torch.cuda
        assert devices.usable_device(devices.supported_device("npu:0")) == torch.device("npu:0")
        assert devices.usable_device(devices.supported_device("npu")) == torch.device("npu:1")
        assert npu.entered == [torch.device("npu:0"), torch.device("npu:1")]
        with pytest.raises(ValueError, match=r"^Invalid device='npu:2': Invalid device ID\.$"):
            devices.usable_device(torch.device("npu:2"))


def test_unusable_device_falls_back_to_a_type_this_pytorch_drives():
    run_ranks(fall_back_from_unusable_devices, ranks=1)


def fall_back_from_unusable_devices():
    with npu_host(current=1) as npu, mock.patch.object(torch.cuda, "is_available", lambda: False):
        # PyTorch is built without CUDA on an NPU host: asking torch.cuda for its current device raises.
        for unusable in ("cuda:0", "npu:2", "cpu", None):
            assert devices.fallback_device(unusable) == torch.device("npu:1")
        npu.available = False
        with mock.patch.object(torch.cuda, "current_device", lambda: 0):
            assert devices.fallback_device("npu:0") == torch.device("cuda:0")

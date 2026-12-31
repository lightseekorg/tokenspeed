"""Choose between torch.cuda and torch.npu for the device a loader delivers to."""

from typing import Union

import torch

DeviceLike = Union[int, str, torch.device]

# CUDA covers ROCm/HIP builds of PyTorch as well; torch_npu adds the npu type for Ascend devices.
SUPPORTED_DEVICE_TYPES = ("cuda", "npu")


def device_module(device: DeviceLike):
    """Return ``torch.npu`` for an Ascend NPU device and ``torch.cuda`` for any other.

    The two have the calls the loader makes in common: ``device``, ``current_device``, ``current_stream``,
    ``mem_get_info`` and ``get_device_properties``.
    """
    device = torch.device(device)
    if device.type != "npu":
        return torch.cuda
    try:
        return torch.npu
    except AttributeError as error:
        raise ValueError(f"Unsupported device='{device}', torch.npu is not available: import torch_npu") from error


def supported_device(device: DeviceLike) -> torch.device:
    """Return ``device`` as a torch.device; raises ValueError unless it is a CUDA or an Ascend NPU device."""
    device = torch.device(device)
    if device.type not in SUPPORTED_DEVICE_TYPES:
        raise ValueError(f"Unsupported device='{device}', use a CUDA or an Ascend NPU device")
    return device


def usable_device(device: torch.device) -> torch.device:
    """Return ``device`` with its index, the current one if it has none; raises ValueError if it cannot be used."""
    module = device_module(device)
    try:
        if device.index is None:
            device = torch.device(device.type, module.current_device())
        with module.device(device):
            pass
    except Exception as error:
        raise ValueError(f"Invalid device='{device}': {str(error).splitlines()[0]}") from error
    return device


def shares_reads(device: torch.device) -> bool:
    """Whether the ranks of a process group on such devices read each tensor once and transfer it to one another.

    That takes the host RMA of NCCL or RCCL 2.29, which HCCL (CANN 9.2) lacks: every Ascend NPU rank reads
    the tensors it selected itself.
    """
    return device.type != "npu"

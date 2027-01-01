"""Find the torch module that drives a device: torch.cuda for CUDA and ROCm, torch.npu for Ascend NPUs."""

import torch

SUPPORTED_DEVICE_TYPES = ("cuda", "npu")


def device_module(device):
    """Return torch.npu for an NPU device and torch.cuda for any other; raises ValueError without torch.npu."""
    if torch.device(device).type != "npu":
        return torch.cuda
    if not hasattr(torch, "npu"):
        raise ValueError(f"Unsupported device='{device}': torch.npu is not available, import torch_npu first")
    return torch.npu


def device_label(device) -> str:
    """Name the kind of device in a message."""
    return "NPU" if torch.device(device).type == "npu" else "CUDA"


def supported_device(device) -> torch.device:
    """Convert to a torch.device; raises ValueError unless it is a CUDA or NPU device."""
    device = torch.device(device)
    if device.type not in SUPPORTED_DEVICE_TYPES:
        raise ValueError(f"Unsupported device='{device}', only CUDA and NPU devices are supported")
    return device


def usable_device(device) -> torch.device:
    """Return the device, with the current index if it has none; raises ValueError if it cannot be selected."""
    device = supported_device(device)
    module = device_module(device)
    if device.index is None:
        device = torch.device(device.type, module.current_device())
    try:
        with module.device(device):
            pass
    except Exception as error:
        raise ValueError(f"Invalid device='{device}': {str(error).splitlines()[0]}") from error
    return device


def _drives(device_type) -> bool:
    """Whether this PyTorch has the module of the device type, and the module has a device to use."""
    module = getattr(torch, device_type, None)
    return module is not None and module.is_available()


def fallback_device(device) -> torch.device:
    """Return the current device for a rank to tell its peers that ``device`` is unusable.

    It has the type asked for if this PyTorch drives it, and otherwise NPU where torch_npu does, else CUDA.
    """
    try:
        device_type = torch.device(device).type
    except (RuntimeError, TypeError, ValueError):
        device_type = None
    if device_type not in SUPPORTED_DEVICE_TYPES or not _drives(device_type):
        # torch_npu adds torch.npu to a PyTorch built without CUDA, where asking torch.cuda for a device raises.
        device_type = "npu" if _drives("npu") else "cuda"
    return torch.device(device_type, device_module(device_type).current_device())

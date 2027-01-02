"""Load safetensors onto CUDA or Ascend NPU devices across one or more ranks."""

from futuretensor._runtime.loading import Backend
from futuretensor._runtime.loading import safe_open
from futuretensor._runtime.mooncake import MooncakeBackend

__all__ = ["Backend", "MooncakeBackend", "safe_open"]

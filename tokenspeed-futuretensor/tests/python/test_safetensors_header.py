"""Diagnostics for invalid payloads and unsupported tensor types."""

import re

import pytest

from futuretensor._runtime import loading as loader_module

from support import byte_tensors
from support import write_safetensors


def test_unusable_file_is_rejected_with_its_path(machine, tmp_path):
    path = write_safetensors(tmp_path / "broken.safetensors", byte_tensors({"only": 9}), bytes(8))
    with pytest.raises(ValueError, match=f"Invalid safetensors file='{re.escape(path)}': .*payload end"):
        machine.prepare(path)


def test_tensor_of_a_type_this_pytorch_lacks_is_rejected(machine, tmp_path, monkeypatch):
    monkeypatch.delitem(loader_module.SAFETENSORS_TO_TORCH_DTYPE, "I8")
    path = write_safetensors(tmp_path / "bytes.safetensors", byte_tensors({"signed": 4}, dtype="I8"), bytes(4))
    with pytest.raises(ValueError, match="unsupported dtype='I8' of tensor='signed'"):
        machine.prepare(path)

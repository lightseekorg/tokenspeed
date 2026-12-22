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

"""CANN mappings for device kernels that read host tensors in place."""

import acl
import torch


def register(tensor: torch.Tensor) -> None:
    """Map a page-aligned CPU tensor's backing storage on the current NPU."""
    storage = tensor.untyped_storage()
    # ACL_HOST_REG_MAPPED registers the allocation for direct AI Core loads.
    status = acl.rt.host_register_v2(storage.data_ptr(), storage.nbytes(), 0x2)
    if status:
        raise RuntimeError(
            f"aclrtHostRegisterV2({storage.nbytes()} bytes) failed with {status}"
        )


def unregister(tensor: torch.Tensor) -> None:
    """Remove a host mapping while the backing tensor is still alive."""
    status = acl.rt.host_unregister(tensor.untyped_storage().data_ptr())
    if status:
        raise RuntimeError(f"aclrtHostUnregister failed with {status}")


def device_pointer(tensor: torch.Tensor) -> int:
    """Return the mapped device address of the first element of a host view."""
    base = tensor.untyped_storage().data_ptr()
    address, status = acl.rt.host_get_device_pointer(base, 0)
    if status:
        raise RuntimeError(f"aclrtHostGetDevicePointer failed with {status}")
    return address + (tensor.data_ptr() - base)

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

from __future__ import annotations

import ctypes
import logging
import re

logger = logging.getLogger(__name__)

# DCMI's TOPO_INFO_MAX_LENTH; length is an output, not a buffer-size input.
_TOPO_INFO_MAX_LENGTH = 32


def _parse_cpu_list(value: str) -> tuple[int, ...]:
    """Expand DCMI ranges, including non-contiguous x86 SMT CPU sets."""
    if not value.strip():
        return ()
    cpus: set[int] = set()
    for part in value.strip().split(","):
        match = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", part.strip())
        if match is None:
            raise ValueError(f"Invalid DCMI CPU range: {part!r}")
        start = int(match[1])
        end = int(match[2]) if match[2] is not None else start
        if end < start:
            raise ValueError(f"Reversed DCMI CPU range: {part!r}")
        cpus.update(range(start, end + 1))
    return tuple(sorted(cpus))


def _check_status(operation: str, status: int) -> None:
    if status != 0:
        raise RuntimeError(f"{operation} returned {status}")


def detect_npu_cpu_affinity(device_count: int) -> tuple[tuple[int, ...], ...]:
    """Query affinity by Torch-visible ordinal after PTA initializes ACL.

    ACL resolves visibility/container remapping; DCMI resolves physical chip IDs
    to card/chip pairs. Neither CPU architecture nor card numbering is assumed.
    Unsupported topology queries (including A3 SuperPoD) leave affinity unset.
    """
    try:
        acl = ctypes.CDLL("libascendcl.so")
        dcmi = ctypes.CDLL("libdcmi.so")
        try:
            get_physical_id = acl.aclrtGetPhyDevIdByUserDevId
        except AttributeError:
            # Older CANN uses this misleading name for the same user-ID API.
            # See aclcppdevg_03_2060 in the CANN Runtime API reference.
            get_physical_id = acl.aclrtGetPhyDevIdByLogicDevId
        get_physical_id.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
        get_physical_id.restype = ctypes.c_int
        dcmi.dcmi_init.argtypes = []
        dcmi.dcmi_init.restype = ctypes.c_int
        get_card_chip = dcmi.dcmi_get_card_id_device_id_from_phyid
        get_card_chip.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_uint,
        ]
        get_card_chip.restype = ctypes.c_int
        get_affinity = dcmi.dcmi_get_affinity_cpu_info_by_device_id
        get_affinity.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char),
            ctypes.POINTER(ctypes.c_int),
        ]
        get_affinity.restype = ctypes.c_int
        _check_status("dcmi_init", dcmi.dcmi_init())
    except (OSError, AttributeError, RuntimeError) as exc:
        logger.warning(f"NPU CPU affinity unavailable: {exc}")
        return ()

    result: list[tuple[int, ...]] = []
    for user_device_id in range(device_count):
        try:
            physical_id = ctypes.c_int32(-1)
            _check_status(
                "ACL physical device lookup",
                get_physical_id(user_device_id, ctypes.byref(physical_id)),
            )
            if physical_id.value < 0:
                raise ValueError(f"Invalid physical device ID: {physical_id.value}")
            card_id, chip_id = ctypes.c_int(-1), ctypes.c_int(-1)
            _check_status(
                "DCMI card/chip lookup",
                get_card_chip(
                    ctypes.byref(card_id), ctypes.byref(chip_id), physical_id.value
                ),
            )
            if card_id.value < 0 or chip_id.value < 0:
                raise ValueError("DCMI returned an invalid card/chip ID")
            buffer = ctypes.create_string_buffer(_TOPO_INFO_MAX_LENGTH)
            length = ctypes.c_int()
            _check_status(
                "DCMI CPU affinity lookup",
                get_affinity(
                    card_id.value, chip_id.value, buffer, ctypes.byref(length)
                ),
            )
            if not 0 <= length.value < len(buffer):
                raise ValueError(f"Invalid DCMI CPU list length: {length.value}")
            result.append(_parse_cpu_list(buffer.value.decode("ascii")))
        except (RuntimeError, ValueError) as exc:
            logger.warning(f"NPU {user_device_id} CPU affinity unavailable: {exc}")
            # Keep the ordinal even when one device's query fails.
            result.append(())
    return tuple(result)

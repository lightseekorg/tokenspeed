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

"""The admission kernels' registrations: one portable leaf, NVIDIA's and Ascend 950's."""

from dataclasses import replace

import pytest
import torch
from tokenspeed_kernel.ops import metadata
from tokenspeed_kernel.ops.metadata import admission
from tokenspeed_kernel.registry import KernelRegistry
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

SIGNATURES = {
    "reset_request_rows": format_signature(rows=dense_tensor_format(torch.int64)),
    "bind_stop_rows": format_signature(token_ids=dense_tensor_format(torch.int32)),
    "prefill_input_rows": format_signature(positions=dense_tensor_format(torch.int64)),
}


@pytest.mark.parametrize(
    ("vendor", "device_name", "offered"),
    [
        ("ascend", "Ascend950PR", True),
        ("ascend", "Ascend910B3", False),
        ("nvidia", "NVIDIA H100", True),
        ("amd", "AMD Instinct MI350X", False),
    ],
)
@pytest.mark.parametrize("mode", SIGNATURES)
def test_ascend_keeps_its_950_gate_and_nvidia_joins_it(
    monkeypatch, h100_platform, mode, vendor, device_name, offered
):
    platform = replace(h100_platform, vendor=vendor, device_name=device_name)
    monkeypatch.setattr(admission, "current_platform", lambda: platform)
    if platform.is_npu:
        assert offered is platform.is_ascend_950
    kernels = KernelRegistry.get().get_for_operator(
        "metadata", mode, platform=platform, format_signature=SIGNATURES[mode]
    )
    assert bool(kernels) is offered


@pytest.mark.parametrize("mode", SIGNATURES)
def test_nvidia_registers_the_same_leaf(mode):
    registry = KernelRegistry.get()
    spec = registry.get_by_name(f"triton_{mode}")
    assert spec.capability.vendors == frozenset({"nvidia"})
    assert spec.availability is None
    assert registry.get_impl(f"triton_{mode}") is getattr(
        admission, f"ascend_triton_{mode}"
    )


@pytest.fixture
def uncached_offers():
    metadata._offers.cache_clear()
    yield
    metadata._offers.cache_clear()


@pytest.mark.parametrize(
    ("vendor", "device_name", "device", "offered"),
    [
        ("nvidia", "NVIDIA H100", "cuda:0", True),
        ("nvidia", "NVIDIA H100", "xpu:0", False),
        ("nvidia", "NVIDIA H100", "cpu", False),
        ("ascend", "Ascend950PR", "cuda:0", False),
    ],
)
def test_only_the_platforms_own_device_stages_admission_in_one_launch(
    monkeypatch, uncached_offers, h100_platform, vendor, device_name, device, offered
):
    platform = replace(h100_platform, vendor=vendor, device_name=device_name)
    monkeypatch.setattr(admission, "current_platform", lambda: platform)
    monkeypatch.setattr(metadata, "current_platform", lambda: platform)
    assert metadata.fuses_admission_rows(device) is offered
    assert metadata.stages_packed_prefill_inputs(device) is offered


@pytest.mark.parametrize(
    ("vendor", "device_name", "offered"),
    [("ascend", "Ascend950PR", True), ("nvidia", "NVIDIA H100", False)],
)
def test_ascend_950_offers_the_one_launch_admission_on_npu_tensors(
    monkeypatch, uncached_offers, h100_platform, vendor, device_name, offered
):
    # Plain torch cannot parse an ``npu`` device string, so query by device type.
    platform = replace(h100_platform, vendor=vendor, device_name=device_name)
    monkeypatch.setattr(admission, "current_platform", lambda: platform)
    monkeypatch.setattr(metadata, "current_platform", lambda: platform)
    for mode, signature in SIGNATURES.items():
        assert metadata._offers("npu", mode, signature) is offered


@pytest.mark.parametrize("device", ["cpu", "xpu:0"])
def test_a_host_without_an_accelerator_keeps_the_per_field_admission(
    monkeypatch, uncached_offers, device
):
    def no_accelerator():
        raise RuntimeError("no accelerator")

    monkeypatch.setattr(metadata, "current_platform", no_accelerator)
    assert not metadata.fuses_admission_rows(device)
    assert not metadata.stages_packed_prefill_inputs(device)


def test_cpu_chain_handoff_reuses_bound_tables():
    window = torch.tensor([[2, 1, 0], [1, 2, 3]], dtype=torch.int32)
    samples = window[:, 1:].contiguous()
    ready = torch.ones(2, dtype=torch.bool)
    probs = torch.ones(2, 2, 4)
    consume = metadata.prepare_draft_handoff(
        window, samples, probs, ready, torch.zeros_like(ready), vocab=4, start=0
    )
    slots = torch.tensor([1, 0])
    assert consume(slots, [1, -1]).tolist() == [False, False]
    assert ready.tolist() == [True, False]
    assert samples.tolist() == [[1, 0], [-2, -2]]
    probs[0, 0, 1] = 0
    assert consume(slots, [1, 2]).tolist() == [True, True]
    assert samples.tolist() == [[-2, -2], [-2, -2]]

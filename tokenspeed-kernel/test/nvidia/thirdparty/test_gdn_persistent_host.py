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

"""NVIDIA host dispatch must prepare without allocating CUDA memory."""

import pytest
import tokenspeed_kernel.persistent as persistent
import torch

pytest.importorskip("flashinfer")


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_prefill_host_preparation_uses_imported_workspace_cache_without_cuda(
    enable_pdl, monkeypatch
):
    from tokenspeed_kernel import platform

    hopper = platform.PlatformInfo(
        vendor="nvidia",
        arch_version=platform.ArchVersion(9, 0),
        device_name="CPU host preparation",
        device_count=0,
        total_memory=0,
        memory_bandwidth=0,
        sm_count=0,
        max_threads_per_sm=0,
        max_shared_memory_per_sm=0,
    )
    monkeypatch.setattr(platform, "current_platform", lambda: hopper)
    import importlib.util
    from pathlib import Path

    # Load this host adapter without the package's GPU kernel registration.
    path = Path(persistent.__file__).parent / "ops/attention/gdn/_flashinfer/adapter.py"
    spec = importlib.util.spec_from_file_location("gdn_host_preparation", path)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)

    assert not torch.cuda.is_initialized()
    adapter._prefill_runner.cache_clear()
    try:
        adapter._prefill_runner(enable_pdl)
        assert not torch.cuda.is_initialized()
    finally:
        adapter._prefill_runner.cache_clear()

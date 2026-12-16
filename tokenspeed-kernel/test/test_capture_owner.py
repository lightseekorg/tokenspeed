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

"""Graph-owned resources on devices without a CUDA/HIP capture arena."""

import gc
import weakref

import pytest
import torch
from tokenspeed_kernel.workspace import (
    capture_session,
    current_capture_owner,
    retain_for_capture,
)


def test_capture_owner_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class Owner:
        pass

    outer = Owner()
    inner = Owner()
    resource = Owner()
    ref = weakref.ref(resource)
    with capture_session(outer):
        assert current_capture_owner() is outer
        retain_for_capture(resource)
        with pytest.raises(ValueError, match="aborted capture"), capture_session(inner):
            assert current_capture_owner() is inner
            raise ValueError("aborted capture")
        assert current_capture_owner() is outer
    with pytest.raises(RuntimeError, match="capture_session"):
        current_capture_owner()

    del resource
    del inner
    gc.collect()
    assert ref() is not None
    del outer
    gc.collect()
    assert ref() is None

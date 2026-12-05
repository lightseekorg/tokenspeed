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

"""A KDA layer whose input projection stores the output gate's sigmoids hands
them to the o-projection GEMV, which applies the gated norm; other rows keep
the verify's norm."""

import os
import sys
from types import SimpleNamespace
from unittest import mock

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.models import kimi_k3  # noqa: E402


def _attention(gate_sigmoid):
    attention = mock.Mock(spec=kimi_k3.KimiLinearKDA)
    attention.qkv_parallel = None
    attention.output_parallel = None
    attention.local_num_heads = 12
    attention.head_dim = 128
    attention._o_proj_gate_sigmoid.return_value = gate_sigmoid
    projection = torch.randn(8, 6288)
    attention._project_qkvfab.return_value = (
        projection[:, :4608],
        projection[:, 4608:6144],
        projection[:, 6144:6272],
        projection[:, 6272:6284],
    )
    attention._recurrent_core.return_value = torch.randn(8, 1536)
    attention._o_proj_applies_output_norm.return_value = False
    attention.o_proj = mock.Mock(return_value=(torch.zeros(8, 7168), None))
    attention.o_proj.weight = torch.empty(7168, 1536)
    attention.o_proj.supports_fp8_group128_input = False
    attention.o_norm = SimpleNamespace(weight=torch.ones(128), variance_epsilon=1e-5)
    return attention


def _forward(attention):
    hidden = torch.randn(8, 7168)
    with mock.patch.object(kimi_k3, "mv_rmsnorm_gated") as gated:
        gated.side_effect = lambda *args: args[-1]
        output = kimi_k3.KimiLinearKDA.forward(
            attention, None, hidden, object(), None, projection_out=None
        )
    return output, gated


def test_decode_rows_apply_the_gated_norm_from_the_projection_sigmoids():
    sigmoids = torch.empty(8, 1536)
    attention = _attention(sigmoids)

    output, gated = _forward(attention)

    assert attention._project_qkvfab.call_args.kwargs["gate_sigmoid"] is sigmoids
    # The verify leaves the norm to the o-projection.
    assert attention._recurrent_core.call_args.args[-1] is None
    core, gate_sigmoid, norm_weight, weight, eps, out = gated.call_args.args
    assert core is attention._recurrent_core.return_value
    assert gate_sigmoid is sigmoids
    assert norm_weight is attention.o_norm.weight
    assert weight is attention.o_proj.weight
    assert eps == attention.o_norm.variance_epsilon
    assert output is out and out.shape == (8, 7168)
    attention.o_proj.assert_not_called()


def test_rows_without_the_sigmoids_keep_the_verify_norm():
    attention = _attention(None)

    output, gated = _forward(attention)

    assert attention._project_qkvfab.call_args.kwargs["gate_sigmoid"] is None
    assert (
        attention._recurrent_core.call_args.args[-1]
        is attention._output_norm.return_value
    )
    gated.assert_not_called()
    assert output is attention.o_proj.return_value[0]

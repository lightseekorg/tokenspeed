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

"""A KVP decode that projects its partials first merges like one that projects
after the merge.

Every rank of a KVP group of eight is emulated on one device, each with its
partials of all 96 gathered heads. Only the exchange is stubbed: a merge that
reads every rank's payload as that rank would send it, so the owner's heads
come out of the real projection, combine and gate code either way.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed_kernel.ops.attention.mla import mla_project_value

from tokenspeed.runtime.layers.attention.dcp import comm
from tokenspeed.runtime.models import glm5

DEGREE, HEADS, LATENT, VALUE, TOKENS = 8, 12, 512, 128, 18
GATHERED = DEGREE * HEADS
GROUP = tuple(range(DEGREE))
BF16 = torch.bfloat16


def _merge(payloads, lses, owner: int) -> torch.Tensor:
    """The owner's heads of every rank's payload, LSE-weighted in FP32."""
    heads = slice(owner * HEADS, (owner + 1) * HEADS)
    lse = torch.stack([rank_lse[:, heads] for rank_lse in lses]).float()
    values = torch.stack([payload[:, heads].float() for payload in payloads])
    return (values * torch.softmax(lse, dim=0)[..., None]).sum(0)


def _cpu_sigmoid_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return x.copy_(x.float() * torch.sigmoid(gate.float()))


@pytest.mark.parametrize("gated", [False, True], ids=["no-gate", "gate"])
def test_project_first_merges_like_projecting_after(monkeypatch, gated: bool):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        import tokenspeed_kernel.ops.activation.triton as activation

        monkeypatch.setattr(activation, "sigmoid_mul", _cpu_sigmoid_mul)
    generator = torch.Generator(device=device).manual_seed(3)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator, device=device)

    partials = [randn(TOKENS, GATHERED, LATENT).to(BF16) for _ in GROUP]
    lses = [3 * randn(TOKENS, GATHERED) for _ in GROUP]
    lses[2][0] = -torch.inf
    stored = (0.05 * randn(GATHERED, VALUE, LATENT)).to(BF16)
    owner = 5
    gate = None
    if gated:
        gate = randn(TOKENS, 2 * HEADS * VALUE).to(BF16)[:, HEADS * VALUE :]
    payload_widths = []

    def exchange(values, lse, *, group, rank, sink, keep_all_heads):
        assert (group, rank, sink, keep_all_heads) == (GROUP, owner, None, False)
        payload_widths.append(values.shape[-1])
        if values.shape[-1] == VALUE:
            payloads = [
                mla_project_value(partial, stored.transpose(1, 2)).view_as(values)
                for partial in partials
            ]
        else:
            payloads = list(partials)
        payloads[owner] = values
        return _merge(payloads, lses, owner).to(values.dtype)

    monkeypatch.setattr(comm, "combine_attention_partials", exchange)

    def decode(group_weight: torch.Tensor | None) -> torch.Tensor:
        out = torch.empty(TOKENS, HEADS * VALUE, device=device, dtype=BF16)
        local = stored[owner * HEADS : (owner + 1) * HEADS].transpose(1, 2)
        returned = comm.combine_project_attention_partials(
            partials[owner],
            lses[owner],
            group=GROUP,
            rank=owner,
            projection=comm.ValueProjection(
                weight=local, gate=gate, out=out, group_weight=group_weight
            ),
        )
        assert returned.data_ptr() == out.data_ptr()
        return out

    after = decode(None)
    first = decode(stored.transpose(1, 2))

    assert payload_widths == [LATENT, VALUE]
    exact = [torch.einsum("thk,hvk->thv", p.float(), stored.float()) for p in partials]
    want = _merge(exact, lses, owner).reshape(TOKENS, -1)
    if gate is not None:
        want = want * torch.sigmoid(gate.float())
    scale = want.square().mean().sqrt()
    for got in (after, first):
        assert ((got.float() - want).square().mean().sqrt() / scale).item() < 5e-3


class _Attention(glm5.GlmDsaSparseAttentionMixin):
    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight

    def owned_decode_value_weight(self) -> torch.Tensor:
        return self.weight


def test_group_value_weight_gathers_k_major_heads_in_group_order(monkeypatch):
    stored = torch.randn(DEGREE, HEADS, VALUE, LATENT)
    rank = 3
    attention = _Attention(stored[rank].transpose(1, 2))

    def all_gather(tensor, group, dim):
        assert group == GROUP and dim == 0 and torch.equal(tensor, stored[rank])
        return stored.flatten(0, 1).clone()

    monkeypatch.setattr(glm5, "all_gather", all_gather)
    assert attention._group_value_weight is None
    attention.prepare_group_value_weight(GROUP)

    weight = attention._group_value_weight
    assert weight.shape == (GATHERED, LATENT, VALUE)
    assert weight.transpose(1, 2).is_contiguous()
    assert torch.equal(weight, stored.flatten(0, 1).transpose(1, 2))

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

"""Ascend implementation of XGrammar's packed vocabulary mask."""

import warnings

import torch
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_format_signature


@register_kernel(
    "sampling",
    "apply_vocab_mask",
    name="ascend_apply_vocab_mask",
    solution="ascend",
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    signatures={
        dense_format_signature(("logits", "mask"), (dtype, torch.int32))
        for dtype in (torch.float16, torch.bfloat16, torch.float32)
    },
    priority=Priority.SPECIALIZED,
)
def ascend_apply_vocab_mask(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
    """Fill disallowed logits with -inf while preserving any uncovered suffix."""
    if vocab_mask.device != logits.device:
        raise ValueError("logits and vocab_mask must be on the same device")
    width = vocab_mask.shape[-1] * 32
    if width < logits.shape[-1]:
        warnings.warn(
            f"The bitmask covers only {width} tokens but logits have {logits.shape[-1]}, "
            f"so logits[..., {width}:] are left unmasked.",
            stacklevel=2,
        )
    # Generate the bit weights on device so graph capture needs no host copy.
    low_bits = 2 ** torch.arange(31, dtype=torch.int32, device=logits.device)
    sign_bit = low_bits.new_full((1,), torch.iinfo(torch.int32).min)
    bit_values = torch.cat((low_bits, sign_bit))
    bits = torch.bitwise_and(vocab_mask.unsqueeze(-1), bit_values).flatten(-2)
    logits[..., :width].masked_fill_(bits[..., : logits.shape[-1]] == 0, -torch.inf)

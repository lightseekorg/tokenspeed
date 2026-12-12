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

"""Record buffers and kernel calls shared by the fused KDA verify step and window tests.

A window of one token is the step kernel, so both tests build the same
sentinel-filled records and call the same registered verify through
``x["window"]``. Each test keeps its own inputs, split-producer reference and
comparison, which hold numerical contracts the two do not share.
"""

import torch
import torch.nn.functional as F  # noqa: N812
from kda_retained_reference import prepare_history, replay_length, snapshot
from tokenspeed_kernel.ops.attention.kda import (
    KdaOutputNorm,
    KdaQkvRing,
    KdaRetainedHistory,
    KdaRetainedRecords,
    kda_fused_paged_verify,
)

HEADS, DIM, RANK = 12, 128, 128
WIDTH = HEADS * DIM
# q|k|v|g, f_a, beta and padding, as in the Kimi-K3 TP8 projection row.
PROJECTION = 4 * WIDTH + RANK + HEADS + 4
CORRECTION_FILL, KEY_GATE_FILL, ORIGINAL_FILL = 13.0, 5.0, 3.0
CORRECTION_ROW_PAD, KEY_GATE_ROW_PAD = 16, 32


def make_records(x, *, capacity=1, correction_stride=1, history_length=0):
    """Sentinel-filled request records, with padding around each slot.

    With ``history_length``, every slot first holds that many accepted records.
    """
    slots = x["slots"]
    correction_rows = torch.full(
        (slots, capacity * WIDTH * correction_stride + CORRECTION_ROW_PAD),
        CORRECTION_FILL,
        device="cuda",
    )
    key_gate_rows = torch.full(
        (slots, capacity * 2 * WIDTH + KEY_GATE_ROW_PAD), KEY_GATE_FILL, device="cuda"
    )
    packed = (
        key_gate_rows[:, : capacity * 2 * WIDTH]
        .view(slots, capacity, HEADS, 2 * DIM)
        .transpose(1, 2)
    )
    history = KdaRetainedHistory(
        correction_rows[:, : capacity * WIDTH * correction_stride]
        .view(slots, capacity, HEADS, DIM * correction_stride)
        .transpose(1, 2)[..., ::correction_stride],
        packed[..., :DIM],
        packed[..., DIM:],
        replay_length(slots),
        x["state_indices"],
        torch.arange(x["state_indices"].numel(), device="cuda", dtype=torch.int32),
    )
    if history_length:
        gen = torch.Generator(device="cuda").manual_seed(history_length)
        shape = (slots, HEADS, history_length, DIM)
        accepted = slice(0, history_length)
        history.correction[:, :, accepted] = 0.02 * torch.randn(
            shape, device="cuda", generator=gen
        )
        history.key[:, :, accepted] = F.normalize(
            torch.randn(shape, device="cuda", generator=gen), dim=-1
        )
        history.decay[:, :, accepted] = 0.7 + 0.25 * torch.rand(
            shape, device="cuda", generator=gen
        )
        history.length.fill_(history_length)
    # Each slot's pre-convolution ring, padded; the prepare seeds rows 0..2.
    retained = torch.full(
        (slots, x["window"] + 3, 3 * WIDTH + 8), ORIGINAL_FILL, device="cuda"
    ).bfloat16()
    records = KdaRetainedRecords(
        qkv_ring=KdaQkvRing(
            retained[..., : 3 * WIDTH],
            snapshot(history, x["state_indices"].numel())[:, 1],
        ),
        history=history,
        query_start_loc=x["query_start_loc"],
    )
    return records, (correction_rows, key_gate_rows, retained)


def ready_records(x, records):
    # Serving readies the history and the ring before every verify round.
    prepare_history(
        x["state_pool"],
        records.history,
        x["state_indices"],
        x["query_start_loc"],
        draft_token_num=x["window"],
        conv=x["conv_states"],
        qkv_ring=records.qkv_ring,
    )


def run_verify(x, records, output_norm, *, override=None, prepare=True, **producers):
    if prepare:
        ready_records(x, records)
    return kda_fused_paged_verify(
        x["mixed_qkv"],
        x["conv_weights"],
        x["f_a_out"],
        x["f_b_weight"],
        x["beta_logits"],
        x["A_log"],
        x["dt_bias"],
        state_pool=x["state_pool"],
        read_indices=x["state_indices"],
        num_heads=HEADS,
        head_dim=DIM,
        draft_token_num=x["window"],
        lower_bound=x["lower_bound"],
        recurrent_layout="v_major",
        retained_records=records,
        output_norm=output_norm,
        override=override,
        solution=None,
        **producers,
    )


def run_fused(x, capacity=1, *, output_norm=None, history_length=0):
    records, buffers = make_records(x, capacity=capacity, history_length=history_length)
    return run_verify(x, records, output_norm), buffers


def make_output_norm(x, weight_dtype):
    gen = torch.Generator(device="cuda").manual_seed(91)
    weight = (1 + 0.1 * torch.randn(DIM, device="cuda", generator=gen)).to(weight_dtype)
    return KdaOutputNorm(x["out_gate"], weight, 1e-5)

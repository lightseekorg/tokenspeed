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

"""Parity tests: a recorded prep tape must equal the eager op chain."""

import pytest
import torch
from tokenspeed_kernel.ops.metadata import PrepTape, Reg

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)


def test_tape_matches_eager_chain():
    torch.manual_seed(0)
    dev = "cuda"
    MAXB, W = 32, 24
    idxbuf = torch.full((MAXB,), -1, dtype=torch.int32, device=dev)
    table = torch.randint(0, 1000, (4096,), dtype=torch.int32, device=dev)
    srcrows = torch.randint(0, 99, (MAXB * 16,), dtype=torch.int32, device=dev)
    twod = torch.zeros(MAXB, W, dtype=torch.int32, device=dev)
    qsl = torch.zeros(MAXB + 1, dtype=torch.int32, device=dev)
    cached = torch.arange(MAXB + 1, dtype=torch.int32, device=dev)
    gsrc = torch.randint(0, 4096, (MAXB,), dtype=torch.int32, device=dev)

    tape = PrepTape(dev)
    tape.fill(idxbuf, n=Reg.BS, value=-1)
    tape.barrier()
    tape.gather(idxbuf, table, gsrc, n=Reg.REAL_BS, oob_value=-7)
    tape.copy(qsl, cached, n=Reg.TOKENS)
    tape.copy2d(twod, srcrows, rows=Reg.BS, src_cols=16, pad_value=-1)
    tape.filltail(qsl, live=Reg.TOKENS, total=MAXB + 1, value=555)
    tape.finalize()
    assert len(tape) == 5

    for bs, real in [(8, 8), (8, 5), (32, 32), (1, 1)]:
        ref_idx = table[gsrc[:real].long()]
        tape.run({Reg.BS: bs, Reg.REAL_BS: real, Reg.TOKENS: bs + 1})
        torch.cuda.synchronize()
        assert torch.equal(idxbuf[:real], ref_idx), (bs, real)
        assert (idxbuf[real:bs] == -1).all()
        assert torch.equal(qsl[: bs + 1], cached[: bs + 1])
        assert (qsl[bs + 1 :] == 555).all()
        assert torch.equal(twod[:bs, :16], srcrows[: bs * 16].view(bs, 16))
        assert (twod[:bs, 16:] == -1).all()


def test_gather_negative_index_pads():
    dev = "cuda"
    dst = torch.zeros(4, dtype=torch.int32, device=dev)
    src = torch.arange(10, dtype=torch.int32, device=dev)
    idx = torch.tensor([3, -1, 7, -1], dtype=torch.int32, device=dev)
    tape = PrepTape(dev)
    tape.gather(dst, src, idx, n=4, oob_value=-7)
    tape.finalize()
    tape.run({})
    torch.cuda.synchronize()
    assert dst.tolist() == [3, -7, 7, -7]


def test_uploaded_registers_replace_the_tapes_own():
    dev = "cuda"
    dst = torch.zeros(6, dtype=torch.int32, device=dev)
    tape = PrepTape(dev)
    tape.filltail(dst, live=Reg.TOKENS, total=6, value=9)
    tape.finalize()
    tape.run({Reg.TOKENS: 5})
    # Only the slots the tape refers to: BS, REAL_BS, TOKENS.
    tape.run_uploaded(torch.tensor([0, 0, 3], dtype=torch.int64, device=dev))
    torch.cuda.synchronize()
    assert dst.tolist() == [0, 0, 0, 9, 9, 9]


def test_finalized_tape_rejects_new_ops():
    dev = "cuda"
    buf = torch.zeros(8, dtype=torch.int32, device=dev)
    tape = PrepTape(dev)
    tape.fill(buf, n=8, value=1)
    tape.finalize()
    with pytest.raises(RuntimeError):
        tape.fill(buf, n=8, value=2)
    with pytest.raises(RuntimeError):
        tape.barrier()


def test_dependent_source_write_precedes_gather_read():
    """Exercise a cross-program RAW hazard, not only two writes to dst."""
    dev = "cuda"
    n = 1 << 18
    src = torch.zeros(n, dtype=torch.int32, device=dev)
    idx = torch.tensor([n - 1], dtype=torch.int32, device=dev)
    dst = torch.zeros(1, dtype=torch.int32, device=dev)

    tape = PrepTape(dev)
    tape.fill(src, n=n, value=123)
    tape.barrier()
    tape.gather(dst, src, idx, n=1)
    tape.finalize()
    assert isinstance(tape._descs, tuple) and len(tape._descs) == 2

    tape.run({})
    torch.cuda.synchronize()
    assert dst.item() == 123


@pytest.mark.parametrize("BS", [8, 300])
def test_state_pages_reads_the_input_slot_when_present(BS):
    torch.manual_seed(1)
    dev = "cuda"
    rows = torch.randint(1, 500, (BS, 2), dtype=torch.int32, device=dev)
    # Requests whose input checkpoint was consumed evolve slot 1 in place.
    rows[::3, 0] = 0
    state_in = torch.zeros(BS + 4, dtype=torch.int32, device=dev)
    state_out = torch.zeros(BS + 4, dtype=torch.int32, device=dev)

    tape = PrepTape(dev)
    tape.state_pages(
        state_in, state_out, rows_ptr=Reg.PTR0, bs=Reg.BS, row_stride=Reg.USER0
    )
    tape.filltail(state_in, live=Reg.BS, total=BS + 4, value=-1)
    tape.filltail(state_out, live=Reg.BS, total=BS + 4, value=-1)
    tape.finalize()
    assert isinstance(tape._descs, torch.Tensor)
    tape.run({Reg.BS: BS, Reg.PTR0: rows, Reg.USER0: rows.stride(0)})
    torch.cuda.synchronize()

    ref_in = torch.where(rows[:, 0] > 0, rows[:, 0], rows[:, 1])
    assert torch.equal(state_in[:BS], ref_in)
    assert torch.equal(state_out[:BS], rows[:, 1])
    assert (state_in[BS:] == -1).all()
    assert (state_out[BS:] == -1).all()


def test_filltail_writes_int64_buffers():
    """Graph input buffers that index a request pool are int64; a tail written
    as int32 would leave every other 4 bytes of the pair stale."""
    dst = torch.arange(16, dtype=torch.int64, device="cuda")
    before = dst.clone()
    tape = PrepTape("cuda")
    tape.filltail(dst, Reg.BS, 16, -7)
    tape.finalize()
    tape.run({Reg.BS: 5})
    assert torch.equal(dst[:5], before[:5])
    assert dst[5:].tolist() == [-7] * 11
    assert dst.dtype == torch.int64


def test_filltail_preserves_full_tiles_before_the_tail():
    dst = torch.arange(131, dtype=torch.int32, device="cuda")
    tape = PrepTape("cuda")
    tape.filltail(dst, Reg.BS, dst.numel(), -7)
    tape.finalize()
    tape.run({Reg.BS: 129})
    assert dst.tolist() == list(range(129)) + [-7, -7]


def test_filltail_int32_and_int64_share_one_launch():
    """Mixed widths must coexist in a stage: that is what the input buffers are."""
    a = torch.zeros(12, dtype=torch.int32, device="cuda")
    b = torch.zeros(12, dtype=torch.int64, device="cuda")
    tape = PrepTape("cuda")
    tape.filltail(a, Reg.BS, 12, 3)
    tape.filltail(b, Reg.BS, 12, 1 << 40)
    tape.finalize()
    tape.run({Reg.BS: 4})
    assert a.tolist() == [0] * 4 + [3] * 8
    assert b.tolist() == [0] * 4 + [1 << 40] * 8


def test_filltail_rejects_a_width_it_cannot_address():
    tape = PrepTape("cuda")
    with pytest.raises(TypeError):
        tape.filltail(torch.zeros(4, dtype=torch.int16, device="cuda"), Reg.BS, 4, 0)

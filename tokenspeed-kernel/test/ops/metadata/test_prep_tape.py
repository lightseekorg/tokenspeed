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


@pytest.mark.parametrize("live", [0, 1, 1023, 1024, 8191, 70000])
def test_wide_ranges_split_over_programs_match_torch(live):
    """Every op over a range wider than a launch's programs cover in one block."""
    torch.manual_seed(2)
    dev = "cuda"
    N = 70001
    fill_dst = torch.zeros(N, dtype=torch.int32, device=dev)
    copy_src = torch.randint(-99, 99, (N + 5,), dtype=torch.int32, device=dev)
    copy_dst = torch.zeros(N, dtype=torch.int32, device=dev)
    table = torch.randint(0, 1 << 20, (4096,), dtype=torch.int32, device=dev)
    idx = torch.randint(-4, 4096, (N,), dtype=torch.int32, device=dev)
    gather_dst = torch.zeros(N, dtype=torch.int32, device=dev)
    rows, cols, width = N // 7, 5, 7
    copy2d_src = torch.randint(0, 99, (rows * cols,), dtype=torch.int32, device=dev)
    copy2d_dst = torch.zeros(rows, width, dtype=torch.int32, device=dev)
    tail32 = torch.arange(N, dtype=torch.int32, device=dev)
    tail64 = torch.arange(N, dtype=torch.int64, device=dev)
    pages = torch.randint(0, 500, (N, 2), dtype=torch.int32, device=dev)
    state_in = torch.zeros(N, dtype=torch.int32, device=dev)
    state_out = torch.zeros(N, dtype=torch.int32, device=dev)

    tape = PrepTape(dev)
    tape.fill(fill_dst, n=Reg.BS, value=Reg.USER1)
    tape.copy(copy_dst, copy_src, n=Reg.BS, src_offset=3)
    tape.gather(gather_dst, table, idx, n=Reg.BS, oob_value=-9)
    tape.copy2d(copy2d_dst, copy2d_src, rows=Reg.REAL_BS, src_cols=cols, pad_value=-5)
    tape.filltail(tail32, live=Reg.BS, total=N, value=77)
    tape.filltail(tail64, live=Reg.BS, total=N, value=-(1 << 40))
    tape.state_pages(
        state_in, state_out, rows_ptr=Reg.PTR0, bs=Reg.BS, row_stride=Reg.USER0
    )
    tape.finalize()
    tape.run(
        {
            Reg.BS: live,
            Reg.REAL_BS: min(live, rows),
            Reg.USER0: pages.stride(0),
            Reg.USER1: 31,
            Reg.PTR0: pages,
        }
    )
    torch.cuda.synchronize()

    assert (fill_dst[:live] == 31).all() and (fill_dst[live:] == 0).all()
    assert torch.equal(copy_dst[:live], copy_src[3 : 3 + live])
    assert (copy_dst[live:] == 0).all()
    ref = torch.where(idx >= 0, table[idx.clamp(min=0).long()], -9)
    assert torch.equal(gather_dst[:live], ref[:live])
    assert (gather_dst[live:] == 0).all()
    r = min(live, rows)
    assert torch.equal(copy2d_dst[:r, :cols], copy2d_src[: r * cols].view(r, cols))
    assert (copy2d_dst[:r, cols:] == -5).all() and (copy2d_dst[r:] == 0).all()
    assert torch.equal(tail32[:live], torch.arange(live, dtype=torch.int32, device=dev))
    assert (tail32[live:] == 77).all()
    assert torch.equal(tail64[:live], torch.arange(live, dtype=torch.int64, device=dev))
    assert (tail64[live:] == -(1 << 40)).all()
    ref_in = torch.where(pages[:, 0] > 0, pages[:, 0], pages[:, 1])
    assert torch.equal(state_in[:live], ref_in[:live]) and (state_in[live:] == 0).all()
    assert torch.equal(state_out[:live], pages[:live, 1])
    assert (state_out[live:] == 0).all()


def test_stage_extents_size_each_launch():
    """The widest destination of each stage sizes that stage's launch."""
    dev = "cuda"
    small = torch.zeros(8, dtype=torch.int32, device=dev)
    wide = torch.zeros(1 << 16, dtype=torch.int64, device=dev)
    tape = PrepTape(dev)
    tape.fill(small, n=8, value=1)
    tape.barrier()
    tape.filltail(wide, live=Reg.BS, total=wide.numel(), value=2)
    tape.filltail(small, live=Reg.BS, total=8, value=3)
    tape.finalize()
    assert tape._stage_extents == (8, 1 << 16)
    tape.run({Reg.BS: 4})
    torch.cuda.synchronize()
    assert small.tolist() == [1] * 4 + [3] * 4
    assert (wide[4:] == 2).all() and (wide[:4] == 0).all()


def test_runs_with_the_registers_already_uploaded_skip_the_upload(monkeypatch):
    """A run whose registers hold the given values reads them without a copy."""
    dst = torch.zeros(64, dtype=torch.int32, device="cuda")
    tape = PrepTape("cuda")
    tape.filltail(dst, live=Reg.BS, total=64, value=Reg.USER0)
    tape.finalize()
    uploads = []
    empty = torch.empty

    def counting_empty(*args, **kwargs):
        if kwargs.get("pin_memory"):
            uploads.append(args)
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", counting_empty)
    steps = [(5, 9), (5, 9), (5, 4), (7, 4), (7, 4), (0, 0), (0, 0)]
    for bs, value in steps:
        dst.fill_(-1)
        tape.run({Reg.BS: bs, Reg.USER0: value})
        torch.cuda.synchronize()
        assert dst.tolist() == [-1] * bs + [value] * (64 - bs), (bs, value)
    assert len(uploads) == 4


def test_filltail_rejects_a_width_it_cannot_address():
    tape = PrepTape("cuda")
    with pytest.raises(TypeError):
        tape.filltail(torch.zeros(4, dtype=torch.int16, device="cuda"), Reg.BS, 4, 0)

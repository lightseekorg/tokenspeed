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

"""Memory-saver 3-cycle release/resume guard for fused small-K ops and inter-step opts."""

from __future__ import annotations

import gc
import subprocess
import sys
from functools import partial
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(
    est_time=90,
    suite="runtime-1gpu",
    exclusive_gpu="checks allocator reclamation through CUDA VMM release",
)


def _check_on_cuda():
    from tokenspeed_kernel.ops.attention.gdn import gdn_retained_round
    from tokenspeed_kernel.ops.sampling.fused_small_k import (
        fused_small_k_chain_verify,
        fused_small_k_sample,
    )
    from tokenspeed_kernel.workspace import (
        register_workspace_region,
        set_zeroed_state_region,
    )

    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    global_server_args_dict.update(
        numerics="auto",
        enable_memory_saver=True,
        speculative_rejection_sample_method="standard",
    )
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(partial(saver.named_region, "workspace"))
    set_zeroed_state_region(partial(saver.named_region, "runtime_states"))

    try:
        width, pool, vocab, bs, max_k = 4, 16, 32768, 4, 32
        with saver.named_region("runtime_states"):
            states = RuntimeStates(pool, vocab, vocab, width, "cuda")
            states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)
            sample_logits_small = torch.randn(
                2, vocab, device="cuda", dtype=torch.bfloat16
            )
            verify_logits_small = torch.randn(
                2 * width, vocab, device="cuda", dtype=torch.bfloat16
            )
            candidates_small = torch.zeros((2, width), dtype=torch.int32, device="cuda")
            req_slots_small = torch.arange(1, 3, dtype=torch.int32, device="cuda")
            sample_logits = torch.randn(bs, vocab, device="cuda", dtype=torch.bfloat16)
            sample_logits[:, 17] = 20.0
            verify_logits = torch.randn(
                bs * width, vocab, device="cuda", dtype=torch.bfloat16
            )
            verify_logits[:, 42] = 20.0
            # Give slot 2 (request 1) a valid non-sentinel step-0 proposal on
            # token 42 so replay exercises both accepted-draft and residual
            # output positions alongside sentinel-rejected slots.
            verify_logits[width + 1, 42] = -20.0
            verify_logits[width + 1, 43] = 20.0
            states.draft_probs[2, 0].zero_()
            states.draft_probs[2, 0, 42] = 0.5
            candidates = torch.zeros((bs, width), dtype=torch.int32, device="cuda")
            candidates[1, 1] = 42
            req_slots = torch.arange(1, bs + 1, dtype=torch.int64, device="cuda")
            req_slots_i32 = req_slots.to(torch.int32)
            sample_temps = torch.full((bs,), 0.7, dtype=torch.float32, device="cuda")
            sample_top_ks = torch.full((bs,), 20, dtype=torch.int32, device="cuda")
            sample_top_ps = torch.full((bs,), 0.95, dtype=torch.float32, device="cuda")
            sample_seeds = torch.arange(
                1000, 1000 + bs, dtype=torch.int64, device="cuda"
            )
            sample_offsets = torch.arange(bs, dtype=torch.int64, device="cuda")
            sample_out = torch.empty((bs,), dtype=torch.int32, device="cuda")
            verify_temps = torch.full(
                (bs * width,), 0.7, dtype=torch.float32, device="cuda"
            )
            verify_top_ks = torch.full(
                (bs * width,), 20, dtype=torch.int32, device="cuda"
            )
            verify_top_ps = torch.full(
                (bs * width,), 0.95, dtype=torch.float32, device="cuda"
            )
            verify_coins = torch.full(
                (bs, width), 0.5, dtype=torch.float32, device="cuda"
            )
            verify_final_coins = torch.full(
                (bs,), 0.5, dtype=torch.float32, device="cuda"
            )
            verify_predicts = torch.empty(
                (bs * width,), dtype=torch.int32, device="cuda"
            )
            verify_accept_index = torch.empty(
                (bs, width), dtype=torch.int32, device="cuda"
            )
            verify_accept_len = torch.empty((bs,), dtype=torch.int32, device="cuda")
            # GDN retained-round buffers (B1) seeded with known nonzero values.
            layers, H, HV, K, V, cap, taps = 2, 4, 8, 128, 128, 16, 3
            channels = 2 * H * K + HV * V
            g_gdn = torch.Generator(device="cuda").manual_seed(777)
            records = (
                torch.randn(
                    (layers, pool + 2, cap, H * K + HV * (V + 1)),
                    generator=g_gdn,
                    device="cuda",
                    dtype=torch.float32,
                )
                * 0.1
            )
            records[..., H * K + HV * V :] = -0.1
            ring = (
                torch.randn(
                    (layers, pool + 2, taps + width, channels),
                    generator=g_gdn,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                * 0.1
            )
            slot_state = torch.zeros((pool + 2, 2), device="cuda", dtype=torch.int32)
            slot_state[1 : bs + 1, 0] = cap - width + 1
            slot_state[1 : bs + 1, 1] = 2
            gdn_states = [
                (
                    torch.randn(
                        (pool + 2, channels, taps),
                        generator=g_gdn,
                        device="cuda",
                        dtype=torch.bfloat16,
                    )
                    * 0.1,
                    torch.randn(
                        (pool + 2, HV, V, K),
                        generator=g_gdn,
                        device="cuda",
                        dtype=torch.float32,
                    )
                    * 0.1,
                )
                for _ in range(layers)
            ]
            state_addr = torch.tensor(
                [s.data_ptr() for _, s in gdn_states],
                device="cuda",
                dtype=torch.uint64,
            )
            state_str = torch.tensor(
                [s.stride(0) for _, s in gdn_states],
                device="cuda",
                dtype=torch.int64,
            )
            conv_addr = torch.tensor(
                [c.data_ptr() for c, _ in gdn_states],
                device="cuda",
                dtype=torch.uint64,
            )
            conv_str = torch.tensor(
                [list(c.stride()) for c, _ in gdn_states],
                device="cuda",
                dtype=torch.int64,
            )
            group_idx = torch.zeros(layers, device="cuda", dtype=torch.int64)
            gdn_slots = torch.arange(1, bs + 1, device="cuda", dtype=torch.int64)
            gdn_pages = torch.arange(
                1, bs + 1, device="cuda", dtype=torch.int32
            ).unsqueeze(0)
            prep_len = torch.zeros(bs, device="cuda", dtype=torch.int32)
            prep_head = torch.zeros(bs, device="cuda", dtype=torch.int32)
            round_scratch = torch.empty((3, bs), device="cuda", dtype=torch.int32)
            round_count = torch.empty((1,), device="cuda", dtype=torch.int32)
            prep_positions = torch.empty(
                (bs * width,), device="cuda", dtype=torch.int64
            )
            prep_seq_lens = torch.empty((bs,), device="cuda", dtype=torch.int32)
            prep_state_write = torch.empty((bs,), device="cuda", dtype=torch.int64)
            prep_input_lens = torch.empty((bs,), device="cuda", dtype=torch.int32)
            prep_input_ids = torch.empty(
                (bs * width,), device="cuda", dtype=torch.int32
            )
            prep_state_tables = torch.ones((2, bs, 2), device="cuda", dtype=torch.int32)

        fold_stream = torch.cuda.Stream()
        fold_ready = torch.cuda.Event()
        fold_done = torch.cuda.Event()

        init_gdn_states = [(c.cpu().clone(), s.cpu().clone()) for c, s in gdn_states]

        def reset_gdn_inputs(n: int = bs) -> None:
            for (conv_t, state_t), (init_c, init_s) in zip(
                gdn_states, init_gdn_states, strict=True
            ):
                conv_t.copy_(init_c)
                state_t.copy_(init_s)
            slot_state.zero_()
            slot_state[1 : n + 1, 0] = cap - width + 1
            slot_state[1 : n + 1, 1] = 2
            prep_len.fill_(99)
            prep_head.fill_(99)

        # 1. Exercise initial lazy workspace allocation on bs=2, then workspace
        # growth to bs=4 (plus GDN retained-round growth from 2 to 4 rows).
        fused_small_k_sample(
            sample_logits_small,
            sample_temps[:2],
            sample_top_ks[:2],
            sample_top_ps[:2],
            sample_seeds[:2],
            sample_offsets[:2],
            sample_out[:2],
            max_k=max_k,
            enable_pdl=None,
        )
        fused_small_k_chain_verify(
            verify_logits_small,
            verify_temps[: 2 * width],
            verify_top_ks[: 2 * width],
            verify_top_ps[: 2 * width],
            candidates_small,
            verify_coins[:2],
            verify_final_coins[:2],
            states.draft_probs,
            req_slots_small,
            verify_predicts[: 2 * width],
            verify_accept_index[:2],
            verify_accept_len[:2],
            max_k=max_k,
            reject_draft_prob_threshold=2.0,
            seed_unscored_argmax=False,
            greedy_raw_logit_argmax=False,
            enable_pdl=None,
            draft_q=None,
            draft_q_ids=None,
            draft_q_slot=None,
            draft_q_pos=None,
        )

        def run_graph_work():
            fused_small_k_sample(
                sample_logits,
                sample_temps,
                sample_top_ks,
                sample_top_ps,
                sample_seeds,
                sample_offsets,
                sample_out,
                max_k=max_k,
                enable_pdl=None,
            )
            fused_small_k_chain_verify(
                verify_logits,
                verify_temps,
                verify_top_ks,
                verify_top_ps,
                candidates,
                verify_coins,
                verify_final_coins,
                states.draft_probs,
                req_slots_i32,
                verify_predicts,
                verify_accept_index,
                verify_accept_len,
                max_k=max_k,
                reject_draft_prob_threshold=2.0,
                seed_unscored_argmax=False,
                greedy_raw_logit_argmax=False,
                enable_pdl=None,
                draft_q=None,
                draft_q_ids=None,
                draft_q_slot=None,
                draft_q_pos=None,
            )
            return sample_out, verify_predicts, verify_accept_len

        def run_interstep_work(n: int = bs):
            from tokenspeed.runtime.execution.cache_loc_kernel import (
                fused_decode_input_prep,
                gather_decode_input_ids,
                mask_stopped_state_tables,
            )

            gdn_retained_round(
                records,
                ring,
                slot_state=slot_state,
                slots=gdn_slots[:n],
                read_pages=gdn_pages[:, :n],
                write_pages=gdn_pages[:, :n],
                request_slots=req_slots[:n],
                stopped=None,
                accepted=None,
                prepared_lengths=prep_len[:n],
                prepared_heads=prep_head[:n],
                state_addresses=state_addr,
                state_strides=state_str,
                conv_addresses=conv_addr,
                conv_strides=conv_str,
                group_indices=group_idx,
                geometry=(H, HV, K, V),
                state_dtype=torch.float32,
                verify_width=width,
                taps=taps,
                fold_stream=fold_stream,
                fold_ready_event=fold_ready,
                fold_done_event=fold_done,
                round_scratch=round_scratch,
                round_count=round_count,
            )
            fused_decode_input_prep(
                prep_positions[: n * width],
                prep_seq_lens[:n],
                gdn_slots[:n],
                states.valid_cache_lengths,
                width,
                state_write_req_pool_indices_out=prep_state_write[:n],
                input_lengths_out=prep_input_lens[:n],
            )
            gather_decode_input_ids(
                states.future_input_map,
                gdn_slots[:n],
                prep_input_ids[: n * width],
                input_vocab_size=vocab,
                vocab_size=vocab,
            )
            mask_stopped_state_tables(
                states.stopped,
                gdn_slots[:n],
                prep_state_tables[:, :n, :].contiguous(),
            )
            torch.cuda.current_stream().wait_event(fold_done)

        reset_gdn_inputs(2)
        run_interstep_work(2)
        reset_gdn_inputs(bs)
        run_interstep_work(bs)
        torch.cuda.synchronize()
        expected_gdn_states = [
            (c.cpu().clone(), s.cpu().clone()) for c, s in gdn_states
        ]
        expected_prep_len = prep_len.cpu().clone()
        expected_prep_head = prep_head.cpu().clone()
        for layer_idx in range(layers):
            assert not torch.equal(
                expected_gdn_states[layer_idx][1], init_gdn_states[layer_idx][1]
            ), f"layer {layer_idx}: GDN fold must write nonzero dense state delta"
        assert expected_prep_len.tolist() == [0] * bs
        assert expected_prep_head.tolist() == [2] * bs

        run_graph_work()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
                g_s_out, g_v_pred, g_v_len = run_graph_work()
            graph.replay()
        stream.synchronize()

        expected_s = g_s_out.cpu().clone()
        expected_vp = g_v_pred.cpu().clone()
        expected_vl = g_v_len.cpu().clone()
        assert expected_s.tolist() == [17] * bs
        assert expected_vl.tolist() == [0, 1, 0, 0]
        assert expected_vp[0].item() == 42
        assert expected_vp[width : width + 2].tolist() == [42, 43]
        retained = [
            states.draft_probs,
            sample_logits,
            verify_logits,
            candidates,
            req_slots_i32,
            sample_temps,
            sample_top_ks,
            sample_top_ps,
            sample_seeds,
            sample_offsets,
            sample_out,
            verify_temps,
            verify_top_ks,
            verify_top_ps,
            verify_coins,
            verify_final_coins,
            records,
            ring,
            slot_state,
            prep_len,
            prep_head,
            round_scratch,
            round_count,
            prep_positions,
            prep_seq_lens,
            prep_state_write,
            prep_input_lens,
            prep_input_ids,
            prep_state_tables,
            *(t for pair in gdn_states for t in pair),
        ]
        snapshots = [
            (t, t.data_ptr(), t.detach().view(torch.uint8).cpu().clone())
            for t in retained
        ]

        for cycle in range(3):
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
            gc.collect()
            torch.cuda.empty_cache()
            saver.pause(tag="cuda_graph")
            saver.pause(tag="weights")
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            ordinary = sum(
                s["total_size"]
                for s in torch.cuda.memory_snapshot()
                if s["device"] == torch.cuda.current_device()
                and tuple(s["segment_pool_id"]) == (0, 0)
            )
            assert (
                ordinary == 0
            ), f"cycle {cycle}: ordinary CUDA segment leaked {ordinary} bytes"
            saver.resume(tag="weights")
            saver.resume(tag="cuda_graph")
            for tensor, address, contents in snapshots:
                assert tensor.data_ptr() == address
                assert torch.equal(tensor.detach().view(torch.uint8).cpu(), contents)
            with torch.cuda.stream(stream):
                # Clobber restored outputs before replay so assertions prove
                # replay actually writes both sample and verify buffers.
                sample_out.fill_(-1)
                g_v_pred.fill_(-1)
                g_v_len.fill_(-1)
                graph.replay()
            stream.synchronize()
            reset_gdn_inputs(bs)
            run_interstep_work(bs)
            torch.cuda.synchronize()
            assert torch.equal(g_s_out.cpu(), expected_s)
            assert torch.equal(g_v_len.cpu(), expected_vl)
            got_vp = g_v_pred.cpu()
            for b in range(bs):
                # accept_token_num counts accepted drafts only; the residual or
                # bonus token sits at index accept_token_num, so include it.
                al = int(expected_vl[b].item()) + 1
                assert torch.equal(
                    got_vp[b * width : b * width + al],
                    expected_vp[b * width : b * width + al],
                )
            assert torch.equal(prep_len.cpu(), expected_prep_len)
            assert torch.equal(prep_head.cpu(), expected_prep_head)
            for layer_idx, (conv_t, state_t) in enumerate(gdn_states):
                exp_c, exp_s = expected_gdn_states[layer_idx]
                assert torch.equal(conv_t.cpu(), exp_c)
                assert torch.equal(state_t.cpu(), exp_s)
        graph.reset()
    finally:
        register_workspace_region(None)
        set_zeroed_state_region(None)


def test_interstep_decode_prep_kernels():
    """Verify fused decode input prep, decode ID gather/clamp, and state-table mask."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from contextlib import ExitStack
    from unittest.mock import patch

    from tokenspeed.runtime.execution.cache_loc_kernel import (
        fused_decode_input_prep,
        fused_decode_input_prep_kernel,
        gather_decode_input_ids,
        gather_decode_input_ids_kernel,
        mask_stopped_state_tables,
        mask_stopped_state_tables_kernel,
    )
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates

    device = torch.device("cuda")
    pool, width = 32, 4
    valid_cache_lengths = torch.arange(pool + 1, dtype=torch.int32, device=device) * 7
    req_slots = torch.tensor([3, 11, 5, 19, 1], dtype=torch.int64, device=device)
    bs = req_slots.numel()

    positions = torch.empty((bs * width,), dtype=torch.int64, device=device)
    seq_lens = torch.empty((bs,), dtype=torch.int32, device=device)
    state_write = torch.empty((bs,), dtype=torch.int64, device=device)
    input_lens = torch.empty((bs,), dtype=torch.int32, device=device)
    fused_decode_input_prep(
        positions,
        seq_lens,
        req_slots,
        valid_cache_lengths,
        width,
        state_write_req_pool_indices_out=state_write,
        input_lengths_out=input_lens,
    )
    expected_starts = valid_cache_lengths.index_select(0, req_slots)
    assert torch.equal(seq_lens, expected_starts + width)
    assert torch.equal(state_write, req_slots)
    assert input_lens.tolist() == [width] * bs
    expected_pos = (
        expected_starts.to(torch.int64)[:, None]
        + torch.arange(width, dtype=torch.int64, device=device)[None, :]
    ).reshape(-1)
    assert torch.equal(positions, expected_pos)

    # gather_decode_input_ids clamps col 0 to input_vocab_size - 1 and cols >= 1
    # to min(vocab_size, input_vocab_size) - 1, clamping negatives to 0.
    future_map = torch.tensor(
        [
            [-5, 10, 50, 99],
            [80, -3, 120, 40],
            [999, 999, 25, 0],
            [12, 34, 56, 78],
        ],
        dtype=torch.int32,
        device=device,
    )
    gather_slots = torch.tensor([2, 0, 1], dtype=torch.int64, device=device)
    out_ids = torch.empty((3 * width,), dtype=torch.int32, device=device)
    gather_decode_input_ids(
        future_map,
        gather_slots,
        out_ids,
        input_vocab_size=100,
        vocab_size=60,
    )
    expected_ids = torch.tensor(
        [
            99,
            59,
            25,
            0,
            0,
            10,
            50,
            59,
            80,
            0,
            59,
            40,
        ],
        dtype=torch.int32,
        device=device,
    )
    assert torch.equal(out_ids, expected_ids)

    # mask_stopped_state_tables through RuntimeStates.masked_state_tables.
    states = RuntimeStates(pool, 100, 60, width, "cuda")
    states.stopped.zero_()
    states.stopped[11] = True
    states.stopped[1] = True
    backing = torch.arange(2 * bs * 2, dtype=torch.int32, device=device).view(2, bs, 2)
    tables = {"g0": backing[0], "g1": backing[1]}
    states.masked_state_tables(tables, req_slots, ("g0", "g1"))
    for row_idx in range(bs):
        expected_stopped = req_slots[row_idx].item() in (11, 1)
        for g in range(2):
            row_vals = backing[g, row_idx].tolist()
            if expected_stopped:
                assert row_vals == [-1, -1]
            else:
                assert all(v >= 0 for v in row_vals)

    # No Triton recompilation across different batch sizes, widths, and group counts.
    kernels = (
        fused_decode_input_prep_kernel,
        gather_decode_input_ids_kernel,
        mask_stopped_state_tables_kernel,
    )
    torch.cuda.synchronize()
    with ExitStack() as stack:
        mocks = [
            stack.enter_context(patch.object(k, "_do_compile", wraps=k._do_compile))
            for k in kernels
        ]
        for b in (1, 7, 16):
            slots_b = torch.arange(b, dtype=torch.int64, device=device)
            fused_decode_input_prep(
                torch.empty((b * 2,), dtype=torch.int64, device=device),
                torch.empty((b,), dtype=torch.int32, device=device),
                slots_b,
                valid_cache_lengths,
                2,
                state_write_req_pool_indices_out=torch.empty(
                    (b,), dtype=torch.int64, device=device
                ),
                input_lengths_out=torch.empty((b,), dtype=torch.int32, device=device),
            )
            gather_decode_input_ids(
                torch.zeros((pool, 2), dtype=torch.int32, device=device),
                slots_b,
                torch.empty((b * 2,), dtype=torch.int32, device=device),
                input_vocab_size=128,
                vocab_size=64,
            )
            mask_stopped_state_tables(
                states.stopped,
                slots_b,
                torch.ones((3, b, 2), dtype=torch.int32, device=device),
            )
        torch.cuda.synchronize()
    for k, mock in zip(kernels, mocks, strict=True):
        assert mock.call_count == 0, f"{k.fn.__name__} unexpectedly recompiled"

    # InputBuffers.load_round_inputs pure-decode contract: always loads the
    # full native draft width (W = future_input_map.shape[1]) and clamps col 0
    # to input_vocab_size - 1 and draft cols >= 1 to min(vocab, input_vocab) - 1.
    class _PureDecodeOp:
        def __init__(self, rids: list[int], widths: list[int]) -> None:
            self.request_ids = rids
            self.input_lengths = widths

        def num_extends(self) -> int:
            return 0

    for decode_w in (1, 4):
        ib = InputBuffers(
            max_bs=8,
            max_num_tokens=8 * decode_w,
            state_write_padding_pool_index=pool,
            device="cuda",
        )
        st = RuntimeStates(pool, 100, 60, decode_w, "cuda")
        st.future_input_map.fill_(-5)
        st.future_input_map[3, 0] = 95
        st.future_input_map[11, 0] = 200
        if decode_w > 1:
            st.future_input_map[3, 1:] = torch.tensor(
                [10, 80, -3], dtype=torch.int32, device=device
            )
            st.future_input_map[11, 1:] = torch.tensor(
                [59, 60, 120], dtype=torch.int32, device=device
            )
        ib.req_pool_indices_buf[:2].copy_(
            torch.tensor([3, 11], dtype=torch.int64, device=device)
        )
        op = _PureDecodeOp([1, 2], [decode_w, decode_w])
        invalid = ib.load_round_inputs(
            op,
            st,
            2 * decode_w,
            decode_input_ids=None,
            ngram_inputs=None,
        )
        assert invalid is None
        got = ib.input_ids_buf[: 2 * decode_w].cpu()
        ref = st.future_input_map.index_select(0, ib.req_pool_indices_buf[:2]).clone()
        if decode_w > 1:
            ref[:, 1:].clamp_(0, 59)
        ref.clamp_(0, 99)
        assert torch.equal(got, ref.reshape(-1).cpu())


def test_fused_small_k_and_interstep_memory_saver_three_cycles():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA VMM memory saver hooks")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_fused_small_k_and_interstep_memory_saver "
                "import _check_on_cuda; _check_on_cuda()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=300,
        )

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

"""Memory-saver 3-cycle release/resume guard for fused small-K sampling and inter-step opts."""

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
    from tokenspeed_kernel.workspace import (
        register_workspace_region,
        set_zeroed_state_region,
    )

    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import (
        CUDA_GRAPH_VARIANT_DEFAULT,
        SamplingBackendConfig,
    )
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K,
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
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
        width, pool, vocab, bs = 4, 16, 32768, 4
        config = SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="batch",
            logprob_order="blockwise",
            enable_packed_verify=False,
            max_bs=bs,
            max_draft_tokens_per_req=width,
            max_req_pool_size=pool,
            vocab_size=vocab,
            device="cuda",
        )
        with saver.named_region("runtime_states"):
            backend = FlashInferSamplingBackend(config)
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
            sample_snapshot = torch.empty((bs,), dtype=torch.int32, device="cuda")
            candidates = torch.zeros((bs, width), dtype=torch.int32, device="cuda")
            req_slots = torch.arange(1, bs + 1, dtype=torch.int64, device="cuda")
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

        assert backend.cuda_graph_capture_variants(1) == (CUDA_GRAPH_VARIANT_DEFAULT,)
        assert backend.cuda_graph_capture_variants(width) == (
            CUDA_GRAPH_VARIANT_DEFAULT,
            CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K,
        )
        assert backend._cpu_coins_ring is not None
        assert backend._cpu_final_coins_ring is not None

        # Warm eager prefill small-K sampling kernels on a scratch row before
        # serving or VMM release cycles, ensuring zero RNG or allocator leakage.
        backend.warmup_prefill_sampling(sample_logits)
        assert backend._fused_small_k_sample_warmed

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

        params = [
            SamplingParams(temperature=0.7, top_k=20, top_p=0.95, seed=1000 + i)
            for i in range(bs)
        ]
        for p in params:
            p.normalize(None)
        backend.prepare_step(
            list(range(1, bs + 1)),
            list(range(1, bs + 1)),
            params,
            num_tokens_per_req=width,
        )
        assert (
            backend.cuda_graph_replay_variant(width)
            == CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K
        )
        assert backend._top_k_pool[0].item() == 1

        # 1. Exercise initial lazy workspace allocation on bs=2, then workspace
        # growth to bs=4 (plus GDN retained-round growth from 2 to 4 rows).
        sampling_info_small = SamplingBatchInfo(
            req_pool_indices=req_slots_small,
            valid_cache_lengths=states.valid_cache_lengths,
            draft_probs=states.draft_probs,
            vocab_size=vocab,
            device="cuda",
        )
        backend.sample(
            LogitsProcessorOutput(next_token_logits=sample_logits_small),
            sampling_info_small,
        )
        backend.verify(
            LogitsProcessorOutput(next_token_logits=verify_logits_small),
            sampling_info_small,
            candidates_small,
            tree=None,
        )

        sampling_info = SamplingBatchInfo(
            req_pool_indices=req_slots,
            valid_cache_lengths=states.valid_cache_lengths,
            draft_probs=states.draft_probs,
            vocab_size=vocab,
            device="cuda",
        )

        def run_graph_work():
            s_out, _ = backend.sample(
                LogitsProcessorOutput(next_token_logits=sample_logits),
                sampling_info,
            )
            # sample() and verify() share backend._predict_buf; copy sample output
            # before verify() overwrites it so both outputs are validated.
            sample_snapshot.copy_(s_out)
            v_pred, v_len = backend.verify(
                LogitsProcessorOutput(next_token_logits=verify_logits),
                sampling_info,
                candidates,
                tree=None,
            )
            return sample_snapshot, v_pred, v_len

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
        assert expected_vp[0].item() == 42
        retained = [
            backend._temperature_pool,
            backend._top_k_pool,
            backend._top_p_pool,
            backend._seed_pool,
            backend._coins_buf,
            backend._final_coins_buf,
            states.draft_probs,
            sample_logits,
            verify_logits,
            sample_snapshot,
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
                sample_snapshot.fill_(-1)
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
                al = int(expected_vl[b].item())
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


def test_flashinfer_small_k_auto_routing():
    """Verify FlashInferSamplingBackend auto-routes small-K vs non-small-K batches."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from tokenspeed.runtime.sampling.backends.base import (
        CUDA_GRAPH_VARIANT_DEFAULT,
        SamplingBackendConfig,
    )
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K,
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.flashinfer_full import (
        FlashInferFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.sampling_params import (
        _TOP_K_DISABLED,
        SamplingParams,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    global_server_args_dict.update(
        numerics="auto",
        enable_memory_saver=False,
        speculative_rejection_sample_method="standard",
    )
    width, pool, vocab, bs = 4, 16, 32768, 4
    base_cfg = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="batch",
        logprob_order="blockwise",
        enable_packed_verify=False,
        max_bs=bs,
        max_draft_tokens_per_req=width,
        max_req_pool_size=pool,
        vocab_size=vocab,
        device="cuda",
    )
    backend = FlashInferSamplingBackend(base_cfg)
    # Only supported multi-token verify widths (2..8) advertise a second decode graph.
    assert backend.cuda_graph_capture_variants(1) == (CUDA_GRAPH_VARIANT_DEFAULT,)
    assert backend.cuda_graph_capture_variants(width) == (
        CUDA_GRAPH_VARIANT_DEFAULT,
        CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K,
    )
    assert backend.cuda_graph_capture_variants(9) == (CUDA_GRAPH_VARIANT_DEFAULT,)

    # Vocabularies outside [FUSED_SMALL_K_MIN_VOCAB, FUSED_SMALL_K_MAX_VOCAB] stay default-only.
    small_vocab_backend = FlashInferSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="batch",
            logprob_order="blockwise",
            enable_packed_verify=False,
            max_bs=bs,
            max_draft_tokens_per_req=width,
            max_req_pool_size=pool,
            vocab_size=1024,
            device="cuda",
        )
    )
    assert small_vocab_backend.cuda_graph_capture_variants(width) == (
        CUDA_GRAPH_VARIANT_DEFAULT,
    )

    # Full backend and per-request stream stay on default-only capture.
    full_backend = FlashInferFullSamplingBackend(base_cfg)
    assert full_backend.cuda_graph_capture_variants(width) == (
        CUDA_GRAPH_VARIANT_DEFAULT,
    )
    per_req_backend = FlashInferSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order="blockwise",
            enable_packed_verify=False,
            max_bs=bs,
            max_draft_tokens_per_req=width,
            max_req_pool_size=pool,
            vocab_size=vocab,
            device="cuda",
        )
    )
    assert per_req_backend.cuda_graph_capture_variants(width) == (
        CUDA_GRAPH_VARIANT_DEFAULT,
    )

    def _norm(params: list[SamplingParams]) -> list[SamplingParams]:
        for sp in params:
            sp.normalize(None)
        return params

    # Greedy and small-K batches route to flashinfer_small_k and set slot-0 padding top_k=1.
    small_k_params = _norm(
        [
            SamplingParams(temperature=0.0, seed=1),
            SamplingParams(temperature=0.7, top_k=1, top_p=0.95, seed=2),
            SamplingParams(temperature=0.7, top_k=20, top_p=0.95, seed=3),
            SamplingParams(temperature=0.7, top_k=128, top_p=0.95, seed=4),
        ]
    )
    backend.prepare_step([1, 2, 3, 4], [1, 2, 3, 4], small_k_params, width)
    assert backend.cuda_graph_replay_variant(1) == CUDA_GRAPH_VARIANT_DEFAULT
    assert (
        backend.cuda_graph_replay_variant(width)
        == CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K
    )
    assert backend._top_k_pool[0].item() == 1

    # Pure Top-P, unfiltered, large-K, or mixed batches route to default and restore _TOP_K_DISABLED.
    for next_id, params in enumerate(
        (
            _norm(
                [
                    SamplingParams(temperature=0.7, top_k=-1, top_p=0.95, seed=10 + i)
                    for i in range(bs)
                ]
            ),
            _norm(
                [
                    SamplingParams(temperature=0.7, top_k=-1, top_p=1.0, seed=20 + i)
                    for i in range(bs)
                ]
            ),
            _norm(
                [
                    SamplingParams(temperature=0.7, top_k=20, top_p=0.95, seed=30),
                    SamplingParams(temperature=0.7, top_k=-1, top_p=0.95, seed=31),
                    SamplingParams(temperature=0.7, top_k=5, top_p=0.95, seed=32),
                    SamplingParams(temperature=0.0, seed=33),
                ]
            ),
            _norm(
                [
                    SamplingParams(temperature=0.7, top_k=256, top_p=0.95, seed=40 + i)
                    for i in range(bs)
                ]
            ),
        ),
        start=1,
    ):
        adm = [next_id * 100 + i for i in range(bs)]
        backend.prepare_step(adm, [1, 2, 3, 4], params, width)
        assert backend.cuda_graph_replay_variant(width) == CUDA_GRAPH_VARIANT_DEFAULT
        assert backend._top_k_pool[0].item() == _TOP_K_DISABLED

    # prepare_capture_variant toggles capture mode and forces epoch refresh on next step.
    backend.prepare_capture_variant(bs, width, CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K)
    assert (
        backend.cuda_graph_replay_variant(width)
        == CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K
    )
    assert backend._top_k_pool[0].item() == 1
    backend.prepare_capture_variant(bs, width, CUDA_GRAPH_VARIANT_DEFAULT)
    assert backend.cuda_graph_replay_variant(width) == CUDA_GRAPH_VARIANT_DEFAULT
    assert backend._top_k_pool[0].item() == _TOP_K_DISABLED
    backend.prepare_step([901, 902, 903, 904], [1, 2, 3, 4], small_k_params, width)
    assert (
        backend.cuda_graph_replay_variant(width)
        == CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K
    )

    assert backend.packed_profile_sampling_parameters(
        CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K
    ) == (20, 0.95)
    assert backend.packed_profile_sampling_parameters(CUDA_GRAPH_VARIANT_DEFAULT) == (
        1 << 30,
        0.95,
    )

    # warmup_prefill_sampling + warmup_verify_sampling compile all fused small-K
    # sample() and verify() kernels using scratch state without touching request
    # RNG state or live outputs, so the first live sample() and verify() under
    # PP last-stage or --enforce-eager incur zero Triton compilations.
    from contextlib import ExitStack
    from unittest.mock import patch

    from tokenspeed_kernel.ops.sampling.triton.common import (
        _gather_and_expand_scalars_kernel,
    )
    from tokenspeed_kernel.ops.sampling.triton.fused_small_k import (
        _small_k_bounds_kernel,
        _small_k_fallback_sample_kernel,
        _small_k_fallback_verify_kernel,
        _small_k_merge_joint_sample_kernel,
        _small_k_scan_kernel,
        _small_k_sparse_chain_verify_kernel,
        _small_k_verify_merge_renorm_kernel,
    )

    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

    prefill_logits = torch.randn((bs, vocab), dtype=torch.bfloat16, device="cuda")
    verify_logits = torch.randn(
        (bs * width, vocab), dtype=torch.bfloat16, device="cuda"
    )
    states = RuntimeStates(pool, vocab, vocab, width, "cuda")
    states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)
    valid_lens = states.valid_cache_lengths
    valid_lens.fill_(1)
    backend.warmup_sampling_offsets(valid_lens)
    gen_states_before = [
        backend._cpu_generator_per_slot[s].get_state().clone() for s in range(1, bs + 1)
    ]
    assert not backend._fused_small_k_sample_warmed
    assert not backend._fused_small_k_verify_warmed
    backend.warmup_prefill_sampling(prefill_logits)
    backend.warmup_verify_sampling(
        verify_logits,
        num_tokens_per_req=width,
        draft_probs=states.draft_probs,
        draft_q=None,
    )
    assert backend._fused_small_k_sample_warmed
    assert backend._fused_small_k_verify_warmed
    for s, state_before in zip(range(1, bs + 1), gen_states_before, strict=True):
        assert torch.equal(backend._cpu_generator_per_slot[s].get_state(), state_before)

    req_slots = torch.arange(1, bs + 1, dtype=torch.int64, device="cuda")
    sampling_info = SamplingBatchInfo(
        req_pool_indices=req_slots,
        valid_cache_lengths=valid_lens,
        draft_probs=states.draft_probs,
        vocab_size=vocab,
        device="cuda",
    )
    candidates = torch.zeros((bs, width), dtype=torch.int32, device="cuda")
    all_small_k_kernels = (
        _gather_and_expand_scalars_kernel,
        _small_k_bounds_kernel,
        _small_k_scan_kernel,
        _small_k_merge_joint_sample_kernel,
        _small_k_fallback_sample_kernel,
        _small_k_verify_merge_renorm_kernel,
        _small_k_sparse_chain_verify_kernel,
        _small_k_fallback_verify_kernel,
    )
    torch.cuda.synchronize()
    with ExitStack() as stack:
        compile_mocks = [
            stack.enter_context(patch.object(k, "_do_compile", wraps=k._do_compile))
            for k in all_small_k_kernels
        ]
        # Clobber shared _accept_length_buf before sample() and snapshot its
        # result immediately so verify() cannot mask a missing sample write.
        backend._accept_length_buf[:bs].fill_(-1)
        sampled, lengths = backend.sample(
            LogitsProcessorOutput(next_token_logits=prefill_logits),
            sampling_info,
        )
        sampled_snapshot = sampled.clone()
        lengths_snapshot = lengths.clone()
        backend._accept_length_buf[:bs].fill_(-1)
        v_pred, v_len = backend.verify(
            LogitsProcessorOutput(next_token_logits=verify_logits),
            sampling_info,
            candidates,
            tree=None,
        )
        torch.cuda.synchronize()
    for k, mock in zip(all_small_k_kernels, compile_mocks, strict=True):
        assert (
            mock.call_count == 0
        ), f"{k.fn.__name__} compiled {mock.call_count} time(s) after startup warmup"
    assert sampled_snapshot.shape == (bs,)
    assert lengths_snapshot.tolist() == [1] * bs
    assert v_pred.shape == (bs * width,)
    assert v_len.shape == (bs,)
    assert v_len.tolist() == [1] * bs

    # ForwardStepRunner.warmup_eager_sampling_variants skips work when CUDA
    # graphs are enabled (capture warms all variants) and warms when disabled.
    # Also verify ModelExecutor._warmup_sampling_with_scratch uses the actual
    # sampled logits dtype (e.g. BF16 model emitting FP32 logits like Ergo).
    from types import SimpleNamespace

    from tokenspeed.runtime.execution.forward_step import ForwardStepRunner
    from tokenspeed.runtime.execution.model_executor import ModelExecutor

    fresh_backend = FlashInferSamplingBackend(base_cfg)
    runner_graph = object.__new__(ForwardStepRunner)
    runner_graph.disable = False
    runner_graph.sampling_backend = fresh_backend
    runner_graph.runtime_states = states
    runner_graph.max_tokens_per_req = width
    runner_graph.warmup_eager_sampling_variants(verify_logits)
    assert not fresh_backend._fused_small_k_verify_warmed

    runner_eager = object.__new__(ForwardStepRunner)
    runner_eager.disable = True
    runner_eager.sampling_backend = fresh_backend
    runner_eager.runtime_states = states
    runner_eager.max_tokens_per_req = width
    runner_eager.warmup_eager_sampling_variants(verify_logits)
    assert torch.bfloat16 in fresh_backend._fused_small_k_verify_warmed_dtypes

    # BF16 model with an FP32 logits processor (like ErgoLogitsProcessor):
    # _warmup_sampling_with_scratch must compile FP32 sample + verify kernels
    # so the first live FP32 forward does not compile on the serving thread.
    fp32_backend = FlashInferSamplingBackend(base_cfg)
    fp32_backend.prepare_step([911, 912, 913, 914], [1, 2, 3, 4], small_k_params, width)
    fp32_runner = object.__new__(ForwardStepRunner)
    fp32_runner.disable = True
    fp32_runner.sampling_backend = fp32_backend
    fp32_runner.runtime_states = states
    fp32_runner.max_tokens_per_req = width
    fp32_exec = object.__new__(ModelExecutor)
    fp32_exec.device = "cuda"
    fp32_exec._sampled_logits_dtype = None
    fp32_exec.sampling_backend = fp32_backend
    fp32_exec.runtime_states = states
    fp32_exec.forward_step = fp32_runner
    fp32_exec.model_runner = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        model=SimpleNamespace(
            lm_head=SimpleNamespace(weight=torch.empty((1,), dtype=torch.bfloat16)),
            logits_processor=SimpleNamespace(
                sampled_shard_dtype=lambda _lm_head: torch.float32
            ),
        ),
    )
    fp32_exec._warmup_sampling_with_scratch(warm_prefill=True, warm_verify=True)
    assert torch.float32 in fp32_backend._fused_small_k_sample_warmed_dtypes
    assert torch.float32 in fp32_backend._fused_small_k_verify_warmed_dtypes

    fp32_sample_logits = torch.randn((bs, vocab), dtype=torch.float32, device="cuda")
    fp32_verify_logits = torch.randn(
        (bs * width, vocab), dtype=torch.float32, device="cuda"
    )
    torch.cuda.synchronize()
    with ExitStack() as stack:
        fp32_mocks = [
            stack.enter_context(patch.object(k, "_do_compile", wraps=k._do_compile))
            for k in all_small_k_kernels
        ]
        fp32_backend.sample(
            LogitsProcessorOutput(next_token_logits=fp32_sample_logits),
            sampling_info,
        )
        fp32_backend.verify(
            LogitsProcessorOutput(next_token_logits=fp32_verify_logits),
            sampling_info,
            candidates,
            tree=None,
        )
        torch.cuda.synchronize()
    for k, mock in zip(all_small_k_kernels, fp32_mocks, strict=True):
        assert (
            mock.call_count == 0
        ), f"{k.fn.__name__} compiled {mock.call_count} time(s) on first live FP32 forward"


def test_flashinfer_small_k_greedy_parity_with_unfiltered_peer():
    """Adding an unfiltered peer must not change a greedy token across fused and default routes."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from contextlib import ExitStack
    from unittest.mock import patch

    from tokenspeed_kernel.ops.sampling.cuda import fused_topk_topp_available
    from tokenspeed_kernel.ops.sampling.triton.fused_small_k import (
        _small_k_fallback_verify_kernel,
        _small_k_verify_merge_renorm_kernel,
    )
    from tokenspeed_kernel.platform import current_platform

    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import (
        CUDA_GRAPH_VARIANT_DEFAULT,
        SamplingBackendConfig,
    )
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K,
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.utils.env import global_server_args_dict

    global_server_args_dict.update(
        numerics="auto",
        enable_memory_saver=False,
        speculative_rejection_sample_method="standard",
    )

    def _norm(sp: SamplingParams) -> SamplingParams:
        sp.normalize(None)
        return sp

    width, pool = 4, 8
    for vocab, enable_output_logprobs in (
        (65536, False),
        (65536, True),
        (32768, False),
    ):
        cfg = SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="batch",
            logprob_order="blockwise",
            enable_packed_verify=False,
            enable_output_logprobs=enable_output_logprobs,
            max_bs=4,
            max_draft_tokens_per_req=width,
            max_req_pool_size=pool,
            vocab_size=vocab,
            device="cuda",
        )
        backend = FlashInferSamplingBackend(cfg)
        states = RuntimeStates(pool, vocab, vocab, width, "cuda")
        states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)
        states.draft_probs.zero_()
        states.draft_probs[1, :, 0] = 0.5
        states.draft_probs[2, :, 0] = 0.5

        sp_greedy = _norm(SamplingParams(temperature=1.0, top_k=1, top_p=1.0, seed=0))
        sp_unfiltered = _norm(
            SamplingParams(temperature=1.0, top_k=-1, top_p=1.0, seed=7)
        )

        base_logits = torch.full(
            (width, vocab), float("-inf"), dtype=torch.float32, device="cuda"
        )
        base_logits[0, 0] = -1e-8
        base_logits[0, 1] = 0.0
        base_logits[1:, 0] = 0.0

        overflow_logits = base_logits.clone()
        overflow_logits[1, :] = 0.0
        peer_logits = torch.zeros((width, vocab), dtype=torch.float32, device="cuda")

        # Warmup must compile the matching greedy_raw_logit_argmax specialization.
        backend.warmup_verify_sampling(
            base_logits,
            num_tokens_per_req=width,
            draft_probs=states.draft_probs,
            draft_q=None,
        )

        backend.prepare_step([1], [1], [sp_greedy], num_tokens_per_req=width)
        assert (
            backend.cuda_graph_replay_variant(width)
            == CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K
        )
        c1 = torch.tensor([[0, 0, 0, 0]], dtype=torch.int32, device="cuda")
        info1 = SamplingBatchInfo(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device="cuda"),
            valid_cache_lengths=states.valid_cache_lengths,
            draft_probs=states.draft_probs,
            vocab_size=vocab,
            device="cuda",
        )
        torch.cuda.synchronize()
        with ExitStack() as stack:
            mocks = [
                stack.enter_context(patch.object(k, "_do_compile", wraps=k._do_compile))
                for k in (
                    _small_k_verify_merge_renorm_kernel,
                    _small_k_fallback_verify_kernel,
                )
            ]
            p_fast, l_fast = backend.verify(
                LogitsProcessorOutput(next_token_logits=base_logits.clone()),
                info1,
                c1,
                tree=None,
            )
            p_fast, l_fast = p_fast.cpu().tolist(), l_fast.cpu().tolist()
            p_ovf, l_ovf = backend.verify(
                LogitsProcessorOutput(next_token_logits=overflow_logits.clone()),
                info1,
                c1,
                tree=None,
            )
            p_ovf, l_ovf = p_ovf.cpu().tolist(), l_ovf.cpu().tolist()
            torch.cuda.synchronize()
        for k, mock in zip(
            (_small_k_verify_merge_renorm_kernel, _small_k_fallback_verify_kernel),
            mocks,
            strict=True,
        ):
            assert (
                mock.call_count == 0
            ), f"{k.fn.__name__} recompiled after warmup for vocab={vocab}, logprobs={enable_output_logprobs}"

        assert l_fast == l_ovf, (vocab, enable_output_logprobs, l_fast, l_ovf)
        accepted = l_fast[0]
        assert p_fast[:accepted] == p_ovf[:accepted]
        expect_raw_logit = (not fused_topk_topp_available) or (
            vocab >= 65536 and not enable_output_logprobs
        )
        if expect_raw_logit:
            assert l_fast == [1]
            assert p_fast[0] == 1
        else:
            assert l_fast == [width]
            assert p_fast == [0, 0, 0, 0]

        if current_platform().is_nvidia:
            backend.prepare_step(
                [1, 2], [1, 2], [sp_greedy, sp_unfiltered], num_tokens_per_req=width
            )
            assert (
                backend.cuda_graph_replay_variant(width) == CUDA_GRAPH_VARIANT_DEFAULT
            )
            c2 = torch.tensor(
                [[0, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.int32, device="cuda"
            )
            info2 = SamplingBatchInfo(
                req_pool_indices=torch.tensor([1, 2], dtype=torch.int64, device="cuda"),
                valid_cache_lengths=states.valid_cache_lengths,
                draft_probs=states.draft_probs,
                vocab_size=vocab,
                device="cuda",
            )
            mixed_logits = torch.cat([base_logits, peer_logits], dim=0)
            p_mix, l_mix = backend.verify(
                LogitsProcessorOutput(next_token_logits=mixed_logits),
                info2,
                c2,
                tree=None,
            )
            p_mix, l_mix = p_mix[:width].cpu().tolist(), l_mix[:1].cpu().tolist()

            assert l_fast == l_mix, (vocab, enable_output_logprobs, l_fast, l_mix)
            assert l_ovf == l_mix, (vocab, enable_output_logprobs, l_ovf, l_mix)
            assert p_fast[:accepted] == p_mix[:accepted]
            assert p_ovf[:accepted] == p_mix[:accepted]


def test_flashinfer_small_k_sparse_draft_q_routing_and_warmup():
    """Verify DFlash2-style sparse DraftTreeQ hits fused_small_k_chain_verify without recompile."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from contextlib import ExitStack
    from unittest.mock import patch

    from tokenspeed_kernel.ops.sampling.triton.fused_small_k import (
        _small_k_bounds_kernel,
        _small_k_fallback_verify_kernel,
        _small_k_scan_kernel,
        _small_k_sparse_chain_verify_kernel,
        _small_k_verify_merge_renorm_kernel,
    )
    from tokenspeed_kernel.platform import current_platform

    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import (
        CUDA_GRAPH_VARIANT_DEFAULT,
        SamplingBackendConfig,
    )
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K,
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.utils.env import global_server_args_dict

    global_server_args_dict.update(
        numerics="auto",
        enable_memory_saver=False,
        speculative_rejection_sample_method="standard",
    )

    vocab, width, pool, top_k_q = 32768, 4, 8, 32
    cfg = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="batch",
        logprob_order="blockwise",
        enable_packed_verify=False,
        max_bs=4,
        max_draft_tokens_per_req=width,
        max_req_pool_size=pool,
        vocab_size=vocab,
        device="cuda",
    )
    backend = FlashInferSamplingBackend(cfg)
    states = RuntimeStates(pool, vocab, vocab, width, "cuda")
    states.init_draft_tree_q(
        num_nodes=width, num_slots=width - 1, num_candidates=top_k_q
    )
    draft_q = states.future_draft_q
    assert draft_q is not None

    # Populate request slot 3 with a valid sparse chain and slot 5 with a missing
    # proposal (slot == -1) so both active and unproposed sparse rows are exercised.
    for s in range(width - 1):
        draft_q.q_ids[3, s] = torch.arange(
            100 + s * 40, 100 + s * 40 + top_k_q, dtype=torch.int32, device="cuda"
        )
        probs = torch.linspace(1.0, 0.2, top_k_q, dtype=torch.float32, device="cuda")
        draft_q.q[3, s] = probs / probs.sum()
        draft_q.slot[3, s + 1] = s
        draft_q.pos[3, s + 1] = 0

    g = torch.Generator(device="cuda").manual_seed(42)
    logits = torch.randn(
        (2 * width, vocab), dtype=torch.bfloat16, device="cuda", generator=g
    )
    # Give the draft tokens high logits on slot 3 so step 0 accepts and step 1 rejects.
    logits[0, 100] = 12.0
    logits[1, 140] = -12.0
    logits[1, 500] = 12.0
    logits[4, 777] = 12.0

    # Eager warmup with draft_probs=None and draft_q=... compiles the sparse
    # fused small-K verify kernels once.
    backend.warmup_verify_sampling(
        logits,
        num_tokens_per_req=width,
        draft_probs=None,
        draft_q=draft_q,
    )
    assert (torch.bfloat16, True) in backend._fused_small_k_verify_warmed_keys

    sp_small = SamplingParams(temperature=0.7, top_k=20, top_p=0.95, seed=11)
    sp_small.normalize(None)
    sp_small2 = SamplingParams(temperature=0.7, top_k=20, top_p=0.95, seed=12)
    sp_small2.normalize(None)
    backend.prepare_step(
        [1, 2], [3, 5], [sp_small, sp_small2], num_tokens_per_req=width
    )
    assert (
        backend.cuda_graph_replay_variant(width)
        == CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K
    )

    candidates = torch.tensor(
        [[0, 100, 140, 180], [0, 10, 20, 30]], dtype=torch.int32, device="cuda"
    )
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor([3, 5], dtype=torch.int64, device="cuda"),
        valid_cache_lengths=states.valid_cache_lengths,
        draft_probs=None,
        draft_q=draft_q,
        vocab_size=vocab,
        device="cuda",
    )

    verify_kernels = (
        _small_k_bounds_kernel,
        _small_k_scan_kernel,
        _small_k_verify_merge_renorm_kernel,
        _small_k_sparse_chain_verify_kernel,
        _small_k_fallback_verify_kernel,
    )
    # Save coins before the fused call so we can compare against the default
    # route on NVIDIA with identical random draws.
    saved_coins = backend._coins_buf[:2, :width].clone()
    saved_final = backend._final_coins_buf[:2].clone()
    torch.cuda.synchronize()
    with ExitStack() as stack:
        mocks = [
            stack.enter_context(patch.object(k, "_do_compile", wraps=k._do_compile))
            for k in verify_kernels
        ]
        # Guard against silently falling through to _native_verify_probabilities.
        native_spy = stack.enter_context(
            patch.object(
                backend,
                "_native_verify_probabilities_for_chain",
                wraps=backend._native_verify_probabilities_for_chain,
            )
        )
        p_fused, l_fused = backend.verify(
            LogitsProcessorOutput(next_token_logits=logits.clone()),
            info,
            candidates,
            tree=None,
        )
        p_fused = p_fused.cpu().tolist()
        l_fused = l_fused.cpu().tolist()
        torch.cuda.synchronize()
    assert native_spy.call_count == 0, "sparse DraftTreeQ must hit fused small-K verify"
    for k, mock in zip(verify_kernels, mocks, strict=True):
        assert (
            mock.call_count == 0
        ), f"{k.fn.__name__} recompiled on first live sparse DraftTreeQ verify"
    # Req 0 (slot 3): step 0 accepts 100, step 1 rejects 140 and draws 500 -> len=2.
    # Req 1 (slot 5): slot==-1 rejects step 0 and draws 777 from target -> len=1.
    assert l_fused == [2, 1], l_fused
    assert p_fused[0] == 100 and p_fused[1] == 500
    assert p_fused[width] == 777

    if current_platform().is_nvidia:
        # Force default unfused sparse_q route with the exact same coins and verify parity.
        backend._set_small_k_mode(False)
        assert backend.cuda_graph_replay_variant(width) == CUDA_GRAPH_VARIANT_DEFAULT
        backend._coins_buf[:2, :width].copy_(saved_coins)
        backend._final_coins_buf[:2].copy_(saved_final)
        p_ref, l_ref = backend.verify(
            LogitsProcessorOutput(next_token_logits=logits.clone()),
            info,
            candidates,
            tree=None,
        )
        p_ref = p_ref.cpu().tolist()
        l_ref = l_ref.cpu().tolist()
        assert l_fused == l_ref, (l_fused, l_ref)
        for req_i in range(2):
            acc = l_ref[req_i]
            assert (
                p_fused[req_i * width : req_i * width + acc]
                == p_ref[req_i * width : req_i * width + acc]
            )


def test_interstep_decode_prep_kernels_and_legacy_coins():
    """Verify fused decode input prep, decode ID gather/clamp, state-table mask, and single-call coins."""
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
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.sampling.utils import coin_eps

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

    # Single-call uniform_(n + 1) in _refill_legacy_coins is bitwise identical
    # to separate uniform_(n) + uniform_(1) and preserves CPU Generator state.
    cfg = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="batch",
        logprob_order="blockwise",
        enable_packed_verify=False,
        max_bs=8,
        max_draft_tokens_per_req=width,
        max_req_pool_size=pool,
        vocab_size=256,
        device="cuda",
    )
    backend = FlashInferSamplingBackend(cfg)
    params = [
        SamplingParams(temperature=0.7, top_k=20, top_p=0.95, seed=1000 + i)
        for i in range(bs)
    ]
    for p in params:
        p.normalize(None)
    slot_list = [1, 3, 5, 7, 9]
    backend.prepare_step([10, 11, 12, 13, 14], slot_list, params, width)
    # Build exact reference generators cloned BEFORE a fresh refill.
    ref_gens = [backend._cpu_generator_per_slot[s].clone_state() for s in slot_list]
    lo = coin_eps(backend._coins_buf.dtype)
    # Test both pure decode and incomplete prefill row 2.
    for incomplete in (False, True):
        if incomplete:
            backend.set_prefill_chunks(
                [0, 0, 0, 0, 0], [4, 4, 2, 4, 4], [4, 4, 8, 4, 4]
            )
            backend._prefill_state.prepare(capture=False)
        else:
            backend._prefill_state.prepare(capture=True)
        ref_coins = torch.empty((bs, width), dtype=torch.float32)
        ref_final = torch.empty((bs,), dtype=torch.float32)
        for i, gen in enumerate(ref_gens):
            row_gen = gen.clone_state() if (incomplete and i == 2) else gen
            ref_coins[i].uniform_(lo, 1.0, generator=row_gen)
            ref_final[i].uniform_(lo, 1.0, generator=row_gen)
        backend._refill_legacy_coins(
            num_tokens_per_req=width, bs=bs, request_pool_indices=slot_list
        )
        torch.cuda.synchronize()
        assert torch.equal(backend._coins_buf[:bs, :width].cpu(), ref_coins)
        assert torch.equal(backend._final_coins_buf[:bs].cpu(), ref_final)
        for s, ref_g in zip(slot_list, ref_gens, strict=True):
            assert torch.equal(
                backend._cpu_generator_per_slot[s].get_state(), ref_g.get_state()
            )

    # InputBuffers.load_round_inputs pure-decode contract: always loads the
    # full native draft width (W = future_input_map.shape[1]) and clamps col 0
    # to input_vocab_size - 1 and draft cols >= 1 to min(vocab, input_vocab) - 1.
    from tokenspeed.runtime.execution.input_buffer import InputBuffers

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

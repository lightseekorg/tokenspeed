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
            req_slots = torch.arange(1, bs + 1, dtype=torch.int32, device="cuda")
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
            )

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

    # warmup_prefill_sampling compiles fused small-K sample() kernels without
    # touching request RNG state, so the first live prefill sample does not JIT.
    from contextlib import ExitStack
    from unittest.mock import patch

    from tokenspeed_kernel.ops.sampling.triton.fused_small_k import (
        _small_k_bounds_kernel,
        _small_k_fallback_sample_kernel,
        _small_k_merge_joint_sample_kernel,
        _small_k_scan_kernel,
    )

    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

    prefill_logits = torch.randn((bs, vocab), dtype=torch.bfloat16, device="cuda")
    valid_lens = torch.ones((pool + 1,), dtype=torch.int32, device="cuda")
    backend.warmup_sampling_offsets(valid_lens)
    gen_states_before = [
        backend._cpu_generator_per_slot[s].get_state().clone() for s in range(1, bs + 1)
    ]
    assert not backend._fused_small_k_sample_warmed
    backend.warmup_prefill_sampling(prefill_logits)
    assert backend._fused_small_k_sample_warmed
    for s, state_before in zip(range(1, bs + 1), gen_states_before, strict=True):
        assert torch.equal(backend._cpu_generator_per_slot[s].get_state(), state_before)

    req_slots = torch.arange(1, bs + 1, dtype=torch.int32, device="cuda")
    sampling_info = SamplingBatchInfo(
        req_pool_indices=req_slots,
        valid_cache_lengths=valid_lens,
        vocab_size=vocab,
        device="cuda",
    )
    sample_kernels = (
        _small_k_bounds_kernel,
        _small_k_scan_kernel,
        _small_k_merge_joint_sample_kernel,
        _small_k_fallback_sample_kernel,
    )
    torch.cuda.synchronize()
    with ExitStack() as stack:
        compile_mocks = [
            stack.enter_context(patch.object(k, "_do_compile", wraps=k._do_compile))
            for k in sample_kernels
        ]
        sampled, lengths = backend.sample(
            LogitsProcessorOutput(next_token_logits=prefill_logits),
            sampling_info,
        )
        torch.cuda.synchronize()
    for k, mock in zip(sample_kernels, compile_mocks, strict=True):
        assert (
            mock.call_count == 0
        ), f"{k.fn.__name__} compiled {mock.call_count} time(s) on first live prefill"
    assert sampled.shape == (bs,)
    assert lengths.tolist() == [1] * bs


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

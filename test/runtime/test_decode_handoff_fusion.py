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

"""Runtime integration tests for fused decode handoff, slot binding, and VMM."""

from __future__ import annotations

import gc
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.ops.attention.mla import (
    refresh_decode_page_tables_2w2s,
    scatter_slot_block_table_runs_pair,
)
from tokenspeed_kernel.ops.metadata import DecodeHandoffIsolation
from tokenspeed_kernel.ops.metadata.decode_handoff import (
    _bind_sampling_scalar_slots_kernel,
    _clear_verify_masks_kernel,
    _decode_handoff_chain_kernel,
    _write_remote_spec_candidates_kernel,
)
from tokenspeed_kernel.platform import current_platform

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.execution.input_buffer import InputBuffers  # noqa: E402
from tokenspeed.runtime.execution.runtime_states import RuntimeStates  # noqa: E402
from tokenspeed.runtime.sampling.backends.base import (  # noqa: E402
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.flashinfer import (  # noqa: E402
    FlashInferSamplingBackend,
)
from tokenspeed.runtime.sampling.backends.triton import (  # noqa: E402
    TritonSamplingBackend,
)
from tokenspeed.runtime.sampling.sampling_params import SamplingParams  # noqa: E402
from tokenspeed.runtime.utils.torch_memory_saver_adapter import (  # noqa: E402
    TorchMemorySaverAdapter,
)

register_cuda_ci(est_time=40, suite="runtime-1gpu")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _kernel_test_utils():
    """Load tokenspeed-kernel test helpers (``assert_no_triton_compile``)."""
    helper = Path(__file__).resolve().parents[2] / "tokenspeed-kernel/test/utils.py"
    spec = importlib.util.spec_from_file_location("kernel_test_utils", helper)
    assert spec is not None and spec.loader is not None
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils


def _make_handoff_env(
    *,
    bs: int,
    num_admitted: int,
    width: int,
    vocab: int,
    max_bs: int,
    pool: int,
    synthetic_al: float | None,
    validate_local: bool,
    warmup: bool,
) -> tuple[RuntimeStates, InputBuffers, torch.Tensor | None]:
    """Build identical runtime-state and input-buffer fixtures for parity."""
    device = "cuda"
    pool_ids = list(range(1, bs + 1))
    states = RuntimeStates(pool, vocab, vocab, width, device)
    states.future_input_map.zero_()
    states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)
    states.validate_local_drafts = validate_local
    states.valid_cache_lengths.fill_(8)
    ib = InputBuffers(max_bs, max_bs * width, pool, device)
    synth = (
        torch.full((max_bs,), 4, dtype=torch.int32, device=device)
        if synthetic_al is not None
        else None
    )
    if warmup:
        ib.warmup_kernels(
            states.valid_cache_lengths, future_input_map=states.future_input_map
        )
        ib.warmup_decode_handoff(states, isolate_inline=True, synthetic_lengths=synth)
    slots = torch.tensor(pool_ids, dtype=torch.int64, device=device)
    ib.req_pool_indices_buf[:bs].copy_(slots)
    windows = torch.full((bs, width), 5, dtype=torch.int32, device=device)
    states.draft_probs[slots, :-1] = 0.25
    states.record_draft_samples(slots, windows[:, 1:], step=0)
    states.publish_draft_window(slots, windows, proposed=True)
    for i in range(num_admitted):
        slot = pool_ids[i]
        if i % 3 == 1:
            states.draft_probs[slot, 2, 5] = 0.0
        elif i % 3 == 2:
            states.spec_candidates_ready[slot] = False
    return states, ib, synth


@pytest.mark.parametrize("num_admitted", [0, 1, 2, 7, 32])
@pytest.mark.parametrize("synthetic_al", [None, 3.0, 3.51])
def test_inline_isolation_matches_separate_isolation_and_cleans_dirty_masks(
    num_admitted: int, synthetic_al: float | None
):
    """Verify TP=1 inline isolation matches separate isolation without JIT."""
    from test.runtime.test_deepseek_v41_inputs import _op, _state

    utils = _kernel_test_utils()
    width, vocab, max_bs, pool = 6, 128, 40, 64
    bs = max(num_admitted, 32)
    records = {f"r{i}": _state([1, 2], [5]) for i in range(bs)}
    rids = list(records)
    pool_ids = list(range(1, bs + 1))

    states_a, ib_a, synth_a = _make_handoff_env(
        bs=bs,
        num_admitted=num_admitted,
        width=width,
        vocab=vocab,
        max_bs=max_bs,
        pool=pool,
        synthetic_al=synthetic_al,
        validate_local=False,
        warmup=True,
    )
    states_b, ib_b, synth_b = _make_handoff_env(
        bs=bs,
        num_admitted=num_admitted,
        width=width,
        vocab=vocab,
        max_bs=max_bs,
        pool=pool,
        synthetic_al=synthetic_al,
        validate_local=False,
        warmup=False,
    )

    overrides = [
        (5 if i % 4 != 3 else 7) if i < num_admitted else -1 for i in range(bs)
    ]
    op = _op(records, rids, pool_ids, [width] * bs, [], [], overrides)

    iso_a = DecodeHandoffIsolation(
        ib_a.invalid_drafts_buf, ib_a.force_single_token_verify_buf, synth_a
    )
    with utils.assert_no_triton_compile(
        _decode_handoff_chain_kernel, _clear_verify_masks_kernel
    ):
        inv_a = ib_a.load_round_inputs(
            op, states_a, bs * width, overrides, ngram_inputs=None, isolation=iso_a
        )
    inv_b = ib_b.load_round_inputs(
        op, states_b, bs * width, overrides, ngram_inputs=None, isolation=None
    )
    if inv_b is not None:
        ib_b.isolate_invalid_drafts(inv_b, 0)
    if synth_b is not None:
        synth_b[:bs].masked_fill_(ib_b.force_single_token_verify_buf[:bs], 1)

    if num_admitted == 0:
        assert inv_a is None and inv_b is None
    else:
        assert inv_a is not None and inv_b is not None
        assert torch.equal(inv_a, inv_b)
    assert torch.equal(ib_a.invalid_drafts_buf, ib_b.invalid_drafts_buf)
    assert torch.equal(
        ib_a.force_single_token_verify_buf, ib_b.force_single_token_verify_buf
    )
    assert torch.equal(states_a.future_input_map, states_b.future_input_map)
    assert torch.equal(states_a.draft_sample_ids, states_b.draft_sample_ids)
    assert torch.equal(states_a.spec_candidates_ready, states_b.spec_candidates_ready)
    if synth_a is not None:
        assert synth_b is not None
        assert torch.equal(synth_a, synth_b)

    # Local-only decode on the next step must clear dirty masks cleanly.
    local_op = _op(records, rids[:4], pool_ids[:4], [width] * 4, [], [], [-1] * 4)
    with utils.assert_no_triton_compile(_clear_verify_masks_kernel):
        assert (
            ib_a.load_round_inputs(
                local_op, states_a, 4 * width, None, ngram_inputs=None
            )
            is None
        )
    assert not ib_a.invalid_drafts_buf.any()
    assert not ib_a.force_single_token_verify_buf.any()


@pytest.mark.parametrize("with_overrides", [False, True])
def test_validate_local_drafts_fused_handoff_parity_and_no_recompile(
    with_overrides: bool,
):
    """Verify validate_local_drafts keeps local anchors and warms both paths."""
    from test.runtime.test_deepseek_v41_inputs import _op, _state

    utils = _kernel_test_utils()
    width, vocab, max_bs, pool, bs = 6, 128, 32, 64, 12
    records = {f"r{i}": _state([1, 2], [5]) for i in range(bs)}
    rids = list(records)
    pool_ids = list(range(1, bs + 1))

    states_a, ib_a, _ = _make_handoff_env(
        bs=bs,
        num_admitted=bs,
        width=width,
        vocab=vocab,
        max_bs=max_bs,
        pool=pool,
        synthetic_al=None,
        validate_local=True,
        warmup=True,
    )
    states_b, ib_b, _ = _make_handoff_env(
        bs=bs,
        num_admitted=bs,
        width=width,
        vocab=vocab,
        max_bs=max_bs,
        pool=pool,
        synthetic_al=None,
        validate_local=True,
        warmup=False,
    )
    overrides = [5 if i % 4 == 0 else -1 for i in range(bs)] if with_overrides else None
    op = _op(records, rids, pool_ids, [width] * bs, [], [], overrides or [-1] * bs)
    iso_a = DecodeHandoffIsolation(
        ib_a.invalid_drafts_buf, ib_a.force_single_token_verify_buf, None
    )
    with utils.assert_no_triton_compile(_decode_handoff_chain_kernel):
        inv_a = ib_a.load_round_inputs(
            op, states_a, bs * width, overrides, ngram_inputs=None, isolation=iso_a
        )
    inv_b = ib_b.load_round_inputs(
        op, states_b, bs * width, overrides, ngram_inputs=None, isolation=None
    )
    assert inv_a is not None and inv_b is not None
    ib_b.isolate_invalid_drafts(inv_b, 0)
    assert torch.equal(inv_a, inv_b)
    assert torch.equal(ib_a.invalid_drafts_buf, ib_b.invalid_drafts_buf)
    assert torch.equal(
        ib_a.force_single_token_verify_buf, ib_b.force_single_token_verify_buf
    )
    assert torch.equal(states_a.future_input_map, states_b.future_input_map)
    assert torch.equal(states_a.spec_candidates_ready, states_b.spec_candidates_ready)


@pytest.mark.parametrize(
    "backend_cls",
    [
        pytest.param(
            FlashInferSamplingBackend,
            marks=pytest.mark.skipif(
                torch.version.hip is not None, reason="FlashInfer requires NVIDIA CUDA"
            ),
        ),
        TritonSamplingBackend,
    ],
)
def test_batched_sampling_scalar_slot_reset_and_warmup_no_recompile(backend_cls):
    """Verify batched sampling scalar resets match params without recompile."""
    utils = _kernel_test_utils()
    device = "cuda"
    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="per-request",
        logprob_order="torch",
        enable_packed_verify=False,
        max_bs=32,
        max_draft_tokens_per_req=6,
        max_req_pool_size=64,
        vocab_size=256,
        device=device,
        enable_tp_sync=False,
    )
    backend = backend_cls(config)
    initial_pad_top_k = int(backend._top_k_pool[0].item())
    valid = torch.zeros(65, dtype=torch.int32, device=device)
    backend.warmup_sampling_offsets(valid)
    assert int(backend._top_k_pool[0].item()) == initial_pad_top_k

    with utils.assert_no_triton_compile(_bind_sampling_scalar_slots_kernel):
        for step, slots in enumerate(([5], [5, 12, 33, 64], [1, 2, 3, 4, 5, 6, 7])):
            params = [
                SamplingParams(
                    temperature=0.0 if i == 0 else 0.5 + 0.1 * i,
                    top_k=-1 if i % 2 == 0 else 16 + i,
                    top_p=1.0 if i % 2 == 0 else 0.9 - 0.05 * i,
                    seed=1000 * step + i,
                )
                for i in range(len(slots))
            ]
            for sp in params:
                sp.normalize(None)
            adms = [100 * step + i + 1 for i in range(len(slots))]
            backend.prepare_step(adms, slots, params, num_tokens_per_req=6)
            for slot, sp in zip(slots, params, strict=True):
                assert backend._temperature_pool[slot].item() == pytest.approx(
                    float(sp.temperature)
                )
                assert backend._top_k_pool[slot].item() == int(sp.top_k)
                assert backend._top_p_pool[slot].item() == pytest.approx(
                    float(sp.top_p)
                )
                assert backend._seed_pool[slot].item() == int(sp.seed)
                if isinstance(backend, FlashInferSamplingBackend):
                    gen = backend._cpu_generator_per_slot[slot]
                    assert gen is not None
                    assert gen.initial_seed() == int(sp.seed)


def test_remote_spec_candidate_warmup_no_recompile():
    """Verify remote candidate writes warm cleanly and keep pad slot clean."""
    utils = _kernel_test_utils()
    states = RuntimeStates(32, 64, 64, 6, "cuda")
    states.init_draft_probs(spec_num_tokens=6, reject_threshold=2.0)
    states.warmup_admission_kernels(32)
    assert states.spec_candidates_ready[32].item() is False
    assert (states.draft_sample_ids[32] == -1).all()

    q = torch.full((5, 64), 1.0 / 64.0, dtype=torch.float32).numpy().tobytes()
    with utils.assert_no_triton_compile(_write_remote_spec_candidates_kernel):
        for slot in (1, 5, 17, 31):
            cands = [slot, slot + 1, slot + 2, slot + 3, slot + 4, slot + 5]
            states.write_remote_spec_candidate_ids(slot, cands, q)
            assert states.future_input_map[slot].tolist() == cands
            assert states.draft_sample_ids[slot].tolist() == cands[1:]
            assert states.spec_candidates_ready[slot].item() is True


def _check_decode_handoff_memory_saver_on_cuda() -> None:
    """Exercise fused handoff, slot binding, and 2w2s under VMM pause/resume."""
    from test.runtime.test_deepseek_v41_inputs import _op, _state

    device = "cuda"
    width, vocab, max_bs, pool = 6, 128, 16, 32
    adapter = TorchMemorySaverAdapter.create(enable=True, device=device)
    with adapter.named_region("runtime_states"):
        states = RuntimeStates(pool, vocab, vocab, width, device)
        states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)
        cfg = SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order="torch",
            enable_packed_verify=False,
            max_bs=max_bs,
            max_draft_tokens_per_req=width,
            max_req_pool_size=pool,
            vocab_size=vocab,
            device=device,
            enable_tp_sync=False,
        )
        sampler = TritonSamplingBackend(cfg)
        slot_t0 = torch.zeros((pool + 1, 16), dtype=torch.int32, device=device)
        slot_t1 = torch.zeros((pool + 1, 16), dtype=torch.int32, device=device)
        wo0 = torch.zeros((max_bs, 32), dtype=torch.int32, device=device)
        wo1 = torch.zeros((max_bs, 32), dtype=torch.int32, device=device)
        sp0 = torch.zeros((max_bs, 2), dtype=torch.int32, device=device)
        sp1 = torch.zeros((max_bs, 2), dtype=torch.int32, device=device)
        so0 = torch.zeros((max_bs, 16), dtype=torch.int32, device=device)
        so1 = torch.zeros((max_bs, 16), dtype=torch.int32, device=device)
    with adapter.named_region("executor_inputs"):
        ib = InputBuffers(max_bs, max_bs * width, pool, device)

    states.warmup_admission_kernels(pool)
    ib.warmup_kernels(
        states.valid_cache_lengths, future_input_map=states.future_input_map
    )
    ib.warmup_decode_handoff(states, isolate_inline=True, synthetic_lengths=None)
    sampler.warmup_sampling_offsets(states.valid_cache_lengths)

    q_bytes = (
        torch.full((width - 1, vocab), 1.0 / vocab, dtype=torch.float32)
        .numpy()
        .tobytes()
    )
    records = {f"r{i}": _state([1, 2], [5]) for i in range(4)}
    rids = list(records)
    pool_ids = [1, 2, 3, 4]
    cands = [5, 6, 7, 8, 9, 10]
    for slot in pool_ids:
        states.write_remote_spec_candidate_ids(slot, cands, q_bytes)
    params = [
        SamplingParams(temperature=0.6, top_k=16, top_p=0.9, seed=10 + i)
        for i in range(4)
    ]
    for sp in params:
        sp.normalize(None)
    sampler.prepare_step([101, 102, 103, 104], pool_ids, params, width)

    future_ptr = states.future_input_map.data_ptr()
    temp_ptr = sampler._temperature_pool.data_ptr()
    force_ptr = ib.force_single_token_verify_buf.data_ptr()
    slot_t0_ptr = slot_t0.data_ptr()

    def _run_step(step_adm_base: int) -> None:
        ib.req_pool_indices_buf[:4].copy_(
            torch.tensor(pool_ids, dtype=torch.int64, device=device)
        )
        op = _op(records, rids, pool_ids, [width] * 4, [], [], [5, 5, -1, -1])
        iso = DecodeHandoffIsolation(
            ib.invalid_drafts_buf, ib.force_single_token_verify_buf, None
        )
        inv = ib.load_round_inputs(
            op, states, 4 * width, [5, 5, -1, -1], ngram_inputs=None, isolation=iso
        )
        assert inv is not None and not inv.any()
        step_params = [
            SamplingParams(temperature=0.7, top_k=8, top_p=0.95, seed=step_adm_base + i)
            for i in range(4)
        ]
        for sp in step_params:
            sp.normalize(None)
        sampler.prepare_step(
            [step_adm_base + i for i in range(4)], pool_ids, step_params, width
        )
        rs = torch.tensor([1, 2], dtype=torch.int32, device=device)
        st = torch.tensor([0, 0], dtype=torch.int32, device=device)
        rc = torch.tensor([2, 2], dtype=torch.int32, device=device)
        ro = torch.tensor([0, 2], dtype=torch.int32, device=device)
        vals = torch.tensor([11, 12, 13, 14], dtype=torch.int32, device=device)
        scatter_slot_block_table_runs_pair(
            slot_t0, rs, st, rc, ro, vals, slot_t1, rs, st, rc, ro, vals
        )
        win = torch.tensor([[3, 4], [5, 6]], dtype=torch.int32, device=device)
        fc = torch.tensor([0, 2], dtype=torch.int32, device=device)
        refresh_decode_page_tables_2w2s(
            (win, fc, wo0[:2], sp0[:2]),
            (win, fc, wo1[:2], sp1[:2]),
            (slot_t0, rs, rc, so0[:2, :4], 4),
            (slot_t1, rs, rc, so1[:2, :4], 4),
            2,
        )
        torch.cuda.synchronize()
        assert so0[0, :4].tolist() == [11, 12, -1, -1]
        assert wo0[1, 2:4].tolist() == [5, 6]

    _run_step(200)
    for cycle in range(2):
        adapter.pause(tag="weights")
        gc.collect()
        torch.cuda.empty_cache()
        ordinary = sum(
            seg["total_size"]
            for seg in torch.cuda.memory_snapshot()
            if seg["device"] == torch.cuda.current_device()
            and tuple(seg["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0
        adapter.resume(tag="weights")
        assert states.future_input_map.data_ptr() == future_ptr
        assert sampler._temperature_pool.data_ptr() == temp_ptr
        assert ib.force_single_token_verify_buf.data_ptr() == force_ptr
        assert slot_t0.data_ptr() == slot_t0_ptr
        assert sampler._seed_pool[1].item() == 200 + cycle * 100
        for slot in pool_ids:
            states.write_remote_spec_candidate_ids(slot, cands, q_bytes)
        _run_step(300 + cycle * 100)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_nvidia,
    reason="requires an NVIDIA GPU",
)
def test_decode_handoff_memory_saver_zero_occupancy():
    """Verify fused handoff, binding, and 2w2s leave 0 ordinary bytes on VMM."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_decode_handoff_fusion import "
                "_check_decode_handoff_memory_saver_on_cuda; "
                "_check_decode_handoff_memory_saver_on_cuda()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=90,
        )

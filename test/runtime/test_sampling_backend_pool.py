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

"""Sampling-backend pool-state invariants.

Locks the sampling backend's per-slot state machine:

    prepare_step(rids, pool_indices, sp_list)
      ├─ flip detection against ``_last_admission_per_slot``
      ├─ _reset_slot(p, sp) — scatter scalars, counts, logit_bias, gen
      └─ _prepare_step_hook — coin refill (if coin-owning backend)

These invariants are hot-path-critical: a wrong flip call leaves stale
penalty counts or bias rows active for a new request, and a missed flip
leaves a finished request's scalars live for its slot's next tenant.

Tests below cover:
  * greedy backend opts out of pool state (prepare_step is a no-op).
  * flashinfer backend scatters temperature/top_k/top_p/seed on flip.
  * steady-state: same rid+slot across steps → no redundant _reset_slot.
  * slot recycle: slot reassigned to a new rid → _reset_slot fires.
  * flashinfer_full additionally scatters penalty scalars, counts (zero),
    and logit_bias (zero-then-scatter) on flip; out-of-vocab bias raises.
  * boundary asserts: misaligned rid/pool/sp lists, out-of-range pool_idx.

Runs on CUDA because the backends allocate GPU tensors in ``__init__``;
the test doesn't invoke any flashinfer kernels.
"""

import dataclasses
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from tokenspeed.runtime.execution.forward_step import (  # noqa: E402
    ForwardStepRunner,
)
from tokenspeed.runtime.layers.attention.backends.base import (  # noqa: E402
    AttentionBackend,
)
from tokenspeed.runtime.layers.logits_processor import (  # noqa: E402
    LogitsProcessorOutput,
)
from tokenspeed.runtime.sampling.backends.base import (  # noqa: E402
    CUDA_GRAPH_VARIANT_DEFAULT,
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.flashinfer import (  # noqa: E402
    FlashInferSamplingBackend,
)
from tokenspeed.runtime.sampling.backends.flashinfer_full import (  # noqa: E402
    FlashInferFullSamplingBackend,
)
from tokenspeed.runtime.sampling.backends.greedy import (  # noqa: E402
    GreedySamplingBackend,
)
from tokenspeed.runtime.sampling.backends.triton import (  # noqa: E402
    _SAMPLE_ROUTE_GUMBEL_GENERIC,
    _SAMPLE_ROUTE_GUMBEL_NO_FILTER,
    _SAMPLE_ROUTE_GUMBEL_TOP_K,
    _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P,
    _SAMPLE_ROUTE_GUMBEL_TOP_P,
    CUDA_GRAPH_VARIANT_TRITON_NO_FILTER,
    CUDA_GRAPH_VARIANT_TRITON_TOP_K,
    CUDA_GRAPH_VARIANT_TRITON_TOP_K_TOP_P,
    CUDA_GRAPH_VARIANT_TRITON_TOP_P,
    CUDA_GRAPH_VARIANT_TRITON_VERIFY_NO_FILTER,
    TritonSamplingBackend,
)
from tokenspeed.runtime.sampling.backends.triton_full import (  # noqa: E402
    CUDA_GRAPH_VARIANT_TRITON_FULL_MIN_P,
    CUDA_GRAPH_VARIANT_TRITON_FULL_TOP_K_TOP_P_MIN_P,
    TritonFullSamplingBackend,
)
from tokenspeed.runtime.sampling.sampling_batch_info import (  # noqa: E402
    SamplingBatchInfo,
)
from tokenspeed.runtime.sampling.sampling_params import SamplingParams  # noqa: E402

VOCAB = 1024
POOL = 8  # max_req_pool_size → pool_rows == POOL + 1


def _make_config() -> SamplingBackendConfig:
    return SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="batch",
        logprob_order="torch",
        max_bs=4,
        max_draft_tokens_per_req=4,
        max_req_pool_size=POOL,
        vocab_size=VOCAB,
        device="cuda",
        enable_packed_verify=False,
    )


def _sp(rid_suffix: str, **overrides) -> SamplingParams:
    """Build a normalized SamplingParams with an rid-specific seed. The
    rid suffix drives the seed so per-test sp values stay distinct even
    when only temperature differs."""
    defaults = dict(
        temperature=1.0,
        top_k=-1,
        top_p=1.0,
        min_p=0.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        seed=abs(hash(rid_suffix)) % (2**31),
    )
    defaults.update(overrides)
    sp = SamplingParams(**defaults)
    sp.resolve_seed(f"rid_{rid_suffix}")
    sp.normalize(None)
    return sp


def _assert_logit_bias_h2d_is_async(backend) -> None:
    """The bias scatter on flip must not stall the host: no pageable H2D
    memcpy and no cudaStreamSynchronize while the stream is busy, and the
    row still holds the requested values once the stream drains."""
    sp = _sp("bias")
    sp.logit_bias = {"100": 2.0, "200": -1.5, "300": 0.25}
    busy = torch.randn((4096, 4096), device="cuda")
    for _ in range(8):
        busy = busy @ busy
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        backend.prepare_step(
            admission_ids=[29],
            request_pool_indices=[5],
            sampling_params_list=[sp],
        )
    torch.cuda.synchronize()
    names = [e.name for e in prof.events()]
    if not any("Memcpy HtoD" in n for n in names):
        pytest.skip("profiler collected no CUDA memcpy activity")
    assert "cudaStreamSynchronize" not in names
    assert not any("Pageable -> Device" in n for n in names), names
    assert any("Pinned -> Device" in n for n in names), names
    row = backend._logit_bias[5]
    first = row[100].item()
    assert first == 2.0 or round(abs(first - 2.0), 2) == 0
    first = row[200].item()
    assert first == -1.5 or round(abs(first - -1.5), 2) == 0
    first = row[300].item()
    assert first == 0.25 or round(abs(first - 0.25), 2) == 0
    first = row[150].item()
    assert first == 0.0 or round(abs(first - 0.0), 3) == 0


class TestGreedyNoPoolState:
    """Greedy backend declares ``_HAS_POOL_STATE = False`` so prepare_step
    must short-circuit with no allocation or iteration. Guards against a
    future refactor accidentally forcing pool tracking on stateless
    backends."""

    def test_prepare_step_is_noop(self):
        b = GreedySamplingBackend(_make_config())
        assert b.slot_state_bytes() == 0
        # Must not raise even with nonsensical inputs — short-circuits.
        b.prepare_step(
            admission_ids=[1, 2],
            request_pool_indices=[999, -1],  # would fail bounds check otherwise
            sampling_params_list=[_sp("a"), _sp("b")],
        )


class TestFlashInferFlipDetection:
    """flashinfer's pool-indexed scalar buffers are core scheduler state.
    These tests pin flip semantics down at the Python state-machine level
    (no kernel invocation needed)."""

    def setup_method(self):
        self.backend = FlashInferSamplingBackend(_make_config())

    def test_dp_verify_buffers_are_lazy(self):
        assert (self.backend._predict_local_buf) is None
        assert (self.backend._accept_index_local_buf) is None
        assert (self.backend._accept_length_local_buf) is None

    def test_first_admission_flips_and_scatters(self):
        sp_a = _sp("a", temperature=0.7, top_k=50, top_p=0.9, seed=42)
        sp_b = _sp("b", temperature=1.2, top_k=20, top_p=0.8, seed=123)
        self.backend.prepare_step(
            admission_ids=[1, 2],
            request_pool_indices=[1, 3],
            sampling_params_list=[sp_a, sp_b],
        )
        assert (self.backend._last_admission_per_slot[1]) == 1
        assert (self.backend._last_admission_per_slot[3]) == 2
        _pytest_first_1 = self.backend._temperature_pool[1].item()
        _pytest_second_2 = 0.7
        _pytest_places_3 = 3
        assert (
            _pytest_first_1 == _pytest_second_2
            or round(abs(_pytest_first_1 - _pytest_second_2), _pytest_places_3) == 0
        )
        assert (self.backend._top_k_pool[1].item()) == (50)
        _pytest_first_4 = self.backend._top_p_pool[1].item()
        _pytest_second_5 = 0.9
        _pytest_places_6 = 3
        assert (
            _pytest_first_4 == _pytest_second_5
            or round(abs(_pytest_first_4 - _pytest_second_5), _pytest_places_6) == 0
        )
        assert (self.backend._seed_pool[1].item()) == (42)
        _pytest_first_7 = self.backend._temperature_pool[3].item()
        _pytest_second_8 = 1.2
        _pytest_places_9 = 3
        assert (
            _pytest_first_7 == _pytest_second_8
            or round(abs(_pytest_first_7 - _pytest_second_8), _pytest_places_9) == 0
        )
        assert (self.backend._top_k_pool[3].item()) == (20)
        # Unused slots keep their neutral init values.
        _pytest_first_10 = self.backend._temperature_pool[0].item()
        _pytest_second_11 = 1.0
        assert (
            _pytest_first_10 == _pytest_second_11
            or round(abs(_pytest_first_10 - _pytest_second_11), 7) == 0
        )
        _pytest_first_12 = self.backend._temperature_pool[5].item()
        _pytest_second_13 = 1.0
        assert (
            _pytest_first_12 == _pytest_second_13
            or round(abs(_pytest_first_12 - _pytest_second_13), 7) == 0
        )

    def test_steady_state_no_reflip(self):
        """Same rid on same slot across steps → _reset_slot must not fire
        a second time. Guard against an off-by-one in the comparison."""
        sp_a = _sp("a", temperature=0.7)
        self.backend.prepare_step(
            admission_ids=[1],
            request_pool_indices=[2],
            sampling_params_list=[sp_a],
        )
        # Mutate the pool scalar from outside to prove _reset_slot did NOT
        # re-fire. If prepare_step mistakenly re-scatters, our sentinel
        # will be overwritten.
        self.backend._temperature_pool[2] = 9.999
        self.backend.prepare_step(
            admission_ids=[1],
            request_pool_indices=[2],
            sampling_params_list=[sp_a],
        )
        _pytest_first_14 = self.backend._temperature_pool[2].item()
        _pytest_second_15 = 9.999
        _pytest_places_16 = 3
        assert (
            _pytest_first_14 == _pytest_second_15
            or round(abs(_pytest_first_14 - _pytest_second_15), _pytest_places_16) == 0
        )

    def test_slot_recycle_flips(self):
        """Slot reused by a different rid → _reset_slot fires, scalars
        overwritten, new generator seeded."""
        sp_a = _sp("a", temperature=0.7, seed=1)
        self.backend.prepare_step(
            admission_ids=[1],
            request_pool_indices=[2],
            sampling_params_list=[sp_a],
        )
        gen_a = self.backend._cpu_generator_per_slot[2]
        sp_b = _sp("b", temperature=0.3, seed=99)
        self.backend.prepare_step(
            admission_ids=[2],
            request_pool_indices=[2],
            sampling_params_list=[sp_b],
        )
        assert (self.backend._last_admission_per_slot[2]) == 2
        _pytest_first_17 = self.backend._temperature_pool[2].item()
        _pytest_second_18 = 0.3
        _pytest_places_19 = 3
        assert (
            _pytest_first_17 == _pytest_second_18
            or round(abs(_pytest_first_17 - _pytest_second_18), _pytest_places_19) == 0
        )
        assert (self.backend._seed_pool[2].item()) == (99)
        assert (self.backend._cpu_generator_per_slot[2]) is not (gen_a)


class TestTritonRouteSelection:
    def setup_method(self):
        self.backend = TritonSamplingBackend(_make_config())

    def test_no_filter_step_selects_triton_gumbel(self):
        self.backend.prepare_step(
            admission_ids=[1, 2],
            request_pool_indices=[1, 2],
            sampling_params_list=[_sp("a", top_k=-1, top_p=1.0), _sp("b", top_k=-1)],
        )
        assert (self.backend._sample_route) == (_SAMPLE_ROUTE_GUMBEL_NO_FILTER)

    def test_finite_top_k_step_selects_triton_gumbel(self):
        self.backend.prepare_step(
            admission_ids=[1],
            request_pool_indices=[1],
            sampling_params_list=[_sp("a", top_k=50, top_p=1.0)],
        )
        assert (self.backend._sample_route) == (_SAMPLE_ROUTE_GUMBEL_TOP_K)
        assert (self.backend._top_k_top_p_pad) == (64)

    def test_finite_top_k_top_p_step_selects_triton_gumbel(self):
        self.backend.prepare_step(
            admission_ids=[1],
            request_pool_indices=[1],
            sampling_params_list=[_sp("a", top_k=50, top_p=0.9)],
        )
        assert (self.backend._sample_route) == (_SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P)
        assert (self.backend._top_k_top_p_pad) == (64)

        self.backend.prepare_step(
            admission_ids=[2],
            request_pool_indices=[1],
            sampling_params_list=[_sp("b", top_k=127, top_p=0.9)],
        )
        assert (self.backend._top_k_top_p_pad) == (128)

    def test_top_p_only_step_selects_top_p_triton_gumbel(self):
        self.backend.prepare_step(
            admission_ids=[1],
            request_pool_indices=[1],
            sampling_params_list=[_sp("a", top_k=-1, top_p=0.9)],
        )
        assert (self.backend._sample_route) == (_SAMPLE_ROUTE_GUMBEL_TOP_P)

    def test_mixed_step_selects_generic_triton_gumbel(self):
        self.backend.prepare_step(
            admission_ids=[1, 2],
            request_pool_indices=[1, 2],
            sampling_params_list=[
                _sp("a", top_k=-1, top_p=1.0),
                _sp("b", top_k=50, top_p=1.0),
            ],
        )
        assert (self.backend._sample_route) == (_SAMPLE_ROUTE_GUMBEL_GENERIC)

    def test_multi_token_no_filter_step_selects_verify_fast_path(self):
        self.backend.prepare_step(
            admission_ids=[1],
            request_pool_indices=[1],
            sampling_params_list=[_sp("a", top_k=-1, top_p=1.0)],
            num_tokens_per_req=4,
        )
        assert (self.backend._sample_route) == (_SAMPLE_ROUTE_GUMBEL_NO_FILTER)

    def test_capture_keeps_generic_sampler_graph(self):
        self.backend._sample_route = _SAMPLE_ROUTE_GUMBEL_NO_FILTER
        self.backend.prepare_capture(bs=1)
        assert (self.backend._sample_route) == (_SAMPLE_ROUTE_GUMBEL_GENERIC)

    def test_cuda_graph_variants_cover_top_p_and_verify_no_filter(self):
        assert (self.backend.cuda_graph_capture_variants(num_tokens_per_req=1)) == (
            (
                CUDA_GRAPH_VARIANT_DEFAULT,
                CUDA_GRAPH_VARIANT_TRITON_NO_FILTER,
                CUDA_GRAPH_VARIANT_TRITON_TOP_P,
                CUDA_GRAPH_VARIANT_TRITON_TOP_K,
                CUDA_GRAPH_VARIANT_TRITON_TOP_K_TOP_P,
            )
        )
        assert (self.backend.cuda_graph_capture_variants(num_tokens_per_req=4)) == (
            (
                CUDA_GRAPH_VARIANT_DEFAULT,
                CUDA_GRAPH_VARIANT_TRITON_NO_FILTER,
                CUDA_GRAPH_VARIANT_TRITON_TOP_P,
                CUDA_GRAPH_VARIANT_TRITON_TOP_K,
                CUDA_GRAPH_VARIANT_TRITON_TOP_K_TOP_P,
                CUDA_GRAPH_VARIANT_TRITON_VERIFY_NO_FILTER,
            )
        )

        self.backend.prepare_step(
            admission_ids=[1],
            request_pool_indices=[1],
            sampling_params_list=[_sp("a", top_k=-1, top_p=1.0)],
            num_tokens_per_req=4,
        )
        assert (self.backend.cuda_graph_replay_variant(num_tokens_per_req=4)) == (
            CUDA_GRAPH_VARIANT_TRITON_VERIFY_NO_FILTER
        )

        self.backend.prepare_step(
            admission_ids=[1],
            request_pool_indices=[1],
            sampling_params_list=[_sp("a", top_k=-1, top_p=1.0)],
            num_tokens_per_req=1,
        )
        assert (self.backend.cuda_graph_replay_variant(num_tokens_per_req=1)) == (
            CUDA_GRAPH_VARIANT_TRITON_NO_FILTER
        )

        self.backend.prepare_step(
            admission_ids=[2],
            request_pool_indices=[1],
            sampling_params_list=[_sp("b", top_k=-1, top_p=0.9)],
            num_tokens_per_req=4,
        )
        assert (self.backend.cuda_graph_replay_variant(num_tokens_per_req=4)) == (
            CUDA_GRAPH_VARIANT_TRITON_TOP_P
        )

        self.backend.prepare_step(
            admission_ids=[3],
            request_pool_indices=[1],
            sampling_params_list=[_sp("c", top_k=50, top_p=1.0)],
            num_tokens_per_req=4,
        )
        assert (self.backend.cuda_graph_replay_variant(num_tokens_per_req=4)) == (
            CUDA_GRAPH_VARIANT_TRITON_TOP_K
        )

        self.backend.prepare_step(
            admission_ids=[4],
            request_pool_indices=[1],
            sampling_params_list=[_sp("d", top_k=50, top_p=0.9)],
            num_tokens_per_req=4,
        )
        assert (self.backend.cuda_graph_replay_variant(num_tokens_per_req=4)) == (
            CUDA_GRAPH_VARIANT_TRITON_TOP_K_TOP_P
        )

    @pytest.mark.parametrize(
        "bs,vocab,top_k,top_p",
        [
            (1, VOCAB, 50, 0.9),
            (1, VOCAB, -1, 0.9),
            (32, 32768, 127, 0.9),
            (32, 200064, 64, 1.0),
        ],
    )
    def test_filtered_verify_uses_proposal_mass_at_every_batch_size(
        self, bs, vocab, top_k, top_p
    ):
        from dataclasses import replace

        n = 4
        backend = TritonSamplingBackend(
            replace(
                _make_config(), max_bs=bs, max_req_pool_size=bs + 1, vocab_size=vocab
            )
        )
        slots = list(range(bs, 0, -1))
        backend.prepare_step(
            slots,
            slots,
            [_sp(str(i), seed=42 + i, top_k=top_k, top_p=top_p) for i in range(bs)],
            num_tokens_per_req=n,
        )
        indices = torch.tensor(slots, dtype=torch.int64, device="cuda")
        candidates = torch.zeros((bs, n), dtype=torch.int32, device="cuda")
        candidates[:, 1] = 1
        # First accept with certainty (p(1) > q(1)). Then p(0) = 0
        # and the only positive residual is at the request's own token.
        logits = torch.full((bs, n, vocab), -torch.inf, device="cuda")
        logits[:, 0, :2] = 0
        logits[:, 1:].scatter_(
            2, (indices + 2)[:, None, None].expand(-1, n - 1, 1), 0.0
        )
        q = torch.zeros(bs + 2, n, vocab, device="cuda")
        q[:, 0, 0], q[:, 0, 1] = 0.8, 0.2
        q[:, 1:-1, 0] = 1
        info = SamplingBatchInfo(
            req_pool_indices=indices,
            draft_probs=q,
            valid_cache_lengths=torch.zeros(bs + 2, dtype=torch.int32, device="cuda"),
            vocab_size=vocab,
            device="cuda",
        )
        tokens, lengths = backend.verify(
            LogitsProcessorOutput(next_token_logits=logits.flatten(0, 1)),
            info,
            candidates,
            tree=None,
        )
        assert lengths.tolist() == [2] * bs
        assert tokens[::n].tolist() == [1] * bs
        assert torch.equal(tokens[1::n], indices + 2)

    def test_prepare_capture_variant_sets_verify_fast_path(self):
        self.backend.prepare_capture_variant(
            bs=1,
            num_tokens_per_req=4,
            variant=CUDA_GRAPH_VARIANT_TRITON_TOP_K,
        )
        assert (self.backend._sample_route) == (_SAMPLE_ROUTE_GUMBEL_TOP_K)

        self.backend.prepare_capture_variant(
            bs=1,
            num_tokens_per_req=4,
            variant=CUDA_GRAPH_VARIANT_TRITON_TOP_K_TOP_P,
        )
        assert (self.backend._sample_route) == (_SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P)

        self.backend.prepare_capture_variant(
            bs=1,
            num_tokens_per_req=4,
            variant=CUDA_GRAPH_VARIANT_TRITON_TOP_P,
        )
        assert (self.backend._sample_route) == (_SAMPLE_ROUTE_GUMBEL_TOP_P)

        self.backend.prepare_capture_variant(
            bs=1,
            num_tokens_per_req=4,
            variant=CUDA_GRAPH_VARIANT_TRITON_VERIFY_NO_FILTER,
        )
        assert (self.backend._sample_route) == (_SAMPLE_ROUTE_GUMBEL_NO_FILTER)

        self.backend.prepare_capture_variant(
            bs=1,
            num_tokens_per_req=4,
            variant=CUDA_GRAPH_VARIANT_DEFAULT,
        )
        assert (self.backend._sample_route) == (_SAMPLE_ROUTE_GUMBEL_GENERIC)


class TestTritonLogprobOutputs:
    def _make_backend(self, backend_cls):
        config = dataclasses.replace(_make_config(), enable_output_logprobs=True)
        backend = backend_cls(config)
        backend.prepare_step(
            admission_ids=[1, 2],
            request_pool_indices=[1, 2],
            sampling_params_list=[
                _sp("a", top_k=-1, top_p=1.0),
                _sp("b", top_k=-1, top_p=1.0),
            ],
        )
        return backend

    def _make_sampling_info(self):
        return SamplingBatchInfo(
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int32, device="cuda"),
            valid_cache_lengths=torch.zeros(
                (POOL + 1,), dtype=torch.int32, device="cuda"
            ),
            vocab_size=VOCAB,
            device="cuda",
        )

    def _assert_logprob_outputs(self, logits, sampled, logits_output):
        ref = torch.log_softmax(logits.float(), dim=-1)
        ref_selected = ref.gather(-1, sampled.long().unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(
            logits_output.next_token_logprobs,
            ref_selected,
            rtol=1e-4,
            atol=1e-4,
        )

        assert (logits_output.next_token_top_logprobs_val) is None
        assert (logits_output.next_token_top_logprobs_idx) is None
        assert (logits_output.next_token_token_ids_logprobs_val) is None
        assert (logits_output.next_token_token_ids_logprobs_idx) is None

    def test_triton_sample_writes_compact_logprob_side_outputs(self):
        backend = self._make_backend(TritonSamplingBackend)
        generator = torch.Generator(device="cuda").manual_seed(7)
        logits = torch.randn(
            (2, VOCAB), dtype=torch.float32, device="cuda", generator=generator
        )
        logits_output = LogitsProcessorOutput(next_token_logits=logits.clone())

        sampled, _ = backend.sample(
            logits_output,
            self._make_sampling_info(),
        )

        self._assert_logprob_outputs(logits, sampled, logits_output)

    def test_triton_full_sample_writes_compact_logprob_side_outputs(self):
        backend = self._make_backend(TritonFullSamplingBackend)
        generator = torch.Generator(device="cuda").manual_seed(11)
        logits = torch.randn(
            (2, VOCAB), dtype=torch.float32, device="cuda", generator=generator
        )
        logits_output = LogitsProcessorOutput(next_token_logits=logits.clone())

        sampled, _ = backend.sample(
            logits_output,
            self._make_sampling_info(),
        )

        self._assert_logprob_outputs(logits, sampled, logits_output)


class TestCudaGraphSamplingVariants:
    def test_wrapper_dedupes_default_and_selects_replay_variant(self):
        class FakeSamplingBackend:
            variant = CUDA_GRAPH_VARIANT_TRITON_VERIFY_NO_FILTER

            def cuda_graph_capture_variants(self, num_tokens_per_req):
                self.capture_num_tokens_per_req = num_tokens_per_req
                return (
                    CUDA_GRAPH_VARIANT_DEFAULT,
                    CUDA_GRAPH_VARIANT_TRITON_VERIFY_NO_FILTER,
                )

            def cuda_graph_replay_variant(self, num_tokens_per_req):
                self.replay_num_tokens_per_req = num_tokens_per_req
                return self.variant

        backend = FakeSamplingBackend()
        wrapper = object.__new__(ForwardStepRunner)
        wrapper.dp_local_graph = False
        wrapper.drafter = None
        wrapper.attn_backend = object.__new__(AttentionBackend)
        wrapper._decode_query_tokens = None
        wrapper.sampling_backend = backend
        wrapper.max_tokens_per_req = 4
        wrapper.graphs = {
            (CUDA_GRAPH_VARIANT_DEFAULT, 8): object(),
            (CUDA_GRAPH_VARIANT_TRITON_VERIFY_NO_FILTER, 8): object(),
        }

        assert tuple(
            plan.graph_variant for plan in wrapper._cuda_graph_capture_plans(bs=1)
        ) == (
            CUDA_GRAPH_VARIANT_DEFAULT,
            CUDA_GRAPH_VARIANT_TRITON_VERIFY_NO_FILTER,
        )
        assert (backend.capture_num_tokens_per_req) == (4)
        assert (wrapper._cuda_graph_key(8)) == (
            (CUDA_GRAPH_VARIANT_TRITON_VERIFY_NO_FILTER, 8)
        )
        assert (backend.replay_num_tokens_per_req) == (4)

        backend.variant = "missing"
        with pytest.raises((RuntimeError), match=("was not captured")):
            wrapper._cuda_graph_key(8)


class TestFlashInferFullFlipExtended:
    """Full backend extends flip behavior with penalty scalars, count rows,
    and logit_bias scatter. Each of these must be cleared/scattered on
    flip or a new request inherits the previous occupant's state."""

    def setup_method(self):
        self.backend = FlashInferFullSamplingBackend(_make_config())

    def test_penalty_scalars_scattered(self):
        sp = _sp(
            "a",
            frequency_penalty=0.5,
            presence_penalty=0.25,
            repetition_penalty=1.2,
            min_p=0.1,
        )
        self.backend.prepare_step(
            admission_ids=[1],
            request_pool_indices=[3],
            sampling_params_list=[sp],
        )
        _pytest_first_20 = self.backend._freq_pen_pool[3].item()
        _pytest_second_21 = 0.5
        _pytest_places_22 = 2
        assert (
            _pytest_first_20 == _pytest_second_21
            or round(abs(_pytest_first_20 - _pytest_second_21), _pytest_places_22) == 0
        )
        _pytest_first_23 = self.backend._pres_pen_pool[3].item()
        _pytest_second_24 = 0.25
        _pytest_places_25 = 2
        assert (
            _pytest_first_23 == _pytest_second_24
            or round(abs(_pytest_first_23 - _pytest_second_24), _pytest_places_25) == 0
        )
        _pytest_first_26 = self.backend._rep_pen_pool[3].item()
        _pytest_second_27 = 1.2
        _pytest_places_28 = 2
        assert (
            _pytest_first_26 == _pytest_second_27
            or round(abs(_pytest_first_26 - _pytest_second_27), _pytest_places_28) == 0
        )
        _pytest_first_29 = self.backend._min_p_pool[3].item()
        _pytest_second_30 = 0.1
        _pytest_places_31 = 3
        assert (
            _pytest_first_29 == _pytest_second_30
            or round(abs(_pytest_first_29 - _pytest_second_30), _pytest_places_31) == 0
        )

    def test_counts_and_bias_cleared_on_flip(self):
        """Dirty slot 2 simulating a prior occupant's accumulated state,
        then flip. Both rows must be zeroed (bias also rescattered if the
        new sp carries logit_bias)."""
        self.backend._counts[2, 100] = 7
        self.backend._logit_bias[2, 100] = 5.0
        sp = _sp("new", temperature=1.0)
        self.backend.prepare_step(
            admission_ids=[3],
            request_pool_indices=[2],
            sampling_params_list=[sp],
        )
        assert (self.backend._counts[2, 100].item()) == (0)
        _pytest_first_32 = self.backend._logit_bias[2, 100].item()
        _pytest_second_33 = 0.0
        _pytest_places_34 = 3
        assert (
            _pytest_first_32 == _pytest_second_33
            or round(abs(_pytest_first_32 - _pytest_second_33), _pytest_places_34) == 0
        )

    def test_logit_bias_scattered(self):
        sp = _sp("a", temperature=1.0)
        sp.logit_bias = {"100": 2.0, "200": -1.5}
        self.backend.prepare_step(
            admission_ids=[1],
            request_pool_indices=[4],
            sampling_params_list=[sp],
        )
        _pytest_first_35 = self.backend._logit_bias[4, 100].item()
        _pytest_second_36 = 2.0
        _pytest_places_37 = 2
        assert (
            _pytest_first_35 == _pytest_second_36
            or round(abs(_pytest_first_35 - _pytest_second_36), _pytest_places_37) == 0
        )
        _pytest_first_38 = self.backend._logit_bias[4, 200].item()
        _pytest_second_39 = -1.5
        _pytest_places_40 = 2
        assert (
            _pytest_first_38 == _pytest_second_39
            or round(abs(_pytest_first_38 - _pytest_second_39), _pytest_places_40) == 0
        )
        # Other positions untouched.
        _pytest_first_41 = self.backend._logit_bias[4, 150].item()
        _pytest_second_42 = 0.0
        _pytest_places_43 = 3
        assert (
            _pytest_first_41 == _pytest_second_42
            or round(abs(_pytest_first_41 - _pytest_second_42), _pytest_places_43) == 0
        )

    def test_logit_bias_h2d_is_pinned_and_non_blocking(self):
        _assert_logit_bias_h2d_is_async(self.backend)

    def test_logit_bias_out_of_vocab_asserts(self):
        """OOV token ids would write past the bias row; must be caught."""
        sp = _sp("a")
        sp.logit_bias = {str(VOCAB + 5): 1.0}
        with pytest.raises((AssertionError)):
            self.backend.prepare_step(
                admission_ids=[1],
                request_pool_indices=[1],
                sampling_params_list=[sp],
            )


class TestTritonFullIndependentState:
    """TritonFull owns full-sampling state without FlashInfer inheritance."""

    def setup_method(self):
        self.backend = TritonFullSamplingBackend(_make_config())

    def test_penalty_scalars_scattered(self):
        sp = _sp(
            "a",
            frequency_penalty=0.5,
            presence_penalty=0.25,
            repetition_penalty=1.2,
            min_p=0.1,
        )
        self.backend.prepare_step(
            admission_ids=[1],
            request_pool_indices=[3],
            sampling_params_list=[sp],
        )
        _pytest_first_44 = self.backend._freq_pen_pool[3].item()
        _pytest_second_45 = 0.5
        _pytest_places_46 = 2
        assert (
            _pytest_first_44 == _pytest_second_45
            or round(abs(_pytest_first_44 - _pytest_second_45), _pytest_places_46) == 0
        )
        _pytest_first_47 = self.backend._pres_pen_pool[3].item()
        _pytest_second_48 = 0.25
        _pytest_places_49 = 2
        assert (
            _pytest_first_47 == _pytest_second_48
            or round(abs(_pytest_first_47 - _pytest_second_48), _pytest_places_49) == 0
        )
        _pytest_first_50 = self.backend._rep_pen_pool[3].item()
        _pytest_second_51 = 1.2
        _pytest_places_52 = 2
        assert (
            _pytest_first_50 == _pytest_second_51
            or round(abs(_pytest_first_50 - _pytest_second_51), _pytest_places_52) == 0
        )
        _pytest_first_53 = self.backend._min_p_pool[3].item()
        _pytest_second_54 = 0.1
        _pytest_places_55 = 3
        assert (
            _pytest_first_53 == _pytest_second_54
            or round(abs(_pytest_first_53 - _pytest_second_54), _pytest_places_55) == 0
        )

    def test_counts_and_bias_cleared_on_flip(self):
        self.backend._counts[2, 100] = 7
        self.backend._logit_bias[2, 100] = 5.0
        self.backend.prepare_step(
            admission_ids=[3],
            request_pool_indices=[2],
            sampling_params_list=[_sp("new")],
        )
        assert (self.backend._counts[2, 100].item()) == (0)
        _pytest_first_56 = self.backend._logit_bias[2, 100].item()
        _pytest_second_57 = 0.0
        _pytest_places_58 = 3
        assert (
            _pytest_first_56 == _pytest_second_57
            or round(abs(_pytest_first_56 - _pytest_second_57), _pytest_places_58) == 0
        )

    def test_logit_bias_scattered(self):
        sp = _sp("a")
        sp.logit_bias = {"100": 2.0, "200": -1.5}
        self.backend.prepare_step(
            admission_ids=[1],
            request_pool_indices=[4],
            sampling_params_list=[sp],
        )
        _pytest_first_59 = self.backend._logit_bias[4, 100].item()
        _pytest_second_60 = 2.0
        _pytest_places_61 = 2
        assert (
            _pytest_first_59 == _pytest_second_60
            or round(abs(_pytest_first_59 - _pytest_second_60), _pytest_places_61) == 0
        )
        _pytest_first_62 = self.backend._logit_bias[4, 200].item()
        _pytest_second_63 = -1.5
        _pytest_places_64 = 2
        assert (
            _pytest_first_62 == _pytest_second_63
            or round(abs(_pytest_first_62 - _pytest_second_63), _pytest_places_64) == 0
        )
        _pytest_first_65 = self.backend._logit_bias[4, 150].item()
        _pytest_second_66 = 0.0
        _pytest_places_67 = 3
        assert (
            _pytest_first_65 == _pytest_second_66
            or round(abs(_pytest_first_65 - _pytest_second_66), _pytest_places_67) == 0
        )

    def test_logit_bias_h2d_is_pinned_and_non_blocking(self):
        _assert_logit_bias_h2d_is_async(self.backend)

    def test_reset_capture_state_clears_capture_counts(self):
        self.backend._counts[0, 10] = 3
        self.backend.reset_capture_state()
        assert (self.backend._counts[0, 10].item()) == (0)

    def test_min_p_cuda_graph_routes_have_dedicated_variants(self):
        variants = self.backend.cuda_graph_capture_variants(num_tokens_per_req=4)
        assert (CUDA_GRAPH_VARIANT_TRITON_FULL_MIN_P) in (variants)
        assert (CUDA_GRAPH_VARIANT_TRITON_FULL_TOP_K_TOP_P_MIN_P) in (variants)

        self.backend.prepare_step(
            admission_ids=[1],
            request_pool_indices=[1],
            sampling_params_list=[_sp("a", top_k=-1, top_p=1.0, min_p=0.2)],
            num_tokens_per_req=4,
        )
        assert (self.backend.cuda_graph_replay_variant(num_tokens_per_req=4)) == (
            CUDA_GRAPH_VARIANT_TRITON_FULL_MIN_P
        )

        self.backend.prepare_step(
            admission_ids=[2],
            request_pool_indices=[1],
            sampling_params_list=[_sp("b", top_k=64, top_p=0.9, min_p=0.05)],
            num_tokens_per_req=4,
        )
        assert (self.backend.cuda_graph_replay_variant(num_tokens_per_req=4)) == (
            CUDA_GRAPH_VARIANT_TRITON_FULL_TOP_K_TOP_P_MIN_P
        )

    def test_logit_bias_out_of_vocab_asserts(self):
        sp = _sp("a")
        sp.logit_bias = {str(VOCAB + 5): 1.0}
        with pytest.raises((AssertionError)):
            self.backend.prepare_step(
                admission_ids=[1],
                request_pool_indices=[1],
                sampling_params_list=[sp],
            )


@pytest.mark.parametrize(
    "backend_cls", [FlashInferFullSamplingBackend, TritonFullSamplingBackend]
)
class TestRepetitionPenaltyCoversPrompt:
    """repetition_penalty covers a request's recorded prompt tokens (as in
    HF and vLLM); frequency and presence penalties stay output-only."""

    def _argmax_after_penalties(self, backend, slots):
        # Token 5 leads token 9 unless a penalty of 1.5 scales it down.
        logits = torch.zeros((len(slots), VOCAB), device="cuda")
        logits[:, 5], logits[:, 9] = 2.0, 1.8
        info = SamplingBatchInfo(
            req_pool_indices=torch.tensor(slots, dtype=torch.int32, device="cuda"),
            valid_cache_lengths=torch.zeros(
                (POOL + 1,), dtype=torch.int32, device="cuda"
            ),
            vocab_size=VOCAB,
            device="cuda",
        )
        sampled, _ = backend.sample(
            LogitsProcessorOutput(next_token_logits=logits), info
        )
        return sampled.tolist()

    def test_only_repetition_penalty_reads_the_prompt(self, backend_cls):
        backend = backend_cls(_make_config())
        assert backend.needs_prompt_tokens
        backend.prepare_step(
            admission_ids=[1, 2, 3],
            request_pool_indices=[1, 2, 3],
            sampling_params_list=[
                _sp("rep", top_k=1, repetition_penalty=1.5),
                _sp("pres", top_k=1, presence_penalty=1.0, frequency_penalty=1.0),
                _sp("unrecorded", top_k=1, repetition_penalty=1.5),
            ],
        )
        backend.record_prompt_tokens([1, 2], [[5, 7, 5], [5]])
        assert self._argmax_after_penalties(backend, [1, 2, 3]) == [9, 5, 5]

        # A new occupant of slot 1 starts without the old prompt.
        backend.prepare_step(
            admission_ids=[4],
            request_pool_indices=[1],
            sampling_params_list=[_sp("next", top_k=1, repetition_penalty=1.5)],
        )
        assert self._argmax_after_penalties(backend, [1]) == [5]

    def test_executor_records_penalized_prompts(self, backend_cls):
        from tokenspeed.runtime.execution.model_executor import ModelExecutor
        from tokenspeed.runtime.execution.types import RequestHistorySeeds

        backend = backend_cls(_make_config())
        sps = [
            _sp("chunk", repetition_penalty=1.5),
            _sp("plain"),
            _sp("cached", repetition_penalty=1.5),
        ]
        backend.prepare_step(
            admission_ids=[1, 2, 3],
            request_pool_indices=[1, 2, 3],
            sampling_params_list=sps,
        )
        executor = ModelExecutor.__new__(ModelExecutor)
        executor.sampling_backend = backend
        # The scheduler's forward op is a C++ object; these are the fields read.
        forward_op = SimpleNamespace(
            request_pool_indices=[1, 2, 3],
            input_lengths=[2, 1, 1],
            input_ids=np.array([5, 6, 7, 8], dtype=np.int32),
        )
        seeds = RequestHistorySeeds(slots=(3,), prefix_lengths=(2,), tokens=((10, 11),))
        executor._record_prompt_tokens(forward_op, sps, seeds, num_extends=3)

        def prompt(slot):
            bits = backend._prompt_mask[slot].cpu().view(torch.uint8)
            ids = torch.arange(bits.numel() * 8)
            return ids[(bits.repeat_interleave(8) >> (ids % 8)) & 1 == 1].tolist()

        assert [prompt(1), prompt(2), prompt(3)] == [[5, 6], [], [8, 10, 11]]

    def test_logprobs_read_pre_penalty_logits(self, backend_cls):
        # With output logprobs on, the sampled token's logprob and the top
        # logprobs (read from next_token_logits after sampling; fp32 logits
        # are not copied by .float()) both see the logits before penalties.
        backend = backend_cls(
            dataclasses.replace(_make_config(), enable_output_logprobs=True)
        )
        backend.prepare_step(
            admission_ids=[1],
            request_pool_indices=[1],
            sampling_params_list=[_sp("rep", top_k=1, repetition_penalty=1.5)],
        )
        backend.record_prompt_tokens([1], [[5]])
        logits = torch.zeros((1, VOCAB), device="cuda")
        logits[:, 5], logits[:, 9] = 2.0, 1.8
        before = logits.clone()
        info = SamplingBatchInfo(
            req_pool_indices=torch.tensor([1], dtype=torch.int32, device="cuda"),
            valid_cache_lengths=torch.zeros(
                (POOL + 1,), dtype=torch.int32, device="cuda"
            ),
            vocab_size=VOCAB,
            device="cuda",
        )
        output = LogitsProcessorOutput(next_token_logits=logits)
        sampled, _ = backend.sample(output, info)
        assert sampled.tolist() == [9]
        torch.testing.assert_close(logits, before, rtol=0, atol=0)
        torch.testing.assert_close(
            output.next_token_logprobs,
            torch.log_softmax(before, dim=-1)[:, 9],
            rtol=0,
            atol=1e-6,
        )

    def test_warmup_compiles_the_mask_writer_without_writing(self, backend_cls):
        from unittest import mock

        from tokenspeed_kernel.ops.sampling.triton import penalties

        backend = backend_cls(_make_config())
        kernel = penalties._set_prompt_mask_bits_kernel
        kernel.device_caches.clear()
        backend.warmup_prompt_mask()
        assert torch.count_nonzero(backend._prompt_mask).item() == 0
        backend.prepare_step(
            admission_ids=[1],
            request_pool_indices=[1],
            sampling_params_list=[_sp("rep", repetition_penalty=1.5)],
        )
        with mock.patch.object(
            kernel, "_do_compile", wraps=kernel._do_compile
        ) as compiles:
            backend.record_prompt_tokens([1], [[5, 7, 5]])
        assert compiles.call_count == 0
        assert backend._prompt_mask[1, 0].item() == (1 << 5) | (1 << 7)


class TestPrepareStepGuardRails:
    """Cheap boundary asserts in base.prepare_step. Cost is negligible and
    these are exactly the kinds of mismatches that produce silent state
    corruption if they slip through."""

    def setup_method(self):
        self.backend = FlashInferSamplingBackend(_make_config())

    def test_pool_idx_out_of_range_asserts(self):
        pool_rows = POOL + 1
        with pytest.raises((AssertionError)):
            self.backend.prepare_step(
                admission_ids=[1],
                request_pool_indices=[pool_rows],  # one past the end
                sampling_params_list=[_sp("a")],
            )
        with pytest.raises((AssertionError)):
            self.backend.prepare_step(
                admission_ids=[1],
                request_pool_indices=[-1],
                sampling_params_list=[_sp("a")],
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))

# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified for TokenSpeed Kimi prefill. See the adjacent NOTICE.

"""Prepare allocation-free CuTe DSL prefill stages.

Stratified sampling proposes thresholds; exact recovery handles failed rows."""

import functools

import torch
from cutlass import testing
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.kernels.selective_topk.api import (
    DTYPES,
)
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.kernels.selective_topk.mqa_logits_util import (
    KernelLaunch,
)
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.kernels.selective_topk.prefill.candidate_publication import (
    candidate_records_per_row,
)
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.kernels.selective_topk.prefill.crossing_precounted import (
    compile_selector as compile_precounted_selector,
)
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.kernels.selective_topk.prefill.crossing_precounted_mxfp4 import (
    compile_selector as compile_mxfp4_selector,
)
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.kernels.selective_topk.prefill.queue_recovery_compile import (
    _compile_gemm,
)
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.kernels.selective_topk.prefill.safe_filter_compile import (
    compile_filter,
)
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.kernels.selective_topk.prefill.upper_compile import (
    compile_sampler,
    sampler_config,
)


def _row_sampling_policy(window_rows, query_rows, encoding):
    fp8 = encoding == "fp8"
    large_fp8_tile = fp8 and query_rows >= 8192
    return dict(
        count_override=0,
        rank_sigma=5.0 if large_fp8_tile and 8192 < window_rows <= 16384 else 0.0,
        fixed_samples=0,
        short_domain=window_rows <= 131072,
        glm_short_quantile=not fp8 and window_rows <= 16384,
        glm_short_margin=False,
        pro_common_domain=False,
    )


class ThrowawayTopK:
    """Bind the Kimi sampler, filter, selector and recovery stages.

    The caller supplies contiguous inputs with 0 <= starts <= ends <= N.
    K1 resets the row counts before K2 reuses its scratch for candidate banks.
    K3 selects the winners and queues incomplete rows for exact K4 recovery.
    """

    def __init__(
        self,
        q,
        k,
        weights,
        starts,
        ends,
        *,
        k_scale,
        q_scale,
        top_k,
        logits_dtype,
        _filter_config,
        pdl,
        math_mode,
        out,
        compression_ratio,
        backend,
        capacity=None,
        max_partitions=None,
    ):
        self.pdl = bool(pdl)
        self._capacity_staged = False
        if backend not in ("cutedsl", "primsts"):
            raise ValueError("unsupported prefill backend")
        if top_k != 2048:
            raise ValueError("Kimi prefill requires top_k=2048")
        if q.dtype == torch.float8_e4m3fn:
            if (
                q_scale is not None
                or logits_dtype != torch.float32
                or math_mode != "relu_strict"
            ):
                raise ValueError(
                    "Kimi FP8 prefill requires FP32 logits and strict ReLU"
                )
            self.qkv_dtype = "fp8"
        else:
            if (
                q_scale is None
                or logits_dtype != torch.bfloat16
                or math_mode != "native_bf16"
            ):
                raise ValueError(
                    "Kimi MXFP4 prefill requires query scales and native BF16 logits"
                )
            self.qkv_dtype = "mxfp4"
        width = 64 if self.qkv_dtype == "mxfp4" else 128
        if q.dtype not in (torch.float8_e4m3fn, torch.uint8, torch.int8):
            raise ValueError("Q must contain FP8 or packed MXFP4")
        if q.ndim != 3 or q.shape[2] != width or k.ndim != 2 or k.shape[1] != width:
            raise ValueError("requires D128 inputs")
        if (self.qkv_dtype == "fp8" and k.dtype != q.dtype) or (
            self.qkv_dtype == "mxfp4" and k.dtype not in (torch.uint8, torch.int8)
        ):
            raise ValueError("Q and K encodings must match")
        m, n = q.shape[0], k.shape[0]
        heads = q.shape[1]
        if heads != 32:
            raise ValueError("Kimi prefill requires 32 query heads")
        native_bf16 = math_mode == "native_bf16"
        from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk import MAX_KEY_ROWS

        max_keys = MAX_KEY_ROWS
        if m == 0 or not 0 < n <= max_keys:
            raise ValueError(f"requires nonempty Q and 1..{max_keys} keys")
        if weights.shape != q.shape[:2] or weights.dtype not in (
            torch.float32,
            torch.bfloat16,
        ):
            raise ValueError("weights must be FP32 or BF16 [M,H]")
        if backend == "primsts" and weights.dtype != logits_dtype:
            raise ValueError("PrimsTS prefill requires weights in the logits dtype")
        self.resolved_backend = backend
        self.prims_mxfp4 = backend == "primsts" and self.qkv_dtype == "mxfp4"
        use_banked = self._prims_banked_candidates = (
            backend == "primsts" and not self.prims_mxfp4
        )
        # A full causal MXFP4 tile still benefits from sampling its longer rows.
        exhaustive = backend == "cutedsl" and (
            n <= 2 * top_k
            or (not native_bf16 and n <= 8 * top_k and n * compression_ratio <= m)
        )
        if any(t.shape != (m,) or t.dtype != torch.int32 for t in (starts, ends)):
            raise ValueError("bounds must be INT32 [M]")
        if self.qkv_dtype == "fp8" and k_scale is None:
            k_scale = torch.ones(n, dtype=torch.float32, device=q.device)
        if k_scale is None or (self.qkv_dtype == "mxfp4" and q_scale is None):
            raise ValueError("missing quantization scales")
        if self.qkv_dtype == "fp8" and (
            k_scale.shape != (k.shape[0],) or k_scale.dtype != torch.float32
        ):
            raise ValueError("FP8 key scales must be FP32 [N]")
        tensors = [q, k, weights, starts, ends, k_scale] + (
            [] if q_scale is None else [q_scale]
        )
        if any(
            not t.is_cuda or t.device != q.device or not t.is_contiguous()
            for t in tensors
        ):
            raise ValueError("inputs must be contiguous CUDA tensors on one device")
        if out is not None and (
            out.shape != (m, top_k)
            or out.dtype != torch.int32
            or out.device != q.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                "out must be contiguous INT32 [M,top_k] on the input device"
            )
        self.output = (
            torch.empty((m, top_k), device=q.device, dtype=torch.int32)
            if out is None
            else out
        )
        # Zero: a step that supplies fewer rows than m launches K1-K3 for those rows only, and the rest must read as empty.
        self.counts = torch.zeros((m,), device=q.device, dtype=torch.int32)
        policy = _filter_config
        unsupported = policy.keys() - {
            "candidate_max_factor",
            "candidate_workspace",
            "kv_pairing",
            "shared_kv_queries",
            "prepare_kv_scales",
            "samples",
            "sigma",
        }
        if unsupported:
            raise ValueError(f"Unsupported Kimi filter options: {sorted(unsupported)}")
        if self.prims_mxfp4:
            # Sharing one K tile between eight rows reduces traffic, but small
            # query counts need more CTAs. Keep this decision outside the JIT.
            shared = m >= 1024 and n % 128 == 0
            policy = dict(
                policy,
                kv_pairing=shared,
                shared_kv_queries=shared,
                prepare_kv_scales=True,
                ts_stages=4 if shared else 5,
                ts_regs=104 if shared else 112,
                ts_q=1,
            )
        window_rows = n
        self.bank_local_candidates = False
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        sm100 = torch.cuda.get_device_capability(q.device) == (10, 0)
        prepare_kv_sf = policy.get(
            "prepare_kv_scales",
            self.qkv_dtype == "mxfp4" and 32 * top_k <= n <= 128 * top_k,
        )
        self.top_k = top_k
        self.capacity = capacity or 24 * top_k
        self.packed, self.sample_size, self.recovery_qtile = (False, 512, 128 // heads)
        qtile = self.recovery_qtile
        rows, cols = ((m + qtile - 1) // qtile * qtile, (n + 255) // 256 * 256)

        def empty(shape, dtype):
            return torch.empty(shape, device=q.device, dtype=dtype)

        weight_offset = (m + 31) // 32 * 32
        filter_rows = (m + 7) // 8 * 8 if self.qkv_dtype == "fp8" else m
        metadata_words = (
            weight_offset + (rows if self.qkv_dtype == "mxfp4" else filter_rows) * heads
        )
        weights_end = metadata_words
        if prepare_kv_sf:
            metadata_words += cols
        self._threshold_storage = empty((metadata_words,), torch.float32)
        self.thresholds = self._threshold_storage[:m]
        prepared_weights = self._threshold_storage[weight_offset:weights_end]
        if self.qkv_dtype == "mxfp4" or filter_rows > m:
            prepared_weights.zero_()
        # K2 candidates die after K3. K4 reuses the same per-row arena,
        # with dense scores and recovery candidates disjoint during recovery.
        score_bytes = torch.empty((), dtype=logits_dtype).element_size()
        candidate_budget = 3 * cols // 16
        candidate_cols = candidate_records_per_row(
            cols, heads, top_k, candidate_budget, policy.get("candidate_max_factor")
        )
        if n <= 8 * top_k:
            candidate_cols = max(candidate_cols, min(cols, 3 * top_k))
        # Limit the FP8 candidate arena for long K2048 rows. K4 recovers rows that overflow.
        if self.qkv_dtype == "fp8" and n > 64 * top_k:
            candidate_cols = min(candidate_cols, 10 * top_k)
        # A short physical domain fits in the candidate arena in full. Avoid
        # overflowing conservative thresholds when K is a large fraction of N.
        if n <= 4 * top_k or exhaustive:
            candidate_cols = cols
        recovery_words = 32 * top_k + 8
        words_per_recovery_row = cols * score_bytes // 8 + recovery_words
        sampling = _row_sampling_policy(window_rows, m, self.qkv_dtype)
        if self.qkv_dtype == "mxfp4" and logits_dtype == torch.bfloat16:
            sampling.update(
                count_override=policy.get("samples", 2048),
                rank_sigma=policy.get("sigma", 5.0),
            )
        fixed_count = sampling["count_override"] or sampling["fixed_samples"]
        sample_domain = n if sampling["pro_common_domain"] else window_rows
        sample_target = max(256, min(2048, (sample_domain * 4 + top_k - 1) // top_k))
        sample_extent = max(fixed_count, (1 << (sample_target - 1).bit_length()) * 2)
        # Public indices remain int32. Only compact K2/K3 payloads use index16.
        self.packed = logits_dtype in (torch.float16, torch.bfloat16) and cols <= 65536
        candidate_words = rows * (candidate_cols + 8) // (2 if self.packed else 1)
        arena_words = max(
            candidate_words,
            qtile * words_per_recovery_row,
            rows * (sample_extent + 32) * score_bytes // 8,
        )
        factory = policy.get("candidate_workspace")
        self._candidate_arena = (
            factory(arena_words, q.device)
            if factory is not None
            else empty((arena_words,), torch.int64)
        )
        self.candidates = (
            self._candidate_arena[:candidate_words]
            .view(torch.int32 if self.packed else torch.int64)
            .view(rows, candidate_cols + 8)
        )
        self.recovery_rows = min(
            rows, arena_words // words_per_recovery_row // qtile * qtile
        )
        dense_words = self.recovery_rows * cols * score_bytes // 8
        dense = (
            self._candidate_arena[:dense_words]
            .view(logits_dtype)
            .view(self.recovery_rows, cols)
        )
        self.recovery_candidates = self._candidate_arena[
            dense_words : dense_words + self.recovery_rows * recovery_words
        ].view(self.recovery_rows, recovery_words)
        sample_logits = self._candidate_arena.view(logits_dtype)[
            : rows * (sample_extent + 32)
        ].view(rows, sample_extent + 32)
        self.upper_samples = empty((rows, 288), logits_dtype)
        self.workspace = {
            "arena": self._candidate_arena,
            "samples": self.upper_samples,
            "threshold_storage": self._threshold_storage,
        }
        self.recovery_counters = torch.zeros(
            (rows // qtile,), device=q.device, dtype=torch.int32
        )
        self.recovery_queue = torch.zeros(
            (rows // qtile + 2,), device=q.device, dtype=torch.int32
        )
        kb, qb = (k.view(torch.uint8), q.view(torch.uint8))
        prepare_filter_weights = (
            sm100
            and self.qkv_dtype == "fp8"
            and (math_mode == "relu_strict")
            and (weights.dtype == torch.bfloat16)
        )
        if self.qkv_dtype == "fp8":
            gemm_inputs = (kb, k_scale, qb.reshape(-1, 128), weights.reshape(-1))
            filter_q = gemm_inputs[2]
            if filter_rows > m:
                filter_q = torch.cat(
                    (
                        filter_q,
                        torch.zeros(
                            ((filter_rows - m) * heads, 128),
                            dtype=filter_q.dtype,
                            device=q.device,
                        ),
                    )
                )
            filter_inputs = (
                kb,
                k_scale,
                filter_q,
                (prepared_weights if prepare_filter_weights else weights.reshape(-1)),
            )
            # K1 publishes retained samples directly through the unused candidate argument.
            sample_candidates = self.upper_samples
        else:
            sfk = k_scale.view(torch.uint8).reshape(n, 4)
            if n != cols:
                kb = torch.cat(
                    (
                        kb,
                        torch.zeros(
                            (cols - n, width), dtype=torch.uint8, device=q.device
                        ),
                    )
                )
                sfk = torch.cat(
                    (
                        sfk,
                        torch.zeros((cols - n, 4), dtype=torch.uint8, device=q.device),
                    )
                )
            sfq, wp = (q_scale.view(torch.int32).reshape(m, heads), weights)
            if m != rows:
                qb = torch.cat(
                    (
                        qb,
                        torch.zeros(
                            (rows - m, heads, width), dtype=qb.dtype, device=qb.device
                        ),
                    )
                )
                sfq = torch.cat(
                    (
                        sfq,
                        torch.zeros(
                            (rows - m, heads), dtype=sfq.dtype, device=sfq.device
                        ),
                    )
                )
                wp = torch.cat(
                    (
                        wp,
                        torch.zeros(
                            (rows - m, heads), dtype=wp.dtype, device=wp.device
                        ),
                    )
                )
            gemm_inputs = (
                kb,
                sfk.view(torch.int32).reshape(-1),
                qb.reshape(-1, 128, width).permute(1, 2, 0),
                sfq.reshape(-1, 128).t(),
                wp.reshape(-1, 128).t(),
            )
            filter_inputs, sample_candidates = (gemm_inputs, self.upper_samples)
            if prepare_kv_sf:
                prepared_sf = self._threshold_storage[
                    weights_end : weights_end + cols
                ].view(torch.int32)
                filter_inputs = (filter_inputs[0], prepared_sf, *filter_inputs[2:])
        dtype = DTYPES[logits_dtype]
        tail = (starts, ends, self._threshold_storage, self.counts)
        scoring_tail = tail
        sample_inputs = gemm_inputs
        if self.qkv_dtype == "mxfp4":
            sample_n = 256
            sample_qtile = sample_n // heads
            extra = max(0, (m + sample_qtile - 1) // sample_qtile * sample_qtile - rows)
            sq, ssf, sw = (qb, sfq, wp)
            if extra:
                sq = torch.cat(
                    (
                        qb,
                        torch.zeros(
                            (extra, *qb.shape[1:]), dtype=qb.dtype, device=qb.device
                        ),
                    )
                )
                ssf = torch.cat(
                    (
                        sfq,
                        torch.zeros((extra, heads), dtype=sfq.dtype, device=sfq.device),
                    )
                )
                sw = torch.cat(
                    (wp, torch.zeros((extra, heads), dtype=wp.dtype, device=wp.device))
                )
            sample_inputs = (
                *gemm_inputs[:2],
                sq.reshape(-1, sample_n, width).permute(1, 2, 0),
                ssf.reshape(-1, sample_n).t(),
                sw.reshape(-1, sample_n).t(),
            )
        sample_args = (
            *sample_inputs,
            sample_logits,
            *scoring_tail,
            sample_candidates,
            self.output,
            self.recovery_queue,
            m,
            kb.shape[0],
        )
        filter_args = (
            *filter_inputs,
            dense,
            *scoring_tail,
            self.candidates,
            self.output,
            m,
            kb.shape[0],
        )
        select_args = (
            self.candidates,
            self.counts,
            starts,
            ends,
            self.output,
            self.thresholds,
            self.upper_samples,
            self.recovery_queue,
        )
        recovery_args = (
            *gemm_inputs,
            dense,
            *tail,
            self.recovery_candidates,
            self.output,
            self.recovery_counters,
            self.recovery_queue,
            self.upper_samples,
            m,
            kb.shape[0],
        )

        def signature(args, dynamic):
            result = []
            for i, t in enumerate(args[:-2]):
                shape = (-1, *t.shape[1:])
                if self.qkv_dtype == "mxfp4" and i in (2, 3, 4):
                    shape = (*t.shape[:-1], -1)
                if i in dynamic:
                    shape = (-1, -1)
                result.append((t.dtype, shape))
            return tuple(result)

        glm_dual_kv = policy.get("kv_pairing", False)
        glm_kv_parts = 2 if self.qkv_dtype == "fp8" and n >= 32 * top_k else 1
        if max_partitions is not None and (not use_banked):
            raise ValueError("max_partitions requires backend='primsts'")
        if use_banked:
            from dataclasses import replace

            from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_tactics import (
                validate_max_partitions,
            )

            self.max_partitions = validate_max_partitions(max_partitions)
            from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts import (
                attn_score_prefill_binding as prefill_binding,
            )
            from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_config import (
                TacticRejected,
                attn_score_arch,
            )
            from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_shortlists import (
                candidate_shortlist_key,
            )
            from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_tactics import (
                AttnScoreTactic,
                active_tactic,
            )

            explicit_candidate_tactic = active_tactic()
            candidate_arch = attn_score_arch(torch.cuda.get_device_capability(q.device))
            self._candidate_key = candidate_shortlist_key(
                num_heads=heads,
                head_dim=128,
                math_mode=math_mode,
                arch=candidate_arch.name,
                top_k=top_k,
            )
            default_split = prefill_binding.default_split(
                heads, m, sms, math_mode, candidate_arch.name
            )
            self.max_partitions = self.max_partitions or 4 * default_split
            offline_plan = None
            if explicit_candidate_tactic is None:
                offline_plan = prefill_binding.default_plan(
                    default_split, self.max_partitions
                )
                candidate_tactic = replace(
                    offline_plan.tactic,
                    epi_wg_kv=(
                        offline_plan.epi_wg_kv if offline_plan.epi_wg_kv > 1 else None
                    ),
                )
            else:
                candidate_tactic = explicit_candidate_tactic
            pooled_override = (
                candidate_tactic if candidate_tactic.store_warpgroup is True else None
            )
            if pooled_override is not None:
                candidate_tactic = AttnScoreTactic()
            candidate_tile = prefill_binding.candidate_tile(
                heads,
                m,
                sms,
                math_mode=math_mode,
                arch=candidate_arch.name,
                tactic=candidate_tactic,
            )
            glm_kv_parts = prefill_binding.kv_parts(m, candidate_tile, sms)
            glm_kv_parts = min(glm_kv_parts, self.max_partitions // 4)
            if offline_plan is not None:
                glm_kv_parts = offline_plan.split_kv
            elif candidate_tactic.sched_mode == "clc":
                if max_partitions is None:
                    self.max_partitions = max(self.max_partitions, 8)
                glm_kv_parts = 2
            candidate_split_kv = glm_kv_parts
            if candidate_tactic.epi_wg_kv not in (None, 1):
                # Independent direct streams each own four selector banks.
                if (
                    candidate_tactic.epi_wg_kv != 2
                    or candidate_tactic.store_warpgroup is not False
                ):
                    raise TacticRejected(
                        "prefill KV stream tactics require two direct streams"
                    )
                candidate_split_kv = 1
                glm_kv_parts = candidate_tactic.epi_wg_kv
                if max_partitions is None and explicit_candidate_tactic is not None:
                    self.max_partitions = max(self.max_partitions, 4 * glm_kv_parts)
            if glm_kv_parts * 4 > self.max_partitions:
                raise TacticRejected("forced tactic exceeds max_partitions")
            self.candidate_split_kv = candidate_split_kv
        self.glm_kv_parts = glm_kv_parts
        self.sampler_tactic = None
        prepared_sampler = None
        # Transpose the entire K scale array with a grid independent of live Q.
        separate_scales = prepare_kv_sf and self.qkv_dtype == "mxfp4"
        compact_mxfp4 = (
            separate_scales
            and native_bf16
            and self.packed
            and (m >= 1024)
            and (2 * top_k < n <= 65536)
            and (n % 256 == 0)
            and (m <= n)
            and (not exhaustive)
        )
        wide_mxfp4 = (
            separate_scales
            and native_bf16
            and (not self.packed)
            and (m >= 1024)
            and n > 65536
            and (not exhaustive)
        )
        self._sampler_args = sample_args
        self._sampler_kind = "prefill_fp8"
        self._sampler_build = functools.partial(
            compile_sampler,
            self.qkv_dtype,
            top_k,
            self.capacity,
            dtype,
            sms,
            6,
            signature(sample_args, ()),
            False,
            2,
            **sampling,
            glm_prepare_sf=prepare_kv_sf and (not separate_scales),
            heads=heads,
            qsa_weights=0,
            qsa_unit_scale=False,
            dsv4=False,
            pdl=self.pdl,
            exhaustive=exhaustive,
            prepare_filter_weights=prepare_filter_weights,
            native_bf16=native_bf16,
            native_fp16=False,
            cache_native_weights=False,
            separate_span_loops=compact_mxfp4 or wide_mxfp4,
            pair_native_queries=False,
            async_gather=wide_mxfp4,
            inline_extrema=wide_mxfp4,
            sampler_tactic=(),
        )
        if use_banked and self.qkv_dtype == "fp8" and (logits_dtype == torch.float32):
            from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.sample.attn_score_sample_kernel import (
                prepare_prefill_sampler,
            )

            prepared_sampler = prepare_prefill_sampler(
                sample_args, *self._sampler_build.args, **self._sampler_build.keywords
            )
            self.sampler_tactic = prepared_sampler.tactic
            self._sampler_build = prepared_sampler.build
            self._sampler_args = sample_args = prepared_sampler.arguments
            self.sampler_config = prepared_sampler.config
            self._sampler_variant = prepared_sampler.variant_name
        else:
            self.sampler_config = sampler_config(
                *self._sampler_build.args, **self._sampler_build.keywords
            )
        sampler = self._sampler_build()
        shared_kv_queries = policy.get("shared_kv_queries", False)
        self.shared_kv_queries = shared_kv_queries
        glm_pair = (
            m >= 8192
            and self.qkv_dtype == "fp8"
            and (logits_dtype == torch.float32)
            and (n > 4 * top_k)
        )
        strict_fp8_fp32 = (
            self.qkv_dtype == "fp8"
            and math_mode == "relu_strict"
            and (logits_dtype == torch.float32)
            and (weights.dtype == torch.float32)
        )
        if use_banked:
            from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_prefill import (
                build_prefill_candidate,
            )

            filt, filter_args = build_prefill_candidate(
                self,
                q,
                k,
                weights,
                starts,
                ends,
                k_scale,
                None,
                math_mode,
                sms,
                split_kv=candidate_split_kv,
                tile_q=candidate_tile,
                tactic=candidate_tactic,
                packed_kv_origin=False,
                use_family_defaults=offline_plan is not None
                and offline_plan.publication == "banked",
            )
        else:
            filt = compile_filter(
                self.qkv_dtype,
                top_k,
                self.capacity,
                dtype,
                sms,
                signature(filter_args, (len(filter_args) - 9,)),
                prepare_filter_weights,
                8,
                q8192_glm_dual_kv=False,
                q8192_pair_queries=glm_pair,
                pair_unaligned=glm_pair and n % 128 != 0,
                q8192_flash_epi=False,
                packed_store_enabled=False,
                glm_prepare_sf=prepare_kv_sf,
                full_q_blocks=m
                % (256 // heads if self.qkv_dtype == "fp8" else 128 // heads)
                == 0,
                heads=heads,
                monotone_starts=False,
                split_block_epilogue=sm100,
                narrow_h4_tile=False,
                dense_candidates=window_rows < 64 * top_k,
                qsa_weights=0,
                qsa_unit_scale=False,
                offsets32=self.candidates.numel() < 2**31,
                glm_kv_parts=glm_kv_parts,
                glm_dual_kv=glm_dual_kv,
                glm_short_tile=n <= 16 * top_k,
                glm_mid_kv=self.qkv_dtype == "mxfp4" and 32 * top_k <= n < 256 * top_k,
                dsv4=False,
                aligned_k=(
                    logits_dtype in (torch.float16, torch.bfloat16)
                    and n >= 8 * top_k
                    or (
                        logits_dtype == torch.float32
                        and (n <= 16 * top_k or n >= 64 * top_k)
                    )
                )
                and n % 128 == 0,
                glm_integer_period=(
                    32
                    if logits_dtype == torch.float32
                    and n >= 256 * top_k
                    and (not glm_pair)
                    and (n % 128 != 0)
                    else 0
                ),
                pdl=self.pdl,
                native_bf16=native_bf16,
                native_fp16=False,
                fp16_acc=False,
                gpu_arch=None,
                shared_kv_queries=shared_kv_queries,
                prims_mx_registers=policy.get("ts_regs", 0) if self.prims_mxfp4 else 0,
                prims_mx_query_stages=policy.get("ts_q", 0) if self.prims_mxfp4 else 0,
                prims_mx_stages=policy.get("ts_stages", 4) if self.prims_mxfp4 else 0,
                shared_fp8_queries=False,
                publish_blocks=False,
                local_blocks=False,
                row_readiness=False,
                bank_local_candidates=False,
                enable_strict_interleave=False,
                persistent_grid_multiplier=0,
                native_broadcast_sum=False,
                native_loop_unroll=(
                    16
                    if separate_scales
                    and native_bf16
                    and shared_kv_queries
                    and (m >= 1024)
                    else 8
                ),
            )

        def make_selector(glm_kv_parts, candidate_split_kv):
            # Choose the selector for the prepared candidate layout.
            compile_selection = (
                compile_precounted_selector
                if shared_kv_queries or (self.qkv_dtype == "fp8" and glm_kv_parts == 1)
                else compile_mxfp4_selector
            )
            if self.qkv_dtype == "mxfp4" and not shared_kv_queries and n <= 4 * top_k:
                from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.kernels.selective_topk.prefill.crossing_glmfull_short import (
                    compile_selector as compile_selection,
                )
            if use_banked:
                layout = prefill_binding.selector(glm_kv_parts, candidate_split_kv)
                if layout == "paired":
                    compile_selection = compile_mxfp4_selector
                elif layout == "single":
                    compile_selection = compile_precounted_selector
            self.candidate_banks = (
                4 if compile_selection is compile_precounted_selector else 8
            )
            capacity_policy = (
                dict(candidate_cols=self.candidates.shape[1], compact_h4=False)
                if compile_selection is compile_precounted_selector
                else {}
            )
            if use_banked:
                capacity_policy["arena_cols"] = self.candidates.shape[1]
            if compile_selection is compile_precounted_selector:
                if compact_mxfp4:
                    capacity_policy["glm_mid_bins"] = True
                if compact_mxfp4 or wide_mxfp4:
                    capacity_policy["copy_full_cache"] = (
                        self.candidates.shape[1] >= 4096 + 8
                    )
            if n > 1 << 20:
                # Keep the full index in the candidate record, separate from the bucket.
                capacity_policy["wide_indices"] = True
            wide_cache = n >= 256 * top_k
            if compile_selection is compile_mxfp4_selector:
                capacity_policy["native_bf16"] = native_bf16
                capacity_policy["bank_local"] = False
                capacity_policy["narrow_cache"] = False
            selector = compile_selection(
                top_k,
                dtype,
                15,
                tuple(((t.dtype, t.ndim) for t in select_args)),
                qtile,
                True,
                **capacity_policy,
                exhaustive=exhaustive,
                pro_short=False,
                compact=True,
                glm_short=compact_mxfp4
                and compile_selection is compile_precounted_selector
                or (
                    self.qkv_dtype == "fp8"
                    and logits_dtype in (torch.float16, torch.bfloat16)
                    and (n <= 64 * top_k)
                ),
                exact_ties=logits_dtype in (torch.float16, torch.bfloat16)
                and n <= 64 * top_k,
                wide_cache=wide_cache,
                **(
                    dict(glm_mid_bins=16 * top_k <= window_rows < 32 * top_k)
                    if self.qkv_dtype == "fp8" and glm_kv_parts == 1
                    else {}
                ),
                **(
                    dict(
                        candidate_cols=self.candidates.shape[1],
                        offsets32=self.candidates.numel() < 2**31,
                    )
                    if not shared_kv_queries
                    and (self.qkv_dtype == "mxfp4" or glm_kv_parts == 2)
                    else {}
                ),
                pdl=self.pdl,
            )
            return selector

        selector = make_selector(glm_kv_parts, candidate_split_kv if use_banked else 1)
        tuning = dict(
            max_w_in_reg=16, num_epi_subtiles=4, math_registers=208, store_registers=88
        )
        tuning.update(max_w_in_reg=heads, num_epi_subtiles=1)
        tuning["num_epi_subtiles"] = min(tuning["num_epi_subtiles"], heads // 4)
        if self.qkv_dtype == "fp8":
            tuning["max_umma_pipeline"] = True
        recovery_splits = 16 if self.qkv_dtype == "fp8" else 8
        # Preserve the scratch addressing of the recovery scorer. Its TopK,
        # output width and record capacity stay fixed by the instance.
        recovery_signature = signature(
            recovery_args, (len(recovery_args) - 12, len(recovery_args) - 7)
        )
        if use_banked:
            recovery_args = (recovery_args, sms)
        recovery = _compile_gemm(
            self.qkv_dtype,
            "recover",
            top_k,
            self.capacity,
            False,
            dtype,
            0 if use_banked else sms,
            recovery_splits,
            512,
            recovery_signature,
            False,
            tuple(sorted(tuning.items())),
            heads=heads,
            glm_mid_idle=False,
            glm_short_recovery=False,
            pdl=self.pdl,
            native_bf16=native_bf16,
            native_fp16=False,
            single_row_tasks=False,
            deterministic=False,
            sort=False,
            runtime_grid=use_banked,
        )
        self.stages = [
            (name, KernelLaunch(fn, testing.JitArguments(*args), out))
            for name, fn, args, out in (
                ("K1", sampler, sample_args, sample_logits),
                ("K2", filt, filter_args, dense),
                ("K3", selector, select_args, self.output),
            )
        ]
        self.stages.append(
            ("K4", KernelLaunch(recovery, testing.JitArguments(*recovery_args), dense))
        )
        self._candidate_choices = ()
        if use_banked:
            from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_plans import (
                prefill_mixed_incumbent,
                table_prefill_choices,
            )
            from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_prefill import (
                select_prefill_candidate,
            )
            from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_tactics import (
                active_sampler_tactic,
            )

            sampler_choices = {}

            def sampler_identity(tactic):
                if tactic is None:
                    return (
                        None
                        if prepared_sampler is None
                        else prepared_sampler.variant_name
                    )
                if (
                    prepared_sampler is None
                    or prepared_sampler.with_tactic is None
                    or active_sampler_tactic() is not None
                ):
                    raise TacticRejected(
                        "the prefill sampler is fixed for this binding"
                    )
                if tactic not in sampler_choices:
                    sampler_choices[tactic] = prepared_sampler.with_tactic(tactic)
                return sampler_choices[tactic].variant_name

            cfg = self._candidate_config
            cell_choices = {}
            if (
                explicit_candidate_tactic is None
                and self.qkv_dtype == "fp8"
                and (logits_dtype == torch.float32)
            ):
                cell_choices = table_prefill_choices(
                    candidate_arch,
                    heads=heads,
                    rows=m,
                    keys=n,
                    top_k=top_k,
                    math_mode=math_mode,
                    capacity=candidate_cols,
                    pdl=self.pdl,
                    max_partitions=self.max_partitions,
                    num_sms=sms,
                    incumbent=(
                        cfg,
                        replace(
                            prefill_binding.resolved_drain(offline_plan, cfg),
                            kv_per_work_item=filter_args[-1],
                        ),
                    ),
                    allow_outside=True,
                    sampler_identity=sampler_identity,
                )
            if cell_choices:
                self._candidate_choices = tuple(cell_choices)
                self._table_candidate_indices = {
                    choice: index for choice, (index, _) in cell_choices.items()
                }
            self._candidate_chains = {}
            self._candidate_configs = {}
            offered_configs = {}
            incumbent_work_item = filter_args[-1]
            for choice, (_, offered_cfg) in cell_choices.items():
                offered_configs[replace(choice, sampler=None)] = offered_cfg
                if (
                    offered_cfg is cfg
                    and choice.kv_per_work_item == incumbent_work_item
                ):
                    choice = replace(choice, sampler=None)
                    self._candidate_chains[choice] = [
                        stage for stage in self.stages if stage[0] != "K1"
                    ]
                    self._candidate_configs[choice] = cfg
            # Sampler variants share the prepared sample plane and bounds.
            sampler_stages = {None: self.stages[0]}

            def build_sampler(tactic):
                prepared = (
                    prepared_sampler if tactic is None else sampler_choices[tactic]
                )
                if tactic not in sampler_stages:
                    sampler_stages[tactic] = (
                        "K1",
                        KernelLaunch(
                            prepared.build(),
                            testing.JitArguments(*prepared.arguments),
                            sample_logits,
                        ),
                    )
                return (sampler_stages[tactic], prepared)

            self._candidate_sample = build_sampler
            recovery_stage = next((stage for stage in self.stages if stage[0] == "K4"))

            def build_chain(choice):
                if choice.publication == "pooled":
                    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.kernels.selective_topk.prefill.pooled_selection import (
                        compile_pooled_selector,
                    )
                    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_plans import (
                        pooled_prefill_config,
                    )
                    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_prefill import (
                        build_pooled_prefill_candidate,
                    )

                    pooled_cfg = pooled_prefill_config(
                        choice, heads, 128, math_mode, self.pdl
                    )
                    compiled, arguments, cursors = build_pooled_prefill_candidate(
                        self,
                        q,
                        k,
                        weights,
                        starts,
                        ends,
                        k_scale,
                        None,
                        pooled_cfg,
                        sms,
                        kv_per_work_item=choice.kv_per_work_item,
                        packed_kv_origin=False,
                    )
                    self._candidate_configs[choice] = self._candidate_config
                    selected = compile_pooled_selector(
                        top_k,
                        qtile,
                        pooled_cfg.num_count_segments,
                        pdl=self.pdl,
                        offsets32=self.candidates.numel() < 2**31,
                        arena_cols=self.candidates.shape[1],
                    )
                    selection_args = (
                        self.candidates,
                        cursors,
                        self.counts,
                        starts,
                        ends,
                        self.output,
                        self.thresholds,
                        self.upper_samples,
                        self.recovery_queue,
                    )
                else:
                    offered_cfg = offered_configs.get(choice)
                    resolved = (
                        prefill_mixed_incumbent(
                            offered_cfg,
                            cfg,
                            choice.kv_per_work_item,
                            incumbent_work_item,
                        )
                        if offered_cfg is not None
                        else None
                    )
                    tactic = choice.tactic
                    if choice.epi_wg_kv > 1:
                        tactic = replace(
                            tactic, epi_wg_kv=choice.epi_wg_kv, store_warpgroup=False
                        )
                    compiled, arguments = build_prefill_candidate(
                        self,
                        q,
                        k,
                        weights,
                        starts,
                        ends,
                        k_scale,
                        None,
                        math_mode,
                        sms,
                        split_kv=choice.split_kv,
                        tactic=tactic,
                        kv_per_work_item=choice.kv_per_work_item,
                        packed_kv_origin=False,
                        resolved_config=resolved,
                        expected_config=offered_cfg,
                    )
                    self._candidate_configs[choice] = self._candidate_config
                    selected = make_selector(choice.partitions // 4, choice.split_kv)
                    selection_args = select_args
                return [
                    (
                        "K2",
                        KernelLaunch(compiled, testing.JitArguments(*arguments), dense),
                    ),
                    (
                        "K3",
                        KernelLaunch(
                            selected, testing.JitArguments(*selection_args), self.output
                        ),
                    ),
                    recovery_stage,
                ]

            self._candidate_build = build_chain
            if pooled_override is not None:
                from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_tactics import (
                    CandidatePlan,
                )

                choice = CandidatePlan(
                    epi_wg_kv=2,
                    publication="pooled",
                    query_columns=(
                        pooled_override.tile_q * heads
                        if pooled_override.tile_q is not None
                        else 64
                    ),
                    split_kv=candidate_split_kv,
                    tactic=replace(pooled_override, epi_wg_kv=None),
                )
                if choice.partitions > self.max_partitions:
                    raise TacticRejected("forced tactic exceeds max_partitions")
                sampler_stage = next(
                    (stage for stage in self.stages if stage[0] == "K1")
                )
                self.stages = [sampler_stage, *build_chain(choice)]
                self._candidate_plan = choice
                self.candidate_split_kv = choice.split_kv
                self.glm_kv_parts = choice.selector_kv_parts
            if cell_choices:
                select_prefill_candidate(self, self._candidate_choices[0])
        if separate_scales:
            src = gemm_inputs[1]
            dst = prepared_sf
            if compact_mxfp4:
                from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._scales import (
                    prepare_filter_inputs,
                )

                launch = KernelLaunch(
                    prepare_filter_inputs,
                    testing.JitArguments(
                        dst, src, self.thresholds, starts, ends, top_k
                    ),
                    dst,
                )
                self.stages.insert(1, ("scales", launch))
            else:
                launch = KernelLaunch(
                    torch.Tensor.copy_,
                    testing.JitArguments(
                        dst.view(-1, 32, 4), src.view(-1, 4, 32).transpose(1, 2)
                    ),
                    dst,
                )
                self.stages.insert(0, ("scales", launch))
        self._owners = (tensors, gemm_inputs, filter_inputs, sample_candidates, dense)

    def run(self):
        """Launch the prepared Kimi prefill stages in order."""
        for _, stage in self.stages:
            stage.run()
        return self.output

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

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import torch
from tokenspeed_kernel.benchmark.graph import (
    GraphBenchmarkError,
    GraphMeasurement,
    GraphTimer,
    PreparedInvocation,
)
from tokenspeed_kernel.benchmark.profiler import ProfilePhase
from tokenspeed_kernel.benchmark.validation import (
    OutputValidationSpec,
    ValidationDatum,
    get_output_validator,
    validate_output,
)
from tokenspeed_kernel.platform import PlatformInfo
from tokenspeed_kernel.registry import KernelSpec

__all__ = [
    "BenchmarkCaseError",
    "BenchmarkRequest",
    "BenchmarkStatus",
    "KernelBenchmarkHarness",
    "KernelBenchmarkResult",
    "PreparedBenchmark",
    "PreparedValidation",
    "ValidationInvocation",
    "set_benchmark_generator",
]


class BenchmarkStatus(str, Enum):
    """Outcome of one benchmark request."""

    SUCCESS = "success"
    NOT_APPLICABLE = "not_applicable"
    REGISTRATION_MISSING = "registration_missing"
    INVALID_CASE = "invalid_case"
    ENVIRONMENT_INVALID = "environment_invalid"
    SETUP_FAILURE = "setup_failure"
    CAPTURE_FAILURE = "capture_failure"
    EXECUTION_FAILURE = "execution_failure"
    CORRECTNESS_FAILURE = "correctness_failure"


class BenchmarkCaseError(RuntimeError):
    """Expected preparation failure with a machine-readable outcome."""

    def __init__(self, status: BenchmarkStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class BenchmarkRequest:
    """Complete operation request accepted by the benchmark harness."""

    family: str
    mode: str
    parameters: dict[str, Any]
    solution: str | None
    registration: str | None
    cold_cache: bool
    seed: int

    def __post_init__(self) -> None:
        if self.solution is not None and self.registration is not None:
            raise ValueError("solution and registration are mutually exclusive")
        object.__setattr__(self, "parameters", dict(self.parameters))

    @property
    def selection_mode(self) -> str:
        if self.registration is not None:
            return "registration"
        if self.solution is not None:
            return "solution"
        return "normal"


@dataclass(frozen=True)
class ValidationInvocation:
    """Candidate and reference calls over one set of fresh inputs."""

    candidate: Callable[[], tuple[object, ...]]
    reference: Callable[[], tuple[object, ...]]


@dataclass(frozen=True)
class PreparedValidation:
    """Operation-owned correctness specification and fresh-input factory.

    ``output_specs`` holds one entry per logical output; ``None`` skips that
    output. ``prepare_run`` is called ``runs`` times with fresh inputs.
    """

    output_specs: Sequence[OutputValidationSpec | None]
    runs: int
    prepare_run: Callable[[int], ValidationInvocation]

    def __post_init__(self) -> None:
        specs = tuple(self.output_specs)
        if not any(spec is not None for spec in specs):
            raise ValueError("output_specs must select at least one output")
        if self.runs <= 0:
            raise ValueError("runs must be positive")
        object.__setattr__(self, "output_specs", specs)


@dataclass(frozen=True)
class PreparedBenchmark:
    """Operation-owned state handed to the shared graph timer."""

    registration: KernelSpec
    invocation: PreparedInvocation
    parameters: dict[str, Any]
    validation: PreparedValidation | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters", dict(self.parameters))


BenchmarkGenerator = Callable[[BenchmarkRequest, PlatformInfo], PreparedBenchmark]
_BENCHMARK_GENERATORS: dict[tuple[str, str], BenchmarkGenerator] = {}


def set_benchmark_generator(
    family: str,
    mode: str,
    generator: BenchmarkGenerator,
) -> None:
    """Associate an operation family and mode with a benchmark generator.

    Args:
        family: Operation family accepted by the generator.
        mode: Operation mode within ``family`` accepted by the generator.
        generator: Callable that receives a complete benchmark request and the
            detected platform, then returns the registration, invocation,
            parameters, and optional correctness work for the shared harness.

    Returns:
        None.
    """

    _BENCHMARK_GENERATORS[(family, mode)] = generator


def _load_builtin_generators() -> None:
    from tokenspeed_kernel.benchmark.generators.dsa import (
        prepare_dsa_decode,
        prepare_dsa_decode_dcp_records,
        prepare_dsa_decode_projected_value,
        prepare_dsa_decode_topk,
        prepare_dsa_index_candidates,
        prepare_dsa_prefill,
        prepare_dsa_prefill_topk,
        prepare_dsa_select_owned_candidates,
        prepare_kpool_decode_append,
        prepare_kpool_decode_topk,
        prepare_kpool_prefill_topk,
        prepare_kpool_prefill_write,
    )
    from tokenspeed_kernel.benchmark.generators.dsv41 import (
        prepare_dsv41_cache_gather,
        prepare_dsv41_dense_prefill,
        prepare_dsv41_index_topk,
        prepare_dsv41_selected_attention,
    )
    from tokenspeed_kernel.benchmark.generators.gdn import (
        prepare_gdn_chunk_prefill,
        prepare_gdn_decode_mtp,
        prepare_gdn_decode_step,
    )
    from tokenspeed_kernel.benchmark.generators.gemm import (
        prepare_dense_bmm,
        prepare_grouped_bf16_projection,
        prepare_linear_attnres_partials,
        prepare_mm,
        prepare_mv,
        prepare_mxfp4_linear,
        prepare_prepared_fp32_router_gemv,
    )
    from tokenspeed_kernel.benchmark.generators.glm_loop import (
        prepare_glm_loop_attn_front,
        prepare_glm_loop_moe_ffn,
        prepare_glm_loop_repeat_attn,
    )
    from tokenspeed_kernel.benchmark.generators.kda import (
        prepare_kda_fused_paged_verify,
        prepare_kda_paged_prefill,
        prepare_kda_retained_commit,
    )
    from tokenspeed_kernel.benchmark.generators.layernorm import (
        prepare_rmsnorm_fused_parallel_fp8,
        prepare_weightless_rmsnorm_gated_sigmoid,
    )
    from tokenspeed_kernel.benchmark.generators.mha import (
        prepare_gqa_prologue,
        prepare_mha_decode,
        prepare_mha_extend,
        prepare_mha_prefill,
    )
    from tokenspeed_kernel.benchmark.generators.mla import (
        prepare_mla_decode,
        prepare_mla_decode_projected_value,
        prepare_mla_extend,
        prepare_mla_normalize_project_query,
        prepare_mla_prefill,
    )
    from tokenspeed_kernel.benchmark.generators.moe import (
        prepare_latent_expert_shared,
        prepare_latent_input,
        prepare_moe_apply,
        prepare_routed_input_scale_rmsnorm_sum,
        prepare_sigmoid_bias_topk,
        prepare_softmax_topk,
        prepare_topk,
    )
    from tokenspeed_kernel.benchmark.generators.qsa import (
        prepare_qsa_sparse_attention,
    )
    from tokenspeed_kernel.benchmark.generators.quantization import (
        prepare_fp8_with_scale,
        prepare_silu_and_mul_fp8_group32,
    )
    from tokenspeed_kernel.benchmark.generators.residual import (
        prepare_attn_res_fwd,
        prepare_hyperconnection_mix,
        prepare_mhc_apply_pre,
        prepare_mhc_mixes,
        prepare_mhc_post,
        prepare_mhc_pre,
        prepare_post_norm_residual_pre_norm,
    )

    for mode, prepare in (
        ("glm_loop_attn_front", prepare_glm_loop_attn_front),
        ("glm_loop_moe_ffn", prepare_glm_loop_moe_ffn),
        ("glm_loop_repeat_attn", prepare_glm_loop_repeat_attn),
    ):
        _BENCHMARK_GENERATORS.setdefault(("monokernel", mode), prepare)
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "dsa_prefill_topk"), prepare_dsa_prefill_topk
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "kda_paged_prefill"), prepare_kda_paged_prefill
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "kda_fused_paged_verify"), prepare_kda_fused_paged_verify
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "kda_retained_commit"), prepare_kda_retained_commit
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "kpool_prefill_write"), prepare_kpool_prefill_write
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "kpool_prefill_topk"), prepare_kpool_prefill_topk
    )
    _BENCHMARK_GENERATORS.setdefault(("attention", "dsa_prefill"), prepare_dsa_prefill)
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "qsa_sparse_attention"), prepare_qsa_sparse_attention
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "gdn_decode_step"), prepare_gdn_decode_step
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "gdn_decode_mtp"), prepare_gdn_decode_mtp
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "gdn_chunk_prefill"), prepare_gdn_chunk_prefill
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "kpool_decode_append"), prepare_kpool_decode_append
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "kpool_decode_topk"), prepare_kpool_decode_topk
    )
    _BENCHMARK_GENERATORS.setdefault(("attention", "dsa_decode"), prepare_dsa_decode)
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "dsa_decode_topk"), prepare_dsa_decode_topk
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "dsa_decode_projected_value"),
        prepare_dsa_decode_projected_value,
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "dsa_index_candidates"), prepare_dsa_index_candidates
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "dsa_decode_index_candidates"), prepare_dsa_index_candidates
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "dsa_select_owned_candidates"),
        prepare_dsa_select_owned_candidates,
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "dsa_decode_dcp_records"), prepare_dsa_decode_dcp_records
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "mha_decode_with_kvcache"), prepare_mha_decode
    )
    _BENCHMARK_GENERATORS.setdefault(("attention", "mha_prefill"), prepare_mha_prefill)
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "mha_extend_with_kvcache"), prepare_mha_extend
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "gqa_prologue"), prepare_gqa_prologue
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("layernorm", "weightless_rmsnorm_gated_sigmoid"),
        prepare_weightless_rmsnorm_gated_sigmoid,
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "dsv41_selected_attention"), prepare_dsv41_selected_attention
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "dsv41_index_topk"), prepare_dsv41_index_topk
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "dsv41_dense_prefill"), prepare_dsv41_dense_prefill
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "dsv41_cache_gather"), prepare_dsv41_cache_gather
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "mla_normalize_project_query"),
        prepare_mla_normalize_project_query,
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "mla_decode_with_kvcache"), prepare_mla_decode
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "mla_decode_projected_value"),
        prepare_mla_decode_projected_value,
    )
    _BENCHMARK_GENERATORS.setdefault(("attention", "mla_prefill"), prepare_mla_prefill)
    _BENCHMARK_GENERATORS.setdefault(
        ("attention", "mla_extend_with_kvcache"), prepare_mla_extend
    )
    _BENCHMARK_GENERATORS.setdefault(("residual", "attn_res_fwd"), prepare_attn_res_fwd)
    _BENCHMARK_GENERATORS.setdefault(
        ("residual", "hyperconnection_mix"), prepare_hyperconnection_mix
    )
    _BENCHMARK_GENERATORS.setdefault(("residual", "mhc_mixes"), prepare_mhc_mixes)
    _BENCHMARK_GENERATORS.setdefault(("residual", "mhc_post"), prepare_mhc_post)
    _BENCHMARK_GENERATORS.setdefault(("residual", "mhc_pre"), prepare_mhc_pre)
    _BENCHMARK_GENERATORS.setdefault(
        ("residual", "post_norm_residual_pre_norm"),
        prepare_post_norm_residual_pre_norm,
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("residual", "mhc_apply_pre"), prepare_mhc_apply_pre
    )
    _BENCHMARK_GENERATORS.setdefault(("gemm", "bmm"), prepare_dense_bmm)
    _BENCHMARK_GENERATORS.setdefault(("gemm", "mm"), prepare_mm)
    _BENCHMARK_GENERATORS.setdefault(("gemm", "mv"), prepare_mv)
    _BENCHMARK_GENERATORS.setdefault(("gemm", "mxfp4_linear"), prepare_mxfp4_linear)
    _BENCHMARK_GENERATORS.setdefault(
        ("gemm", "prepared_fp32_router_gemv"), prepare_prepared_fp32_router_gemv
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("gemm", "grouped_bf16_projection"), prepare_grouped_bf16_projection
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("gemm", "linear_attnres_partials"), prepare_linear_attnres_partials
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("moe", "sigmoid_bias_topk"), prepare_sigmoid_bias_topk
    )
    _BENCHMARK_GENERATORS.setdefault(("moe", "topk"), prepare_topk)
    _BENCHMARK_GENERATORS.setdefault(("moe", "softmax_topk"), prepare_softmax_topk)
    _BENCHMARK_GENERATORS.setdefault(
        ("quantization", "fp8_with_scale"), prepare_fp8_with_scale
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("quantization", "silu_and_mul_fp8_group32_ue8m0"),
        prepare_silu_and_mul_fp8_group32,
    )
    _BENCHMARK_GENERATORS.setdefault(
        ("layernorm", "rmsnorm_fused_parallel_fp8"),
        prepare_rmsnorm_fused_parallel_fp8,
    )
    _BENCHMARK_GENERATORS.setdefault(("moe", "apply"), prepare_moe_apply)
    _BENCHMARK_GENERATORS.setdefault(
        ("moe", "routed_input_scale_rmsnorm_sum"),
        prepare_routed_input_scale_rmsnorm_sum,
    )
    _BENCHMARK_GENERATORS.setdefault(("moe", "latent_input"), prepare_latent_input)
    _BENCHMARK_GENERATORS.setdefault(
        ("moe", "latent_expert_shared"), prepare_latent_expert_shared
    )


@dataclass(frozen=True)
class KernelBenchmarkResult:
    """Structured outcome for one registration-level benchmark request."""

    status: BenchmarkStatus
    family: str
    mode: str
    parameters: dict[str, Any]
    selection_mode: str
    requested_solution: str | None
    requested_registration: str | None
    cold_cache: bool
    seed: int
    platform_vendor: str
    platform_arch: str
    device_name: str
    registration_name: str | None = None
    solution: str | None = None
    timing_mode: str = "graph_replay"
    metric: str = "device_time_per_invocation"
    unit: str = "us"
    samples_us: tuple[float, ...] = ()
    median_us: float | None = None
    p90_us: float | None = None
    min_us: float | None = None
    max_us: float | None = None
    relative_mad: float | None = None
    eager_warmup_iterations: int = 0
    replay_warmup_iterations: int = 0
    measurement_blocks: int = 0
    setup_time_ms: float = 0.0
    correctness_time_ms: float = 0.0
    warmup_time_ms: float = 0.0
    capture_time_ms: float = 0.0
    first_replay_time_ms: float = 0.0
    measurement_time_ms: float = 0.0
    total_time_ms: float = 0.0
    correctness: dict[str, Any] | None = None
    error_phase: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    schema_version: int = 1

    @property
    def succeeded(self) -> bool:
        return self.status is BenchmarkStatus.SUCCESS

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        payload["samples_us"] = list(self.samples_us)
        return payload


_GRAPH_STATUS_BY_PHASE = {
    "configuration": BenchmarkStatus.INVALID_CASE,
    "environment": BenchmarkStatus.ENVIRONMENT_INVALID,
    "warmup": BenchmarkStatus.SETUP_FAILURE,
    "capture": BenchmarkStatus.CAPTURE_FAILURE,
    "first_replay": BenchmarkStatus.EXECUTION_FAILURE,
    "measurement": BenchmarkStatus.EXECUTION_FAILURE,
    "cleanup": BenchmarkStatus.EXECUTION_FAILURE,
}


class KernelBenchmarkHarness:
    """Prepare and measure one registered operation with graph replay."""

    def __init__(
        self,
        timer: GraphTimer,
        *,
        platform_provider: Callable[[], PlatformInfo],
    ) -> None:
        self._timer = timer
        self._platform_provider = platform_provider

    def run(
        self,
        request: BenchmarkRequest,
        *,
        measurement_blocks: int,
        profile_invocation: (
            Callable[[ProfilePhase, int | None], AbstractContextManager[None]] | None
        ) = None,
    ) -> KernelBenchmarkResult:
        """Run one request for the requested sample count and return its result."""

        started = time.perf_counter()
        try:
            platform = self._platform_provider()
        except Exception as exc:  # noqa: BLE001 - failures are result data
            return self._failure_result(
                request,
                None,
                BenchmarkStatus.ENVIRONMENT_INVALID,
                started,
                phase="environment",
                error=exc,
            )

        _load_builtin_generators()
        generator = _BENCHMARK_GENERATORS.get((request.family, request.mode))
        if generator is None:
            error = KeyError(
                f"No benchmark generator registered for {request.family}.{request.mode}"
            )
            return self._failure_result(
                request,
                platform,
                BenchmarkStatus.INVALID_CASE,
                started,
                phase="preparation",
                error=error,
            )

        try:
            prepared = generator(request, platform)
        except BenchmarkCaseError as exc:
            return self._failure_result(
                request,
                platform,
                exc.status,
                started,
                phase="preparation",
                error=exc,
            )
        except Exception as exc:  # noqa: BLE001 - failures are result data
            return self._failure_result(
                request,
                platform,
                BenchmarkStatus.SETUP_FAILURE,
                started,
                phase="preparation",
                error=exc,
            )

        setup_time_ms = (time.perf_counter() - started) * 1000.0
        correctness: dict[str, Any] | None = None
        correctness_time_ms = 0.0
        if prepared.validation is not None:
            correctness_started = time.perf_counter()
            try:
                correctness = self._run_validation(prepared.validation)
            except Exception as exc:  # noqa: BLE001 - failures are result data
                correctness_time_ms = (
                    time.perf_counter() - correctness_started
                ) * 1000.0
                return self._failure_result(
                    request,
                    platform,
                    BenchmarkStatus.CORRECTNESS_FAILURE,
                    started,
                    phase="validation",
                    error=exc,
                    prepared=prepared,
                    setup_time_ms=setup_time_ms,
                    correctness_time_ms=correctness_time_ms,
                )
            correctness_time_ms = (time.perf_counter() - correctness_started) * 1000.0
            if not correctness["passed"]:
                error = RuntimeError(self._correctness_failure_message(correctness))
                return self._failure_result(
                    request,
                    platform,
                    BenchmarkStatus.CORRECTNESS_FAILURE,
                    started,
                    phase="validation",
                    error=error,
                    prepared=prepared,
                    setup_time_ms=setup_time_ms,
                    correctness=correctness,
                    correctness_time_ms=correctness_time_ms,
                )

        try:
            measure_options: dict[str, Any] = {
                "cold_cache": request.cold_cache,
                "measurement_blocks": measurement_blocks,
            }
            if profile_invocation is not None:
                measure_options["profile_invocation"] = profile_invocation
            measurement = self._timer.measure(prepared.invocation, **measure_options)
        except GraphBenchmarkError as exc:
            status = _GRAPH_STATUS_BY_PHASE.get(
                exc.phase, BenchmarkStatus.EXECUTION_FAILURE
            )
            return self._failure_result(
                request,
                platform,
                status,
                started,
                phase=exc.phase,
                error=exc.cause or exc,
                prepared=prepared,
                setup_time_ms=setup_time_ms,
                correctness=correctness,
                correctness_time_ms=correctness_time_ms,
            )
        except Exception as exc:  # noqa: BLE001 - failures are result data
            return self._failure_result(
                request,
                platform,
                BenchmarkStatus.EXECUTION_FAILURE,
                started,
                phase="measurement",
                error=exc,
                prepared=prepared,
                setup_time_ms=setup_time_ms,
                correctness=correctness,
                correctness_time_ms=correctness_time_ms,
            )

        return self._success_result(
            request,
            platform,
            prepared,
            measurement,
            setup_time_ms,
            correctness,
            correctness_time_ms,
            started,
        )

    @staticmethod
    def _run_validation(validation: PreparedValidation) -> dict[str, Any]:
        specs = validation.output_specs
        for spec in specs:
            if spec is not None:
                get_output_validator(spec.validator)

        output_data: list[list[ValidationDatum]] = [[] for _ in specs]
        with torch.no_grad():
            for run_index in range(validation.runs):
                invocation = validation.prepare_run(run_index)
                expected = tuple(invocation.reference())
                actual = tuple(invocation.candidate())
                if len(expected) != len(specs) or len(actual) != len(specs):
                    raise ValueError(
                        f"correctness run {run_index} returned candidate/reference "
                        f"output counts {len(actual)}/{len(expected)}; "
                        f"expected {len(specs)}"
                    )
                for output_index, spec in enumerate(specs):
                    if spec is not None:
                        output_data[output_index].append(
                            ValidationDatum(
                                actual=actual[output_index],
                                expected=expected[output_index],
                            )
                        )

        outputs: list[dict[str, Any]] = []
        passed = True
        for index, spec in enumerate(specs):
            if spec is None:
                outputs.append(
                    {
                        "index": index,
                        "validator": None,
                        "kwargs": {},
                        "passed": None,
                        "diagnostic": None,
                    }
                )
                continue
            outcome = validate_output(spec, output_data[index])
            passed = passed and outcome.passed
            outputs.append(
                {
                    "index": index,
                    "validator": spec.validator,
                    "kwargs": dict(spec.kwargs),
                    "passed": outcome.passed,
                    "diagnostic": outcome.diagnostic,
                }
            )
        return {"passed": passed, "runs": validation.runs, "outputs": outputs}

    @staticmethod
    def _correctness_failure_message(correctness: dict[str, Any]) -> str:
        failures = [
            f"output {output['index']} ({output['validator']}): "
            f"{output['diagnostic'] or 'validation failed'}"
            for output in correctness["outputs"]
            if output["passed"] is False
        ]
        return "; ".join(failures) or "correctness validation failed"

    @staticmethod
    def _base_fields(
        request: BenchmarkRequest,
        platform: PlatformInfo | None,
        parameters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "family": request.family,
            "mode": request.mode,
            "parameters": dict(
                parameters if parameters is not None else request.parameters
            ),
            "selection_mode": request.selection_mode,
            "requested_solution": request.solution,
            "requested_registration": request.registration,
            "cold_cache": request.cold_cache,
            "seed": request.seed,
            "platform_vendor": platform.vendor if platform is not None else "",
            "platform_arch": platform.arch if platform is not None else "",
            "device_name": platform.device_name if platform is not None else "",
        }

    def _success_result(
        self,
        request: BenchmarkRequest,
        platform: PlatformInfo,
        prepared: PreparedBenchmark,
        measurement: GraphMeasurement,
        setup_time_ms: float,
        correctness: dict[str, Any] | None,
        correctness_time_ms: float,
        started: float,
    ) -> KernelBenchmarkResult:
        return KernelBenchmarkResult(
            status=BenchmarkStatus.SUCCESS,
            **self._base_fields(request, platform, prepared.parameters),
            registration_name=prepared.registration.name,
            solution=prepared.registration.solution,
            samples_us=measurement.samples_us,
            median_us=measurement.median_us,
            p90_us=measurement.p90_us,
            min_us=measurement.min_us,
            max_us=measurement.max_us,
            relative_mad=measurement.relative_mad,
            eager_warmup_iterations=measurement.eager_warmup_iterations,
            replay_warmup_iterations=measurement.replay_warmup_iterations,
            measurement_blocks=len(measurement.samples_us),
            setup_time_ms=setup_time_ms,
            correctness_time_ms=correctness_time_ms,
            warmup_time_ms=measurement.warmup_time_ms,
            capture_time_ms=measurement.capture_time_ms,
            first_replay_time_ms=measurement.first_replay_time_ms,
            measurement_time_ms=measurement.measurement_time_ms,
            total_time_ms=(time.perf_counter() - started) * 1000.0,
            correctness=correctness,
        )

    def _failure_result(
        self,
        request: BenchmarkRequest,
        platform: PlatformInfo | None,
        status: BenchmarkStatus,
        started: float,
        *,
        phase: str,
        error: BaseException,
        prepared: PreparedBenchmark | None = None,
        setup_time_ms: float = 0.0,
        correctness: dict[str, Any] | None = None,
        correctness_time_ms: float = 0.0,
    ) -> KernelBenchmarkResult:
        return KernelBenchmarkResult(
            status=status,
            **self._base_fields(
                request,
                platform,
                prepared.parameters if prepared is not None else None,
            ),
            registration_name=(
                prepared.registration.name if prepared is not None else None
            ),
            solution=(prepared.registration.solution if prepared is not None else None),
            setup_time_ms=setup_time_ms,
            correctness=correctness,
            correctness_time_ms=correctness_time_ms,
            total_time_ms=(time.perf_counter() - started) * 1000.0,
            error_phase=phase,
            error_type=type(error).__name__,
            error_message=str(error),
        )

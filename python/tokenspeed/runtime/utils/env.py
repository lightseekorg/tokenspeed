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

import os
import warnings
from contextlib import contextmanager
from typing import Any

from tokenspeed_kernel.platform import pdl_enabled

from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.utils.server_args import ServerArgs

global_server_args_dict: dict = {
    "model": None,
    "enable_memory_saver": ServerArgs.enable_memory_saver,
    "distributed_timeout_seconds": ServerArgs.distributed_timeout_seconds,
    "revision": None,
    "disaggregation_mode": ServerArgs.disaggregation_mode,
    "disaggregation_layerwise_interval": ServerArgs.disaggregation_layerwise_interval,
    "attention_backend": ServerArgs.attention_backend,
    "sampling_backend": ServerArgs.sampling_backend,
    "enable_adaptive_verify": ServerArgs.enable_adaptive_verify,
    "enable_dsv41_adaptive_dspark": ServerArgs.enable_dsv41_adaptive_dspark,
    "enable_dp_local_cuda_graph": ServerArgs.enable_dp_local_cuda_graph,
    "dsv41_dspark_min_batch_size": ServerArgs.dsv41_dspark_min_batch_size,
    "attention_use_fp4_indexer_cache": ServerArgs.attention_use_fp4_indexer_cache,
    "deepseek_v4_mega_moe_max_num_tokens": ServerArgs.deepseek_v4_mega_moe_max_num_tokens,
    "deepseek_v4_indexer_prefill_max_logits_mb": ServerArgs.deepseek_v4_indexer_prefill_max_logits_mb,
    "disable_deepseek_v41_token_blacklist": ServerArgs.disable_deepseek_v41_token_blacklist,
    "engram_host_table": ServerArgs.engram_host_table,
    "engram_group_size": ServerArgs.engram_group_size,
    "engram_group_store": ServerArgs.engram_group_store,
    "engram_host_table_dir": ServerArgs.engram_host_table_dir,
    "engram_host_table_layout": ServerArgs.engram_host_table_layout,
    "engram_host_table_alloc": ServerArgs.engram_host_table_alloc,
    "engram_host_table_numa": ServerArgs.engram_host_table_numa,
    "decode_monokernel": ServerArgs.decode_monokernel,
    "monokernel_stuck_record_dir": ServerArgs.monokernel_stuck_record_dir,
    "disable_overlap_schedule": ServerArgs.disable_overlap_schedule,
    "speculative_algorithm": ServerArgs.speculative_algorithm,
    "drafter_attention_backend": ServerArgs.drafter_attention_backend,
    "kv_cache_dtype": ServerArgs.kv_cache_dtype,
    "enable_nan_detection": ServerArgs.enable_nan_detection,
    "mapping": ServerArgs.mapping,
    "force_deterministic_rsag": ServerArgs.force_deterministic_rsag,
    "batch_invariant_collectives": ServerArgs.batch_invariant_collectives,
    "numerics": ServerArgs.numerics,
    "prefill_collective_payload": ServerArgs.prefill_collective_payload,
    "owned_attention_output": ServerArgs.owned_attention_output,
    "dense_fp8_small_m": ServerArgs.dense_fp8_small_m,
    "speculative_rejection_sample_method": (
        ServerArgs.speculative_rejection_sample_method
    ),
    "speculative_greedy_drafts": ServerArgs.speculative_greedy_drafts,
    "yarn_ramp_mask_device": ServerArgs.yarn_ramp_mask_device,
    "yarn_frequency_device": ServerArgs.yarn_frequency_device,
    "mla_lora_scale": ServerArgs.mla_lora_scale,
    "layer_boundary_norm": ServerArgs.layer_boundary_norm,
    "router_topk": ServerArgs.router_topk,
    "logprob_order": ServerArgs.logprob_order,
    "moe_combine_order": ServerArgs.moe_combine_order,
    "dsa_slot_order": ServerArgs.dsa_slot_order,
    "dsa_index_k_format": ServerArgs.dsa_index_k_format,
    "indexer_logits_dtype": ServerArgs.indexer_logits_dtype,
    "enable_prefill_throwaway": ServerArgs.enable_prefill_throwaway,
    "tp_batch_invariant": ServerArgs.tp_batch_invariant,
    "head_tp_exchange_max_rows": ServerArgs.head_tp_exchange_max_rows,
    "low_latency_max_num_tokens_per_gpu": ServerArgs.low_latency_max_num_tokens_per_gpu,
    "device": ServerArgs.device,
    "draft_model_path_use_base": ServerArgs.draft_model_path_use_base,
    "disable_pdl": ServerArgs.disable_pdl,
    "disable_autotune": ServerArgs.disable_autotune,
    "enable_prefix_caching": ServerArgs.enable_prefix_caching,
    "mla_disable_ragged": ServerArgs.mla_disable_ragged,
    "chunked_prefill_size": ServerArgs.chunked_prefill_size,
    "chunk_prefill_kv_size": ServerArgs.chunk_prefill_kv_size,
    "mla_chunk_multiplier": ServerArgs.mla_chunk_multiplier,
    "ep_num_redundant_experts": ServerArgs.ep_num_redundant_experts,
    "init_expert_location": ServerArgs.init_expert_location,
    "ep_dispatch_algorithm": ServerArgs.ep_dispatch_algorithm,
    "enable_eplb": ServerArgs.enable_eplb,
    "mm_attention_backend": ServerArgs.mm_attention_backend,
    "comm_fusion_max_num_tokens": ServerArgs.comm_fusion_max_num_tokens,
    "enable_allreduce_fusion": ServerArgs.enable_allreduce_fusion,
    "allreduce_quantization": ServerArgs.allreduce_quantization,
    "max_prefill_tokens": ServerArgs.max_prefill_tokens,
    "max_model_len": ServerArgs.max_model_len,
    "max_num_seqs": ServerArgs.max_num_seqs,
    "moe_backend": ServerArgs.moe_backend,
    "moe_cutlass_fused_finalize": ServerArgs.moe_cutlass_fused_finalize,
    "moe_mxfp4_fp8_activation": ServerArgs.moe_mxfp4_fp8_activation,
    "dense_gemm_backend": ServerArgs.dense_gemm_backend,
    "enable_fp8_attn_proj": ServerArgs.enable_fp8_attn_proj,
    "enforce_eager": ServerArgs.enforce_eager,
    "max_cudagraph_capture_size": ServerArgs.max_cudagraph_capture_size,
    "cudagraph_capture_sizes": ServerArgs.cudagraph_capture_sizes,
    "disable_cuda_graph_padding": ServerArgs.disable_cuda_graph_padding,
    "disable_prefill_graph": ServerArgs.disable_prefill_graph,
    "prefill_graph_max_tokens": ServerArgs.prefill_graph_max_tokens,
    "all2all_backend": ServerArgs.all2all_backend,
    "deepep_mode": ServerArgs.deepep_mode,
}


def dflash_batch_invariant() -> bool:
    """Limit DFLASH's bitwise forward to its algorithm. DSpark shares the model base."""
    return (
        global_server_args_dict["speculative_algorithm"] == "DFLASH"
        and global_server_args_dict["numerics"] in BITWISE_ENVELOPES
    )


def global_server_args_dict_update(server_args: ServerArgs):
    """Expose native server settings to process-local runtime consumers."""
    pdl_enabled(not server_args.disable_pdl)
    global_server_args_dict.update(
        {
            "model": server_args.model,
            "enable_memory_saver": server_args.enable_memory_saver,
            "distributed_timeout_seconds": server_args.distributed_timeout_seconds,
            "revision": server_args.revision,
            "disaggregation_mode": server_args.disaggregation_mode,
            "disaggregation_layerwise_interval": server_args.disaggregation_layerwise_interval,
            "attention_backend": server_args.attention_backend,
            "sampling_backend": server_args.sampling_backend,
            "enable_adaptive_verify": server_args.enable_adaptive_verify,
            "enable_dsv41_adaptive_dspark": server_args.enable_dsv41_adaptive_dspark,
            "enable_dp_local_cuda_graph": server_args.enable_dp_local_cuda_graph,
            "dsv41_dspark_min_batch_size": server_args.dsv41_dspark_min_batch_size,
            "attention_use_fp4_indexer_cache": server_args.attention_use_fp4_indexer_cache,
            "deepseek_v4_mega_moe_max_num_tokens": server_args.deepseek_v4_mega_moe_max_num_tokens,
            "deepseek_v4_indexer_prefill_max_logits_mb": server_args.deepseek_v4_indexer_prefill_max_logits_mb,
            "disable_deepseek_v41_token_blacklist": server_args.disable_deepseek_v41_token_blacklist,
            "engram_host_table": server_args.engram_host_table,
            "engram_group_size": server_args.engram_group_size,
            "engram_group_store": server_args.engram_group_store,
            "engram_host_table_dir": server_args.engram_host_table_dir,
            "engram_host_table_layout": server_args.engram_host_table_layout,
            "engram_host_table_alloc": server_args.engram_host_table_alloc,
            "engram_host_table_numa": server_args.engram_host_table_numa,
            "decode_monokernel": server_args.decode_monokernel,
            "monokernel_stuck_record_dir": server_args.monokernel_stuck_record_dir,
            "kv_cache_dtype": server_args.kv_cache_dtype,
            "enable_nan_detection": server_args.enable_nan_detection,
            "mapping": server_args.mapping,
            "force_deterministic_rsag": server_args.force_deterministic_rsag,
            "batch_invariant_collectives": server_args.batch_invariant_collectives,
            "numerics": server_args.numerics,
            "prefill_collective_payload": server_args.prefill_collective_payload,
            "owned_attention_output": server_args.owned_attention_output,
            "dense_fp8_small_m": server_args.dense_fp8_small_m,
            "speculative_rejection_sample_method": (
                server_args.speculative_rejection_sample_method
            ),
            "speculative_greedy_drafts": server_args.speculative_greedy_drafts,
            "yarn_ramp_mask_device": server_args.yarn_ramp_mask_device,
            "yarn_frequency_device": server_args.yarn_frequency_device,
            "mla_lora_scale": server_args.mla_lora_scale,
            "layer_boundary_norm": server_args.layer_boundary_norm,
            "router_topk": server_args.router_topk,
            "logprob_order": server_args.logprob_order,
            "moe_combine_order": server_args.moe_combine_order,
            "dsa_slot_order": server_args.dsa_slot_order,
            "dsa_index_k_format": server_args.dsa_index_k_format,
            "indexer_logits_dtype": server_args.indexer_logits_dtype,
            "enable_prefill_throwaway": server_args.enable_prefill_throwaway,
            "tp_batch_invariant": server_args.tp_batch_invariant,
            "head_tp_exchange_max_rows": server_args.head_tp_exchange_max_rows,
            "low_latency_max_num_tokens_per_gpu": server_args.low_latency_max_num_tokens_per_gpu,
            "device": server_args.device,
            "draft_model_path_use_base": server_args.draft_model_path_use_base,
            "disable_overlap_schedule": server_args.disable_overlap_schedule,
            "speculative_algorithm": server_args.speculative_algorithm,
            "drafter_attention_backend": server_args.drafter_attention_backend,
            "speculative_num_draft_tokens": server_args.speculative_num_draft_tokens,
            "disable_pdl": server_args.disable_pdl,
            "disable_autotune": server_args.disable_autotune,
            "enable_prefix_caching": server_args.enable_prefix_caching,
            "mla_disable_ragged": server_args.mla_disable_ragged,
            "chunked_prefill_size": server_args.chunked_prefill_size,
            "chunk_prefill_kv_size": server_args.chunk_prefill_kv_size,
            "mla_chunk_multiplier": server_args.mla_chunk_multiplier,
            "ep_num_redundant_experts": server_args.ep_num_redundant_experts,
            "init_expert_location": server_args.init_expert_location,
            "ep_dispatch_algorithm": server_args.ep_dispatch_algorithm,
            "enable_eplb": server_args.enable_eplb,
            "mm_attention_backend": server_args.mm_attention_backend,
            "comm_fusion_max_num_tokens": server_args.comm_fusion_max_num_tokens,
            "enable_allreduce_fusion": server_args.enable_allreduce_fusion,
            "allreduce_quantization": server_args.allreduce_quantization,
            "max_prefill_tokens": server_args.max_prefill_tokens,
            "max_model_len": server_args.max_model_len,
            "max_num_seqs": server_args.max_num_seqs,
            "moe_backend": server_args.moe_backend,
            "moe_cutlass_fused_finalize": server_args.moe_cutlass_fused_finalize,
            "moe_mxfp4_fp8_activation": server_args.moe_mxfp4_fp8_activation,
            "dense_gemm_backend": server_args.dense_gemm_backend,
            "enable_fp8_attn_proj": server_args.enable_fp8_attn_proj,
            "enforce_eager": server_args.enforce_eager,
            "max_cudagraph_capture_size": server_args.max_cudagraph_capture_size,
            "cudagraph_capture_sizes": server_args.cudagraph_capture_sizes,
            "disable_cuda_graph_padding": server_args.disable_cuda_graph_padding,
            "disable_prefill_graph": server_args.disable_prefill_graph,
            "prefill_graph_max_tokens": server_args.prefill_graph_max_tokens,
            "all2all_backend": server_args.all2all_backend,
            "deepep_mode": server_args.deepep_mode,
        }
    )


class EnvField:
    def __init__(self, default: Any):
        self.default = default
        #  we use None to indicate whether the value is set or not
        # If the value is manually set to None, we need mark it as _set_to_none.
        # Always use clear() to reset the value, which leads to the default fallback.
        self._set_to_none = False

    def __set_name__(self, owner, name):
        self.name = name

    def parse(self, value: str) -> Any:
        raise NotImplementedError()

    def get(self) -> Any:
        return self.get_or(self.default)

    def get_or(self, default: Any) -> Any:
        """Return the parsed value, or ``default`` if it is unset or invalid."""
        value = os.getenv(self.name)
        if self._set_to_none:
            if value is not None:
                raise RuntimeError(f"{self.name} is set while marked as None.")
            return None

        if value is None:
            return default

        try:
            return self.parse(value)
        except ValueError as e:
            warnings.warn(
                f'Invalid value for {self.name}: {e}, using default "{default}"'
            )
            return default

    def is_set(self):
        #  If None is manually set, it is considered as set.
        return self.name in os.environ or self._set_to_none

    def get_set_value_or(self, or_value: Any):
        #  Ugly usage, but only way to get custom default value.
        return self.get() if self.is_set() else or_value

    def set(self, value: Any):
        if value is None:
            self._set_to_none = True
            os.environ.pop(self.name, None)
        else:
            self._set_to_none = False
            os.environ[self.name] = str(value)

    @contextmanager
    def override(self, value: Any):
        backup_present = self.name in os.environ
        backup_value = os.environ.get(self.name)
        backup_set_to_none = self._set_to_none
        self.set(value)
        yield
        if backup_present:
            assert backup_value is not None
            os.environ[self.name] = backup_value
        else:
            os.environ.pop(self.name, None)
        self._set_to_none = backup_set_to_none

    def clear(self):
        os.environ.pop(self.name, None)
        self._set_to_none = False

    @property
    def value(self):
        return self.get()

    def __bool__(self):
        raise RuntimeError(
            "Please use `envs.YOUR_FLAG.get()` instead of `envs.YOUR_FLAG`"
        )

    def __len__(self):
        raise RuntimeError(
            "Please use `envs.YOUR_FLAG.get()` instead of `envs.YOUR_FLAG`"
        )


class EnvStr(EnvField):
    def parse(self, value: str) -> str:
        return value


class EnvBool(EnvField):
    def parse(self, value: str) -> bool:
        value = value.lower()
        if value in ["true", "1", "yes", "y"]:
            return True
        if value in ["false", "0", "no", "n"]:
            return False
        raise ValueError(f'"{value}" is not a valid boolean value')


class EnvInt(EnvField):
    def parse(self, value: str) -> int:
        try:
            return int(value)
        except ValueError as error:
            raise ValueError(f'"{value}" is not a valid integer value') from error


class EnvFloat(EnvField):
    def parse(self, value: str) -> float:
        try:
            return float(value)
        except ValueError as error:
            raise ValueError(f'"{value}" is not a valid float value') from error


class Envs:
    # fmt: off

    # PLE embedding lookup
    TOKENSPEED_PLE_HOST_CACHE_SLOTS = EnvInt(524288)

    # Model loading
    TOKENSPEED_PREFETCH_RUN_DIR = EnvStr(None)
    TOKENSPEED_USE_MODELSCOPE = EnvBool(False)

    # Breakable prefill capture
    TOKENSPEED_PREFILL_GRAPH_SINGLE_WARMUP = EnvBool(True)
    TOKENSPEED_PREFILL_GRAPH_SAVE = EnvStr(None)
    TOKENSPEED_PREFILL_GRAPH_LOAD = EnvStr(None)

    # Test and debug
    TOKENSPEED_CUDA_COREDUMP = EnvBool(False)
    TOKENSPEED_CUDA_COREDUMP_DIR = EnvStr("/tmp/tokenspeed_cuda_coredumps")
    TOKENSPEED_CUPTI_GRAPH_WARMUP = EnvBool(False)
    TOKENSPEED_LOG_SPEC_ACCEPT_LENGTHS = EnvBool(False)
    # Scan scheduler page-table values against the supplied page-ID bounds.
    TOKENSPEED_VALIDATE_PAGE_IDS = EnvBool(False)
    # Rank 0 logs EAGLE-Harness rounds per batch bucket and verify width every N rounds (0: off).
    TOKENSPEED_EAGLE_HARNESS_ROUND_STATS = EnvInt(0)
    # EAGLE-Harness tree rounds' verify width policy: "" (off: a batch verifies the
    # full window), "online" (per-round verify caps chosen while serving from the
    # accepted lengths and the cost directory's round_costs.json,
    # eagle_harness/online_w.py), or "sweep" (every cap in turn, timed:
    # measure_run's round pass). Either verifies a batch packed at narrower widths.
    TOKENSPEED_EAGLE_HARNESS_W_POLICY = EnvStr("")
    # The sweep's id and batch sizes (comma-separated) in its round samples'
    # header: measure_run's round pass sets them, and fits its own engine's
    # samples alone, each file's at its batch sizes alone.
    TOKENSPEED_EAGLE_HARNESS_SWEEP_ID = EnvStr("")
    TOKENSPEED_EAGLE_HARNESS_SWEEP_BATCH_SIZES = EnvStr("")
    TOKENSPEED_PROFILER_DIR = EnvStr("/tmp")
    # torch.cuda sync-debug mode, always armed once serving starts (after
    # capture and tuning, which synchronize legitimately): "warn" reports
    # every host synchronization on a serving path with its Python location,
    # "error" raises (CI serves with it). There is no off: any such
    # synchronization on the data plane stalls the forward thread until the
    # in-flight step drains and defeats overlap scheduling.
    TOKENSPEED_DATA_PLANE_SYNC_DEBUG = EnvStr("warn")
    TOKENSPEED_STARTUP_TIMING = EnvBool(False)
    # Triton and CuTe DSL compilations once serving starts: "warn" logs each
    # one with what changed and names a compile-time kernel parameter that
    # keeps taking new values (a per-batch constexpr, one JIT compile on the
    # forward thread per batch shape), a call site that keeps recompiling known
    # specializations, and a direct @cute.jit call; "error" raises on those,
    # "off" disables the monitor. CI serves with "error".
    TOKENSPEED_JIT_COMPILE_CHECK = EnvStr("warn")
    TOKENSPEED_CI_SMALL_KV_SIZE = EnvInt(-1)
    TOKENSPEED_NVTX = EnvBool(False)
    TOKENSPEED_DP_SAMPLING_BACKEND = EnvStr(None)

    # Shared-expert parallelism.
    TOKENSPEED_KIMI_K3_SHARED_EXPERT_TP_SIZE = EnvInt(1)
    # Independent projection groups retain attention's local token ownership.
    TOKENSPEED_KIMI_K3_QKV_PROJ_TP_SIZE = EnvInt(1)
    TOKENSPEED_KIMI_K3_O_PROJ_TP_SIZE = EnvInt(1)

    # Scheduler
    # The ts-host binary each engine rank runs; by default the one installed
    # with the tokenspeed-engine wheel (``tokenspeed_engine.host_binary()``).
    TOKENSPEED_HOST_BINARY = EnvStr(None)
    # The Mooncake library the Rust host's PD peer loads
    # (libtokenspeed_transfer_engine.so); by default the one installed with
    # the Mooncake wheel.
    TOKENSPEED_MOONCAKE_LIBRARY = EnvStr(None)
    # The Mooncake store library the Rust host's L3 executor loads
    # (libmooncake_store.so); by default the one installed with the Mooncake
    # wheel.
    TOKENSPEED_MOONCAKE_STORE_LIBRARY = EnvStr(None)

    # Mooncake
    TOKENSPEED_KVSTORE_MOONCAKE_CONFIG_PATH = EnvStr(None)
    MOONCAKE_MASTER = EnvStr(None)
    MOONCAKE_LOCAL_HOSTNAME = EnvStr("localhost")
    MOONCAKE_TE_META_DATA_SERVER = EnvStr("P2PHANDSHAKE")
    MOONCAKE_GLOBAL_SEGMENT_SIZE = EnvStr("4gb")
    MOONCAKE_PROTOCOL = EnvStr("tcp")
    MOONCAKE_DEVICE = EnvStr("")
    MOONCAKE_MASTER_METRICS_PORT = EnvInt(9003)
    MOONCAKE_CHECK_SERVER = EnvBool(False)
    # Deprecated. Transfer failures close only the affected PD request.
    TOKENSPEED_DISAGGREGATION_FAILED_SESSION_TTL = EnvInt(30)
    TOKENSPEED_DISAGGREGATION_HEARTBEAT_INTERVAL = EnvFloat(5.0)
    TOKENSPEED_DISAGGREGATION_HEARTBEAT_MAX_FAILURE = EnvInt(2)
    TOKENSPEED_DISAGGREGATION_QUEUE_SIZE = EnvInt(4)
    TOKENSPEED_DISAGGREGATION_THREAD_POOL_SIZE = EnvInt(-1)
    TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT = EnvInt(120)
    TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT = EnvInt(300)
    TOKENSPEED_EPD_ENCODE_RING_SLOTS = EnvInt(64)
    TOKENSPEED_EPD_RVQ_TRANSPORT = EnvStr(None)
    TOKENSPEED_EPD_ENCODE_RING_SLOT_MB = EnvInt(None)
    TOKENSPEED_EPD_ENCODE_EMBED_CACHE_MB = EnvInt(4096)
    TOKENSPEED_EPD_ENCODE_EMBED_CACHE_DRAM_MB = EnvInt(0)
    TOKENSPEED_EPD_RECV_POOL_SLOTS = EnvInt(16)
    TOKENSPEED_EPD_RECV_POOL_SLOT_MB = EnvInt(256)
    TOKENSPEED_EPD_EMBEDDING_SHARD = EnvBool(True)
    TOKENSPEED_PD_LAYERWISE_DEBUG = EnvBool(False)
    TOKENSPEED_PD_PREFILL_METADATA_TIMEOUT = EnvFloat(5.0)

    # Quantization
    TOKENSPEED_NVFP4_GEMM_SWIGLU_NVFP4_QUANT = EnvBool(True)

    # Communication
    # InfiniBand traffic class for NVSHMEM (DeepEP all-to-all). Read in every
    # inference process entry so the value reaches NVSHMEM regardless of how
    # the process was spawned; unset leaves NVSHMEM's own default in place.
    NVSHMEM_IB_TRAFFIC_CLASS = EnvInt(None)

    # Runtime behavior
    TOKENSPEED_WORKSPACE_INITIAL_MB = EnvInt(256)
    TOKENSPEED_WORKSPACE_TRTLLM_MHA_MB = EnvInt(512)
    TOKENSPEED_WORKSPACE_TRTLLM_MLA_MB = EnvInt(256)
    TOKENSPEED_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN = EnvBool(False)
    TOKENSPEED_FORCE_FAKE_FULL_NVLINK = EnvBool(False)
    TOKENSPEED_HEALTH_CHECK_TIMEOUT = EnvInt(20)
    TOKENSPEED_HOST_IP = EnvStr("")
    TOKENSPEED_LOGGING_CONFIG_PATH = EnvStr(None)
    TOKENSPEED_MODEL_REDIRECT_PATH = EnvStr(None)
    TOKENSPEED_MOE_PADDING = EnvBool(False)
    TOKENSPEED_MOE_CONFIG_DIR = EnvStr(None)
    # "uniform" routes each token to a fixed random set of experts, so dummy
    # weights spread MoE traffic like a trained router does.
    TOKENSPEED_MOE_ROUTING_SIMULATION = EnvStr("")
    TOKENSPEED_DSV41_PREFILL_RANDOM_MEGA_GATE = EnvBool(False)
    TOKENSPEED_DSV41_DECODE_RANDOM_MEGA_GATE = EnvBool(False)
    TOKENSPEED_DSV41_ASCEND_DECODE_MEGA_ATTN = EnvBool(False)
    TOKENSPEED_DSV41_ASCEND_DECODE_FUSED_OUTPUT = EnvBool(False)
    # Tokens per request each speculative verify step keeps, on average, in
    # place of what verification accepted. A raw string so malformed input
    # fails at startup instead of silently turning the simulation off.
    TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN = EnvStr("")
    TOKENSPEED_ENABLE_TORCH_INFERENCE_MODE = EnvBool(True)
    TOKENSPEED_REQUEST_CONVERSION_WORKERS = EnvInt(8)

    # Qwen cache
    TOKENSPEED_QWEN_FLAT_KV = EnvBool(True)
    TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH = EnvStr("auto")
    TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB = EnvInt(256)
    TOKENSPEED_QWEN4_EXP_FP8_PREFILL = EnvBool(False)
    TOKENSPEED_QWEN4_EXP_QSA_FP8_INDEX = EnvBool(False)
    TOKENSPEED_QWEN4_EXP_QSA_TARGET_FP8_INDEX = EnvBool(False)
    TOKENSPEED_QWEN4_EXP_QSA_FP8_QUERY = EnvBool(False)

    # Multimodal / VLM
    TOKENSPEED_LOG_MM_TIMING = EnvBool(False)
    TOKENSPEED_MM_ENABLE_ENCODER_CUDA_GRAPH = EnvBool(False)
    TOKENSPEED_MM_VIDEO_ENCODER_CUDA_GRAPH_MAX_SEQUENCES_PER_BATCH = EnvInt(None)
    # Eager V4.1 vision input tokens, before spatial merging.
    TOKENSPEED_DEEPSEEK_V41_VISION_MAX_BATCH_TOKENS = EnvInt(16384)
    TOKENSPEED_MM_SKIP_COMPUTE_HASH = EnvBool(False)

    # fmt: on


envs = Envs()

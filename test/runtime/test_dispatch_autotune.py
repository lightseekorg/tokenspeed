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

"""Startup-tuning and GEMM/MoE dispatch policy tests, against the real code.

The functions under test are imported and executed; doubles stand in only at
the boundaries a unit-test process genuinely lacks: GPU kernel launches and
CUDA tensors, torch.distributed process groups, and the heavyweight
ModelExecutor boot (model weights, cache pools, backends). Assertions check
outcomes -- computed values, buffer ownership, dispatch decisions and the
order of the startup steps -- not the shape of the production source.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

# CPU-side policy tests; scheduled in runtime-1gpu because importing the real
# runtime and kernel modules requires a detected device platform.
register_cuda_ci(est_time=60, suite="runtime-1gpu")

from tokenspeed_kernel.ops import gemm as gemm_module  # noqa: E402
from tokenspeed_kernel.ops import moe as moe_module  # noqa: E402
from tokenspeed_kernel.ops import tuning as tuning_module  # noqa: E402
from tokenspeed_kernel.ops.gemm import flashinfer as fi_gemm_module  # noqa: E402
from tokenspeed_kernel.ops.gemm import triton as gemm_triton_module  # noqa: E402
from tokenspeed_kernel.ops.moe import flashinfer as mxfp4_module  # noqa: E402
from tokenspeed_kernel.platform import current_platform  # noqa: E402
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec  # noqa: E402
from tokenspeed_kernel.selection import (  # noqa: E402
    SelectedKernel,
    kernel_override,
)

from tokenspeed.runtime.configs.model_config import ModelConfig  # noqa: E402
from tokenspeed.runtime.execution import model_executor as executor_module  # noqa: E402
from tokenspeed.runtime.execution.model_executor import (  # noqa: E402
    ModelExecutor,
    ModelExecutorConfig,
)
from tokenspeed.runtime.execution.prefill_graph import (  # noqa: E402
    get_prefill_token_buckets,
)
from tokenspeed.runtime.execution.query_shard import QueryShardPlan  # noqa: E402
from tokenspeed.runtime.execution.workspace import (  # noqa: E402
    reset_workspace_pools,
    workspace_pool,
)
from tokenspeed.runtime.layers.dense import unquant as unquant_module  # noqa: E402
from tokenspeed.runtime.layers.dense.unquant import (  # noqa: E402
    UnquantizedLinearMethod,
)
from tokenspeed.runtime.layers.logits_processor_output import (  # noqa: E402
    LogitsProcessorOutput,
)
from tokenspeed.runtime.utils import env as env_module  # noqa: E402
from tokenspeed.runtime.utils import server_args as server_args_module  # noqa: E402
from tokenspeed.runtime.utils.server_args import ServerArgs  # noqa: E402
from tokenspeed.runtime.utils.torch_memory_saver_adapter import (  # noqa: E402
    TorchMemorySaverAdapter,
)


def _tap(monkeypatch, module, name, record):
    """Spy on ``module.name``: record the call, then run the real function."""
    real = getattr(module, name)

    def tapped(*args, **kwargs):
        record(*args, **kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, tapped)
    return real


# ---------------------------------------------------------------------------
# ModelExecutor.autotune doubles
# ---------------------------------------------------------------------------


def _role_config(
    tmp_path,
    *,
    role,
    attention_tp_size,
    head_tp_size,
    disabled,
    disable_prefill_graph,
    prefill_graph_max_tokens,
):
    """Resolve real startup configuration without loading weights or devices."""
    (tmp_path / "config.json").write_text(
        json.dumps(
            dict(
                model_type="qwen3",
                architectures=["Qwen3ForCausalLM"],
                torch_dtype="bfloat16",
                vocab_size=128,
                hidden_size=256,
                intermediate_size=512,
                num_hidden_layers=2,
                num_attention_heads=16,
                num_key_value_heads=8,
                head_dim=16,
                max_position_embeddings=256,
            )
        )
    )
    dp_size = 16 // attention_tp_size
    args = ServerArgs(
        model=str(tmp_path),
        device="cpu",
        dtype="bfloat16",
        disaggregation_mode=role,
        world_size=16,
        nprocs_per_node=16,
        attn_tp_size=attention_tp_size,
        attn_head_tp_size=head_tp_size,
        data_parallel_size=dp_size,
        kv_parallel_size=1,
        ep_size=16,
        moe_tp_size=1,
        lm_head_tp_size=8 if attention_tp_size == 1 else None,
        max_num_seqs=8 * dp_size,
        chunked_prefill_size=128,
        max_total_tokens=256,
        disable_autotune=disabled,
        disable_prefill_graph=disable_prefill_graph,
        prefill_graph_max_tokens=prefill_graph_max_tokens,
        prefill_graph_capture_sizes=[16, 32, 64],
        disable_pdl=True,
        disable_kvstore=True,
    )
    args.mapping.rank = 0
    model_config = ModelConfig(
        str(tmp_path),
        model_override_args="{}",
        dtype="bfloat16",
        server_args=args,
    )
    return ModelExecutorConfig.from_server_args(
        args,
        model_config,
        torch.nn.Identity(),
        max_req_pool_size=16,
        gpu_id=0,
        global_rank=0,
        prefix_granularity=128,
    )


@pytest.mark.parametrize(
    ("role", "attention_tp_size", "head_tp_size"),
    [
        ("decode", 1, None),
        ("decode", 8, None),
        ("decode", 1, 8),
        ("prefill", 8, None),
        ("null", 8, None),
    ],
)
@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.parametrize("disable_prefill_graph", [False, True])
@pytest.mark.parametrize("prefill_graph_max_tokens", [None, 64])
def test_engine_role_selects_warmup_and_prefill_buckets(
    tmp_path,
    role,
    attention_tp_size,
    head_tp_size,
    disabled,
    disable_prefill_graph,
    prefill_graph_max_tokens,
):
    config = _role_config(
        tmp_path,
        role=role,
        attention_tp_size=attention_tp_size,
        head_tp_size=head_tp_size,
        disabled=disabled,
        disable_prefill_graph=disable_prefill_graph,
        prefill_graph_max_tokens=prefill_graph_max_tokens,
    )
    assert config.attention_tp_size == attention_tp_size
    assert config.moe_tp_ep_size == 16
    assert config.data_parallel_size == 16 // attention_tp_size
    assert config.decode_only_attention is (role == "decode")
    assert config.prefill_only is (role == "prefill")
    assert config.disable_autotune is disabled
    if role == "decode":
        assert config.prefill_graph_max_tokens == 0
        assert get_prefill_token_buckets(config) == []
    else:
        assert config.prefill_graph_max_tokens == (
            128 if prefill_graph_max_tokens is None else prefill_graph_max_tokens
        )
        expected = [16, 32, 64]
        if prefill_graph_max_tokens is None:
            expected.append(128)
        assert get_prefill_token_buckets(config) == (
            [] if disable_prefill_graph else expected
        )


@dataclass
class _AutotuneConfig:
    """The ModelExecutorConfig fields ModelExecutor.autotune reads."""

    max_num_seqs: int = 8
    data_parallel_size: int = 1
    attention_tp_size: int = 1
    chunked_prefill_size: int = -1
    context_len: int = 4
    physical_context_len: int = 4
    world_size: int = 1
    world_group: tuple[int, ...] | None = (0,)
    global_rank: int = 0
    autotune_cache_key: dict | None = None
    pp_size: int = 1
    disable_autotune: bool = False
    model_is_mrope: bool = False
    prefill_only: bool = False
    decode_only_attention: bool = False
    query_shard_size: int = 1
    disable_prefill_graph: bool = False
    prefill_graph_max_tokens: int = 0
    prefill_graph_capture_sizes: list[int] | None = None


def _eager_extend_events(span, speculative):
    """The kernel platform's extra eager extends below ``span``."""
    return [
        event
        for n in executor_module.extra_warmup_forward_rows(span)
        for event in (("target", n), *([("draft_extend", n)] if speculative else []))
    ]


class _ModelRunnerDouble:
    def __init__(self, forward):
        self.forward = forward
        self.model = None


class _InputBuffersDouble:
    def __init__(
        self, *, input_ids_buf, positions_buf, max_bs, max_num_tokens, on_fill_dummy
    ):
        self.input_ids_buf = input_ids_buf
        self.positions_buf = positions_buf
        self.mrope_positions_buf = None
        self.max_bs = max_bs
        self.max_num_tokens = max_num_tokens
        self._on_fill_dummy = on_fill_dummy

    def fill_dummy_decode_buffers(self, *, batch_size, total_tokens):
        self._on_fill_dummy(batch_size=batch_size, total_tokens=total_tokens)


class _DummyBatch:
    def __init__(self, *, bs, query_shard):
        self.bs = bs
        self.query_shard = query_shard


class _PrefillGraphDouble:
    def __init__(self, make_dummy_batch):
        self.make_dummy_batch = make_dummy_batch


class _ForwardStepDouble:
    def __init__(
        self, *, warmup_decode_path=None, max_decode_bs=None, max_tokens_per_req=None
    ):
        self.warmup_decode_path = warmup_decode_path
        self.max_decode_bs = max_decode_bs
        self.max_tokens_per_req = max_tokens_per_req

    def capture_query_sizes(self):
        return ()


class _SamplingBackendDouble:
    """Default no-op prefill sampling warmup for CPU autotune doubles."""

    def warmup_prefill_sampling(self, logits):
        del logits


class _AutotuneExecutor:
    """The ModelExecutor state autotune() reads, without the GPU boot."""

    def __init__(
        self,
        *,
        config,
        forward,
        token_to_kv_pool,
        input_buffers,
        prefill_graph,
        forward_step,
        drafter,
        model_input_kwargs,
        events,
    ):
        self.config = config
        self.model_runner = _ModelRunnerDouble(forward)
        self.token_to_kv_pool = token_to_kv_pool
        self.input_buffers = input_buffers
        self.prefill_graph = prefill_graph
        self.forward_step = forward_step
        self.drafter = drafter
        self._model_input_kwargs_hook = model_input_kwargs
        self._events = events
        self.device = "cpu"
        # autotune() runs its dummy forwards on the serving stream.
        self.device_module = torch.get_device_module(self.device)
        self.execution_stream = self.device_module.Stream()
        # The stub gathers whole sampled rows, so autotune() runs no
        # vocab-shard warmup.
        self._samples_from_vocab_shard = False
        self._sampled_logits_dtype = None
        self.full_vocab_topk = None
        self.sampling_backend = _SamplingBackendDouble()

    # autotune() and warm_kernels() both run the real traversal.
    _warm_kernels = ModelExecutor._warm_kernels
    _warm_extend = ModelExecutor._warm_extend
    _warm_prompt_rounds = ModelExecutor._warm_prompt_rounds
    _forward_dummy_extend = ModelExecutor._forward_dummy_extend

    def _model_input_kwargs(self, num_tokens, bs, rows):
        return self._model_input_kwargs_hook(num_tokens, bs, rows)

    def _autotune_draft_experts(self, num_tokens):
        assert tuning_module.is_warming_up()
        self._events.append(("draft_experts", num_tokens))

    def _warmup_runtime_and_scheduler_kernels(self):
        assert tuning_module.is_warming_up()
        self._events.append(("runtime_kernels",))


class _DrafterDouble:
    """Records the startup's extend warmup (``BaseDrafter.warmup_extend``) and
    its rounds after dummy prompts; a real drafter needs a draft model and its
    runner."""

    def __init__(self, events, *, warms_prompt_rounds=False):
        self._events = events
        self.warms_prompt_rounds = warms_prompt_rounds

    def warmup_extend(self, num_tokens):
        assert tuning_module.is_warming_up()
        self._events.append(("draft_extend", num_tokens))

    def run(self, *, base_ctx, logits_output, output_tokens, accept_lengths):
        assert tuning_module.is_warming_up()
        assert not tuning_module.is_autotuning()
        assert output_tokens.shape == accept_lengths.shape == (base_ctx.bs,)
        rows = logits_output.hidden_states.flatten().tolist()
        self._events.append(("draft_after_prompts", base_ctx.bs, rows))


class _ProcessGroupManagerDouble:
    """Hands out a stand-in CPU group; a real gloo group needs torch.distributed."""

    def __init__(self, group):
        self._group = group
        self.requests = []

    def get_process_group(self, backend, world_group):
        self.requests.append((backend, world_group))
        return self._group


@pytest.mark.parametrize("max_decode_bs", [1, 8])
@pytest.mark.parametrize("attention_tp_size", [1, 2, 8])
@pytest.mark.parametrize("chunk_size", [-1, 16, 17])
@pytest.mark.parametrize("speculative", [False, True])
@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("prefill_only", [False, True])
def test_startup_uses_native_buckets_without_reading_capture_sizes(
    monkeypatch,
    tmp_path,
    chunk_size,
    speculative,
    disabled,
    failure,
    prefill_only,
    attention_tp_size,
    max_decode_bs,
):
    events = []
    metadata = []
    ngram_history = torch.ones(32, 2, 6, dtype=torch.int64)
    ngram_mask = torch.ones(32, dtype=torch.bool)

    def scrub(*, batch_size, total_tokens):
        assert (batch_size, total_tokens) == (8, 32)
        ngram_history.zero_()
        ngram_mask.zero_()
        events.append("scrub")

    def forward(**kwargs):
        n = kwargs["input_ids"].numel()
        assert torch.equal(kwargs["engram_hash_ids"], ngram_history[:n])
        assert torch.equal(kwargs["engram_token_mask"], ngram_mask[:n])
        assert not ngram_history.any() and not ngram_mask.any()
        assert not torch.is_grad_enabled()
        assert not torch.is_inference_mode_enabled()
        assert tuning_module.is_warming_up()
        assert tuning_module.is_autotuning() is (
            not disabled and tuning_module._autotuner is not None
        )
        events.append(("target", kwargs["input_ids"].numel()))
        metadata.append(torch.zeros(1))
        if failure:
            raise RuntimeError("profiling failed")
        return LogitsProcessorOutput(next_token_logits=None)

    def decode(*, batch_sizes, graph_phase):
        expected_bs = (
            min(attention_tp_size, max_decode_bs) if speculative else max_decode_bs
        )
        assert batch_sizes == (expected_bs,)
        assert tuning_module.is_autotuning() is (
            speculative and not disabled and tuning_module._autotuner is not None
        )
        assert graph_phase is False
        assert tuning_module.is_warming_up()
        events.append("decode")

    def prefill_batch(num_tokens, batch_size):
        assert batch_size == -(-num_tokens // 4)
        assert 0 < batch_size <= 8
        return _DummyBatch(bs=batch_size, query_shard=None)

    executor = _AutotuneExecutor(
        config=_AutotuneConfig(
            chunked_prefill_size=chunk_size,
            attention_tp_size=attention_tp_size,
            autotune_cache_key={},
            disable_autotune=disabled,
            prefill_only=prefill_only,
        ),
        forward=forward,
        token_to_kv_pool=None,
        input_buffers=_InputBuffersDouble(
            input_ids_buf=torch.ones(32),
            positions_buf=torch.arange(32),
            max_bs=8,
            max_num_tokens=32,
            on_fill_dummy=scrub,
        ),
        prefill_graph=_PrefillGraphDouble(make_dummy_batch=prefill_batch),
        # Deliberately no capture_bs or graph-enabled flag: neither controls tuning.
        forward_step=_ForwardStepDouble(
            warmup_decode_path=decode, max_decode_bs=max_decode_bs
        ),
        drafter=_DrafterDouble(events) if speculative else None,
        model_input_kwargs=lambda n, bs, rows: {
            "engram_hash_ids": ngram_history[rows],
            "engram_token_mask": ngram_mask[rows],
        },
        events=events,
    )
    # The cache round-trips through a tmp file; every other tuning helper runs
    # for real behind a recording tap.
    monkeypatch.setattr(
        executor_module, "autotune_cache_path", lambda key: str(tmp_path / "cache.json")
    )
    _tap(
        monkeypatch,
        executor_module,
        "load_autotune_cache",
        lambda *args: events.append("load"),
    )
    _tap(
        monkeypatch,
        executor_module,
        "save_autotune_cache",
        lambda *args: events.append("save"),
    )
    _tap(
        monkeypatch,
        executor_module,
        "set_autotune_process_group",
        lambda group: events.append(("group", group)),
    )
    if failure:
        with pytest.raises(RuntimeError, match="profiling failed"):
            ModelExecutor.autotune(executor, keep_loaded_tactics=False)
        assert events == [
            "load",
            ("group", None),
            "scrub",
            ("target", (32 if chunk_size < 0 else chunk_size)),
            ("group", None),
        ]
    else:
        ModelExecutor.autotune(executor, keep_loaded_tactics=False)
        assert events == [
            "load",
            ("group", None),
            "scrub",
            ("target", (32 if chunk_size < 0 else chunk_size)),
            *(
                [
                    ("draft_extend", (32 if chunk_size < 0 else chunk_size)),
                    ("draft_experts", (32 if chunk_size < 0 else chunk_size)),
                ]
                if speculative
                else []
            ),
            *_eager_extend_events(32 if chunk_size < 0 else chunk_size, speculative),
            *(["decode"] if not prefill_only else []),
            ("runtime_kernels",),
            ("group", None),
            *(["save"] if not disabled else []),
        ]
    assert not tuning_module.is_warming_up()
    assert not tuning_module.is_autotuning()
    for tensor in metadata:
        tensor.fill_(1)  # Capture must be able to mutate warmup metadata later.


@pytest.mark.parametrize("prefill_graph_max_tokens", [0, 64])
def test_rewarm_after_a_rebind_compiles_but_tunes_nothing(
    monkeypatch, tmp_path, prefill_graph_max_tokens
):
    # The post-rebind warm-up runs the same forwards under kernel warmup, but
    # with profiling off and no cache load or save, so it allocates no tuning
    # workspace outside the rebind's reserve.
    events = []

    def forward(**kwargs):
        assert tuning_module.is_warming_up()
        assert not tuning_module.is_autotuning()
        events.append(("target", kwargs["input_ids"].numel()))
        return LogitsProcessorOutput(next_token_logits=None)

    def draft(*, batch_sizes, graph_phase):
        assert tuning_module.is_warming_up()
        assert not tuning_module.is_autotuning()
        events.append("draft")

    class ExtraExtends:
        def extra_extend_warmup_rows(self, max_rows, kv_dtype):
            assert (max_rows, kv_dtype) == (16, torch.float8_e4m3fn)
            return (12, 6)

    executor = _AutotuneExecutor(
        config=_AutotuneConfig(
            chunked_prefill_size=16,
            attention_tp_size=1,
            autotune_cache_key={},
            disable_autotune=False,
            prefill_only=False,
            prefill_graph_max_tokens=prefill_graph_max_tokens,
        ),
        forward=forward,
        token_to_kv_pool=torch.empty(0, dtype=torch.float8_e4m3fn),
        input_buffers=_InputBuffersDouble(
            input_ids_buf=torch.ones(32),
            positions_buf=torch.arange(32),
            max_bs=8,
            max_num_tokens=32,
            on_fill_dummy=lambda **_: events.append("scrub"),
        ),
        prefill_graph=_PrefillGraphDouble(
            make_dummy_batch=lambda n, bs: _DummyBatch(bs=bs, query_shard=None)
        ),
        forward_step=_ForwardStepDouble(warmup_decode_path=draft, max_decode_bs=8),
        drafter=_DrafterDouble(events),
        model_input_kwargs=lambda n, bs, rows: {},
        events=events,
    )
    monkeypatch.setattr(
        executor_module, "autotune_cache_path", lambda key: str(tmp_path / "cache.json")
    )
    _tap(
        monkeypatch,
        executor_module,
        "load_autotune_cache",
        lambda *args: events.append("load"),
    )
    _tap(
        monkeypatch,
        executor_module,
        "save_autotune_cache",
        lambda *args: events.append("save"),
    )
    executor.model_runner.model = ExtraExtends()
    ModelExecutor.warm_kernels(executor)
    assert events == [
        "scrub",
        ("target", 16),
        ("draft_extend", 16),
        ("target", 12),
        ("draft_extend", 12),
        ("target", 6),
        ("draft_extend", 6),
        ("draft_experts", 16),
        *([] if prefill_graph_max_tokens else _eager_extend_events(16, True)),
        "draft",
        ("runtime_kernels",),
    ]
    assert not tuning_module.is_warming_up()


def test_startup_drafts_after_prompts_at_and_above_every_graph_size(monkeypatch):
    """A drafter whose rounds after a prompt run steps of their own gets one
    such round for each request count of the decode graphs and for one request
    more, up to the requests the cache holds, over one target forward. None of
    them tunes: fewer requests than ranks can leave a peer without rows."""
    events = []

    def forward(**kwargs):
        rows = kwargs["input_ids"].numel()
        events.append(("target", rows))
        return LogitsProcessorOutput(
            next_token_logits=None, hidden_states=torch.arange(rows)[:, None]
        )

    def dummy_prompts(num_tokens, bs, draft_attn_backend):
        assert (num_tokens, draft_attn_backend) == (bs, "draft backend")
        events.append(("prompts", bs))
        return _DummyBatch(bs=bs, query_shard=None)

    prefill_graph = _PrefillGraphDouble(
        make_dummy_batch=lambda n, bs: _DummyBatch(bs=bs, query_shard=None)
    )
    prefill_graph.make_dummy_draft_batch = dummy_prompts
    prefill_graph.max_dummy_requests = lambda: 6
    forward_step = _ForwardStepDouble(
        warmup_decode_path=lambda **_: events.append("decode"), max_decode_bs=8
    )
    forward_step.capture_bs = [1, 4, 8]
    input_buffers = _InputBuffersDouble(
        input_ids_buf=torch.ones(32),
        positions_buf=torch.arange(32),
        max_bs=8,
        max_num_tokens=32,
        on_fill_dummy=lambda **_: None,
    )
    # A served batch marks the row that takes the sampled token.
    input_buffers.shifted_prefill_ids_buf = torch.full((32,), -1)
    executor = _AutotuneExecutor(
        config=_AutotuneConfig(
            chunked_prefill_size=16,
            attention_tp_size=8,
            autotune_cache_key=None,
            disable_autotune=False,
            prefill_only=False,
            prefill_graph_max_tokens=64,
        ),
        forward=forward,
        token_to_kv_pool=None,
        input_buffers=input_buffers,
        prefill_graph=prefill_graph,
        forward_step=forward_step,
        drafter=_DrafterDouble(events, warms_prompt_rounds=True),
        model_input_kwargs=lambda n, bs, rows: {},
        events=events,
    )
    executor.draft_attn_backend = "draft backend"
    ModelExecutor.autotune(executor, keep_loaded_tactics=True)
    expected = ["decode"]
    for bs in (6, 5, 4, 2, 1):
        expected.append(("prompts", bs))
        if bs == 6:
            expected.append(("target", bs))
        expected.append(("draft_after_prompts", bs, list(range(bs))))
    assert events[events.index("decode") :] == [*expected, ("runtime_kernels",)]
    assert input_buffers.shifted_prefill_ids_buf[:7].tolist() == [1] * 6 + [-1]


def test_a_query_sharding_engine_tunes_on_the_shards_rows(monkeypatch):
    """The dummy extend carries the engine's shard plan (make_dummy_batch),
    and the target forward sees this rank's rows of the span -- ids,
    positions and the per-row model inputs -- as a real sharded extend does."""
    plan = QueryShardPlan.from_forward(
        total_tokens=16, input_lengths=[4, 4, 4, 4], size=4, rank=2, device="cpu"
    )
    # Every request is four rows, one per rotated zigzag segment:
    # rank 2 computes rows 2, 5, 8, and 15 across the four requests.
    assert plan.local_row_ids.tolist() == [2, 5, 8, 15]
    seen = {}
    events = []
    group = object()  # Stands in for the gloo CPU group.
    pg_manager = _ProcessGroupManagerDouble(group)

    def forward(**kwargs):
        seen.update(kwargs)
        return LogitsProcessorOutput(next_token_logits=None)

    executor = _AutotuneExecutor(
        config=_AutotuneConfig(
            chunked_prefill_size=16,
            world_size=4,
            world_group=(0, 1, 2, 3),
            global_rank=2,
            prefill_only=True,
            query_shard_size=4,
        ),
        forward=forward,
        token_to_kv_pool=None,
        input_buffers=_InputBuffersDouble(
            input_ids_buf=torch.arange(32),
            positions_buf=torch.arange(32) * 10,
            max_bs=8,
            max_num_tokens=32,
            on_fill_dummy=lambda **kwargs: None,
        ),
        prefill_graph=_PrefillGraphDouble(
            make_dummy_batch=lambda n, bs: _DummyBatch(bs=bs, query_shard=plan)
        ),
        forward_step=_ForwardStepDouble(),
        drafter=None,
        model_input_kwargs=lambda n, bs, rows: {"rows": rows, "span": n},
        events=events,
    )
    monkeypatch.setattr(executor_module, "pg_manager", pg_manager)
    # The group is a stand-in, so the tuning collectives it would drive are
    # recorded rather than run; the tuning window itself stays real.
    monkeypatch.setattr(
        executor_module,
        "set_autotune_process_group",
        lambda group: events.append(("group", group)),
    )
    monkeypatch.setattr(
        executor_module,
        "load_autotune_cache",
        lambda path, group, owner: events.append(("load", path, group, owner)),
    )
    monkeypatch.setattr(
        executor_module,
        "save_autotune_cache",
        lambda path, group, owner: events.append(("save", path, group, owner)),
    )
    _tap(monkeypatch, executor_module, "autotune", lambda *args, **kwargs: None)
    ModelExecutor.autotune(executor, keep_loaded_tactics=False)
    assert seen["input_ids"].tolist() == [2, 5, 8, 15]
    assert seen["positions"].tolist() == [20, 50, 80, 150]
    assert seen["rows"].tolist() == [2, 5, 8, 15] and seen["span"] == 16
    assert pg_manager.requests == [("gloo", (0, 1, 2, 3))]
    assert events == [
        ("load", None, group, 0),
        ("group", group),
        ("runtime_kernels",),
        ("group", None),
        ("save", None, group, 0),
    ]


@pytest.mark.parametrize("speculative", [False, True])
@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize(
    ("attention_tp_size", "head_tp_size"), [(1, None), (8, None), (1, 8)]
)
def test_decode_only_attention_tunes_on_a_decode_step(
    monkeypatch,
    tmp_path,
    speculative,
    disabled,
    failure,
    attention_tp_size,
    head_tp_size,
):
    """A Decode worker serves decode rows only: no extend dummy is built; the
    traversal is one decode step at the largest batch, draft experts included."""
    events = []

    def forward(**kwargs):
        raise AssertionError("no extend forward on a decode-only layout")

    def warmup(*, batch_sizes, graph_phase):
        assert batch_sizes == (8,)
        assert graph_phase is False
        assert tuning_module.is_warming_up()
        assert tuning_module.is_autotuning() is (
            not disabled and tuning_module._autotuner is not None
        )
        events.append("decode")
        if failure:
            raise RuntimeError("decode warmup failed")

    def prefill_batch(num_tokens, batch_size):
        raise AssertionError("no extend dummy batch on a decode-only layout")

    def no_extend_inputs(num_tokens, bs, rows):
        raise AssertionError("no extend inputs on a decode-only layout")

    executor = _AutotuneExecutor(
        config=_role_config(
            tmp_path,
            role="decode",
            attention_tp_size=attention_tp_size,
            head_tp_size=head_tp_size,
            disabled=disabled,
            disable_prefill_graph=False,
            prefill_graph_max_tokens=64,
        ),
        forward=forward,
        token_to_kv_pool=None,
        input_buffers=_InputBuffersDouble(
            input_ids_buf=torch.ones(32),
            positions_buf=torch.arange(32),
            max_bs=8,
            max_num_tokens=32,
            on_fill_dummy=lambda **kwargs: events.append("scrub"),
        ),
        prefill_graph=_PrefillGraphDouble(make_dummy_batch=prefill_batch),
        forward_step=_ForwardStepDouble(
            warmup_decode_path=warmup, max_decode_bs=8, max_tokens_per_req=3
        ),
        drafter=_DrafterDouble(events) if speculative else None,
        model_input_kwargs=no_extend_inputs,
        events=events,
    )
    # No distributed group is initialized in these CPU-side policy tests.
    monkeypatch.setattr(executor_module, "pg_manager", _ProcessGroupManagerDouble(None))
    monkeypatch.setattr(
        executor_module, "autotune_cache_path", lambda key: str(tmp_path / "cache.json")
    )
    max_tokens = []
    _tap(
        monkeypatch,
        executor_module,
        "set_autotune_max_num_tokens",
        lambda num_tokens: max_tokens.append(num_tokens),
    )
    _tap(
        monkeypatch,
        executor_module,
        "set_autotune_process_group",
        lambda group: events.append(("group", group)),
    )
    _tap(
        monkeypatch,
        executor_module,
        "load_autotune_cache",
        lambda *args: events.append("load"),
    )
    _tap(
        monkeypatch,
        executor_module,
        "save_autotune_cache",
        lambda *args: events.append("save"),
    )
    if failure:
        with pytest.raises(RuntimeError, match="decode warmup failed"):
            ModelExecutor.autotune(executor, keep_loaded_tactics=False)
    else:
        ModelExecutor.autotune(executor, keep_loaded_tactics=False)
    assert max_tokens == [8 * 3]
    assert events == [
        "load",
        ("group", None),
        "scrub",
        *([("draft_experts", 24)] if speculative else []),
        "decode",
        *([] if failure else [("runtime_kernels",)]),
        ("group", None),
        *(["save"] if not disabled and not failure else []),
    ]
    assert not tuning_module.is_warming_up()
    assert not tuning_module.is_autotuning()


@pytest.mark.parametrize("disabled", [False, True])
def test_pipeline_parallelism_does_not_run_unsupported_dummy_forward(
    disabled,
):
    def unexpected_forward(**kwargs):
        raise AssertionError("pipeline stages need transfers before a forward")

    def unexpected_scrub(**kwargs):
        raise AssertionError("pipeline stages must not prepare a dummy forward")

    executor = _AutotuneExecutor(
        config=_AutotuneConfig(pp_size=2, disable_autotune=disabled),
        forward=unexpected_forward,
        token_to_kv_pool=None,
        input_buffers=_InputBuffersDouble(
            input_ids_buf=torch.ones(32),
            positions_buf=torch.arange(32),
            max_bs=8,
            max_num_tokens=32,
            on_fill_dummy=unexpected_scrub,
        ),
        prefill_graph=_PrefillGraphDouble(make_dummy_batch=unexpected_forward),
        forward_step=_ForwardStepDouble(),
        drafter=None,
        model_input_kwargs=unexpected_forward,
        events=[],
    )
    ModelExecutor.autotune(executor, keep_loaded_tactics=False)
    assert not tuning_module.is_warming_up()


# ---------------------------------------------------------------------------
# ModelExecutor.capture_graphs doubles
# ---------------------------------------------------------------------------


class _DecodeCaptureDouble:
    def __init__(self, *, disable, stream, on_capture):
        self.disable = disable
        self.stream = stream
        self._on_capture = on_capture

    def capture(self, *, entries, observer):
        self._on_capture()


class _PrefillCaptureDouble:
    capture_buckets = [16]
    num_warmup = 1

    def __init__(self, *, disable, on_capture):
        self.disable = disable
        self._on_capture = on_capture

    def capture(self, runner, *, entries, observer, prefill_archive):
        self._on_capture(runner)

    def captured_hidden_spec(self):
        return 8, torch.float32


class _DrafterCaptureDouble:
    """A drafter with a prefill graph of its own (``captures_prefill_graph``)
    or with extend graphs (``extend_graph_plan``)."""

    def __init__(self, *, extend_graphs, on_capture):
        self.captures_prefill_graph = not extend_graphs
        self._extend_graphs = extend_graphs
        self._on_capture = on_capture

    def capture_prefill_graph(self, stream, observer):
        self._on_capture(stream)

    def extend_graph_plan(self, token_buckets):
        if not self._extend_graphs:
            return {}
        return {"prefill:drafter-kv": [(max(token_buckets), 1)]}

    def capture_extend_graphs(self, capture, *, observer):
        self._on_capture(capture.stream)


class _ObserverDouble:
    def measure(self, name):
        return nullcontext()


@dataclass
class _CaptureConfig:
    """The ModelExecutorConfig field capture_graphs() reads."""

    enable_cudagraph_gc: bool


class _CaptureExecutor:
    """The ModelExecutor state capture_graphs() reads, without the GPU boot."""

    # Which drafter graphs a boot records is the executor's own logic.
    captures_drafter_prefill_graph = ModelExecutor.captures_drafter_prefill_graph
    _drafter_extend_plan = ModelExecutor._drafter_extend_plan
    drafter_extend_ladders = ModelExecutor.drafter_extend_ladders
    _prepare_drafter_capture_batch = ModelExecutor._prepare_drafter_capture_batch

    def __init__(self, *, forward_step, prefill_graph, drafter, enable_cudagraph_gc):
        self.config = _CaptureConfig(enable_cudagraph_gc=enable_cudagraph_gc)
        self.device = "cpu"
        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
            False, device=self.device
        )
        self.forward_step = forward_step
        self.prefill_graph = prefill_graph
        self.drafter = drafter
        self.draft_attn_backend = None


@pytest.mark.parametrize("decode_disabled", [False, True])
@pytest.mark.parametrize("prefill_disabled", [False, True])
@pytest.mark.parametrize("drafter_graphs", [None, "own", "extend"])
def test_capture_lifecycle_preserves_main_order(
    decode_disabled, prefill_disabled, drafter_graphs
):
    events = []
    reset_workspace_pools()
    pool = workspace_pool("cpu")
    assert not pool._frozen

    def capture_decode():
        assert pool._frozen, "decode capture ran before the workspace freeze"
        events.append("decode")

    step = _DecodeCaptureDouble(
        disable=decode_disabled, stream=object(), on_capture=capture_decode
    )

    def capture_prefill(runner):
        assert runner is step
        assert pool._frozen, "prefill capture ran before the workspace freeze"
        events.append("prefill")

    def capture_draft(stream):
        assert stream is step.stream
        assert pool._frozen, "draft capture ran before the workspace freeze"
        events.append("draft")

    executor = _CaptureExecutor(
        forward_step=step,
        prefill_graph=_PrefillCaptureDouble(
            disable=prefill_disabled, on_capture=capture_prefill
        ),
        drafter=(
            None
            if drafter_graphs is None
            else _DrafterCaptureDouble(
                extend_graphs=drafter_graphs == "extend", on_capture=capture_draft
            )
        ),
        enable_cudagraph_gc=False,
    )
    ModelExecutor.capture_graphs(
        executor,
        entries=None,
        observer=_ObserverDouble(),
    )
    assert pool._frozen
    assert events == [
        *([] if decode_disabled else ["decode"]),
        *([] if prefill_disabled else ["prefill"]),
        *(["draft"] if not prefill_disabled and drafter_graphs is not None else []),
    ]
    reset_workspace_pools()


@pytest.fixture
def unfrozen_heap() -> Iterator[int]:
    """Yield the freeze count of a heap nothing froze, with fresh workspace pools."""
    gc.unfreeze()
    # A collection parks CPython's immortal objects in the permanent generation.
    gc.collect()
    reset_workspace_pools()
    yield gc.get_freeze_count()
    reset_workspace_pools()


def _record_gc_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    for name, real in (
        ("collect", gc.collect),
        ("freeze", gc.freeze),
        ("unfreeze", gc.unfreeze),
    ):

        def record(
            *args: int, name: str = name, real: Callable[..., object] = real
        ) -> object:
            calls.append(name)
            return real(*args)

        monkeypatch.setattr(gc, name, record)
    return calls


def _capture_executor(
    capture: Callable[[str], Callable[..., None]],
    *,
    decode_disabled: bool,
    prefill_disabled: bool,
    drafter_graphs: Literal["own", "extend"],
    enable_cudagraph_gc: bool,
) -> _CaptureExecutor:
    return _CaptureExecutor(
        forward_step=_DecodeCaptureDouble(
            disable=decode_disabled, stream=object(), on_capture=capture("decode")
        ),
        prefill_graph=_PrefillCaptureDouble(
            disable=prefill_disabled, on_capture=capture("prefill")
        ),
        drafter=_DrafterCaptureDouble(
            extend_graphs=drafter_graphs == "extend", on_capture=capture("draft")
        ),
        enable_cudagraph_gc=enable_cudagraph_gc,
    )


@pytest.mark.parametrize("enable_cudagraph_gc", [False, True])
@pytest.mark.parametrize("decode_disabled", [False, True])
@pytest.mark.parametrize("prefill_disabled", [False, True])
@pytest.mark.parametrize("drafter_graphs", ["own", "extend"])
def test_capture_freezes_the_heap_once_around_every_capture(
    monkeypatch: pytest.MonkeyPatch,
    unfrozen_heap: int,
    enable_cudagraph_gc: bool,
    decode_disabled: bool,
    prefill_disabled: bool,
    drafter_graphs: Literal["own", "extend"],
) -> None:
    """One freeze spans the decode, prefill and drafter captures unless
    --enable-cudagraph-gc, and a boot that captures nothing collects nothing."""
    frozen: dict[str, bool] = {}

    def capture(name: str) -> Callable[..., None]:
        def run(*_args: object) -> None:
            frozen[name] = gc.get_freeze_count() > unfrozen_heap

        return run

    executor = _capture_executor(
        capture,
        decode_disabled=decode_disabled,
        prefill_disabled=prefill_disabled,
        drafter_graphs=drafter_graphs,
        enable_cudagraph_gc=enable_cudagraph_gc,
    )
    calls = _record_gc_calls(monkeypatch)
    ModelExecutor.capture_graphs(executor, entries=None, observer=_ObserverDouble())

    captured = [
        *([] if decode_disabled else ["decode"]),
        *([] if prefill_disabled else ["prefill", "draft"]),
    ]
    assert frozen == {name: not enable_cudagraph_gc for name in captured}
    if not captured:
        assert calls == []
    elif enable_cudagraph_gc:
        assert calls == ["collect"]
    else:
        assert calls == ["collect", "freeze", "unfreeze", "collect"]
    assert gc.get_freeze_count() == unfrozen_heap


@pytest.mark.parametrize(
    ("failing", "drafter_graphs"),
    [("decode", "own"), ("prefill", "own"), ("draft", "own"), ("draft", "extend")],
)
def test_a_failed_capture_leaves_the_heap_unfrozen(
    unfrozen_heap: int, failing: str, drafter_graphs: Literal["own", "extend"]
) -> None:
    frozen: list[bool] = []

    def capture(name: str) -> Callable[..., None]:
        def run(*_args: object) -> None:
            frozen.append(gc.get_freeze_count() > unfrozen_heap)
            if name == failing:
                raise RuntimeError(f"{name} capture failed")

        return run

    executor = _capture_executor(
        capture,
        decode_disabled=False,
        prefill_disabled=False,
        drafter_graphs=drafter_graphs,
        enable_cudagraph_gc=False,
    )
    with pytest.raises(RuntimeError, match=f"{failing} capture failed"):
        ModelExecutor.capture_graphs(executor, entries=None, observer=_ObserverDouble())
    assert frozen and all(frozen)
    assert gc.get_freeze_count() == unfrozen_heap


# ---------------------------------------------------------------------------
# _autotune_cache_key
# ---------------------------------------------------------------------------


@dataclass
class _HfConfigDouble:
    architectures: list[str]


@dataclass
class _ModelConfigDouble:
    """The ModelConfig fields _autotune_cache_key reads.

    Stays a double: a real ModelConfig resolves the HF config of its model
    path (filesystem/network probing), so it cannot be built around a
    synthetic model in a unit test.
    """

    model_path: str
    revision: str | None
    hf_config: _HfConfigDouble
    quantization: str | None


class _VendorPlatform:
    """The test host's platform reporting another GPU vendor: server
    arguments read other platform facts as well."""

    def __init__(self, real, *, is_nvidia):
        self._real = real
        self.is_nvidia = is_nvidia

    def __getattr__(self, name):
        return getattr(self._real, name)


def _on_vendor(monkeypatch, *, is_nvidia):
    real = server_args_module.current_platform()
    monkeypatch.setattr(
        server_args_module,
        "current_platform",
        lambda: _VendorPlatform(real, is_nvidia=is_nvidia),
    )


@pytest.mark.parametrize("tp,dp,max_num_seqs", [(8, 1, 4), (2, 4, 4), (2, 4, 7)])
@pytest.mark.parametrize("disable_autotune", [False, True])
@pytest.mark.parametrize("role", ["null", "decode"])
def test_speculative_warmup_rejects_capacity_below_attention_tp_on_nvidia(
    monkeypatch, tp, dp, max_num_seqs, disable_autotune, role
):
    _on_vendor(monkeypatch, is_nvidia=True)
    with pytest.raises(ValueError, match=f"Set --max-num-seqs to at least {tp * dp}"):
        ServerArgs(
            model="x",
            dtype="bfloat16",
            world_size=tp * dp,
            attn_tp_size=tp,
            data_parallel_size=dp,
            ep_size=tp * dp,
            max_num_seqs=max_num_seqs,
            speculative_algorithm="MTP",
            disable_autotune=disable_autotune,
            disaggregation_mode=role,
        )


@pytest.mark.parametrize(
    "tp,dp,max_num_seqs,is_nvidia",
    [
        (8, 1, 8, True),
        (2, 4, 8, True),
        (2, 4, 9, True),
        (1, 8, 8, True),
        # Without FlashInfer's lockstep tuning, any cap is kept.
        (8, 1, 1, False),
        (8, 1, 4, False),
        (2, 4, 4, False),
        (2, 4, 7, False),
    ],
)
def test_speculative_warmup_accepts_capacity(
    monkeypatch, tp, dp, max_num_seqs, is_nvidia
):
    _on_vendor(monkeypatch, is_nvidia=is_nvidia)
    args = ServerArgs(
        model="x",
        dtype="bfloat16",
        world_size=tp * dp,
        attn_tp_size=tp,
        data_parallel_size=dp,
        ep_size=tp * dp,
        max_num_seqs=max_num_seqs,
        speculative_algorithm="MTP",
    )
    assert args.max_num_seqs == max_num_seqs


@pytest.mark.parametrize("algorithm,role", [(None, "null"), ("MTP", "prefill")])
def test_small_capacity_without_draft_decode_warmup_is_preserved(algorithm, role):
    args = ServerArgs(
        model="x",
        dtype="bfloat16",
        attn_tp_size=8,
        max_num_seqs=4,
        speculative_algorithm=algorithm,
        disaggregation_mode=role,
    )
    assert args.max_num_seqs == 4


def test_pipeline_stages_share_shape_keyed_cache_identity():
    # Real args: attn_tp_size=2 infers world_size=2 and resolves dense/moe/
    # linear-attention widths to the same 2 with moe ep/dp and pp at 1.
    args = ServerArgs(model="x", dtype="bfloat16", attn_tp_size=2)
    args.mapping.rank = 0
    model = _ModelConfigDouble(
        model_path="model",
        revision=None,
        hf_config=_HfConfigDouble(architectures=["Model"]),
        quantization=None,
    )
    cache_key = executor_module._autotune_cache_key
    full_model = cache_key(args, model)
    args.mapping.pp_size = 2
    assert cache_key(args, model) == full_model
    args.disaggregation_mode = "prefill"
    prefill = cache_key(args, model)
    args.disaggregation_mode = "decode"
    assert cache_key(args, model) != prefill
    args.disaggregation_mode = "null"
    args.mapping.moe.ep_size = 2
    assert cache_key(args, model) != full_model
    args.numerics = "rl-bitwise"
    assert cache_key(args, model) is None


# ---------------------------------------------------------------------------
# FlashInfer MXFP4 SiTU MoE doubles (registered on NVIDIA only)
# ---------------------------------------------------------------------------

_SITU_APPLY_NAME = "flashinfer_trtllm_mxfp4_situ_moe_apply"
_situ_apply = getattr(mxfp4_module, _SITU_APPLY_NAME, None)
requires_situ_apply = pytest.mark.skipif(
    _situ_apply is None,
    reason="FlashInfer MXFP4 SiTU kernels register on NVIDIA only",
)


def _pin_situ_selection(monkeypatch):
    """Route moe plan/apply selection to the real SiTU apply kernel."""
    selected = SelectedKernel(name=_SITU_APPLY_NAME, impl=_situ_apply)
    monkeypatch.setattr(moe_module, "select_kernel", lambda *args, **kwargs: selected)


class _SituLaunchDouble:
    """Stands in for the TRT-LLM MXFP4 SiTU CUDA launch; records each variant."""

    def __init__(self, calls, fail):
        self.calls = calls
        self.fail = fail
        self.prepared_x = None
        self.prepared_scales = None

    def __call__(
        self,
        *,
        w,
        router_logits,
        topk_weights,
        topk_ids,
        x,
        hidden_states_scale,
        output,
        enable_pdl,
        do_finalize,
        routing_metadata,
    ):
        assert routing_metadata is None
        assert x is self.prepared_x
        assert hidden_states_scale.data_ptr() == self.prepared_scales.data_ptr()
        mode = "kernel_routing" if topk_ids is None else "precomputed_topk"
        self.calls.append((mode, do_finalize, output))
        if self.fail:
            raise RuntimeError("profiling failed")
        # Only the ordinary apply call may write the model's persistent buffer.
        if output is not None:
            output.fill_(10 if mode == "kernel_routing" else 20)
            return output
        if topk_ids is not None:
            assert topk_ids.shape == topk_weights.shape == (x.shape[0], w.top_k)
            assert topk_ids.min() >= 0 and topk_ids.max() < w.num_experts
        return (
            torch.full(x.shape, 30, dtype=torch.bfloat16),
            torch.ones(x.shape[0], w.top_k, dtype=torch.bfloat16),
            torch.arange(x.shape[0], dtype=torch.int32),
        )


class _Mxfp8QuantizeDouble:
    """Stands in for FlashInfer's mxfp8_quantize; keeps real tensors."""

    def __init__(self, launch):
        self.calls = 0
        self._launch = launch

    def __call__(self, x, is_sf_swizzled_layout, *, enable_pdl, alignment, backend):
        assert x.shape[-1] == alignment == 8
        assert torch.count_nonzero(x[:, 6:]) == 0
        self.calls += 1
        self._launch.prepared_x = x.clone()
        self._launch.prepared_scales = torch.ones(x.shape[0], 1, dtype=torch.uint8)
        return self._launch.prepared_x, self._launch.prepared_scales


def _situ_backend(monkeypatch, calls, fail, tuning):
    launch = _SituLaunchDouble(calls, fail)
    quantizer = _Mxfp8QuantizeDouble(launch)
    monkeypatch.setattr(mxfp4_module, "_call_mxfp4_situ_moe", launch)
    monkeypatch.setattr(mxfp4_module, "mxfp8_quantize", quantizer)
    monkeypatch.setattr(mxfp4_module, "is_autotuning", lambda: tuning)
    # The doubles keep routing inside the launch, as FlashInfer does without a tile.
    monkeypatch.setattr(mxfp4_module, "_mxfp4_routing_slot", lambda *args: None)
    return quantizer


class _SituWeightsDouble:
    """The weight-module attributes the SiTU apply path reads."""

    def __init__(
        self,
        *,
        hidden_size_padded,
        hidden_size_original,
        top_k=2,
        num_experts=4,
    ):
        self.hidden_size_padded = hidden_size_padded
        self.hidden_size_original = hidden_size_original
        self.w2_weight_scale = torch.empty(num_experts, hidden_size_padded)
        self.top_k = top_k
        self.num_experts = num_experts


def _situ_plan(routing_mode):
    return moe_module.moe_plan(
        weight_dtype="mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        requires_deferred_finalize=False,
        routing_mode=routing_mode,
        a2a_backend=None,
        ep_size=1,
        ispp=128,
        hidden=6,
        fp8_scale_block_shape=None,
        internal_activation_dtype="fp8",
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        with_bias=False,
        process_group=None,
        deepep_mode=None,
        deepep_low_latency_max_num_tokens_per_gpu=None,
        solution=None,
    )


@requires_situ_apply
@pytest.mark.parametrize("tuning", [False, True])
@pytest.mark.parametrize("do_finalize", [False, True])
@pytest.mark.parametrize("routing", ["kernel_routing", "precomputed_topk", "topk_only"])
def test_moe_profiles_on_scratch_and_runs_normal_apply_once(
    monkeypatch, tuning, do_finalize, routing
):
    calls = []
    quantizer = _situ_backend(monkeypatch, calls, False, tuning)
    _pin_situ_selection(monkeypatch)
    plan = _situ_plan("precomputed_topk" if routing == "topk_only" else None)
    assert plan["apply_kernel_name"] == _SITU_APPLY_NAME
    assert plan["support_routing"] and plan["supports_precomputed_topk"]
    assert plan["supports_deferred_finalize"]
    x = torch.randn(3, 6, dtype=torch.bfloat16)
    logits = None if routing == "topk_only" else torch.randn(3, 4)
    ids = (
        None
        if routing == "kernel_routing"
        else torch.tensor([[0, 1]] * 3, dtype=torch.int32)
    )
    weights = None if ids is None else torch.full((3, 2), 0.5, dtype=torch.bfloat16)
    inputs = [t for t in (x, logits, ids, weights) if t is not None]
    before = [t.clone() for t in inputs]
    out = torch.full((3, 8), -1, dtype=torch.bfloat16)
    w = _SituWeightsDouble(hidden_size_padded=8, hidden_size_original=6)
    result = moe_module.moe_apply(
        plan=plan,
        x=x,
        w=w,
        router_logits=logits,
        topk_weights=weights,
        topk_ids=ids,
        num_tokens_global=3,
        max_num_tokens_per_gpu=3,
        do_finalize=do_finalize,
        low_latency=False,
        overlap_fn=None,
        shared_input=None,
        shared_weight=None,
        shared_out=None,
        out=out if do_finalize else None,
        routing_staged=False,
    )
    actual = ("kernel_routing" if ids is None else "precomputed_topk", do_finalize)
    modes = (
        ("precomputed_topk",)
        if logits is None
        else ("kernel_routing", "precomputed_topk")
    )
    variants = {(r, f) for r in modes for f in (False, True)}
    assert {(r, f) for r, f, _ in calls} == (variants if tuning else {actual})
    assert len(calls) == (len(variants) if tuning else 1)
    assert calls[-1][:2] == actual
    assert quantizer.calls == 1
    for _, _, scratch in calls[:-1]:
        assert scratch is None or scratch.data_ptr() != out.data_ptr()
    if do_finalize:
        assert calls[-1][2] is out
        torch.testing.assert_close(result, out[:, :6])
    else:
        assert isinstance(result, tuple) and len(result) == 3
        assert torch.all(result[0] == 30)
        assert torch.all(out == -1)
    for tensor, original in zip(inputs, before):
        torch.testing.assert_close(tensor, original)


@requires_situ_apply
@pytest.mark.parametrize("case", ["empty", "no_router", "missing_weights"])
def test_situ_profiling_validates_inputs_before_launch(monkeypatch, case):
    calls = []
    quantizer = _situ_backend(monkeypatch, calls, False, True)
    plan = {}
    context = nullcontext() if case == "empty" else pytest.raises(ValueError)
    with context:
        _situ_apply(
            plan=plan,
            x=torch.empty(0 if case == "empty" else 3, 6, dtype=torch.bfloat16),
            w=_SituWeightsDouble(hidden_size_padded=8, hidden_size_original=8),
            router_logits=None if case == "no_router" else torch.ones(3, 4),
            topk_weights=None,
            topk_ids=(
                torch.zeros(3, 2, dtype=torch.int32)
                if case == "missing_weights"
                else None
            ),
            num_tokens_global=0 if case == "empty" else 3,
            max_num_tokens_per_gpu=3,
            do_finalize=True,
            enable_pdl=False,
        )
    assert calls == []
    assert quantizer.calls == 0


@requires_situ_apply
def test_moe_profiling_failure_leaves_model_output_untouched(monkeypatch):
    calls = []
    _situ_backend(monkeypatch, calls, True, True)
    _pin_situ_selection(monkeypatch)
    plan = _situ_plan(None)
    out = torch.full((3, 8), -1, dtype=torch.bfloat16)
    w = _SituWeightsDouble(hidden_size_padded=8, hidden_size_original=8)
    with pytest.raises(RuntimeError, match="profiling failed"):
        moe_module.moe_apply(
            plan=plan,
            x=torch.ones(3, 6, dtype=torch.bfloat16),
            w=w,
            router_logits=torch.ones(3, 4),
            topk_weights=None,
            topk_ids=None,
            num_tokens_global=3,
            max_num_tokens_per_gpu=3,
            do_finalize=True,
            low_latency=False,
            overlap_fn=None,
            shared_input=None,
            shared_weight=None,
            shared_out=None,
            out=out,
            routing_staged=False,
        )
    assert len(calls) == 1
    assert torch.all(out == -1)


@requires_situ_apply
@pytest.mark.parametrize("case", ["out_without_finalize", "defer_without_support"])
def test_moe_apply_rejects_output_requests_the_plan_cannot_honor(monkeypatch, case):
    calls = []
    _situ_backend(monkeypatch, calls, False, False)
    _pin_situ_selection(monkeypatch)
    plan = _situ_plan(None)
    assert plan["supports_out"] and not plan["supports_defer_topk_reduce"]
    out = torch.full((3, 8), -1, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="selected MoE plan cannot"):
        moe_module.moe_apply(
            plan=plan,
            x=torch.ones(3, 6, dtype=torch.bfloat16),
            w=_SituWeightsDouble(hidden_size_padded=8, hidden_size_original=6),
            router_logits=torch.ones(3, 4),
            topk_weights=None,
            topk_ids=None,
            num_tokens_global=3,
            max_num_tokens_per_gpu=3,
            do_finalize=case != "out_without_finalize",
            low_latency=False,
            overlap_fn=None,
            shared_input=None,
            shared_weight=None,
            shared_out=None,
            out=out if case == "out_without_finalize" else None,
            defer_topk_reduce=case == "defer_without_support",
            routing_staged=False,
        )
    assert calls == []
    assert torch.all(out == -1)


class _RoutedWeightsDouble:
    """The weight-module attributes the shared SiTU launcher reads."""

    def __init__(self):
        self.num_experts = 8
        self.num_local_experts = 4
        self.ep_rank = 1
        self.top_k = 2
        self.intermediate_size_per_partition = 128
        self.w13_weight = torch.empty(4, 16, 8)
        self.w2_weight = torch.empty(4, 8, 16)
        self.w13_weight_scale = torch.zeros(4, 16, dtype=torch.uint8)
        self.w2_weight_scale = torch.zeros(4, 8, dtype=torch.uint8)
        self.gemm1_alpha = torch.ones(4)
        self.gemm1_beta = torch.ones(4)
        self.routing_config = {
            "routed_scaling_factor": 1.25,
            "n_group": 2,
            "topk_group": 1,
        }


class _FiMoeDouble:
    """Records one TRT-LLM FP4 block-scale MoE launch and returns the preset."""

    def __init__(self, result):
        self.result = result
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


@requires_situ_apply
@pytest.mark.parametrize("precomputed", [False, True])
@pytest.mark.parametrize("finalize", [False, True])
@pytest.mark.parametrize("max_num_tokens", [512, 9216])
def test_situ_shared_launcher_preserves_ep_routing_and_return_contract(
    monkeypatch, precomputed, finalize, max_num_tokens
):
    output = torch.empty(3, 8, dtype=torch.bfloat16) if finalize else None
    expert_weights = torch.full((3, 2), 0.5, dtype=torch.bfloat16)
    # Kernel routing writes a packed BF16 prefix into FP32 storage.
    packed = torch.empty(3, 2, dtype=torch.float32)
    packed.view(torch.bfloat16).flatten()[:6].copy_(expert_weights.flatten())
    deferred = (
        torch.zeros(6, 8, dtype=torch.bfloat16),
        expert_weights if precomputed else packed,
        torch.arange(6, dtype=torch.int32),
    )
    fi = _FiMoeDouble(output if finalize else deferred)
    monkeypatch.setattr(mxfp4_module, "trtllm_fp4_block_scale_moe", fi)
    monkeypatch.setattr(
        mxfp4_module, "tokenspeed_trtllm_fp4_block_scale_routed_moe", fi
    )
    monkeypatch.setattr(tuning_module, "_autotune_max_num_tokens", 9216)
    tuning_module.set_autotune_max_num_tokens(max_num_tokens)
    w = _RoutedWeightsDouble()
    logits = torch.randn(3, 8, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 5], [2, 7], [3, 6]], dtype=torch.int64)
    result = mxfp4_module._call_mxfp4_situ_moe(
        w=w,
        router_logits=logits,
        topk_weights=expert_weights if precomputed else None,
        topk_ids=ids if precomputed else None,
        x=torch.ones(3, 8),
        hidden_states_scale=torch.ones(3, 1),
        output=output,
        enable_pdl=True,
        do_finalize=finalize,
        routing_metadata=None,
    )
    assert len(fi.calls) == 1
    args = fi.calls[0]
    assert args["num_experts"] == 8
    assert args["local_num_experts"] == 4 and args["local_expert_offset"] == 4
    assert args["enable_pdl"] is True and args["do_finalize"] is finalize
    assert args["tune_max_num_tokens"] == max_num_tokens
    assert args["activation_type"] is mxfp4_module.ActivationType.Situ
    assert args["output"] is output
    if precomputed:
        assert args["topk_ids"][0].dtype == torch.int32
        torch.testing.assert_close(args["topk_ids"][0].long(), ids)
    else:
        torch.testing.assert_close(args["routing_logits"], logits.float())
        assert args["routed_scaling_factor"] == 1.25
        assert args["n_group"] == 2 and args["topk_group"] == 1
    if finalize:
        assert result is output
    else:
        assert result[0] is deferred[0] and result[2] is deferred[2]
        torch.testing.assert_close(result[1], expert_weights)


# ---------------------------------------------------------------------------
# FlashInfer joint BF16 GEMM doubles
# ---------------------------------------------------------------------------


class _CudaTensorDouble:
    """CUDA-tensor metadata double; the support contract reads no tensor data."""

    def __init__(
        self,
        shape,
        *,
        dtype=torch.bfloat16,
        device="cuda:0",
        ndim=2,
        contiguous=True,
        data_ptr=32,
        is_cuda=True,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.ndim = ndim
        self.is_cuda = is_cuda
        self._contiguous = contiguous
        self._data_ptr = data_ptr

    def is_contiguous(self):
        return self._contiguous

    def data_ptr(self):
        return self._data_ptr


class _FiGemmDouble:
    """Stands in for flashinfer.gemm.gemm_base; records the joint dispatch."""

    DEFAULT_WORKSPACE_SIZE = 4096

    def __init__(self, dispatch):
        self.workspace = object()
        self.cache_buf_requests = []
        self.dispatches = []
        self._dispatch = dispatch

    def _get_stream_cache_buf(self, name, size, device):
        self.cache_buf_requests.append((name, size, device))
        return self.workspace

    def bf16_gemm_sm100(self, **kwargs):
        self.dispatches.append(kwargs)
        self._dispatch(kwargs)


@pytest.mark.parametrize("pdl", [False, True])
@pytest.mark.parametrize("provided_out", [False, True])
@pytest.mark.parametrize(
    "n,k,expected",
    [
        (32, 128, ["tgv", "cute-dsl"]),
        (31, 256, ["tgv", "cute-dsl"]),
        (32, 160, ["tgv"]),
        (32, 2112, ["tgv"]),
    ],
)
def test_bf16_joint_adapter_uses_one_fi_dispatch(
    monkeypatch, pdl, provided_out, n, k, expected
):
    def dispatch(kwargs):
        kwargs["out"].copy_(kwargs["a"] @ kwargs["b"])

    fi_gemm = _FiGemmDouble(dispatch)
    monkeypatch.setattr(fi_gemm_module, "_fi_gemm", fi_gemm)
    monkeypatch.setattr(
        fi_gemm_module, "flashinfer_joint_bf16_supported", lambda *args: True
    )
    monkeypatch.setattr(fi_gemm_module, "pdl_enabled", lambda: pdl)
    x = torch.randn(3, k, dtype=torch.bfloat16)
    w = torch.randn(n, k, dtype=torch.bfloat16)
    out = torch.empty(3, n, dtype=torch.bfloat16) if provided_out else None
    result = fi_gemm_module.flashinfer_bf16_gemm(x, w, out)
    torch.testing.assert_close(result, x @ w.T)
    assert not provided_out or result is out
    assert len(fi_gemm.dispatches) == 1
    call = fi_gemm.dispatches[0]
    assert call["runner_names"] == expected
    assert call["bias"] is None  # No artificial zero bias excluding direct.
    assert call["workspace_buffer"] is fi_gemm.workspace
    assert call["pdl"] is pdl


@pytest.mark.parametrize("tuning", [False, True])
@pytest.mark.parametrize("supported", [False, True])
def test_bf16_discovery_uses_one_native_joint_call(monkeypatch, tuning, supported):
    probe = []
    monkeypatch.setattr(fi_gemm_module, "is_autotuning", lambda: tuning)
    monkeypatch.setattr(
        fi_gemm_module, "flashinfer_joint_bf16_supported", lambda *args: supported
    )
    monkeypatch.setattr(
        fi_gemm_module, "flashinfer_bf16_gemm", lambda *args: probe.append(args)
    )
    x = torch.ones(128, 128, dtype=torch.bfloat16)
    w = torch.ones(32, 128, dtype=torch.bfloat16)
    fi_gemm_module.autotune_bf16_gemm(x, w)
    assert torch.all(x == 1) and torch.all(w == 1)
    if tuning and supported:
        assert len(probe) == 1
        sample, weight, out = probe[0]
        assert sample.shape == (32, 128) and sample.data_ptr() != x.data_ptr()
        assert weight is w and out is None
    else:
        assert probe == []


@pytest.mark.parametrize(
    "invalid", [None, "cpu", "dtype", "strided", "unaligned", "n", "k", "out"]
)
def test_joint_bf16_support_contract(monkeypatch, invalid):
    x = _CudaTensorDouble(
        (128, 128),
        is_cuda=invalid != "cpu",
        dtype=torch.float32 if invalid == "dtype" else torch.bfloat16,
        contiguous=invalid != "strided",
        data_ptr=4 if invalid == "unaligned" else 32,
    )
    w = _CudaTensorDouble(
        (0 if invalid == "n" else 32, 127 if invalid == "k" else 128),
        data_ptr=64,
    )
    out = (
        _CudaTensorDouble((128, 32), dtype=torch.float32) if invalid == "out" else None
    )
    monkeypatch.setattr(fi_gemm_module, "_fi_gemm", object())
    monkeypatch.setattr(fi_gemm_module, "has_flashinfer_cute_dsl_bf16", lambda: True)
    assert fi_gemm_module.flashinfer_joint_bf16_supported(x, w, out) == (
        invalid is None
    )
    if invalid is None:
        # Discovery may use large M and accepts a valid caller-provided out.
        assert fi_gemm_module.flashinfer_joint_bf16_supported(
            x, w, _CudaTensorDouble((128, 32), data_ptr=64)
        )


@pytest.mark.parametrize("m", [33, 48, 64, 128])
def test_joint_bf16_adapter_declines_large_m(monkeypatch, m):
    monkeypatch.setattr(
        fi_gemm_module, "flashinfer_joint_bf16_supported", lambda *args: True
    )
    with pytest.raises(ValueError, match="Unsupported input"):
        fi_gemm_module.flashinfer_bf16_gemm(
            torch.empty(m, 128), torch.empty(32, 128), None
        )


@pytest.mark.parametrize(
    "k,expected",
    [
        (0, []),
        (127, []),
        (128, ["tgv", "cute-dsl"]),
        (160, ["tgv"]),
        (320, ["tgv"]),
        (2112, ["tgv"]),
        (2560, ["tgv", "cute-dsl"]),
    ],
)
def test_bf16_backend_eligibility_is_independent(k, expected):
    assert fi_gemm_module._bf16_gemm_runner_names(k) == expected


def test_flashinfer_probe_reads_the_declared_backends() -> None:
    """0.6.18 declares the backend; earlier wheels name every other one."""

    def upstreamed(backend: Literal["cudnn", "cute-dsl"] = "cudnn") -> None: ...

    def earlier(backend: Literal["cudnn", "tgv", "tinygemm"] = "cudnn") -> None: ...

    declares = fi_gemm_module._declares_cute_dsl_backend
    assert declares(upstreamed)
    assert not declares(earlier)
    assert not declares(lambda: None)


@pytest.mark.parametrize(
    "name",
    [
        "kimi3_qkvfab_projection",
        "kimi3_latent_projection",
        "kimi3_mla_qkv_gate_projection",
    ],
)
def test_projection_discovery_precedes_auto_dispatch(monkeypatch, name):
    """An auto-dispatched projection exposes its own N/K to BF16 discovery
    exactly once -- ahead of the shape-based dispatch shortcuts -- and the
    fallback still computes the plain projection."""
    events = []
    monkeypatch.setattr(
        gemm_module,
        "autotune_bf16_gemm",
        lambda x, weight: events.append(("discover", x, weight)),
    )
    _tap(
        monkeypatch,
        gemm_module,
        "_use_mv",
        lambda *args: events.append(("gemv",)),
    )
    # mv shares the patched module and runs its own discovery; keep only the
    # projection's.
    monkeypatch.setattr(gemm_module, "mv", lambda x, weight, out=None: x @ weight.T)
    x = torch.randn(3, 16, dtype=torch.bfloat16)
    weight = torch.randn(24, 16, dtype=torch.bfloat16)
    if name == "kimi3_mla_qkv_gate_projection":
        result = gemm_module.kimi3_mla_qkv_gate_projection(
            x, weight, 16, solution="auto"
        )
        torch.testing.assert_close(result.qkv, x @ weight[:16].T)
        torch.testing.assert_close(result.gate, x @ weight[16:].T)
        assert [event for event, *_ in events] == ["discover"]
    else:
        project = getattr(gemm_module, name)
        result = project(x, weight, solution="auto")
        torch.testing.assert_close(result, x @ weight.T)
        assert [event for event, *_ in events] == ["discover", "gemv"]
    assert events[0][1] is x and events[0][2] is weight


# ---------------------------------------------------------------------------
# Decode GEMV dispatch doubles
# ---------------------------------------------------------------------------


class _PlatformDouble:
    def __init__(self, *, vendor="nvidia", is_cdna4=False, is_cdna5=False):
        self.vendor = vendor
        self.is_cdna4 = is_cdna4
        self.is_cdna5 = is_cdna5


class _GetAccess:
    """Injects one instance through a class-level ``get()`` (registry/platform)."""

    def __init__(self, instance):
        self._instance = instance

    def get(self):
        return self._instance


@pytest.mark.parametrize(
    "fi,m,cdna5,k,registered,expected",
    [
        (True, 1, False, 128, False, True),
        (True, 32, False, 128, False, True),
        (True, 33, False, 128, False, False),
        (False, 16, True, 1536, True, True),
        (False, 32, True, 1536, True, True),
        (False, 16, True, 1536, False, False),
        (False, 1, True, 128, True, False),
        (False, 16, False, 1536, True, False),
    ],
)
def test_decode_gemv_eligibility_preserves_fi_and_cdna5(
    monkeypatch, fi, m, cdna5, k, registered, expected
):
    fallback = object()
    selected = object() if registered else fallback
    select_calls = []
    monkeypatch.setattr(
        gemm_module, "flashinfer_joint_bf16_supported", lambda *args: fi
    )
    monkeypatch.setattr(gemm_module, "is_serving", lambda: False)
    monkeypatch.setattr(
        gemm_module, "current_platform", lambda: _PlatformDouble(is_cdna5=cdna5)
    )
    monkeypatch.setattr(
        gemm_module,
        "_select_mv",
        lambda *args: select_calls.append(args) or selected,
    )
    monkeypatch.setattr(gemm_module, "torch_decode_gemv", fallback)
    x = _CudaTensorDouble((m, k))
    weight = _CudaTensorDouble((7168, k))
    assert gemm_module._use_mv(x, weight, None) is expected
    if fi and m <= 32:
        assert select_calls == []


@pytest.mark.parametrize(
    "m,n,k,on_cuda,expected",
    [
        (1, 32, 256, True, True),
        (1, 48, 256, True, True),
        (2, 32, 256, True, False),
        (1, 31, 256, True, False),
        (1, 32, 128, True, False),
        (1, 32, 256, False, False),
    ],
)
def test_decode_gemv_selection_obeys_shape_traits(
    monkeypatch, m, n, k, on_cuda, expected
):
    def specialized_gemv(x, weight, out=None):
        raise AssertionError("selection only; never launched")

    # An isolated real registry: registration, format filtering and lookup
    # are ordinary Python, so the production path runs as-is. The spec carries
    # the real BF16 format signature; an empty one would be filtered out.
    registry = KernelRegistry()
    registry.register(
        KernelSpec(
            name="specialized",
            family="gemm",
            mode="mv",
            format_signatures=frozenset(
                {gemm_module._MV_SIGNATURES[(torch.bfloat16, torch.bfloat16)]}
            ),
            traits={
                "m": frozenset({1}),
                "n_align": frozenset({16}),
                "k_min": frozenset({256}),
            },
        ),
        specialized_gemv,
    )
    monkeypatch.setattr(gemm_module, "KernelRegistry", _GetAccess(registry))
    gemm_module._select_mv.cache_clear()
    gemm_module._mv_declares_alignment.cache_clear()
    fallback = gemm_module.torch_decode_gemv
    selected = gemm_module._select_mv(
        m, n, k, on_cuda, torch.bfloat16, torch.bfloat16, False, True, True
    )
    # A full trait match selects the registered kernel. Anything less keeps
    # the portable fallback -- including the non-CUDA caller, whose early
    # return wins despite the registered match (m=1, n=32, k=256 matches).
    assert selected is (specialized_gemv if expected else fallback)
    # A dtype pair with no registry signature keeps the fallback as well.
    assert (
        gemm_module._select_mv(
            m, n, k, on_cuda, torch.float16, torch.float16, False, True, True
        )
        is fallback
    )
    gemm_module._select_mv.cache_clear()
    gemm_module._mv_declares_alignment.cache_clear()


@pytest.mark.parametrize(
    "m,k,routed",
    [
        (1, 7168, True),
        (1, 2048, True),
        (1, 16384, True),
        (1, 65537, False),
        (8, 7168, True),
        (8, 8192, False),
        (12, 4096, True),
        (16, 16384, False),
    ],
)
def test_fp32_rowcta_routing_bounds_k(m, k, routed):
    # A direct call takes any width, but the registry sends a second 64K block
    # for one row, and more than 15 blocks of 512 for more rows, to Torch.
    assert gemm_triton_module._fp32_rowcta_k_fits(m, 256, k) is routed


@pytest.mark.parametrize("serving", [False, True])
def test_serving_sends_joint_bf16_rows_to_a_gemm_that_never_compiles(
    monkeypatch, serving
):
    """Once serving, FI's rows skip FI and the registry's possibly cold Triton GEMV."""
    joint_calls, fallback_calls, select_calls = [], [], []
    monkeypatch.setattr(
        gemm_module, "flashinfer_joint_bf16_supported", lambda *args: True
    )
    monkeypatch.setattr(
        gemm_module,
        "flashinfer_bf16_gemm",
        lambda *args: joint_calls.append(args) or torch.mm(args[0], args[1].T),
    )
    monkeypatch.setattr(gemm_module, "is_serving", lambda: serving)
    monkeypatch.setattr(
        gemm_module,
        "torch_decode_gemv",
        lambda *args: fallback_calls.append(args) or torch.mm(args[0], args[1].T),
    )
    monkeypatch.setattr(
        gemm_module, "_select_mv", lambda *args: select_calls.append(args)
    )
    x = torch.ones(1, 128, dtype=torch.bfloat16)
    w = torch.ones(32, 128, dtype=torch.bfloat16)
    assert gemm_module._use_mv(x, w, None) is not serving
    result = gemm_module.mv(x, w)
    torch.testing.assert_close(result, x @ w.T)
    used, idle = (
        (fallback_calls, joint_calls) if serving else (joint_calls, fallback_calls)
    )
    (call,) = used
    assert call[0] is x and call[1] is w and call[2] is None
    assert idle == []
    assert select_calls == []


# ---------------------------------------------------------------------------
# Skinny add3 (K3 latent-up) doubles
# ---------------------------------------------------------------------------


class _SkinnyGemmDouble:
    """Stands in for the cute-dsl skinny GEMM; records each launch."""

    def __init__(self, calls, fail):
        self.calls = calls
        self.fail = fail

    def supports(self, config, m, n, k):
        return True

    def __call__(self, x, weight, config, *, residual, residual2, out):
        self.calls.append((x, weight, config, residual, residual2, out))
        if self.fail:
            raise RuntimeError("compile failed")
        return torch.addmm(residual2, x, weight.t()) + residual


@pytest.mark.parametrize(
    "capturing,warmed", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("failure", [False, True])
def test_skinny_add3_preserves_capture_trust(monkeypatch, capturing, warmed, failure):
    key = (0, 1, 4, 8)
    known = {key} if warmed else set()
    kernel_calls, fallback_calls = [], []
    monkeypatch.setattr(gemm_module, "_SKINNY_ADD3_CONFIGS", {(1, 4, 8): (64, 4, 2)})
    monkeypatch.setattr(gemm_module, "_skinny_add3_arch_supported", lambda dev: True)
    monkeypatch.setattr(gemm_module, "_skinny_add3_warmed", known)
    monkeypatch.setattr(
        gemm_module,
        "shape_dynamic_skinny_gemm",
        _SkinnyGemmDouble(kernel_calls, failure),
    )
    monkeypatch.setattr(
        gemm_module,
        "_skinny_add3_fallback",
        lambda *args: fallback_calls.append(args) or "fallback",
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    rng = torch.Generator().manual_seed(20261013)
    x = torch.randn(1, 8, dtype=torch.bfloat16, generator=rng)
    w = torch.randn(4, 8, dtype=torch.bfloat16, generator=rng)
    a = torch.randn(1, 4, dtype=torch.bfloat16, generator=rng)
    c = torch.randn(1, 4, dtype=torch.bfloat16, generator=rng)
    if capturing and not warmed:
        assert gemm_module._skinny_gemv_add3(x, w, a, c, None) == "fallback"
        assert kernel_calls == []
        assert not known
    elif failure:
        with pytest.raises(RuntimeError, match="compile failed"):
            gemm_module._skinny_gemv_add3(x, w, a, c, None)
        assert known == ({key} if warmed else set())
    else:
        result = gemm_module._skinny_gemv_add3(x, w, a, c, None)
        torch.testing.assert_close(result, torch.addmm(c, x, w.t()) + a)
        assert len(kernel_calls) == 1
        assert fallback_calls == []
        assert key in known


@pytest.mark.parametrize(
    "capability,expected", [((10, 0), False), ((10, 3), True), ((10, 7), False)]
)
def test_skinny_add3_uses_only_measured_architecture(monkeypatch, capability, expected):
    monkeypatch.setattr(
        gemm_module,
        "Platform",
        _GetAccess(_PlatformDouble(vendor="nvidia")),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: capability)
    gemm_module._skinny_add3_arch_supported.cache_clear()
    assert gemm_module._skinny_add3_arch_supported(0) is expected
    gemm_module._skinny_add3_arch_supported.cache_clear()


# ---------------------------------------------------------------------------
# mm dispatch doubles
# ---------------------------------------------------------------------------


class _SelectKernelDouble:
    """Pins selection to one kernel; records the resolved override."""

    def __init__(self, kernel):
        self._kernel = kernel
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append(kwargs)
        return self._kernel


def _generic_mm(calls):
    def generic(a, b, a_scales, b_scales, out_dtype, *, alpha, block_size, out):
        calls.append((a, b, out))
        return out.copy_(torch.mm(a, b.T).to(out_dtype))

    generic.name = "test_mm"
    return generic


@pytest.mark.parametrize("rows", [4, 32, 33, 64, 128])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("override", [None, "explicit", "context", "environment"])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_mm_joint_dispatch_respects_overrides_and_contract(
    monkeypatch, rows, bias, override, out_dtype
):
    probe_calls, joint_calls, generic_calls = [], [], []
    monkeypatch.setattr(
        gemm_module,
        "autotune_bf16_gemm",
        lambda *args: probe_calls.append(args),
    )
    monkeypatch.setattr(
        gemm_module,
        "flashinfer_bf16_gemm",
        lambda a, b, out: joint_calls.append((a, b, out)) or torch.mm(a, b.T, out=out),
    )
    monkeypatch.setattr(
        gemm_module, "flashinfer_joint_bf16_supported", lambda *args: True
    )
    monkeypatch.setattr(gemm_module, "is_serving", lambda: False)
    monkeypatch.setattr(gemm_module, "pdl_enabled", lambda: False)
    select = _SelectKernelDouble(_generic_mm(generic_calls))
    monkeypatch.setattr(gemm_module, "select_kernel", select)
    if override == "environment":
        monkeypatch.setenv("TOKENSPEED_KERNEL_OVERRIDE_GEMM_MM", "forced")
    x = torch.randn(rows, 4, dtype=torch.bfloat16)
    w = torch.randn(8, 4, dtype=torch.bfloat16)
    out = torch.empty(rows, 8, dtype=out_dtype)
    b = torch.ones(8, dtype=torch.bfloat16) if bias else None
    context = (
        kernel_override("gemm", "mm", "forced")
        if override == "context"
        else nullcontext()
    )
    with context:
        got = gemm_module.mm(
            x,
            w,
            bias=b,
            out=out,
            out_dtype=out_dtype,
            override="forced" if override == "explicit" else None,
        )
    assert got is out
    torch.testing.assert_close(
        got, (x @ w.T).to(out_dtype) + (b if b is not None else 0)
    )
    # Rank-local bias must not make ranks skip collective tactic profiling.
    assert len(probe_calls) == int(override is None and out_dtype == torch.bfloat16)
    assert len(joint_calls) == int(
        override is None and not bias and out_dtype == torch.bfloat16 and rows <= 32
    )
    if override is None:
        return
    # The resolved override reaches selection; the joint shortcut stands down.
    assert len(generic_calls) == 1
    assert select.calls[0]["override"] == "forced"


@pytest.mark.parametrize("serving", [False, True])
def test_mm_runs_the_joint_bf16_gemm_only_before_serving(monkeypatch, serving):
    joint_calls = []
    monkeypatch.setattr(gemm_module, "autotune_bf16_gemm", lambda *args: None)
    monkeypatch.setattr(
        gemm_module,
        "flashinfer_bf16_gemm",
        lambda a, b, out: joint_calls.append((a, b, out)) or torch.mm(a, b.T, out=out),
    )
    monkeypatch.setattr(
        gemm_module, "flashinfer_joint_bf16_supported", lambda *args: True
    )
    monkeypatch.setattr(gemm_module, "is_serving", lambda: serving)
    monkeypatch.setattr(gemm_module, "pdl_enabled", lambda: False)
    generic_calls = []
    monkeypatch.setattr(
        gemm_module, "select_kernel", _SelectKernelDouble(_generic_mm(generic_calls))
    )
    x = torch.randn(3, 4, dtype=torch.bfloat16)
    w = torch.randn(8, 4, dtype=torch.bfloat16)
    out = torch.empty(3, 8, dtype=torch.bfloat16)
    assert gemm_module.mm(x, w, out=out) is out
    torch.testing.assert_close(out, x @ w.T)
    assert len(joint_calls) == int(not serving)
    assert len(generic_calls) == int(serving)


@pytest.mark.parametrize("tactic", [None, 21])
@pytest.mark.parametrize("serving", [False, True])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("override", [None, "forced"])
def test_mm_runs_the_pinned_tgv_tile_only_before_serving(
    monkeypatch, tactic, serving, bias, override
):
    """Decode rows above the joint bound run the TGV tactic the adapter picks,
    only before serving and only without bias or a forced kernel. When it
    picks none, or is not asked, selection runs as before."""
    decisions, tgv_calls, generic_calls = [], [], []
    monkeypatch.setattr(gemm_module, "autotune_bf16_gemm", lambda *args: None)
    monkeypatch.setattr(
        gemm_module,
        "flashinfer_tgv_decode_tactic",
        lambda a, b, out: decisions.append((a, b, out)) or tactic,
    )
    monkeypatch.setattr(
        gemm_module,
        "flashinfer_tgv_decode_gemm",
        lambda a, b, out, chosen: tgv_calls.append(chosen) or torch.mm(a, b.T, out=out),
    )
    monkeypatch.setattr(gemm_module, "is_serving", lambda: serving)
    monkeypatch.setattr(gemm_module, "pdl_enabled", lambda: False)
    monkeypatch.setattr(
        gemm_module, "select_kernel", _SelectKernelDouble(_generic_mm(generic_calls))
    )
    x = torch.randn(48, 4, dtype=torch.bfloat16)
    w = torch.randn(8, 4, dtype=torch.bfloat16)
    out = torch.empty(48, 8, dtype=torch.bfloat16)
    b = torch.ones(8, dtype=torch.bfloat16) if bias else None
    assert gemm_module.mm(x, w, bias=b, out=out, override=override) is out
    torch.testing.assert_close(out, x @ w.T + (b if b is not None else 0))
    asked = not serving and not bias and override is None
    if asked:
        ((a, weight, destination),) = decisions
        assert a is x and weight is w and destination is out
    else:
        assert decisions == []
    routed = asked and tactic is not None
    assert tgv_calls == ([tactic] if routed else [])
    assert len(generic_calls) == int(not routed)


@pytest.mark.parametrize("tactic", [None, 21])
@pytest.mark.parametrize("serving", [False, True])
def test_qkvfab_projection_runs_the_pinned_tgv_tile_only_before_serving(
    monkeypatch, tactic, serving
):
    """K3's KDA input projection asks the TGV policy about the rows its own
    dispatch leaves to torch.mm, only before serving, and runs the tactic
    the adapter picks."""
    decisions, tgv_calls = [], []
    monkeypatch.setattr(gemm_module, "autotune_bf16_gemm", lambda *args: None)
    monkeypatch.setattr(
        gemm_module,
        "flashinfer_tgv_decode_tactic",
        lambda a, b, out: decisions.append((a, b, out)) or tactic,
    )
    monkeypatch.setattr(
        gemm_module,
        "flashinfer_tgv_decode_gemm",
        lambda a, b, out, chosen: tgv_calls.append(chosen) or a @ b.T,
    )
    monkeypatch.setattr(gemm_module, "is_serving", lambda: serving)
    x = torch.randn(48, 16, dtype=torch.bfloat16)
    w = torch.randn(24, 16, dtype=torch.bfloat16)
    result = gemm_module.kimi3_qkvfab_projection(x, w)
    torch.testing.assert_close(result, x @ w.T)
    if serving:
        assert decisions == []
    else:
        ((a, weight, destination),) = decisions
        assert a is x and weight is w and destination is None
    assert tgv_calls == ([tactic] if not serving and tactic is not None else [])


# ---------------------------------------------------------------------------
# Dense unquantized apply
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["environment", "context"])
@pytest.mark.parametrize("numerics", ["auto"])
def test_dense_mm_override_precedes_decode_shortcut(monkeypatch, kind, numerics):
    monkeypatch.setitem(env_module.global_server_args_dict, "numerics", numerics)
    if kind == "environment":
        monkeypatch.setenv("TOKENSPEED_KERNEL_OVERRIDE_GEMM_MM", "forced")
    mm_result = object()
    mm_calls = []

    def kernel_mm(*args, **kwargs):
        mm_calls.append((args, kwargs))
        return mm_result

    monkeypatch.setattr(unquant_module, "kernel_mm", kernel_mm)
    method = UnquantizedLinearMethod()
    layer = torch.nn.Linear(4, 8, bias=False)
    x = torch.randn(3, 4)
    context = (
        kernel_override("gemm", "mm", "forced") if kind == "context" else nullcontext()
    )
    with context:
        assert method.apply(layer, x) is mm_result
    ((args, kwargs),) = mm_calls
    assert args[0] is x and args[1] is layer.weight
    expected = {"bias": None}
    assert kwargs == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


class _StreamDouble:
    """A stream that records the streams it is ordered after."""

    def __init__(self, name, log):
        self.name = name
        self._log = log

    def wait_stream(self, other):
        self._log.append(("wait", self.name, other.name))


class _DeviceModuleDouble:
    """Tracks the current stream through ``stream()`` like torch.cuda does."""

    def __init__(self, log):
        self._log = log
        self.current = _StreamDouble("current", log)

    def current_stream(self, device=None):
        return self.current

    def stream(self, stream):
        module = self

        class _Use:
            def __enter__(self):
                self.previous = module.current
                module.current = stream

            def __exit__(self, *exc):
                module.current = self.previous

        return _Use()


@pytest.mark.parametrize("is_npu", [False, True])
def test_startup_warmup_runs_on_the_serving_stream_only_on_npu(monkeypatch, is_npu):
    """Ascend warms on the serving stream after the caller's writes; other
    platforms keep the dummy forward on the caller's current stream."""
    log = []
    device_module = _DeviceModuleDouble(log)

    def forward(**kwargs):
        log.append(("forward", device_module.current.name))
        return LogitsProcessorOutput(next_token_logits=None)

    executor = _AutotuneExecutor(
        config=_AutotuneConfig(chunked_prefill_size=16, prefill_only=True),
        forward=forward,
        token_to_kv_pool=None,
        input_buffers=_InputBuffersDouble(
            input_ids_buf=torch.arange(32),
            positions_buf=torch.arange(32),
            max_bs=8,
            max_num_tokens=32,
            on_fill_dummy=lambda **kwargs: None,
        ),
        prefill_graph=_PrefillGraphDouble(
            make_dummy_batch=lambda n, bs: _DummyBatch(bs=bs, query_shard=None)
        ),
        forward_step=_ForwardStepDouble(),
        drafter=None,
        model_input_kwargs=lambda n, bs, rows: {},
        events=[],
    )
    executor.device_module = device_module
    executor.execution_stream = _StreamDouble("serving", log)
    platform = type("_Platform", (), {"is_npu": is_npu, "is_cdna4": False})()
    monkeypatch.setattr(executor_module, "current_platform", lambda: platform)
    monkeypatch.setattr(executor_module, "extra_warmup_forward_rows", lambda _: ())
    for name in ("load_autotune_cache", "save_autotune_cache"):
        monkeypatch.setattr(executor_module, name, lambda *args: None)
    monkeypatch.setattr(executor_module, "set_autotune_process_group", lambda g: None)
    _tap(monkeypatch, executor_module, "autotune", lambda *args, **kwargs: None)
    ModelExecutor.autotune(executor, keep_loaded_tactics=False)
    if is_npu:
        assert log == [("wait", "serving", "current"), ("forward", "serving")]
    else:
        assert log == [("forward", "current")]
    assert device_module.current.name == "current"


@pytest.mark.parametrize("prefill_only", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("invalid_vocab", [False, True])
def test_extend_warmup_scores_full_vocab_before_serving(
    prefill_only, enabled, invalid_vocab
):
    from tokenspeed_kernel.ops.sampling import FullVocabTopK

    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput

    class WarmupScorer(FullVocabTopK):
        def __init__(self):
            super().__init__(k=2, vocab_block=8, form="direct", solution="torch")
            self.scores = None

        def prepare(self, logits):
            self.scores = super().prepare(logits)
            return self.scores

    logits = torch.arange(7 if invalid_vocab else 8, dtype=torch.float32)[None, :]
    original = logits.clone()
    scorer = WarmupScorer()
    executor = _AutotuneExecutor(
        config=_AutotuneConfig(prefill_only=prefill_only, disable_autotune=True),
        forward=lambda **kwargs: LogitsProcessorOutput(next_token_logits=logits),
        token_to_kv_pool=None,
        input_buffers=_InputBuffersDouble(
            input_ids_buf=torch.ones(4, dtype=torch.int64),
            positions_buf=torch.arange(4),
            max_bs=1,
            max_num_tokens=4,
            on_fill_dummy=lambda **kwargs: None,
        ),
        prefill_graph=_PrefillGraphDouble(
            make_dummy_batch=lambda n, bs: _DummyBatch(bs=bs, query_shard=None)
        ),
        forward_step=_ForwardStepDouble(
            warmup_decode_path=lambda **kwargs: None, max_decode_bs=1
        ),
        drafter=None,
        model_input_kwargs=lambda n, bs, rows: {},
        events=[],
    )
    executor.full_vocab_topk = scorer if enabled else None
    if enabled and invalid_vocab:
        with pytest.raises(ValueError, match="divisible by the logprob block width"):
            ModelExecutor.warm_kernels(executor)
        return
    ModelExecutor.warm_kernels(executor)
    assert torch.equal(logits, original)
    if enabled:
        assert scorer.scores is not None
        assert torch.equal(scorer.scores.ids, torch.tensor([[7, 6]]))
        torch.testing.assert_close(
            scorer.scores.logprobs,
            logits.log_softmax(-1)[:, [7, 6]],
            atol=1e-7,
            rtol=1e-6,
        )
    else:
        assert scorer.scores is None


@pytest.mark.skipif(
    not current_platform().is_cdna4 or not torch.cuda.is_available(),
    reason="The Gluon expert kernels need a CDNA4 GPU.",
)
@pytest.mark.parametrize("disable_prefill_graph", [False, True])
def test_startup_compiles_every_row_class_of_the_experts(disable_prefill_graph):
    """The model names no warmup rows, so the kernel must cover them itself."""
    from tokenspeed_kernel.ops.moe._triton import block_scaled
    from tokenspeed_kernel.ops.moe.block_scaled import (
        block_scaled_moe_routes,
        block_scaled_moe_routes_plan,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.block_scaled import (
        gluon_block_scaled_moe_routes_mm_gfx950,
    )

    spec = importlib.util.spec_from_file_location(
        "kernel_test_utils",
        Path(__file__).resolve().parents[2] / "tokenspeed-kernel/test/utils.py",
    )
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)

    # A hidden width that no other test in this file compiles.
    chunk, experts, hidden, intermediate, top_k = 2048, 4, 768, 256, 8
    plan = block_scaled_moe_routes_plan(
        formats=("mxfp8", "mxfp8"),
        hidden=hidden,
        intermediate=intermediate,
        device=torch.device("cuda"),
        solution=None,
    )

    def weight(rows, columns):
        codes = torch.zeros(
            (experts, rows, columns), device="cuda", dtype=torch.float8_e4m3fn
        )
        scales = torch.full(
            (experts, rows, columns // 32), 127, device="cuda", dtype=torch.uint8
        )
        return codes, scales, None, None

    w13, w2 = weight(2 * intermediate, hidden), weight(hidden, intermediate)

    def run(rows):
        routes = torch.arange(rows * top_k, device="cuda", dtype=torch.int32)
        block_scaled_moe_routes(
            plan,
            torch.ones((rows, hidden), device="cuda", dtype=torch.bfloat16),
            *w13,
            *w2,
            torch.ones((rows, top_k), device="cuda"),
            routes.view(rows, top_k) % experts,
            experts=experts,
            expert_start=0,
            gate_cap=4.0,
            up_cap=25.0,
            zero_remote_routes=True,
            fold_slots=False,
            fold_into=None,
        )

    forwards = []

    def forward(**kwargs):
        forwards.append(kwargs["input_ids"].numel())
        run(forwards[-1])
        return LogitsProcessorOutput(next_token_logits=None)

    executor = _AutotuneExecutor(
        config=_AutotuneConfig(
            chunked_prefill_size=chunk,
            context_len=chunk,
            physical_context_len=chunk,
            disable_autotune=True,
            disable_prefill_graph=disable_prefill_graph,
            prefill_graph_max_tokens=64,
        ),
        forward=forward,
        token_to_kv_pool=None,
        input_buffers=_InputBuffersDouble(
            input_ids_buf=torch.ones(chunk, dtype=torch.int64),
            positions_buf=torch.arange(chunk),
            max_bs=1,
            max_num_tokens=chunk,
            on_fill_dummy=lambda **kwargs: None,
        ),
        prefill_graph=_PrefillGraphDouble(
            make_dummy_batch=lambda n, bs: _DummyBatch(bs=bs, query_shard=None)
        ),
        forward_step=_ForwardStepDouble(
            warmup_decode_path=lambda **kwargs: None, max_decode_bs=1
        ),
        drafter=None,
        model_input_kwargs=lambda n, bs, rows: {},
        events=[],
    )
    ModelExecutor.warm_kernels(executor)
    assert forwards[0] == chunk and 1024 not in forwards
    with helpers.assert_no_triton_compile(
        block_scaled._route_and_block_quantize,
        block_scaled._swiglu_quantize,
        gluon_block_scaled_moe_routes_mm_gfx950,
    ):
        for rows in (3, 16, 17, 128, 129, 511, 512, 513, 1023, 1024, 1025, 2047):
            run(rows)

"""Paged KV-cache and prefill CUDA-graph seams.

Prefill-graph replay pads q/k/v rows to the bucket while flat per-group
write locs cover only the real (leading) tokens; the mha KV write must trim
the padded tail or the store kernel walks past the loc array (IAE on the
first padded replay -- reproduced on gpt-oss + flat + default prefill graph).
Capture must also exercise the cache metadata branch via dummy block tables
so capture and replay take the same code path.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

from tokenspeed.runtime.execution.memory_delta import NULL_MEMORY_DELTA_OBSERVER
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

register_cuda_ci(est_time=10, suite="runtime-1gpu")


class TestPrefillCaptureArgsTest:
    def setup_method(self):
        from tokenspeed.runtime.utils.server_args import ServerArgs

        self.parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(self.parser)

    def test_token_aliases_share_config_and_capture_selection(self):
        from tokenspeed.cli._argsplit import split_argv
        from tokenspeed.runtime.execution.prefill_graph import (
            PrefillGraph,
            get_prefill_token_buckets,
            resolve_prefill_capture_batch_sizes,
        )

        configurations = []
        for flag in (
            "--prefill-graph-capture-token-sizes",
            "--prefill-graph-capture-sizes",
        ):
            argv = [
                "--model",
                "test",
                flag,
                "1024",
                "2048",
                "4096",
                "--prefill-graph-decoder-capture-token-sizes",
                "256",
                "96",
                "--prefill-graph-capture-batch-sizes",
                "2",
                "1",
                "2",
            ]
            direct = self.parser.parse_args(argv)
            routed = self.parser.parse_args(split_argv(argv).engine)
            assert (vars(direct)) == (vars(routed))
            assert not (hasattr(direct, "prefill_graph_capture_token_sizes"))
            assert (direct.prefill_graph_capture_sizes) == ([1024, 2048, 4096])
            assert direct.prefill_graph_decoder_capture_token_sizes == [256, 96]
            config = SimpleNamespace(**vars(direct))
            config.prefill_graph_max_tokens = config.chunked_prefill_size = 4096
            config.context_len = 4096
            config.max_num_seqs = 8
            config.data_parallel_size = 1
            buckets = get_prefill_token_buckets(config)
            combinations = [
                (bucket, bs)
                for bucket in buckets
                for bs in resolve_prefill_capture_batch_sizes(
                    config, bucket, allow_empty_slots=False
                )
            ]
            assert (combinations) == (
                [
                    (1024, 1),
                    (1024, 2),
                    (2048, 1),
                    (2048, 2),
                    (4096, 1),
                    (4096, 2),
                ]
            )
            owner = PrefillGraph.__new__(PrefillGraph)
            owner.capture_buckets = buckets
            assert ((owner._padded_bucket(868 + 869), 2)) == ((2048, 2))
            assert (owner._padded_bucket(4097)) is None
            configurations.append((vars(direct), combinations))
        assert configurations[0] == configurations[1]

    def test_token_aliases_are_mutually_exclusive(self, subtests):
        from tokenspeed.cli._argsplit import split_argv

        flags = ("--prefill-graph-capture-token-sizes", "--prefill-graph-capture-sizes")
        for first, second in (flags, flags[::-1]):
            for value in ("1024", "2048"):
                for inline_value in (False, True):
                    args = (
                        [first + "=1024", second + "=" + value]
                        if inline_value
                        else [first, "1024", second, value]
                    )
                    argv = ["--model", "test", *args]
                    for routed in (argv, split_argv(argv).engine):
                        with subtests.test(argv=routed):
                            with contextlib.redirect_stderr(io.StringIO()) as error:
                                with pytest.raises((SystemExit)) as raised:
                                    self.parser.parse_args(routed)
                            assert (raised.value.code) == (2)
                            assert ("not allowed with argument") in (error.getvalue())
                            assert (first) in (error.getvalue())
                            assert (second) in (error.getvalue())

    def test_defaults_and_help_keep_token_and_request_units_separate(self):
        args = self.parser.parse_args(["--model", "test"])
        assert (args.prefill_graph_capture_sizes) is None
        assert args.prefill_graph_decoder_capture_token_sizes is None
        assert (args.prefill_graph_capture_batch_sizes) is None
        help_text = " ".join(self.parser.format_help().split())
        assert ("Total input-token capacities per forward") in (help_text)
        assert ("not per-request sequence lengths") in (help_text)
        assert ("Request capacities for inline prefill attention capture") in (
            help_text
        )
        assert ("smallest fitting captured batch size") in (help_text)
        assert ("Compatibility alias") in (help_text)

    def test_executor_requires_explicit_capture_batch_sizes(self, subtests):
        from tokenspeed.runtime.execution.model_executor import ModelExecutorConfig
        from tokenspeed.runtime.execution.prefill_graph import (
            resolve_prefill_capture_batch_sizes,
        )

        config_args = dict(
            acl_graph_memory_policy="discard",
            max_req_pool_size=5,
            output_length=1,
            enforce_eager=False,
            prefix_granularity=128,
            max_num_seqs=4,
            chunked_prefill_size=4096,
            input_vocab_size=32,
            vocab_size=32,
            context_len=4096,
            physical_context_len=4096,
            device="cpu",
            gpu_id=0,
            global_rank=0,
            cudagraph_capture_sizes=[1, 2, 4],
            disable_cuda_graph_padding=False,
            spec_topk=1,
            max_cudagraph_capture_size=4,
            model_is_mrope=False,
            autotune_cache_key=None,
            prefill_only=False,
            full_vocab_top_k=0,
            full_vocab_top_k_solution=None,
            input_logprob_chunk_tokens=1024,
            enable_speculative_sampling=False,
            decode_only_attention=False,
            query_shard_size=1,
            query_shard_rank=0,
            enable_memory_saver=False,
            enable_dp_local_cuda_graph=False,
        )
        with pytest.raises((TypeError), match=("prefill_graph_capture_batch_sizes")):
            ModelExecutorConfig(**config_args)

        for sizes, max_num_seqs, dp_size, bucket, dense, indexed in (
            (None, 64, 1, 2048, [4], [64]),
            (None, 64, 1, 32, [4], [32]),
            (None, 64, 2, 2048, [4], [32]),
            (None, 2, 1, 1024, [2], [2]),
            ([1, 2, 4], 64, 1, 2048, [1, 2, 4], [4]),
        ):
            with subtests.test(
                capture_batch_sizes=sizes,
                max_num_seqs=max_num_seqs,
                dp_size=dp_size,
                token_bucket=bucket,
            ):
                config = ModelExecutorConfig(
                    **{**config_args, "max_num_seqs": max_num_seqs},
                    data_parallel_size=dp_size,
                    prefill_graph_capture_batch_sizes=sizes,
                )
                assert (config.prefill_graph_capture_batch_sizes) is (sizes)
                assert (
                    resolve_prefill_capture_batch_sizes(
                        config, bucket, allow_empty_slots=False
                    )
                    == dense
                )
                assert (
                    resolve_prefill_capture_batch_sizes(
                        config, bucket, allow_empty_slots=True
                    )
                    == indexed
                )


class TestPrefillCaptureStreamTest:
    def test_warmup_runs_on_the_capture_stream(self, subtests):
        import torch

        from tokenspeed.runtime.execution.prefill_graph import PrefillGraph

        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")

        class StreamProbe(PrefillGraph):
            """Minimal owner with the shared buffers used by real bucket captures."""

            def __init__(self):
                self.num_warmup = 2
                self._pool = None
                self._handoff_storage = {}
                self._outputs: list[torch.Tensor] | None = None
                self._narrowing = None
                self.capture_buckets = [8]
                self.warmed_streams: set[int] = set()
                self.values = torch.arange(8, device="cuda", dtype=torch.float32)

            def _run_inner(self, num_tokens):
                stream = int(torch.cuda.current_stream().cuda_stream)
                if torch.cuda.is_current_stream_capturing():
                    if stream not in self.warmed_streams:
                        raise RuntimeError("capture stream was not warmed")
                else:
                    self.warmed_streams.add(stream)
                return self.values[:num_tokens] * 2, None

        for wrapper in (SimpleNamespace(stream=torch.cuda.Stream()), None):
            with subtests.test(explicit_stream=wrapper is not None):
                owner = StreamProbe()
                capture, output = owner._capture_bucket(
                    8, wrapper, NULL_MEMORY_DELTA_OBSERVER.measure("prefill")
                )
                assert (owner.warmed_streams) == ({int(capture.stream.cuda_stream)})
                torch.testing.assert_close(output.hidden_states, owner.values * 2)
                owner.values.add_(3)
                capture.replay()
                torch.testing.assert_close(output.hidden_states, owner.values * 2)


class TestKdaPrefillFallbackTest:
    def test_outer_attention_break_does_not_capture_kda_graphs(self, subtests):
        from unittest.mock import patch

        import torch

        from tokenspeed.runtime.execution.breakable_cuda_graph import BreakableCapture
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
        from tokenspeed.runtime.layers.attention.backends.state.kda import (
            KdaAttnBackend,
        )
        from tokenspeed.runtime.layers.attention.backends.state.mamba import (
            MambaAttnBackend,
        )

        backend = object.__new__(KdaAttnBackend)
        backend._prefill_graph_enabled = True
        backend.kda_backend = "cutedsl_kda"
        capture = object.__new__(BreakableCapture)
        output = torch.ones(1)
        results = []

        # Exercise the real replay boundary with CPU tensors and a mocked scan.
        # Even repeated fallback shapes must not warm or capture a private graph.
        with (
            patch.object(MambaAttnBackend, "forward_extend", autospec=True) as scan,
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch.cuda, "CUDAGraph") as graph,
            patch.object(
                torch.cuda,
                "current_stream",
                side_effect=AssertionError("fallback attempted graph preparation"),
            ),
        ):
            scan.return_value = output
            for bs, bucket in ((1, 128), (2, 2048), (4, 4096), (1, 8192)):
                # The live (uncaptured) metadata the fallback must keep serving.
                live = SimpleNamespace()
                backend.forward_metadata = live

                def forward():
                    results.append(
                        backend.forward_extend(
                            None,
                            None,
                            None,
                            None,
                            None,
                            bs,
                            ForwardMode.EXTEND,
                            save_kv_cache=True,
                            layer_id=0,
                            seq_len=bucket,
                        )
                    )

                capture.segments = [forward]
                capture.segment_waits = [()]
                for iteration in range(3):
                    with subtests.test(bs=bs, bucket=bucket, iteration=iteration):
                        scan.reset_mock()
                        capture.replay(valid_rows=bucket - 1)
                        scan.assert_called_once_with(
                            backend,
                            None,
                            None,
                            None,
                            None,
                            None,
                            bs,
                            ForwardMode.EXTEND,
                            save_kv_cache=True,
                            layer_id=0,
                            seq_len=bucket,
                        )
                        assert (results[-1]) is (output)
                        assert (backend.forward_metadata) is (live)
                        assert not (backend.prefill_metadata_is_capture_ready)
            graph.assert_not_called()
        assert (len(results)) == (12)


def _spec(
    group_id: str,
    *,
    attn_kind: str = "full_history",
    block_granularity: int = 64,
    sliding_window_tokens: int | None = None,
):
    """A published group spec.

    The real dataclass, not a namespace: it derives ``block_granularity`` from
    the geometry the way production does, refuses ``page_size`` on a state
    group, and carries ``attn_kind`` -- which the width rule deliberately ignores,
    and which a namespace double cannot express at all, so
    ``test_sliding_window_group_still_spans_the_whole_extent`` could not be
    written against one.
    """
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
        CacheGroupSpec,
    )

    if attn_kind == "state":
        return CacheGroupSpec(group_id=group_id, attn_kind=attn_kind, replayable=False)
    return CacheGroupSpec(
        group_id=group_id,
        attn_kind=attn_kind,
        rows_per_page=block_granularity,
        entry_stride_tokens=1,
        sliding_window_tokens=sliding_window_tokens,
        replayable=False,
    )


def _fake_pool(*, specs=(), **arena_attrs) -> SimpleNamespace:
    """A cache-view double: the arena publishes, the view just names it."""
    if specs and "runtime_contract" not in arena_attrs:
        from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
            CacheRuntimeContract,
        )

        arena_attrs["runtime_contract"] = CacheRuntimeContract(
            prefix_granularity=64,
            num_lcm_blocks=64,
            token_capacity=64 * 64,
            group_specs=tuple(specs),
            group_page_counts={spec.group_id: 65 for spec in specs},
            group_packing={spec.group_id: 1 for spec in specs},
        )
    return SimpleNamespace(
        arena=SimpleNamespace(cache_group_specs=tuple(specs), **arena_attrs)
    )


def _backend(**attrs) -> SimpleNamespace:
    """An attention-backend double. Interface attributes the production code
    reads directly (no getattr probes) must be declared explicitly."""
    return SimpleNamespace(**attrs)


class TestSliceMhaExtendInputsTest:
    """MHA kernels see exactly the rows covered by live cu-seqlens."""

    def setup_method(self):
        try:
            import torch

            from tokenspeed.runtime.layers.attention.backends.paged import mha
        except (ImportError, ModuleNotFoundError) as exc:
            pytest.skip(f"needs torch + tokenspeed_kernel: {exc}")
        self.torch = torch
        self.slice_inputs = mha._slice_extend_inputs

    def test_padded_tail_is_not_passed_to_kernel(self):
        metadata = SimpleNamespace(cu_extend_seq_lens_cpu=[0, 3])
        q = self.torch.zeros(4, 2, 8)
        k = self.torch.zeros(4, 2, 8)
        v = self.torch.zeros(4, 2, 8)

        q, k, v = self.slice_inputs(metadata, q, k, v)

        assert ((q.shape[0], k.shape[0], v.shape[0])) == ((3, 3, 3))

    def test_unpadded_inputs_are_unchanged(self):
        metadata = SimpleNamespace(cu_extend_seq_lens_cpu=[0, 4])
        q = self.torch.zeros(4, 2, 8)
        assert (self.slice_inputs(metadata, q, None, None)[0]) is (q)


class TestDummyGroupTablesTest:
    """Capture-time dummy tables: every group gets a real, writable block;
    none get the reserved null block 0."""

    def setup_method(self):
        try:
            import torch  # noqa: F401

            from tokenspeed.runtime.execution.prefill_graph import PrefillGraph
        except (ImportError, ModuleNotFoundError) as exc:
            pytest.skip(f"needs torch + runtime deps: {exc}")
        self.PrefillGraph = PrefillGraph

    def _bare(self, backend, pool):
        pg = self.PrefillGraph.__new__(self.PrefillGraph)
        pg.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=False, device="cpu"
        )
        pg.attn_backend = backend
        pg.token_to_kv_pool = pool
        pg.config = SimpleNamespace(
            device="cpu",
            physical_context_len=1000,
            spec_num_tokens=None,
            overlap_schedule_depth=0,
        )
        return pg

    @pytest.mark.parametrize("bs", [1, 3, 64])
    @pytest.mark.parametrize("shards", [1, 2])
    def test_capture_groups_own_distinct_physical_parents(self, bs, shards):
        from dataclasses import replace

        from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
            CacheRuntimeContract,
        )

        specs = (
            replace(_spec("kv", block_granularity=64), shard_count=shards),
            _spec("side", block_granularity=4),
            _spec("state", attn_kind="state"),
        )
        packing = {"kv": 2, "side": 3, "state": 1}
        contract = CacheRuntimeContract(
            prefix_granularity=64,
            num_lcm_blocks=128,
            token_capacity=128 * 64,
            group_specs=specs,
            group_page_counts={gid: 128 * count + 1 for gid, count in packing.items()},
            group_packing=packing,
        )
        tables = self._bare(
            _backend(), _fake_pool(specs=specs, runtime_contract=contract)
        )._dummy_group_tables(bs)
        occupied = set()
        for spec in specs:
            pages = tables[spec.group_id][:, -1]
            assert len(set(pages.tolist())) == bs
            parents = set(
                ((pages - 1) // contract.virtual_packing[spec.group_id]).tolist()
            )
            assert not occupied.intersection(parents), spec.group_id
            assert max(parents) < contract.num_lcm_blocks
            occupied.update(parents)

    def test_every_group_gets_a_real_block(self):
        backend = _backend()
        pool = _fake_pool(
            specs=(
                _spec("full_attention", block_granularity=64),
                _spec("sliding_attention", block_granularity=64),
                # state: included
                _spec("linear_attention", attn_kind="state"),
            )
        )
        tables = self._bare(backend, pool)._dummy_group_tables(1)
        assert (set(tables)) == (
            {"full_attention", "sliding_attention", "linear_attention"}
        )
        # Each history group in its own grain, rounded UP: 1000 is not a
        # multiple of 64, so a floor would give 15 and fail here. A state row
        # is its two slots.
        assert (tables["full_attention"].shape) == ((1, 16))
        assert (tables["linear_attention"].shape) == ((1, 2))
        for group_id in ("full_attention", "sliding_attention"):
            _pytest_a_1 = int(tables[group_id].min())
            _pytest_b_2 = 0
            _pytest_msg_3 = (
                f"{group_id}: capture writes KV, so no group may get the "
                "reserved null block"
            )
            assert _pytest_a_1 > _pytest_b_2, _pytest_msg_3
        # The fabricated request starts from the zero state and writes a real block.
        assert tables["linear_attention"][0, 0] == 0
        assert tables["linear_attention"][0, 1] > 0

    def test_width_spans_the_extent_at_a_realistic_magnitude(self):
        """Width is ceil(physical extent / grain), at a size where a silent
        cap would hide -- every other fixture here is a few hundred columns."""
        bare = self._bare(
            _backend(),
            _fake_pool(specs=(_spec("full_attention", block_granularity=64),)),
        )
        bare.config.physical_context_len = 262144
        assert (bare._dummy_group_tables(1)["full_attention"].shape[1]) == (4096)

    def test_sliding_window_group_still_spans_the_whole_extent(self):
        """A sliding group must NOT be narrowed to its window.

        The decode capture helper bounds a sliding row by the window, because
        a decode row describes live cache history. Capture fabricates one
        extend over the whole extent and derives a write column for every
        position in it, so the window bound underflows the table. Measured on
        Inkling: a window-sized ``sliding_attention_0`` row got 6 columns and
        the extend needed 63 -- "extend write locations out of table bounds",
        boot dead. This asserts the width that survives.
        """
        pool = _fake_pool(
            specs=(
                _spec("full_attention", block_granularity=128),
                _spec(
                    "sliding_attention",
                    block_granularity=128,
                    attn_kind="sliding_window",
                    sliding_window_tokens=128,
                ),
            )
        )
        bare = self._bare(_backend(), pool)
        bare.config.physical_context_len = 8192

        tables = bare._dummy_group_tables(1)
        assert (tables["full_attention"].shape[1]) == (64)
        assert (tables["sliding_attention"].shape[1]) == (64), (
            "a sliding window must not narrow a capture row; the window bound is a "
            "decode-side answer to a different question"
        )
        # The bound the runtime actually enforces, restated here so the number
        # above is tied to it: ceil-1 of the largest position in the extend.
        assert ((8192 - 1) // 128) < (tables["sliding_attention"].shape[1])

    def test_width_follows_each_groups_own_geometry(self):
        # DeepSeek V4.1 shape: sibling groups with very different grains. Each
        # gets ceil(extent / its own granularity) -- one rule, no width flag.
        backend = _backend()
        pool = _fake_pool(
            specs=(
                _spec("fine", block_granularity=4),
                _spec("coarse", block_granularity=256),
            )
        )

        # 1000 % 256 != 0, so a floor would give 3 for the coarse group.
        tables = self._bare(backend, pool)._dummy_group_tables(1)

        assert (tables["fine"].shape) == ((1, 250))  # ceil(1000/4)
        assert (tables["coarse"].shape) == ((1, 4))  # ceil(1000/256)
        assert (int(tables["fine"].min())) > (0)
        assert (int(tables["coarse"].min())) > (0)

    def test_hybrid_wrapper_needs_no_child_descent(self):
        # A hybrid wrapper carries no kernel geometry of its own; the one
        # width rule needs none, so the wrapper alone must produce tables
        # for every group, state included.
        wrapper = _backend()
        pool = _fake_pool(
            specs=(
                _spec("full_attention", block_granularity=128),
                _spec("linear_attention", attn_kind="state"),
            )
        )
        tables = self._bare(wrapper, pool)._dummy_group_tables(1)
        assert (set(tables)) == ({"full_attention", "linear_attention"})
        assert (tables["full_attention"].shape) == ((1, 8))  # ceil(1000/128)
        # A state row is its two slots: a null input checkpoint and the live block.
        assert tables["linear_attention"][0, 0] == 0
        assert tables["linear_attention"][0, 1] > 0

    def test_each_capture_row_gets_its_own_block(self):
        """A state group needs one working block per request: two rows sharing
        one silently clobber each other. The runtime check is gated on
        TOKENSPEED_CACHE_DEBUG, so a regression would be silent and this test
        is the guard. Reachable at bs>1, which ``autotune`` produces whenever
        the chunk budget exceeds the model context -- and ``autotune`` runs
        even with the prefill graph disabled."""
        import torch

        from tokenspeed.runtime.layers.attention.backends.state.checkpoint import (
            compute_state_block_indices,
        )

        pool = _fake_pool(
            specs=(
                _spec("full_attention", block_granularity=64),
                _spec("linear_attention", attn_kind="state"),
            )
        )
        bare = self._bare(_backend(), pool)
        bare.config.physical_context_len = 1024
        tables = bare._dummy_group_tables(3)
        for group_id, table in tables.items():
            _pytest_first_4 = table.shape[0]
            _pytest_second_5 = 3
            _pytest_msg_6 = group_id
            assert _pytest_first_4 == _pytest_second_5, _pytest_msg_6
            # The live block the state path writes is the LAST column; the
            # history rows hold one block throughout.
            last_column = table[:, -1].tolist()
            _pytest_first_7 = len(set(last_column))
            _pytest_second_8 = 3
            _pytest_msg_9 = (
                f"{group_id}: rows alias at the column the state path writes, "
                f"got {last_column}"
            )
            assert _pytest_first_7 == _pytest_second_8, _pytest_msg_9
        assert (int(tables["full_attention"].min())) > (0)
        # Strongest form: hand the shipped table to the production helper and
        # let its own uniqueness rule be the assertion.
        compute_state_block_indices(
            tables["linear_attention"],
            torch.zeros(3, dtype=torch.int32),
            validate=True,
            group_id="linear_attention",
        )

    def test_expanded_row_reaches_the_kernels_full_width(self):
        """The width is stated in block granularity, but a stride-deriving
        kernel (trtllm) indexes the whole row. The safety step is the one
        mapping point: the router's ``GroupTableStacks`` expands the raw row
        to the leaf's ``max_num_pages``. Pin that, or the contract the
        deleted width flag protected has no test."""
        from tokenspeed.runtime.layers.attention.backends.paged.group_tables import (
            GroupTableSpec,
            GroupTableStacks,
        )

        spec = _spec("full_attention", block_granularity=128)
        bare = self._bare(_backend(), _fake_pool(specs=(spec,)))
        bare.config.physical_context_len = 8192
        tables = bare._dummy_group_tables(1)

        max_num_pages = -(-8192 // 64)
        stacks = GroupTableStacks(
            [
                GroupTableSpec(
                    "full_attention",
                    block_granularity=128,
                    kernel_page_size=64,
                    max_num_pages=max_num_pages,
                    atom_pages_per_block=2,
                )
            ],
            max_bs=1,
            max_tokens_per_req=1,
            max_extend_tokens=0,
            device="cpu",
        )
        stacks.fill(1, 1, dict(tables))
        expanded = stacks.table("full_attention", 1)

        assert (expanded.shape[1]) == (max_num_pages), (
            "the expanded row must span the width the kernel derives from " "max_kv_len"
        )
        assert (int(expanded.min())) > (0)

        # Padded max_num_pages: TRTLLM-MLA rounds its width up to a block
        # constraint, so the expansion tail is zero-filled past the live
        # range. The contract is "no null block INSIDE the live range"; a
        # blanket min() > 0 passes above only because 8192/128*2 lands exactly
        # on 128, an arithmetic accident this case removes.
        stacks = GroupTableStacks(
            [
                GroupTableSpec(
                    "full_attention",
                    block_granularity=128,
                    kernel_page_size=64,
                    max_num_pages=130,
                    atom_pages_per_block=2,
                )
            ],
            max_bs=1,
            max_tokens_per_req=1,
            max_extend_tokens=0,
            device="cpu",
        )
        stacks.fill(1, 1, dict(tables))
        padded = stacks.table("full_attention", 1)
        live = -(-8192 // 64)
        assert (padded.shape[1]) == (130)
        assert (int(padded[:, :live].min())) > (
            0
        ), "the live prefix must never contain the reserved null block"
        assert (int(padded[:, live:].abs().sum())) == (
            0
        ), "the tail past the live range is the zero-filled null page"

    def _dummy_batch_probe(
        self,
        *,
        num_tokens,
        context_len,
        physical,
        specs,
        capture_bs,
        arena_blocks=64,
        query_shard=(1, 0),
        drafter=None,
        draft_backend=None,
    ):
        """Drive make_dummy_batch to the backend hand-off and record it.

        Stops at ``init_forward_metadata`` -- one statement past everything
        the capture path builds -- so the real ``CacheBatchMetadata`` and the
        real ``block_tables_from_forward_op`` run on the way. Those enforce
        int32, row count against the batch, non-zero width, contract group
        order, and every entry inside ``group_page_counts - 1``; a capture
        they refuse kills the boot, so they are the assertion.
        """

        import torch

        from tokenspeed.runtime.execution.input_buffer import InputBuffers
        from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
            CacheRuntimeContract,
        )

        # The contract requires group_page_counts == num_lcm_blocks * packing
        # + 1; the +1 is the reserved null block every table can point at.
        num_lcm_blocks = arena_blocks
        contract = CacheRuntimeContract(
            prefix_granularity=64,
            num_lcm_blocks=num_lcm_blocks,
            token_capacity=num_lcm_blocks * 64,
            group_specs=tuple(specs),
            group_page_counts={str(sp.group_id): num_lcm_blocks + 1 for sp in specs},
            group_packing={str(sp.group_id): 1 for sp in specs},
        )
        pg = self.PrefillGraph.__new__(self.PrefillGraph)
        pg.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=False, device="cpu"
        )
        pg.attn_backend = _backend()
        pg.token_to_kv_pool = _fake_pool(specs=tuple(specs), runtime_contract=contract)
        pg.config = SimpleNamespace(
            device="cpu",
            context_len=context_len,
            physical_context_len=physical,
            world_size=1,
            query_shard_size=query_shard[0],
            query_shard_rank=query_shard[1],
        )
        pg.dp_size = 1
        pg.drafter = drafter
        pg.input_buffers = InputBuffers(
            max_bs=16,
            max_num_tokens=4096,
            state_write_padding_pool_index=0,
            device="cpu",
        )
        pg.block_table = torch.zeros(16, 64, dtype=torch.int32)

        seen = {}

        def _record(**kwargs):
            seen.update(kwargs)
            # The row-constant table is legal only for a prefix-free extend:
            # with history the state gather resolves in == out and refuses.
            seen["max_prefix"] = int(pg.input_buffers.extend_prefix_lens_cpu.max())

        pg.attn_backend.init_forward_metadata = _record
        requests = -(-num_tokens // context_len) if capture_bs is None else capture_bs
        if draft_backend is None:
            ctx = pg.make_dummy_batch(num_tokens, requests)
        else:
            ctx = pg.make_dummy_draft_batch(num_tokens, requests, draft_backend)
        bs = ctx.bs
        ib = pg.input_buffers
        assert (ib.request_token_history_input_lengths_buf[:bs].tolist()) == (
            ib.extend_seq_lens_cpu[:bs].tolist()
        )
        assert (ib.input_start_offsets_buf[0].item()) == (0)
        assert (ib.input_start_offsets_buf[bs].item()) == (num_tokens)
        assert ib.active_request_mask_buf[:bs].all().item()
        assert (ctx.attn_backend) is (pg.attn_backend)
        assert (ctx.token_to_kv_pool) is (pg.token_to_kv_pool)
        seen["ctx"] = ctx
        return seen

    def test_make_dummy_batch_tables_survive_the_cache_contract(self):
        """The real validator sees the tables, and rows track the batch."""
        spec = _spec("full_attention", block_granularity=64)
        # 2048 tokens over a 960 context is three fabricated requests, so a
        # rule that collapsed rows to one would be visible here.
        seen = self._dummy_batch_probe(
            num_tokens=2048,
            context_len=960,
            physical=1024,
            specs=(spec,),
            capture_bs=None,
        )
        tables = seen["block_tables"]
        table = tables["full_attention"]
        assert (table.shape[0]) == (3), "one row per fabricated request"
        # physical (1024), not the user-facing context_len (960): 16 vs 15.
        assert (table.shape[1]) == (16)
        assert (int(table.min())) > (0)
        # The dummy tables travel bridge-packed (one storage, contract order);
        # the cache-metadata object itself no longer rides to backends.
        assert ("cache_metadata") not in (seen)
        # The tables are built on the host; the packer's output is what the
        # backend gets, and it must land on the configured device. Nothing
        # else re-places them, so this assertion is the whole device contract.
        assert (table.device.type) == ("cpu")
        assert (seen["max_prefix"]) == (0), "capture fabricates no prefix"

    def test_explicit_request_count_uses_balanced_nonempty_placeholder_rows(
        self, subtests
    ):
        spec = _spec("full_attention", block_granularity=64)
        seen = self._dummy_batch_probe(
            num_tokens=1737,
            context_len=2048,
            physical=2048,
            specs=(spec,),
            capture_bs=2,
        )
        assert (seen["extend_seq_lens_cpu"].tolist()) == ([869, 868])
        assert (seen["block_tables"]["full_attention"].shape[0]) == (2)
        for tokens, bs in [(1, 2), (1737, 0), (1737, 17), (4096, 1)]:
            with subtests.test(tokens=tokens, bs=bs):
                with pytest.raises((ValueError), match=("token/context capacity")):
                    self._dummy_batch_probe(
                        num_tokens=tokens,
                        context_len=2048,
                        physical=2048,
                        specs=(spec,),
                        capture_bs=bs,
                    )

    def test_a_query_sharding_engine_shards_the_dummy_extend(self):
        """The one extend form a query-sharding engine runs is the sharded
        one, so the autotune's dummy carries the plan a real extend of these
        rows would -- on the context and in the metadata hand-off -- and an
        engine that does not shard carries none."""
        import torch

        from tokenspeed.runtime.execution.query_shard import QueryShardPlan

        spec = _spec("full_attention", block_granularity=64)
        seen = self._dummy_batch_probe(
            num_tokens=1737,
            context_len=2048,
            physical=2048,
            specs=(spec,),
            capture_bs=2,
            query_shard=(4, 3),
        )
        plan = seen["ctx"].query_shard
        expected = QueryShardPlan.from_forward(
            total_tokens=1737, input_lengths=[869, 868], size=4, rank=3, device="cpu"
        )
        assert plan.rank == 3 and plan.row_counts == expected.row_counts
        assert torch.equal(plan.local_row_ids, expected.local_row_ids)
        assert (seen["query_shard"]) is (plan)
        assert (sum(plan.row_counts)) == (1737)
        assert (plan.local_rows) == (plan.row_counts[3])
        # The whole span still fills the buffers and the metadata; the model
        # takes its rows (ModelExecutor.autotune).
        assert (seen["num_tokens"]) == (1737)
        assert (seen["extend_seq_lens_cpu"].tolist()) == ([869, 868])
        unsharded = self._dummy_batch_probe(
            num_tokens=1737,
            context_len=2048,
            physical=2048,
            specs=(spec,),
            capture_bs=2,
        )
        assert (unsharded["ctx"].query_shard) is None
        assert (unsharded["query_shard"]) is None

    def test_the_drafter_dummy_batch_prepares_the_draft_from_the_same_tables(self):
        """The unsharded drafter's capture runs over a dummy extend whose draft
        metadata comes from the same tables and lengths as the target's,
        through the live extend's two-step prep."""
        import torch

        from tokenspeed.runtime.execution.drafter.base import BaseDrafter
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        class Drafter(BaseDrafter):
            def __init__(self) -> None:
                super().__init__(spec_num_tokens=4, spec_num_steps=3)
                self.draft_seq_lens_buf = torch.zeros(16, dtype=torch.int32)

        calls = []
        draft_backend = _backend(
            query_sharded=False,
            init_forward_metadata=lambda **kwargs: calls.append(("init", kwargs)),
            refresh_decode_metadata=lambda *args, **kwargs: calls.append(
                ("refresh", args, kwargs)
            ),
        )
        drafter = Drafter()
        spec = _spec("full_attention", block_granularity=64)
        seen = self._dummy_batch_probe(
            num_tokens=1737,
            context_len=2048,
            physical=2048,
            specs=(spec,),
            capture_bs=2,
            drafter=drafter,
            draft_backend=draft_backend,
        )
        assert [call[0] for call in calls] == ["init", "refresh"]
        (_, init), (_, refresh_args, refresh) = calls
        assert init["bs"] == 2 and init["num_extends"] == 2
        assert init["forward_mode"] == ForwardMode.EXTEND
        assert init["block_tables"] is seen["block_tables"]
        assert init["extend_seq_lens_cpu"].tolist() == [869, 868]
        # Step two: the decode metadata of the round's later steps.
        assert refresh_args[:2] == (2, 2)
        assert refresh_args[3].tolist() == [869, 868]
        assert refresh["forward_mode"] == ForwardMode.DECODE
        assert refresh["block_tables"] is seen["block_tables"]
        assert drafter.draft_seq_lens_buf[:2].tolist() == [869, 868]
        assert drafter.round_block_tables is seen["block_tables"]

    def test_real_active_page_backend_gets_positions_alongside_its_tables(self):
        """A backend that validates live-page geometry (V4) is told how many
        tokens the batch carries and handed the live positions slice, and it
        still gets the metadata-derived tables. The decode wrapper is not
        consulted: capture builds its own distinct-block tables."""
        spec = _spec("full_attention", block_granularity=64)
        seen = self._dummy_batch_probe(
            num_tokens=128,
            context_len=960,
            physical=1024,
            specs=(spec,),
            capture_bs=None,
        )
        assert (seen["num_tokens"]) == (128)
        assert (seen["positions"].shape[0]) == (128)
        assert ("full_attention") in (seen["block_tables"])

    def test_block_ids_are_checked_against_the_groups_real_block_count(
        self, monkeypatch
    ):
        """The probe's default arena has ~20x slack, so an id error would not
        reach the packer. Shrink it until the bound is tight and confirm the
        packer -- not this test -- is what rejects an out-of-range id.
        Capture scans its tables whatever TOKENSPEED_VALIDATE_PAGE_IDS says."""
        monkeypatch.setenv("TOKENSPEED_VALIDATE_PAGE_IDS", "0")
        spec = _spec("full_attention", block_granularity=64)
        # 2 blocks + the reserved null one: bs=2 fits, bs=3 does not.
        self._dummy_batch_probe(
            num_tokens=1920,
            context_len=960,
            physical=1024,
            specs=(spec,),
            capture_bs=None,
            arena_blocks=2,
        )
        with pytest.raises((ValueError)) as caught:
            self._dummy_batch_probe(
                num_tokens=2880,
                context_len=960,
                physical=1024,
                specs=(spec,),
                capture_bs=None,
                arena_blocks=2,
            )
        assert ("page ID outside") in (str(caught.value))

    def test_ceiling_is_exact_at_the_residue_that_distinguishes_it(self):
        """Pin the rounding at the only residue where it shows.

        Every other fixture here uses an extent where ceil(N/g) == ceil((N-1)/g),
        so an off-by-one in the extent is invisible. At physical % grain == 1 the
        two differ, and one column short is the "extend write locations out of
        table bounds" dead boot.
        """
        spec = _spec("full_attention", block_granularity=64)
        bare = self._bare(_backend(), _fake_pool(specs=(spec,)))
        bare.config.physical_context_len = 4097

        cols = bare._dummy_group_tables(1)["full_attention"].shape[1]
        assert (cols) == (65)  # ceil(4097/64); extent-1 would give 64
        # Restate the bound the runtime enforces so the constant is tied to it.
        assert (cols) > ((4097 - 1) // 64)

    def test_degenerate_extent_still_yields_one_column(self):
        """A non-positive extent is not reachable through ServerArgs, but the
        clamp is what keeps a zero-width table -- which the contract packer
        rejects outright -- from being the failure mode."""
        spec = _spec("full_attention", block_granularity=64)
        bare = self._bare(_backend(), _fake_pool(specs=(spec,)))
        for extent in (0, -8):
            bare.config.physical_context_len = extent
            _pytest_first_10 = bare._dummy_group_tables(1)["full_attention"].shape[1]
            _pytest_second_11 = 1
            _pytest_msg_12 = extent
            assert _pytest_first_10 == _pytest_second_11, _pytest_msg_12

    def test_pool_without_groups_is_empty(self):
        backend = _backend()
        pool = _fake_pool(specs=())
        assert (self._bare(backend, pool)._dummy_group_tables(1)) == ({})

    def test_mla_target_gets_tables_from_the_pool_alone(self):
        """No backend gate: the pool's published specs are the only key.
        Gating capture metadata on a backend flag handed MLA targets a dummy
        batch with no metadata, which they refuse -- Kimi-K2.5 ran every eval
        on eager prefill before the gate was removed."""
        backend = _backend()
        pool = _fake_pool(specs=(_spec("full_attention", block_granularity=128),))
        tables = self._bare(backend, pool)._dummy_group_tables(2)
        assert (set(tables)) == ({"full_attention"})
        # Scheduler-table columns span block_granularity: ceil(1000/128).
        assert (tables["full_attention"].shape) == ((2, 8))
        assert (int(tables["full_attention"].min())) > (0), (
            "MLA rejects the null block in live metadata, so capture needs a "
            "real writable block"
        )

    def test_runtime_contract_pool_is_eligible_for_capture(self):
        from unittest import mock

        inner_model = SimpleNamespace(embed_tokens=object())
        model_runner = SimpleNamespace(
            model=SimpleNamespace(model=inner_model),
            model_config=SimpleNamespace(requires_request_token_history=False),
            is_generation=True,
            is_multimodal=False,
        )
        config = SimpleNamespace(
            enforce_eager=False,
            disable_prefill_graph=False,
            data_parallel_size=1,
        )
        pool = _fake_pool(runtime_contract=object())
        with (
            mock.patch(
                "tokenspeed.runtime.execution.prefill_graph.get_prefill_token_buckets",
                return_value=[64],
            ),
            mock.patch.object(self.PrefillGraph, "capture") as capture,
        ):
            graph = self.PrefillGraph(
                model_runner=model_runner,
                attn_backend=object(),
                token_to_kv_pool=pool,
                input_buffers=object(),
                config=config,
                memory_saver_adapter=TorchMemorySaverAdapter.create(
                    enable=False, device="cpu"
                ),
            )

        assert not (graph.disable)
        capture.assert_not_called()

        model_runner.model_config.requires_request_token_history = True
        with (
            mock.patch(
                "tokenspeed.runtime.execution.prefill_graph.get_prefill_token_buckets",
                return_value=[64],
            ),
            mock.patch.object(self.PrefillGraph, "capture"),
        ):
            graph = self.PrefillGraph(
                model_runner=model_runner,
                attn_backend=object(),
                token_to_kv_pool=pool,
                input_buffers=object(),
                config=config,
                memory_saver_adapter=TorchMemorySaverAdapter.create(
                    enable=False, device="cpu"
                ),
            )
        assert graph.disable


class TestCaptureFailureIsLoudTest:
    """A capture the dummy-batch machinery cannot serve must stop the boot.

    Degrading here is what let a whole model family run eager prefill with a
    warning nobody read: the warning was indistinguishable from the families
    that are deliberately eager.
    """

    def setup_method(self):
        try:
            import torch

            from tokenspeed.runtime.execution.prefill_graph import PrefillGraph
        except (ImportError, ModuleNotFoundError) as exc:
            pytest.skip(f"needs torch + runtime deps: {exc}")
        self.torch = torch
        self.PrefillGraph = PrefillGraph

    def _bare(self, raises=None):
        pg = self.PrefillGraph.__new__(self.PrefillGraph)
        pg.disable = False
        pg.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=False, device="cpu"
        )
        pg.capture_buckets = [4]
        pg._captures = {}
        pg._encoders = {}
        pg._decoders = {}
        pg._narrowing = None
        pg.attn_backend = SimpleNamespace(
            init_prefill_graph_state=lambda **kwargs: None
        )
        pg.token_to_kv_pool = SimpleNamespace(layerwise_load_tracker=None)
        pg.block_table = self.torch.zeros(4, 4, dtype=self.torch.int32)
        pg.config = SimpleNamespace(
            device="cpu",
            world_group=None,
            world_size=1,
            max_num_seqs=4,
            data_parallel_size=1,
        )
        pg.inner_model = SimpleNamespace(
            embed_tokens=SimpleNamespace(
                weight=self.torch.zeros(2, 8, dtype=self.torch.float32)
            )
        )

        def _capture_all_buckets(_decode_wrapper, _entries, _observer):
            if raises is not None:
                raise raises

        pg._capture_all_buckets = _capture_all_buckets
        return pg

    def test_capture_failure_propagates_untouched(self):
        """Nothing between the backend and the operator: same exception object,
        same traceback. ``capture`` has no handler at all, so a partial ladder
        cannot be left behind -- the boot dies with it."""
        cause = RuntimeError("backend refused the dummy batch")
        pg = self._bare(raises=cause)
        with pytest.raises((RuntimeError)) as caught:
            pg.capture(None, entries=None, observer=NULL_MEMORY_DELTA_OBSERVER)
        assert (caught.value) is (cause)

    def test_successful_capture_does_not_raise(self):
        self._bare().capture(None, entries=None, observer=NULL_MEMORY_DELTA_OBSERVER)


class TestNarrowingPrefillGraphTest:
    """A NarrowingPrefillModel is captured as encoder graphs per token bucket
    plus decoder graphs per decoder-row bucket around its eager narrowing
    stage; replay sequences the three and falls back to an eager decoder
    stage above the largest decoder bucket."""

    def setup_method(self):
        try:
            import torch

            from tokenspeed.runtime.execution import prefill_graph
        except (ImportError, ModuleNotFoundError) as exc:
            pytest.skip(f"needs torch + runtime deps: {exc}")
        self.torch = torch
        self.mod = prefill_graph

    def test_window_ladder_covers_short_tails_and_coarsens_for_large_batches(self):
        buckets = self.mod.get_decoder_row_buckets
        assert buckets(128, default_max=4096, capacity=8192, capture_sizes=None) == [
            1,
            2,
            4,
            8,
            16,
            32,
            64,
            *range(128, 2048, 128),
            *range(2048, 4097, 256),
        ]
        assert buckets(128, default_max=1024, capacity=300, capture_sizes=[]) == [
            1,
            2,
            4,
            8,
            16,
            32,
            64,
            128,
            256,
            300,
        ]
        assert buckets(128, default_max=48, capacity=128, capture_sizes=None) == [
            1,
            2,
            4,
            8,
            16,
            32,
            48,
        ]

    def test_decoder_override_uses_exact_sizes_within_the_real_batch_budget(self):
        buckets = self.mod.get_decoder_row_buckets
        assert buckets(
            128, default_max=64, capacity=256, capture_sizes=[96, 16, 96]
        ) == [16, 96]
        for invalid in ([0], [-1], [257], [1.5], [True]):
            with pytest.raises(ValueError, match="decoder-capture-token-sizes"):
                buckets(128, default_max=64, capacity=256, capture_sizes=invalid)

    def _model(self, rows, calls):
        torch = self.torch

        class State:
            def __init__(self, rows):
                self.rows = rows

            def land_into(self, dst):
                calls.append(("land", self.rows, dst.rows))

        class Model:
            max_decoder_rows_per_request = 128

            def encoder_forward(self, input_ids, positions, ctx, **model_kwargs):
                return State(input_ids.shape[0])

            def narrowing_forward(self, state, ctx):
                calls.append(("narrow", state.rows, ctx.input_num_tokens))
                return State(rows)

            def decoder_forward(self, state, ctx):
                calls.append(("decoder eager", state.rows, ctx.input_num_tokens))
                return torch.zeros(state.rows, 2), []

            def finish_forward(self, hidden, captured, ctx):
                calls.append(("finish", hidden.shape[0], ctx.input_num_tokens))
                return hidden, None

            def decoder_rows(self, ctx):
                return rows

            def allocate_decoder_state(self, rows):
                return State(rows)

        return Model(), State

    def test_protocol_detection_sizes_the_decoder_ladder(self):
        from unittest import mock

        model, _ = self._model(128, [])
        assert isinstance((model), (self.mod.NarrowingPrefillModel))
        assert not isinstance(
            (SimpleNamespace(embed_tokens=object())), (self.mod.NarrowingPrefillModel)
        )
        for inner, expected_buckets in (
            (model, [1, 2, 4, 8, 16, 32, 64, 128, 256, 384]),
            (SimpleNamespace(embed_tokens=object()), []),
        ):
            inner.embed_tokens = object()
            model_runner = SimpleNamespace(
                model=SimpleNamespace(model=inner),
                model_config=SimpleNamespace(requires_request_token_history=False),
                is_generation=True,
                is_multimodal=False,
            )
            config = SimpleNamespace(
                enforce_eager=False,
                disable_prefill_graph=False,
                data_parallel_size=1,
                max_num_seqs=3,
                context_len=512,
                chunked_prefill_size=1024,
                prefill_graph_decoder_capture_token_sizes=None,
            )
            with (
                mock.patch.object(
                    self.mod, "get_prefill_token_buckets", return_value=[64, 256, 1024]
                ),
                mock.patch.object(self.mod.PrefillGraph, "capture"),
            ):
                graph = self.mod.PrefillGraph(
                    model_runner=model_runner,
                    attn_backend=object(),
                    token_to_kv_pool=_fake_pool(runtime_contract=object()),
                    input_buffers=object(),
                    config=config,
                    memory_saver_adapter=TorchMemorySaverAdapter.create(
                        enable=False, device="cpu"
                    ),
                )
            assert not (graph.disable)
            assert (graph._narrowing) is (inner if expected_buckets else None)
            assert (graph.decoder_buckets) == (expected_buckets)

    def test_narrowing_model_enables_split_graph_under_attention_dp(self):
        """Under attention DP the control plane carries global_decoder_rows, so
        narrowing models keep their split encoder/decoder graph ladders with
        per-rank request capacity."""
        from unittest import mock

        model, _ = self._model(128, [])
        for inner, expected_buckets in (
            (model, [1, 2, 4, 8, 16, 32, 64, 128, 256]),
            (SimpleNamespace(embed_tokens=object()), []),
        ):
            inner.embed_tokens = object()
            model_runner = SimpleNamespace(
                model=SimpleNamespace(model=inner),
                model_config=SimpleNamespace(
                    requires_request_token_history=False, is_multimodal_active=False
                ),
                is_generation=True,
                is_multimodal=False,
            )
            config = SimpleNamespace(
                enforce_eager=False,
                disable_prefill_graph=False,
                data_parallel_size=2,
                max_num_seqs=8,
                context_len=512,
                chunked_prefill_size=1024,
                prefill_graph_decoder_capture_token_sizes=None,
            )
            with (
                mock.patch.object(
                    self.mod, "get_prefill_token_buckets", return_value=[64, 256]
                ),
                mock.patch.object(self.mod.PrefillGraph, "capture"),
            ):
                graph = self.mod.PrefillGraph(
                    model_runner=model_runner,
                    attn_backend=object(),
                    token_to_kv_pool=_fake_pool(runtime_contract=object()),
                    input_buffers=object(),
                    config=config,
                    memory_saver_adapter=TorchMemorySaverAdapter.create(
                        enable=False, device="cpu"
                    ),
                )
            assert not (graph.disable)
            assert (graph.decoder_buckets) == (expected_buckets)

    def _bare(self, model, State, decoder_buckets, calls):
        pg = self.mod.PrefillGraph.__new__(self.mod.PrefillGraph)
        pg.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=False, device="cpu"
        )
        pg._narrowing = model
        pg._dp_stage_live_counts = None
        pg.decoder_buckets = decoder_buckets
        pg.dp_size = 1
        pg.disable = False
        pg._captured_hidden_mode = self.mod.CaptureHiddenMode.NULL
        pg._engaged_logged = set()
        pg._expert_load_rows = None
        pg.config = SimpleNamespace(world_size=1, global_rank=0)
        pg.attn_backend = SimpleNamespace(
            step_counter=None,
            prepare_prefill_metadata=lambda *args, **kwargs: False,
            prefill_graph_scope=contextlib.nullcontext,
        )
        pg._encoders = {
            256: self.mod.CapturedEncoder(
                SimpleNamespace(
                    replay=lambda valid_rows, noted_waits_done: calls.append(
                        ("encoder", valid_rows)
                    )
                ),
                State(256),
            )
        }
        pg._decoders = {
            rows: self.mod.CapturedDecoder(
                SimpleNamespace(
                    replay=lambda valid_rows, noted_waits_done, rows=rows: (
                        calls.append(("decoder graph", rows, valid_rows))
                    )
                ),
                State(rows),
                self.mod.CapturedForward(self.torch.zeros(rows, 2), []),
            )
            for rows in decoder_buckets
        }
        pg._captures = {}
        return pg

    def _ctx(self, num_tokens):
        from tokenspeed.runtime.execution.context import ForwardContext
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        return ForwardContext(
            attn_backend=None,
            token_to_kv_pool=None,
            bs=1,
            num_extends=1,
            output_layout=ForwardOutputLayout(1, 1, 0, 1),
            input_num_tokens=num_tokens,
            forward_mode=ForwardMode.EXTEND,
        )

    def test_replay_sequences_encoder_narrowing_and_decoder_graph(self):
        calls = []
        model, State = self._model(100, calls)
        pg = self._bare(model, State, [64, 192], calls)
        ctx = self._ctx(200)
        encoder, decoder = pg.select_buckets(ctx)
        assert (encoder, decoder) == (256, 192)
        hidden, aux = pg._replay_narrowed(
            encoder, ctx, 200, decoder_bucket=decoder, noted_waits_done=False
        )
        assert (calls) == (
            [
                # The encoder replays over the padded bucket with the real
                # token count as its valid rows; the narrowing stage runs
                # eager under the bucket-pinned ambient ctx on the encoder's
                # padded output; the decoder graph replays over the smallest
                # fitting bucket with the narrowed row count as its valid
                # rows; the finish stage sees the pin lifted.
                ("encoder", 200),
                ("narrow", 256, 256),
                ("land", 100, 192),
                ("decoder graph", 192, 100),
                ("finish", 100, 200),
            ]
        )
        assert (hidden.shape) == ((100, 2))
        assert (aux) is None
        assert (ctx.input_num_tokens) == (200), "the pin is restored"

    @pytest.mark.parametrize("rows", [0, 200])
    def test_empty_or_uncovered_local_decoder_runs_eager(self, rows):
        calls = []
        model, State = self._model(rows, calls)
        pg = self._bare(model, State, [64, 192], calls)
        ctx = self._ctx(256)
        encoder, decoder = pg.select_buckets(ctx)
        assert (encoder, decoder) == (256, None)
        hidden, _ = pg._replay_narrowed(
            encoder, ctx, 256, decoder_bucket=decoder, noted_waits_done=False
        )
        assert (calls) == (
            [
                ("encoder", 256),
                ("narrow", 256, 256),
                ("decoder eager", rows, 256),
                ("finish", rows, 256),
            ]
        )
        assert hidden.shape == (rows, 2)

    def test_narrowing_disagreeing_with_the_metadata_is_fatal(self):
        calls = []
        model, State = self._model(100, calls)
        model.decoder_rows = lambda ctx: 99
        pg = self._bare(model, State, [192], calls)
        with pytest.raises((RuntimeError), match=("narrowing yielded 100 rows")):
            pg._replay_narrowed(
                256, self._ctx(200), 200, decoder_bucket=192, noted_waits_done=False
            )

    def _dp_graph(self):
        model, state = self._model(0, [])
        graph = self._bare(model, state, [64, 128], [])
        graph.dp_size = 4
        graph.disable = False
        graph.capture_buckets = [256]
        graph._dp_stage_live_counts = self.torch.ones(2, dtype=self.torch.int32)
        graph.config = SimpleNamespace(
            world_size=4, spec_algo="DSPARK", spec_num_tokens=6
        )
        return graph

    def test_stage_filter_restores_eager_routing_after_failure(self):
        graph = self._dp_graph()
        counts = graph._dp_stage_live_counts
        with pytest.raises(RuntimeError, match="replay failed"):
            with graph._stage_rows(6, 128):
                assert counts.tolist() == [6, 128]
                raise RuntimeError("replay failed")
        assert counts.tolist() == [1, 1]
        with pytest.raises(ValueError, match="exceed"):
            with graph._stage_rows(129, 128):
                pass

    def test_dp_stages_refresh_the_same_filter_seen_by_real_captured_kernels(self):
        torch = self.torch
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA graph replay")
        graph = self._dp_graph()
        counts = torch.ones(2, dtype=torch.int32, device="cuda")
        graph._dp_stage_live_counts = counts
        encoder = self.mod.BreakableCapture()
        decoder = self.mod.BreakableCapture()
        with encoder:
            encoder_seen = counts.clone()
        with decoder:
            decoder_seen = counts.expand(128, 2).clone()
        ctx = self._ctx(200)
        ctx.global_num_tokens = [200, 6, 0, 64]
        ctx.global_bs = [1, 1, 0, 1]
        ctx.global_num_decodes = [0, 1, 0, 0]
        ctx.all_decode_or_idle = False
        for live_rows in (100, 0, 6, 128):
            model, State = self._model(live_rows, [])
            graph._narrowing = model
            # This rank can have fewer rows than either agreed capacity.
            graph._encoders[256] = self.mod.CapturedEncoder(encoder, State(256))
            graph._decoders[128] = self.mod.CapturedDecoder(
                decoder, State(128), self.mod.CapturedForward(decoder_seen, [])
            )
            hidden, _ = graph._replay_narrowed(
                256, ctx, 200, decoder_bucket=128, noted_waits_done=False
            )
            assert encoder_seen.tolist() == [200, 256]
            assert decoder_seen[0].tolist() == (
                [1, 1] if live_rows == 128 else [live_rows, 128]
            )
            assert hidden.shape == (live_rows, 2)
            assert counts.tolist() == [1, 1]
            assert ctx.input_num_tokens == 200
            assert ctx.global_num_tokens == [200, 6, 0, 64]

    def _make_dp_rank(self, rank, world_size, local_decoder_rows, events):
        """Construct one simulated DP rank sharing the narrowing graph contract."""
        from tokenspeed.runtime.execution.breakable_cuda_graph import (
            current_forward_ctx,
        )
        from tokenspeed.runtime.execution.forward_batch_info import CaptureHiddenMode

        torch = self.torch

        class State:
            def __init__(self, rows):
                self.rows = rows
                self.buf = torch.full((rows, 2), float("nan"))

            def land_into(self, dst):
                dst.buf[: self.rows].fill_(1.0)
                if self.rows < dst.rows:
                    dst.buf[self.rows :].zero_()
                events.append(("land", rank, self.rows, dst.rows))

        class Model:
            max_decoder_rows_per_request = 128

            def encoder_forward(self, input_ids, positions, ctx, **model_kwargs):
                events.append(
                    (
                        "encoder eager",
                        rank,
                        input_ids.shape[0],
                        list(ctx.global_num_tokens),
                        list(ctx.global_decoder_rows),
                    )
                )
                return State(input_ids.shape[0])

            def narrowing_forward(self, state, ctx):
                events.append(
                    (
                        "narrow",
                        rank,
                        state.rows,
                        list(ctx.global_num_tokens),
                        list(ctx.global_decoder_rows),
                    )
                )
                return State(local_decoder_rows)

            def decoder_forward(self, state, ctx):
                events.append(
                    (
                        "decoder eager",
                        rank,
                        state.rows,
                        list(ctx.global_num_tokens),
                        list(ctx.global_decoder_rows),
                    )
                )
                return torch.zeros(state.rows, 2), []

            def finish_forward(self, hidden, captured, ctx):
                events.append(
                    (
                        "finish",
                        rank,
                        hidden.shape[0],
                        list(ctx.global_num_tokens),
                        list(ctx.global_decoder_rows),
                    )
                )
                return hidden, None

            def decoder_rows(self, ctx):
                return local_decoder_rows

            def allocate_decoder_state(self, rows):
                return State(rows)

        pg = self.mod.PrefillGraph.__new__(self.mod.PrefillGraph)
        pg.disable = False
        pg.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=False, device="cpu"
        )
        pg._narrowing = Model()
        pg._dp_stage_live_counts = None
        pg._dp_stage_group = None
        pg.capture_buckets = [64, 128, 256]
        pg.decoder_buckets = [64, 192]
        pg.dp_size = world_size
        pg._engaged_logged = set()
        pg._expert_load_rows = None
        pg._captured_hidden_mode = CaptureHiddenMode.NULL
        pg._captured_load_tracker = None
        pg._multimodal_input_embeds = None
        pg._compute_input_embeddings = lambda ids, ctx, *, request_token_history: (
            torch.ones(ids.shape[0], 2)
        )
        pg._input_embeds_buf = torch.full((256, 2), float("nan"))
        dummy_fills = []

        def fill_dummy(batch_size, total_tokens):
            dummy_fills.append((batch_size, total_tokens))
            pg.input_buffers.input_ids_buf[:total_tokens].fill_(1)
            pg.input_buffers.positions_buf[:total_tokens].zero_()

        pg.input_buffers = SimpleNamespace(
            input_ids_buf=torch.zeros(256, dtype=torch.int64),
            positions_buf=torch.zeros(256, dtype=torch.int64),
            req_pool_indices_buf=torch.zeros(8, dtype=torch.int64),
            seq_lens_buf=torch.zeros(8, dtype=torch.int32),
            ngram_model_kwargs=lambda n: {},
            fill_dummy_decode_buffers=fill_dummy,
            _dummy_fills=dummy_fills,
        )
        pg.token_to_kv_pool = SimpleNamespace(
            layerwise_load_tracker=None, layer_accesses_wait_for_load=False
        )
        pg.config = SimpleNamespace(
            world_size=world_size,
            global_rank=rank,
            model_is_mrope=False,
        )
        pg.attn_backend = SimpleNamespace(
            step_counter=None,
            prefill_graph_scope=contextlib.nullcontext,
            refresh_decode_metadata=lambda *a, **k: None,
        )
        pg.text_model = SimpleNamespace(
            lm_head=None,
            logits_processor=lambda ids, h, head, meta, aux: h,
        )

        def make_enc_replay(bucket):
            def replay(valid_rows, noted_waits_done):
                ctx = current_forward_ctx()
                events.append(
                    (
                        "encoder",
                        rank,
                        bucket,
                        valid_rows,
                        list(ctx.global_num_tokens),
                        list(ctx.global_decoder_rows),
                    )
                )

            return replay

        def make_dec_replay(dec_bucket, statics):
            def replay(valid_rows, noted_waits_done):
                ctx = current_forward_ctx()
                assert not torch.isnan(statics.buf).any()
                if valid_rows < dec_bucket:
                    assert torch.count_nonzero(statics.buf[valid_rows:]) == 0
                events.append(
                    (
                        "decoder graph",
                        rank,
                        dec_bucket,
                        valid_rows,
                        list(ctx.global_num_tokens),
                        list(ctx.global_decoder_rows),
                    )
                )

            return replay

        pg._encoders = {
            b: self.mod.CapturedEncoder(
                SimpleNamespace(replay=make_enc_replay(b)), State(b)
            )
            for b in pg.capture_buckets
        }
        pg._decoders = {}
        for d in pg.decoder_buckets:
            statics = State(d)
            pg._decoders[d] = self.mod.CapturedDecoder(
                SimpleNamespace(replay=make_dec_replay(d, statics)),
                statics,
                self.mod.CapturedForward(torch.zeros(d, 2), []),
            )
        pg._captures = {}
        return pg

    def test_dp_multi_rank_heterogeneous_decoder_rows_agree_on_graph_route_and_bucket(
        self,
    ):
        """4 DP ranks with heterogeneous decoder_rows (including 0 incomplete
        and an IDLE rank via execute_idle_forward) agree on the exact encoder
        and decoder buckets with zero Gloo collective, bake [decoder_bucket]*4
        in decoder collectives, and scrub padded tails."""
        from tokenspeed.runtime.execution.context import ForwardContext
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
        from tokenspeed.runtime.execution.model_executor import ModelExecutor
        from tokenspeed.runtime.execution.types import DpForwardMetadata

        tokens = [120, 80, 200, 0]
        batch_sizes = [1, 3, 2, 0]
        num_extends = [1, 3, 2, 0]
        dec_rows = [100, 0, 64, 0]
        events_by_rank = [[] for _ in range(4)]
        ranks = [
            self._make_dp_rank(r, 4, dec_rows[r], events_by_rank[r]) for r in range(4)
        ]

        for r in range(4):
            meta = DpForwardMetadata.from_ranks(
                global_num_tokens=tokens,
                global_batch_size=batch_sizes,
                global_num_extends=num_extends,
                global_decoder_rows=dec_rows,
                need_idle_forward=(r == 3),
            )
            assert meta.all_extend_or_idle and not meta.all_extend
            if r < 3:
                ctx = ForwardContext(
                    attn_backend=ranks[r].attn_backend,
                    token_to_kv_pool=ranks[r].token_to_kv_pool,
                    bs=batch_sizes[r],
                    num_extends=num_extends[r],
                    output_layout=ForwardOutputLayout(
                        batch_sizes[r], num_extends[r], 0, 1
                    ),
                    input_num_tokens=tokens[r],
                    forward_mode=ForwardMode.EXTEND,
                )
                ctx.apply_dp_metadata(meta, required=True)
                buckets = ranks[r].select_buckets(ctx)
                assert buckets == (256, 192)
                ranks[r].replay(
                    ctx,
                    self.torch.ones(tokens[r], dtype=self.torch.int64),
                    buckets=buckets,
                )
                assert ctx.global_num_tokens == tokens
                assert ctx.global_decoder_rows == dec_rows
            else:
                executor = ModelExecutor.__new__(ModelExecutor)
                executor.device = "cpu"
                executor.device_module = self.torch.get_device_module("cpu")
                executor.default_stream = executor.device_module.current_stream()
                executor.execution_stream = executor.device_module.Stream()
                executor.input_buffers = ranks[r].input_buffers
                executor.runtime_states = SimpleNamespace(
                    valid_cache_lengths=self.torch.zeros(8, dtype=self.torch.int32),
                    vocab_size=32,
                )
                executor.attn_backend = ranks[r].attn_backend
                executor.token_to_kv_pool = ranks[r].token_to_kv_pool
                executor.forward_step = SimpleNamespace(
                    can_run=lambda bs, ctx: False,
                    placeholder_block_tables=lambda bs: {},
                )
                executor._model_input_kwargs = lambda n, bs, rows: {}
                executor.prefill_graph = ranks[r]
                executor.dspark_context_producer = None
                executor.drafter = None
                executor.model_runner = SimpleNamespace(
                    forward=lambda *a, **k: (_ for _ in ()).throw(
                        AssertionError("idle rank must replay prefill graph, not eager")
                    )
                )
                idle_probe_ctx = ForwardContext(
                    attn_backend=ranks[r].attn_backend,
                    token_to_kv_pool=ranks[r].token_to_kv_pool,
                    bs=0,
                    num_extends=0,
                    output_layout=ForwardOutputLayout(0, 0, 0, 1),
                    input_num_tokens=0,
                    forward_mode=ForwardMode.IDLE,
                    capture_hidden_mode=executor._target_capture_hidden_mode(),
                )
                idle_probe_ctx.apply_dp_metadata(meta, required=True)
                assert ranks[r].select_buckets(idle_probe_ctx) == (256, 192)
                executor.execute_idle_forward(meta)
                assert not self.torch.isnan(ranks[r]._input_embeds_buf[:256]).any()
                assert self.torch.count_nonzero(ranks[r]._input_embeds_buf[:256]) == 0
                assert ranks[r].input_buffers._dummy_fills == [(0, 256)]

        # Every rank agreed on encoder bucket 256 and decoder bucket 192.
        for r in range(4):
            enc, narrow, land, dec = events_by_rank[r][:4]
            assert enc == ("encoder", r, 256, tokens[r], [256] * 4, dec_rows)
            assert narrow == ("narrow", r, 256, [256] * 4, dec_rows)
            assert land == ("land", r, dec_rows[r], 192)
            assert dec == ("decoder graph", r, 192, dec_rows[r], [192] * 4, [192] * 4)
            if r < 3:
                assert events_by_rank[r][4] == (
                    "finish",
                    r,
                    dec_rows[r],
                    tokens,
                    dec_rows,
                )
            else:
                assert len(events_by_rank[r]) == 4

    def test_execute_idle_forward_replays_inference_tensor_buffers_outside_inference_mode(
        self,
    ):
        """execute_idle_forward must enter inference mode before replay touches
        inference-tensor input buffers and BreakableCapture _land_in handoffs."""
        from contextlib import nullcontext

        from tokenspeed.runtime.execution.breakable_cuda_graph import _land_in
        from tokenspeed.runtime.execution.model_executor import ModelExecutor
        from tokenspeed.runtime.execution.types import DpForwardMetadata

        events: list[object] = []
        rank_graph = self._make_dp_rank(3, 4, 0, events)

        # Allocate static input and handoff destination buffers inside inference_mode,
        # matching PrefillGraph.capture() (which runs under maybe_inference_mode()).
        with self.torch.inference_mode():
            rank_graph._input_embeds_buf = self.torch.full(
                (256, 8), float("nan"), dtype=self.torch.float32
            )
            handoff_dst = self.torch.zeros((256, 8), dtype=self.torch.float32)

        assert rank_graph._input_embeds_buf.is_inference()
        assert handoff_dst.is_inference()
        assert not self.torch.is_inference_mode_enabled()

        rank_graph._compute_input_embeddings = (
            lambda ids, ctx, *, request_token_history: self.torch.empty(
                (ids.shape[0], 8), dtype=self.torch.float32
            )
        )
        orig_replay = rank_graph._encoders[256].capture.replay
        saw_inference_mode: list[bool] = []

        def _replay_with_land_in(*args, **kwargs):
            saw_inference_mode.append(self.torch.is_inference_mode_enabled())
            _land_in(handoff_dst, self.torch.ones((1, 8), dtype=self.torch.float32))
            return orig_replay(*args, **kwargs)

        rank_graph._encoders[256].capture.replay = _replay_with_land_in

        executor = ModelExecutor.__new__(ModelExecutor)
        executor.device = self.torch.device("cpu")
        executor.device_module = SimpleNamespace(stream=lambda _s: nullcontext())
        executor.default_stream = object()
        executor.execution_stream = SimpleNamespace(wait_stream=lambda _s: None)
        executor.config = SimpleNamespace(output_length=1)
        executor.input_buffers = rank_graph.input_buffers
        executor.runtime_states = SimpleNamespace(
            valid_cache_lengths=self.torch.zeros(8, dtype=self.torch.int32),
            vocab_size=32,
        )
        executor.attn_backend = rank_graph.attn_backend
        executor.token_to_kv_pool = rank_graph.token_to_kv_pool
        executor.forward_step = SimpleNamespace(
            can_run=lambda bs, ctx: False,
            placeholder_block_tables=lambda bs: {},
        )
        executor._model_input_kwargs = lambda n, bs, rows: {}
        executor.prefill_graph = rank_graph
        executor.dspark_context_producer = None
        executor.drafter = None
        executor.model_runner = SimpleNamespace(
            forward=lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("idle rank must replay prefill graph, not eager")
            )
        )

        meta = DpForwardMetadata.from_ranks(
            global_num_tokens=[120, 80, 250, 0],
            global_batch_size=[1, 1, 1, 0],
            global_num_extends=[1, 1, 1, 0],
            global_decoder_rows=[64, 192, 0, 0],
            need_idle_forward=True,
        )
        # Called strictly outside inference_mode; must not raise on inference-tensor
        # in-place updates (.zero_() or _land_in()).
        executor.execute_idle_forward(meta)
        assert saw_inference_mode == [True]
        assert self.torch.count_nonzero(rank_graph._input_embeds_buf[:256]) == 0
        assert self.torch.equal(
            handoff_dst[:1], self.torch.ones((1, 8), dtype=self.torch.float32)
        )

    def test_dp_multi_rank_decoder_rows_above_max_bucket_or_all_zero_agree(self):
        """Heterogeneous decoder_rows with any rank > max_bucket, or all ranks == 0,
        both keep all ranks in lockstep on encoder bucket + eager/skip decoder."""
        from tokenspeed.runtime.execution.context import ForwardContext
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
        from tokenspeed.runtime.execution.types import DpForwardMetadata

        for dec_rows in ([0, 64, 300, 0], [0, 0, 0, 0]):
            tokens = [120, 80, 250, 0]
            events_by_rank = [[] for _ in range(4)]
            ranks = [
                self._make_dp_rank(r, 4, dec_rows[r], events_by_rank[r])
                for r in range(4)
            ]
            for r in range(4):
                meta = DpForwardMetadata.from_ranks(
                    global_num_tokens=tokens,
                    global_batch_size=[1, 1, 1, 0],
                    global_num_extends=[1, 1, 1, 0],
                    global_decoder_rows=dec_rows,
                    need_idle_forward=(r == 3),
                )
                ctx = ForwardContext(
                    attn_backend=ranks[r].attn_backend,
                    token_to_kv_pool=ranks[r].token_to_kv_pool,
                    bs=0 if r == 3 else 1,
                    num_extends=0 if r == 3 else 1,
                    output_layout=ForwardOutputLayout(
                        0 if r == 3 else 1, 0 if r == 3 else 1, 0, 1
                    ),
                    input_num_tokens=tokens[r],
                    forward_mode=ForwardMode.IDLE if r == 3 else ForwardMode.EXTEND,
                )
                ctx.apply_dp_metadata(meta, required=True)
                buckets = ranks[r].select_buckets(ctx)
                assert buckets == (256, None)
                ranks[r].replay(
                    ctx,
                    self.torch.ones(tokens[r], dtype=self.torch.int64),
                    buckets=buckets,
                )
                assert events_by_rank[r][:3] == [
                    ("encoder", r, 256, tokens[r], [256] * 4, dec_rows),
                    ("narrow", r, 256, [256] * 4, dec_rows),
                    ("decoder eager", r, dec_rows[r], tokens, dec_rows),
                ]

    def test_dp_multi_rank_mixed_oversized_and_mismatch_guard(self):
        """Control-plane global_decoder_rows selects mixed/eager-encoder buckets
        in lockstep across ranks, falls back to eager when missing or above both
        ladders, and fails fast if local decoder_rows disagrees with gathered metadata.
        """
        from tokenspeed.runtime.execution.context import ForwardContext
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
        from tokenspeed.runtime.execution.types import DpForwardMetadata

        # 1. Mixed decode+extend and oversized-encoder+captured-decoder agree across ranks.
        staged_cases = [
            # One rank decoding alongside extend -> both stages captured
            ([120, 4, 0, 0], [1, 4, 0, 0], [1, 0, 0, 0], [64, 4, 0, 0], (128, 64)),
            # One rank mixed extend+decode -> both stages captured
            ([120, 84, 0, 0], [1, 2, 0, 0], [1, 1, 0, 0], [64, 68, 0, 0], (128, 192)),
            # One rank exceeds encoder ladder (256) but decoder fits (192) -> eager encoder + captured decoder
            (
                [120, 300, 0, 0],
                [1, 1, 0, 0],
                [1, 1, 0, 0],
                [64, 128, 0, 0],
                (None, 192),
            ),
            # Exceeds both ladders -> fully eager
            ([120, 300, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0], [64, 300, 0, 0], None),
            # Missing global_decoder_rows without stage Gloo group -> fully eager
            ([120, 80, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0], None, None),
        ]
        for tokens, bs_list, ext_list, dec_rows, expected in staged_cases:
            meta = DpForwardMetadata.from_ranks(
                global_num_tokens=tokens,
                global_batch_size=bs_list,
                global_num_extends=ext_list,
                global_decoder_rows=dec_rows,
                need_idle_forward=False,
            )
            for r in range(4):
                local_dec = 0 if dec_rows is None else dec_rows[r]
                pg = self._make_dp_rank(r, 4, local_dec, [])
                mode = ForwardMode.from_num_extends(ext_list[r], bs_list[r])
                ctx = ForwardContext(
                    attn_backend=pg.attn_backend,
                    token_to_kv_pool=pg.token_to_kv_pool,
                    bs=bs_list[r],
                    num_extends=ext_list[r],
                    output_layout=ForwardOutputLayout(bs_list[r], ext_list[r], 0, 1),
                    input_num_tokens=tokens[r],
                    forward_mode=mode,
                )
                ctx.apply_dp_metadata(meta, required=True)
                assert pg.select_buckets(ctx) == expected

        # 2. Local decoder_rows disagreeing with control-plane global_decoder_rows raises.
        pg = self._make_dp_rank(1, 4, 77, [])
        meta = DpForwardMetadata.from_ranks(
            global_num_tokens=[120, 80, 0, 0],
            global_batch_size=[1, 1, 0, 0],
            global_num_extends=[1, 1, 0, 0],
            global_decoder_rows=[64, 50, 0, 0],
            need_idle_forward=False,
        )
        ctx = ForwardContext(
            attn_backend=pg.attn_backend,
            token_to_kv_pool=pg.token_to_kv_pool,
            bs=1,
            num_extends=1,
            output_layout=ForwardOutputLayout(1, 1, 0, 1),
            input_num_tokens=80,
            forward_mode=ForwardMode.EXTEND,
        )
        ctx.apply_dp_metadata(meta, required=True)
        with pytest.raises(RuntimeError, match="prefill decoder rows disagree"):
            pg.select_buckets(ctx)

    def test_dp_make_dummy_batch_uses_narrowed_decoder_rows(self):
        """Under DP, _make_dummy_batch populates global_decoder_rows from
        model.decoder_rows(ctx) after init_forward_metadata so warmup/autotune
        batches that narrow below num_tokens match decoder_collective_counts."""
        torch = self.torch
        model, _ = self._model(128, [])
        pg = self.mod.PrefillGraph.__new__(self.mod.PrefillGraph)
        pg.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=False, device="cpu"
        )
        pg._narrowing = model
        pg.dp_size = 4
        pg.drafter = None
        pg.config = SimpleNamespace(
            world_size=4,
            context_len=1024,
            physical_context_len=1024,
            device="cpu",
            query_shard_size=1,
            query_shard_rank=0,
        )
        pg.token_to_kv_pool = _fake_pool(runtime_contract=object())
        pg.attn_backend = SimpleNamespace(init_forward_metadata=lambda **kwargs: None)
        pg.input_buffers = SimpleNamespace(
            input_ids_buf=torch.zeros(512, dtype=torch.int64),
            positions_buf=torch.zeros(512, dtype=torch.int64),
            req_pool_indices_buf=torch.zeros(8, dtype=torch.int64),
            seq_lens_buf=torch.zeros(8, dtype=torch.int32),
            extend_seq_lens_buf=torch.zeros(8, dtype=torch.int32),
            extend_seq_lens_cpu=torch.zeros(8, dtype=torch.int32),
            extend_prefix_lens_buf=torch.zeros(8, dtype=torch.int32),
            extend_prefix_lens_cpu=torch.zeros(8, dtype=torch.int32),
            extend_replay_lens_cpu=torch.zeros(8, dtype=torch.int32),
            extend_prompt_lens_cpu=torch.zeros(8, dtype=torch.int32),
            input_lengths_buf=torch.zeros(8, dtype=torch.int32),
            prepare_request_token_history_inputs=lambda **kwargs: None,
        )
        ctx = pg.make_dummy_batch(512, 1)
        assert ctx.global_num_tokens == [512] * 4
        assert ctx.global_decoder_rows == [128] * 4
        assert ctx.global_num_decodes == [0] * 4
        assert ctx.all_extend and ctx.all_extend_or_idle


def _v41_graph_state(rows, device, *, optional=False):
    from tokenspeed.runtime.models.deepseek_v41 import V41RowState

    positions = torch.arange(rows, device=device)
    hidden = torch.arange(rows * 32, device=device).view(rows, 4, 8).bfloat16()
    mask = positions.remainder(2).bool() if optional else None
    return V41RowState(
        hidden=hidden,
        pre_mix=hidden[..., 0].float(),
        positions=positions,
        image_mask=mask,
        hashes=(positions + 1)[:, None, None] if optional else None,
        engram_token_mask=~mask if optional else None,
        captured=[hidden[:, 0].clone()] if optional else [],
    )


@pytest.mark.parametrize("optional", [False, True])
@torch.inference_mode()
def test_encoder_replay_reads_producers_and_releases_their_storage(optional):
    from tokenspeed.runtime.execution.prefill_graph import PrefillGraph

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA graphs")

    def encode(state):
        hidden = state.hidden * 2
        # One tap has an offset and non-unit stride. The other aliases hidden.
        taps = []
        if state.captured:
            taps = [(state.captured[0] + 1)[:, 1::2], hidden[:, 1]]
        return replace(state, hidden=hidden, pre_mix=state.pre_mix + 3, captured=taps)

    class Encoder(PrefillGraph):
        def __init__(self, source):
            self._pool = None
            self._encoder_handoff_storage = {}
            self.num_warmup = 1
            self.source = source
            self.producers = []

        def _run_encoder(self, rows):
            state = encode(self.source.leading(rows))
            self.producers = [
                (t.data_ptr(), StorageWeakRef(t.untyped_storage()))
                for t in (state.hidden, state.pre_mix, *state.captured)
            ]
            return state

    sources = [_v41_graph_state(n, "cuda", optional=optional) for n in (8, 4, 8)]
    runner = Encoder(sources[0])
    encoders = []
    for source in sources:
        runner.source = source
        encoder = runner._capture_encoder(source.rows, None, contextlib.nullcontext())
        state = encoder.state
        activations = (state.hidden, state.pre_mix, *state.captured)
        for t, (address, storage) in zip(activations, runner.producers, strict=True):
            assert t.data_ptr() == address
            assert storage.expired()
        assert state.positions.data_ptr() == source.positions.data_ptr()
        encoders.append(encoder)
    torch.cuda.empty_cache()

    for shift, index in enumerate((0, 2, 1, 0, 1, 2), start=1):
        source, encoder = sources[index], encoders[index]
        for t in source._tensors():
            if t is not None:
                t.copy_(t.roll(shift, 0))
        encoder.capture.replay()
        torch.testing.assert_close(
            encoder.state._tensors(),
            encode(source)._tensors(),
            rtol=0,
            atol=0,
            check_stride=True,
        )


def test_decoder_buckets_reuse_owning_storage():
    from tokenspeed.runtime.execution.prefill_graph import DecoderStateBuffers

    buffers = DecoderStateBuffers(lambda rows: _v41_graph_state(rows, "cpu"))
    wide, small = buffers.for_rows(8), buffers.for_rows(3)
    assert small.rows == 3
    assert small.hidden.data_ptr() == wide.hidden.data_ptr()
    old_storage = StorageWeakRef(wide.hidden.untyped_storage())
    del wide
    assert buffers.for_rows(16).hidden.data_ptr() != small.hidden.data_ptr()
    assert not old_storage.expired()
    del small
    assert old_storage.expired()


class TestTrtllmPrefillGraphSeamsTest:
    """trtllm leaves reach the prefill graph through the cache-group router."""

    def setup_method(self):
        try:
            from tokenspeed.runtime.layers.attention.backends.paged import (  # noqa: F401
                trtllm,
            )
        except (ImportError, ModuleNotFoundError) as exc:
            pytest.skip(f"needs torch + tokenspeed_kernel: {exc}")

    def test_router_declares_the_history_kinds(self):
        # The kind claim moved off the leaves: the runner-facing node in
        # front of every trtllm leaf is the CacheGroupRouter, whose base
        # declaration is the two history kinds.
        from tokenspeed.runtime.layers.attention.backends.paged.router import (
            CacheGroupRouter,
        )

        assert (CacheGroupRouter.cache_consumer_attn_kinds) == (
            frozenset({"full_history", "sliding_window"})
        )


class TestPrefillRoleGraphsTest:
    """The PD prefill role never runs a decode step, so the decode graph has
    nothing to capture there; the prefill graph keeps its ordinary gating
    instead of the role forcing eager execution."""

    def setup_method(self):
        try:
            import torch  # noqa: F401

            from tokenspeed.runtime.execution import forward_step, prefill_graph
            from tokenspeed.runtime.execution.model_executor import (
                ModelExecutorConfig,
            )
        except (ImportError, ModuleNotFoundError) as exc:
            pytest.skip(f"needs torch + runtime deps: {exc}")
        self.forward_step = forward_step
        self.prefill_graph = prefill_graph
        self.ModelExecutorConfig = ModelExecutorConfig

    def _config(self, *, prefill_only: bool, enforce_eager: bool = False):
        return self.ModelExecutorConfig(
            max_req_pool_size=5,
            output_length=1,
            enforce_eager=enforce_eager,
            prefix_granularity=128,
            max_num_seqs=4,
            chunked_prefill_size=4096,
            input_vocab_size=32,
            vocab_size=32,
            context_len=4096,
            physical_context_len=4096,
            device="cpu",
            gpu_id=0,
            global_rank=0,
            cudagraph_capture_sizes=[1, 2, 4],
            disable_cuda_graph_padding=False,
            spec_topk=1,
            max_cudagraph_capture_size=4,
            model_is_mrope=False,
            autotune_cache_key=None,
            prefill_only=prefill_only,
            full_vocab_top_k=0,
            full_vocab_top_k_solution=None,
            input_logprob_chunk_tokens=1024,
            decode_only_attention=False,
            prefill_graph_capture_batch_sizes=None,
            enable_speculative_sampling=False,
            enable_dp_local_cuda_graph=False,
            query_shard_size=1,
            query_shard_rank=0,
            enable_memory_saver=False,
            prefill_graph_max_tokens=256,
            acl_graph_memory_policy="discard",
        )

    def _decode_runner(self, config):
        class Backend:
            def init_cuda_graph_state(self, *args, **kwargs):
                pass

        return self.forward_step.ForwardStepRunner(
            forward_func=lambda *args, **kwargs: None,
            attn_backend=Backend(),
            token_to_kv_pool=_fake_pool(cache_group_page_counts={}),
            input_buffers=object(),
            config=config,
        )

    def _prefill_owner(self, config):
        from unittest import mock

        inner = SimpleNamespace(embed_tokens=object())
        model_runner = SimpleNamespace(
            model=SimpleNamespace(model=inner),
            model_config=SimpleNamespace(requires_request_token_history=False),
            is_generation=True,
            is_multimodal=False,
        )
        with mock.patch.object(self.prefill_graph.PrefillGraph, "capture"):
            return self.prefill_graph.PrefillGraph(
                model_runner=model_runner,
                attn_backend=object(),
                token_to_kv_pool=_fake_pool(runtime_contract=object()),
                input_buffers=object(),
                config=config,
                memory_saver_adapter=TorchMemorySaverAdapter.create(
                    enable=False, device="cpu"
                ),
            )

    def test_placeholder_tables_give_a_state_group_its_two_slots(self):
        from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
            STATE_TABLE_SLOTS,
            CacheGroupSpec,
        )

        class Backend:
            def init_cuda_graph_state(self, *args, **kwargs):
                pass

        specs = (
            CacheGroupSpec(
                group_id="full",
                attn_kind="full_history",
                rows_per_page=128,
                entry_stride_tokens=1,
                sliding_window_tokens=None,
                replayable=False,
            ),
            CacheGroupSpec(group_id="state", attn_kind="state", replayable=False),
        )
        runner = self.forward_step.ForwardStepRunner(
            forward_func=lambda *args, **kwargs: None,
            attn_backend=Backend(),
            token_to_kv_pool=_fake_pool(specs=specs, cache_group_page_counts={}),
            input_buffers=object(),
            config=self._config(prefill_only=False),
        )
        tables = runner._placeholder_tables
        assert (set(tables)) == ({"full", "state"})
        assert (tables["state"].shape[1]) == (STATE_TABLE_SLOTS)
        assert (tables["full"].shape[1]) > (STATE_TABLE_SLOTS)
        assert all(table.shape[0] == runner.max_decode_bs for table in tables.values())

    def test_prefill_role_skips_the_decode_graph_and_keeps_the_prefill_graph(
        self,
    ):
        config = self._config(prefill_only=True)
        assert self._decode_runner(config).disable
        assert not (self._prefill_owner(config).disable)

    def test_a_serving_node_keeps_both_graphs(self):
        config = self._config(prefill_only=False)
        assert not (self._decode_runner(config).disable)
        assert not (self._prefill_owner(config).disable)

    def test_explicit_eager_still_disables_the_prefill_graph_on_the_role(self):
        config = self._config(prefill_only=True, enforce_eager=True)
        assert self._decode_runner(config).disable
        assert self._prefill_owner(config).disable

    def _planning_owner(self, *, enforce_eager: bool):
        """A prefill owner whose backend admits every inline variant."""
        from unittest import mock

        inner = SimpleNamespace(embed_tokens=object())
        model_runner = SimpleNamespace(
            model=SimpleNamespace(model=inner),
            model_config=SimpleNamespace(requires_request_token_history=False),
            is_generation=True,
            is_multimodal=False,
        )
        with mock.patch.object(self.prefill_graph.PrefillGraph, "capture"):
            return self.prefill_graph.PrefillGraph(
                model_runner=model_runner,
                attn_backend=SimpleNamespace(
                    prefill_graph_allows_empty_slots=False,
                    admits_prefill_graph=lambda tokens, bs, mode: True,
                ),
                token_to_kv_pool=_fake_pool(runtime_contract=object()),
                input_buffers=object(),
                config=self._config(prefill_only=True, enforce_eager=enforce_eager),
                memory_saver_adapter=TorchMemorySaverAdapter.create(
                    enable=False, device="cpu"
                ),
            )

    def _check_plan(
        self,
        monkeypatch,
        owner,
        *,
        world_size: int,
        peer=None,
        max_logits_mb: int = 512,
    ):
        """Run the boot check with emulated peers holding ``peer(local)``
        (this rank's own tuple by default), on a launch with ``max_logits_mb``
        as ``--deepseek-v4-indexer-prefill-max-logits-mb``; returns the groups
        it asked for."""
        import torch

        from tokenspeed.runtime.distributed.process_group_manager import (
            process_group_manager as pg_manager,
        )

        groups = []

        def get_process_group(backend, ranks):
            groups.append((backend, ranks))
            return "gloo-world"

        def all_reduce(tensor, op, group):
            assert group == "gloo-world"
            other = tensor.clone() if peer is None else peer(tensor.clone())
            if op == torch.distributed.ReduceOp.MIN:
                tensor.copy_(torch.minimum(tensor, other))
            else:
                assert op == torch.distributed.ReduceOp.MAX
                tensor.copy_(torch.maximum(tensor, other))

        monkeypatch.setattr(pg_manager, "get_process_group", get_process_group)
        monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
        server_args = SimpleNamespace(
            mapping=SimpleNamespace(
                world_size=world_size, world_group=tuple(range(world_size))
            ),
            deepseek_v4_indexer_prefill_max_logits_mb=max_logits_mb,
        )
        self.prefill_graph.check_rank_uniform_prefill_plan(owner, server_args)
        return groups

    def _agreed_tuple(self, monkeypatch, owner, *, max_logits_mb: int):
        """The tuple a rank launched with this indexer prefill logits budget
        brings to the boot check, as its peers see it."""
        seen = []

        def record(local):
            seen.append(local.clone())
            return local

        self._check_plan(
            monkeypatch,
            owner,
            world_size=2,
            peer=record,
            max_logits_mb=max_logits_mb,
        )
        return seen[0]

    def test_ranks_that_plan_the_same_prefill_graphs_boot(self, monkeypatch):
        monkeypatch.delenv("NCCL_GRAPH_MIXING_SUPPORT", raising=False)
        for enforce_eager in (False, True):
            owner = self._planning_owner(enforce_eager=enforce_eager)
            assert bool(owner.disable) is enforce_eager
            assert bool(owner.capture_plan) is not enforce_eager
            groups = self._check_plan(monkeypatch, owner, world_size=2)
            assert groups == [("gloo", (0, 1))]
        # A single rank has no peer to compare with.
        owner = self._planning_owner(enforce_eager=False)
        assert self._check_plan(monkeypatch, owner, world_size=1) == []

    def test_a_rank_planning_other_prefill_graphs_fails_the_boot(self, monkeypatch):
        monkeypatch.delenv("NCCL_GRAPH_MIXING_SUPPORT", raising=False)
        owner = self._planning_owner(enforce_eager=False)

        def other_digest(local):
            local[2] += 1
            return local

        def graphs_off(local):
            local[0], local[1] = 0, 0
            return local

        for peer in (other_digest, graphs_off):
            with pytest.raises(RuntimeError, match="differs across ranks"):
                self._check_plan(monkeypatch, owner, world_size=2, peer=peer)

    def test_a_rank_with_another_indexer_logits_budget_fails_the_boot(
        self, monkeypatch
    ):
        """The indexer's prefill logits budget sets how many KVP exchanges a
        DSA break makes, replayed or eager: a rank launched with another
        budget fails the boot although it plans the same prefill graphs."""
        import torch

        monkeypatch.delenv("NCCL_GRAPH_MIXING_SUPPORT", raising=False)
        for enforce_eager in (False, True):
            owner = self._planning_owner(enforce_eager=enforce_eager)
            launch = self._agreed_tuple(monkeypatch, owner, max_logits_mb=512)
            other = self._agreed_tuple(monkeypatch, owner, max_logits_mb=2048)
            # Only the digest tells the launches apart.
            assert torch.equal(other[[0, 1, 3]], launch[[0, 1, 3]])
            assert other[2] != launch[2]
            with pytest.raises(RuntimeError, match="differs across ranks"):
                self._check_plan(
                    monkeypatch,
                    owner,
                    world_size=2,
                    peer=lambda local, other=other: other.clone(),
                )

    def test_prefill_graphs_refuse_nccl_graph_mixing_off(self, monkeypatch):
        monkeypatch.setenv("NCCL_GRAPH_MIXING_SUPPORT", "0")
        with pytest.raises(RuntimeError, match="NCCL_GRAPH_MIXING_SUPPORT"):
            self._check_plan(
                monkeypatch, self._planning_owner(enforce_eager=False), world_size=1
            )
        # Without prefill graphs nothing captured mixes with eager NCCL.
        self._check_plan(
            monkeypatch, self._planning_owner(enforce_eager=True), world_size=1
        )


def test_all_capture_stages_warm_the_execution_stream():
    import torch

    from tokenspeed.runtime.execution.breakable_cuda_graph import BreakableCapture
    from tokenspeed.runtime.execution.prefill_graph import PrefillGraph

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    entry_stream = torch.cuda.current_stream()
    default_stream = None
    for stage in ("bucket", "encoder", "decoder"):
        for shared_stream in (False, True):
            stream = torch.cuda.Stream() if shared_stream else None
            wrapper = SimpleNamespace(stream=stream) if shared_stream else None
            from contextlib import contextmanager

            observing = False

            @contextmanager
            def observer():
                nonlocal observing
                observing = True
                try:
                    yield
                finally:
                    observing = False

            warmed = set()
            x = torch.zeros(17, 32, device="cuda")
            fresh = torch.ones_like(x)
            owner = PrefillGraph.__new__(PrefillGraph)
            owner.num_warmup = 2
            owner._pool = None
            owner._ctx = None
            owner._handoff_storage = {}
            owner._encoder_handoff_storage = {}
            owner._outputs = None
            owner._narrowing = None
            owner.capture_buckets = owner.decoder_buckets = [17]

            def forward():
                current = torch.cuda.current_stream()
                if torch.cuda.is_current_stream_capturing():
                    assert observing
                    assert current in warmed
                    assert BreakableCapture.current().stream == current
                else:
                    assert not observing
                    assert BreakableCapture.current() is None
                    warmed.add(current)
                return x * 2

            if stage == "bucket":
                owner._run_inner = lambda bucket: (forward(), None)
                cap, result = owner._capture_bucket(17, wrapper, observer())
                output = result.hidden_states
            elif stage == "encoder":
                owner._run_encoder = lambda bucket: forward()
                result = owner._capture_encoder(17, wrapper, observer())
                cap, output = result.capture, result.state
            else:
                owner._narrowing = SimpleNamespace(
                    decoder_forward=lambda statics, ctx: (forward(), None)
                )
                result = owner._capture_decoder(
                    x, lambda: x.copy_(fresh), wrapper, observer()
                )
                cap, output = result.capture, result.output.hidden_states
            assert warmed == {cap.stream}
            assert torch.cuda.current_stream() == entry_stream
            if shared_stream:
                assert cap.stream is stream
            elif default_stream is None:
                default_stream = cap.stream
            else:
                assert cap.stream is default_stream
            for value in (3, 7):
                x.fill_(value)
                cap.replay()
                torch.testing.assert_close(output, torch.full_like(x, value * 2))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))

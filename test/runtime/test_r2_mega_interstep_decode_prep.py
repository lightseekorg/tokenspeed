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

"""CPU contract & unit tests for R2 inter-step mega kernel fusion."""

from __future__ import annotations

import ast
from contextlib import nullcontext
import importlib
import importlib.util
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
import unittest.mock

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - CPU host without torch
    torch = None


TOKENSPEED_ROOT = Path(__file__).resolve().parents[2]
WORKTREES_ROOT = TOKENSPEED_ROOT.parent


def _resolve_companion_repo(package_name: str, suffix: str) -> Path | None:
    marker = "src" if suffix == "kernel" else "tokenspeed_longcat"
    candidates: list[Path] = []
    name = TOKENSPEED_ROOT.name
    if name.endswith("-tokenspeed"):
        prefix = name[: -len("-tokenspeed")]
        candidates.append(WORKTREES_ROOT / f"{prefix}-{suffix}")
    candidates.extend(
        [
            WORKTREES_ROOT / f"ts-{suffix}",
            WORKTREES_ROOT / f"flash-npu-{suffix}",
            WORKTREES_ROOT / suffix,
        ]
    )
    for candidate in candidates:
        if (candidate / marker).is_dir():
            return candidate
    spec = importlib.util.find_spec(package_name)
    if spec is not None and spec.origin is not None:
        candidate = Path(spec.origin).resolve().parents[1]
        if (candidate / marker).is_dir():
            return candidate
    return None


PLUGIN_ROOT = _resolve_companion_repo("tokenspeed_longcat", "plugin")
KERNEL_ROOT = _resolve_companion_repo("flash_ops", "kernel")


class R2ContractAndUnitTests(unittest.TestCase):
    def test_owned_python_files_compile_cleanly(self):
        py_files = [
            TOKENSPEED_ROOT
            / "tokenspeed-kernel-npu/python/tokenspeed_kernel_npu/ops/metadata.py",
            TOKENSPEED_ROOT / "python/tokenspeed/runtime/execution/forward_step.py",
            TOKENSPEED_ROOT / "python/tokenspeed/runtime/execution/input_buffer.py",
            TOKENSPEED_ROOT / "python/tokenspeed/runtime/execution/model_executor.py",
            TOKENSPEED_ROOT / "python/tokenspeed/runtime/execution/runtime_states.py",
            TOKENSPEED_ROOT
            / "python/tokenspeed/runtime/layers/attention/backends/paged/router.py",
            TOKENSPEED_ROOT
            / "python/tokenspeed/runtime/layers/attention/backends/paged/group_tables.py",
            TOKENSPEED_ROOT
            / "python/tokenspeed/runtime/layers/attention/backends/paged/write_locations.py",
        ]
        if PLUGIN_ROOT is not None:
            py_files.extend(
                [
                    PLUGIN_ROOT / "tokenspeed_longcat/attention/npu_dsa_backend.py",
                    PLUGIN_ROOT / "tokenspeed_longcat/attention/npu_kda_backend.py",
                    PLUGIN_ROOT
                    / "tokenspeed_longcat/attention/npu_dflash_mha_backend.py",
                    PLUGIN_ROOT
                    / "tokenspeed_longcat/attention/dsa_companion_groups.py",
                ]
            )
        if KERNEL_ROOT is not None:
            py_files.append(KERNEL_ROOT / "flash_ops/metadata/ops.py")
            py_files.append(
                KERNEL_ROOT
                / "src/metadata/npu_metadata_ops/tests/ut/test_npu_contract.py"
            )
        for path in py_files:
            source = path.read_text(encoding="utf-8")
            ast.parse(source, filename=str(path))

    def test_kernel_plugin_and_tokenspeed_signatures_match(self):
        ts_meta = (
            TOKENSPEED_ROOT
            / "tokenspeed-kernel-npu/python/tokenspeed_kernel_npu/ops/metadata.py"
        )
        ts_tree = ast.parse(ts_meta.read_text(encoding="utf-8"))
        ts_fn = next(
            node
            for node in ts_tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "mega_interstep_decode_prep"
        )
        ts_kwonly = [arg.arg for arg in ts_fn.args.kwonlyargs]
        self.assertEqual(len(ts_kwonly), 79)

        SCALAR_CFG_NAMES = {
            "bs",
            "padded_bs",
            "uniform_input_length",
            "total_tokens",
            "max_bs",
            "max_num_tokens",
            "padding_slot",
            "execution_slot_padding",
            "state_write_padding_slot",
            "col0_max_id",
            "tail_max_id",
            "fill_input_lengths",
            "history_padded_bs",
            "history_width",
            "draft_padded_bs",
            "kda_qsl_padded_bs",
            "kda_qsl_actual_bs",
            "kda_qsl_step",
            "kda_actual_bs",
            "kda_pad_page",
            "kda_verify",
            "tls_bs",
            "tls_spec_num_tokens",
            "tls_threshold",
            "tls_group_idx",
        }
        expected_cpp_args = [k for k in ts_kwonly if k not in SCALAR_CFG_NAMES]
        expected_cpp_args.insert(ts_kwonly.index("bs"), "scalar_cfg")

        if KERNEL_ROOT is not None:
            kr_ops = KERNEL_ROOT / "flash_ops/metadata/ops.py"
            kr_tree = ast.parse(kr_ops.read_text(encoding="utf-8"))
            kr_fn = next(
                node
                for node in kr_tree.body
                if isinstance(node, ast.FunctionDef)
                and node.name == "mega_interstep_decode_prep"
            )
            kr_kwonly = [arg.arg for arg in kr_fn.args.kwonlyargs]
            self.assertEqual(ts_kwonly, kr_kwonly)

            adapter_src = (
                KERNEL_ROOT / "src/metadata/npu_metadata_ops/adapter.cpp"
            ).read_text(encoding="utf-8")
            start = adapter_src.index('m.def("npu_mega_interstep_decode_prep(')
            end = adapter_src.index('-> ()");', start)
            schema_chunk = adapter_src[start:end]
            arg_names = [
                tok.strip().split("=")[0].split()[-1]
                for tok in re.sub(r'"\s*"', "", schema_chunk)
                .split("(", 1)[1]
                .rsplit(")", 1)[0]
                .split(",")
                if tok.strip()
            ]
            self.assertLessEqual(len(arg_names), 64)
            self.assertIn("scalar_cfg", arg_names)
            self.assertEqual(expected_cpp_args, arg_names)
            # Gate-2 blockers fixed in C++ / AscendC kernel:
            self.assertIn("tls_exempt_leaf_len", adapter_src)
            self.assertIn("if (live > 0)", adapter_src)
            self.assertIn("static_assert(sizeof(MegaInterstepDecodePrepSpec)", adapter_src)

    def test_plugin_kda_dsa_companion_ast_and_class_structure(self):
        if PLUGIN_ROOT is None:
            self.skipTest("plugin worktree/package not present")
        kda_path = PLUGIN_ROOT / "tokenspeed_longcat/attention/npu_kda_backend.py"
        kda_tree = ast.parse(kda_path.read_text(encoding="utf-8"))
        kda_cls = next(
            n
            for n in kda_tree.body
            if isinstance(n, ast.ClassDef) and n.name == "NpuLiteKdaAttnBackend"
        )
        method_names = [
            n.name for n in kda_cls.body if isinstance(n, ast.FunctionDef)
        ]
        # No duplicated collect_mega_decode_ops
        self.assertEqual(method_names.count("collect_mega_decode_ops"), 1)
        # _publish_cache_pool must have NO unreachable return before self.verify_workspace
        pub_fn = next(
            n
            for n in kda_cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "_publish_cache_pool"
        )
        self.assertFalse(any(isinstance(s, ast.Return) for s in pub_fn.body))
        self.assertTrue(
            any(
                isinstance(s, ast.Assign)
                and any(
                    isinstance(t, ast.Attribute) and t.attr == "verify_workspace"
                    for t in s.targets
                )
                for s in pub_fn.body
            )
        )
        comp_src = (
            PLUGIN_ROOT / "tokenspeed_longcat/attention/dsa_companion_groups.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("block_tables[gid] if actual_bs else stacks.tables[i]", comp_src)

    def test_input_buffers_bulk_pinned_overlap_safety_and_alignment(self):
        if torch is None:
            self.skipTest("torch not available on CPU host")
        from tokenspeed.runtime.execution.input_buffer import InputBuffers

        fake_self = SimpleNamespace(
            device="cpu",
            _mega_h2d_dev=None,
            _bulk_layout=InputBuffers._bulk_layout,
        )
        fake_self.mega_h2d_stage_device = (
            lambda n: InputBuffers.mega_h2d_stage_device(fake_self, n)
        )
        specs = [(3, torch.int64), (3, torch.int32), (17, torch.int32)]
        b1, v1, off1 = InputBuffers.alloc_bulk_pinned(fake_self, *specs)
        b2, v2, off2 = InputBuffers.alloc_bulk_pinned(fake_self, *specs)
        self.assertEqual(off1, off2)
        # Overlap safety: consecutive steps allocate distinct host buffers.
        self.assertNotEqual(b1.data_ptr(), b2.data_ptr())
        # All views inside one step share one contiguous host allocation.
        self.assertEqual(len({v.untyped_storage().data_ptr() for v in v1}), 1)
        self.assertEqual(v1[1].numel(), 3)
        self.assertEqual((v1[2].data_ptr() - b1.data_ptr()) % 8, 0)
        # Device staging reuses persistent allocation for equal/smaller steps.
        d1 = fake_self.mega_h2d_stage_device(b1.numel())
        d2 = fake_self.mega_h2d_stage_device(b2.numel())
        self.assertEqual(d1.data_ptr(), d2.data_ptr())

    def test_native_ops_gate_when_flash_ops_missing(self):
        meta_path = (
            TOKENSPEED_ROOT
            / "tokenspeed-kernel-npu/python/tokenspeed_kernel_npu/ops/metadata.py"
        )
        if torch is None:
            source = meta_path.read_text(encoding="utf-8")
            self.assertIn("mega_interstep_decode_prep_available", source)
            self.assertIn("apply_stop_conditions_available", source)
            return

        spec = importlib.util.spec_from_file_location("test_npu_meta_mod", meta_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Always test the missing-op gate with _native_op patched to None.
        with unittest.mock.patch.object(mod, "_native_op", return_value=None):
            self.assertFalse(mod.mega_interstep_decode_prep_available())
            self.assertFalse(mod.apply_stop_conditions_available())
            with self.assertRaises(RuntimeError):
                mod.apply_stop_conditions()
            with self.assertRaises(RuntimeError):
                mod.mega_interstep_decode_prep(
                    positions=torch.empty((1,), dtype=torch.int64),
                    seq_lens=torch.empty((1,), dtype=torch.int32),
                    req_pool_indices=torch.empty((1,), dtype=torch.int64),
                    valid_cache_lengths=torch.empty((1,), dtype=torch.int32),
                    input_ids=torch.empty((1,), dtype=torch.int32),
                    bs=1,
                    padded_bs=1,
                    uniform_input_length=1,
                    total_tokens=1,
                    max_bs=1,
                    max_num_tokens=1,
                    padding_slot=0,
                    execution_slot_padding=0,
                    state_write_padding_slot=0,
                    fill_input_lengths=True,
                )

            fmap = torch.tensor([[10, 99, 250], [5, -3, 12]], dtype=torch.int32)
            idx = torch.tensor([0, 1], dtype=torch.int64)
            out = torch.empty((6,), dtype=torch.int32)
            mod.mega_decode_load_inputs(fmap, idx, out, 100, 50)
            self.assertEqual(out.tolist(), [10, 50, 50, 5, 0, 12])

        # On NPU with flash_ops loaded, verify the native kernel on NPU tensors.
        if (
            hasattr(torch, "npu")
            and torch.npu.is_available()
            and mod._native_op("npu_mega_decode_load_inputs") is not None
        ):
            fmap_npu = torch.tensor(
                [[10, 99, 250], [5, -3, 12]], dtype=torch.int32, device="npu"
            )
            idx_npu = torch.tensor([0, 1], dtype=torch.int64, device="npu")
            out_npu = torch.empty((6,), dtype=torch.int32, device="npu")
            mod.mega_decode_load_inputs(fmap_npu, idx_npu, out_npu, 100, 50)
            self.assertEqual(out_npu.cpu().tolist(), [10, 50, 50, 5, 0, 12])

    def test_real_router_and_plugin_collect_mega_decode_ops_and_idle_aliasing(self):
        if torch is None:
            self.skipTest("torch not available on CPU host")
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
        from tokenspeed.runtime.execution.forward_step import ForwardStepRunner
        from tokenspeed.runtime.layers.attention.backends.paged.router import (
            CacheGroupRouter,
        )

        # Verify CacheGroupRouter.collect_mega_decode_ops on actual_bs=0 does NOT alias tables_dst
        stacks = SimpleNamespace(
            max_bs=4,
            max_tokens_per_req=4,
            group_ids=("full_attention",),
            tables=[torch.full((4, 8), -1, dtype=torch.int32)],
            decode_locs=[torch.zeros((16,), dtype=torch.int64)],
            _ratios=(1,),
            _atom_pages=(1,),
            _max_num_pages=(8,),
            page_sizes_cpu=(64,),
        )
        published_leaf_calls = []
        leaf = SimpleNamespace(
            decode_buffer_targets=lambda bs: (
                torch.zeros((bs,), dtype=torch.int32),
                torch.zeros((bs, 8), dtype=torch.int32),
            ),
            decode_seq_lens_floor=1,
            publish_decode_metadata=lambda bs, sl, num_extends=0: published_leaf_calls.append(
                (bs, num_extends)
            ),
            set_request_slots=lambda slots: None,
        )
        fake_router = SimpleNamespace(
            stacks=stacks,
            leaves={"full_attention": leaf},
            _decode_tokens_per_req=4,
            _check_live_delivery=lambda actual_bs, bt: None,
            sparse_topk=[],
            _prefill_request_layout="old",
            _decode_request_offset=-1,
            _publish_decode_locations=lambda bs, w: None,
        )
        fake_router.publish_mega_decode_ops = (
            lambda *a, **kw: CacheGroupRouter.publish_mega_decode_ops(
                fake_router, *a, **kw
            )
        )
        req_idx = torch.arange(4, dtype=torch.int64)
        seq_lens = torch.ones((4,), dtype=torch.int32)
        for bt in ({}, {"full_attention": torch.zeros((4, 8), dtype=torch.int32)}):
            res = CacheGroupRouter.collect_mega_decode_ops(
                fake_router,
                bs=4,
                actual_bs=0,
                req_pool_indices=req_idx,
                seq_lens=seq_lens,
                forward_mode=ForwardMode.DECODE,
                block_tables=bt,
                for_graph_replay=True,
            )
            self.assertIsNotNone(res)
            entry = res["table_entries"][0]
            self.assertNotEqual(
                entry["source"].data_ptr(), entry["table_dst"].data_ptr()
            )
            res["finalize"]()
        self.assertEqual(published_leaf_calls, [(4, 0), (4, 0)])

        # Verify LiteCompanionTableState.collect_mega_decode_ops if plugin is importable
        if PLUGIN_ROOT is not None and str(PLUGIN_ROOT) not in sys.path:
            sys.path.insert(0, str(PLUGIN_ROOT))
        if importlib.util.find_spec("tokenspeed_longcat") is not None:
            from tokenspeed_longcat.attention.dsa_companion_groups import (
                LiteCompanionTableState,
            )

            comp_stacks = SimpleNamespace(
                group_ids=("dsa_index_k",),
                tables=[torch.full((4, 8), -1, dtype=torch.int32)],
                decode_locs=[torch.zeros((16,), dtype=torch.int64)],
                _ratios=(1,),
                _atom_pages=(1,),
                _max_num_pages=(8,),
                page_sizes_cpu=(64,),
            )
            comp_state = SimpleNamespace(
                active=True,
                spec_num_tokens=4,
                _generation=0,
                _check_delivery=lambda actual_bs, bt: None,
                _require_stacks=lambda: comp_stacks,
                _publish_decode_views=lambda bs: None,
            )
            for bt in ({}, {"dsa_index_k": torch.zeros((4, 8), dtype=torch.int32)}):
                out = LiteCompanionTableState.collect_mega_decode_ops(
                    comp_state,
                    bs=4,
                    actual_bs=0,
                    seq_lens=seq_lens,
                    block_tables=bt,
                )
                self.assertIsNotNone(out)
                entries, finalize = out
                self.assertNotEqual(
                    entries[0]["source"].data_ptr(), entries[0]["table_dst"].data_ptr()
                )
                finalize()

        # Verify ForwardStepRunner.collect_mega_decode_ops composes router + draft
        drafter = SimpleNamespace(
            draft_seq_lens_buf=torch.ones((4,), dtype=torch.int32),
            round_block_tables=None,
        )
        draft_router = SimpleNamespace(
            stacks=stacks,
            leaves={"full_attention": leaf},
            _decode_tokens_per_req=4,
            _check_live_delivery=lambda actual_bs, bt: None,
            sparse_topk=[],
            _prefill_request_layout="old",
            _decode_request_offset=-1,
            _publish_decode_locations=lambda bs, w: None,
        )
        draft_router.publish_mega_decode_ops = (
            lambda *a, **kw: CacheGroupRouter.publish_mega_decode_ops(
                draft_router, *a, **kw
            )
        )
        draft_router.collect_mega_decode_ops = (
            lambda *a, **kw: CacheGroupRouter.collect_mega_decode_ops(
                draft_router, *a, **kw
            )
        )
        fake_router.collect_mega_decode_ops = (
            lambda *a, **kw: CacheGroupRouter.collect_mega_decode_ops(
                fake_router, *a, **kw
            )
        )
        fake_runner = SimpleNamespace(
            attn_backend=fake_router,
            draft_attn_backend=draft_router,
            drafter=drafter,
            _collect_backend_mega_ops=lambda *a, **kw: ForwardStepRunner._collect_backend_mega_ops(
                fake_runner, *a, **kw
            ),
            _unpack_mega_table_entries=ForwardStepRunner._unpack_mega_table_entries,
        )
        bt = {"full_attention": torch.zeros((2, 4), dtype=torch.int32)}
        for use_graph in (False, True):
            combined = ForwardStepRunner.collect_mega_decode_ops(
                fake_runner,
                padded_bs=4,
                actual_bs=2,
                req_pool_indices=req_idx,
                seq_lens=seq_lens,
                forward_mode=ForwardMode.DECODE,
                block_tables=bt,
                use_graph=use_graph,
            )
            self.assertIsNotNone(combined)
            self.assertEqual(len(combined["table_entries"]), 2)
            combined["finalize"]()
            self.assertIs(drafter.round_block_tables, bt)

    def test_execute_forward_op_accepts_grammar_backend_none_string(self):
        if torch is None:
            self.skipTest("torch not available on CPU host")
        import tokenspeed.runtime.execution.model_executor as me_mod
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
        from tokenspeed.runtime.execution.model_executor import ModelExecutor
        import tokenspeed_kernel_npu.ops.metadata as npu_meta_mod

        plan_calls = []
        prep_calls = []
        step_calls = []

        def _fake_stage(**kwargs):
            return (
                SimpleNamespace(tables=lambda **kw: {}),
                torch.zeros((1,), dtype=torch.int64),
                torch.zeros((1,), dtype=torch.int64),
                None,
                0,
                None,
                [],
            )

        def _fake_plan(bs, ctx):
            plan_calls.append((executor.config.grammar_backend, bs))
            return {
                "use_graph": True,
                "padded_bs": bs,
                "actual_bs": bs,
                "uniform_input_length": 8,
                "padding_slot": 0,
                "decode_query_tokens": None,
                "packed": False,
                "moe_specs": [],
                "mega_moe_live_requests": None,
            }

        def _fake_collect(*args, **kwargs):
            return {
                "table_entries": [],
                "unpacked_tables": {},
                "kda_op": None,
                "kda_qsl_op": None,
                "tls_op": None,
                "tls_group_idx": -1,
                "finalize": lambda: None,
            }

        def _fake_mega_prep(**kwargs):
            prep_calls.append(kwargs["bs"])

        def _fake_forward_step(*, bs, mega_prepared=False, settle=None, **kwargs):
            if mega_prepared and settle is not None:
                settle()
            step_calls.append((executor.config.grammar_backend, bs, mega_prepared))
            return (
                torch.zeros((bs, 4), dtype=torch.int32),
                torch.ones((bs,), dtype=torch.int32),
                None,
                None,
                None,
            )

        class _ForwardStepStub:
            draft_overlap = None
            draft_attn_backend = None
            last_graph_bs = 1

            def plan_mega_interstep(self, bs, ctx):
                return _fake_plan(bs, ctx)

            def collect_mega_decode_ops(self, *args, **kwargs):
                return _fake_collect(*args, **kwargs)

            def can_run(self, bs, ctx):
                return True

            def padded_bs(self, bs, ctx):
                return bs

            def __call__(self, *args, **kwargs):
                return _fake_forward_step(*args, **kwargs)

        executor = object.__new__(ModelExecutor)
        executor.device = "cpu"
        executor.device_module = SimpleNamespace(
            stream=lambda *args: nullcontext(),
            Event=lambda: SimpleNamespace(record=lambda: None),
        )
        executor.execution_stream = SimpleNamespace(wait_stream=lambda s: None)
        executor.default_stream = None
        executor.log_step = 0
        executor.config = SimpleNamespace(
            grammar_backend="none",
            output_length=4,
            query_shard_size=1,
            overlap_schedule_depth=0,
            spec_algo=None,
            spec_num_tokens=4,
        )
        executor.tree_spec = None
        executor._validate_page_ids = False
        executor.drafter = None
        executor.dspark_context_producer = None
        executor.sampling_backend = SimpleNamespace(
            config=SimpleNamespace(synthetic_acceptance_length=None),
            prepare_step=lambda **kwargs: None,
            get_packed_output_d2h=lambda toks, lens: None,
        )
        executor.runtime_states = SimpleNamespace(
            future_parent_map=None,
            future_draft_q=None,
            valid_cache_lengths=torch.zeros((4,), dtype=torch.int32),
            future_input_map=torch.zeros((4, 4), dtype=torch.int32),
            has_request_token_history=False,
            input_vocab_size=32,
            vocab_size=32,
            stopped=torch.zeros((4,), dtype=torch.bool),
            spec_candidates_ready=torch.zeros((4,), dtype=torch.bool),
            bind_stop_criteria=lambda *args, **kwargs: None,
        )
        executor.input_buffers = SimpleNamespace(
            ngram_previous_tokens_buf=None,
            mm_pad_substitute_ids={1: 221, 2: 214},
            positions_buf=torch.zeros((8,), dtype=torch.int64),
            seq_lens_buf=torch.zeros((4,), dtype=torch.int32),
            req_pool_indices_buf=torch.zeros((4,), dtype=torch.int64),
            input_ids_buf=torch.zeros((8,), dtype=torch.int32),
            mrope_positions_buf=None,
            execution_slots_buf=torch.zeros((4,), dtype=torch.int64),
            state_write_req_pool_indices_buf=torch.zeros((4,), dtype=torch.int64),
            input_lengths_buf=torch.ones((4,), dtype=torch.int32),
            state_write_padding_pool_index=3,
            max_bs=4,
            max_num_tokens=32,
            execution_slot_padding=3,
            _row_slots=[torch.zeros((4,), dtype=torch.int64)],
            input_start_offsets_buf=None,
            active_request_mask_buf=None,
            force_single_token_verify_buf=torch.zeros((4,), dtype=torch.bool),
            set_fresh_execution_slots_count=lambda n: None,
            fill_input_buffers=lambda *args, **kwargs: None,
            fresh_execution_slots=lambda: torch.zeros((0,), dtype=torch.int64),
            stage_input_buffers=lambda *args, **kwargs: (None, None),
            extend_prefix_lens_buf=torch.zeros((0,), dtype=torch.int32),
            extend_prefix_lens_cpu=torch.zeros((0,), dtype=torch.int32),
            extend_seq_lens_buf=torch.zeros((0,), dtype=torch.int32),
            extend_seq_lens_cpu=torch.zeros((0,), dtype=torch.int32),
            extend_replay_lens_cpu=torch.zeros((0,), dtype=torch.int32),
            extend_prompt_lens_cpu=torch.zeros((0,), dtype=torch.int32),
            extend_state_checkpoint_lens_cpu=torch.zeros((0,), dtype=torch.int32),
        )
        executor.nan_guard = SimpleNamespace(
            reset=lambda bs: None,
            flags=torch.zeros((1,), dtype=torch.int32),
            flags_cpu=torch.zeros((1,), dtype=torch.int32),
        )
        executor.attn_backend = SimpleNamespace(
            reset_request_workspace=lambda *args, **kwargs: None,
            reset_execution_workspace=lambda *args, **kwargs: None,
        )
        executor.token_to_kv_pool = SimpleNamespace()
        executor.model_runner = SimpleNamespace(
            mapping=SimpleNamespace(requires_forward_coordination=False)
        )
        executor.memory_saver_adapter = SimpleNamespace()
        executor._cache_runtime_contract = SimpleNamespace()
        executor.grammar_runtime = None
        executor.mm_runtime = SimpleNamespace(
            build_positions_override=lambda **kwargs: None
        )
        executor.request_ends = torch.zeros((4,), dtype=torch.int32)
        executor.forward_step = _ForwardStepStub()
        executor._reset_valid_cache_length = lambda forward_op: None
        executor._stage_mega_interstep_h2d = lambda *args, **kwargs: _fake_stage(**kwargs)
        executor._state_group_ids = lambda: ()
        executor.complete_pending_drafting = lambda: None
        executor._build_sampling_info = lambda bs, num_extends: SimpleNamespace()
        executor._log_dp_sampling_route = lambda bs, ctx: None
        executor._update_runtime_state = lambda **kwargs: None

        forward_op = SimpleNamespace(
            num_extends=lambda: 0,
            input_lengths=[8],
            request_ids=[1],
            request_pool_indices=[0],
            decode_input_ids=None,
            extend_prefix_lens=[],
            prefill_lengths=[],
        )

        with unittest.mock.patch.object(
            npu_meta_mod, "mega_interstep_decode_prep", _fake_mega_prep
        ), unittest.mock.patch.object(
            me_mod,
            "build_managed_cache_metadata",
            lambda *args, **kwargs: SimpleNamespace(tables=lambda **kw: {}),
        ), unittest.mock.patch.object(
            me_mod, "setup_grammar_step", lambda **kwargs: None
        ):
            active_grammar = SimpleNamespace(grammars=[object()], advance_mask=None)
            for backend, g_in in (
                ("none", None),
                (None, None),
                ("xgrammar", None),
                ("xgrammar", active_grammar),
            ):
                executor.config.grammar_backend = backend
                ModelExecutor.execute_forward_op(
                    executor,
                    forward_op,
                    [],
                    ngram_inputs=None,
                    request_history_seeds=None,
                    input_logprob_plan=None,
                    sampled_top_k=0,
                    stop_criteria=(),
                    admission_ids=[1],
                    grammar_inputs=g_in,
                )

        self.assertEqual(plan_calls, [("none", 1), (None, 1), ("xgrammar", 1)])
        self.assertEqual(prep_calls, [1, 1, 1])
        self.assertEqual(
            step_calls,
            [
                ("none", 1, True),
                (None, 1, True),
                ("xgrammar", 1, True),
                ("xgrammar", 1, False),
            ],
        )

        # Capturable grammar (including Ascend NpuCapturableGrammarExecutor)
        # must still take mega_interstep_decode_prep and dispatch setup_grammar_step
        # inside settle() so the graph host node receives its add_batch.
        from tokenspeed.runtime.grammar.capturable_grammar import (
            CapturableGrammarExecutor,
        )

        executor.grammar_runtime = object.__new__(CapturableGrammarExecutor)
        executor.config.grammar_backend = "xgrammar"
        grammar_calls = []
        sentinel = object()

        def _fake_setup_grammar(**kwargs):
            grammar_calls.append(kwargs["grammar_inputs"])
            return sentinel

        with unittest.mock.patch.object(
            npu_meta_mod, "mega_interstep_decode_prep", _fake_mega_prep
        ), unittest.mock.patch.object(
            me_mod, "setup_grammar_step", _fake_setup_grammar
        ):
            for g_in in (None, active_grammar):
                res = ModelExecutor.execute_forward_op(
                    executor,
                    forward_op,
                    [],
                    ngram_inputs=None,
                    request_history_seeds=None,
                    input_logprob_plan=None,
                    sampled_top_k=0,
                    stop_criteria=(),
                    admission_ids=[1],
                    grammar_inputs=g_in,
                )
                self.assertIs(res.grammar_completion, sentinel)
        self.assertEqual(grammar_calls, [None, active_grammar])
        self.assertEqual(step_calls[-2:], [("xgrammar", 1, True), ("xgrammar", 1, True)])

    def test_plan_packed_block_tables_host_and_stage_mega_interstep_h2d(self):
        if torch is None:
            self.skipTest("torch not available on CPU host")
        import numpy as np
        from tokenspeed.runtime.execution.input_buffer import InputBuffers
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
        from tokenspeed.runtime.execution.model_executor import ModelExecutor

        executor = object.__new__(ModelExecutor)
        executor.device = "cpu"
        executor._cache_runtime_contract = SimpleNamespace(
            group_specs=(
                SimpleNamespace(group_id="full_attention", attn_kind="paged"),
                SimpleNamespace(group_id="kda_state", attn_kind="state"),
            )
        )
        ib = SimpleNamespace(
            device="cpu",
            _mega_h2d_dev=None,
            _bulk_layout=InputBuffers._bulk_layout,
        )
        ib.alloc_bulk_pinned = lambda *specs: InputBuffers.alloc_bulk_pinned(ib, *specs)
        ib.mega_h2d_stage_device = lambda n: InputBuffers.mega_h2d_stage_device(ib, n)
        executor.input_buffers = ib

        full_win = np.array([[10, 11, 12], [20, 21, 22]], dtype=np.int32)
        state_win = np.array([[3, 4], [5, 6]], dtype=np.int32)
        forward_op = SimpleNamespace(
            request_pool_indices=[2, 5],
            execution_slots=[1, 4],
            execution_slot_fresh=[True, False],
            block_table_windows=lambda: {
                "full_attention": (full_win, 5),
                "kda_state": (state_win, 2),
            },
            block_table_spans=lambda: {
                "full_attention": np.array([[1, 4], [0, 3]], dtype=np.int32),
                "kda_state": np.array([[0, 2], [0, 2]], dtype=np.int32),
            },
        )
        group_ids, packable, empty_groups, total = (
            ModelExecutor._plan_packed_block_tables_host(
                executor, forward_op, num_requests=2
            )
        )
        self.assertEqual(group_ids, ("full_attention", "kda_state"))
        self.assertEqual(empty_groups, [])
        self.assertEqual(total, 2 * 5 + 2 * 2)
        self.assertEqual([k for k, *_ in packable], ["full_attention", "kda_state"])
        self.assertEqual(packable[0][4].tolist(), [1, 0])

        rows_obj = SimpleNamespace()
        (
            cache_metadata,
            dev_req,
            dev_exec,
            dev_fresh,
            num_fresh,
            dev_did,
            dev_moes,
        ) = ModelExecutor._stage_mega_interstep_h2d(
            executor,
            forward_op,
            bs=2,
            decode_input_ids=[101, 202],
            moe_specs=[(rows_obj, (7, 9))],
        )
        self.assertEqual(dev_req.tolist(), [2, 5])
        self.assertEqual(dev_exec.tolist(), [1, 4])
        self.assertEqual(num_fresh, 1)
        self.assertEqual(dev_fresh.tolist(), [1])
        self.assertEqual(dev_did.tolist(), [101, 202])
        self.assertEqual(len(dev_moes), 1)
        self.assertEqual(dev_moes[0].tolist(), [7, 9])
        tables = cache_metadata.tables(active_forward_op=forward_op)
        self.assertEqual(
            tables["full_attention"].tolist(),
            [[0, 10, 11, 12, -1], [20, 21, 22, -1, -1]],
        )
        self.assertEqual(tables["kda_state"].tolist(), [[3, 4], [5, 6]])

    def test_detect_platform_prefers_npu_over_cuda(self):
        from unittest.mock import patch

        from tokenspeed_kernel import platform as plat_mod

        fake_npu = plat_mod.PlatformInfo(
            vendor="ascend",
            arch_version=plat_mod.ArchVersion(9, 1),
            device_name="Ascend910B2C",
            device_count=1,
            total_memory=64 << 30,
            memory_bandwidth=0.0,
            sm_count=24,
            max_threads_per_sm=0,
            max_shared_memory_per_sm=0,
        )
        with (
            patch.object(plat_mod, "_npu_is_available", return_value=True),
            patch.object(plat_mod, "_detect_npu_platform", return_value=fake_npu),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(
                plat_mod,
                "_detect_cuda_platform",
                side_effect=AssertionError("must not pick CUDA when NPU is available"),
            ),
        ):
            info = plat_mod._detect_platform()
        self.assertEqual(info.vendor, "ascend")
        self.assertFalse(info.is_nvidia)

    def test_fallback_try_mega_prepare_merges_target_and_draft_into_single_launch(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
        from tokenspeed.runtime.execution.forward_step import ForwardStepRunner
        from tokenspeed_kernel_npu.ops import metadata as meta_mod

        events: list[str] = []
        launches: list[dict] = []

        runner = ForwardStepRunner.__new__(ForwardStepRunner)
        runner.device = "npu:0"
        runner.draft_attn_backend = object()
        runner.drafter = SimpleNamespace(
            draft_seq_lens_buf=torch.zeros(8, dtype=torch.int32)
        )

        def fake_collect(
            padded_bs,
            actual_bs,
            req_pool_indices,
            seq_lens,
            *,
            forward_mode,
            block_tables,
            use_graph,
            include_draft=True,
        ):
            events.append(f"collect:{include_draft}")
            self.assertTrue(include_draft)
            return {
                "unpacked_tables": {"sources": [torch.zeros((4, 2), dtype=torch.int32)]},
                "kda_op": None,
                "kda_qsl_op": None,
                "tls_op": None,
                "finalize": lambda: events.append("finalize"),
            }

        runner.collect_mega_decode_ops = fake_collect

        seq_lens = torch.tensor([16, 24, 32, 40], dtype=torch.int32)
        req_pool = torch.tensor([0, 1, 2, 3], dtype=torch.int64)

        def fake_launch(**kwargs):
            events.append("launch")
            launches.append(kwargs)

        with (
            patch.object(meta_mod, "mega_decode_tables_and_state_available", return_value=True),
            patch.object(meta_mod, "mega_decode_tables_and_state", side_effect=fake_launch),
        ):
            ok = runner._try_mega_prepare_decode_metadata(
                4,
                4,
                req_pool,
                seq_lens,
                forward_mode=ForwardMode.DECODE,
                use_graph=True,
                settle=lambda: events.append("settle"),
                block_tables={},
            )

        self.assertTrue(ok)
        self.assertEqual(len(launches), 1)
        self.assertEqual(events, ["collect:True", "settle", "launch", "finalize"])
        self.assertEqual(runner.drafter.draft_seq_lens_buf[:4].tolist(), [16, 24, 32, 40])

    def test_dflash_context_cache_locations_reuses_decode_window_without_kernel(self):
        from types import SimpleNamespace

        from tokenspeed.runtime.execution.drafter.dflash import DFlash
        from tokenspeed.runtime.layers.attention.backends.paged.router import (
            CacheGroupRouter,
        )

        bs, width = 4, 8
        precomputed = torch.arange(bs * width, dtype=torch.int64) + 100
        router = CacheGroupRouter.__new__(CacheGroupRouter)
        router._stacks = SimpleNamespace(decode_locs=precomputed.unsqueeze(0))
        router._decode_request_offset = 0
        router.spec_num_tokens = width
        router.decode_write_locations = SimpleNamespace(tokens_per_req=width)
        router._draft_history_index = lambda: 0

        uniform_calls = []
        router.draft_write_locations_uniform = (
            lambda out, starts, w: uniform_calls.append((starts.tolist(), w))
        )

        drafter = DFlash.__new__(DFlash)
        drafter.attn_backend = router
        drafter.spec_num_tokens = width
        drafter.draft_query_width = width
        drafter.tree_spec = None
        drafter._mega_post_verify_state = None
        drafter.context_starts_buf = torch.zeros(bs, dtype=torch.int64)
        drafter.context_locs_buf = torch.zeros(bs * width, dtype=torch.int64)
        drafter.input_buffers = SimpleNamespace(
            positions_buf=torch.arange(bs * width, dtype=torch.int64)
        )

        ctx = SimpleNamespace(
            num_extends=0, bs=bs, input_num_tokens=bs * width, decode_query_indptr=None
        )
        locs = DFlash._context_cache_locations(drafter, ctx)
        self.assertEqual(locs.data_ptr(), precomputed.data_ptr())
        self.assertEqual(locs.tolist(), precomputed.tolist())
        self.assertEqual(uniform_calls, [])

        # DSpark (narrowed draft_query_width) must fall back to draft_write_locations_uniform.
        drafter.draft_query_width = width - 1
        DFlash._context_cache_locations(drafter, ctx)
        self.assertEqual(len(uniform_calls), 1)

        # Active _mega_post_verify_state (decode_locs already overwritten for next proposal) must fall back.
        drafter.draft_query_width = width
        drafter._mega_post_verify_state = (bs, None, None)
        DFlash._context_cache_locations(drafter, ctx)
        self.assertEqual(len(uniform_calls), 2)

    def test_non_mrope_skips_mrope_padding_scrub_and_pure_decode_history_skips_cumsum(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from tokenspeed.runtime.execution.input_buffer import InputBuffers

        ib = InputBuffers(
            max_bs=8,
            max_num_tokens=64,
            state_write_padding_pool_index=16,
            device="cpu",
            model_is_mrope=False,
        )
        ib.mrope_positions_buf.fill_(77)

        # Pure decode history layout must not call torch.cumsum.
        with patch.object(
            torch,
            "cumsum",
            side_effect=AssertionError("pure decode history should use arange, not cumsum"),
        ):
            ib.prepare_request_token_history_inputs(
                batch_size=4, num_extends=0, decode_width=8
            )
        self.assertEqual(ib.input_start_offsets_buf[:5].tolist(), [0, 8, 16, 24, 32])
        self.assertEqual(ib.active_request_mask_buf[:4].tolist(), [True, True, True, True])

        # Non-MRoPE fallback scrub must leave mrope_positions_buf untouched.
        ib._pad_tape = None
        fwd = SimpleNamespace(
            request_ids=["r0", "r1"],
            num_extends=lambda: 0,
            request_pool_indices=[0, 1],
            input_lengths=[8, 8],
            decode_input_ids=None,
            execution_slots=[0, 1],
            execution_slot_fresh=[False, False],
            extend_prefix_lens=[],
            prefill_lengths=[],
        )
        states = SimpleNamespace(
            has_request_token_history=False,
            valid_cache_lengths=torch.tensor([10, 20], dtype=torch.int32),
        )
        with patch(
            "tokenspeed.runtime.execution.input_buffer.fused_decode_input_prep",
            side_effect=lambda **kw: None,
        ):
            ib.fill_input_buffers(fwd, states, total_tokens=16)
        self.assertTrue((ib.mrope_positions_buf == 77).all().item())

    def test_deferred_verify_packs_d2h_and_fuses_frontier_and_overlaps_clamp_on_d2h_stream(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch

        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
        from tokenspeed.runtime.execution.model_executor import ModelExecutor
        from tokenspeed.runtime.execution.nan_guard import NanGuard
        from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
        from tokenspeed.runtime.sampling.backends.ascend_full import (
            AscendFullSamplingBackend,
        )

        bs, width, vocab = 4, 8, 128
        max_pad = 8
        pack_size = max_pad * width + 3 * max_pad
        pack_buf = torch.zeros(pack_size, dtype=torch.int32)
        pred_view = pack_buf[: bs * width]
        acc_view = pack_buf[max_pad * width : max_pad * width + bs]
        req_ends_view = pack_buf[max_pad * width + max_pad : max_pad * width + 2 * max_pad]
        nan_pack_view = pack_buf[max_pad * width + 2 * max_pad : max_pad * width + 3 * max_pad]

        # Build minimal AscendFullSamplingBackend stub without hardware init.
        sb = AscendFullSamplingBackend.__new__(AscendFullSamplingBackend)
        sb.config = SimpleNamespace(
            enable_output_cumulative_probs=False,
            enable_output_logprobs=False,
        )
        sb._max_pad_bs = max_pad
        sb._predict_max = max_pad * width
        sb._output_pack_buf = pack_buf
        sb._accept_length_buf = pack_buf[max_pad * width : max_pad * width + max_pad]
        sb._request_ends_pack_buf = req_ends_view
        sb._nan_flags_pack_buf = nan_pack_view
        sb._last_verify_flags = (False, False, False, False)
        sb._armed_nan = False

        def _arm():
            sb._armed_nan = True

        def _consume():
            used = sb._armed_nan
            sb._armed_nan = False
            return used

        def _clear():
            sb._armed_nan = False

        sb.arm_packed_nan_flags = _arm
        sb.consume_packed_nan_flags = _consume
        sb.clear_packed_nan_flags = _clear

        # Simulate NpuLiteDFlash with deferred verify & Op2 frontier fusion.
        class _FakeLiteDFlash:
            supports_mega_post_verify_prep = False
            supports_fused_state_publish = True
            draft_sampler = None

            def __init__(self):
                self._verified_lengths = None
                self._frontier_advanced = False

            def rewrite_verify_outputs(self, ctx, tokens, lengths):
                self._verified_lengths = lengths

            def arm_state_publish(self, indices):
                pass

            def run(self, base_ctx, logits_output, output_tokens, accept_lengths):
                self._frontier_advanced = True
                return torch.zeros((base_ctx.bs, width), dtype=torch.int32)

            def consume_published_in_draft(self):
                return True

            def consume_frontier_advanced_in_draft(self):
                v = self._frontier_advanced
                self._frontier_advanced = False
                return v

        drafter = _FakeLiteDFlash()
        executor = ModelExecutor.__new__(ModelExecutor)
        executor.drafter = drafter
        executor.sampling_backend = sb
        executor.tree_spec = None
        executor.full_vocab_topk = None
        executor._simulated_accept_length = None
        executor.grammar_runtime = None
        executor.config = SimpleNamespace(pp_size=1, pp_rank=0, spec_num_tokens=width)
        executor.device = "cpu"
        executor.request_ends = torch.zeros(max_pad, dtype=torch.int32)
        executor.nan_guard = NanGuard(max_pad, "cpu")
        executor.input_buffers = SimpleNamespace(
            req_pool_indices_buf=torch.arange(max_pad, dtype=torch.int64),
            state_write_req_pool_indices_buf=torch.arange(max_pad, dtype=torch.int64),
            input_lengths_buf=torch.full((max_pad,), width, dtype=torch.int32),
            extend_prompt_lens_buf=torch.zeros(max_pad, dtype=torch.int32),
            state_write_padding_pool_index=max_pad,
        )

        stop_req_ends_ptrs = []

        def fake_apply_stop(
            indices, tokens, lengths, in_lens, ext_lens, req_ends, **kwargs
        ):
            stop_req_ends_ptrs.append(req_ends.data_ptr())
            req_ends.copy_(torch.tensor([0, 1, 0, 0], dtype=torch.int32))

        executor.runtime_states = SimpleNamespace(
            apply_stop_conditions=fake_apply_stop,
            vocab_size=vocab,
            valid_cache_lengths=torch.zeros(max_pad + 1, dtype=torch.int32),
            ngram_accepted_tokens=None,
        )

        def fake_sample_and_verify(logits_out, sampling_info, ctx, candidates):
            pred_view.fill_(5)
            pred_view[2 * width] = vocab + 10  # OOV on row 2
            acc_view.copy_(torch.tensor([3, 0, 2, 4], dtype=torch.int32))
            nan_pack_view[1] = 1  # NaN on row 1
            return pred_view, acc_view

        executor._sample_and_verify = fake_sample_and_verify

        ctx = SimpleNamespace(
            bs=bs,
            num_extends=0,
            forward_mode=ForwardMode.DECODE,
            decode_query_indptr=None,
            output_layout=ForwardOutputLayout(0, 0, bs, width),
        )
        from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput

        logits_out = LogitsProcessorOutput(next_token_logits=None)
        sampling_info = SimpleNamespace(vocab_mask=None)

        out_tok, out_acc = ModelExecutor._run_sampling(
            executor, logits_out, sampling_info, ctx, candidates=torch.zeros((bs, width), dtype=torch.int32)
        )
        self.assertEqual(stop_req_ends_ptrs, [req_ends_view.data_ptr()])
        self.assertEqual(sb.last_verify_flags, (False, False, True, True))
        self.assertEqual(executor._mega_post_verify_flags, (False, False, True, True))

        # Verify NanGuard.merge_oov merges OOV bit directly into _nan_flags_pack_buf.
        executor.nan_guard.merge_oov(out_tok, ctx, vocab, flags_out=sb._nan_flags_pack_buf)
        self.assertEqual(nan_pack_view[:bs].tolist(), [0, 1, 1, 0])
        self.assertEqual(executor.nan_guard.flags[:bs].tolist(), [0, 0, 0, 0])

        # Verify drafter_accept_lengths is skipped and frontier_in_draft updates flags.
        executor.forward_step = SimpleNamespace(draft_overlap=None)
        executor.attn_backend = SimpleNamespace(
            prepare_pending_recurrent_state=lambda *a, **kw: None,
            prepare_recurrent_state_acceptance=lambda *a, **kw: None,
            prepare_cache_batch=lambda *a, **kw: None,
            writeback_accepted_kv=lambda *a, **kw: None,
        )
        executor.dspark_context_producer = None
        executor.device_module = SimpleNamespace(current_stream=lambda: None)
        executor._run_target_forward = lambda c: logits_out
        executor._decode_candidates = lambda c: torch.zeros((bs, width), dtype=torch.int32)
        executor._record_draft_final_cache_step = lambda ne: None
        drafter.prepare_target_forward = lambda c: None
        drafter.target_forward_context = lambda c: nullcontext()
        drafter.clear_mega_post_verify_state = lambda: None

        with patch(
            "tokenspeed.runtime.execution.model_executor.drafter_accept_lengths",
            side_effect=AssertionError("redundant drafter_accept_lengths clamp must be skipped"),
        ):
            ModelExecutor._forward_step(executor, bs=bs, ctx=ctx, sampling_info=sampling_info)

        self.assertTrue(executor._last_step_mega_frontier_advanced)
        self.assertTrue(executor._last_step_mega_packed_d2h)
        self.assertTrue(executor._last_step_mega_packed_nan)
        self.assertEqual(sb.last_verify_flags, (False, True, True, True))

        # Verify plugin MegaDraftRuntime / NpuLiteDFlash enable_advance_frontier wiring.
        dflash_verify_path = (
            PLUGIN_ROOT
            / "tokenspeed_longcat"
            / "kernels"
            / "_ascend"
            / "dflash_verify.py"
        )
        plugin_dflash_path = (
            PLUGIN_ROOT
            / "tokenspeed_longcat"
            / "models"
            / "lite"
            / "_ascend"
            / "non_bitwise"
            / "dflash.py"
        )
        if dflash_verify_path.exists() and plugin_dflash_path.exists():
            dv_src = dflash_verify_path.read_text(encoding="utf-8")
            pd_src = plugin_dflash_path.read_text(encoding="utf-8")
            self.assertIn("enable_advance_frontier=advance_frontier", dv_src)
            self.assertIn("d._frontier_advanced_in_draft = advance_frontier", dv_src)
            self.assertIn("def consume_frontier_advanced_in_draft", pd_src)
            self.assertIn("_verified_lengths_unclamped", pd_src)

    def test_mega_decode_prep_asc_has_zero_tile_and_batched_scalar_stores(self):
        asc_path = (
            KERNEL_ROOT
            / "src"
            / "metadata"
            / "npu_metadata_ops"
            / "mega_decode_prep.asc"
        )
        if not asc_path.exists():
            self.skipTest(f"kernel repo not adjacent at {asc_path}")
        src = asc_path.read_text(encoding="utf-8")
        self.assertIn("zero_i32", src)
        self.assertIn("pipe.InitBuffer(zero_buf, kMegaTableTile * sizeof(int32_t));", src)
        self.assertIn("PipeBarrier<PIPE_MTE3>();", src)
        self.assertIn("single_tile_pos", src)


if __name__ == "__main__":
    unittest.main()

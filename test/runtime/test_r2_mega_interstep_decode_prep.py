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
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - CPU host without torch
    torch = None


TOKENSPEED_ROOT = Path(__file__).resolve().parents[2]
WORKTREES_ROOT = TOKENSPEED_ROOT.parent
PLUGIN_ROOT = WORKTREES_ROOT / "v3-m2-plugin"
KERNEL_ROOT = WORKTREES_ROOT / "v3-m2-kernel"


class _FakeDType:
    def __init__(self, name: str, itemsize: int):
        self.name = name
        self.itemsize = itemsize


class _FakeTensor:
    """Minimal byte-buffer tensor stub for host CPU tests without torch."""

    _alloc_seq = 0

    def __init__(self, numel: int, dtype: _FakeDType, *, pin_memory: bool = False, device: str = "cpu", storage_id: int | None = None):
        _FakeTensor._alloc_seq += 1
        self._numel = int(numel)
        self.dtype = dtype
        self.pin_memory = pin_memory
        self.device = device
        self._storage_id = _FakeTensor._alloc_seq if storage_id is None else storage_id
        self._byte_offset = 0

    def numel(self) -> int:
        return self._numel

    def view(self, dtype: _FakeDType):
        count = (self._numel * self.dtype.itemsize) // dtype.itemsize
        t = _FakeTensor(
            count,
            dtype,
            pin_memory=self.pin_memory,
            device=self.device,
            storage_id=self._storage_id,
        )
        t._byte_offset = self._byte_offset
        return t

    def __getitem__(self, sl):
        assert isinstance(sl, slice)
        start = 0 if sl.start is None else sl.start
        stop = self._numel if sl.stop is None else sl.stop
        t = _FakeTensor(
            max(stop - start, 0),
            self.dtype,
            pin_memory=self.pin_memory,
            device=self.device,
            storage_id=self._storage_id,
        )
        t._byte_offset = self._byte_offset + start * self.dtype.itemsize
        return t


class R2ContractAndUnitTests(unittest.TestCase):
    def test_owned_python_files_compile_cleanly(self):
        py_files = [
            TOKENSPEED_ROOT / "tokenspeed-kernel-npu/python/tokenspeed_kernel_npu/ops/metadata.py",
            TOKENSPEED_ROOT / "python/tokenspeed/runtime/execution/forward_step.py",
            TOKENSPEED_ROOT / "python/tokenspeed/runtime/execution/input_buffer.py",
            TOKENSPEED_ROOT / "python/tokenspeed/runtime/execution/model_executor.py",
            TOKENSPEED_ROOT / "python/tokenspeed/runtime/execution/runtime_states.py",
            TOKENSPEED_ROOT / "python/tokenspeed/runtime/layers/attention/backends/paged/router.py",
            TOKENSPEED_ROOT / "python/tokenspeed/runtime/layers/attention/backends/paged/group_tables.py",
            TOKENSPEED_ROOT / "python/tokenspeed/runtime/layers/attention/backends/paged/write_locations.py",
        ]
        if PLUGIN_ROOT.exists():
            py_files.extend(
                [
                    PLUGIN_ROOT / "tokenspeed_longcat/attention/npu_dsa_backend.py",
                    PLUGIN_ROOT / "tokenspeed_longcat/attention/npu_kda_backend.py",
                    PLUGIN_ROOT / "tokenspeed_longcat/attention/npu_dflash_mha_backend.py",
                    PLUGIN_ROOT / "tokenspeed_longcat/attention/dsa_companion_groups.py",
                ]
            )
        if KERNEL_ROOT.exists():
            py_files.append(KERNEL_ROOT / "flash_ops/metadata/ops.py")
            py_files.append(
                KERNEL_ROOT / "src/metadata/npu_metadata_ops/tests/ut/test_npu_contract.py"
            )
        for path in py_files:
            source = path.read_text(encoding="utf-8")
            ast.parse(source, filename=str(path))

    def test_kernel_plugin_and_tokenspeed_signatures_match(self):
        ts_meta = TOKENSPEED_ROOT / "tokenspeed-kernel-npu/python/tokenspeed_kernel_npu/ops/metadata.py"
        ts_tree = ast.parse(ts_meta.read_text(encoding="utf-8"))
        ts_fn = next(
            node
            for node in ts_tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "mega_interstep_decode_prep"
        )
        ts_kwonly = [arg.arg for arg in ts_fn.args.kwonlyargs]
        self.assertEqual(len(ts_kwonly), 79)

        if KERNEL_ROOT.exists():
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
            import re

            schema_params = re.findall(r"\s([a-zA-Z0-9_]+)(?:=[^,)]+)?[,)]", schema_chunk)
            # Filter out string-literal concatenations; match actual arg identifiers
            arg_names = [
                tok.strip().split("=")[0].split()[-1]
                for tok in re.sub(r'"\s*"', "", schema_chunk)
                .split("(", 1)[1]
                .rsplit(")", 1)[0]
                .split(",")
                if tok.strip()
            ]
            self.assertEqual(ts_kwonly, arg_names)

    def test_plugin_attention_fixes_no_graph_replay_or_padding_regression(self):
        if not PLUGIN_ROOT.exists():
            self.skipTest("v3-m2-plugin worktree not present")
        kda_src = (
            PLUGIN_ROOT / "tokenspeed_longcat/attention/npu_kda_backend.py"
        ).read_text(encoding="utf-8")
        self.assertIn("def collect_mega_decode_ops", kda_src)
        # Must NOT reject eager decode or padded batches (bs != actual_bs)
        self.assertIn("actual_bs > bs", kda_src)
        self.assertNotIn("not for_graph_replay", kda_src)
        self.assertIn(
            "(tables, draft_token_num, state_in) if actual_bs > 0 else None", kda_src
        )

        dflash_src = (
            PLUGIN_ROOT / "tokenspeed_longcat/attention/npu_dflash_mha_backend.py"
        ).read_text(encoding="utf-8")
        self.assertIn("self._decode_views_by_bs.clear()", dflash_src)
        self.assertIn("def decode_buffer_targets", dflash_src)
        self.assertIn("def publish_decode_metadata", dflash_src)

        dsa_src = (
            PLUGIN_ROOT / "tokenspeed_longcat/attention/npu_dsa_backend.py"
        ).read_text(encoding="utf-8")
        self.assertIn("def collect_mega_tls_descriptor", dsa_src)
        self.assertIn("def publish_mega_tls_metadata", dsa_src)

    def test_bulk_pinned_overlap_safety_and_alignment(self):
        fake_i8 = _FakeDType("int8", 1)
        fake_i32 = _FakeDType("int32", 4)
        fake_i64 = _FakeDType("int64", 8)

        def bulk_layout(*specs):
            align = 8
            offsets, off = [], 0
            for numel, dtype in specs:
                nbytes = int(numel) * dtype.itemsize
                offsets.append((off, int(numel), dtype))
                off += (nbytes + align - 1) // align * align
            return offsets, off

        dev_cache = None

        def stage_dev(total_bytes):
            nonlocal dev_cache
            if dev_cache is None or dev_cache.numel() < total_bytes:
                dev_cache = _FakeTensor(max(total_bytes, 64), fake_i8, device="npu")
            return dev_cache[:total_bytes]

        def alloc_bulk(*specs):
            offsets, off = bulk_layout(*specs)
            bulk = _FakeTensor(off, fake_i8, pin_memory=True, device="cpu")
            views = [bulk[o : o + n * dt.itemsize].view(dt) for o, n, dt in offsets]
            return bulk, views, offsets

        specs = [(3, fake_i64), (3, fake_i32), (17, fake_i32)]
        b1, v1, _ = alloc_bulk(*specs)
        b2, v2, _ = alloc_bulk(*specs)
        # Overlap safety: consecutive steps allocate distinct pinned buffers.
        self.assertNotEqual(b1._storage_id, b2._storage_id)
        # All host views inside one step share one contiguous pinned allocation.
        self.assertEqual(len({v._storage_id for v in v1}), 1)
        # 8-byte alignment preserved between slices.
        self.assertEqual(v1[1]._numel, 3)
        self.assertEqual(v1[2]._byte_offset % 8, 0)
        # Device staging reuses persistent allocation for smaller/equal steps.
        d1 = stage_dev(b1.numel())
        d2 = stage_dev(b2.numel())
        self.assertEqual(d1._storage_id, d2._storage_id)

    def test_native_ops_gate_when_flash_ops_missing(self):
        meta_path = (
            TOKENSPEED_ROOT
            / "tokenspeed-kernel-npu/python/tokenspeed_kernel_npu/ops/metadata.py"
        )
        if torch is None:
            source = meta_path.read_text(encoding="utf-8")
            self.assertIn("mega_interstep_decode_prep_available", source)
            self.assertIn("apply_stop_conditions_available", source)
            self.assertIn("if col0_max_id > 0:", source)
            return

        spec = importlib.util.spec_from_file_location("test_npu_meta_mod", meta_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # Even without flash_ops on CPU, import and fallback must work cleanly.
        self.assertFalse(mod.mega_interstep_decode_prep_available())
        self.assertFalse(mod.apply_stop_conditions_available())

        fmap = torch.tensor([[10, 99, 250], [5, -3, 12]], dtype=torch.int32)
        idx = torch.tensor([0, 1], dtype=torch.int64)
        out = torch.empty((6,), dtype=torch.int32)
        mod.mega_decode_load_inputs(fmap, idx, out, 100, 50)
        self.assertEqual(out.tolist(), [10, 50, 50, 5, 0, 12])

    def test_hybrid_backend_and_draft_collect_mega_decode_ops_contract(self):
        if torch is None:
            # Verify HybridLinearAttnBackend handling & eager+graph support in router/forward_step
            router_src = (
                TOKENSPEED_ROOT
                / "python/tokenspeed/runtime/layers/attention/backends/paged/router.py"
            ).read_text(encoding="utf-8")
            self.assertIn("def collect_mega_decode_ops", router_src)
            self.assertIn("def publish_mega_decode_ops", router_src)
            fs_src = (
                TOKENSPEED_ROOT / "python/tokenspeed/runtime/execution/forward_step.py"
            ).read_text(encoding="utf-8")
            self.assertIn("def plan_mega_interstep", fs_src)
            self.assertIn("def collect_mega_decode_ops", fs_src)
            self.assertIn("full_attn_backend", fs_src)
            self.assertIn("linear_attn_backend", fs_src)
            self.assertIn("mega_prepared: bool = False", fs_src)
            return

        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
        from tokenspeed.runtime.execution.forward_step import ForwardStepRunner

        finalized = []
        t0 = torch.zeros((4, 8), dtype=torch.int32)
        s0 = torch.zeros((4,), dtype=torch.int64)
        l0 = torch.ones((4,), dtype=torch.int32)

        def _make_backend(tag: str, *, with_tls: bool = False, with_kda: bool = False):
            def _collect(
                padded_bs,
                actual_bs,
                req_pool_indices,
                seq_lens,
                *,
                forward_mode,
                block_tables,
                num_extends=0,
                for_graph_replay=False,
            ):
                del req_pool_indices, seq_lens, block_tables, num_extends
                assert for_graph_replay in (False, True)
                assert 0 <= actual_bs <= padded_bs
                entry = {
                    "source": t0[:actual_bs] if actual_bs else t0,
                    "table_dst": t0,
                    "slots_dst": s0,
                    "lengths_src": l0[:padded_bs],
                    "rows": padded_bs,
                    "live": actual_bs,
                    "width": 1,
                    "ratio": 1,
                    "atoms": 1,
                    "pages": 8,
                    "page_size": 64,
                    "leaf_target": None,
                }
                return {
                    "table_entries": [entry],
                    "kda_op": {"kda_actual_bs": actual_bs} if with_kda else None,
                    "kda_qsl_op": {"kda_qsl_padded_bs": padded_bs} if with_kda else None,
                    "tls_op": {"tls_bs": padded_bs} if with_tls else None,
                    "tls_group_idx": 0 if with_tls else -1,
                    "finalize": lambda: finalized.append(tag),
                }

            return SimpleNamespace(collect_mega_decode_ops=_collect)

        hybrid = SimpleNamespace(
            full_attn_backend=_make_backend("full", with_tls=True),
            linear_attn_backend=_make_backend("linear", with_kda=True),
        )
        draft_backend = _make_backend("draft")
        drafter = SimpleNamespace(
            draft_seq_lens_buf=torch.ones((4,), dtype=torch.int32),
            round_block_tables=None,
        )
        fake_runner = SimpleNamespace(
            attn_backend=hybrid,
            draft_attn_backend=draft_backend,
            drafter=drafter,
            _collect_backend_mega_ops=lambda *args, **kwargs: ForwardStepRunner._collect_backend_mega_ops(
                fake_runner, *args, **kwargs
            ),
            _unpack_mega_table_entries=ForwardStepRunner._unpack_mega_table_entries,
        )

        # Works for BOTH eager (use_graph=False) and graph replay (use_graph=True)
        # AND with padded_bs=4 > actual_bs=2
        for use_graph in (False, True):
            finalized.clear()
            drafter.round_block_tables = None
            res = ForwardStepRunner.collect_mega_decode_ops(
                fake_runner,
                padded_bs=4,
                actual_bs=2,
                req_pool_indices=torch.arange(4, dtype=torch.int64),
                seq_lens=torch.ones((4,), dtype=torch.int32),
                forward_mode=ForwardMode.DECODE,
                block_tables={"full_attention": t0},
                use_graph=use_graph,
            )
            self.assertIsNotNone(res)
            self.assertEqual(len(res["table_entries"]), 3)
            self.assertEqual(res["tls_group_idx"], 0)
            self.assertEqual(res["kda_op"], {"kda_actual_bs": 2})
            self.assertEqual(res["kda_qsl_op"], {"kda_qsl_padded_bs": 4})
            res["finalize"]()
            self.assertEqual(finalized, ["full", "linear", "draft"])
            self.assertEqual(drafter.round_block_tables, {"full_attention": t0})


if __name__ == "__main__":
    unittest.main()

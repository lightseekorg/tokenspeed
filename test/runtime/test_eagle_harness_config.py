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

"""EAGLE-Harness server arguments: the trees and chains it serves and the
settings it refuses."""

import json
import os
import subprocess
import sys
import tempfile

import pytest
import torch
import torch.distributed as dist
from transformers import PretrainedConfig

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=2, suite="runtime-1gpu", exclusive_group="process-groups")

from tokenspeed_kernel.ops.sampling.eagle_harness import eagle_harness_sampled_max_rows

import tokenspeed.runtime.execution.drafter.eagle_harness.config as harness_config
from tokenspeed.runtime.execution.drafter.eagle_harness.config import (
    DEFAULT_TREE_VERIFY_WINDOW,
    _routes_experts,
    chain_table_width,
    chain_width_table,
    check_cost_tp_size,
    cost_data_verify_width,
    decode_graph_floors,
    first_rank_value,
    samples_trees,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.cost import max_batch_size
from tokenspeed.runtime.utils.server_args import ServerArgs


class TestEagleHarnessConfig:
    def _resolve_tree(self, algorithm, topk, steps, nodes, **overrides):
        # Harness verification needs tree rejection even on platforms defaulting to greedy.
        overrides.setdefault("sampling_backend", "triton")
        return ServerArgs(
            model="test/model",
            speculative_algorithm=algorithm,
            speculative_eagle_topk=topk,
            speculative_num_steps=steps,
            speculative_num_draft_tokens=nodes,
            **overrides,
        )

    def test_eagle_harness_trees(self, subtests):
        harness = {
            "speculative_exec_mode": 0,
            "speculative_data_path": "/cost/data",
            "max_num_seqs": 4,
        }
        chain = {
            **harness,
            "speculative_compute_intensity": "chain_intensity",
            "max_num_seqs": 64,
        }
        sampled = {
            "sampling_backend": "flashinfer",
        }
        # Lanes draft past the verify budget: (12 - 1) * 4 = 44 lane slots for 16 nodes.
        sa = self._resolve_tree("EAGLE4", 4, 12, 16, **harness)
        assert sa.eagle_harness and sa.speculative_draft_tree
        # EAGLE-4's cost measurement shape at TP > 1: lane masks of two words.
        sa = self._resolve_tree("EAGLE4", 8, 13, 64, **harness)
        assert sa.eagle_harness
        # A harness chain takes the draft-tree path with one child per node.
        sa = self._resolve_tree("EAGLE4", 1, 15, 16, **chain)
        assert sa.eagle_harness and sa.speculative_draft_tree
        # Exec mode 1 benchmarks chains like exec mode 0: the batch cut is a tree's.
        sa = self._resolve_tree(
            "EAGLE4", 1, 15, 16, **{**chain, "speculative_exec_mode": 1}
        )
        assert sa.eagle_harness
        for backend in ("flashinfer", "triton"):
            backend_sampled = {**sampled, "sampling_backend": backend}
            sa = self._resolve_tree("EAGLE4", 4, 12, 16, **harness, **backend_sampled)
            assert sa.eagle_harness and sa.sampling_backend == backend
            # A sampled chain draws each node's one child, as a tree its children.
            sa = self._resolve_tree("EAGLE4", 1, 15, 16, **chain, **backend_sampled)
            assert sa.eagle_harness and sa.sampling_backend == backend
        # A narrower chain serves from that data; its measurement is 15 steps / 16 tokens.
        sa = self._resolve_tree("EAGLE4", 1, 7, 8, **chain)
        assert sa.eagle_harness
        sa = self._resolve_tree(
            "EAGLE4", 1, 15, 16, **{**chain, "speculative_exec_mode": 2}
        )
        assert sa.eagle_harness
        tree = ("EAGLE4", 4, 12, 16)
        # Only exec mode 2 (up to 64 steps) meets the lane limit below the node limit.
        measure = {**harness, "speculative_exec_mode": 2}
        cases = [
            (("EAGLE4", 1, 7, 8), {}, "Static EAGLE4"),
            (("EAGLE4", 4, 34, 64), measure, "128 lane slots"),
            (("EAGLE4", 8, 17, 64), harness, "1024 drafted nodes"),
            (("EAGLE4", 2, 65, 64), harness, "2..64 steps"),
            (("EAGLE4", 2, 33, 64), harness, "for at most 32 steps"),
            (("EAGLE4", 3, 6, 16), harness, "1, 2, 4 or 8"),
            (
                tree,
                {**harness, "max_num_seqs": max_batch_size("high_intensity") + 1},
                f"serve at most {max_batch_size('high_intensity')}",
            ),
            (("EAGLE4", 1, 16, 16), chain, "at most 15 steps"),
            # Chain cost data covers widths up to 16 whatever the chain serving it verifies.
            (
                ("EAGLE4", 1, 7, 8),
                {**chain, "speculative_exec_mode": 2},
                "15 steps and 16 draft tokens",
            ),
            (
                ("EAGLE4", 1, 15, 16),
                {**chain, **sampled, "sampling_backend": "triton_full"},
                "flashinfer or triton",
            ),
            (
                tree,
                {**harness, **sampled, "sampling_backend": "greedy"},
                "flashinfer or triton",
            ),
            (
                ("EAGLE3", 4, 5, 16),
                {"sampling_backend": "sonic"},
                "recursive tree rejection",
            ),
        ]
        for (algorithm, topk, steps, nodes), overrides, message in cases:
            with (
                subtests.test(algorithm=algorithm, topk=topk, overrides=overrides),
                pytest.raises(ValueError, match=message),
            ):
                self._resolve_tree(algorithm, topk, steps, nodes, **overrides)

    def test_sampled_tree_rows_bound(self, monkeypatch):
        """A serving round (exec mode 0 or 1) draws children for at most 1024
        rows per depth (requests * topk, the draft noise key's row bits):
        refused above it, whatever the platform's tree cap."""
        # AMD CDNA's tree cap, so the bound binds on every platform.
        monkeypatch.setattr(harness_config, "max_batch_size", lambda intensity: 256)
        harness = {"speculative_exec_mode": 0, "speculative_data_path": "/cost/data"}
        # Both builds' noise key holds the row in 10 bits.
        assert eagle_harness_sampled_max_rows() == 1024
        for topk, steps, nodes in ((8, 13, 64), (4, 12, 16)):
            seqs = eagle_harness_sampled_max_rows() // topk  # 128 at top-k 8, 256 at 4
            sa = self._resolve_tree(
                "EAGLE4", topk, steps, nodes, **harness, max_num_seqs=seqs
            )
            assert sa.max_num_seqs == seqs
            if seqs < 256:
                with pytest.raises(ValueError, match=r"must be <= 1024, got 129 \* 8"):
                    self._resolve_tree(
                        "EAGLE4", topk, steps, nodes, **harness, max_num_seqs=seqs + 1
                    )
        # Cost measurement (exec mode 2) samples as serving does under a tree
        # rejection sampling backend, within the same bound; greedy draws no noise.
        measure = {**harness, "speculative_exec_mode": 2}
        with pytest.raises(
            ValueError, match=r"got 256 \* 8 \(exec mode 2 measures more under"
        ):
            self._resolve_tree("EAGLE4", 8, 13, 64, **measure, max_num_seqs=256)
        sa = self._resolve_tree("EAGLE4", 4, 12, 16, **measure, max_num_seqs=256)
        assert sa.max_num_seqs == 256
        sa = self._resolve_tree(
            "EAGLE4", 8, 13, 64, **measure, max_num_seqs=256, sampling_backend="greedy"
        )
        assert sa.max_num_seqs == 256

    def test_measurement_samples_trees_as_serving(self):
        """Serving rounds always sample; a measurement's do under a tree
        rejection sampling backend, so it times serving's sampler path."""
        harness = {"speculative_data_path": "/cost/data", "max_num_seqs": 64}
        assert samples_trees(
            self._resolve_tree("EAGLE4", 4, 12, 16, **harness, speculative_exec_mode=0)
        )
        for backend, sampled in (("triton", True), ("greedy", False)):
            sa = self._resolve_tree(
                "EAGLE4", 4, 12, 16, **harness, speculative_exec_mode=2,
                sampling_backend=backend,
            )  # fmt: skip
            assert samples_trees(sa) is sampled

    def test_eagle_harness_chain_width_table(self, subtests):
        chain = {
            "speculative_exec_mode": 0,
            "speculative_data_path": "/cost/data",
            "speculative_compute_intensity": "chain_intensity",
            "max_num_seqs": 64,
        }

        def table(steps=15, nodes=16, **overrides):
            sa = self._resolve_tree("EAGLE4", 1, steps, nodes, **{**chain, **overrides})
            return [(e.min_bs, e.width) for e in chain_width_table(sa)]

        # Off unless given: the confidence rule decides every round.
        assert table() == []
        assert table(speculative_chain_width_table="64:4,384:3") == [(64, 4), (384, 3)]
        # Sorted by batch size, widths capped at the chain's; a round takes the largest entry it reaches.
        width_table = {"speculative_chain_width_table": " 16:3 , 4:9 "}
        sa = self._resolve_tree("EAGLE4", 1, 7, 8, **{**chain, **width_table})
        entries = chain_width_table(sa)
        assert [(e.min_bs, e.width) for e in entries] == [(4, 8), (16, 3)]
        widths = {bs: chain_table_width(entries, bs) for bs in (3, 4, 15, 16, 64)}
        assert widths == {3: None, 4: 8, 15: 8, 16: 3, 64: 3}
        assert table(speculative_chain_width_table="off") == []
        # Trees and the cost measurement run no table.
        tree = {**chain, "speculative_compute_intensity": "high_intensity"}
        sa = self._resolve_tree("EAGLE4", 4, 12, 16, **{**tree, "max_num_seqs": 4})
        assert chain_width_table(sa) == ()
        assert table(speculative_exec_mode=2) == []
        for text in ("64", "64:4,", "a:4", "64:4:1", "0:4", "64:1", "8:4,8:3"):
            with (
                subtests.test(text=text),
                pytest.raises(ValueError, match="chain-width-table"),
            ):
                table(speculative_chain_width_table=text)

        # Chains serve 512 requests, the confidence rule at most 256 of them.
        wide = table(max_num_seqs=512, speculative_chain_width_table="257:4")
        assert wide == [(257, 4)]
        cases = [
            ({"max_num_seqs": 513}, "serve at most 512"),
            ({"max_num_seqs": 257}, "most 256"),
            ({"speculative_chain_width_table": "258:4", "max_num_seqs": 512}, "257"),
            ({"speculative_exec_mode": 2, "max_num_seqs": 257}, "in exec mode 2"),
        ]
        for overrides, message in cases:
            with (
                subtests.test(overrides=overrides),
                pytest.raises(ValueError, match=message),
            ):
                table(**overrides)

        # Cost data measured up to 8 requests: the confidence rule must not decide past it.
        with tempfile.TemporaryDirectory() as data_path:
            for bs in (1, 2, 4, 8):
                os.makedirs(os.path.join(data_path, "cost", f"bs_{bs}"))
            measured = {"speculative_data_path": data_path}
            with pytest.raises(ValueError, match="measured up to 8 requests"):
                table(**measured)
            assert table(**measured, speculative_chain_width_table="9:4") == [(9, 4)]
            assert table(**measured, max_num_seqs=8) == []

    def test_decode_graph_floors(self):
        """Each decode graph's floor: the live batches replaying it are those
        above it, up to the graph's padded batch."""
        chain = {
            "speculative_exec_mode": 0,
            "speculative_data_path": "/cost/data",
            "speculative_compute_intensity": "chain_intensity",
            "max_num_seqs": 64,
        }

        def floors(**overrides):
            sa = self._resolve_tree("EAGLE4", 1, 15, 16, **{**chain, **overrides})
            return dict(decode_graph_floors(sa))

        # Batches pad up to the next entry: a graph serves those above the entry before.
        assert floors(cudagraph_capture_sizes=[1, 4, 8, 16]) == {
            1: 0,
            4: 1,
            8: 4,
            16: 8,
        }
        # Without padding a graph serves its own batch size only.
        no_padding = floors(
            cudagraph_capture_sizes=[1, 4, 8], disable_cuda_graph_padding=True
        )
        assert no_padding == {1: 0, 4: 3, 8: 7}
        # A ladder above --max-num-seqs ends at it.
        ladder = floors(cudagraph_capture_sizes=[1, 32, 128])
        assert ladder == {1: 0, 32: 1, 63: 32, 64: 63}

    def test_tree_verify_window_default(self, tmp_path):
        """An EAGLE-Harness tree without --speculative-num-draft-tokens
        verifies up to 16, limited by its tree and its cost data; an explicit
        window always wins."""
        harness = {
            "speculative_exec_mode": 0,
            "speculative_data_path": str(tmp_path),
            "max_num_seqs": 4,
        }

        def tree(topk=4, steps=12, nodes=None, **overrides):
            return self._resolve_tree(
                "EAGLE4", topk, steps, nodes, **{**harness, **overrides}
            )

        assert DEFAULT_TREE_VERIFY_WINDOW == 16
        # No cost data yet (or unreadable): the default.
        assert cost_data_verify_width(str(tmp_path)) is None
        assert tree().speculative_num_draft_tokens == 16
        # The user's window wins, narrower or wider.
        assert tree(nodes=8).speculative_num_draft_tokens == 8
        assert tree(nodes=32).speculative_num_draft_tokens == 32
        # A tree of fewer nodes: 1 + 2 + (2 - 1) * 2 * 2 = 7.
        assert tree(topk=2, steps=2).speculative_num_draft_tokens == 7

        def cost(widths):
            for bs in (1, 8):
                d = tmp_path / "cost" / f"bs_{bs}" / "model_llm"
                d.mkdir(parents=True, exist_ok=True)
                (d / "model_interval_0.json").write_text(
                    json.dumps({"index": [w - 1 for w in widths]})
                )

        # Cost data measured to 8 serves window 8; wider cost data, the default.
        cost([1, 4, 8])
        assert cost_data_verify_width(str(tmp_path)) == 8
        assert tree().speculative_num_draft_tokens == 8
        assert tree(nodes=16).speculative_num_draft_tokens == 16
        # Exec mode 2 measures into the run directory: not limited by it.
        assert tree(speculative_exec_mode=2).speculative_num_draft_tokens == 16
        cost([1, 4, 8, 16, 32])
        assert cost_data_verify_width(str(tmp_path)) == 32
        assert tree().speculative_num_draft_tokens == 16
        assert tree(nodes=32).speculative_num_draft_tokens == 32
        # The widest over the batch sizes: high intensity to 4 measures width
        # 1 alone at one request, 1 and 4 at 16 requests.
        run = tmp_path / "high4"
        for bs, widths in ((1, [1]), (16, [1, 4])):
            d = run / "cost" / f"bs_{bs}" / "model_llm"
            d.mkdir(parents=True)
            (d / "model_interval_0.json").write_text(
                json.dumps({"index": [w - 1 for w in widths]})
            )
        assert cost_data_verify_width(str(run)) == 4
        assert tree(speculative_data_path=str(run)).speculative_num_draft_tokens == 4
        # A batch size still measuring (no interval yet) is skipped.
        (run / "cost" / "bs_32" / "model_llm").mkdir(parents=True)
        assert cost_data_verify_width(str(run)) == 4
        # Other trees still need their node budget.
        with pytest.raises(ValueError, match="node budget"):
            self._resolve_tree("EAGLE3", 4, 5, None)

    def test_moe_targets(self):
        # Dense variants of some configs set the expert counts to None.
        assert not _routes_experts(PretrainedConfig(num_experts=None))
        assert _routes_experts(PretrainedConfig(num_experts=None, n_routed_experts=512))
        assert _routes_experts(PretrainedConfig(architectures=["Qwen3MoeForCausalLM"]))


def _first_rank_worker(rank: int, init_file: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    try:
        group = dist.new_group([0, 1], backend="gloo")
        config = first_rank_value(lambda: {"batch_size": 24 + rank}, group)
        assert config == {"batch_size": 24}

        def missing() -> dict:
            raise FileNotFoundError(f"rank {rank} has no benchmark config")

        with pytest.raises(FileNotFoundError, match="rank 0 has no"):
            first_rank_value(missing, group)
    finally:
        dist.destroy_process_group()


def test_every_rank_takes_the_first_ranks_read(tmp_path):
    """Whatever a rank's own files hold, it takes the first rank's read: its
    value, or the exception it raised."""
    torch.multiprocessing.spawn(
        _first_rank_worker, args=(str(tmp_path / "init"),), nprocs=2
    )


def test_cost_data_tp_size(tmp_path):
    """The server refuses cost data measure_run stamped with another TP size,
    and serves unstamped (older) data."""
    check_cost_tp_size(str(tmp_path), 2)  # no config at all
    config = tmp_path / "config"
    config.mkdir()
    stamp = config / "measure_config.json"
    stamp.write_text('{"batch_size": 32}')
    check_cost_tp_size(str(tmp_path), 2)
    stamp.write_text('{"batch_size": 32, "tp_size": 2}')
    check_cost_tp_size(str(tmp_path), 2)
    with pytest.raises(ValueError, match="measured at TP 2, but this server runs TP 1"):
        check_cost_tp_size(str(tmp_path), 1)


def test_server_args_and_cost_import_without_a_device():
    """ServerArgs and the cost processing import on a host without a device:
    they import the kernel sampling package, which needs one, only where they
    use it."""
    probe = (
        "import torch\n"
        "assert not torch.cuda.is_available()\n"
        "from tokenspeed.runtime.utils.server_args import ServerArgs\n"
        "from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (\n"
        "    max_batch_size,\n"
        ")\n"
        "assert max_batch_size('chain_intensity') == 512\n"
    )
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
    )
    subprocess.run([sys.executable, "-c", probe], env=env, check=True, timeout=300)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))

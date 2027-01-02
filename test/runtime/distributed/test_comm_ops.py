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

"""Tests for comm_ops and comm_backend.

Spawns real distributed workers to test all_reduce, all_gather, reduce_scatter,
token_all_gather, token_reduce_scatter, fused ops, and backend registry.

Usage:
    python -m pytest test/runtime/distributed/test_comm_ops.py -v
"""

import importlib.util
from functools import partial
from test.runtime.rank_workers_test_utils import file_rendezvous
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.platform import ArchVersion, current_platform

from tokenspeed.runtime.distributed.comm_ops import all_to_all_single
from tokenspeed.runtime.distributed.mapping import Mapping


class TestAutoBackendTopology:
    @pytest.fixture
    def backend(self, monkeypatch):
        from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
        from tokenspeed.runtime.utils.env import global_server_args_dict

        monkeypatch.setitem(
            global_server_args_dict,
            "mapping",
            SimpleNamespace(nprocs_per_node=4),
        )
        backend = AutoBackend()
        backend._nccl = Mock()
        backend._rsag = Mock()
        backend._iris = Mock()
        backend._trtllm_ar = Mock()
        backend._trtllm_ar.has_trtllm_ar.return_value = False
        backend._trtllm_ar.lamport_all_gather.return_value = None
        # No group prepared a one-hop exchange.
        backend._small_exchanges = {}
        # A host-spread group's rsag routing keys on the fabric probe, so pin
        # both the probe and the local device count the tests assume.
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
        return backend

    @staticmethod
    def _set_fabric(monkeypatch, supported: bool) -> None:
        import tokenspeed_kernel.ops.communication.fabric as fabric

        monkeypatch.setattr(fabric, "group_has_fabric", lambda ranks: supported)

    @pytest.mark.parametrize("deterministic", [False, True])
    @pytest.mark.parametrize("batch_invariant", [False, True])
    @pytest.mark.parametrize("routed_top_k", [None, 6])
    def test_mhc_fusion_honors_deterministic_backend(
        self, backend, monkeypatch, deterministic, batch_invariant, routed_top_k
    ):
        from tokenspeed.runtime.utils.env import global_server_args_dict

        monkeypatch.setitem(
            global_server_args_dict, "force_deterministic_rsag", deterministic
        )
        monkeypatch.setitem(
            global_server_args_dict, "batch_invariant_collectives", batch_invariant
        )
        args = (Mock(),) * 6 + (1e-6, (0, 1, 2, 3))
        norm_weight = torch.empty(5120, dtype=torch.bfloat16)
        supported = backend.supports_all_reduce_mhc_norm(
            args[0], norm_weight, args[7], routed_top_k=routed_top_k
        )
        if deterministic or batch_invariant:
            assert supported is False
            backend._trtllm_ar.supports_all_reduce_mhc_norm.assert_not_called()
            backend._trtllm_ar.all_reduce_mhc_norm.assert_not_called()
        else:
            assert (
                supported
                is backend._trtllm_ar.supports_all_reduce_mhc_norm.return_value
            )
            backend._trtllm_ar.supports_all_reduce_mhc_norm.assert_called_once_with(
                args[0], norm_weight, args[7], routed_top_k=routed_top_k
            )
            result = backend.all_reduce_mhc_norm(*args)
            assert result is backend._trtllm_ar.all_reduce_mhc_norm.return_value
            backend._trtllm_ar.all_reduce_mhc_norm.assert_called_once_with(
                *args, fp8_out=None
            )

    def test_mhc_execution_error_propagates_without_fallback(self, backend):
        backend._trtllm_ar.all_reduce_mhc_norm.side_effect = RuntimeError(
            "kernel failed"
        )
        with pytest.raises(RuntimeError, match="kernel failed"):
            backend.all_reduce_mhc_norm(*(Mock(),) * 6, 1e-6, (0, 1))
        backend._trtllm_ar.supports_all_reduce_mhc_norm.assert_not_called()
        backend._nccl.all_reduce.assert_not_called()
        backend._rsag.all_reduce.assert_not_called()
        backend._iris.all_reduce.assert_not_called()

    class _IrisPost:
        """A one-rank Iris stand-in: its fused result is the mHC post itself."""

        def supports_all_reduce_mhc_post(self, x, group):
            return x.shape[-1] % 128 == 0

        def all_reduce_mhc_post(self, tensor, residual, post, comb, group, addend):
            partial = tensor if addend is None else tensor + addend
            mixed = torch.einsum("tij,tih->tjh", comb, residual)
            return post.unsqueeze(-1) * partial.unsqueeze(-2) + mixed

    @pytest.mark.parametrize("amd", [False, True])
    @pytest.mark.parametrize("deterministic", [False, True])
    def test_mhc_post_fusion_follows_the_iris_route(
        self, backend, monkeypatch, amd, deterministic
    ):
        import tokenspeed.runtime.distributed.comm_backend.auto as auto
        from tokenspeed.runtime.utils.env import global_server_args_dict

        monkeypatch.setattr(
            auto,
            "current_platform",
            lambda: SimpleNamespace(
                is_amd=amd, is_cdna5=False, arch_version=ArchVersion(9, 5)
            ),
        )
        monkeypatch.setitem(
            global_server_args_dict, "force_deterministic_rsag", deterministic
        )
        monkeypatch.setattr(backend, "route", lambda *args: auto.Route.TIERED)
        monkeypatch.setattr(backend, "_iris_maps_world", lambda: True)
        backend._iris = self._IrisPost()
        group = (0, 1, 2, 3)
        assert backend.defers_all_reduce_to_mhc_post() is amd
        admitted = amd and not deterministic
        assert backend.supports_all_reduce_mhc_post(torch.empty(3, 256), group) is (
            admitted
        )
        # Iris's own answer stands where routing admits it.
        assert backend.supports_all_reduce_mhc_post(torch.empty(3, 200), group) is False
        generator = torch.Generator().manual_seed(0)
        x, addend = torch.randn(2, 3, 256, generator=generator)
        residual = torch.randn(3, 4, 256, generator=generator)
        post = torch.rand(3, 4, generator=generator)
        comb = torch.rand(3, 4, 4, generator=generator)
        result = backend.all_reduce_mhc_post(x, residual, post, comb, group, addend)
        if amd:
            expected = post.unsqueeze(-1) * (x + addend).unsqueeze(-2) + (
                comb.unsqueeze(-1) * residual.unsqueeze(-2)
            ).sum(-3)
            torch.testing.assert_close(result, expected)
        else:
            assert result is None

    def test_group_spans_nodes(self, backend):
        assert not backend._group_spans_nodes((0, 1, 2, 3))
        assert not backend._group_spans_nodes((4, 5, 6, 7))
        assert backend._group_spans_nodes((0, 1, 4, 5))

    @pytest.mark.parametrize("method", ["token_all_gather", "token_reduce_scatter"])
    def test_host_spread_token_ops_without_fabric_use_nccl(
        self, backend, monkeypatch, method
    ):
        self._set_fabric(monkeypatch, False)
        tensor = Mock()
        scattered = [1] * 8
        getattr(backend._nccl, method).return_value = "nccl-result"

        result = getattr(backend, method)(tensor, tuple(range(8)), scattered)

        assert result == "nccl-result"
        getattr(backend._nccl, method).assert_called_once_with(
            tensor, tuple(range(8)), scattered
        )
        getattr(backend._rsag, method).assert_not_called()

    @pytest.mark.parametrize("method", ["token_all_gather", "token_reduce_scatter"])
    def test_host_spread_token_ops_with_fabric_use_rsag(
        self, backend, monkeypatch, method
    ):
        """An NVLink domain can span hosts; the fabric decides, not the count."""
        self._set_fabric(monkeypatch, True)
        tensor = Mock()
        scattered = [1] * 8
        getattr(backend._rsag, method).return_value = "rsag-result"

        result = getattr(backend, method)(tensor, tuple(range(8)), scattered)

        assert result == "rsag-result"
        getattr(backend._nccl, method).assert_not_called()

    @pytest.mark.parametrize("method", ["token_all_gather", "token_reduce_scatter"])
    def test_a_strided_group_smaller_than_one_host_is_still_probed(
        self, backend, monkeypatch, method
    ):
        """``Mapping`` groups are strided, so rank count does not locate them.

        An attention DP group is ``(0, 8)`` at ``attn_tp_size=8``: two ranks,
        fewer than one host holds, living on two hosts. Sizing it against the
        local device count would admit it with no probe, and a group the fabric
        cannot map hangs inside the rendezvous rather than falling back.
        """
        groups: list[tuple[int, ...]] = []
        self._set_fabric(monkeypatch, False)
        import tokenspeed_kernel.ops.communication.fabric as fabric

        monkeypatch.setattr(
            fabric,
            "group_has_fabric",
            lambda ranks: groups.append(tuple(ranks)) or False,
        )
        getattr(backend._nccl, method).return_value = "nccl-result"

        result = getattr(backend, method)(Mock(), (0, 8), [1, 1])

        assert groups == [(0, 8)]
        assert result == "nccl-result"
        getattr(backend._rsag, method).assert_not_called()

    @pytest.mark.parametrize("deterministic", [False, True])
    @pytest.mark.parametrize("rows", [4, 5])
    @pytest.mark.parametrize(
        "method, addends",
        [
            ("token_add3_all_gather", "pair"),
            # Eager decode and serial captures gather the fused add3 output.
            ("token_add3_all_gather", "none"),
            ("token_reduce_scatter", "omitted"),
            ("token_all_gather", "omitted"),
        ],
    )
    def test_prepared_one_shot_token_ops_serve_up_to_their_capacity(
        self, backend, monkeypatch, method, addends, rows, deterministic
    ):
        from tokenspeed.runtime.distributed.comm_backend.auto import (
            AutoBackend,
            _OneShotTokenStates,
        )
        from tokenspeed.runtime.utils.env import global_server_args_dict

        monkeypatch.setitem(
            global_server_args_dict, "force_deterministic_rsag", deterministic
        )
        group = (0, 1, 2, 3)
        backend._token_rsag[(group, 256)] = _OneShotTokenStates(
            Mock(max_rows=4), Mock(max_rows=4)
        )
        one_shot = Mock(return_value="one-shot-result")
        for kernel in ("_one_shot_token_all_gather", "_one_shot_token_reduce_scatter"):
            monkeypatch.setattr(AutoBackend, kernel, staticmethod(one_shot))
        backend._rsag.token_state.return_value = None
        tensor = torch.empty(rows, 256, dtype=torch.bfloat16)
        args = {"pair": ((tensor, tensor),), "none": (None,), "omitted": ()}[addends]

        result = getattr(backend, method)(tensor, group, [rows] * 4, *args)

        # Plain gathers move bytes, and the one-shot gather may send -0.0 as +0.0.
        expected = method != "token_all_gather" and rows <= 4 and not deterministic
        assert one_shot.called == expected
        if addends == "none" and not expected:
            assert result is backend.token_all_gather(tensor, group, [rows] * 4)

    @pytest.mark.parametrize(
        "flag", ["force_deterministic_rsag", "batch_invariant_collectives"]
    )
    def test_prepare_token_rsag_builds_nothing_for_routes_that_never_take_it(
        self, backend, monkeypatch, flag
    ):
        import tokenspeed_kernel.ops.communication.trtllm as trtllm

        import tokenspeed.runtime.distributed.comm_backend.auto as auto
        from tokenspeed.runtime.utils.env import global_server_args_dict

        monkeypatch.setitem(global_server_args_dict, flag, True)
        monkeypatch.setattr(
            auto, "current_platform", lambda: SimpleNamespace(is_nvidia=True)
        )
        built = Mock(side_effect=AssertionError("IPC workspace built"))
        monkeypatch.setattr(trtllm, "TrtllmReduceScatterState", built, raising=False)
        monkeypatch.setattr(trtllm, "TrtllmAllGatherState", built, raising=False)

        assert not backend.prepare_token_rsag((0, 1, 2, 3), 256, 4)
        assert backend._token_rsag == {}
        built.assert_not_called()

    @pytest.mark.skipif(
        not current_platform().is_nvidia, reason="the one-shot states are NVIDIA's"
    )
    @pytest.mark.parametrize(
        "world_size, width, requested, capped",
        [
            (4, 7168, 256, 256),
            (8, 7168, 2000, 1170),
            (16, 7168, 300, 292),
            (16, 2**22, 1, None),
        ],
    )
    def test_prepare_token_rsag_caps_rows_where_the_kernel_offsets_stay_int32(
        self, backend, monkeypatch, world_size, width, requested, capped
    ):
        import tokenspeed_kernel.ops.communication.trtllm as trtllm

        import tokenspeed.runtime.distributed.comm_backend.auto as auto

        bound = trtllm.TrtllmReduceScatterState.max_rows_for
        built: list[int] = []

        class States:
            max_rows_for = staticmethod(bound)

            def __init__(self, group, max_rows, *args):
                self.max_rows = max_rows
                built.append(max_rows)

        monkeypatch.setattr(
            auto, "current_platform", lambda: SimpleNamespace(is_nvidia=True)
        )
        monkeypatch.setattr(backend, "_multicast_reachable", lambda group: True)
        monkeypatch.setattr(
            auto.pg_manager, "get_device_process_group", lambda group: group
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(trtllm, "TrtllmReduceScatterState", States)
        monkeypatch.setattr(trtllm, "TrtllmAllGatherState", States)

        group = tuple(range(world_size))
        assert backend.prepare_token_rsag(group, width, requested) is bool(capped)
        assert built == ([capped, capped] if capped else [])
        # Each prepared Lamport slot stays below 2**30 bytes.
        for rows in built:
            assert world_size**2 * rows * width * 2 < 2**30
            assert world_size**2 * (bound(world_size, width) + 1) * width * 2 >= 2**30

    @pytest.mark.parametrize("method", ["token_all_gather", "token_reduce_scatter"])
    def test_node_local_token_ops_use_rsag(self, backend, method):
        tensor = Mock()
        scattered = [1] * 4
        getattr(backend._rsag, method).return_value = "rsag-result"

        result = getattr(backend, method)(tensor, (0, 1, 2, 3), scattered)

        assert result == "rsag-result"
        getattr(backend._rsag, method).assert_called_once_with(
            tensor, (0, 1, 2, 3), scattered
        )
        getattr(backend._nccl, method).assert_not_called()

    def test_cross_node_all_reduce_falls_back_to_nccl(self, backend):
        # trtllm_ar is still consulted for a cross-node group: its mnnvl
        # workspace spans nodes, and it is only armed when that succeeded.
        # NCCL is the fallback for when it is not armed.
        backend._trtllm_ar.has_trtllm_ar.return_value = False
        tensor = torch.empty(1)
        backend._nccl.all_reduce.return_value = "nccl-result"

        result = backend.all_reduce(tensor, tuple(range(8)))

        assert result == "nccl-result"
        backend._nccl.all_reduce.assert_called_once_with(
            tensor, tuple(range(8)), op=None
        )
        backend._trtllm_ar.has_trtllm_ar.assert_called_once_with(tuple(range(8)))
        backend._iris.can_run.assert_not_called()

    def test_cross_node_all_reduce_uses_trtllm_when_armed(self, backend):
        """An armed mnnvl workspace serves cross-node groups directly."""
        backend._trtllm_ar.has_trtllm_ar.return_value = True
        backend._trtllm_ar.all_reduce.return_value = "trtllm-result"
        tensor = torch.empty(1)

        result = backend.all_reduce(tensor, tuple(range(8)))

        assert result == "trtllm-result"
        backend._nccl.all_reduce.assert_not_called()

    def test_host_spread_last_dim_all_gather_without_fabric_uses_nccl(
        self, backend, monkeypatch
    ):
        self._set_fabric(monkeypatch, False)
        tensor = Mock()
        tensor.dim.return_value = 2
        backend._nccl.all_gather.return_value = "nccl-result"

        result = backend.all_gather(tensor, tuple(range(8)), dim=-1)

        assert result == "nccl-result"
        backend._nccl.all_gather.assert_called_once_with(tensor, tuple(range(8)), -1)
        backend._rsag.all_gather.assert_not_called()

    def test_host_spread_last_dim_all_gather_with_fabric_uses_rsag(
        self, backend, monkeypatch
    ):
        self._set_fabric(monkeypatch, True)
        tensor = Mock()
        tensor.dim.return_value = 2
        backend._rsag.all_gather.return_value = "rsag-result"

        result = backend.all_gather(tensor, tuple(range(8)), dim=-1)

        assert result == "rsag-result"
        backend._nccl.all_gather.assert_not_called()

    def test_last_dim_all_gather_wider_than_the_buffer_takes_nccl(self, monkeypatch):
        """Rows past the prefill-sized RSAG buffer go to NCCL instead of asserting."""
        from tokenspeed.runtime.distributed.comm_backend import triton_rsag

        fallback = Mock()
        fallback.all_gather.return_value = "nccl-result"
        rsag = triton_rsag.TritonRSAGBackend(fallback=fallback)
        state = Mock(max_token_num=8192)
        monkeypatch.setattr(rsag, "_get_or_create", lambda group, hidden: state)
        monkeypatch.setattr(
            triton_rsag, "current_platform", lambda: Mock(is_nvidia=True)
        )
        inner = Mock(return_value="rsag-result")
        monkeypatch.setattr(triton_rsag, "all_gather_inner", inner)
        group = tuple(range(4))
        wide = torch.empty(27648, 384, dtype=torch.bfloat16)
        assert rsag.all_gather(wide, group, dim=-1) == "nccl-result"
        fallback.all_gather.assert_called_once_with(wide, group=group, dim=-1)
        inner.assert_not_called()
        fits = torch.empty(8192, 384, dtype=torch.bfloat16)
        assert rsag.all_gather(fits, group, dim=-1) == "rsag-result"
        inner.assert_called_once()

    def test_host_spread_all_reduce_still_keys_on_topology(self, backend, monkeypatch):
        """Fabric governs the rsag paths only: triton_ar stays node-local."""
        self._set_fabric(monkeypatch, True)
        backend._trtllm_ar.has_trtllm_ar.return_value = False
        tensor = torch.empty(1)
        backend._nccl.all_reduce.return_value = "nccl-result"

        assert backend.all_reduce(tensor, tuple(range(8))) == "nccl-result"
        backend._iris.can_run.assert_not_called()

    @pytest.mark.parametrize(
        ("arch", "maps_world", "group", "expected"),
        [
            (ArchVersion(12, 5), True, tuple(range(8)), "iris"),
            (ArchVersion(12, 5), False, tuple(range(8)), "nccl"),
            (ArchVersion(12, 5), None, tuple(range(8)), "nccl"),
            (ArchVersion(9, 5), True, tuple(range(8)), "nccl"),
            (ArchVersion(9, 5), False, (0, 1, 2, 3), "nccl"),
            (ArchVersion(9, 5), None, (0, 1, 2, 3), "iris"),
            # Iris builds no kernels for gfx1201, whatever the heap maps.
            (ArchVersion(12, 0), True, (0, 1, 2, 3), "nccl"),
            (ArchVersion(12, 0), None, (0, 1, 2, 3), "nccl"),
        ],
        ids=[
            "gfx1250-mapped-world",
            "gfx1250-unmapped-world",
            "gfx1250-undecided",
            "gfx950-across-nodes",
            "unmapped-world-node-local",
            "undecided-node-local",
            "gfx1201-mapped-world",
            "gfx1201-undecided",
        ],
    )
    def test_all_reduce_uses_iris_only_where_the_heap_maps_the_group(
        self, backend, monkeypatch, arch, maps_world, group, expected
    ):
        import tokenspeed.runtime.distributed.comm_backend.auto as auto

        monkeypatch.setattr(
            auto,
            "current_platform",
            lambda: SimpleNamespace(
                is_amd=True, is_cdna5=arch == ArchVersion(12, 5), arch_version=arch
            ),
        )
        # The verdict needs a process group spanning real hosts.
        monkeypatch.setattr(backend, "_iris_maps_world", lambda: maps_world)
        backend._iris.can_reduce_outputs.return_value = False
        backend._iris.can_run.return_value = True
        backend._iris.all_reduce.return_value = "iris"
        backend._nccl.all_reduce.return_value = "nccl"

        assert backend.can_prepare_all_reduce_buffers(group, torch.bfloat16) is (
            expected == "iris"
        )
        assert backend.all_reduce(torch.empty(1), group) == expected

    def test_routing_off_amd_leaves_the_iris_module_unloaded(
        self, backend, monkeypatch
    ):
        import sys

        import tokenspeed_kernel.ops.communication.iris as kernel_iris

        import tokenspeed.runtime.distributed.comm_backend.auto as auto

        monkeypatch.setattr(
            auto,
            "current_platform",
            lambda: SimpleNamespace(is_amd=False, is_cdna5=False),
        )
        monkeypatch.delitem(sys.modules, kernel_iris.__name__)
        backend._iris.can_reduce_outputs.return_value = False
        backend._iris.can_run.return_value = True
        backend._iris.all_reduce.return_value = "iris"
        backend._nccl.all_reduce.return_value = "nccl"

        # Node-local groups keep their path; groups spanning nodes stay on NCCL.
        assert backend.all_reduce(torch.empty(1), (0, 1, 2, 3)) == "iris"
        assert backend.all_reduce(torch.empty(1), tuple(range(8))) == "nccl"
        assert kernel_iris.__name__ not in sys.modules


def test_fabric_map_gathers_world_once_and_serves_groups_locally(monkeypatch):
    import tokenspeed_kernel.ops.communication.fabric as fabric

    original_tensor = torch.tensor
    original_empty_like = torch.empty_like
    monkeypatch.setattr(fabric, "_fabric_map", None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(fabric, "fabric_allocation_supported", lambda device: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    calls = []

    def fake_all_gather(outputs, local, group):
        calls.append(group)
        for output, value in zip(outputs, (True, False, True, True), strict=True):
            output.fill_(value)

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    monkeypatch.setattr(torch, "tensor", lambda value, **kwargs: original_tensor(value))
    monkeypatch.setattr(torch, "empty_like", lambda value: original_empty_like(value))

    assert fabric.gather_fabric_map() == [True, False, True, True]
    assert fabric.group_has_fabric((0, 2, 3))
    assert not fabric.group_has_fabric((0, 1))
    assert calls == [torch.distributed.group.WORLD]


@pytest.mark.parametrize("capturing", [True, False])
def test_a_missing_fabric_map_is_a_wiring_error_capturing_or_not(
    monkeypatch, capturing
):
    """The raise does not depend on capture, and that is the point.

    Outside a capture a missing map used to be gathered lazily, over WORLD.
    This question is asked at dispatch, where the ranks present are the
    group's, so that gather would block on world ranks that never arrive.
    """
    import tokenspeed_kernel.ops.communication.fabric as fabric

    monkeypatch.setattr(fabric, "_fabric_map", None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather",
        lambda *args, **kw: pytest.fail("a missing map must not start a collective"),
    )
    # Without this the lazy path would die in get_world_size first and the
    # stub above would never be reached -- a guard that cannot fire.
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *a, **k: 8)

    with pytest.raises(RuntimeError, match="never gathered"):
        fabric.group_has_fabric((0, 1))


@pytest.mark.parametrize("amd", [True, False], ids=["amd", "not-amd"])
def test_distributed_initializer_gathers_fabric_after_groups(monkeypatch, amd):
    import sys

    import tokenspeed_kernel.ops.communication.fabric as fabric
    import tokenspeed_kernel.ops.communication.iris as kernel_iris
    import tokenspeed_kernel.platform as kernel_platform

    import tokenspeed.runtime.execution.distributed_initializer as initializer

    events = []
    mapping = Mapping(rank=0, world_size=1)
    config = SimpleNamespace(
        device="cuda",
        gpu_id=0,
        dist_init_addr=None,
        nccl_port=1234,
        emulate_rank_zero=False,
        distributed_timeout_seconds=10,
        mapping=mapping,
        hidden_size=0,
        world_size=1,
    )
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda device: SimpleNamespace(set_device=lambda gpu: None),
    )
    monkeypatch.setattr(
        initializer, "get_available_gpu_memory", lambda *args, **kwargs: 1.0
    )
    monkeypatch.setattr(
        initializer.pg_manager,
        "init_distributed",
        lambda *args, **kwargs: events.append("distributed"),
    )
    monkeypatch.setattr(
        initializer.pg_manager,
        "init_process_group",
        lambda group: events.append("group"),
    )
    monkeypatch.setattr(
        initializer.pg_manager, "get_process_group", lambda backend, group: "pg"
    )
    monkeypatch.setattr(fabric, "gather_fabric_map", lambda: events.append("fabric"))
    monkeypatch.setattr(
        kernel_platform, "current_platform", lambda: SimpleNamespace(is_amd=amd)
    )
    monkeypatch.setattr(
        kernel_iris, "discover_iris_world", lambda: events.append("iris")
    )
    if not amd:
        # NPU builds cannot import the Iris module, so it must stay unloaded.
        monkeypatch.delitem(sys.modules, kernel_iris.__name__)

    initializer.DistributedInitializer.initialize(config)

    assert events[0] == "distributed"
    if amd:
        # Iris decides whether its heap maps the world once every group exists.
        assert events[-2:] == ["fabric", "iris"]
        assert events.count("fabric") == events.count("iris") == 1
    else:
        assert events[-1] == "fabric" and "iris" not in events
        assert kernel_iris.__name__ not in sys.modules


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def worker_fn(rank, world_size, rendezvous, test_fn, error_dict):
    try:
        _worker_main(rank, world_size, rendezvous, test_fn)
    except Exception:
        import traceback

        error_dict[rank] = traceback.format_exc()


def _worker_main(rank, world_size, rendezvous, test_fn):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    dist.init_process_group(
        backend="nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
    )

    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )

    group = tuple(range(world_size))
    pg_manager.init_process_group(group)
    ref_group = pg_manager.get_process_group("nccl", group)

    _setup_runtime_globals(rank, world_size)

    test_fn(
        rank=rank,
        world_size=world_size,
        device=device,
        group=group,
        ref_group=ref_group,
    )

    dist.destroy_process_group()


def _setup_runtime_globals(rank, world_size):
    """Match the runtime's setup of global_server_args_dict.

    AutoBackend's 2-D last-dim all_gather and all token-aware ops route through
    TritonRSAGBackend, which sizes its persistent buffers from these globals.
    """
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.utils.env import global_server_args_dict

    mapping = Mapping(rank=rank, world_size=world_size, attn_tp_size=world_size)
    global_server_args_dict["mapping"] = mapping
    global_server_args_dict["chunked_prefill_size"] = 8192
    global_server_args_dict["max_prefill_tokens"] = 8192
    global_server_args_dict["max_model_len"] = 4096
    global_server_args_dict["force_deterministic_rsag"] = True


def _run(world_size, test_fn):
    if world_size > torch.cuda.device_count():
        pytest.skip(f"Need {world_size} GPUs, have {torch.cuda.device_count()}")

    rendezvous = file_rendezvous()
    error_dict = mp.Manager().dict()

    mp.spawn(
        worker_fn,
        args=(world_size, rendezvous, test_fn, error_dict),
        nprocs=world_size,
        join=True,
    )

    if error_dict:
        raise RuntimeError("\n".join(f"Rank {r}: {e}" for r, e in error_dict.items()))


# ---------------------------------------------------------------------------
# Test functions (run inside each worker)
# ---------------------------------------------------------------------------

TEST_SIZES = [512, 4096, 32768]
DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def _test_all_reduce(rank, world_size, device, group, ref_group):
    from tokenspeed.runtime.distributed.comm_ops import all_reduce

    for sz in TEST_SIZES:
        for dtype in DTYPES:
            inp = torch.randint(1, 16, (sz,), dtype=dtype, device=device)
            expected = inp.clone()
            dist.all_reduce(expected, group=ref_group)
            result = all_reduce(inp.clone(), group)
            torch.testing.assert_close(result, expected)

    # 2D
    for dtype in DTYPES:
        inp = torch.randint(1, 16, (8, 512), dtype=dtype, device=device)
        expected = inp.clone()
        dist.all_reduce(expected, group=ref_group)
        result = all_reduce(inp.clone(), group)
        torch.testing.assert_close(result, expected)

    inputs = tuple(
        torch.randint(1, 16, (size,), dtype=torch.float32, device=device)
        for size in (8, 12, 16)
    )
    expected = tuple(tensor.clone() for tensor in inputs)
    for tensor in expected:
        dist.all_reduce(tensor, group=ref_group)
    results = all_reduce(tuple(tensor.clone() for tensor in inputs), group)
    for result, reference in zip(results, expected):
        torch.testing.assert_close(result, reference)

    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4 or importlib.util.find_spec("iris") is None:
        return
    from tokenspeed.runtime.distributed.comm_backend import get_global_backend
    from tokenspeed.runtime.distributed.comm_ops import (
        acquire_all_reduce_outputs,
        prepare_all_reduce_buffers,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    previous_force = global_server_args_dict["force_deterministic_rsag"]
    global_server_args_dict["force_deterministic_rsag"] = False
    try:
        backend = get_global_backend().iris
        capacities = dict(
            staged_max_numel=512 * 1024,
            producer_direct_max_numel=1024 * 1024,
            dtype=torch.bfloat16,
            backend=None,
        )
        assert prepare_all_reduce_buffers(group, **capacities)
        staged = torch.full((128,), rank + 1, dtype=torch.bfloat16, device=device)
        torch.testing.assert_close(
            all_reduce(staged, group),
            torch.full_like(staged, world_size * (world_size + 1) // 2),
            atol=0,
            rtol=0,
        )
        states = []
        for dtype in (torch.bfloat16, torch.float32):
            shapes = (
                ((384 * 1024,), (384 * 1024,))
                if dtype == torch.bfloat16
                else ((128,), (256,))
            )
            like = torch.empty(0, dtype=dtype, device=device)
            outputs = acquire_all_reduce_outputs(shapes, like, group)
            state = backend.state(group, dtype)
            states.append(state)
            assert state.owns_outputs(outputs)
            pointer = state.producer.data.data_ptr()
            for index, output in enumerate(outputs, start=1):
                output.fill_(index * (rank + 1))
            results = all_reduce(outputs, group)
            for index, result in enumerate(results, start=1):
                torch.testing.assert_close(
                    result,
                    torch.full_like(result, index * world_size * (world_size + 1) // 2),
                    atol=0,
                    rtol=0,
                )
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                results = all_reduce(outputs, group)
            if dtype == torch.bfloat16:
                assert prepare_all_reduce_buffers(
                    group,
                    staged_max_numel=128,
                    producer_direct_max_numel=256,
                    dtype=dtype,
                    backend=None,
                )
            for scale in (2, 3):
                for index, output in enumerate(outputs, start=1):
                    output.fill_(scale * index * (rank + 1))
                graph.replay()
                for index, result in enumerate(results, start=1):
                    torch.testing.assert_close(
                        result,
                        torch.full_like(
                            result, scale * index * world_size * (world_size + 1) // 2
                        ),
                        atol=0,
                        rtol=0,
                    )
            assert backend.state(group, dtype) is state
            assert state.producer.data.data_ptr() == pointer
        assert states[0].producer.data.data_ptr() != states[1].producer.data.data_ptr()
    finally:
        global_server_args_dict["force_deterministic_rsag"] = previous_force


def _test_all_gather(rank, world_size, device, group, ref_group):
    from tokenspeed.runtime.distributed.comm_ops import all_gather

    for sz in TEST_SIZES:
        for dtype in DTYPES:
            inp = torch.randint(1, 16, (sz,), dtype=dtype, device=device)
            output_list = [torch.empty_like(inp) for _ in range(world_size)]
            dist.all_gather(output_list, inp, group=ref_group)
            expected = torch.cat(output_list, dim=0)
            result = all_gather(inp, group, dim=0)
            torch.testing.assert_close(result, expected)

    # last dim
    for dtype in DTYPES:
        inp = torch.randint(1, 16, (4, 128), dtype=dtype, device=device)
        output_list = [torch.empty_like(inp) for _ in range(world_size)]
        dist.all_gather(output_list, inp, group=ref_group)
        expected = torch.cat(output_list, dim=-1)
        result = all_gather(inp, group, dim=-1)
        torch.testing.assert_close(result, expected)

    # middle dim
    inp = torch.randint(1, 16, (2, 3, 8), dtype=torch.bfloat16, device=device)
    output_list = [torch.empty_like(inp) for _ in range(world_size)]
    dist.all_gather(output_list, inp, group=ref_group)
    result = all_gather(inp, group, dim=1)
    torch.testing.assert_close(result, torch.cat(output_list, dim=1))


def _test_all_gather_single(rank, world_size, device, group, ref_group):
    from tokenspeed.runtime.distributed.comm_ops import all_gather_single

    for sz in TEST_SIZES:
        for dtype in DTYPES:
            inp = torch.randint(1, 16, (sz,), dtype=dtype, device=device)
            output = torch.empty(sz * world_size, dtype=dtype, device=device)
            expected = torch.empty_like(output)
            dist.all_gather_single(expected, inp, group=ref_group)
            all_gather_single(output, inp, group)
            torch.testing.assert_close(output, expected)

    # 2D
    inp = torch.randint(1, 16, (4, 128), dtype=torch.float32, device=device)
    output = torch.empty(4 * world_size, 128, dtype=torch.float32, device=device)
    expected = torch.empty_like(output)
    dist.all_gather_single(expected, inp, group=ref_group)
    all_gather_single(output, inp, group)
    torch.testing.assert_close(output, expected)


def _test_all_to_all_single(rank, world_size, device, group, ref_group, backend):
    if backend == "cuda_lamport":
        _check_lamport_all_to_all(rank, world_size, device, ref_group)
        return
    assert backend == "runtime"
    for sz in TEST_SIZES:
        for dtype in DTYPES:
            total = sz * world_size
            inp = torch.randint(1, 16, (total,), dtype=dtype, device=device)
            expected = torch.empty_like(inp)
            dist.all_to_all_single(expected, inp, group=ref_group)
            output = torch.empty_like(inp)
            all_to_all_single(output, inp, group)
            torch.testing.assert_close(output, expected)

    for dtype in DTYPES:
        rows_per_rank = 4
        total_rows = rows_per_rank * world_size
        inp = torch.randint(1, 16, (total_rows, 128), dtype=dtype, device=device)
        expected = torch.empty_like(inp)
        dist.all_to_all_single(expected, inp, group=ref_group)
        output = torch.empty_like(inp)
        all_to_all_single(output, inp, group)
        torch.testing.assert_close(output, expected)


def _check_lamport_all_to_all(rank, world_size, device, ref_group):
    # This is a direct kernel check, not a runtime backend registration. The
    # kernel exchanges channel shards; NCCL expects destination-major input.
    from tokenspeed_kernel.ops.communication.cuda_lamport import (
        CudaLamportA2AState,
        cuda_lamport_a2a,
    )

    assert world_size in (2, 4, 8)
    torch.manual_seed(1103 + rank)
    blocks = min(128, torch.cuda.get_device_properties(device).multi_processor_count)

    def reference(x, inverse):
        if inverse:
            rows, width = x.shape[0] // world_size, x.shape[1]
            packed = x.view(world_size, rows, width).contiguous()
            received = torch.empty_like(packed)
            dist.all_to_all_single(received, packed, group=ref_group)
            return received.transpose(0, 1).contiguous().view(rows, world_size * width)
        rows, channels = x.shape
        packed = (
            x.view(rows, world_size, channels // world_size)
            .transpose(0, 1)
            .contiguous()
        )
        received = torch.empty_like(packed)
        dist.all_to_all_single(received, packed, group=ref_group)
        return received.view(world_size * rows, channels // world_size)

    def check_bits(output, expected):
        torch.testing.assert_close(
            output.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
        )

    # Zero threshold disables chunk exchange. Reuse one state while crossing
    # packet/paired-packet/chunk boundaries, including exactly 4 and 8 MiB.
    cases = [
        (channels, [1, 3, 32, 64, 128], 0)
        for channels in (2 * world_size, 10 * world_size, 12288, 16384)
    ] + [
        (2048, [1, 1023, 1024, 2048, 2049, 1], 0),
        (8 * world_size, [1, 3, 128, 512, 1, 512, 3], 4096),
        (12288, [1, 3, 128, 512, 1, 512, 3], 8 * 2**20),
        (2048, [1, 1023, 1024, 2048, 2049, 2048, 1], 8 * 2**20 + 1),
    ]
    for channels, row_counts, threshold in cases:
        state = CudaLamportA2AState(
            ref_group, max(row_counts), channels, device, blocks
        )
        if threshold:
            state.prepare_chunk_exchange(threshold)
        for inverse in (False, True, False):
            for rows in row_counts:
                shape = (
                    (world_size * rows, channels // world_size)
                    if inverse
                    else (rows, channels)
                )
                bits = torch.randint(
                    -32768, 32768, shape, dtype=torch.int16, device=device
                )
                bits.flatten()[:4] = torch.tensor(
                    [-32768, 0, 32704, -64], dtype=torch.int16, device=device
                )
                x = bits.view(torch.bfloat16)
                call = partial(cuda_lamport_a2a, state, x, inverse)
                check_bits(call(), reference(x, inverse))
                sources = [
                    torch.randint(
                        -32768, 32768, shape, dtype=torch.int16, device=device
                    ).view(torch.bfloat16)
                    for _ in range(9)
                ]
                if rank == 0:
                    for source in sources:
                        source.zero_()  # Empty logical owner still participates.
                references = [reference(source, inverse) for source in sources]
                snapshots = [torch.empty_like(references[0]) for _ in sources]
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for source, snapshot in zip(sources, snapshots):
                        x.copy_(source)
                        if rank == 1:
                            torch.cuda._sleep(10000)  # Deliberate peer skew.
                        snapshot.copy_(call())
                for _ in range(3):
                    graph.replay()
                torch.cuda.synchronize(device)
                for snapshot, expected in zip(snapshots, references):
                    check_bits(snapshot, expected)
                del graph, snapshots, sources, references

        torch.cuda.synchronize(device)
        dist.barrier(group=ref_group)
        del call, state

    # The first three large calls populate each ring, including the tails
    # that a single-row exchange never touches. Reuse the state for two resets.
    for grid in (1, torch.cuda.get_device_properties(device).multi_processor_count):
        state = CudaLamportA2AState(ref_group, 32, 128, device, grid)
        x = torch.empty((32, 128), dtype=torch.bfloat16, device=device)
        for generation in (1, 2):
            for _ in range(3):
                x.view(torch.int16).random_(-32768, 32768)
                x.view(torch.int16)[:, :2] = torch.tensor(
                    [-32768, 32705], device=device
                )
                check_bits(cuda_lamport_a2a(state, x, False), reference(x, False))
            state.control[0] = -2
            for _ in range(2):
                check_bits(
                    cuda_lamport_a2a(state, x[:1], False), reference(x[:1], False)
                )
            assert state.control.tolist() == [1, 0, 0, generation]
            assert state.scratch[: 3 * state.words].count_nonzero().item() == 0
            x.view(torch.int16).random_(-32768, 32768)
            expected = reference(x, False)
            if rank == 1:
                torch.cuda._sleep(50000)
            check_bits(cuda_lamport_a2a(state, x, False), expected)
        torch.cuda.synchronize()
        dist.barrier(group=ref_group)
        del state

    # Capture a single call so each replay checks one side of the boundary.
    for rows, chunk in ((1, False), (1024, False), (1024, True)):
        state = CudaLamportA2AState(ref_group, rows, 2048, device, blocks)
        if chunk:
            state.prepare_chunk_exchange(1)
        x = torch.zeros(rows, 2048, dtype=torch.bfloat16, device=device)
        cuda_lamport_a2a(state, x, False)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = cuda_lamport_a2a(state, x, False)
        state.control[0] = -2
        if chunk:
            state.chunk_control[0] = 2**32 - 2
        for _ in range(5):
            x.view(torch.int16).random_(-32768, 32768)
            expected = reference(x, False)
            graph.replay()
            check_bits(actual, expected)
        if chunk:
            assert state.chunk_control.tolist() == [2**32 + 3, 0]
            flags = state.chunk_flags.view(3, world_size, blocks)
            assert (flags[(2**32 + 2) % 3] == 2**32 + 2).all().item()
        else:
            assert state.control.tolist() == [4, 0, 0, 1]
        bits = 64 if chunk else 32
        control = state.chunk_control if chunk else state.control
        sign_bit = 1 << (bits - 1)
        control[0] = sign_bit - 2
        for _ in range(4):
            x.view(torch.int16).random_(-32768, 32768)
            expected = reference(x, False)
            graph.replay()
            check_bits(actual, expected)
        assert control[0].item() & ((1 << bits) - 1) == sign_bit + 2
        if chunk:
            assert (flags[(sign_bit + 1) % 3] == 1 - sign_bit).all().item()
        graph.reset()
        torch.cuda.synchronize()
        dist.barrier(group=ref_group)
        del state


def _test_reduce_scatter(rank, world_size, device, group, ref_group):
    from tokenspeed.runtime.distributed.comm_ops import reduce_scatter

    for sz in TEST_SIZES:
        for dtype in DTYPES:
            total_sz = sz * world_size
            inp = torch.randint(1, 16, (total_sz,), dtype=dtype, device=device)
            expected = torch.empty(sz, dtype=dtype, device=device)
            dist.reduce_scatter_single(expected, inp, group=ref_group)
            result = reduce_scatter(inp.clone(), group)
            torch.testing.assert_close(result, expected)

    # 2D
    for dtype in DTYPES:
        total_rows = 16 * world_size
        inp = torch.randint(1, 16, (total_rows, 128), dtype=dtype, device=device)
        expected = torch.empty(16, 128, dtype=dtype, device=device)
        dist.reduce_scatter_single(expected, inp, group=ref_group)
        result = reduce_scatter(inp.clone(), group)
        torch.testing.assert_close(result, expected)


def _test_token_ops(rank, world_size, device, group, ref_group):
    from tokenspeed.runtime.distributed.comm_ops import (
        token_all_gather,
        token_reduce_scatter,
    )

    hidden_size = 256

    # Even all_gather
    tokens_per_rank = 64
    scattered = [tokens_per_rank] * world_size
    inp = torch.randn(tokens_per_rank, hidden_size, dtype=torch.bfloat16, device=device)
    expected = torch.empty(
        tokens_per_rank * world_size, hidden_size, dtype=inp.dtype, device=device
    )
    dist.all_gather_into_tensor(expected, inp, group=ref_group)
    result = token_all_gather(inp, group, scattered_num_tokens=scattered)
    assert torch.equal(result.view(torch.int16), expected.view(torch.int16))
    # The gathered rows own their storage after the caller reuses its input.
    inp.zero_()
    assert torch.equal(result.view(torch.int16), expected.view(torch.int16))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = token_all_gather(inp, group, scattered_num_tokens=scattered)
    inp.fill_(rank + 1)
    dist.all_gather_into_tensor(expected, inp, group=ref_group)
    graph.replay()
    assert torch.equal(replayed.view(torch.int16), expected.view(torch.int16))

    # Even reduce_scatter
    total_tokens = tokens_per_rank * world_size
    inp = torch.randn(total_tokens, hidden_size, dtype=torch.bfloat16, device=device)
    result = token_reduce_scatter(inp, group, scattered_num_tokens=scattered)
    assert result.shape[0] == tokens_per_rank

    # Roundtrip: all_gather(reduce_scatter(x) / world_size) == x
    tokens_per_rank = 32
    total_tokens = tokens_per_rank * world_size
    scattered = [tokens_per_rank] * world_size
    torch.manual_seed(42)
    full = torch.randn(total_tokens, hidden_size, dtype=torch.bfloat16, device=device)
    scattered_out = token_reduce_scatter(full, group, scattered_num_tokens=scattered)
    scattered_out = scattered_out / world_size
    gathered = token_all_gather(scattered_out, group, scattered_num_tokens=scattered)
    torch.testing.assert_close(gathered, full, atol=0.02, rtol=0.02)

    # Uneven distribution
    scattered = [1] * world_size
    scattered[0] = 100
    total_tokens = sum(scattered)
    my_tokens = scattered[rank]
    full = torch.randn(total_tokens, hidden_size, dtype=torch.bfloat16, device=device)
    scattered_out = token_reduce_scatter(full, group, scattered_num_tokens=scattered)
    assert scattered_out.shape[0] == my_tokens
    gathered = token_all_gather(scattered_out, group, scattered_num_tokens=scattered)
    assert gathered.shape[0] == total_tokens


def _test_decode_rsag(rank, world_size, device, group, ref_group, *, one_shot=False):
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_ops import (
        acquire_token_reduce_scatter_input,
        prepare_token_rsag,
        token_add3_all_gather,
        token_all_gather_rows,
        token_reduce_scatter,
    )
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    backend = AutoBackend()
    saver = TorchMemorySaverAdapter.create(enable=True, device=str(device))
    register_workspace_region(partial(saver.named_region, "workspace"))
    counts = [4, 3]
    start, rows = sum(counts[:rank]), counts[rank]
    with saver.named_region("runtime_states"):
        prefix = torch.ones(sum(counts), 256, device=device, dtype=torch.bfloat16)
        projected = torch.ones_like(prefix[:rows])
    assert acquire_token_reduce_scatter_input(prefix, group, backend) is None
    global_server_args_dict.update(
        force_deterministic_rsag=False, max_num_seqs=2, chunked_prefill_size=8
    )
    if one_shot:
        # The decode tail's uneven slices pad into the one-shot states' rows.
        assert prepare_token_rsag(group, 256, max(counts), backend)
        assert not prepare_token_rsag(group, 256, max(counts) + 1, backend)
        with saver.named_region("runtime_states"):
            even = torch.ones(2 * world_size, 256, device=device, dtype=torch.bfloat16)
        borrowed = acquire_token_reduce_scatter_input(even, group, backend)
        borrowed.fill_(rank + 1)
        owned = token_reduce_scatter(borrowed, group, [2] * world_size, backend)
        assert (owned == world_size * (world_size + 1) // 2).all()
        # Uneven counts that still divide evenly re-lay the borrowed rows out.
        uneven = [1] + [2 * world_size - 1] + [0] * (world_size - 2)
        borrowed = acquire_token_reduce_scatter_input(even, group, backend)
        borrowed.copy_(torch.arange(2 * world_size, device=device)[:, None] + rank)
        reduced = token_reduce_scatter(borrowed, group, uneven, backend)
        first = sum(uneven[:rank])
        rows_sum = torch.arange(first, first + uneven[rank], device=device)
        expected = world_size * rows_sum + world_size * (world_size - 1) // 2
        assert torch.equal(
            reduced.float(), expected[:, None].float().expand_as(reduced)
        )
        # Plain gathers stay byte-preserving: -0.0 arrives as -0.0.
        with saver.named_region("runtime_states"):
            negative = torch.full((2, 256), -0.0, device=device, dtype=torch.bfloat16)
        gathered = token_all_gather_rows(negative, group, [2] * world_size, backend)
        assert (gathered.view(torch.int16) == -32768).all()
        # Eager decode's fused add3 output takes the one-shot gather, which sends +0.0.
        activations = token_add3_all_gather(
            negative, group, [2] * world_size, None, backend
        )
        assert (activations.view(torch.int16) == 0).all()
        del owned, reduced, gathered, activations, rows_sum, expected
    # Hidden-dimension gather and token RS can first select RSAG while serving.
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        gathered = backend.all_gather(prefix, group, dim=-1)
        token_reduce_scatter(prefix, group, counts, backend)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert torch.equal(gathered, torch.cat([prefix] * world_size, dim=1))
    # An ordinary RS stages its input in the same buffer the projection borrows.
    rs_input = acquire_token_reduce_scatter_input(prefix, group, backend)
    if not one_shot:
        assert torch.equal(rs_input, prefix)
    larger = prefix[:1].expand(9, -1)
    assert acquire_token_reduce_scatter_input(larger, group, backend) is None

    def run():
        residual = prefix
        for _ in range(4):
            rs_input = acquire_token_reduce_scatter_input(residual, group, backend)
            rs_input.fill_(rank + 1)
            shared = token_reduce_scatter(rs_input, group, counts, backend)
            residual = token_add3_all_gather(
                residual.narrow(0, start, rows),
                group,
                counts,
                (projected, shared),
                backend,
            )
            residual.add_(1)  # The next AttnRes updates the gathered rows in place.
        return residual

    original = rs_input.data_ptr()
    for cycle in range(3):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = run()
        prefix.fill_(cycle)
        graph.replay()
        # Each layer adds 1 projected, 1 + 2 reduced, and 1 residual update.
        assert (result == cycle + 4 * 5).all()
        graph.reset()
        del graph, result
        dist.barrier(group=process_group_manager.get_process_group("gloo", group))
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        assert not any(
            segment["device"] == rank and tuple(segment["segment_pool_id"]) == (0, 0)
            for segment in torch.cuda.memory_snapshot()
        )
        saver.resume(tag="weights")
        rs_input = acquire_token_reduce_scatter_input(prefix, group, backend)
        assert rs_input.data_ptr() == original
        assert (prefix == cycle).all()
    register_workspace_region(None)


def _test_fused_ops(rank, world_size, device, group, ref_group):
    from tokenspeed.runtime.distributed.comm_ops import (
        FusionOp,
        FusionParams,
        fused_all_gather,
        fused_all_reduce,
        fused_reduce_scatter,
    )

    # fused_all_reduce with NONE
    inp = torch.randint(1, 16, (1024,), dtype=torch.float32, device=device)
    expected = inp.clone()
    dist.all_reduce(expected, group=ref_group)
    result = fused_all_reduce(inp.clone(), rank, group)
    torch.testing.assert_close(result, expected)
    result2 = fused_all_reduce(
        inp.clone(), rank, group, fusion_params=FusionParams(fusion_op=FusionOp.NONE)
    )
    torch.testing.assert_close(result2, expected)

    # fused_reduce_scatter with NONE
    total_sz = 512 * world_size
    inp = torch.randint(1, 16, (total_sz,), dtype=torch.float32, device=device)
    expected = torch.empty(512, dtype=torch.float32, device=device)
    dist.reduce_scatter_single(expected, inp, group=ref_group)
    result = fused_reduce_scatter(inp.clone(), rank, group)
    torch.testing.assert_close(result, expected)

    # fused_all_gather with NONE
    inp = torch.randint(1, 16, (256,), dtype=torch.float32, device=device)
    output_list = [torch.empty_like(inp) for _ in range(world_size)]
    dist.all_gather(output_list, inp, group=ref_group)
    expected = torch.cat(output_list, dim=0)
    result = fused_all_gather(inp, rank, group, dim=0)
    torch.testing.assert_close(result, expected)


def _test_backend_registry(rank, world_size, device, group, ref_group):
    from tokenspeed.runtime.distributed.comm_backend import get_global_backend

    backend = get_global_backend()
    assert backend is not None

    # Singleton
    b2 = get_global_backend()
    assert backend is b2

    # Auto-create resources on first use
    inp = torch.ones(4, device=device)
    result = backend.all_reduce(inp, group)
    assert result.shape == inp.shape


# ---------------------------------------------------------------------------
# FusionParams (no GPU needed)
# ---------------------------------------------------------------------------


class _RowGatherBackend:
    """A fake backend whose all-gather is the low-latency solution's shape:
    bf16 only, every rank's payload a whole number of 16-byte vectors."""

    def __init__(self, world: int):
        self.world = world
        self.payloads: list[torch.Tensor] = []

    def token_all_gather(self, tensor, group, scattered_num_tokens):
        assert tensor.dtype == torch.bfloat16
        assert tensor.numel() % 8 == 0, "payload is not 16-byte aligned"
        self.payloads.append(tensor)
        # Every rank holds the same bytes here; concatenate the counts' worth.
        return torch.cat([tensor] * self.world)[: sum(scattered_num_tokens)]


@pytest.mark.parametrize(
    "dtype,width", [(torch.int64, 1), (torch.float32, 3), (torch.bfloat16, 5)]
)
def test_token_all_gather_rows_pads_narrow_rows_to_the_wire_alignment(dtype, width):
    """A query shard gathers its token ids (one int64 per row) and fp32
    scales; the row count is the shard's, so odd counts must still land
    aligned, and the bytes come back as the caller's dtype, unpadded."""
    from tokenspeed.runtime.distributed.comm_ops import token_all_gather_rows

    local_rows = 5  # odd: 5 x 8 bytes is not a multiple of 16
    rows = (torch.arange(local_rows * width) * 3).reshape(local_rows, width).to(dtype)
    backend = _RowGatherBackend(world=2)
    gathered = token_all_gather_rows(
        rows, (0, 1), [local_rows, local_rows], backend=backend
    )
    assert gathered.dtype == dtype and gathered.shape == (2 * local_rows, width)
    assert torch.equal(gathered[:local_rows], rows) and torch.equal(
        gathered[local_rows:], rows
    )
    assert len(backend.payloads) == 1


def test_token_all_gather_rows_leaves_aligned_bf16_rows_alone():
    from tokenspeed.runtime.distributed.comm_ops import token_all_gather_rows

    rows = torch.arange(3 * 8, dtype=torch.bfloat16).reshape(3, 8)  # 16-byte rows
    backend = _RowGatherBackend(world=1)
    gathered = token_all_gather_rows(rows, (0,), [3], backend=backend)
    assert torch.equal(gathered, rows)
    assert backend.payloads[0].data_ptr() == rows.data_ptr()


def test_all_to_all_transpose_return_untransposed_contracts(monkeypatch):
    """Pin both return contracts of ``all_to_all_transpose(..., return_untransposed=True)``:

    1. When ``backend.try_shard_exchange`` serves the collective (chosen from
       group-wide facts only), its 2-D tensor is returned directly without
       bypassing the collective.
    2. When ``try_shard_exchange`` returns ``None``, ``all_to_all_single`` runs
       and the returned ``[T_own, W, F_local]`` view aliases the receive buffer.
    """
    from tokenspeed.runtime.distributed import comm_ops

    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    group = (0, 1)
    x = torch.arange(24, dtype=torch.float32).view(6, 4)

    # Contract 1: backend.try_shard_exchange returns a 2-D sentinel tensor.
    sentinel_2d = torch.full((3, 8), 42.0, dtype=torch.float32)

    class _ExchangeBackend:
        def __init__(self):
            self.called_exchange = False

        def try_shard_exchange(self, tensor, grp, *, inverse):
            self.called_exchange = True
            assert grp == group and inverse is True
            return sentinel_2d

        def all_to_all_single(self, *args, **kwargs):
            raise AssertionError("all_to_all_single must not run when exchanged")

    ex_backend = _ExchangeBackend()
    out_ex = comm_ops.all_to_all_transpose(
        x,
        group,
        input_split_sizes=[3, 3],
        backend=ex_backend,
        return_untransposed=True,
    )
    assert ex_backend.called_exchange
    assert out_ex is sentinel_2d
    assert out_ex.ndim == 2

    # Contract 2: try_shard_exchange returns None -> zero-copy 3-D view over received.
    captured: dict[str, torch.Tensor] = {}

    class _A2ABackend:
        def try_shard_exchange(self, tensor, grp, *, inverse):
            return None

    def _fake_a2a(
        received, send, grp, *, backend, output_split_sizes, input_split_sizes
    ):
        assert grp == group
        assert output_split_sizes == [3, 3] and input_split_sizes == [3, 3]
        received.copy_(send)
        captured["received"] = received

    monkeypatch.setattr(comm_ops, "all_to_all_single", _fake_a2a)
    out_3d = comm_ops.all_to_all_transpose(
        x,
        group,
        input_split_sizes=[3, 3],
        backend=_A2ABackend(),
        return_untransposed=True,
    )
    assert out_3d.shape == (3, 2, 4)
    assert out_3d.data_ptr() == captured["received"].data_ptr()
    expected = captured["received"].view(2, 3, 4).transpose(0, 1)
    assert torch.equal(out_3d, expected)


class TestFusionParams:
    def test_default_params(self):
        from tokenspeed.runtime.distributed.comm_ops import FusionOp, FusionParams

        params = FusionParams()
        assert params.fusion_op == FusionOp.NONE
        assert params.residual is None
        assert params.norm_weight is None

    def test_residual_rmsnorm_params(self):
        from tokenspeed.runtime.distributed.comm_ops import FusionOp, FusionParams

        weight = torch.ones(128)
        residual = torch.zeros(4, 128)
        params = FusionParams(
            fusion_op=FusionOp.RESIDUAL_RMS_NORM,
            norm_weight=weight,
            residual=residual,
            eps=1e-5,
        )
        assert params.fusion_op == FusionOp.RESIDUAL_RMS_NORM
        assert params.norm_weight is weight

    def test_prepare_all_reduce_lane_uses_backend_capability(self):
        from tokenspeed.runtime.distributed.comm_ops import prepare_all_reduce_lane

        calls = []

        class Backend:
            def prepare_all_reduce_lane(self, group, hidden_dim):
                calls.append((group, hidden_dim))
                return True

        group = (0, 1)
        assert prepare_all_reduce_lane(group, 10752, backend=Backend())
        assert calls == [(group, 10752)]

    def test_prepare_all_reduce_fusion_hides_kernel_backend(self, monkeypatch):
        from tokenspeed.runtime.distributed import comm_ops

        process_group = type("ProcessGroup", (), {"rank": lambda self: 3})()
        calls = []
        monkeypatch.setattr(
            comm_ops,
            "_get_process_group",
            lambda group: process_group,
        )
        monkeypatch.setattr(
            comm_ops,
            "kernel_prepare_allreduce_fusion",
            lambda **kwargs: calls.append(kwargs) or True,
        )

        assert comm_ops.prepare_all_reduce_fusion((0, 1), 10752, 8)
        assert calls == [
            {
                "rank": 3,
                "group": process_group,
                "max_token_num": 8,
                "hidden_dim": 10752,
            }
        ]


# ---------------------------------------------------------------------------
# Multi-GPU test classes
# ---------------------------------------------------------------------------

WORLD_SIZES = [
    pytest.param(2, id="ws2"),
    pytest.param(4, id="ws4"),
]


class TestCommOps:
    @pytest.mark.parametrize("world_size", WORLD_SIZES)
    def test_all_reduce(self, world_size):
        _run(world_size, _test_all_reduce)

    @pytest.mark.parametrize("world_size", WORLD_SIZES)
    def test_all_gather(self, world_size):
        _run(world_size, _test_all_gather)

    @pytest.mark.parametrize("world_size", WORLD_SIZES)
    def test_all_gather_single(self, world_size):
        _run(world_size, _test_all_gather_single)

    @pytest.mark.parametrize(
        "world_size,backend",
        [
            pytest.param(2, "runtime", id="ws2-runtime"),
            pytest.param(4, "runtime", id="ws4-runtime"),
            pytest.param(2, "cuda_lamport", id="ws2-cuda-lamport"),
            pytest.param(8, "cuda_lamport", id="ws8-cuda-lamport"),
            pytest.param(4, "cuda_lamport", id="ws4-cuda-lamport"),
        ],
    )
    def test_all_to_all_single(self, world_size, backend):
        if backend == "cuda_lamport":
            if torch.version.hip is not None or torch.cuda.device_count() < world_size:
                pytest.skip("Custom A2A requires enough NVIDIA GPUs")
            if importlib.util.find_spec("flashinfer") is None:
                pytest.skip(
                    "Custom A2A requires the optional FlashInfer JIT dependency"
                )
            if not all(
                torch.cuda.can_device_access_peer(src, dst)
                for src in range(world_size)
                for dst in range(world_size)
                if src != dst
            ):
                pytest.skip("Custom A2A requires full peer access")
        _run(world_size, partial(_test_all_to_all_single, backend=backend))

    @pytest.mark.parametrize("world_size", WORLD_SIZES)
    def test_reduce_scatter(self, world_size):
        _run(world_size, _test_reduce_scatter)

    @pytest.mark.parametrize("world_size", WORLD_SIZES)
    def test_token_ops(self, world_size):
        _run(world_size, _test_token_ops)

    def test_decode_rsag_replay_and_release(self):
        if torch.cuda.device_count() < 2 or torch.version.hip is not None:
            pytest.skip("requires NVIDIA multicast and CUDA memory saver")
        memory_saver = pytest.importorskip("torch_memory_saver")
        with memory_saver.configure_subprocess():
            _run(2, _test_decode_rsag)

    def test_decode_one_shot_rsag_replay_and_release(self):
        if torch.cuda.device_count() < 2 or torch.version.hip is not None:
            pytest.skip("requires NVIDIA peer access and CUDA memory saver")
        memory_saver = pytest.importorskip("torch_memory_saver")
        with memory_saver.configure_subprocess():
            _run(2, partial(_test_decode_rsag, one_shot=True))

    @pytest.mark.parametrize("world_size", WORLD_SIZES)
    def test_fused_ops(self, world_size):
        _run(world_size, _test_fused_ops)

    @pytest.mark.parametrize("world_size", WORLD_SIZES)
    def test_backend_registry(self, world_size):
        _run(world_size, _test_backend_registry)

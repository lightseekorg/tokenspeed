"""Ascend NPU devices: device selection, torch.npu in place of torch.cuda, and ranks that load on their own."""

# pylint: disable=protected-access

import contextlib
import importlib.util
import os
import tempfile
from unittest import mock

import pytest
from safetensors.torch import save_file
import torch
import torch.distributed as dist

from futuretensor import Backend
from futuretensor import safe_open
from futuretensor._runtime import budget_plan as resources
from futuretensor._runtime import devices
from futuretensor._runtime import loading as loader_module
from futuretensor._runtime import mooncake

from support import rank_of_group
from support import run_ranks

FREE_BYTES = 1 << 40


class FakeNpu:
    """What the loaders ask of ``torch.npu``, answered for a host with two idle devices."""

    def __init__(self, current):
        self.current = current
        self.entered = []
        self.memory_queries = []
        self.caches_emptied = 0
        self.stream = mock.Mock()

    def is_available(self):
        return True

    def current_device(self):
        return self.current

    @contextlib.contextmanager
    def device(self, device):
        if device.index >= 2:
            raise RuntimeError("Invalid device ID.\nCheck the device count.")
        self.entered.append(device)
        yield

    def mem_get_info(self, device):
        self.memory_queries.append(device)
        return FREE_BYTES, 2 * FREE_BYTES

    def current_stream(self, device):
        del device
        return self.stream

    def get_device_properties(self, device):
        del device
        return object()  # No PCI address.

    def empty_cache(self):
        self.caches_emptied += 1


@contextlib.contextmanager
def npu_host(current=0):
    """Make this process one of a host with Ascend NPUs and no CUDA; yields its ``torch.npu``.

    Stock PyTorch knows "npu" devices once its PrivateUse1 backend has that name, as under torch_npu. The name
    cannot be taken back and redirects device indices, so each check runs in a process of its own.
    """
    torch.utils.rename_privateuse1_backend("npu")
    npu = FakeNpu(current)
    no_cuda = mock.Mock(side_effect=AssertionError("torch.cuda was called for an NPU"))
    with contextlib.ExitStack() as patches:
        patches.enter_context(mock.patch.object(torch, "npu", npu, create=True))
        patches.enter_context(mock.patch.object(torch.cuda, "is_available", return_value=False))
        for call in ("device", "current_device", "current_stream", "mem_get_info", "get_device_properties",
                     "empty_cache"):
            patches.enter_context(mock.patch.object(torch.cuda, call, no_cuda))
        yield npu


def counted(collective):
    return mock.patch.object(dist, collective, wraps=getattr(dist, collective))


def test_npu_device_is_selected_and_checked():
    run_ranks(select_devices, ranks=1)


def select_devices():
    with npu_host(current=1) as npu:
        assert devices.device_module("npu:0") is npu
        assert devices.device_module(torch.device("cuda:0")) is torch.cuda
        # An index is a device of the accelerator, which torch_npu makes the NPU.
        for device in ("npu:0", torch.device("npu", 0), 0):
            assert devices.usable_device(devices.supported_device(device)) == torch.device("npu:0")
        assert devices.usable_device(devices.supported_device("npu")) == torch.device("npu:1")
        assert npu.entered == [torch.device("npu:0")] * 3 + [torch.device("npu:1")]
        with pytest.raises(ValueError, match=r"^Invalid device='npu:2': Invalid device ID\.$"):
            devices.usable_device(torch.device("npu:2"))
        with pytest.raises(ValueError, match="^Unsupported device='cpu', use a CUDA or an Ascend NPU device$"):
            devices.supported_device("cpu")
        assert devices.shares_reads(torch.device("cuda:0")) and not devices.shares_reads(torch.device("npu:0"))
    if importlib.util.find_spec("torch_npu") is None:
        with pytest.raises(ValueError, match="^Unsupported device='npu:0', torch.npu is not available"):
            devices.device_module("npu:0")


def test_npu_reports_the_memory_and_properties_of_its_device():
    run_ranks(inspect_npu, ranks=1)


def inspect_npu():
    with npu_host() as npu:
        device = torch.device("npu:1")
        assert resources.inspect_rank(device, memory_fraction=0.5).gpu_available == FREE_BYTES
        budget = resources.settle_resources(None, device=device, memory_fraction=0.5)
        assert (budget.allow_gpu, budget.local_ranks) == (FREE_BYTES // 2, 1)
        assert npu.memory_queries == [device, device]
        assert mooncake._gpu_numa_node(device) == -1


def test_ranks_of_a_group_load_alone_on_npus():
    run_ranks(load_as_a_rank_of_two)


def load_as_a_rank_of_two():
    """Each rank selects its own tensor and rows, and loads them without a word to the other."""
    with rank_of_group("gloo") as (rank, _), tempfile.TemporaryDirectory() as directory, npu_host() as npu:
        world = dist.group.WORLD
        tensors = {
            "first": torch.arange(4, dtype=torch.uint8),
            "second": torch.arange(8, dtype=torch.uint8),
            "table": torch.zeros((5, 3), dtype=torch.int16)
        }
        path = os.path.join(directory, "model.safetensors")
        save_file(tensors, path)
        name = ("first", "second")[rank]
        native = mock.create_autospec(loader_module._C.Loader)
        no_transport = mock.Mock(side_effect=AssertionError("an NPU rank opened a control channel"))
        with contextlib.ExitStack() as patches:
            patches.enter_context(mock.patch.object(loader_module._C, "Loader", native))
            patches.enter_context(mock.patch.object(loader_module, "ControlChannel", no_transport))
            kept = patches.enter_context(mock.patch.object(loader_module, "_kept_transfer_windows", {}))
            reduces = patches.enter_context(counted("all_reduce"))
            gathers = patches.enter_context(counted("all_gather_into_tensor"))
            with pytest.raises(ValueError, match="^Invalid device='npu:2': Invalid device ID"):
                safe_open(path, "npu:2", world)
            loader = safe_open(path,
                               f"npu:{rank}",
                               world,
                               tensor_filter=[name],
                               row_ranges={"table": (rank, rank + 2)},
                               backend=Backend.MMAP,
                               load_now=False,
                               keep_transfer_window=True)
            size = tensors[name].nbytes
            native.return_value.next.return_value = (0, tensors[name], [(loader.keys().index(name), 0, 0, size, (size,),
                                                                         (1,))])
            with loader:
                delivered = next(loader.parts())
        assert (reduces.call_count, gathers.call_count) == (0, 0)
        assert loader.selected_tensor_size == size + tensors["table"][rank:rank + 2].nbytes
        assert delivered[:2] == (name, 0) and torch.equal(delivered[2], tensors[name])
        assert npu.stream.synchronize.called

        # The native loader is that of a single rank: no communicator, no window to adopt or keep.
        assert native.call_args.args[1:5] == (rank, 0, 1, 0)
        assert native.call_args.kwargs["adopted_window"] is None and native.call_args.kwargs["keep_window"] is False
        native.return_value.start_transfers.assert_not_called()
        assert not kept


@pytest.mark.skipif(importlib.util.find_spec("tokenspeed") is None, reason="needs tokenspeed")
def test_tokenspeed_loads_on_npu_ranks_independently():
    run_ranks(load_from_tokenspeed, ranks=1, timeout=300)


def load_from_tokenspeed():
    # pylint: disable=import-outside-toplevel
    import futuretensor
    from tokenspeed.runtime.configs.load_config import LoadFormat
    from tokenspeed.runtime.model_loader import loader as tokenspeed_loader

    opened = []

    class Stream:
        """One tensor, as safe_open would deliver it."""

        def __enter__(self):
            return self

        def __exit__(self, *_exception):
            return None

        def tensors(self):
            yield "weight", torch.zeros(4)

    def open_stream(files, **arguments):
        opened.append(arguments | {"files": files})
        return Stream()

    with tempfile.TemporaryDirectory() as directory, npu_host(current=1) as npu:
        validate = tokenspeed_loader.validate_futuretensor_environment
        with contextlib.ExitStack() as old_nccl:
            old_nccl.enter_context(mock.patch.object(torch.cuda, "is_available", return_value=True))
            old_nccl.enter_context(mock.patch.object(dist, "is_nccl_available", return_value=True))
            old_nccl.enter_context(mock.patch.object(torch.cuda.nccl, "version", return_value=(2, 28, 3)))
            # The NCCL of a CUDA build is not what an NPU rank loads with.
            validate(LoadFormat.FUTURETENSOR, device=torch.device("npu:0"), collective=True)
            with pytest.raises(ValueError, match="2.29 or newer"):
                validate(LoadFormat.FUTURETENSOR, device=torch.device("cuda"), collective=True)
        with pytest.raises(ValueError, match=r"requires CUDA \(or ROCm/HIP\) or Ascend NPU, got device 'cpu'"):
            validate(LoadFormat.FUTURETENSOR, device=torch.device("cpu"), collective=False)

        path = os.path.join(directory, "model.safetensors")
        save_file({"weight": torch.zeros(4)}, path)
        with mock.patch.object(futuretensor, "safe_open", open_stream):
            weights = dict(
                tokenspeed_loader.futuretensor_weights_iterator(directory, [path],
                                                                load_format=LoadFormat.FUTURETENSOR,
                                                                weight_name_filter=None,
                                                                process_group=object(),
                                                                local_world_size=2,
                                                                on_shapes=None,
                                                                row_shards={}))
        assert weights.keys() == {"weight"}
        # Without a group to share reads, the rank takes the device and staging limits of a local load.
        assert opened[0]["device"] == torch.device("npu:1") and opened[0]["process_group"] is None
        assert opened[0]["staging_buffer_size"] is not None and opened[0]["io_depth"] is not None
        assert npu.caches_emptied == 1

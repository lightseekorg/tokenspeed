"""Loader setup and cleanup when opening or closing fails."""

# pylint: disable=protected-access

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from futuretensor._runtime import loading as loader_module
from futuretensor._runtime.control_link import ControlChannel

from support import byte_tensors
from support import write_safetensors


def test_paths_come_in_any_form_and_are_loaded_in_sorted_order(machine, tmp_path):
    later, earlier = (write_safetensors(tmp_path / f"{letter}.safetensors", byte_tensors({f"of_{letter}": 4}), bytes(4))
                      for letter in "ba")
    paths = [later, earlier]
    assert machine.prepare(paths).keys() == ["of_a", "of_b"]
    assert paths == [later, earlier]
    assert machine.prepare((Path(later), earlier)).keys() == ["of_a", "of_b"]
    assert machine.prepare(Path(later)).keys() == ["of_b"]
    with pytest.raises(ValueError, match="paths must contain at least one path"):
        machine.prepare([])


@pytest.fixture(name="one_of_two")
def one_of_two_fixture(machine, weights, monkeypatch):
    """A prepared loader that opens as a rank of two, with the transport and the collective it reports in replaced."""
    native = mock.create_autospec(loader_module._C.Loader)
    monkeypatch.setattr(loader_module._C, "Loader", native)
    monkeypatch.setattr(torch.cuda, "current_stream", mock.Mock())
    loader = machine.prepare(weights)
    loader._world_size, loader._device = 2, torch.device("cpu")
    transport, all_reduce = mock.create_autospec(ControlChannel), mock.Mock()
    transport.return_value.communicator = 0
    monkeypatch.setattr(loader_module, "ControlChannel", transport)
    monkeypatch.setattr(loader_module.dist, "all_reduce", all_reduce)
    return SimpleNamespace(loader=loader,
                           native=native.return_value,
                           transport=transport.return_value,
                           all_reduce=all_reduce)


def test_interrupted_open_gives_the_native_loader_up(one_of_two):
    one_of_two.all_reduce.side_effect = KeyboardInterrupt
    one_of_two.native.cancel_open.side_effect = KeyboardInterrupt("cancel failed")
    one_of_two.transport.close.side_effect = SystemExit("close failed")
    with pytest.raises(KeyboardInterrupt) as interrupted:
        with one_of_two.loader:
            pytest.fail("open succeeded")
    one_of_two.native.cancel_open.assert_called_once_with()
    one_of_two.transport.close.assert_called_once_with()
    assert one_of_two.loader._native_loader is None
    notes = "\n".join(interrupted.value.__notes__)
    assert "cancel failed" in notes and "close failed" in notes


def test_rank_whose_transport_does_not_start_still_registers_the_window(one_of_two):
    # Skipping registration would strand peers in the collective.
    one_of_two.transport.start.side_effect = RuntimeError("no thread")
    with pytest.raises(RuntimeError, match="no thread"):
        with one_of_two.loader:
            pytest.fail("open succeeded")
    one_of_two.native.start_transfers.assert_called_once_with()


def test_kept_window_survives_failure_to_collect_load_stats(one_of_two, monkeypatch):
    monkeypatch.setattr(loader_module, "_kept_transfer_windows", {})
    loader = one_of_two.loader
    loader._keep_transfer_window = True
    loader._communicator_address = one_of_two.transport.communicator
    one_of_two.native.load_stats.side_effect = RuntimeError("stats unavailable")
    with pytest.raises(RuntimeError, match="stats unavailable"), loader:
        pass
    kept = loader_module._kept_transfer_windows[loader._communicator_address]
    assert kept is one_of_two.native.take_kept_window.return_value
    one_of_two.transport.close.assert_called_once_with()


def test_native_close_error_survives_stats_and_transport_failures(one_of_two):
    failure = RuntimeError("load failed")
    one_of_two.native.close.side_effect = failure
    one_of_two.native.load_stats.side_effect = RuntimeError("stats unavailable")
    one_of_two.transport.close.side_effect = OSError("close failed")
    with pytest.raises(RuntimeError) as raised:
        with one_of_two.loader:
            pass
    assert raised.value is failure
    notes = "\n".join(failure.__notes__)
    assert "stats unavailable" in notes and "close failed" in notes

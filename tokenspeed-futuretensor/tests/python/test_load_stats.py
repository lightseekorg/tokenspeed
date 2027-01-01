"""Accounting for reads, transfers and consumer wait times."""

import json
import os
import time

from safetensors.torch import save_file
import torch

from futuretensor import Backend
from futuretensor import safe_open
from futuretensor._runtime import loading as loader_module

from support import gpus


@gpus(1)
def test_load_stats_add_up(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("FUTURETENSOR_DEBUG", "1")
    monkeypatch.setattr(loader_module.buffer_sizing, "MAX_ENTRY_SIZE", 0)
    path = str(tmp_path / "data.safetensors")
    tensors = {f"t{i}": torch.full((100_000 + 4096 * i,), i, dtype=torch.uint8) for i in range(8)}
    save_file(tensors, path)
    chunk_size, io_depth, page_size = 65536, 4, os.sysconf("SC_PAGE_SIZE")
    consumer_sleep = 0.01
    with safe_open(path, 0, backend=Backend.MMAP, chunk_size=chunk_size, io_depth=io_depth) as loader:
        assert loader.load_stats() is None
        for tensor_name, tensor in loader.tensors():
            assert torch.equal(tensors[tensor_name], tensor.cpu())
            time.sleep(consumer_sleep)
    stats = loader.load_stats()
    line, = [line for line in capfd.readouterr().err.splitlines() if line.startswith("FUTURETENSOR_LOAD ")]
    printed = json.loads(line.split(" ", 1)[1])
    assert printed.items() >= stats.items() and (printed["rank"], printed["backend"]) == (0, "MMAP")
    payload = sum(tensor.nbytes for tensor in tensors.values())
    assert stats["delivered_bytes"] == stats["copied_bytes"] == payload
    assert stats["delivered_tensors"] == stats["copy_count"] == len(tensors)
    assert payload <= stats["read_bytes"] <= payload + 2 * page_size * len(tensors)
    assert stats["read_chunk_count"] >= payload / chunk_size
    assert 1 <= stats["io_slots_peak"] <= io_depth
    assert 0 < stats["staging_bytes_mean"] <= stats["staging_bytes_peak"] <= loader.staging_buffer_size
    assert 0 < stats["device_bytes_mean"] <= stats["device_bytes_peak"] <= loader.device_buffer_size
    assert 0 < stats["read_chunk_max_ns"] <= stats["read_chunk_total_ns"]
    assert stats["claim_count"] >= 2 and stats["put_count"] == stats["wait_count"] == stats["read_retries"] == 0
    for key in ("control_frames_sent", "control_frames_received", "control_bytes_sent", "control_bytes_received",
                "control_handshake_count", "control_outgoing_connections", "control_incoming_connections",
                "offers_received", "offer_wait_count", "transfer_hop_count", "put_request_count", "drain_count",
                "forwarded_tensors", "forwarded_bytes"):
        assert key in stats, key
    assert stats["control_frames_sent"] == stats["control_frames_received"] == 0
    assert stats["control_handshake_count"] == stats["offers_received"] == 0
    assert 0 < stats["open_ns"] + stats["close_ns"] <= stats["lifetime_ns"]
    # The last sleep has no next delivery to end the hold interval.
    assert stats["consumer_hold_count"] == len(tensors) - 1 and stats["next_wait_count"] == len(tensors)
    assert stats["consumer_hold_total_ns"] >= (len(tensors) - 1) * consumer_sleep * 1e9
    assert stats["consumer_hold_total_ns"] + stats["next_wait_total_ns"] <= (stats["lifetime_ns"] - stats["open_ns"] -
                                                                             stats["close_ns"])

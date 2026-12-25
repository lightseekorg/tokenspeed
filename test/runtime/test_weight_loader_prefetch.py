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

import argparse
import errno
import mmap
import os
import sys
import tempfile
import threading
import time
from collections import Counter
from contextlib import closing
from unittest import mock

import pytest
import safetensors.torch
import torch

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.configs.load_config import LoadConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.model_loader import weight_utils
from tokenspeed.runtime.model_loader.loader import DefaultModelLoader
from tokenspeed.runtime.model_loader.weight_utils import CheckpointPrefetcher
from tokenspeed.runtime.utils.server_args import ServerArgs

_POLL_TIMEOUT_S = 5.0


def _wait_until(predicate, timeout=_POLL_TIMEOUT_S):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _fake_available_memory(available):
    """Patch psutil so the prefetch window computes to available / 4."""
    return mock.patch.object(
        weight_utils.psutil,
        "virtual_memory",
        return_value=mock.Mock(available=available),
    )


class TestWeightLoaderPrefetch:
    def _parse_server_args(self, cli):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        args = parser.parse_args(["--model", "test/model", *cli])
        with mock.patch.object(ServerArgs, "__post_init__"):
            return ServerArgs.from_cli_args(args)

    def test_prefetch_enabled_by_default(self):
        server_args = self._parse_server_args(
            ["--weight-loader-prefetch-num-threads", "2"]
        )
        assert server_args.weight_loader_prefetch_checkpoints
        assert (server_args.weight_loader_prefetch_num_threads) == (2)

    def test_disable_flag_turns_prefetch_off(self):
        server_args = self._parse_server_args(
            ["--disable-weight-loader-prefetch-checkpoints"]
        )
        assert not (server_args.weight_loader_prefetch_checkpoints)

    def test_load_config_defaults_enable_prefetch(self):
        load_config = LoadConfig()

        assert load_config.weight_loader_prefetch_checkpoints
        assert (load_config.weight_loader_prefetch_num_threads) == (8)

    def test_prefetch_run_dir_is_captured_by_each_load_config(self, monkeypatch):
        name = "TOKENSPEED_PREFETCH_RUN_DIR"
        monkeypatch.delenv(name, raising=False)
        assert LoadConfig().weight_loader_prefetch_run_dir is None

        monkeypatch.setenv(name, "/first")
        first = LoadConfig()
        monkeypatch.setenv(name, "/second")
        assert first.weight_loader_prefetch_run_dir == "/first"
        assert LoadConfig().weight_loader_prefetch_run_dir == "/second"
        for override in (None, "/override"):
            config = LoadConfig(weight_loader_prefetch_run_dir=override)
            assert config.weight_loader_prefetch_run_dir == override

    def _make_files(self, tmpdir, count, size):
        files = []
        for idx in range(count):
            path = os.path.join(tmpdir, f"model-{idx}.safetensors")
            with open(path, "wb") as f:
                f.write(b"x" * size)
            files.append(path)
        return files

    def test_window_clamps_to_available_memory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            files = self._make_files(tmpdir, count=1, size=100)
            with _fake_available_memory(100 * 1024**3):
                prefetcher = CheckpointPrefetcher(
                    files, local_rank=0, local_world_size=1
                )
            assert (prefetcher._window_bytes) == (25 * 1024**3)
            with _fake_available_memory(1000 * 1024**3):
                prefetcher = CheckpointPrefetcher(
                    files, local_rank=0, local_world_size=1
                )
            assert (prefetcher._window_bytes) == (
                CheckpointPrefetcher._WINDOW_MAX_BYTES
            )

    def test_window_bounds_read_ahead_and_advances_on_consumption(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            files = self._make_files(tmpdir, count=4, size=100)
            read_order = []

            def record_read(path, start, end):
                read_order.append(path)
                return 100

            # available=1000 -> window of 250 bytes: fits two 100-byte shards;
            # the third must wait for the consumer to advance.
            with (
                _fake_available_memory(1000),
                mock.patch.object(
                    CheckpointPrefetcher, "_read_range", side_effect=record_read
                ),
            ):
                prefetcher = CheckpointPrefetcher(
                    files, num_threads=1, local_rank=0, local_world_size=1
                )
                prefetcher.start()

                assert _wait_until(lambda: len(read_order) == 2)
                prefetcher.wait_file(0)
                prefetcher.wait_file(1)
                # Third shard would exceed the window until we consume one.
                time.sleep(0.05)
                assert (read_order) == (files[:2])

                prefetcher.advance(0)
                assert _wait_until(lambda: len(read_order) == 3)
                assert (read_order) == (files[:3])

                prefetcher.advance(1)
                prefetcher.advance(2)
                assert _wait_until(lambda: read_order == files)
                prefetcher.wait_file(3)

    @pytest.mark.skipif(sys.platform != "linux", reason="Linux page tables")
    def test_prefetch_populates_mapping_before_first_tensor_access(self, tmp_path):
        path = tmp_path / "model.safetensors"
        size = 8 * 1024**2
        safetensors.torch.save_file(
            {"weight": torch.zeros(size, dtype=torch.uint8)}, path
        )
        # Probe the kernel independently of the loader under test.
        with (
            path.open("rb") as file,
            mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mapping,
        ):
            try:
                mapping.madvise(22)  # Linux MADV_POPULATE_READ
            except OSError as exc:
                if exc.errno in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                    pytest.skip("MADV_POPULATE_READ is unavailable")
                raise

        def middle_page_present(*, prefetch):
            weights = weight_utils.safetensors_weights_iterator(
                [str(path)], prefetch=prefetch, local_rank=0, local_world_size=1
            )
            with closing(weights):
                _, tensor = next(weights)
                # Inspect the PTE without touching data or faulting the page in.
                page = (tensor.data_ptr() + size // 2) // mmap.PAGESIZE
                with open("/proc/self/pagemap", "rb", buffering=0) as pagemap:
                    entry = os.pread(pagemap.fileno(), 8, page * 8)
                return bool(int.from_bytes(entry, sys.byteorder) & (1 << 63))

        try:
            if middle_page_present(prefetch=False):
                pytest.skip("Storage is already populated without prefetch")
        except (FileNotFoundError, PermissionError):
            pytest.skip("Cannot inspect this process's page tables")
        assert middle_page_present(prefetch=True)

    def test_populate_only_complete_local_reads(self, tmp_path):
        paths = [tmp_path / name for name in ("local", "peer", "failed")]
        for path in paths:
            path.write_bytes(b"weights")
        reader = CheckpointPrefetcher(
            [str(path) for path in paths], local_rank=0, local_world_size=2
        )
        # Lose a file between discovery and reading. Its consumer still proceeds.
        paths[2].unlink()
        reader.start()
        try:
            for idx, expected in enumerate((True, False, False)):
                reader.wait_file(idx)
                assert reader.can_populate_mapping(idx) is expected
                reader.advance(idx)
        finally:
            reader.close()

    def test_replica_claim_does_not_prefault_peer_mapping(self, tmp_path):
        path = tmp_path / "model.safetensors"
        path.write_bytes(b"weights")
        claims = tmp_path / "claims"
        claims.mkdir()
        for owns_read in (True, False):
            reader = CheckpointPrefetcher(
                [str(path)],
                local_rank=0,
                local_world_size=1,
                prefetch_run_dir=str(claims),
            )
            reader.start()
            try:
                reader.wait_file(0)
                assert reader.can_populate_mapping(0) is owns_read
                reader.advance(0)
            finally:
                reader.close()

    def test_oversized_shard_still_prefetched_alone(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            files = self._make_files(tmpdir, count=2, size=100)
            read_order = []

            # available=40 -> window of 10 bytes, smaller than one shard.
            with (
                _fake_available_memory(40),
                mock.patch.object(
                    CheckpointPrefetcher,
                    "_read_range",
                    side_effect=lambda p, start, end: read_order.append(p) or 100,
                ),
            ):
                prefetcher = CheckpointPrefetcher(
                    files, num_threads=1, local_rank=0, local_world_size=1
                )
                prefetcher.start()
                prefetcher.wait_file(0)
                prefetcher.advance(0)
                prefetcher.wait_file(1)
                assert not prefetcher.can_populate_mapping(1)
                assert (read_order) == (files)

    def test_parallel_ranges_cover_shard_and_wait_for_every_range(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = self._make_files(tmpdir, count=1, size=261)[0]
            release = threading.Event()
            last_finished = threading.Event()
            ranges = []
            original = CheckpointPrefetcher._read_range

            def read_range(file_path, start, end):
                if start == 0:
                    assert release.wait(_POLL_TIMEOUT_S)
                count = original(file_path, start, end)
                ranges.append((start, end))
                if end == 261:
                    last_finished.set()
                return count

            with (
                mock.patch.object(CheckpointPrefetcher, "_BLOCK_SIZE", 32),
                mock.patch.object(CheckpointPrefetcher, "_MIN_RANGE_SIZE", 64),
                mock.patch.object(
                    CheckpointPrefetcher, "_read_range", side_effect=read_range
                ),
            ):
                prefetcher = CheckpointPrefetcher(
                    [path], num_threads=4, local_rank=0, local_world_size=1
                )
                prefetcher.start()
                try:
                    assert last_finished.wait(_POLL_TIMEOUT_S)
                    assert not (prefetcher._ready[0].is_set())
                finally:
                    release.set()
                    prefetcher.close()
                assert prefetcher._ready[0].is_set()
                assert prefetcher.can_populate_mapping(0)
            ranges.sort()
            assert (ranges[0][0]) == (0)
            assert (ranges[-1][1]) == (261)
            for previous, following in zip(ranges, ranges[1:]):
                assert (previous[1]) == (following[0])

    def test_local_readers_share_reads_without_expanding_the_window(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            files = self._make_files(tmpdir, count=6, size=100)
            reads = []
            with (
                _fake_available_memory(1000),
                mock.patch.object(
                    CheckpointPrefetcher,
                    "_read_range",
                    side_effect=lambda path, start, end: reads.append(path) or 100,
                ),
            ):
                readers = [
                    CheckpointPrefetcher(
                        files, num_threads=1, local_rank=rank, local_world_size=2
                    )
                    for rank in range(2)
                ]
                try:
                    for reader in readers:
                        reader.start()
                    for reader in readers:
                        reader.wait_file(0)
                        reader.wait_file(1)
                    assert Counter(reads) == Counter(files[:2])
                    assert all(reader._inflight_bytes == 200 for reader in readers)
                    for idx in range(len(files)):
                        for reader in readers:
                            reader.wait_file(idx)
                            reader.advance(idx)
                    assert Counter(reads) == Counter(files)
                finally:
                    for reader in readers:
                        reader.close()

    def test_loader_uses_node_local_participants_and_keeps_filtered_reads(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            files = self._make_files(tmpdir, count=2, size=100)
            for path in files:
                weight_utils.safetensors.torch.save_file(
                    {"weight": weight_utils.torch.ones(1)}, path
                )
            loader = DefaultModelLoader(LoadConfig())
            source = DefaultModelLoader.Source(tmpdir, revision=None, weight_files=None)
            with (
                mock.patch.object(
                    loader, "_prepare_weights", return_value=(tmpdir, files[::-1], True)
                ),
                mock.patch.object(
                    CheckpointPrefetcher, "_read_range", return_value=100
                ) as read,
            ):
                # Global ranks 4 and 5 are the only participants on node 1.
                for rank in (4, 5):
                    list(
                        loader._get_weights_iterator(
                            source,
                            None,
                            (4, 5),
                            Mapping(rank=rank, world_size=8, nprocs_per_node=4),
                        ).weights
                    )
                assert Counter(call.args[0] for call in read.call_args_list) == Counter(
                    files
                )

            # Different per-rank filters must not leave shards assigned to
            # a peer that never opens them. Each filtered iterator prefetches
            # its complete selected list independently.
            with (
                mock.patch.object(
                    loader, "_prepare_weights", return_value=(tmpdir, files, True)
                ),
                mock.patch(
                    "tokenspeed.runtime.model_loader.loader.filter_safetensors_files_by_weight_names",
                    side_effect=lambda paths, folder, index, accept: [
                        path for path in paths if accept(path)
                    ],
                ),
                mock.patch.object(
                    CheckpointPrefetcher, "_read_range", return_value=100
                ) as read,
            ):
                for rank, path in enumerate(files):
                    list(
                        loader._get_weights_iterator(
                            source,
                            lambda name, selected=path: name == selected,
                            None,
                            Mapping(rank=rank, world_size=2),
                        ).weights
                    )
                assert Counter(call.args[0] for call in read.call_args_list) == Counter(
                    files
                )

    def test_iterator_close_stops_workers_waiting_for_window(self, subtests):
        with tempfile.TemporaryDirectory() as tmpdir:
            files = [
                os.path.join(tmpdir, f"weights-{idx}.safetensors") for idx in range(2)
            ]
            for path in files:
                weight_utils.safetensors.torch.save_file(
                    {"weight": weight_utils.torch.ones(1)}, path
                )
            for filtered in [False, True]:
                with (
                    subtests.test(filtered=filtered),
                    _fake_available_memory(os.path.getsize(files[0]) * 4),
                ):
                    prefetcher = CheckpointPrefetcher(
                        files, num_threads=2, local_rank=0, local_world_size=1
                    )
                    with mock.patch.object(
                        weight_utils, "CheckpointPrefetcher", return_value=prefetcher
                    ):
                        if filtered:
                            iterator = (
                                weight_utils.safetensors_filtered_weights_iterator(
                                    files,
                                    lambda name: True,
                                    prefetch=True,
                                    local_rank=0,
                                    local_world_size=1,
                                )
                            )
                        else:
                            iterator = weight_utils.safetensors_weights_iterator(
                                files, prefetch=True, local_rank=0, local_world_size=1
                            )
                        try:
                            next(iterator)
                        finally:
                            iterator.close()
                    assert (prefetcher._files_read) == (1)
                    assert all(not thread.is_alive() for thread in prefetcher._threads)

    def test_read_failure_unblocks_consumer(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            files = self._make_files(tmpdir, count=1, size=100)

            def broken_read(path, start, end):
                raise OSError("boom")

            with mock.patch.object(
                CheckpointPrefetcher, "_read_range", side_effect=broken_read
            ):
                prefetcher = CheckpointPrefetcher(
                    files, num_threads=1, local_rank=0, local_world_size=1
                )
                prefetcher.start()
                # Must not hang; the consumer falls back to demand paging.
                prefetcher.wait_file(0)


class TestReplicaPrefetch:
    @staticmethod
    def _consume(files, run_dir=None):
        reads = []

        class Reader(CheckpointPrefetcher):
            @classmethod
            def _read_range(cls, file_path, start, end):
                reads.append(os.path.realpath(file_path))
                return super()._read_range(file_path, start, end)

        reader = Reader(
            files, local_rank=0, local_world_size=1, prefetch_run_dir=run_dir
        )
        reader.start()
        try:
            for i, path in enumerate(files):
                reader.wait_file(i)
                assert path.read_bytes() == b"weights"
                reader.advance(i)
        finally:
            reader.close()
        return reads

    def test_overlap_by_file_across_local_engines(self, tmp_path):
        from concurrent.futures import ThreadPoolExecutor

        a, b, c = (tmp_path / name for name in ("a", "b", "c"))
        for path in (a, b, c):
            path.write_bytes(b"weights")
        alias = tmp_path / "alias"
        alias.symlink_to(b)
        for run in ("one", "two"):
            folder = tmp_path / run
            folder.mkdir()
            with ThreadPoolExecutor(3) as pool:
                reads = list(
                    pool.map(
                        self._consume, [[a, b], [alias, c], [a, b]], [str(folder)] * 3
                    )
                )
            assert sorted(path for batch in reads for path in batch) == [
                str(a.resolve()),
                str(b.resolve()),
                str(c.resolve()),
            ]

    def test_opposite_orders_claim_only_admitted_shards(self, tmp_path):
        a, b = tmp_path / "a", tmp_path / "b"
        for path in (a, b):
            path.write_bytes(b"weights")
        folder = tmp_path / "run"
        folder.mkdir()
        with _fake_available_memory(4 * a.stat().st_size):
            readers = [
                CheckpointPrefetcher(
                    files,
                    local_rank=0,
                    local_world_size=1,
                    prefetch_run_dir=str(folder),
                )
                for files in ([a, b], [b, a])
            ]
        assert not list(folder.iterdir())
        try:
            for i, reader in enumerate(readers, 1):
                reader.start()
                assert reader._ready[0].wait(_POLL_TIMEOUT_S)
                assert reader._files_read == 1
                assert not reader._ready[1].is_set()
                assert len(list(folder.iterdir())) == i
            for reader in readers:
                reader.advance(0)
                assert reader._ready[1].wait(_POLL_TIMEOUT_S)
                assert reader._inflight_bytes == a.stat().st_size
                assert reader._files_read == 1
                reader.advance(1)
        finally:
            for reader in readers:
                reader.close()

    def test_abandoned_claim_does_not_block_consumption(self, tmp_path):
        path = tmp_path / "shard"
        path.write_bytes(b"weights")
        folder = tmp_path / "run"
        folder.mkdir()
        # A reader exits after claiming but before its read succeeds.
        with mock.patch.object(
            CheckpointPrefetcher, "_read_range", side_effect=OSError
        ):
            owner = CheckpointPrefetcher(
                [path], local_rank=0, local_world_size=1, prefetch_run_dir=str(folder)
            )
            owner.start()
            try:
                assert owner._ready[0].wait(_POLL_TIMEOUT_S)
            finally:
                owner.close()
        assert self._consume([path], str(folder)) == []
        assert self._consume([path]) == [str(path.resolve())]

    def test_claim_directory_removed_during_loading(self, tmp_path):
        a, b = tmp_path / "a", tmp_path / "b"
        for path in (a, b):
            path.write_bytes(b"weights")
        folder = tmp_path / "run"
        folder.mkdir()
        with _fake_available_memory(4 * a.stat().st_size):
            reader = CheckpointPrefetcher(
                [a, b], local_rank=0, local_world_size=1, prefetch_run_dir=str(folder)
            )
        reader.start()
        try:
            assert reader._ready[0].wait(_POLL_TIMEOUT_S)
            folder.rename(tmp_path / "old")
            reader.advance(0)
            assert reader._ready[1].wait(_POLL_TIMEOUT_S)
            assert reader._files_read == 2
            reader.advance(1)
        finally:
            reader.close()

    @pytest.mark.parametrize("filtered", [False, True])
    def test_reload_ignores_existing_and_removed_startup_claims(
        self, tmp_path, filtered
    ):
        class FilteredModel(weight_utils.torch.nn.Module):
            def checkpoint_weight_name_filter(self, name):
                return name == "weight"

        folder = tmp_path / "claims"
        folder.mkdir()
        path = tmp_path / "model.safetensors"
        model = FilteredModel() if filtered else weight_utils.torch.nn.Module()
        mapping = Mapping(rank=0, world_size=1, nprocs_per_node=1)
        loader = DefaultModelLoader(
            LoadConfig(weight_loader_prefetch_run_dir=str(folder))
        )
        save = weight_utils.safetensors.torch.save_file
        save({"weight": weight_utils.torch.ones(1)}, str(path))
        with mock.patch.object(
            CheckpointPrefetcher, "_read_range", wraps=CheckpointPrefetcher._read_range
        ) as read:
            for _ in range(2):
                [source] = loader._get_checkpoint_sources(
                    str(tmp_path),
                    None,
                    model,
                    mapping,
                    prefetch_run_dir=loader.load_config.weight_loader_prefetch_run_dir,
                )
                assert dict(source.weights)["weight"].item() == 1
            assert read.call_count == 1
            assert len(list(folder.iterdir())) == 1
            for value in (2, 3):
                if value == 3:
                    folder.rename(tmp_path / "removed")
                save({"weight": weight_utils.torch.tensor([value])}, str(path))
                reloaded = dict(
                    loader.get_checkpoint_weights(str(tmp_path), None, model, mapping)
                )
                assert reloaded["weight"].item() == value
                assert read.call_count == value


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))

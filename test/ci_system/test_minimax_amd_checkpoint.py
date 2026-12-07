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

"""Checkpoint readiness must fail when any indexed weights are absent."""

import json
import tempfile
import unittest
from pathlib import Path

from minimax_amd_checkpoint import MODEL, REVISION, seed_cached_blobs, verify_snapshot


class CheckpointReadinessTest(unittest.TestCase):
    def make_snapshot(self, root: Path) -> Path:
        snapshot = root / REVISION
        for relative in (".", "dspark"):
            directory = snapshot / relative
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "config.json").write_text("{}")
            (directory / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"layer.weight": "model.safetensors"}})
            )
            (directory / "model.safetensors").write_bytes(b"test weight bytes")
        return snapshot

    def test_target_and_draft_shards_counted(self):
        with tempfile.TemporaryDirectory() as root:
            result = verify_snapshot(
                self.make_snapshot(Path(root)), expected_revision=REVISION
            )
        self.assertEqual(result["shards"], 2)
        self.assertEqual(result["weight_bytes"], 34)

    def test_missing_draft_weights_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            snapshot = self.make_snapshot(Path(root))
            (snapshot / "dspark/model.safetensors").unlink()
            with self.assertRaisesRegex(ValueError, "Missing or empty"):
                verify_snapshot(snapshot, expected_revision=REVISION)

    def test_empty_target_shard_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            snapshot = self.make_snapshot(Path(root))
            (snapshot / "model.safetensors").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Missing or empty"):
                verify_snapshot(snapshot, expected_revision=REVISION)

    def test_wrong_revision_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unexpected snapshot revision"):
            verify_snapshot(Path("different-revision"), expected_revision=REVISION)

    def test_mounted_directory_records_no_unverified_revision(self):
        with tempfile.TemporaryDirectory() as root:
            snapshot = self.make_snapshot(Path(root))
            mounted = snapshot.rename(Path(root) / "MiniMax-M3.1-Flash")
            result = verify_snapshot(mounted, expected_revision=None)
            self.assertIsNone(result["revision"])
            self.assertEqual(result["shards"], 2)
            self.assertEqual(
                result["config_sha256"],
                "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
            )
            (mounted / "dspark/model.safetensors").unlink()
            with self.assertRaisesRegex(ValueError, "Missing or empty"):
                verify_snapshot(mounted, expected_revision=None)


if __name__ == "__main__":
    unittest.main()


def test_existing_blobs_are_reused_without_mutating_source(tmp_path: Path):
    source = tmp_path / "source"
    blobs = source / f"models--{MODEL.replace('/', '--')}" / "blobs"
    blobs.mkdir(parents=True)
    digest = "a" * 64
    (blobs / digest).write_bytes(b"weights")
    cache = tmp_path / "destination"
    files = [
        {"blobId": "b" * 40, "lfs": {"sha256": digest}, "size": 7},
        {"blobId": "c" * 40, "size": 3},
    ]
    result = seed_cached_blobs(cache, source, files)
    assert result == {"reused_blobs": 1, "download_bytes": 3}
    linked = cache / blobs.relative_to(source) / digest
    assert linked.is_symlink() and linked.read_bytes() == b"weights"
    assert list(blobs.iterdir()) == [blobs / digest]
    assert seed_cached_blobs(cache, source, files) == {
        "reused_blobs": 0,
        "download_bytes": 3,
    }


def test_wrong_sized_cached_blob_is_not_reused(tmp_path: Path):
    source = tmp_path / "source"
    (source / "blobs").mkdir(parents=True)
    digest = "a" * 40
    (source / "blobs" / digest).write_bytes(b"short")
    result = seed_cached_blobs(
        tmp_path / "new", source, [{"blobId": digest, "size": 20}]
    )
    assert result == {"reused_blobs": 0, "download_bytes": 20}

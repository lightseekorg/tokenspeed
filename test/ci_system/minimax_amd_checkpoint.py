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

"""Inspect container dependencies or download and verify the pinned checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import shutil
import site
import sys
import urllib.request
from pathlib import Path

MODEL = "MiniMaxAI/MiniMax-M3.1-Flash"
REVISION = "ce7f4df87d2e05262f5775f373dac4772f134041"


def verify_snapshot(snapshot: Path, *, expected_revision: str | None) -> dict:
    """Verify target and DSpark indices resolve to nonempty weight shards."""
    if expected_revision is not None and snapshot.name != expected_revision:
        raise ValueError(f"Unexpected snapshot revision: {snapshot}")
    for relative in ("config.json", "dspark/config.json"):
        json.loads((snapshot / relative).read_text())
    indices = sorted(snapshot.rglob("*.safetensors.index.json"))
    if not indices:
        raise ValueError("No weight indices found in snapshot")
    shards = set()
    for index in indices:
        for name in json.loads(index.read_text())["weight_map"].values():
            shard = index.parent / name
            if not shard.is_file() or shard.stat().st_size == 0:
                raise ValueError(f"Missing or empty weight shard: {shard}")
            shards.add(shard)
    return {
        "model": MODEL,
        "revision": expected_revision,
        "config_sha256": hashlib.sha256(
            (snapshot / "config.json").read_bytes()
        ).hexdigest(),
        "snapshot": str(snapshot),
        "indices": [str(p.relative_to(snapshot)) for p in indices],
        "shards": len(shards),
        "weight_bytes": sum(p.stat().st_size for p in shards),
        "validation": "indexed shard presence and nonzero size; not content hashes",
    }


def seed_cached_blobs(cache: Path, source: Path, files: list[dict]) -> dict:
    """Reuse matching-size content-addressed blobs without changing the source."""
    if cache.resolve() == source.resolve():
        raise ValueError("The writable and read-only caches must be distinct")
    model_dir = f"models--{MODEL.replace('/', '--')}"
    blobs = cache / model_dir / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    reused = 0
    missing_bytes = 0
    for item in files:
        digest = item.get("lfs", {}).get("sha256", item["blobId"])
        size = item["size"]
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", digest) or size < 0:
            raise ValueError("Invalid checkpoint file metadata")
        destination = blobs / digest
        if destination.is_file() and destination.stat().st_size == size:
            continue
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"Incomplete destination blob: {destination}")
        for candidate in (
            source / model_dir / "blobs" / digest,
            source / "blobs" / digest,
        ):
            if candidate.is_file() and candidate.stat().st_size == size:
                destination.symlink_to(candidate.resolve())
                reused += 1
                break
        else:
            missing_bytes += size
    return {"reused_blobs": reused, "download_bytes": missing_bytes}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("inspect", "download"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--reuse-cache", type=Path)
    args = parser.parse_args()
    if args.phase == "inspect":
        import torch

        result = {
            "executable": sys.executable,
            "site_packages": site.getsitepackages(),
            "torch": torch.__version__,
            "hip": torch.version.hip,
            "hip_libraries": sorted(
                {
                    line.split()[-1]
                    for line in Path("/proc/self/maps").read_text().splitlines()
                    if "libamdhip64" in line or "libhsa-runtime64" in line
                }
            ),
            "packages": {
                dist.metadata["Name"]: dist.version
                for dist in importlib.metadata.distributions()
            },
        }
    else:
        if args.cache_dir is None:
            parser.error("download requires --cache-dir")
        from huggingface_hub import snapshot_download

        if args.reuse_cache is not None:
            with urllib.request.urlopen(
                f"https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true",
                timeout=30,
            ) as response:
                metadata = json.load(response)
            if metadata["sha"] != REVISION:
                raise ValueError("Checkpoint metadata revision mismatch")
            reused = seed_cached_blobs(
                args.cache_dir, args.reuse_cache, metadata["siblings"]
            )
            print(json.dumps(reused), flush=True)
            if (
                shutil.disk_usage(args.cache_dir).free
                < reused["download_bytes"] + 15 * 1024**3
            ):
                raise ValueError("Insufficient space for the missing checkpoint files")
        snapshot = Path(
            snapshot_download(MODEL, revision=REVISION, cache_dir=args.cache_dir)
        )
        result = verify_snapshot(snapshot, expected_revision=REVISION)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

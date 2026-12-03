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
import site
import sys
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("inspect", "download"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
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

        snapshot = Path(
            snapshot_download(MODEL, revision=REVISION, cache_dir=args.cache_dir)
        )
        result = verify_snapshot(snapshot, expected_revision=REVISION)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

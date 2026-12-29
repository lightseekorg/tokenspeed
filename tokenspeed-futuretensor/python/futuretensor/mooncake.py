"""Preload a safetensors checkpoint into Mooncake Store."""

import argparse
import os
from pathlib import Path

import torch.distributed as dist

from futuretensor._runtime.mooncake import preload


def main():
    """Warm a standalone Store from a local checkpoint directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest", type=Path, help="Override the per-checkpoint manifest in the user cache")
    parser.add_argument("--master", required=True)
    parser.add_argument("--protocol", choices=("rdma", "tcp"), default="rdma")
    args = parser.parse_args()
    if "TORCHELASTIC_RUN_ID" not in os.environ:
        preload(args.directory, args.manifest, args.master, args.protocol)
        return
    dist.init_process_group("gloo")
    try:
        preload(args.directory, args.manifest, args.master, args.protocol, process_group=dist.group.WORLD)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Preload a safetensors checkpoint into Mooncake Store."""

import argparse
import os
from pathlib import Path
import sys

import torch.distributed as dist

from futuretensor._runtime.mooncake import preload

DEFAULT_RENDEZVOUS_PORT = 29500


def _positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"Fail to parse {value}: must be positive")
    return number


def _nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError(f"Fail to parse {value}: must be non-negative")
    return number


def _port(value):
    number = _positive_int(value)
    if number > 65535:
        raise argparse.ArgumentTypeError(f"Invalid port={number}, must be at most 65535")
    return number


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest", type=Path, help="Override the per-checkpoint manifest in the user cache")
    parser.add_argument("--master", required=True)
    parser.add_argument("--protocol", choices=("rdma", "tcp"), default="rdma")
    parser.add_argument("--workers", type=_positive_int, default=1, help="Preload processes per host")
    parser.add_argument("--nodes", type=_positive_int, default=1, help="Number of hosts participating in preload")
    parser.add_argument("--node-rank", type=_nonnegative_int, default=0, help="Zero-based rank of this host")
    parser.add_argument("--rendezvous-addr", help="Reachable host address for multi-host rendezvous")
    parser.add_argument("--rendezvous-port",
                        type=_port,
                        default=DEFAULT_RENDEZVOUS_PORT,
                        help="Multi-host rendezvous port")
    return parser


def torchrun_command(parser_args):
    """Build the torchrun command that fans out local preload workers."""
    command = [sys.executable, "-m", "torch.distributed.run"]
    if parser_args.nodes == 1:
        command.append("--standalone")
    else:
        if not parser_args.rendezvous_addr:
            raise ValueError("Fail to launch multi-host preload: pass --rendezvous-addr")
        command.extend([
            f"--nnodes={parser_args.nodes}",
            f"--node-rank={parser_args.node_rank}",
            f"--master-addr={parser_args.rendezvous_addr}",
            f"--master-port={parser_args.rendezvous_port}",
        ])
    command.extend([
        f"--nproc-per-node={parser_args.workers}",
        "--module",
        "futuretensor.mooncake",
        str(parser_args.directory),
        "--master",
        parser_args.master,
        "--protocol",
        parser_args.protocol,
    ])
    if parser_args.manifest is not None:
        command.extend(["--manifest", str(parser_args.manifest)])
    return command


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.node_rank >= args.nodes:
        parser.error("--node-rank must be less than --nodes")
    if (args.nodes > 1 or args.workers > 1) and "TORCHELASTIC_RUN_ID" not in os.environ:
        command = torchrun_command(args)
        os.execvpe(command[0], command, os.environ)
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

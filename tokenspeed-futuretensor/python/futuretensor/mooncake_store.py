"""Start a standalone Mooncake Store master or provider."""

import argparse
import os
from pathlib import Path
import socket
import sys

DEFAULT_MASTER_PORT = 50051
DEFAULT_METRICS_PORT = 9090
DEFAULT_PROVIDER_PORT = 8080
DEFAULT_SEGMENT_GB = 64
DEFAULT_BUFFER_MB = 64


def _positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"Fail to parse {value}: must be positive")
    return number


def _port(value):
    number = _positive_int(value)
    if number > 65535:
        raise argparse.ArgumentTypeError(f"Invalid port={number}, must be at most 65535")
    return number


def _master_address(value):
    host, separator, port = value.rpartition(":")
    if separator and host and port.isdigit():
        number = int(port)
        if 0 < number <= 65535:
            return f"{host}:{number}"
    if ":" in value and not value.startswith("["):
        raise argparse.ArgumentTypeError(f"Invalid master='{value}', expected HOST:PORT")
    return f"{value}:{DEFAULT_MASTER_PORT}"


def _master_host_port(master):
    host, separator, port = master.rpartition(":")
    if not separator or not host or not port.isdigit():
        raise ValueError(f"Invalid master='{master}', expected HOST:PORT")
    return host.strip("[]"), int(port)


def _local_host(master):
    host, port = _master_host_port(master)
    family, _, _, _, target = socket.getaddrinfo(host, port, type=socket.SOCK_DGRAM)[0]
    with socket.socket(family, socket.SOCK_DGRAM) as route:
        route.connect(target)
        return route.getsockname()[0]


def _rdma_devices():
    devices = set()
    for port in Path("/sys/class/infiniband").glob("*/ports/*"):
        try:
            layer = (port / "link_layer").read_text(encoding="ascii").strip()
            state = (port / "state").read_text(encoding="ascii").strip()
        except OSError:
            continue
        if layer == "InfiniBand" and state.endswith(": ACTIVE"):
            devices.add(port.parents[1].name)
    return ",".join(sorted(devices))


def master_command(parser_args):
    """Build the command that launches the Mooncake master bundled in the wheel."""
    command = [
        sys.executable, "-m", "mooncake.cli", f"--rpc_port={parser_args.rpc_port}",
        f"--metrics_port={parser_args.metrics_port}"
    ]
    if parser_args.log_dir is not None:
        command.append(f"--log_dir={parser_args.log_dir}")
    return command


def provider_command(parser_args):
    """Build the provider command and environment for the Mooncake Store service."""
    host = parser_args.host or _local_host(parser_args.master)
    if parser_args.device_name:
        devices = parser_args.device_name
    elif parser_args.protocol == "rdma":
        devices = os.environ.get("FUTURETENSOR_MOONCAKE_DEVICES") or _rdma_devices()
    else:
        devices = ""
    if parser_args.protocol == "rdma" and not devices:
        raise ValueError("Fail to select RDMA devices: pass --device-name or set FUTURETENSOR_MOONCAKE_DEVICES")
    environment = os.environ.copy()
    environment.pop("MOONCAKE_CONFIG_PATH", None)
    environment.update({
        "MC_MS_AUTO_DISC": "0",
        "MOONCAKE_LOCAL_HOSTNAME": host,
        "MOONCAKE_TE_META_DATA_SERVER": "P2PHANDSHAKE",
        "MOONCAKE_GLOBAL_SEGMENT_SIZE": str(parser_args.segment_gb * (1 << 30)),
        "MOONCAKE_LOCAL_BUFFER_SIZE": str(parser_args.buffer_mb * (1 << 20)),
        "MOONCAKE_PROTOCOL": parser_args.protocol,
        "MOONCAKE_DEVICE": devices,
        "MOONCAKE_MASTER": parser_args.master,
    })
    command = [sys.executable, "-m", "mooncake.mooncake_store_service", "--port", str(parser_args.port)]
    return command, environment


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    roles = parser.add_subparsers(dest="role", required=True)

    master = roles.add_parser("master", help="Start one Mooncake Store master")
    master.add_argument("--rpc-port", type=_port, default=DEFAULT_MASTER_PORT, help="Master RPC port")
    master.add_argument("--metrics-port", type=_port, default=DEFAULT_METRICS_PORT, help="Master metrics port")
    master.add_argument("--log-dir", type=Path, help="Directory for master logs")

    provider = roles.add_parser("provider", help="Start one Mooncake Store provider on this host")
    provider.add_argument("--master", type=_master_address, required=True, help="Master address as HOST:PORT")
    provider.add_argument("--host", help="Local hostname or IP used by the Store (default: local route to the master)")
    provider.add_argument("--port", type=_port, default=DEFAULT_PROVIDER_PORT, help="Provider REST API port")
    provider.add_argument("--protocol", choices=("rdma", "tcp"), default="rdma", help="Store transfer protocol")
    provider.add_argument(
        "--device-name",
        default="",
        help="Comma-separated RDMA devices (default: FUTURETENSOR_MOONCAKE_DEVICES or active InfiniBand devices)",
    )
    provider.add_argument("--segment-gb",
                          type=_positive_int,
                          default=DEFAULT_SEGMENT_GB,
                          help="Global segment size contributed by this provider in GiB")
    provider.add_argument("--buffer-mb",
                          type=_positive_int,
                          default=DEFAULT_BUFFER_MB,
                          help="Local transfer buffer size in MiB")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.role == "master":
        command, environment = master_command(args), os.environ.copy()
    else:
        command, environment = provider_command(args)
    os.execvpe(command[0], command, environment)


if __name__ == "__main__":
    main()

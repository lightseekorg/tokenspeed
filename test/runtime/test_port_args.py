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

import pytest

from tokenspeed.runtime.execution.distributed_initializer import DistributedConfig
from tokenspeed.runtime.utils import server_args as server_args_module
from tokenspeed.runtime.utils.server_args import PortArgs, ServerArgs


def test_resolved_dist_init_addr_moves_with_busy_control_port(monkeypatch):
    args = ServerArgs(model="x", port=8051)
    monkeypatch.setattr(server_args_module.random, "randint", lambda _low, _high: 500)
    monkeypatch.setattr(
        server_args_module,
        "is_port_available",
        lambda port: port != 8284,
    )

    port_args = PortArgs.init_new(args)

    assert port_args.dist_init_addr == "127.0.0.1:8294"


def test_distributed_config_uses_resolved_dist_init_addr():
    args = ServerArgs(model="x", dist_init_addr="127.0.0.1:8284")
    args.mapping.rank = 0
    port_args = PortArgs(
        tokenizer_ipc_name="tcp://127.0.0.1:8295",
        scheduler_input_ipc_name="tcp://127.0.0.1:8299",
        nccl_port=8551,
        rpc_ipc_name="tcp://127.0.0.1:8297",
        metrics_ipc_name="tcp://127.0.0.1:8298",
        tokenizer_worker_ipc_name=None,
        dist_init_addr="127.0.0.1:8294",
    )

    config = DistributedConfig.from_server_args(
        args,
        port_args,
        gpu_id=0,
        global_rank=0,
        hidden_size=0,
        max_num_tokens=0,
    )

    assert config.dist_init_addr == "127.0.0.1:8294"


def test_ipv6_dist_init_addr_brackets_every_endpoint(monkeypatch):
    args = ServerArgs(model="x", dist_init_addr="[fd00::2]:8284")
    monkeypatch.setattr(server_args_module, "is_port_available", lambda port: True)

    port_args = PortArgs.init_new(args)

    assert port_args.dist_init_addr == "[fd00::2]:8284"
    assert port_args.tokenizer_ipc_name == "tcp://[fd00::2]:8285"
    assert port_args.rpc_ipc_name == "tcp://[fd00::2]:8287"
    assert port_args.metrics_ipc_name == "tcp://[fd00::2]:8288"
    assert port_args.scheduler_input_ipc_name == "tcp://[fd00::2]:8289"


def test_malformed_dist_init_addr_is_rejected():
    args = ServerArgs(model="x", dist_init_addr="fd00::2")

    with pytest.raises(ValueError, match="host:port"):
        PortArgs.init_new(args)

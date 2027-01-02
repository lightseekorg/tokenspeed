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

"""Tests for the Kimi Code Pier integration."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("pier")

from kimi_code_environment import (  # noqa: E402
    KIMI_CODE_CONTAINER_BINARY,
    KimiCodeDockerEnvironment,
)
from kimi_code_pier_agent import KimiCodeAgent  # noqa: E402
from pier.environments.docker.docker import DockerEnvironment  # noqa: E402


def test_environment_preserves_log_mounts_and_adds_binary(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    binary = tmp_path / "kimi"
    binary.write_text("binary", encoding="utf-8")
    binary.chmod(0o755)
    monkeypatch.setenv("PIER_KIMI_CODE_BINARY", str(binary))

    def fake_init(self, *args, mounts_json=None, **kwargs) -> None:
        del args, kwargs
        self._mounts_json = mounts_json or [
            {"type": "bind", "source": "/logs", "target": "/logs"}
        ]

    monkeypatch.setattr(DockerEnvironment, "__init__", fake_init)
    environment = KimiCodeDockerEnvironment()

    assert environment._mounts_json[0]["target"] == "/logs"
    assert environment._mounts_json[1] == {
        "type": "bind",
        "source": str(binary),
        "target": KIMI_CODE_CONTAINER_BINARY,
        "read_only": True,
        "bind": {"create_host_path": False},
    }


def test_agent_uses_kvv_runtime_parameters(monkeypatch, tmp_path) -> None:
    agent = KimiCodeAgent(
        logs_dir=tmp_path,
        model_name="kimi/kimi-k3",
        version="0.29.0",
        extra_env={"KIMI_MODEL_BASE_URL": "http://10.42.0.10/v1"},
    )
    captured = {}

    async def capture_exec(environment, command, env) -> None:
        captured.update(environment=environment, command=command, env=env)

    monkeypatch.setattr(agent, "exec_as_agent", capture_exec)
    asyncio.run(agent.run("solve it", object(), object()))

    assert captured["env"]["KIMI_MODEL_MAX_CONTEXT_SIZE"] == "1048576"
    assert captured["env"]["KIMI_MODEL_MAX_COMPLETION_TOKENS"] == "32768"
    assert captured["env"]["KIMI_MODEL_THINKING_EFFORT"] == "max"
    assert "KIMI_MODEL_TEMPERATURE" not in captured["env"]
    assert "KIMI_MODEL_TOP_P" not in captured["env"]
    assert KIMI_CODE_CONTAINER_BINARY in captured["command"]

    install_spec = agent.install_spec()
    assert install_spec.version == "0.29.0"
    assert install_spec.steps[0].run == "true"

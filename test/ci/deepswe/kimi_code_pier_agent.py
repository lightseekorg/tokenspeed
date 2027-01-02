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

"""Pier adapter for running a pinned Kimi Code binary in DeepSWE tasks."""

from __future__ import annotations

import json
import shlex
from urllib.parse import urlparse

from kimi_code_environment import KIMI_CODE_CONTAINER_BINARY
from pier.agents.installed.base import BaseInstalledAgent, with_prompt_template
from pier.agents.network import allowlist_from_urls
from pier.environments import agent_setup as pier_agent_setup
from pier.environments.base import BaseEnvironment
from pier.models.agent.context import AgentContext
from pier.models.agent.install import AgentInstallSpec, InstallStep
from pier.models.agent.network import NetworkAllowlist

KIMI_CODE_VERSION = "0.29.0"
KIMI_MODEL_MAX_CONTEXT_SIZE = "1048576"
KIMI_MODEL_MAX_COMPLETION_TOKENS = "32768"
_DEFAULT_SQUID_BOOTSTRAP = pier_agent_setup.squid_bootstrap_command


def _squid_bootstrap_with_http_connect() -> str:
    """Allow authenticated CONNECT tunnels to allowlisted HTTP endpoints."""
    bootstrap = _DEFAULT_SQUID_BOOTSTRAP()
    original = "http_access deny CONNECT !SSL_ports"
    replacement = "http_access deny CONNECT !Safe_ports"
    if bootstrap.count(original) != 1:
        raise RuntimeError("Pier Squid CONNECT policy has changed")
    return bootstrap.replace(original, replacement)


# Kimi Code uses Node's undici EnvHttpProxyAgent, which tunnels both HTTP and
# HTTPS requests with CONNECT. Pier 0.3.1 permits safe HTTP destinations but
# restricts CONNECT to port 443, so extend the existing authenticated,
# allowlisted proxy policy to the full Safe_ports set (80 and 443).
pier_agent_setup.squid_bootstrap_command = _squid_bootstrap_with_http_connect


class KimiCodeAgent(BaseInstalledAgent):
    """Run the pinned Kimi Code CLI through Pier's Docker environment."""

    @staticmethod
    def name() -> str:
        return "kimi-code"

    def get_version_command(self) -> str | None:
        return f"{KIMI_CODE_CONTAINER_BINARY} --version"

    def install_spec(self) -> AgentInstallSpec:
        version = self._version or KIMI_CODE_VERSION
        return AgentInstallSpec(
            agent_name=self.name(),
            version=version,
            # The custom Docker environment mounts the verified host binary at
            # runtime. Keep a deterministic install spec so Pier still builds
            # and caches an agent-specific task image.
            steps=[InstallStep(user="root", run="true")],
            verification_command=self.get_version_command(),
        )

    def network_allowlist(self) -> NetworkAllowlist:
        base_url = self._get_env("KIMI_MODEL_BASE_URL")
        if not base_url:
            return NetworkAllowlist()
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError(
                "KIMI_MODEL_BASE_URL must be an http URL reachable through "
                "Pier's port-80 egress proxy"
            )
        if parsed.port not in (None, 80):
            raise ValueError("KIMI_MODEL_BASE_URL must use port 80")
        return allowlist_from_urls([base_url])

    def populate_context_post_run(self, context: AgentContext) -> None:
        output_path = self.logs_dir / "kimi-code.jsonl"
        if not output_path.is_file():
            return

        steps = 0
        for line in output_path.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get("role") == "assistant":
                steps += 1
        context.n_agent_steps = steps or None

    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        if not self.model_name:
            raise ValueError("model_name is required")

        model_name = self.model_name.split("/", 1)[-1]
        base_url = self._get_env("KIMI_MODEL_BASE_URL")
        if not base_url:
            raise ValueError("KIMI_MODEL_BASE_URL is required")

        env = self.build_process_env(
            {
                "KIMI_DISABLE_TELEMETRY": "1",
                "KIMI_CODE_NO_AUTO_UPDATE": "1",
                "KIMI_MODEL_NAME": model_name,
                "KIMI_MODEL_API_KEY": "EMPTY",
                "KIMI_MODEL_PROVIDER_TYPE": "kimi",
                "KIMI_MODEL_BASE_URL": base_url,
                "KIMI_MODEL_MAX_CONTEXT_SIZE": KIMI_MODEL_MAX_CONTEXT_SIZE,
                "KIMI_MODEL_MAX_COMPLETION_TOKENS": (KIMI_MODEL_MAX_COMPLETION_TOKENS),
                "KIMI_MODEL_CAPABILITIES": "thinking,always_thinking,tool_use",
                "KIMI_MODEL_THINKING_EFFORT": "max",
            }
        )
        await self.exec_as_agent(
            environment,
            command=(
                'trap \'cp "$HOME/.kimi-code/logs/kimi-code.log" '
                "/logs/agent/kimi-code.log 2>/dev/null || true' EXIT; "
                f"{KIMI_CODE_CONTAINER_BINARY} "
                f"--prompt {shlex.quote(instruction)} --output-format stream-json "
                "2>&1 </dev/null | tee /logs/agent/kimi-code.jsonl"
            ),
            env=env,
        )

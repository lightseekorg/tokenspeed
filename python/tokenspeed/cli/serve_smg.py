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

"""``ts serve`` orchestrator: spawn the smg gateway and the headless engine, tag
logs, probe readiness, and tear down gateway-first on shutdown.

``ts serve`` is the full serving command: SMG's gateway in front of the
engine on SMG's direct ZMQ lane, Rust to Rust. The gateway tokenizes, renders
and parses; it binds the engine's sockets, and the engine's ranks dial in
(``tokenspeed.cli._proc``). ``ts serve`` fronts one regular engine, so it
refuses a disaggregated role (``_engine_layout``): run each role with ``ts
serve --headless`` behind ``smg launch`` in disaggregated mode. Its sockets
are same-host ``ipc://`` unless an attention-DP replica's first rank sits on
another node; then the gateway binds them on ``--dist-init-addr``'s host
(``tcp://``), and every node's ranks dial the port below that address's.

``ts serve --headless`` is engine-only: nothing else is spawned here — an
external frontend such as ``smg serve --backend tokenspeed --connection-mode
zmq`` or Dynamo binds the msgpack ZMQ sockets and this engine dials in at
``tcp://{--data-parallel-address}:{--data-parallel-rpc-port}`` (default
``tcp://127.0.0.1:30500``).

Model-family defaults (``_args_with_default_model_parsers``) pick the
reasoning and tool-call parsers from the model. Muse Spark Open and Ergo also
get the engine's xgrammar backend (``--grammar-backend xgrammar``), so
forced tool calls and JSON answers
work out of the box; an explicit flag always wins, and the xgrammar default
steps aside when the engine argv selects tree drafting, which rejects every
non-``none`` grammar backend.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import dataclasses
import json
import logging
import os
import re
import signal
import socket
import sys
from pathlib import Path

from tokenspeed_kernel.platform import current_platform

from tokenspeed.cli._argsplit import OrchestratorOpts, split_argv, split_headless_argv
from tokenspeed.cli._logo import print_logo
from tokenspeed.cli._logprefix import ENGINE_TAG, GATEWAY_TAG, tag_stream
from tokenspeed.cli._proc import (
    ZMQ_LOOPBACK_HOST,
    engine_argv,
    spawn_engine,
    spawn_gateway,
    terminate_then_kill,
    wait_http_ready,
    zmq_handshake_port,
    zmq_socket_dir,
)
from tokenspeed.runtime.grammar.reasoning_structural_tag import (
    extract_tokenizer_default_template,
    hy4_template_think_markers,
    hy4_think_markers_from_vocab,
    resolve_chat_template_text,
)
from tokenspeed.runtime.utils.launcher import _ephemeral_port_range, detect_topology
from tokenspeed.runtime.utils.network import get_free_port, join_host_port
from tokenspeed.runtime.utils.process import kill_process_tree
from tokenspeed.runtime.utils.startup_timing import startup_phase

logger = logging.getLogger(__name__)

DEFAULT_GATEWAY_HOST = "0.0.0.0"
DEFAULT_GATEWAY_PORT = 8000
DEFAULT_REASONING_PARSER = "passthrough"
DEEPSEEK_V41_REASONING_PARSER = "deepseek_v41"
GLM_REASONING_PARSER = "glm45"
GLM_TOOL_CALL_PARSER = "glm47_moe"
HY4_REASONING_PARSER = "hy_v4"
HY4_TOOL_CALL_PARSER = "hy_v4"
INKLING_REASONING_PARSER = "inkling"
INKLING2_REASONING_PARSER = "inkling2"
INKLING_TOOL_CALL_PARSER = "inkling"
# smg's inkling2 table: the model opens its own turn after a closed prompt.
INKLING2_TOOL_CALL_PARSER = "inkling2"
INKLING_ATTENTION_BACKEND = "fa4"
KIMI_K3_REASONING_PARSER = "kimi_k3"
KIMI_K3_TOOL_CALL_PARSER = "kimi_k3"
DEFAULT_SMG_LOG_LEVEL = "warn"
# smg routing policy for ``ts serve``. Distinct from DEFAULT_REASONING_PARSER,
# which happens to share the "passthrough" string but configures an unrelated
# flag (--reasoning-parser).
DEFAULT_SMG_POLICY = "passthrough"
# smg routing policy for ``ts serve`` when the engine has several attention-DP
# ranks, each of which the gateway registers as a worker of its own.
DEFAULT_SMG_ATTN_DP_POLICY = "round_robin"
# smg reliability and background load-monitoring knobs we always want disabled
# when launched under ts serve. These are tokenspeed-internal defaults: not
# surfaced via the ts CLI, not routed through split_argv. This is independent
# from the routing policy below: disabling load monitoring stops smg's
# background engine-load polling.
_DEFAULT_SMG_DISABLE_FLAGS = (
    "--disable-circuit-breaker",
    "--disable-retries",
    "--disable-load-monitoring",
)


def _check_serve_extra_installed() -> None:
    import importlib.util

    if importlib.util.find_spec("smg") is None:
        sys.stderr.write(
            "ts serve requires the bundled gateway package, normally installed\n"
            "as part of `tokenspeed`. Reinstall tokenspeed to restore it:\n\n"
            "    pip install --force-reinstall --no-deps tokenspeed\n\n"
            "or install it explicitly:\n\n"
            "    pip install tokenspeed-smg\n\n"
            "Missing: tokenspeed-smg\n"
        )
        sys.exit(1)


def _get_from_args(
    args: list[str], flag: str, default: str | None = None
) -> str | None:
    """Return the value following ``flag`` in a split argv.

    The argv MUST be in canonical ``[--flag, value, ...]`` form as produced by
    ``split_argv``; equals-form (``--port=8000``) is not handled here.

    Args:
        args: Engine- or gateway-side argv.
        flag: Long-form flag to look up, including the leading dashes.
        default: Returned when the flag is absent or is the final token.

    Returns:
        The value following the last occurrence of ``flag``, else ``default``.
        Last-wins matches argparse, so a wrapper can append a flag to override
        one already in the argv.
    """
    try:
        index = len(args) - 1 - args[::-1].index(flag)
    except ValueError:
        return default
    if index + 1 >= len(args):
        return default
    return args[index + 1]


def _drop_from_args(args: list[str], flag: str) -> list[str]:
    """Return a copy of the argv with every ``flag value`` pair removed.

    Same canonical-form assumption as ``_get_from_args``: only space-separated
    pairs are handled.
    """
    out: list[str] = []
    skip_next = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if arg == flag:
            skip_next = True
            continue
        out.append(arg)
    return out


def _gateway_args_with_default_port(gateway_args: list[str]) -> list[str]:
    if "--port" in gateway_args:
        return gateway_args
    return [*gateway_args, "--port", str(DEFAULT_GATEWAY_PORT)]


def _gateway_args_with_default_reasoning_parser(
    gateway_args: list[str], tokenizer: str | None = None
) -> list[str]:
    """Select the tokenizer template or fall back to plain text for unknown models."""
    if (
        "--reasoning-parser" in gateway_args
        or _get_from_args(gateway_args, "--tool-call-parser") == "hf"
    ):
        return gateway_args
    if "--tool-call-parser" not in gateway_args and _declares_response_template(
        tokenizer
    ):
        if "--parser" in gateway_args:
            return gateway_args
        sys.stdout.write(
            f"ts serve: {tokenizer} declares a response_template; the gateway "
            "selects it with hf reasoning/tool parsers\n"
        )
        return [
            *gateway_args,
            "--parser",
            "symphony",
            "--reasoning-parser",
            "hf",
            "--tool-call-parser",
            "hf",
        ]
    return [*gateway_args, "--reasoning-parser", DEFAULT_REASONING_PARSER]


# SMG 1.18 accepts only Symphony format names. Keep the engine's names for
# reasoning grammars and translate only the gateway's parser selectors.
_SMG_PARSER_NAMES = {
    "base": "qwen3",  # Generic <think> blocks for unregistered checkpoints.
    "deepseek_r1": "deepseek_v3",
    "deepseek_v31": "deepseek_v3.1",
    "deepseek_v41": "deepseek_v4.1",
    "glm45": "glm",
    "glm45_moe": "glm4",
    "glm47_moe": "glm",
    "hy_v4": "hy4",
    "kimi_k25": "kimi_k2",
    "kimik2": "kimi_k2",
    "longcat_xml": "longcat",
    "minimax": "minimax_m3",
    "muse": "muse_spark",
    "passthrough": "plain",
    "qwen": "qwen3",
    "qwen3_thinking": "qwen3",
    "qwen_coder": "qwen3_tagged",
    "qwen_xml": "qwen3_tagged",
}


def _smg_parser_args(gateway_args: list[str]) -> list[str]:
    """Convert split_argv's canonical flag/value pairs to SMG launch arguments."""
    hy4_reasoning_format = _resolve_hy4_gateway_reasoning_format(gateway_args)
    result = []
    args = iter(gateway_args)
    for arg in args:
        if arg == "--parser":
            if next(args, None) != "symphony":
                raise ServeConfigError(
                    "the bundled gateway supports only --parser symphony"
                )
            continue
        result.append(arg)
        if arg in ("--reasoning-parser", "--tool-call-parser"):
            name = next(args, None)
            if name is not None:
                lowered = name.lower()
                if arg == "--reasoning-parser" and lowered in {"hy_v4", "hy4"}:
                    result.append(hy4_reasoning_format)
                elif lowered == "hy4":
                    result.append("hy4")
                else:
                    result.append(_SMG_PARSER_NAMES.get(lowered, name))
    return result


def _operator_policy(gateway_args: list[str]) -> str | None:
    """The operator's explicit ``--policy`` value (last-wins), or None.

    Call before ``_gateway_args_with_default_policy`` injects a default.
    """
    policy = None
    for i, arg in enumerate(gateway_args):
        if arg == "--policy" and i + 1 < len(gateway_args):
            policy = gateway_args[i + 1]
        elif arg.startswith("--policy="):
            policy = arg.split("=", 1)[1]
    return policy


def _gateway_args_with_smg_disable_defaults(gateway_args: list[str]) -> list[str]:
    """Append smg reliability and background-monitor disable switches when absent.

    ``--policy cache_aware`` keeps load monitoring: its imbalance/overload
    triggers feed on the worker load monitor.

    Health checks stay on: on the direct ZMQ lane the probe is a local
    liveness check, the path that reconnects a restarted engine, and the
    gateway keeps it on whatever it is told.
    """
    keep_load_monitoring = _operator_policy(gateway_args) == "cache_aware"
    result = list(gateway_args)
    for flag in _DEFAULT_SMG_DISABLE_FLAGS:
        if flag == "--disable-load-monitoring" and keep_load_monitoring:
            continue
        if flag not in result:
            result.append(flag)
    return result


def _gateway_args_with_default_policy(
    gateway_args: list[str], attn_dp_size: int
) -> list[str]:
    """The gateway argv with a routing policy: the operator's ``--policy`` if
    given, else ``passthrough``, or ``round_robin`` when ``attn_dp_size`` > 1.

    ``ts serve`` fronts one engine, so smg's binary default (``cache_aware``)
    is pure overhead here: it runs the load-aware worker monitor and subscribes
    to the engine's KV events. Separately, ``--disable-load-monitoring`` turns
    off smg's background engine-load polling.

    The gateway registers each attention-DP rank as a worker of its own, so the
    policy picks the rank of every request. With one rank, ``passthrough``
    (smg#1797) forwards every request to the engine's one worker. With several,
    ``passthrough`` would send every request to the first rank until it
    overloads, so the default is ``round_robin``, which spreads requests evenly
    over the ranks.

    NOTE: ``--policy`` is whitelisted by smg's clap ``value_parser`` — a gateway
    that predates smg#1797 rejects ``passthrough`` and fails to start. This
    injection therefore requires a bundled ``tokenspeed-smg`` that ships smg#1797;
    the pin in ``python/pyproject.toml`` must be bumped to such a release in
    lockstep with this default.
    """
    if _operator_policy(gateway_args) is not None:
        return gateway_args
    policy = DEFAULT_SMG_ATTN_DP_POLICY if attn_dp_size > 1 else DEFAULT_SMG_POLICY
    return [*gateway_args, "--policy", policy]


_TOKENIZER_CACHE_FLAGS = (
    "--tokenizer-cache-enable-l0",
    "--tokenizer-cache-enable-l1",
)


def _gateway_args_with_default_tokenizer_cache(gateway_args: list[str]) -> list[str]:
    """Default smg tokenizer caches (L0 + L1) ON for gateway-fronted launches.

    For agentic / chat-completions traffic with a shared system prompt + history,
    L1 prefix-caching at special-token boundaries cuts TTFT by ~30% (verified
    end-to-end on mm25). smg's own clap defaults leave both layers OFF.

    Opt-out: operators can pass ``--no-tokenizer-cache-enable-l0`` and/or
    ``--no-tokenizer-cache-enable-l1`` to ``ts serve``. The ``--no-`` form is
    intercepted here (smg's clap doesn't accept it natively) and prevents the
    positive injection for that layer.
    """
    result = list(gateway_args)
    for flag in _TOKENIZER_CACHE_FLAGS:
        no_flag = "--no-" + flag[2:]
        if no_flag in result:
            # Operator opted out: strip the --no- marker (smg rejects it)
            # and skip the positive injection for this layer.
            while no_flag in result:
                result.remove(no_flag)
            continue
        if flag not in result:
            result.append(flag)
    return result


def _gateway_args_with_default_log_level(gateway_args: list[str]) -> list[str]:
    if "--log-level" in gateway_args:
        return gateway_args
    return [*gateway_args, "--log-level", DEFAULT_SMG_LOG_LEVEL]


_FREE_PORT_MAX_ATTEMPTS = 5


def _free_port_avoiding_ephemeral_range() -> int:
    """Allocate a free TCP port, retrying one that falls in the ephemeral range.

    ``get_free_port()`` samples via ``bind(("", 0))``, which the kernel
    satisfies from the very same ephemeral range it uses to auto-assign
    *source* ports to outbound connections (health probes, HF Hub
    downloads, ...). The gap between that sample and the freshly spawned
    smg subprocess actually binding it is real (process spawn + Python/PyO3
    import + router construction), and on a host running several
    ``ts serve`` replicas at once — each doing its own outbound networking —
    an unrelated connection can grab that exact port first. smg's Rust
    listeners don't set ``SO_REUSEADDR``, so the late bind then fails with
    ``AddrInUse``, and because a dead listener aborts the whole
    ``router.start()`` call, this is fatal to the gateway regardless of
    which listener (main port, Prometheus, ...) lost the race.

    Retrying a handful of times against a *known* ephemeral range keeps the
    returned port out of it; on hosts where the range can't be read (e.g.
    non-Linux), this degrades to a plain ``get_free_port()`` call.
    """
    ephemeral = _ephemeral_port_range()
    port = get_free_port()
    if ephemeral is None:
        return port
    low, high = ephemeral
    for _ in range(_FREE_PORT_MAX_ATTEMPTS - 1):
        if not (low <= port <= high):
            return port
        port = get_free_port()
    return port


def _gateway_args_with_default_prometheus_host(
    gateway_args: list[str], user_host: str
) -> list[str]:
    if "--prometheus-host" in gateway_args or any(
        arg.startswith("--prometheus-host=") for arg in gateway_args
    ):
        return gateway_args
    return [*gateway_args, "--prometheus-host", user_host]


def _gateway_args_with_default_prometheus_port(gateway_args: list[str]) -> list[str]:
    """Bind the smg Prometheus exporter to a freshly allocated free port.

    smg's own default (``29000``) — and any *fixed* port — collides when
    multiple ``ts serve`` instances share a host, or when a previous run
    left the port in ``TIME_WAIT`` (smg binds without ``SO_REUSEADDR``, so
    the bind panics with ``AddrInUse`` even though no process holds it).
    A dead metrics server makes the gateway exit during startup, the
    tokenizer registration job never runs, and the first request surfaces
    ``tokenizer_not_found`` / ``no worker available``. Allocating a fresh
    free port per launch (like the engine port) avoids stale collisions, but
    only if it happens right before ``spawn_gateway``: a port picked earlier
    sits unreserved meanwhile, and the kernel can hand it to any outbound
    connection (a tokenizer prewarm, readiness probes) as an ephemeral
    source port, failing the gateway bind. Callers that need a stable scrape
    target can still pass an explicit ``--prometheus-port``.

    The port itself is drawn via ``_free_port_avoiding_ephemeral_range()``
    rather than a bare ``get_free_port()``: even allocated "right before"
    spawn, a candidate sampled from the ephemeral range can still be raced
    away by an unrelated outbound connection during subprocess startup —
    see that helper's docstring.
    """
    if "--prometheus-port" in gateway_args:
        return gateway_args
    return [
        *gateway_args,
        "--prometheus-port",
        str(_free_port_avoiding_ephemeral_range()),
    ]


def _load_model_config(model_id: str | None, filename: str = "config.json") -> dict:
    """Best-effort read of ``<model_id>/<filename>`` (empty dict on any miss)."""
    if not model_id:
        return {}
    config_path = Path(model_id) / filename
    if not config_path.is_file():
        return {}
    try:
        with config_path.open() as f:
            config = json.load(f)
    except (OSError, ValueError):
        return {}
    return config if isinstance(config, dict) else {}


def _template_tokenizer(gateway_args: list[str]) -> str | None:
    """The tokenizer whose ``response_template`` the gateway uses: its
    ``--tokenizer-path`` (the engine's ``--tokenizer``, see
    ``_gateway_args_with_engine_identity``), else its ``--model``."""
    return _get_from_args(gateway_args, "--tokenizer-path") or _get_from_args(
        gateway_args, "--model"
    )


def _gateway_args_with_forward_reload(
    engine_args: list[str], gateway_args: list[str]
) -> list[str]:
    """Serve the RL control routes that carry reload_forward when the engine enables it."""
    if "--allow-reload-forward" in engine_args and "--enable-rl" not in gateway_args:
        return [*gateway_args, "--enable-rl"]
    return gateway_args


def _gateway_args_with_engine_identity(
    engine_args: list[str], gateway_args: list[str]
) -> list[str]:
    """Name the engine's model to the gateway as the engine names it.

    Over the direct ZMQ lane the engine reports no model card: the gateway's
    worker is its ``--model``, the model id and the tokenizer source. The
    engine's ``--served-model-name`` becomes a model alias of it, and the
    engine's ``--tokenizer`` the gateway's tokenizer unless the operator gave
    the gateway its own ``--tokenizer-path``.
    """
    result = list(gateway_args)
    model = _get_from_args(gateway_args, "--model")
    served = _get_from_args(engine_args, "--served-model-name")
    if served is not None and model is not None and served != model:
        result.extend(["--model-alias", f"{served}={model}"])
    tokenizer = _get_from_args(engine_args, "--tokenizer")
    if tokenizer is not None and "--tokenizer-path" not in gateway_args:
        result.extend(["--tokenizer-path", tokenizer])
    return result


_HY4_TOOL_OPEN_RE = re.compile(r"<tool_calls(:[^\s>]+)?>")
_HY4_HYTK_RE = re.compile(r"\{%-?\s*set\s+HYTK\s*=\s*(['\"])([^'\"]*)\1\s*-?%\}")


def _resolve_tokenizer_dir(tokenizer: str | None) -> str | None:
    if not tokenizer:
        return None
    if os.path.isdir(tokenizer):
        return tokenizer
    try:
        from huggingface_hub import try_to_load_from_cache

        for filename in ("tokenizer_config.json", "tokenizer.json"):
            cached = try_to_load_from_cache(tokenizer, filename)
            if isinstance(cached, str):
                return os.path.dirname(cached)
    except Exception:  # noqa: BLE001 - missing package, invalid repo id
        return None
    return None


def _declares_response_template(tokenizer: str | None) -> bool:
    """Whether ``tokenizer``'s ``tokenizer_config.json`` sets ``response_template``.

    smg would read the same key, and only for a ``tokenizer.json`` tokenizer (not
    tiktoken), so the file must sit beside the config. A template is an
    object; any other value is refused by smg and counts as none here. A Hub
    id is looked up in the local HF cache only, never downloaded here
    (``run_smg_from_args`` prewarms the cache first); any miss counts as no
    template.
    """
    tokenizer_dir = _resolve_tokenizer_dir(tokenizer)
    if tokenizer_dir is None or not os.path.isfile(
        os.path.join(tokenizer_dir, "tokenizer.json")
    ):
        return False
    config = _load_model_config(tokenizer_dir, "tokenizer_config.json")
    return isinstance(config.get("response_template"), dict)


def _hy4_template_tool_suffix(template: str) -> str | None:
    suffixes = {m.group(1) or "" for m in _HY4_TOOL_OPEN_RE.finditer(template)}
    if len(suffixes) == 1:
        return next(iter(suffixes))
    hytk_values = {m.group(2) for m in _HY4_HYTK_RE.finditer(template)}
    if len(hytk_values) == 1:
        return next(iter(hytk_values))
    return None


_DEFAULT_THINKING_OFF_STRINGS = (
    "set thinking = false",
    "set thinking=false",
    "set enable_thinking = false",
    "set enable_thinking=false",
)
_DEFAULT_THINKING_OFF_COMPACT = (
    "setenable_thinking=enable_thinking|default(false)",
    "setthinking=thinking|default(false)",
)
_GENERATION_TAG_RE = re.compile(r"\{%[+-]?\s*(?:end)?generation\s*[+-]?%\}")
_THINK_LITERAL_RE = re.compile(r"</?think>")


def _jinja_code(env, tpl: str) -> str:
    """Blank non-code Jinja tokens to equal UTF-8 byte widths of ASCII spaces."""
    try:
        parts: list[str] = []
        for _lineno, token_type, value in env.lex(tpl):
            if (
                token_type in ("data", "string", "whitespace")
                or token_type.startswith("comment")
                or token_type.startswith("raw")
            ):
                parts.append(" " * len(value.encode("utf-8")))
            else:
                parts.append(value)
        return "".join(parts)
    except Exception:  # noqa: BLE001 - fall back to raw template on lex error
        return tpl


def _has_default_thinking_off_literal(code: str) -> bool:
    if any(s in code for s in _DEFAULT_THINKING_OFF_STRINGS):
        return True
    compact = re.sub(r"\s+", "", code)
    return any(s in compact for s in _DEFAULT_THINKING_OFF_COMPACT)


def _mentions_thinking_variable(code: str) -> bool:
    needle = "thinking"
    start = 0
    while (idx := code.find(needle, start)) != -1:
        start = idx + len(needle)
        before = code[:idx]
        if before and (before[-1].isalnum() or before[-1] == "_"):
            continue
        after = code[start:]
        if (
            after.startswith(" is ")
            or after.startswith(" ==")
            or (before.endswith(("if ", "set ")) and after.startswith(" "))
        ):
            return True
    return False


def _extract_config_chat_templates(config: dict) -> tuple[str | None, str | None]:
    """Extract ``(default_template, tool_use_template)`` from ``tokenizer_config.json``.

    Matches SMG's on-disk ``ConfigChatTemplates::read``: only a non-empty string
    or named list entries ``"default"`` and ``"tool_use"`` are recognized; any
    other list entry name or dictionary object counts as no config template.
    """
    cfg_tpl = config.get("chat_template")
    if isinstance(cfg_tpl, str) and cfg_tpl:
        return cfg_tpl, None
    if isinstance(cfg_tpl, list):
        default_tpl: str | None = None
        tool_use_tpl: str | None = None
        for entry in cfg_tpl:
            if (
                isinstance(entry, dict)
                and isinstance(entry.get("template"), str)
                and entry["template"]
            ):
                name = entry.get("name")
                if name == "default":
                    default_tpl = entry["template"]
                elif name == "tool_use":
                    tool_use_tpl = entry["template"]
        return default_tpl, tool_use_tpl
    return None, None


def _raise_jinja_template_exception(message: str = "") -> str:
    raise RuntimeError(message)


def _passthrough_jinja_filter(value, *_args, **_kwargs):
    return value


def _expr_references_add_gen_prompt(node) -> bool:
    """Match SMG 1.18's ``expr_references_var(expr, 'add_generation_prompt')``."""
    import jinja2.nodes

    if isinstance(node, jinja2.nodes.Name):
        return node.name == "add_generation_prompt"
    if isinstance(node, jinja2.nodes.UnaryExpr):
        return _expr_references_add_gen_prompt(node.node)
    if isinstance(node, jinja2.nodes.BinExpr):
        return _expr_references_add_gen_prompt(
            node.left
        ) or _expr_references_add_gen_prompt(node.right)
    if isinstance(node, jinja2.nodes.Concat):
        return any(_expr_references_add_gen_prompt(child) for child in node.nodes)
    if isinstance(node, jinja2.nodes.Compare):
        return _expr_references_add_gen_prompt(node.expr) or any(
            _expr_references_add_gen_prompt(op.expr) for op in node.ops
        )
    if isinstance(node, jinja2.nodes.Test):
        return _expr_references_add_gen_prompt(node.node)
    return False


def _generation_prompt_truth(node) -> bool | None:
    """Match SMG 1.18's ``generation_prompt_truth(expr)``."""
    import jinja2.nodes

    if isinstance(node, jinja2.nodes.Name) and node.name == "add_generation_prompt":
        return True
    if isinstance(node, jinja2.nodes.Not):
        inner = _generation_prompt_truth(node.node)
        return (not inner) if inner is not None else None
    if isinstance(node, jinja2.nodes.Test):
        inner = _generation_prompt_truth(node.node)
        if inner is not None:
            if node.name == "defined":
                return True
            if node.name in ("undefined", "none"):
                return False
            if node.name == "true":
                return inner
            if node.name == "false":
                return not inner
        return None
    if isinstance(node, jinja2.nodes.Compare) and len(node.ops) == 1:
        op = node.ops[0]
        if op.op in ("eq", "ne"):
            sub_expr = None
            bool_val: bool | None = None
            if isinstance(op.expr, jinja2.nodes.Const) and isinstance(
                op.expr.value, bool
            ):
                sub_expr = node.expr
                bool_val = op.expr.value
            elif isinstance(node.expr, jinja2.nodes.Const) and isinstance(
                node.expr.value, bool
            ):
                sub_expr = op.expr
                bool_val = node.expr.value
            if sub_expr is not None and bool_val is not None:
                inner = _generation_prompt_truth(sub_expr)
                if inner is not None:
                    same = (op.op == "eq" and bool_val) or (
                        op.op == "ne" and not bool_val
                    )
                    return inner if same else (not inner)
        return None
    if isinstance(node, jinja2.nodes.And):
        left = _generation_prompt_truth(node.left)
        right = _generation_prompt_truth(node.right)
        if left is False or right is False:
            return False
        if left is True and right is True:
            return True
        return None
    if isinstance(node, jinja2.nodes.Or):
        left = _generation_prompt_truth(node.left)
        right = _generation_prompt_truth(node.right)
        if left is True or right is True:
            return True
        if left is False and right is False:
            return False
        return None
    return None


def _if_branches(stmt):
    """Normalize Jinja2's flat ``elif_`` list into minijinja's ``(test, true_body, false_body)``."""
    import jinja2.nodes

    if stmt.elif_:
        first_elif = stmt.elif_[0]
        nested = jinja2.nodes.If(
            first_elif.test,
            first_elif.body,
            stmt.elif_[1:],
            stmt.else_,
        )
        return stmt.test, stmt.body, [nested]
    return stmt.test, stmt.body, list(stmt.else_)


def _detect_ast_prefill_think(ast) -> tuple[bool, bool]:
    """Match SMG 1.18's ``ThinkDetector::walk_stmt`` for literal ``<think>`` / ``</think>``."""
    import jinja2.nodes

    def _stmt_literals(stmt) -> list[str]:
        if isinstance(stmt, jinja2.nodes.TemplateData):
            return [stmt.data]
        if isinstance(stmt, jinja2.nodes.Output):
            out: list[str] = []
            for expr in stmt.nodes:
                if isinstance(expr, jinja2.nodes.TemplateData):
                    out.append(expr.data)
                elif isinstance(expr, jinja2.nodes.Const) and isinstance(
                    expr.value, str
                ):
                    out.append(expr.value)
            return out
        return []

    def _subtree_has_think(stmts) -> bool:
        for stmt in stmts:
            for text in _stmt_literals(stmt):
                if "<think>" in text:
                    return True
            if isinstance(stmt, jinja2.nodes.If):
                _, true_body, false_body = _if_branches(stmt)
                if _subtree_has_think(true_body) or _subtree_has_think(false_body):
                    return True
        return False

    def _think_block_open_after(stmts, is_open: bool) -> bool:
        cur = is_open
        for stmt in stmts:
            for text in _stmt_literals(stmt):
                for match in _THINK_LITERAL_RE.finditer(text):
                    cur = match.group(0) == "<think>"
            if isinstance(stmt, jinja2.nodes.If):
                _, true_body, false_body = _if_branches(stmt)
                cur = _think_block_open_after(
                    true_body, cur
                ) or _think_block_open_after(false_body, cur)
        return cur

    think_in_prefill = False
    prefill_opens_think_block = False

    def _walk_stmts(stmts) -> None:
        nonlocal think_in_prefill, prefill_opens_think_block
        for stmt in stmts:
            if isinstance(stmt, jinja2.nodes.For):
                _walk_stmts(stmt.body)
            elif isinstance(stmt, jinja2.nodes.If):
                test, true_body, false_body = _if_branches(stmt)
                if _expr_references_add_gen_prompt(test):
                    if _subtree_has_think(true_body):
                        think_in_prefill = True
                    truth = _generation_prompt_truth(test)
                    if truth is True:
                        prefill_opens_think_block = _think_block_open_after(
                            true_body, prefill_opens_think_block
                        )
                    elif truth is False:
                        prefill_opens_think_block = _think_block_open_after(
                            false_body, prefill_opens_think_block
                        )
                    else:
                        prefill_opens_think_block = _think_block_open_after(
                            true_body, prefill_opens_think_block
                        ) or _think_block_open_after(
                            false_body, prefill_opens_think_block
                        )
                _walk_stmts(true_body)
                _walk_stmts(false_body)

    _walk_stmts(ast.body)
    return think_in_prefill, prefill_opens_think_block


def _smg_template_prep_state(env, tpl: str) -> tuple[tuple, bool]:
    import jinja2.meta
    import jinja2.nodes

    cleaned_tpl = _GENERATION_TAG_RE.sub("", tpl)
    ast = env.parse(cleaned_tpl)
    for filter_node in ast.find_all(jinja2.nodes.Filter):
        if filter_node.name not in env.filters:
            env.filters[filter_node.name] = _passthrough_jinja_filter
    _ = jinja2.meta.find_undeclared_variables(ast)
    compiled = env.from_string(ast)

    probe_msgs = [{"role": "user", "content": "Hello"}]
    base_ctx = {"bos_token": "", "eos_token": ""}

    def _render_probe(**extra) -> str | None:
        try:
            return compiled.render(messages=probe_msgs, **base_ctx, **extra)
        except Exception:  # noqa: BLE001 - probe fallback
            return None

    code_tpl = _jinja_code(env, cleaned_tpl)
    has_boolean_switch = (
        "enable_thinking" in cleaned_tpl or _mentions_thinking_variable(code_tpl)
    )
    boolean_text_default = (
        not _has_default_thinking_off_literal(cleaned_tpl)
        if has_boolean_switch
        else True
    )

    text_key: str | None = None
    text_default: bool = True
    if (
        "think_begin_token" in cleaned_tpl
        and "no_think" in cleaned_tpl
        and "reasoning_effort" in cleaned_tpl
    ):
        text_key = "reasoning_effort"
        text_default = True
    elif (
        "thinking_mode ==" in cleaned_tpl
        or "if thinking_mode" in cleaned_tpl
        or "thinking_mode is defined" in cleaned_tpl
    ):
        text_key = "thinking_mode"
        text_default = False
    elif "enable_thinking" in cleaned_tpl:
        text_key = "enable_thinking"
        text_default = boolean_text_default
    elif _mentions_thinking_variable(code_tpl):
        text_key = "thinking"
        text_default = boolean_text_default

    thinking_key: str | None = None
    enable_thinking_alias = False
    thinking_mode_words = False
    toggle_default: bool | None = None

    if text_key == "reasoning_effort":
        thinking_key = "reasoning_effort"
        out_def = _render_probe(add_generation_prompt=True)
        out_on = _render_probe(add_generation_prompt=True, reasoning_effort="high")
        out_off = _render_probe(add_generation_prompt=True, reasoning_effort="no_think")
        if (
            out_def is not None
            and out_on is not None
            and out_off is not None
            and out_on != out_off
        ):
            if out_def == out_off:
                toggle_default = False
            elif out_def == out_on:
                toggle_default = True
        if toggle_default is None:
            toggle_default = text_default
    elif text_key is not None:
        kept_thinking_mode = False
        if text_key == "thinking_mode":
            tm_on = _render_probe(add_generation_prompt=True, thinking_mode="enabled")
            tm_off = _render_probe(add_generation_prompt=True, thinking_mode="disabled")
            if tm_on is not None and tm_off is not None and tm_on != tm_off:
                kept_thinking_mode = True
                thinking_key = "thinking_mode"
                thinking_mode_words = False
                out_def = _render_probe(add_generation_prompt=True)
                toggle_default = (out_def == tm_on) if out_def is not None else False

        if not kept_thinking_mode:
            et_on = _render_probe(add_generation_prompt=True, enable_thinking=True)
            et_off = _render_probe(add_generation_prompt=True, enable_thinking=False)
            et_works = et_on is not None and et_off is not None and et_on != et_off

            th_on = _render_probe(add_generation_prompt=True, thinking=True)
            th_off = _render_probe(add_generation_prompt=True, thinking=False)
            th_works = th_on is not None and th_off is not None and th_on != th_off

            check_mode_words = False
            if et_works and th_works:
                th_true_et_false = _render_probe(
                    add_generation_prompt=True, thinking=True, enable_thinking=False
                )
                th_false_et_true = _render_probe(
                    add_generation_prompt=True, thinking=False, enable_thinking=True
                )
                if th_true_et_false == th_on and th_false_et_true == th_off:
                    thinking_key = "thinking"
                    enable_thinking_alias = True
                    check_mode_words = True
                elif th_true_et_false == et_off and th_false_et_true == et_on:
                    thinking_key = "enable_thinking"
                    enable_thinking_alias = False
                    check_mode_words = True
                else:
                    thinking_key = text_key
                    enable_thinking_alias = False
                    check_mode_words = False
            elif et_works:
                thinking_key = "enable_thinking"
                check_mode_words = True
            elif th_works:
                thinking_key = "thinking"
                check_mode_words = True
            else:
                thinking_key = text_key

            if thinking_key in ("enable_thinking", "thinking"):
                k_on, k_off = (
                    (et_on, et_off)
                    if thinking_key == "enable_thinking"
                    else (th_on, th_off)
                )
                if (
                    check_mode_words
                    and k_on is not None
                    and k_off is not None
                    and k_on != k_off
                ):
                    ov_off = _render_probe(
                        add_generation_prompt=True,
                        **{thinking_key: True, "thinking_mode": "chat"},
                    )
                    ov_on = _render_probe(
                        add_generation_prompt=True,
                        **{thinking_key: False, "thinking_mode": "thinking"},
                    )
                    thinking_mode_words = (ov_off == k_off) and (ov_on == k_on)

                out_def = _render_probe(add_generation_prompt=True)
                if (
                    out_def is not None
                    and k_on is not None
                    and k_off is not None
                    and k_on != k_off
                ):
                    if out_def == k_off:
                        toggle_default = False
                    elif out_def == k_on:
                        toggle_default = True
                if toggle_default is None:
                    toggle_default = boolean_text_default
            else:
                thinking_mode_words = False
                toggle_default = False

    think_in_prefill, prefill_opens_think_block = _detect_ast_prefill_think(ast)

    def _history_tool_messages(args_val) -> list[dict]:
        return [
            {"role": "user", "content": "probe"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "probe", "arguments": args_val},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_0",
                "content": "probe",
            },
        ]

    raw_tool_call_arguments = False
    try:
        compiled.render(
            messages=_history_tool_messages({"probe": 1}),
            add_generation_prompt=False,
            **base_ctx,
        )
    except Exception:  # noqa: BLE001 - check whether raw JSON string is required
        with contextlib.suppress(Exception):
            compiled.render(
                messages=_history_tool_messages('{"probe": 1}'),
                add_generation_prompt=False,
                **base_ctx,
            )
            raw_tool_call_arguments = True

    thinking_state = (
        thinking_key,
        enable_thinking_alias,
        thinking_mode_words,
        toggle_default,
        think_in_prefill,
        prefill_opens_think_block,
    )
    return thinking_state, raw_tool_call_arguments


def _smg_retains_legacy_processor_template(
    tokenizer_template: str,
    legacy_json_template: str,
    *,
    tool_use_template: str | None = None,
) -> bool:
    """Return whether SMG retains ``chat_template.json`` for tool-free requests."""
    try:
        import jinja2.sandbox
    except ImportError:
        return True

    def _new_env():
        env = jinja2.sandbox.ImmutableSandboxedEnvironment(
            extensions=["jinja2.ext.loopcontrols"]
        )
        env.globals["raise_exception"] = _raise_jinja_template_exception
        return env

    try:
        legacy_thinking, legacy_raw_args = _smg_template_prep_state(
            _new_env(), legacy_json_template
        )
    except Exception:  # noqa: BLE001 - SMG drops uncompilable legacy templates
        return False

    try:
        tok_thinking, tok_raw_args = _smg_template_prep_state(
            _new_env(), tokenizer_template
        )
        if tool_use_template is not None and tool_use_template != tokenizer_template:
            _, expected_raw_args = _smg_template_prep_state(
                _new_env(), tool_use_template
            )
        else:
            expected_raw_args = tok_raw_args
    except Exception:  # noqa: BLE001 - keep conflict check if primary analysis fails
        return True

    return legacy_thinking == tok_thinking and legacy_raw_args == expected_raw_args


@dataclasses.dataclass(frozen=True)
class _CheckpointTemplateInfo:
    vocab: set[str]
    single_tokens: set[str]
    default_template: str | None
    tool_use_template: str | None
    processor_template: str | None
    engine_template: str | None


def _load_checkpoint_vocab_and_templates(
    tokenizer_dir: str,
    *,
    inspect_templates: bool = True,
) -> _CheckpointTemplateInfo:
    vocab: set[str] = set()
    token_to_id: dict[str, int] = {}
    id_to_token: dict[int, str] = {}
    next_synth_id = 1_000_000

    tok_json_path = Path(tokenizer_dir) / "tokenizer.json"
    fast_tok = None
    if tok_json_path.is_file():
        with contextlib.suppress(Exception):
            from tokenizers import Tokenizer

            fast_tok = Tokenizer.from_file(str(tok_json_path))
        try:
            tok_json = json.loads(tok_json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            tok_json = None
        if isinstance(tok_json, dict):
            model_vocab = (tok_json.get("model") or {}).get("vocab")
            if isinstance(model_vocab, dict):
                for k, v in model_vocab.items():
                    if isinstance(k, str):
                        vocab.add(k)
                        if isinstance(v, int):
                            token_to_id[k] = v
                            id_to_token[v] = k
            elif isinstance(model_vocab, list):
                for idx, entry in enumerate(model_vocab):
                    if isinstance(entry, list) and entry and isinstance(entry[0], str):
                        tok_str = entry[0]
                        vocab.add(tok_str)
                        token_to_id[tok_str] = idx
                        id_to_token[idx] = tok_str
            for item in tok_json.get("added_tokens") or ():
                if isinstance(item, dict) and isinstance(item.get("content"), str):
                    tok_str = item["content"]
                    vocab.add(tok_str)
                    tid = item.get("id")
                    if not isinstance(tid, int):
                        tid = next_synth_id
                        next_synth_id += 1
                    token_to_id[tok_str] = tid
                    id_to_token[tid] = tok_str

    tok_cfg = _load_model_config(tokenizer_dir, "tokenizer_config.json")
    added_decoder = tok_cfg.get("added_tokens_decoder")
    decoder_tokens: set[str] = set()
    if isinstance(added_decoder, dict):
        for raw_id, item in added_decoder.items():
            if isinstance(item, dict) and isinstance(item.get("content"), str):
                tok_str = item["content"]
                vocab.add(tok_str)
                decoder_tokens.add(tok_str)
                try:
                    tid = int(raw_id)
                except (TypeError, ValueError):
                    tid = next_synth_id
                    next_synth_id += 1
                token_to_id.setdefault(tok_str, tid)
                id_to_token.setdefault(tid, tok_str)

    if fast_tok is not None:
        single_tokens = {
            tok_str
            for tok_str in vocab
            if (
                (tid := fast_tok.token_to_id(tok_str)) is not None
                and fast_tok.id_to_token(tid) == tok_str
            )
            or (
                tok_str in decoder_tokens
                and (dtid := token_to_id.get(tok_str)) is not None
                and id_to_token.get(dtid) == tok_str
            )
        }
    else:
        single_tokens = {
            tok_str
            for tok_str, tid in token_to_id.items()
            if id_to_token.get(tid) == tok_str
        }

    if not inspect_templates:
        return _CheckpointTemplateInfo(
            vocab=vocab,
            single_tokens=single_tokens,
            default_template=None,
            tool_use_template=None,
            processor_template=None,
            engine_template=None,
        )

    # Match SMG's tokenizer template precedence:
    # 1. chat_template.jinja
    # 2. tokenizer_config.json["chat_template"] (recognizing only string or
    #    named "default" / "tool_use" list entries)
    # 3. chat_template.json
    default_template: str | None = None
    tool_use_template: str | None = None
    jinja_content: str | None = None
    jinja_path = Path(tokenizer_dir) / "chat_template.jinja"
    json_tpl_path = Path(tokenizer_dir) / "chat_template.json"
    if jinja_path.is_file():
        with contextlib.suppress(OSError):
            content = jinja_path.read_text(encoding="utf-8")
            if content:
                jinja_content = content
                default_template = content
    if not default_template and not tool_use_template:
        default_template, tool_use_template = _extract_config_chat_templates(tok_cfg)

    legacy_json_template: str | None = None
    if json_tpl_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            legacy_json_template = resolve_chat_template_text(str(json_tpl_path))

    primary_template = default_template or tool_use_template
    if primary_template is None and legacy_json_template:
        default_template = legacy_json_template
        primary_template = legacy_json_template

    # Track the template AutoTokenizer loads on the engine when no explicit
    # --chat-template is passed: chat_template.jinja, else tokenizer_config.json's
    # chat_template (if present at all). AutoTokenizer never reads chat_template.json.
    raw_cfg_tpl = tok_cfg.get("chat_template")
    if jinja_content is not None:
        engine_template = jinja_content
    elif raw_cfg_tpl:
        engine_template = extract_tokenizer_default_template(raw_cfg_tpl)
    else:
        engine_template = None

    # SMG only discovers chat_template.json as a legacy processor template for
    # tool-free requests, and drops it if it fails to compile or disagrees with
    # the primary tokenizer template on thinking preparation (or with tool_use on
    # raw tool-call argument formatting when tool_use is configured).
    processor_template: str | None = None
    if (
        legacy_json_template
        and primary_template
        and legacy_json_template != primary_template
        and _smg_retains_legacy_processor_template(
            primary_template,
            legacy_json_template,
            tool_use_template=tool_use_template,
        )
    ):
        processor_template = legacy_json_template

    return _CheckpointTemplateInfo(
        vocab=vocab,
        single_tokens=single_tokens,
        default_template=default_template,
        tool_use_template=tool_use_template,
        processor_template=processor_template,
        engine_template=engine_template,
    )


def _markers_for_hy4_template(
    vocab: set[str],
    template: str | None,
    *,
    is_override: bool = False,
    default_template: str | None = None,
) -> tuple[tuple[str, str] | None, str | None]:
    think_markers: tuple[str, str] | None = None
    if is_override:
        if vocab:
            think_markers = hy4_think_markers_from_vocab(
                vocab,
                override_template=template,
                default_template=default_template,
            )
        elif template is not None:
            think_markers = hy4_template_think_markers(template)
    elif vocab:
        think_markers = hy4_think_markers_from_vocab(vocab, default_template=template)
    elif template is not None:
        think_markers = hy4_template_think_markers(template)

    tool_suffix = _hy4_template_tool_suffix(template) if template is not None else None
    if tool_suffix is None and vocab:
        if "<tool_calls:opensource>" in vocab or "<tool_call:opensource>" in vocab:
            tool_suffix = ":opensource"
        elif "<tool_calls>" in vocab:
            tool_suffix = ""
    return think_markers, tool_suffix


def _hy4_format_for_markers(
    think_markers: tuple[str, str] | None,
    tool_suffix: str | None,
    *,
    uses_hy4_reasoning: bool,
    uses_hy4_tool: bool,
    raw_tool: str,
) -> str:
    opensource_think = ("<think:opensource>", "</think:opensource>")
    if uses_hy4_tool:
        if (
            uses_hy4_reasoning
            and think_markers is not None
            and think_markers != opensource_think
        ) or (tool_suffix is not None and tool_suffix != ":opensource"):
            raise ServeConfigError(
                "bundled SMG 'hy4' format recognizes only '<think:opensource>' / "
                "'</think:opensource>' and ':opensource' tool markers, which does "
                f"not match resolved markers (reasoning={think_markers!r}, "
                f"tool_suffix={tool_suffix!r}); use a ':opensource' chat template, "
                "or pass '--tool-call-parser qwen3' when serving bare <think> "
                "output without HY4 tool markers"
            )
        return "hy4"

    if think_markers is None or think_markers == opensource_think:
        return "hy4"
    if think_markers == ("<think>", "</think>"):
        mapped_tool = _SMG_PARSER_NAMES.get(raw_tool, raw_tool) if raw_tool else ""
        if mapped_tool == "qwen3":
            return "qwen3"
        raise ServeConfigError(
            "resolved bare '<think>' / '</think>' HY4 reasoning markers require "
            "'--tool-call-parser qwen3' so the bundled SMG gateway selects the "
            f"qwen3 format table (got --tool-call-parser={raw_tool or None!r})"
        )
    raise ServeConfigError(
        f"bundled SMG gateway has no format matching HY4 reasoning markers {think_markers!r}"
    )


def _resolve_hy4_gateway_reasoning_format(gateway_args: list[str]) -> str:
    raw_reasoning = (_get_from_args(gateway_args, "--reasoning-parser") or "").lower()
    raw_tool = (_get_from_args(gateway_args, "--tool-call-parser") or "").lower()
    uses_hy4_reasoning = raw_reasoning in {"hy_v4", "hy4"}
    uses_hy4_tool = raw_tool in {"hy_v4", "hy4"}
    if not uses_hy4_reasoning and not uses_hy4_tool:
        return "hy4"

    chat_template = _get_from_args(gateway_args, "--chat-template")
    override_text: str | None = None
    if chat_template is not None:
        try:
            override_text = resolve_chat_template_text(chat_template)
        except (OSError, ValueError) as exc:
            raise ServeConfigError(str(exc)) from exc

    tokenizer_dir = _resolve_tokenizer_dir(_template_tokenizer(gateway_args))
    info = (
        _load_checkpoint_vocab_and_templates(
            tokenizer_dir,
            inspect_templates=override_text is None,
        )
        if tokenizer_dir is not None
        else _CheckpointTemplateInfo(
            vocab=set(),
            single_tokens=set(),
            default_template=None,
            tool_use_template=None,
            processor_template=None,
            engine_template=None,
        )
    )

    if override_text is not None:
        think_markers, tool_suffix = _markers_for_hy4_template(
            info.vocab,
            override_text,
            is_override=True,
        )
        if (
            uses_hy4_reasoning
            and info.single_tokens
            and think_markers is not None
            and (
                think_markers[0] not in info.single_tokens
                or think_markers[1] not in info.single_tokens
            )
        ):
            raise ServeConfigError(
                f"HY4 --chat-template override resolved reasoning markers {think_markers!r} "
                "that do not round-trip to single token IDs in the checkpoint vocabulary"
            )
        return _hy4_format_for_markers(
            think_markers,
            tool_suffix,
            uses_hy4_reasoning=uses_hy4_reasoning,
            uses_hy4_tool=uses_hy4_tool,
            raw_tool=raw_tool,
        )

    primary_template = info.default_template or info.tool_use_template
    no_tools_template = (
        info.processor_template
        if info.processor_template is not None
        else primary_template
    )
    with_tools_template = (
        info.tool_use_template
        if info.tool_use_template is not None
        else primary_template
    )
    no_tools_think, _ = _markers_for_hy4_template(info.vocab, no_tools_template)
    tools_think, tool_suffix = _markers_for_hy4_template(
        info.vocab, with_tools_template
    )
    engine_think, _ = _markers_for_hy4_template(info.vocab, info.engine_template)
    if uses_hy4_reasoning and no_tools_think != tools_think:
        raise ServeConfigError(
            "checkpoint chat templates for tool-free and tool-enabled requests "
            f"resolve conflicting HY4 reasoning markers ({no_tools_think!r} vs "
            f"{tools_think!r}); pass an explicit compatible '--chat-template' "
            "override to select a single format"
        )
    if uses_hy4_reasoning and engine_think != tools_think:
        raise ServeConfigError(
            "checkpoint default chat template resolves HY4 reasoning markers "
            f"{engine_think!r} on the engine while the gateway's active "
            f"templates resolve {tools_think!r}; pass an explicit compatible "
            "'--chat-template' override to keep engine and gateway aligned"
        )
    if (
        uses_hy4_reasoning
        and info.single_tokens
        and tools_think is not None
        and (
            tools_think[0] not in info.single_tokens
            or tools_think[1] not in info.single_tokens
        )
    ):
        raise ServeConfigError(
            f"HY4 chat template resolved reasoning markers {tools_think!r} "
            "that do not round-trip to single token IDs in the checkpoint vocabulary"
        )

    return _hy4_format_for_markers(
        tools_think,
        tool_suffix,
        uses_hy4_reasoning=uses_hy4_reasoning,
        uses_hy4_tool=uses_hy4_tool,
        raw_tool=raw_tool,
    )


def _is_deepseek_v41_model(model_id: str | None) -> bool:
    if not model_id:
        return False
    config = _load_model_config(model_id)
    if config.get("model_type") in {"deepseek_v41", "deepseek_v41_text"} or (
        "DeepseekV41ForCausalLM" in (config.get("architectures") or [])
    ):
        return True
    return (
        re.search(r"deepseek[-_]?v4[._-]?1(?:[-_/]|$)", model_id, re.IGNORECASE)
        is not None
    )


def _is_glm_dsa_model(model_id: str | None) -> bool:
    if not model_id:
        return False
    normalized = model_id.lower().replace("_", "-")
    if "glm-5" in normalized or "glm5" in normalized.replace("-", ""):
        return True
    config = _load_model_config(model_id)
    architectures = config.get("architectures") or []
    return config.get("model_type") == "glm_moe_dsa" or any(
        arch in {"GlmMoeDsaForCausalLM", "GlmMoeDsaForCausalLMNextN"}
        for arch in architectures
    )


def _is_inkling_model(model_id: str | None) -> bool:
    if not model_id:
        return False
    normalized = model_id.lower().replace("_", "-").rstrip("/")
    if "inkling" in normalized:
        return True
    config = _load_model_config(model_id)
    architectures = config.get("architectures") or []
    return (
        config.get("model_type") in {"inkling_mm_model", "inkling2", "inkling2_loop"}
        or "InklingForConditionalGeneration" in architectures
        or "Inkling2ForConditionalGeneration" in architectures
        or "Inkling2LoopForConditionalGeneration" in architectures
    )


def _is_inkling2_model(model_id: str) -> bool:
    config = _load_model_config(model_id)
    if not config:
        # A whole "inkling2" / "inkling-2" name token; "inkling-2025-..." is not one.
        name = re.search(r"(?<![a-z0-9])inkling[-_]?2(?![a-z0-9])", model_id.lower())
        return name is not None
    architectures = config.get("architectures") or []
    return config.get("model_type") in {"inkling2", "inkling2_loop"} or (
        "Inkling2ForConditionalGeneration" in architectures
        or "Inkling2LoopForConditionalGeneration" in architectures
    )


def _is_kimi_k3_model(model_id: str | None) -> bool:
    if not model_id:
        return False
    normalized = model_id.lower().replace("_", "-").rstrip("/")
    if "kimi-k3" in normalized or "kimik3" in normalized.replace("-", ""):
        return True
    config = _load_model_config(model_id)
    architectures = config.get("architectures") or []
    return config.get("model_type") == "kimi_k3" or any(
        arch
        in {
            "KimiK3ForConditionalGeneration",
            "KimiK3ForConditionalGenerationNextN",
        }
        for arch in architectures
    )


def _is_hy4_model(model_id: str | None) -> bool:
    if not model_id:
        return False
    config = _load_model_config(model_id)
    if config:
        architectures = config.get("architectures") or []
        return config.get("model_type") in {
            "hy_v4",
            "hy_v4_flash",
            "hy_v4_flash_text",
        } or any(
            arch
            in {
                "HYV4ForCausalLM",
                "HYV4FlashForConditionalGeneration",
                "HYV4FlashForCausalLM",
            }
            for arch in architectures
        )
    basename = os.path.basename(model_id.rstrip("/"))
    return bool(
        re.search(r"(?<![a-z0-9])hy[-_]?v?4(?:[-_]|$)", basename, re.IGNORECASE)
    )


def _is_muse_spark_model(model_id: str | None) -> bool:
    if not model_id:
        return False
    normalized = model_id.lower().replace("_", "-").rstrip("/")
    if "muse-spark" in normalized or "musespark" in normalized.replace("-", ""):
        return True
    config = _load_model_config(model_id)
    architectures = config.get("architectures") or []
    return config.get("model_type") == "muse_spark" or (
        "MuseSparkForConditionalGeneration" in architectures
    )


def _is_ergo_model(model_id: str | None) -> bool:
    if not model_id:
        return False
    if os.path.isdir(model_id):
        config = _load_model_config(model_id)
        return config.get("model_type") == "ergo" or "ErgoForCausalLM" in (
            config.get("architectures") or []
        )
    return model_id.lower() in {"amazon-fmr/ergo", "amazon-fmr/ergo-bf16"}


def _args_select_tree_drafting(engine_args: list[str]) -> bool:
    """Whether the engine argv drafts a tree (``--speculative-eagle-topk`` != 1).

    Tree drafting rejects every non-``none`` grammar backend at startup
    (``ServerArgs._validate_tree_speculation``), so an injected grammar-backend
    default must step aside for it. A chain draft (the default topk of 1)
    accepts structured output and keeps the default. A non-integer topk fails
    ``ServerArgs`` parsing either way; treating it as tree drafting only
    decides which error the operator sees first.
    """
    topk = _get_from_args(engine_args, "--speculative-eagle-topk")
    if topk is None:
        return False
    try:
        return int(topk) != 1
    except ValueError:
        return True


def _args_with_default_model_parsers(
    engine_args: list[str], gateway_args: list[str]
) -> tuple[list[str], list[str]]:
    """Apply model-family parser defaults before smg gateway defaults.

    Reasoning parser defaults must be visible to both processes: smg extracts
    reasoning_content after generation, while the engine uses the same parser
    family to defer json_schema grammars past the reasoning channel.
    Inkling2's generated blocks include model headers, so both processes get
    ``inkling2``: the engine's grammar and smg's table for a model that opens
    its own turn. smg's ``inkling`` table expects the prompt to open the turn
    and so spells and reads a JSON answer without its first header. The names
    also keep smg off the checkpoint's ``response_template``, whose repeated
    text fields smg does not compile.

    Muse Spark Open and Ergo select a named Symphony table.
    Symphony constrains forced tool calls and JSON answers
    with xgrammar structural tags, which the engine's default grammar backend
    (``none``) rejects, so the engine gets ``--grammar-backend xgrammar``. As
    with the parser names, an explicit operator flag wins. The xgrammar
    default also steps aside when the engine argv selects tree drafting
    (``--speculative-eagle-topk`` != 1), which rejects every non-``none``
    grammar backend at startup; the launch keeps the pre-default ``none``
    behavior instead of failing on a flag the operator never passed.
    """
    model_id = _get_from_args(gateway_args, "--model") or _get_from_args(
        engine_args, "--model"
    )
    engine_result = list(engine_args)
    gateway_result = list(gateway_args)

    if _is_ergo_model(model_id):
        symphony_table = "ergo"
    elif _is_muse_spark_model(model_id):
        symphony_table = "muse"
    else:
        symphony_table = None

    if symphony_table is not None:
        if (
            "--reasoning-parser" not in engine_result
            and "--reasoning-parser" not in gateway_result
        ):
            engine_result.extend(["--reasoning-parser", symphony_table])
            gateway_result.extend(["--reasoning-parser", symphony_table])
        if "--tool-call-parser" not in gateway_result:
            gateway_result.extend(["--tool-call-parser", symphony_table])
        if "--parser" not in gateway_result:
            gateway_result.extend(["--parser", "symphony"])
        if "--grammar-backend" not in engine_result and not _args_select_tree_drafting(
            engine_result
        ):
            engine_result.extend(["--grammar-backend", "xgrammar"])

    elif _is_deepseek_v41_model(model_id):
        if (
            "--reasoning-parser" not in engine_result
            and "--reasoning-parser" not in gateway_result
        ):
            engine_result.extend(["--reasoning-parser", DEEPSEEK_V41_REASONING_PARSER])
            gateway_result.extend(["--reasoning-parser", DEEPSEEK_V41_REASONING_PARSER])
        if "--tool-call-parser" not in gateway_result:
            gateway_result.extend(["--tool-call-parser", "deepseek_v41"])

    elif _is_glm_dsa_model(model_id):
        if (
            "--reasoning-parser" not in engine_result
            and "--reasoning-parser" not in gateway_result
        ):
            engine_result.extend(["--reasoning-parser", GLM_REASONING_PARSER])
            gateway_result.extend(["--reasoning-parser", GLM_REASONING_PARSER])
        if "--tool-call-parser" not in gateway_result:
            gateway_result.extend(["--tool-call-parser", GLM_TOOL_CALL_PARSER])

    elif _is_inkling_model(model_id):
        is_inkling2 = _is_inkling2_model(model_id)
        if (
            "--reasoning-parser" not in engine_result
            and "--reasoning-parser" not in gateway_result
        ):
            reasoning_parser = (
                INKLING2_REASONING_PARSER if is_inkling2 else INKLING_REASONING_PARSER
            )
            engine_result.extend(["--reasoning-parser", reasoning_parser])
            gateway_result.extend(["--reasoning-parser", reasoning_parser])
        if "--tool-call-parser" not in gateway_result:
            tool_call_parser = (
                INKLING2_TOOL_CALL_PARSER if is_inkling2 else INKLING_TOOL_CALL_PARSER
            )
            gateway_result.extend(["--tool-call-parser", tool_call_parser])
        if current_platform().is_nvidia and not is_inkling2:
            # Inkling's NVIDIA rel-bias attention requires FA4; reject bad explicit backends before workers start.
            if "--attention-backend" in engine_result:
                backend_index = engine_result.index("--attention-backend")
                backend = (
                    engine_result[backend_index + 1]
                    if backend_index + 1 < len(engine_result)
                    else None
                )
                if backend != INKLING_ATTENTION_BACKEND:
                    raise ValueError(
                        "Inkling requires --attention-backend "
                        f"{INKLING_ATTENTION_BACKEND}, got {backend!r}"
                    )
            else:
                engine_result.extend(["--attention-backend", INKLING_ATTENTION_BACKEND])

    elif _is_kimi_k3_model(model_id):
        if (
            "--reasoning-parser" not in engine_result
            and "--reasoning-parser" not in gateway_result
        ):
            engine_result.extend(["--reasoning-parser", KIMI_K3_REASONING_PARSER])
            gateway_result.extend(["--reasoning-parser", KIMI_K3_REASONING_PARSER])
        if "--tool-call-parser" not in gateway_result:
            gateway_result.extend(["--tool-call-parser", KIMI_K3_TOOL_CALL_PARSER])

    elif _is_hy4_model(model_id):
        explicit_reasoning = (
            _get_from_args(gateway_result, "--reasoning-parser")
            or _get_from_args(engine_result, "--reasoning-parser")
            or ""
        ).lower()
        explicit_tool = (
            _get_from_args(gateway_result, "--tool-call-parser") or ""
        ).lower()
        if (
            "--reasoning-parser" not in engine_result
            and "--reasoning-parser" not in gateway_result
            and explicit_tool != "hf"
        ):
            engine_result.extend(["--reasoning-parser", HY4_REASONING_PARSER])
            gateway_result.extend(["--reasoning-parser", HY4_REASONING_PARSER])
        # Preserve one-sided Symphony overrides: injecting a HY4 tool parser
        # would override ``--reasoning-parser passthrough``/``plain`` or break ``hf``.
        if "--tool-call-parser" not in gateway_result and explicit_reasoning not in {
            "passthrough",
            "plain",
            "hf",
        }:
            gateway_result.extend(["--tool-call-parser", HY4_TOOL_CALL_PARSER])
        if "--grammar-backend" not in engine_result and not _args_select_tree_drafting(
            engine_result
        ):
            engine_result.extend(["--grammar-backend", "xgrammar"])

    effective_reasoning = (
        _get_from_args(engine_result, "--reasoning-parser") or ""
    ).lower()
    chat_template = _get_from_args(gateway_result, "--chat-template")
    if (
        chat_template is not None
        and effective_reasoning in {"hy_v4", "hy4"}
        and "--chat-template" not in engine_result
    ):
        engine_result.extend(["--chat-template", chat_template])

    return engine_result, gateway_result


def _prewarm_hf_tokenizer(model_id: str) -> None:
    """Download tokenizer and chat-template assets before the gateway boots.

    smg fires its ``AddTokenizer`` job asynchronously after the engine
    reports SERVING. On fast runners (e.g. b300) the first eval request
    can race that fetch and fail with ``tokenizer_not_found``. Pulling
    tokenizer files into the HF cache up front keeps the registration
    fast regardless of engine startup speed.
    """
    if not model_id or os.path.isdir(model_id):
        return
    from tokenspeed.runtime.model_loader.object_store import is_object_store_uri

    if is_object_store_uri(model_id):
        return
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return
    try:
        snapshot_download(
            repo_id=model_id,
            allow_patterns=[
                "tokenizer*",
                "special_tokens_map*",
                "vocab*",
                "merges*",
                "chat_template*",
                "*.json",
            ],
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"HF tokenizer prewarm failed for {model_id!s}: {exc!s}")


def _gateway_args_with_defaults(
    gateway_args: list[str], attn_dp_size: int, tokenizer: str | None = None
) -> list[str]:
    gateway_args = _gateway_args_with_default_port(gateway_args)
    gateway_args = _gateway_args_with_default_reasoning_parser(gateway_args, tokenizer)
    gateway_args = _gateway_args_with_smg_disable_defaults(gateway_args)
    gateway_args = _gateway_args_with_default_policy(gateway_args, attn_dp_size)
    gateway_args = _gateway_args_with_default_tokenizer_cache(gateway_args)
    return _gateway_args_with_default_log_level(gateway_args)


def _add_metrics_port(engine_args: list[str]) -> tuple[list[str], str | None]:
    """Wire the engine's /metrics port when Prometheus reporting is enabled.

    With ``--enable-metrics`` and the Prometheus reporter (the default), the
    engine serves /metrics from its main process (see ``ServerArgs.metrics_port``).
    Pin a stable port so the scrape target survives engine restarts and can
    be printed at startup. An operator-pinned ``--metrics-port`` is
    preserved untouched; ``--metrics-port 0`` means auto-allocate, matching
    the engine-side treatment of an unset port. Returns the scrape URL, or
    None when Prometheus reporting is off.
    """
    reporters = []
    for index, arg in enumerate(engine_args):
        if arg == "--metrics-reporters" and index + 1 < len(engine_args):
            reporters.append(engine_args[index + 1])
        elif arg.startswith("--metrics-reporters="):
            reporters.append(arg.split("=", 1)[1])
    if "--enable-metrics" not in engine_args or (
        reporters and "prometheus" not in reporters
    ):
        return engine_args, None
    host = _get_from_args(engine_args, "--metrics-host", "127.0.0.1")
    pinned = _get_from_args(engine_args, "--metrics-port")
    if pinned is not None and int(pinned) != 0:
        return engine_args, f"http://{join_host_port(host, int(pinned))}/metrics"
    if pinned is not None:
        engine_args = _drop_from_args(engine_args, "--metrics-port")
    port = _free_port_avoiding_ephemeral_range()
    return (
        [*engine_args, "--metrics-port", str(port)],
        f"http://{join_host_port(host, port)}/metrics",
    )


_HANDSHAKE_PORT_ATTEMPTS = 8


def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((ZMQ_LOOPBACK_HOST, port))
        except OSError:
            return False
    return True


def _zmq_worker_url(engine_port: int) -> str:
    """The engine's ``ipc://`` worker URL on SMG's direct lane, unique to
    this launch: its handshake port, hashed from the path
    (``zmq_handshake_port``), is free now. A path whose port is taken —
    another instance's, or any listener's — is skipped for the next one."""
    base = os.path.join(zmq_socket_dir(), f"ts-serve-{engine_port}")
    for attempt in range(_HANDSHAKE_PORT_ATTEMPTS):
        url = f"ipc://{base}" if attempt == 0 else f"ipc://{base}-{attempt}"
        if _port_is_free(zmq_handshake_port(url)):
            return url
    raise RuntimeError(
        f"every handshake port derived from ipc://{base} is in use; "
        f"tried {_HANDSHAKE_PORT_ATTEMPTS} paths"
    )


class ServeConfigError(Exception):
    """An engine configuration ``ts serve`` cannot front."""


@dataclasses.dataclass(frozen=True)
class EngineLayout:
    """What the gateway awaits of the engine.

    Attributes:
        count: The attention-DP ranks, each of which the gateway registers
            as a worker of its own.
        remote_handshake: Where the gateway's handshake listens when some
            replica's first rank, the one that registers, sits on another
            node: ``(host, port)``, the host of ``--dist-init-addr`` and the
            port below its, which every node derives the same. None when
            every registering rank is on this node (an ``ipc://`` worker).
    """

    count: int
    remote_handshake: tuple[str, int] | None


def _engine_layout(engine_args: list[str]) -> EngineLayout:
    """The engine's ``EngineLayout``.

    Resolves the engine's ``ServerArgs`` as the engine will (quietly: the
    engine logs them itself) and refuses a disaggregated role before any
    process starts: ``ts serve`` fronts one regular engine.
    """
    from tokenspeed.runtime.utils.server_args import prepare_server_args

    logging.disable(logging.INFO)
    try:
        server_args = prepare_server_args(engine_args)
    finally:
        logging.disable(logging.NOTSET)
    if server_args.disaggregation_mode != "null":
        raise ServeConfigError(
            f"--disaggregation-mode {server_args.disaggregation_mode}: ts serve "
            "fronts one regular engine; run each disaggregated role with "
            "`ts serve --headless` behind `smg launch` in disaggregated mode"
        )
    mapping = server_args.mapping
    remote = False
    for rank in range(mapping.world_size):
        rank_mapping = copy.deepcopy(mapping)
        rank_mapping.rank = rank
        # The replica's first member registers for it (``ts-host``).
        first = (
            rank_mapping.world_group[0]
            if rank_mapping.has_pp
            else rank_mapping.attn.tp_group[0]
        )
        remote = remote or first >= mapping.nprocs_per_node
    remote_handshake = None
    if remote and not server_args.emulate_rank_zero:
        host, port = server_args.dist_init_addr.rsplit(":", 1)
        # The engine derives its port cluster upward from this port on every
        # node, so the one below it is free of that cluster.
        remote_handshake = (host.strip("[]"), int(port) - 1)
    return EngineLayout(count=mapping.attn.dp_size, remote_handshake=remote_handshake)


async def _stream_to(proc, tag: str) -> None:
    await asyncio.gather(
        tag_stream(proc.stdout, tag, sys.stdout),
        tag_stream(proc.stderr, tag, sys.stderr),
    )


async def _drain_log(task: asyncio.Task, timeout: float = 2.0) -> None:
    try:
        await asyncio.wait_for(task, timeout=timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        task.cancel()


class _ShutdownDuringStartup(Exception):
    pass


class _ChildExitedDuringStartup(Exception):
    pass


async def _probe_or_stop(probe_coro, stop_event: asyncio.Event, *, procs: dict):
    """Race a readiness probe against the stop event and the exit of any
    subprocess in ``procs`` (label -> process).

    - probe success → return result
    - stop event   → raise ``_ShutdownDuringStartup``
    - a proc exits → raise ``_ChildExitedDuringStartup`` with its returncode
      and label
    """
    probe_task = asyncio.create_task(probe_coro)
    stop_task = asyncio.create_task(stop_event.wait())
    proc_tasks = {
        asyncio.create_task(proc.wait()): label for label, proc in procs.items()
    }
    done, pending = await asyncio.wait(
        [probe_task, stop_task, *proc_tasks], return_when=asyncio.FIRST_COMPLETED
    )
    for t in pending:
        t.cancel()
    for task, label in proc_tasks.items():
        if task in done:
            raise _ChildExitedDuringStartup(
                f"{label} subprocess exited with rc={task.result()} during "
                f"startup; see [{label}] log lines above for the cause"
            )
    if stop_task in done:
        raise _ShutdownDuringStartup()
    return probe_task.result()


async def run_smg(
    *,
    engine_args: list[str],
    gateway_args: list[str],
    opts: OrchestratorOpts,
    user_host: str,
    user_port: int,
    layout: EngineLayout,
    _stop_event: asyncio.Event | None = None,
) -> int:
    """Lifecycle loop. Returns the orchestrator's exit code.

    The gateway starts first: it binds the engine's sockets, which the
    engine's ranks dial once they loaded the model, and it is up once it
    answers ``/liveness``; the engine is up once the gateway answers
    ``/readiness``, which it does once the engine registered.
    """
    engine = None
    gateway = None
    engine_log: asyncio.Task | None = None
    gateway_log: asyncio.Task | None = None

    # Install signal handlers before spawning any subprocess so a Ctrl-C
    # during the readiness probe doesn't skip terminate_then_kill.
    stop = _stop_event if _stop_event is not None else asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            pass  # Windows: signal handlers via asyncio aren't supported. Out of scope.

    try:
        # Seeds the engine's derived ports (its torch.distributed store, ...)
        # and names its worker socket, apart from other instances on the host.
        engine_port = _free_port_avoiding_ephemeral_range()
        if layout.remote_handshake is not None:
            # Ranks on other nodes register: the gateway binds its handshake
            # where they reach it, and its data plane on the same host.
            handshake = layout.remote_handshake
            worker_url = f"tcp://{join_host_port(*handshake)}"
        else:
            worker_url = _zmq_worker_url(engine_port)
            handshake = (ZMQ_LOOPBACK_HOST, zmq_handshake_port(worker_url))

        # Wire the engine metrics port when Prometheus reporting is enabled.
        engine_args, metrics_url = _add_metrics_port(engine_args)

        gateway_args = _gateway_args_with_default_prometheus_host(
            gateway_args, user_host
        )
        # Allocate the metrics port only now — see
        # _gateway_args_with_default_prometheus_port for why earlier is racy.
        gateway_args = _gateway_args_with_default_prometheus_port(gateway_args)
        with startup_phase("serve.gateway", role="orchestrator"):
            gateway = await spawn_gateway(
                _smg_parser_args(gateway_args),
                worker_url=worker_url,
                engine_count=layout.count,
            )
            gateway_log = asyncio.create_task(_stream_to(gateway, GATEWAY_TAG))

            await _probe_or_stop(
                wait_http_ready(
                    f"http://{join_host_port(user_host, user_port)}/liveness",
                    timeout=float(opts.gateway_startup_timeout),
                ),
                stop,
                procs={GATEWAY_TAG: gateway},
            )

        # Spans the whole engine: launcher, every rank's scheduler.init, the
        # frontend handshake, until the gateway reports readiness.
        with startup_phase("serve.engine", role="orchestrator"):
            engine = await spawn_engine(
                engine_args,
                host="127.0.0.1",
                port=engine_port,
                handshake=handshake,
            )
            engine_log = asyncio.create_task(_stream_to(engine, ENGINE_TAG))

            await _probe_or_stop(
                wait_http_ready(
                    f"http://{join_host_port(user_host, user_port)}/readiness",
                    timeout=float(opts.engine_startup_timeout),
                ),
                stop,
                procs={ENGINE_TAG: engine, GATEWAY_TAG: gateway},
            )

        sys.stdout.write(
            f"ts serve ready on http://{join_host_port(user_host, user_port)}\n"
        )
        if metrics_url is not None:
            sys.stdout.write(f"engine metrics available at {metrics_url}\n")
        sys.stdout.flush()

        engine_wait = asyncio.create_task(engine.wait())
        gateway_wait = asyncio.create_task(gateway.wait())
        stop_wait = asyncio.create_task(stop.wait())

        done, pending = await asyncio.wait(
            [engine_wait, gateway_wait, stop_wait],
            return_when=asyncio.FIRST_COMPLETED,
        )

        for task in pending:
            task.cancel()

        rc_engine = engine.returncode if engine.returncode is not None else 0
        rc_gateway = gateway.returncode if gateway.returncode is not None else 0
        if rc_engine != 0:
            return rc_engine
        if rc_gateway != 0:
            return rc_gateway
        return 0

    except (ServeConfigError, _ChildExitedDuringStartup) as exc:
        logger.error(f"startup failed: {exc!s}")
        return 1
    except _ShutdownDuringStartup:
        logger.info("shutdown signal received during startup; exiting cleanly")
        return 0
    except TimeoutError as exc:
        logger.error(f"startup failed: {exc!s}")
        return 1
    except KeyboardInterrupt:
        logger.info("interrupted; exiting cleanly")
        return 0
    finally:
        # Shutdown order: gateway first, then engine.
        if gateway is not None:
            await terminate_then_kill(gateway, drain_timeout=opts.drain_timeout)
        if engine is not None:
            await terminate_then_kill(engine, drain_timeout=opts.drain_timeout)

        drain_tasks = [
            _drain_log(t) for t in (engine_log, gateway_log) if t is not None
        ]
        if drain_tasks:
            await asyncio.gather(*drain_tasks, return_exceptions=True)

        # Final reap: walk only the children of our two known subprocesses —
        # never os.getpid(), which under pytest would walk the test runner's
        # children and SIGKILL unrelated test fixtures.
        for proc in (engine, gateway):
            if proc is not None:
                with contextlib.suppress(Exception):
                    kill_process_tree(proc.pid, include_parent=False)


def _run_headless(argv: list[str]) -> None:
    """``ts serve --headless``: run the scheduler-only launcher in-process.

    No gateway: the external frontend owns the HTTP surface, binds the ZMQ
    sockets, and does the (de)tokenization. Reuses the ``python -m
    tokenspeed.runtime.entrypoints.engine`` implementation; ``argv`` is a
    plain ServerArgs argv.
    """
    try:
        import setproctitle

        setproctitle.setproctitle("ts-serve-headless")
    except ImportError:
        pass

    from tokenspeed.runtime.entrypoints.engine import run_scheduler_headless_from_cli

    run_scheduler_headless_from_cli(argv)


def run_smg_from_args(args: argparse.Namespace, raw_argv: list[str]) -> None:
    """Entry point called from cli/__main__.py for ``ts serve``."""
    headless_argv = split_headless_argv(raw_argv)
    if headless_argv is not None:
        # Engine-only: skip the orchestrator entirely, including its
        # bundled-gateway install check.
        _run_headless(headless_argv)
        return

    try:
        import setproctitle

        setproctitle.setproctitle("ts-serve")
    except ImportError:
        pass

    print_logo()

    _check_serve_extra_installed()
    split = split_argv(raw_argv)
    engine_args, gateway_args = _args_with_default_model_parsers(
        split.engine, split.gateway
    )

    node_rank = _get_from_args(engine_args, "--node-rank")
    if node_rank is None:
        topology = detect_topology()
        node_rank = 0 if topology is None else topology.node_rank
    else:
        node_rank = int(node_rank)

    try:
        layout = _engine_layout(engine_args)
    except ServeConfigError as error:
        sys.stderr.write(f"ts serve: {error}\n")
        sys.exit(2)

    tokenizer = None
    if node_rank == 0:
        gateway_args = _gateway_args_with_engine_identity(engine_args, gateway_args)
        model_id = _get_from_args(gateway_args, "--model")
        if model_id is not None:
            with startup_phase("serve.tokenizer_prewarm", role="orchestrator"):
                _prewarm_hf_tokenizer(model_id)
        tokenizer = _template_tokenizer(gateway_args)
    gateway_args = _gateway_args_with_defaults(gateway_args, layout.count, tokenizer)
    gateway_args = _gateway_args_with_forward_reload(engine_args, gateway_args)
    user_host = _get_from_args(gateway_args, "--host", DEFAULT_GATEWAY_HOST)
    user_port = int(_get_from_args(gateway_args, "--port", str(DEFAULT_GATEWAY_PORT)))
    if node_rank == 0:
        rc = asyncio.run(
            run_smg(
                engine_args=engine_args,
                gateway_args=gateway_args,
                opts=split.opts,
                user_host=user_host,
                user_port=user_port,
                layout=layout,
            )
        )
        sys.exit(rc)
    else:
        # A follower node runs no gateway: it runs the engine's ranks alone,
        # whose replica leaders register with node 0's gateway over its
        # tcp:// handshake when there are any here.
        argv = engine_argv(
            engine_args,
            host=user_host,
            port=user_port,
            handshake=layout.remote_handshake,
        )
        logger.info(f"follower node: exec {' '.join(argv)}")
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(argv[0], argv)

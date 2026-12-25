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

"""Argv splitter for ``ts serve``.

A leading positional argument is treated as the model (vllm-style
``ts serve <model> [flags...]``) and rewritten to ``--model <model>``
before routing.

``--headless`` short-circuits the split entirely (see
``split_headless_argv``): the engine is the only process, so every
remaining flag is a ServerArgs flag and no engine/gateway routing applies.

Routing precedence is top-down. The first matching rule wins:

1. Orchestrator-only flags (consumed, never forwarded)
2. ``--model`` / ``--reasoning-parser`` — fanned out to both.
   ``--reasoning-parser`` goes to the gateway (post-gen parsing) and
   the engine (defers JSON grammars past the reasoning channel).
3. ``--trust-remote-code`` / ``--no-trust-remote-code`` — the engine receives
   every occurrence in order. The gateway receives one ``--trust-remote-code``
   only when the last occurrence enables it.
4. ``--host`` / ``--port`` — gateway only (user-facing)
5. ``--chat-template`` / ``--tool-call-parser`` — gateway only
6. ``--tp`` / ``--tensor-parallel-size`` — engine only (alias normalized)
7. Anything else ``prepare_server_args`` accepts — engine only
8. Anything else — gateway (fall-through to ``smg launch`` clap)
"""

from __future__ import annotations

import argparse
import functools
from collections.abc import Iterable
from dataclasses import dataclass, field

_ORCH_FLAGS = {
    "--engine-startup-timeout",
    "--gateway-startup-timeout",
    "--drain-timeout",
}

_FANOUT_FLAGS = {"--model", "--reasoning-parser"}

_ALIASES = {
    "--model-path": "--model",
    "--tp": "--tensor-parallel-size",
}

_GATEWAY_USER_FACING = {"--host", "--port"}

_GATEWAY_OVERRIDE = {
    "--chat-template",
    "--tool-call-parser",
}

_ENGINE_EXPLICIT = {"--tensor-parallel-size"}

_MODEL_FLAG_TOKENS = ("--model", "--model-path")

_HEADLESS_FLAG = "--headless"


def _has_model_flag(tokens: Iterable[str]) -> bool:
    for token in tokens:
        if token in _MODEL_FLAG_TOKENS:
            return True
        for flag in _MODEL_FLAG_TOKENS:
            if token.startswith(flag + "="):
                return True
    return False


@dataclass
class OrchestratorOpts:
    engine_startup_timeout: int = 3600
    gateway_startup_timeout: int = 60
    drain_timeout: int = 30


@dataclass
class SplitResult:
    engine: list[str] = field(default_factory=list)
    gateway: list[str] = field(default_factory=list)
    opts: OrchestratorOpts = field(default_factory=OrchestratorOpts)


def _normalize(
    argv: Iterable[str],
    engine_flags: set[str],
    engine_multi_value_flags: dict[str, int | None],
) -> list[tuple[str, list[str] | str | None]]:
    """Convert raw argv into a list of (name, value) pairs.

    Handles both ``--flag value`` and ``--flag=value`` forms. Aliases are
    resolved to their canonical names. Gateway-only options keep all consecutive
    values; SMG validates their arity. Multi-value engine options keep up to their
    nargs values. Known scalar options still take one value.
    """
    items: list[tuple[str, list[str] | str | None]] = []
    tokens = list(argv)
    scalar_flags = (
        engine_flags
        | _ORCH_FLAGS
        | _FANOUT_FLAGS
        | _GATEWAY_USER_FACING
        | _GATEWAY_OVERRIDE
        | _ENGINE_EXPLICIT
    )
    i = 0
    while i < len(tokens):
        raw = tokens[i]
        value: list[str] | str | None
        if not raw.startswith("--"):
            raise ValueError(f"unexpected positional arg: {raw!r}")
        if "=" in raw:
            name, _, value = raw.partition("=")
            name = _ALIASES.get(name, name)
            i += 1
        else:
            name = _ALIASES.get(raw, raw)
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            if nxt is None or nxt.startswith("--"):
                value = None
                i += 1
            elif name in engine_multi_value_flags or name not in scalar_flags:
                # Fixed-arity flags take at most nargs values; argparse checks arity.
                max_values = engine_multi_value_flags.get(name)
                values: list[str] = []
                i += 1
                while (
                    i < len(tokens)
                    and not tokens[i].startswith("--")
                    and (max_values is None or len(values) < max_values)
                ):
                    values.append(tokens[i])
                    i += 1
                value = values
            else:
                value = nxt
                i += 2
        items.append((name, value))
    return items


def _append_arg(args: list[str], name: str, value: list[str] | str | None) -> None:
    if value is None:
        args.append(name)
    elif isinstance(value, list):
        args.extend([name, *value])
    else:
        args.extend([name, value])


def split_headless_argv(argv: list[str]) -> list[str] | None:
    """Extract the ServerArgs argv for ``ts serve --headless``.

    Returns ``None`` when ``--headless`` is absent (default orchestrator
    mode). Otherwise returns the argv with the flag removed, for
    ``prepare_server_args`` verbatim: the engine is the only process, so
    positional-model and alias handling belong to ServerArgs' own parser
    and no engine/gateway routing applies.

    Raises:
        ValueError: if an orchestrator-only flag is present. Headless mode
            has no gateway lifecycle to configure, so rejecting loudly beats
            silently ignoring the flag.
    """
    if _HEADLESS_FLAG not in argv:
        return None
    tokens = [token for token in argv if token != _HEADLESS_FLAG]
    for token in tokens:
        name = token.partition("=")[0]
        if name in _ORCH_FLAGS:
            raise ValueError(
                f"{name} configures the gateway orchestrator and is not "
                "valid with --headless (no gateway is spawned)"
            )
    return tokens


@functools.lru_cache(maxsize=1)
def _engine_recognized_flags() -> tuple[set[str], dict[str, int | None]]:
    """Snapshot long-form ServerArgs flags and the ones that take several values."""
    # Lazy import: ServerArgs pulls the full runtime stack (~200ms).
    from tokenspeed.runtime.utils.server_args import ServerArgs

    parser = argparse.ArgumentParser(add_help=False)
    ServerArgs.add_cli_args(parser)
    flags: set[str] = set()
    multi_value_flags: dict[str, int | None] = {}
    for action in parser._actions:
        long_opts = {opt for opt in action.option_strings if opt.startswith("--")}
        flags |= long_opts
        if action.nargs in ("*", "+"):
            multi_value_flags.update(dict.fromkeys(long_opts))
        elif isinstance(action.nargs, int) and action.nargs > 1:
            multi_value_flags.update(dict.fromkeys(long_opts, action.nargs))
    flags.discard("--help")
    flags.discard("-h")
    return flags, multi_value_flags


def split_argv(argv: list[str]) -> SplitResult:
    """Split ts-serve argv into engine_args, gateway_args, orchestrator_opts.

    A leading positional argument is rewritten to ``--model <value>`` so
    ``ts serve <model> [flags...]`` and ``ts serve --model <model> [flags...]``
    both work.

    Raises:
        ValueError: if a flag has an invalid value or a required value is omitted
            (e.g. ``--model`` with no path), if a timeout flag is
            non-positive, if the model is given both positionally and via
            ``--model``/``--model-path``, or if a positional arg appears
            after the leading model without belonging to a gateway option.
    """

    argv = list(argv)
    if argv and not argv[0].startswith("--"):
        model = argv[0]
        rest = argv[1:]
        if _has_model_flag(rest):
            raise ValueError(
                "model specified both as positional argument and via "
                "--model/--model-path"
            )
        argv = ["--model", model, *rest]

    engine_flags, engine_multi_value_flags = _engine_recognized_flags()
    items = _normalize(argv, engine_flags, engine_multi_value_flags)
    result = SplitResult()
    trust_remote_code = False

    for name, value in items:
        if name in _ORCH_FLAGS:
            if value is None or not isinstance(value, str) or value == "":
                raise ValueError(f"{name} requires a positive integer (seconds)")
            try:
                seconds = int(value)
            except ValueError as e:
                raise ValueError(f"{name}={value!r} is not a valid integer") from e
            if seconds <= 0:
                raise ValueError(f"{name} must be positive, got {seconds}")
            attr = name[2:].replace("-", "_")
            setattr(result.opts, attr, seconds)
            continue

        if name in _FANOUT_FLAGS:
            if value is None:
                raise ValueError(f"{name} requires a value")
            _append_arg(result.engine, name, value)
            _append_arg(result.gateway, name, value)
            continue

        if name in {"--trust-remote-code", "--no-trust-remote-code"}:
            if value is not None:
                raise ValueError(f"{name} does not take a value")
            result.engine.append(name)
            trust_remote_code = name == "--trust-remote-code"
            continue

        if name in _GATEWAY_USER_FACING:
            if value is None:
                raise ValueError(f"{name} requires a value")
            _append_arg(result.gateway, name, value)
            continue

        if name in _GATEWAY_OVERRIDE:
            if value is None:
                raise ValueError(f"{name} requires a value")
            _append_arg(result.gateway, name, value)
            continue

        if name in _ENGINE_EXPLICIT:
            if value is None:
                raise ValueError(f"{name} requires a value")
            _append_arg(result.engine, name, value)
            continue

        if name in engine_flags:
            _append_arg(result.engine, name, value)
            continue

        _append_arg(result.gateway, name, value)

    if trust_remote_code:
        result.gateway.append("--trust-remote-code")
    return result

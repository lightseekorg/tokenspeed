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

"""Kernel startup warmup, tuning, and FlashInfer-native cache persistence."""

from __future__ import annotations

import contextlib
import csv
import functools
import hashlib
import importlib.metadata
import json
import logging
import os
import sys
import tempfile
from collections.abc import Generator
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path

import torch.distributed as dist
from tokenspeed_kernel.platform import current_platform

try:
    import flashinfer.autotuner as _autotuner
except ImportError:
    _autotuner = None

__all__ = [
    "autotune",
    "autotune_cache_path",
    "extra_warmup_forward_rows",
    "get_autotune_max_num_tokens",
    "get_decode_warmup_bounds",
    "is_autotuning",
    "is_warming_up",
    "kernel_warmup",
    "load_autotune_cache",
    "save_autotune_cache",
    "set_autotune_max_num_tokens",
    "set_autotune_process_group",
    "untuned",
]

logger = logging.getLogger(__name__)

_DEFAULT_AUTOTUNE_MAX_NUM_TOKENS = 8192
_AUTOTUNE_CACHE_DIR_ENV = "TOKENSPEED_FLASHINFER_AUTOTUNE_CACHE_DIR"
# Installer and bytecode files inside *.dist-info / site-packages that vary per
# host or across restarts (e.g. uv_cache.json install timestamps, direct_url.json
# host-specific wheel paths, *.pyc) without changing the installed package's
# code or binaries.
_EPHEMERAL_RECORD_NAMES = frozenset(
    {"RECORD", "INSTALLER", "REQUESTED", "uv_cache.json", "direct_url.json"}
)

_autotune_max_num_tokens = _DEFAULT_AUTOTUNE_MAX_NUM_TOKENS
_autotune_process_group: dist.ProcessGroup | None = None
_warmup_enabled: ContextVar[bool] = ContextVar("kernel_warmup_enabled", default=False)
_decode_warmup_bounds: ContextVar[tuple[int, int] | None] = ContextVar(
    "decode_warmup_bounds", default=None
)

# A max-budget forward does not reach gfx950's small-row GEMV and gather
# families: one, two and four rows, one 16-row tile, and several tiles.
_CDNA4_EXTRA_WARMUP_FORWARD_ROWS = (1, 2, 4, 16, 128)

# These token-row GEMMs use native input-derived buckets. Small-M BF16 has
# its own bounded discovery, while MoE already receives the token ceiling.
_TOKEN_GEMMS = frozenset(
    {
        "mxfp8_gemm",
        "fp8_gemm",
        "fp4_gemm",
        "bf16_fp4_cute_dsl_sm100_gemm",
        "nvfp4_gemm_swiglu_nvfp4_quant",
    }
)


@contextlib.contextmanager
def kernel_warmup(
    *, enabled: bool, decode_bounds: tuple[int, int] | None = None
) -> Generator[None]:
    """Allow encountered kernels to prepare their finite compile variants.

    This state is independent of FlashInfer and tactic profiling. Kernels own
    variant enumeration and cache reuse; the caller runs the normal dummy
    forward inside this scope before graph capture.

    Args:
        enabled: Whether kernels may run their startup warmup helpers.
        decode_bounds: Maximum requests and context tokens for decode warmup.

    Yields:
        ``None``. The previous state is restored on exit, including on error.
    """
    token = _warmup_enabled.set(enabled)
    bounds_token = _decode_warmup_bounds.set(decode_bounds if enabled else None)
    try:
        yield
    finally:
        _decode_warmup_bounds.reset(bounds_token)
        _warmup_enabled.reset(token)


def is_warming_up() -> bool:
    """Return whether kernel warmup is enabled in the current context."""
    return _warmup_enabled.get()


def get_decode_warmup_bounds() -> tuple[int, int] | None:
    """Return the configured decode bounds during startup warmup."""
    return _decode_warmup_bounds.get()


def extra_warmup_forward_rows(max_rows: int) -> tuple[int, ...]:
    """Return extra platform row counts below an already-warmed full-budget size.

    ``max_rows`` is an exclusive bound: the caller separately runs a
    full-budget forward at that row count. The result contains only smaller
    row classes that need eager warmup, and is empty off CDNA4.
    """
    if not current_platform().is_cdna4:
        return ()
    return tuple(rows for rows in _CDNA4_EXTRA_WARMUP_FORWARD_ROWS if rows < max_rows)


@functools.cache
def _gemm_tuning_config(config, num_tokens: int):
    """Cover num_tokens with generated buckets; preserve explicit buckets."""
    (spec,) = config.dynamic_tensor_specs
    if not callable(spec.gen_tuning_buckets):
        # Explicit native buckets (including an enclosing TS scope) own
        # their range. FlashInfer context overrides are applied later.
        return config
    # Include the enclosing bucket for non-bucket capacities. Keep the
    # serving mapper and every scale/output/workspace constraint unchanged.
    buckets = tuple(spec.gen_tuning_buckets(spec.map_to_tuning_buckets(num_tokens)))
    return replace(
        config,
        dynamic_tensor_specs=(replace(spec, gen_tuning_buckets=buckets),),
    )


@contextlib.contextmanager
def _gemm_token_buckets():
    """Expose the startup token capacity when a supported GEMM is dispatched."""
    AutoTuner = _autotuner.AutoTuner
    original_choose = AutoTuner.choose_one
    capacity = get_autotune_max_num_tokens()

    def choose(tuner, custom_op, runners, tuning_config, inputs, **kwargs):
        if custom_op in _TOKEN_GEMMS and tuner.is_tuning_mode:
            (spec,) = tuning_config.dynamic_tensor_specs
            rows = inputs[spec.input_idx[0]].shape[spec.dim_idx[0]]
            # Never shrink the native coverage of an encountered larger input.
            tuning_config = _gemm_tuning_config(tuning_config, max(capacity, int(rows)))
        return original_choose(
            tuner, custom_op, runners, tuning_config, inputs, **kwargs
        )

    AutoTuner.choose_one = choose
    try:
        yield
    finally:
        AutoTuner.choose_one = original_choose


@contextlib.contextmanager
def _reuse_autotune_cache():
    """Reuse serving entries while preserving explicit cache lookup policies."""
    # Legacy bundled entries are not validated or included in saved configs.
    if os.environ.get("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE") == "1":
        yield
        return
    AutoTuner = _autotuner.AutoTuner
    original_search = AutoTuner.search_cache

    def search(
        tuner,
        custom_op,
        runners,
        input_shapes,
        tuning_config,
        inputs=None,
        *,
        require_profiling_policy: bool = False,
        profiling_candidates=None,
        validation_profile=None,
    ):
        with tuner._lock:
            # FI 0.7 skips persisted entries for cold-L2 tuning. Use serving
            # lookup rules, then restore tuning so cache misses still profile.
            # Preserve explicit require_profiling_policy for managed and
            # in-memory entries, even while the implicit tuning flag is off.
            was_tuning = tuner.is_tuning_mode
            tuner.is_tuning_mode = False
            try:
                result = original_search(
                    tuner,
                    custom_op,
                    runners,
                    input_shapes,
                    tuning_config,
                    inputs=inputs,
                    require_profiling_policy=require_profiling_policy,
                    profiling_candidates=profiling_candidates,
                    validation_profile=validation_profile,
                )
            finally:
                tuner.is_tuning_mode = was_tuning
            hit, runner_id, tactic, _ = result
            if (
                was_tuning
                and hit
                and not tuner._blocklist.filter(custom_op, runners[runner_id], [tactic])
            ):
                hit = False
            if was_tuning and _autotune_process_group is not None:
                hits = [False] * dist.get_world_size(_autotune_process_group)
                dist.all_gather_object(hits, hit, group=_autotune_process_group)
                hit = all(hits)
            # Rank-specific keys can miss even after loading identical files.
            return result if hit else (False, 0, -1, None)

    AutoTuner.search_cache = search
    try:
        yield
    finally:
        AutoTuner.search_cache = original_search


@contextlib.contextmanager
def _ep_moe_candidates():
    AutoTuner = _autotuner.AutoTuner

    original_choose = AutoTuner.choose_one

    def expand_tactics(original):
        def get_valid(self, tensors, profile):
            from flashinfer.fused_moe.core import MoeRunnerInputs

            native = list(original(self, tensors, profile))
            total, local = self.num_experts, self.num_local_experts
            if total <= local or total % local or self.num_fused_shared_experts:
                return native
            index = MoeRunnerInputs.idx("hidden_states")
            tokens = tensors[index].shape[0]
            effective = (tokens * local + total - 1) // total
            if effective == tokens:
                return native
            # This view is used only for enumeration, never for profiling.
            shaped = list(tensors)
            shaped[index] = tensors[index][:effective]
            seen = {tuple(tactic) for tactic in native}
            for tactic in original(self, shaped, profile):
                key = tuple(tactic)
                if key not in seen:
                    native.append(tactic)
                    seen.add(key)
            return native

        return get_valid

    def choose(tuner, custom_op, runners, tuning_config, inputs, **kwargs):
        if custom_op != "flashinfer::trtllm_fp4_block_scale_moe":
            return original_choose(
                tuner, custom_op, runners, tuning_config, inputs, **kwargs
            )
        with tuner._lock:
            # FlashInfer's FP4 MoE operation has a single MoERunner.
            runner_type = type(runners[0])
            original = runner_type.get_valid_tactics
            runner_type.get_valid_tactics = expand_tactics(original)
            try:
                return original_choose(
                    tuner, custom_op, runners, tuning_config, inputs, **kwargs
                )
            finally:
                runner_type.get_valid_tactics = original

    AutoTuner.choose_one = choose
    try:
        yield
    finally:
        AutoTuner.choose_one = original_choose


def _is_ephemeral_record_path(rel_path: str) -> bool:
    normalized = rel_path.replace("\\", "/")
    parts = normalized.split("/")
    name = parts[-1]
    if (
        len(parts) >= 2
        and parts[-2].endswith(".dist-info")
        and name in _EPHEMERAL_RECORD_NAMES
    ):
        return True
    # Rows escaping site-packages (../../../bin/<script>) are installer-generated
    # entry-point scripts whose shebang embeds the venv's absolute interpreter
    # path, varying with the install prefix.
    if parts[0] == "..":
        return True
    return name.endswith((".pyc", ".pyo")) or "__pycache__" in parts


@functools.cache
def _stable_package_record_digest(pkg_name: str, expected_version: str) -> str | None:
    """Hash a distribution's ``RECORD`` entries excluding ephemeral files.

    Tradeoff: this trusts the wheel installer's ``RECORD`` metadata rather than
    re-hashing installed files on disk, so an in-place edit under
    ``site-packages`` that leaves ``RECORD`` unchanged will not invalidate the
    autotune cache. That is acceptable for a tactic cache keyed on wheel
    installs; installs whose ``RECORD`` carries no content hashes fall back to
    FlashInfer's original token.

    Returns ``None`` when the distribution is missing, its version disagrees,
    or its ``RECORD`` carries no content hashes, so callers keep FlashInfer's
    original token unchanged.
    """
    try:
        dist_info = importlib.metadata.distribution(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return None
    if dist_info.version != expected_version:
        return None
    record_text = dist_info.read_text("RECORD")
    if not record_text:
        return None
    kept_lines: list[str] = []
    has_content_hash = False
    for row in csv.reader(record_text.splitlines()):
        if not row:
            continue
        rel_path = row[0].strip()
        if not rel_path or _is_ephemeral_record_path(rel_path):
            continue
        digest = row[1].strip() if len(row) > 1 else ""
        size = row[2].strip() if len(row) > 2 else ""
        if digest:
            has_content_hash = True
        kept_lines.append(f"{rel_path},{digest},{size}")
    if not kept_lines or not has_content_hash:
        return None
    kept_lines.sort()
    return hashlib.sha256("\n".join(kept_lines).encode("utf-8")).hexdigest()[:16]


def _stable_cutlass_dsl_version(raw_value: str) -> str:
    """Stabilize ``cutlass_dsl_version`` against ephemeral dist-info files.

    FlashInfer hashes installed package files into semicolon-separated
    ``<pkg>==<ver>:<hash>`` entries. Ephemeral files such as ``uv_cache.json``
    (per-host ``uv`` install timestamps) or newly generated ``*.pyc`` bytecode
    cause identical multi-node wheel installs or restarts to miss the cache.
    Replace each package's hash with a deterministic digest over its non-ephemeral
    ``RECORD`` entries so real package or file changes still invalidate caches.
    """
    parts: list[str] = []
    for entry in raw_value.split(";"):
        spec, sep, _raw_hash = entry.partition(":")
        if not sep or "==" not in spec:
            parts.append(entry)
            continue
        pkg_name, version = spec.split("==", 1)
        stable_digest = _stable_package_record_digest(pkg_name.strip(), version.strip())
        if stable_digest is None:
            parts.append(entry)
        else:
            parts.append(f"{spec}:{stable_digest}")
    return ";".join(parts)


def _stable_autotune_metadata(metadata: dict[str, object]) -> dict[str, object]:
    if not isinstance(metadata, dict):
        return metadata
    raw_dsl = metadata.get("cutlass_dsl_version")
    if not isinstance(raw_dsl, str) or not raw_dsl:
        return metadata
    stable_dsl = _stable_cutlass_dsl_version(raw_dsl)
    if stable_dsl == raw_dsl:
        return metadata
    updated = dict(metadata)
    updated["cutlass_dsl_version"] = stable_dsl
    return updated


@contextlib.contextmanager
def _stable_flashinfer_metadata(tuner) -> Generator[None]:
    """Stabilize FlashInfer's private ``_collect_metadata`` during cache save/load.

    Temporary shim until upstream FlashInfer excludes ephemeral installer and
    bytecode files (``uv_cache.json``, ``INSTALLER``, ``*.pyc``) from its
    environment hash.
    """
    modules = []
    seen_ids: set[int] = set()
    for mod in (_autotuner, sys.modules.get(type(tuner).__module__)):
        if mod is None or id(mod) in seen_ids:
            continue
        if callable(getattr(mod, "_collect_metadata", None)):
            modules.append((mod, mod._collect_metadata))
            seen_ids.add(id(mod))
    if not modules:
        yield
        return
    try:
        for mod, original in modules:
            mod._collect_metadata = (
                lambda *args, orig=original, **kwargs: _stable_autotune_metadata(
                    orig(*args, **kwargs)
                )
            )
        yield
    finally:
        for mod, original in modules:
            mod._collect_metadata = original


def autotune_cache_path(cache_key: dict[str, object]) -> str | None:
    """Build a cache path from model/layout facts and FlashInfer metadata.

    Args:
        cache_key: JSON-serializable model, backend, and parallel-layout facts.

    Returns:
        Cache filename, or None when FlashInfer is unavailable.
    """
    if _autotuner is None:
        return None

    payload = {
        "config": cache_key,
        "environment": _stable_autotune_metadata(_autotuner._collect_metadata()),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:24]
    root = os.environ.get(_AUTOTUNE_CACHE_DIR_ENV)
    if not root:
        cache_home = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
        root = os.path.join(cache_home, "tokenspeed", "flashinfer-autotune")
    return os.path.join(root, digest, "autotune_configs.json")


def set_autotune_max_num_tokens(num_tokens: int) -> None:
    """Set the token ceiling for MoE and token-row GEMM tuning buckets.

    Call once at startup, before :func:`autotune` is first entered. The value must stay
    constant for the process lifetime: flashinfer builds the bucket *mapper*
    from it and consults that mapper on every serving call to compute the
    tactic cache key, so a value derived from the current batch makes lookups
    resolve to the wrong bucket.

    Args:
        num_tokens: Token ceiling supplied by the runtime at startup.
    """
    global _autotune_max_num_tokens
    _autotune_max_num_tokens = int(num_tokens)


def get_autotune_max_num_tokens() -> int:
    """Token ceiling for MoE and token-row GEMM tuning buckets.

    Returns:
        The configured token ceiling, or the default before startup configuration.
    """
    return _autotune_max_num_tokens


@contextlib.contextmanager
def autotune(
    *,
    tune_mode: bool,
    tuning_buckets: tuple[int, ...] | None,
    round_up: bool | None,
) -> Generator[None]:
    """Enable kernel autotuning for the enclosed block, process-wide.

    Kernels invoked inside the block profile their candidate tactics and cache
    the winner per shape bucket; outside it they are a cache lookup with a
    heuristic fallback. Token-row GEMMs expose the configured capacity even
    when their first input is small. Explicit buckets still take precedence.
    A no-op when the tuning backend is unavailable.

    Args:
        tune_mode: Profile missing configs when true; lookup only when false.
        tuning_buckets: Explicit token counts overriding the native buckets.
        round_up: How inputs between explicit buckets map to them.

    Yields:
        ``None``; tuning is disabled again when the block exits, including on
        error.
    """
    if _autotuner is None:
        yield
        return
    if tune_mode:
        # FI 0.6.18: TGV tactics 16-28 are 2-CTA and can fail during replay.
        # The heuristic uses 1-CTA tactic 1. Keep this blocklist after tuning.
        # It binds FI's tuner only. FI 0.7.2.post1 runs TGV as a CuTe DSL
        # rewrite of that C++ kernel, and mm() launches three of its 2-CTA
        # tiles directly for decode GEMMs on small weights (README "Decode
        # GEMMs on small weights" in ops/gemm); test_bf16_tgv_decode_gemm.py
        # replays them from captured graphs, alone and in a chain of PDL
        # kernels.
        tuner = _autotuner.AutoTuner.get()
        tuner._blocklist._invalid.setdefault("bf16_gemm::TGVRunner", set()).update(
            range(16, 29)
        )
    candidates = _ep_moe_candidates() if tune_mode else contextlib.nullcontext()
    cache = _reuse_autotune_cache() if tune_mode else contextlib.nullcontext()
    gemms = _gemm_token_buckets() if tune_mode else contextlib.nullcontext()
    with (
        cache,
        candidates,
        gemms,
        _autotuner.autotune(
            tune_mode, tuning_buckets=tuning_buckets, round_up=round_up
        ),
    ):
        if tune_mode:
            yield
            return
        # FlashInfer's autotune(False) keeps an enclosing tuning scope's
        # is_tuning_mode; a lookup-only block must not profile.
        tuner = _autotuner.AutoTuner.get()
        previous, tuner.is_tuning_mode = tuner.is_tuning_mode, False
        try:
            yield
        finally:
            tuner.is_tuning_mode = previous


@contextlib.contextmanager
def untuned(*ops: str) -> Generator[None]:
    """Use cached or heuristic tactics for ``ops`` in the block, even inside an
    enclosing tuning block (FlashInfer ``custom_op`` names).

    Args:
        ops: Operations that must not be profiled here.

    Yields:
        ``None``; the enclosing tuning mode applies again on exit.
    """
    if _autotuner is None:
        yield
        return
    with _autotuner.autotune(False, skip_ops=set(ops)):
        yield


def set_autotune_process_group(process_group) -> None:
    """Average per-tactic profile timings across ``process_group`` ranks.

    Ranks must profile the same ops in the same order. Cache hits are agreed
    across the group. Clear the group after tuning. A no-op without FlashInfer.

    Args:
        process_group: A ``torch.distributed`` process group covering the
            ranks that tune together (prefer a CPU/gloo group), or ``None``
            to restore independent per-rank tuning.
    """
    global _autotune_process_group
    _autotune_process_group = process_group
    if _autotuner is not None:
        _autotuner.set_autotune_process_group(process_group)


def _install_autotune_cache_bytes(path: str, payload: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Multiple local ranks share the path; readers must see a complete file.
    tmp = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
    try:
        with tmp:
            tmp.write(payload)
        os.replace(tmp.name, target)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _mirror_autotune_cache(
    path: str,
    payload: bytes | None,
    process_group: dist.ProcessGroup | None,
    owner_rank: int,
) -> bool:
    if process_group is not None:
        payload_box = [payload]
        dist.broadcast_object_list(payload_box, src=owner_rank, group=process_group)
        payload = payload_box[0]
    if payload is None:
        return False
    try:
        _install_autotune_cache_bytes(path, payload)
    except OSError:
        logger.warning(f"Could not mirror FlashInfer cache to {path}", exc_info=True)
        return False
    return True


def _autotuner_available(process_group: dist.ProcessGroup | None) -> bool:
    available = _autotuner is not None
    if process_group is not None:
        rank_states = [False] * dist.get_world_size(process_group)
        dist.all_gather_object(rank_states, available, group=process_group)
        if any(rank_states) and not all(rank_states):
            raise RuntimeError("FlashInfer availability differs across tuning ranks")
    return available


def load_autotune_cache(
    path: str | None,
    process_group: dist.ProcessGroup | None,
    owner_rank: int,
) -> bool:
    """Load the owner's cache consistently without rewriting existing files.

    Args:
        path: Local cache filename, or None to start without a cache.
        process_group: CPU group sharing tactics, or None for a single rank.
        owner_rank: Global rank whose file is authoritative.

    Returns:
        Whether every rank loaded the cache. Otherwise all ranks tune cold.
    """
    if not _autotuner_available(process_group):
        return False
    try:
        tuner = _autotuner.AutoTuner.get()
        tuner.clear_cache()
    except Exception:
        if process_group is not None:
            raise
        logger.warning("Could not initialize FlashInfer autotune cache", exc_info=True)
        return False
    loaded = False
    if path is not None:
        payload = None
        is_owner = process_group is None or dist.get_rank() == owner_rank
        if is_owner:
            try:
                payload = Path(path).read_bytes()
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning(f"Could not read FlashInfer cache {path}", exc_info=True)
        if process_group is not None:
            payload_box = [payload]
            dist.broadcast_object_list(payload_box, src=owner_rank, group=process_group)
            payload = payload_box[0]
        if payload is not None:
            try:
                # All ranks load the broadcast bytes; a rewrite cannot split them.
                with (
                    _stable_flashinfer_metadata(tuner),
                    tempfile.NamedTemporaryFile() as tmp,
                ):
                    tmp.write(payload)
                    tmp.flush()
                    loaded = bool(tuner.load_configs(tmp.name))
            except Exception:
                logger.warning(f"Could not load FlashInfer cache {path}", exc_info=True)
    if process_group is not None:
        rank_states = [False] * dist.get_world_size(process_group)
        dist.all_gather_object(rank_states, loaded, group=process_group)
        loaded = all(rank_states)
    if loaded:
        logger.info(f"loaded FlashInfer autotune cache from {path}")
    else:
        # Partial loads must not let ranks enter different timing collectives.
        tuner.clear_cache()
    return loaded


def save_autotune_cache(
    path: str | None,
    process_group: dist.ProcessGroup | None,
    owner_rank: int,
) -> bool:
    """Save the owner's merged tactics and mirror the resulting file to peers.

    Args:
        path: Local cache filename, or None to skip persistence.
        process_group: CPU group sharing tactics, or None for a single rank.
        owner_rank: Global rank that writes the cache.

    Returns:
        Whether the saved cache was installed locally. Write failures are logged.
    """
    if path is None:
        return False
    if not _autotuner_available(process_group):
        return False
    payload = None
    try:
        tuner = _autotuner.AutoTuner.get()
        with (
            _stable_flashinfer_metadata(tuner),
            tempfile.NamedTemporaryFile() as tmp,
        ):
            tuner.save_configs(tmp.name)
            payload = Path(tmp.name).read_bytes()
    except Exception:
        logger.warning(f"Could not save FlashInfer cache {path}", exc_info=True)
    if process_group is not None:
        payloads = [None] * dist.get_world_size(process_group)
        dist.all_gather_object(payloads, payload, group=process_group)
        payload = None
        if dist.get_rank() == owner_rank and all(p is not None for p in payloads):
            try:
                # MoE cache keys include TP/EP rank: keep every rank's entries.
                merged = {}
                for rank_payload in payloads:
                    merged.update(json.loads(rank_payload))
                payload = json.dumps(merged).encode()
            except (ValueError, TypeError):
                logger.warning(
                    f"Could not merge FlashInfer cache {path}", exc_info=True
                )
    return _mirror_autotune_cache(path, payload, process_group, owner_rank)


def is_autotuning() -> bool:
    """Whether FlashInfer may profile missing choices in the current context."""
    return _autotuner is not None and _autotuner.AutoTuner.get().is_tuning_mode

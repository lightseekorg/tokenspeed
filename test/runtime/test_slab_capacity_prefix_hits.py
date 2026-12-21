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

"""E2E: the M12 hybrid-slab KV layout's capacity gain shows up as prefix-cache hits.

The slab layout shares one K/V slab between one layer from each attention
group, doubling the page pool in tokens at the same byte budget. This test
boots the SAME commit twice (slab: natural; legacy: predicate nulled via an
env-injected sitecustomize) and asserts the gain twice over: directly, via
the cache capacity the engine registers with (``kv_cache_size_tokens``)
doubling, and behaviorally, via
the round-2 prefix-hit-rate contrast (slab keeps the working set cached;
the legacy arm's halved pool recycles it before reuse).

Requires the grouped-cache tokenspeed_engine.scheduler extension.

Usage:
    cd test/runtime
    python3 -m pytest test_slab_capacity_prefix_hits.py -v
"""

import functools
import math
import os
import shutil
import sys
import tempfile

import pytest
import torch

# Repository root on sys.path so ``test.runners`` resolves.
sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
)
from test.runners import get_dtype_str  # noqa: E402

# CI registration (AST-parsed, runtime no-op).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(
    est_time=900,
    suite="runtime-prefix-cache-e2e",
    exclusive_gpu="starts an engine, which sizes its cache from device free memory",
)

from tokenspeed.runtime.entrypoints.wire_driver import (  # noqa: E402
    WireDriver,
    generate_request,
)

_MODEL = "openai/gpt-oss-20b"
# 130 numbered sentences tokenize to ~2074 tokens with the gpt-oss tokenizer;
# the runtime band below guards against tokenizer drift (staying under 2270
# keeps the slab-arm hit floor above 0.9 despite the M9 32-page match cap).
_SENTENCES_PER_PROMPT = 130
_APPROX_PROMPT_TOKENS = 2074
_PROMPT_TOKENS_MIN = 1900
_PROMPT_TOKENS_MAX = 2270

# Persistent prefix footprint is one full-history copy per prompt. Sliding
# prefill pages are transient and no longer determine whether the repeated
# working set remains cached.
_APPROX_CACHED_TOKENS = _APPROX_PROMPT_TOKENS
# Persistent footprint as a fraction of the measured slab pool: below the
# recycling cliff on the slab arm, ~1.44x the halved legacy pool.
_TARGET_POOL_FILL = 0.72
_NUM_PROMPTS_MIN = 8
_NUM_PROMPTS_MAX = 120

_SAMPLING = {"max_new_tokens": 4, "temperature": 0}

_WORDS = [
    "amber",
    "birch",
    "cobalt",
    "damson",
    "ember",
    "fennel",
    "garnet",
    "hazel",
    "indigo",
    "juniper",
    "kestrel",
    "larch",
    "mallow",
    "nutmeg",
]

# Injected into engine subprocesses via PYTHONPATH for the legacy arm only:
# the layout decision is made inside SPAWNED subprocesses, which a patch in
# this process cannot reach; a sitecustomize runs at every child's startup.
_LEGACY_SITECUSTOMIZE = '''\
"""Force the legacy (pre-M12) per-layer KV buffer layout in this interpreter.

Injected by test_slab_capacity_prefix_hits.py. Active only when
TOKENSPEED_FORCE_LEGACY_KV_LAYOUT=1; always chains to the next sitecustomize
on sys.path (Python only imports the first one).
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def _chain_next_sitecustomize():
    for entry in sys.path:
        if not entry or os.path.abspath(entry) == _HERE:
            continue
        cand = os.path.join(entry, "sitecustomize.py")
        if os.path.isfile(cand):
            with open(cand) as f:
                src = f.read()
            g = {"__name__": "sitecustomize", "__file__": cand}
            exec(compile(src, cand, "exec"), g)
            return


_chain_next_sitecustomize()

if os.environ.get("TOKENSPEED_FORCE_LEGACY_KV_LAYOUT") == "1":
    # The only consumer (recipes/ordinary.py) binds hybrid_slab_group_size
    # by a function-local from-import at call time, so patching the defining
    # publish module is enough. Re-assert on EVERY hook fire rather than
    # mark-and-skip: a module is registered in sys.modules while its body is
    # still executing, so an early patch (fired by one of the module's own
    # imports) is silently overwritten when its from-import line runs --
    # only a later re-assert survives.
    _TARGETS = (
        "tokenspeed.runtime.layers.attention.kv_cache.recipes.spec",
    )

    def _null_predicate(*a, **k):
        return None

    def _null_slab_predicate():
        for name in _TARGETS:
            mod = sys.modules.get(name)
            if mod is None:
                continue
            if getattr(mod, "hybrid_slab_group_size", None) is not _null_predicate:
                mod.hybrid_slab_group_size = _null_predicate

    class _LegacyLayoutHook:
        """meta_path hook: patch targets lazily on every uncached import."""

        def find_spec(self, name, path=None, target=None):
            _null_slab_predicate()
            return None  # never handles the import itself

    sys.meta_path.insert(0, _LegacyLayoutHook())
    _null_slab_predicate()
'''


def _build_prompt(i: int) -> str:
    """A ~2074-token prompt, distinct per ``i`` from the first sentence on;
    varied text avoids the greedy-logit ties repeated filler produces."""
    parts = [f"Ledger {i} opens with a fresh manifest of arrivals."]
    for j in range(_SENTENCES_PER_PROMPT):
        word = _WORDS[j % len(_WORDS)]
        parts.append(
            f"Entry {i}-{j}: the {word} shipment number "
            f"{i * 7 + j * 3 + 3} arrived intact."
        )
    parts.append(f"Ledger {i} summary: report the last entry number only.")
    return " ".join(parts)


def _make_engine() -> WireDriver:
    return WireDriver(
        [
            "--disable-autotune",
            "--model",
            _MODEL,
            "--dtype",
            get_dtype_str(torch.bfloat16),
            "--seed",
            "42",
            "--enable-prefix-caching",
            # resolve_cache would auto-enable kvstore, tripping the slab guard
            # (per-layer L2 host copies would alias shared slabs).
            "--disable-kvstore",
            "--max-model-len",
            "8192",
            "--max-num-seqs",
            "2",
            # Shared byte budget; the profiled pool also depends on free GPU
            # memory at boot, hence K is sized from the measured capacity.
            "--gpu-memory-utilization",
            "0.165",
            "--moe-backend",
            "auto",  # our tree lacks upstream flashinfer_mxfp4
            "--disable-prefill-graph",
        ],
        num_engines=1,
        routing="round_robin",
        startup_timeout_s=3600,
    )


@functools.cache
def _tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(_MODEL)


def _capacity(engine: WireDriver) -> int:
    """The tokens the engine's cache holds."""
    return int(engine.engines()[0]["kv_cache_size_tokens"])


def _run_round(engine: WireDriver, prompts: list) -> tuple:
    """Generate every prompt once; return (cached_tokens, prompt_tokens) sums."""
    total_cached = 0
    total_prompt = 0
    for prompt in prompts:
        [completion] = engine.generate(
            [generate_request(_tokenizer().encode(prompt), _SAMPLING)]
        )
        prompt_tokens = completion.prompt_tokens
        if not _PROMPT_TOKENS_MIN <= prompt_tokens <= _PROMPT_TOKENS_MAX:
            # Not a bare assert: must survive python -O.
            raise AssertionError(
                f"prompt tokenized to {prompt_tokens} tokens, outside the "
                f"proven regime [{_PROMPT_TOKENS_MIN}, {_PROMPT_TOKENS_MAX}];"
                " retune _SENTENCES_PER_PROMPT"
            )
        total_cached += completion.cached_tokens
        total_prompt += prompt_tokens
    return total_cached, total_prompt


def _measure_arm(engine: WireDriver, num_prompts: int, tag: str) -> tuple:
    """Two sequential rounds over the same prompts; return (r1_ratio, r2_ratio)."""
    prompts = [_build_prompt(i) for i in range(num_prompts)]
    cached1, prompt1 = _run_round(engine, prompts)
    cached2, prompt2 = _run_round(engine, prompts)
    print(
        f"[{tag}] K={num_prompts} round-1 cached/prompt: {cached1}/{prompt1} "
        f"round-2 cached/prompt: {cached2}/{prompt2} = {cached2 / prompt2:.3f}"
    )
    return cached1 / prompt1, cached2 / prompt2


@pytest.mark.skipif(not (torch.cuda.is_available()), reason=("CUDA is required"))
class TestSlabCapacityPrefixHits:
    """Same commit, same byte budget, same workload: the slab arm keeps the
    working set cached; the legacy arm's halved pool LRU-cycles it."""

    def setup_method(self):
        pytest.importorskip(
            "tokenspeed_engine.scheduler",
            reason="tokenspeed_engine.scheduler ext is not installed",
            exc_type=ImportError,
        )
        if os.environ.get("TOKENSPEED_CI_SMALL_KV_SIZE"):
            pytest.skip(
                "TOKENSPEED_CI_SMALL_KV_SIZE pins the token pool for both "
                "layouts, erasing the capacity contrast under test"
            )

    def test_slab_layout_doubles_capacity_and_prefix_hits(self):
        # --- Arm 1: natural slab layout ---
        engine = _make_engine()
        try:
            slab_capacity = _capacity(engine)
            num_prompts = math.ceil(
                _TARGET_POOL_FILL * slab_capacity / _APPROX_CACHED_TOKENS
            )
            if not _NUM_PROMPTS_MIN <= num_prompts <= _NUM_PROMPTS_MAX:
                pytest.skip(
                    f"measured slab pool ({slab_capacity} tokens) needs "
                    f"K={num_prompts} prompts, outside "
                    f"[{_NUM_PROMPTS_MIN}, {_NUM_PROMPTS_MAX}]; free GPU "
                    "memory is too far from the proven regime"
                )
            print(f"[slab layout] max_total_num_tokens={slab_capacity}")
            r1_slab, r2_slab = _measure_arm(engine, num_prompts, "slab layout")
        finally:
            engine.shutdown()
        # Prompts are distinct from the first sentence on, so no page-aligned
        # prefix can match cold: this pins cached_tokens to real cache reuse.
        _pytest_first_1 = r1_slab
        _pytest_second_2 = 0
        _pytest_msg_3 = f"slab round 1 must be cold, got ratio {r1_slab:.3f}"
        assert _pytest_first_1 == _pytest_second_2, _pytest_msg_3
        # Expected ~0.99 (M9 cap: 2048 of ~2074 tokens); 0.9 leaves margin
        # for tokenizer drift within the guarded band.
        _pytest_a_4 = r2_slab
        _pytest_b_5 = 0.9
        _pytest_msg_6 = (
            f"slab layout: round-2 hit ratio {r2_slab:.3f} below 0.9 -- "
            "working set no longer resident, capacity gain regressed"
        )
        assert _pytest_a_4 >= _pytest_b_5, _pytest_msg_6

        # --- Arm 2: legacy layout forced on the same commit ---
        tmpdir = tempfile.mkdtemp(prefix="ts_legacy_kv_site_")
        old_pythonpath = os.environ.get("PYTHONPATH")
        old_flag = os.environ.get("TOKENSPEED_FORCE_LEGACY_KV_LAYOUT")
        try:
            with open(os.path.join(tmpdir, "sitecustomize.py"), "w") as f:
                f.write(_LEGACY_SITECUSTOMIZE)
            os.environ["PYTHONPATH"] = tmpdir + (
                os.pathsep + old_pythonpath if old_pythonpath else ""
            )
            os.environ["TOKENSPEED_FORCE_LEGACY_KV_LAYOUT"] = "1"
            engine = _make_engine()
            try:
                legacy_capacity = _capacity(engine)
                print(f"[legacy layout] max_total_num_tokens={legacy_capacity}")
                cap_ratio = slab_capacity / legacy_capacity
                # gpt-oss pairs 12 sliding with 12 full layers -> exactly 2x;
                # the band tolerates free-memory drift between the two boots.
                _pytest_expr_13 = 1.9 <= cap_ratio <= 2.1
                _pytest_msg_14 = (
                    f"slab/legacy capacity ratio {cap_ratio:.3f} "
                    f"({slab_capacity}/{legacy_capacity}) outside [1.9, 2.1] "
                    "-- either the slab sizing regressed or the legacy "
                    "forcing did not reach the engine subprocesses"
                )
                assert _pytest_expr_13, _pytest_msg_14
                r1_leg, r2_leg = _measure_arm(engine, num_prompts, "legacy layout")
            finally:
                engine.shutdown()
        finally:
            if old_pythonpath is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = old_pythonpath
            if old_flag is None:
                os.environ.pop("TOKENSPEED_FORCE_LEGACY_KV_LAYOUT", None)
            else:
                os.environ["TOKENSPEED_FORCE_LEGACY_KV_LAYOUT"] = old_flag
            shutil.rmtree(tmpdir, ignore_errors=True)
        _pytest_first_7 = r1_leg
        _pytest_second_8 = 0
        _pytest_msg_9 = f"legacy round 1 must be cold, got ratio {r1_leg:.3f}"
        assert _pytest_first_7 == _pytest_second_8, _pytest_msg_9
        # ~1.44x the halved pool + same-order revisit recycles every cached
        # prefix before reuse; 0.2 is the collapse bound (expected ~0).
        _pytest_a_10 = r2_leg
        _pytest_b_11 = 0.2
        _pytest_msg_12 = (
            f"legacy layout: round-2 hit ratio {r2_leg:.3f} above 0.2 -- "
            "the halved pool unexpectedly held the working set"
        )
        assert _pytest_a_10 <= _pytest_b_11, _pytest_msg_12


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", *sys.argv[1:]]))

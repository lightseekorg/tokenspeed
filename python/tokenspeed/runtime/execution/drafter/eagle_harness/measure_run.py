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

"""EAGLE-Harness cost measurement driver.

    python -m tokenspeed.runtime.execution.drafter.eagle_harness.measure_run \\
        --model <target> --draft-model <EAGLE-4 draft> --run-dir <dir> \\
        --tp-size 4 --compute-intensity chain_intensity --topk 1 \\
        --num-steps 15 --num-draft-tokens 16 --max-bs 8 --mamba-ssm-dtype float32 \\
        --attention-backend trtllm --kv-cache-dtype auto

For each sampled batch size the driver writes ``config/measure_config.json``,
serves that many identical greedy requests on an exec-mode-2 engine (whose
rounds record the draft and verify stage samples, see :mod:`measurement`),
then times one attention layer of the target's verify and of the draft's
lanes over the context range with the kernels serving runs
(:func:`attention_samples`), and processes everything into
``cost/bs_<n>/model_{slm,llm}`` (:mod:`cost`). A batch whose averages do not
converge is measured again (three retries).

The round pass (``--pass round``; ``all`` runs both, the default only the
cost data) serves on an exec-mode-0 engine of serving's configuration (same
graphs, attention and sampling backends) with
``TOKENSPEED_EAGLE_HARNESS_W_POLICY=sweep``, which runs every verify cap in
turn and times each decode graph's round on the GPU: for each batch size
(every decode graph's) and prompt length, that many requests of fresh
tokens. The fit (:func:`fit_rounds`: every round sample file in the run
directory of one config) replaces ``cost/round_costs.json``, which the
online verify width (``TOKENSPEED_EAGLE_HARNESS_W_POLICY=online``) prices
each cap with. Each round pass writes its own sample files, and the fit
reads each batch size's fastest lines of all of them
(:func:`round_costs.fit_round_costs`): run the round pass two times at
least, at the same ``--round-contexts`` (one sweep cannot tell a
disturbed batch size from a roofline's knee), and use a new run directory
after a code change that can alter the speed. A round pass of ``--round-batch-sizes`` (a run split across GPUs)
writes its samples only: ``--pass fit`` fits them once every part ran.

Serving reads the run directory as its ``--speculative-data-path``, with the
same draft shape, TP size, attention backends, KV-cache dtype and state dtype.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import uuid

import torch
from tokenspeed_kernel.ops.attention.mha import mha_decode_with_kvcache
from tokenspeed_kernel.ops.attention.mha.flashinfer import (
    trtllm_batch_decode_with_kv_cache,
)
from tokenspeed_kernel.ops.attention.tree import (
    tree_decode_attention,
    tree_decode_query_dtype,
    tree_window_attention,
)
from tokenspeed_kernel.ops.sampling.eagle_harness import (
    eagle_harness_device_chain_available,
    eagle_harness_policy_verify_cap_supported,
)

from tokenspeed.runtime.execution.drafter.eagle_harness.config import (
    check_chain_measure_shape,
    decode_graph_ladder,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (
    CHAIN_RULE_MAX_BATCH_SIZE,
    COST_BATCH_SIZES,
    MeasureRecord,
    max_batch_size,
    process_cache,
    process_model,
    process_query,
    save_records,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.measurement import (
    draft_widths,
    verify_widths,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.round_costs import (
    ROUND_SAMPLES_DIR,
    ROUND_SAMPLES_PREFIX,
    fit_round_costs,
    read_round_samples,
    round_samples,
    write_round_costs,
)
from tokenspeed.runtime.layers.attention.backends.paged.trtllm import (
    canonicalize_stride,
)
from tokenspeed.runtime.layers.attention.kernel_page_sizes import TRTLLM_MHA_PAGE_SIZE

# The KV-cache dtype each --kv-cache-dtype stores (fp8_e4m3 at unit scale).
_KV_CACHE_DTYPES = {"auto": torch.bfloat16, "fp8_e4m3": torch.float8_e4m3fn}
# Tokens a measured request may emit; the engine ends the batch with an EOS well before.
_MAX_NEW_TOKENS = 1024
_WORKSPACE_BYTES = 256 << 20
# The fixed prompt every measured request starts from.
_PROMPT = (
    "Please write a detailed, step-by-step explanation of how a modern operating "
    "system schedules threads across CPU cores, covering run queues, priorities, "
    "time slices, preemption, load balancing between cores, and how I/O-bound "
    "and CPU-bound workloads are treated differently. "
) * 8


def attention_samples(
    *,
    attention_backend: str,
    kv_cache_dtype: torch.dtype,
    batch_size: int,
    rows: int,
    window: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    sliding_window: int,
    context_step: int,
    context_stop: int,
    fast: bool,
    repeat: int,
    widths: list[int],
    category: str,
) -> list[MeasureRecord]:
    """One attention layer of the decode tree cascade over the context range:
    ``rows`` query rows per request against its ``kv_len``-key prefix (a
    sliding window decodes each row alone over the window ending there) plus
    its ``window``-key tree window. The prefix half is the one
    ``attention_backend`` serves with: ``trtllm`` the trtllm-gen decode,
    ``mha`` the Triton decode, with the sliding-window lanes folded into it as
    query heads (``MHAAttnBackend._tree_cascade``). Where a ``tree_decode``
    kernel serves the cache (``mha`` on gfx950), serving and this timing run
    it instead: one pass over the prefix and the window.

    Serving forwards all ``rows`` whatever the round's width, so one timing
    per context stands for every swept width.

    Returns:
        A sample per (context, width): microseconds over ``repeat`` layers.
    """
    device = torch.device("cuda")
    dtype = torch.bfloat16
    page = TRTLLM_MHA_PAGE_SIZE
    interval = context_step // (16 if fast else 32)
    lengths = [
        kv for kv in range(context_step // 2, context_stop + 1, interval)
        if kv >= context_step
    ]  # fmt: skip
    pages_per_req = math.ceil((context_stop + window) / page)
    num_pages = batch_size * pages_per_req
    k_rows = torch.randn(
        (num_pages * page, num_kv_heads, head_dim), device=device, dtype=dtype
    )
    if attention_backend not in ("trtllm", "mha"):
        raise ValueError(f"no tree cascade timing for {attention_backend!r}")
    trtllm = attention_backend == "trtllm"
    if trtllm and kv_cache_dtype != dtype:
        raise ValueError("the trtllm tree cascade times a model-dtype cache only")
    k_rows = k_rows.to(kv_cache_dtype)
    v_rows = torch.randn_like(k_rows, dtype=dtype).to(kv_cache_dtype)

    def paged(rows_: torch.Tensor) -> torch.Tensor:
        cache = rows_.view(-1, page, num_kv_heads, head_dim)
        if not trtllm:
            return cache
        cache = cache.permute(0, 2, 1, 3)
        return canonicalize_stride(cache) if num_kv_heads == 1 else cache

    k_cache, v_cache = paged(k_rows), paged(v_rows)
    page_table = torch.arange(num_pages, device=device, dtype=torch.int32).view(
        batch_size, pages_per_req
    )
    q = torch.randn(
        (batch_size * rows, num_q_heads, head_dim), device=device, dtype=dtype
    )
    workspace = torch.zeros(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    scale = head_dim**-0.5
    causal = sliding_window <= 0
    tree_q_dtype = (
        None
        if trtllm
        else tree_decode_query_dtype(
            kv_cache_dtype=kv_cache_dtype,
            activation_dtype=dtype,
            head_dim=head_dim,
            page_size=page,
            sliding_window=not causal,
        )
    )
    if tree_q_dtype is None and kv_cache_dtype != dtype:
        # The cascade's prefix decode reads the cache in the query's dtype.
        raise ValueError(f"no tree decode kernel serves a {kv_cache_dtype} cache")
    # Row r sees its path's window keys: a chain for verify rows, one ancestor per depth for lanes.
    if causal:
        bits = [(1 << (r + 1)) - 1 for r in range(rows)]
    else:
        bits = [
            sum(1 << (d * rows + r) for d in range(window // rows)) for r in range(rows)
        ]
    # Window key j is bit j % 64 of the row's word j // 64; bit 63 is the sign.
    words = [
        (b >> (64 * w)) & ((1 << 64) - 1)
        for b in bits
        for w in range((window + 63) // 64)
    ]
    mask = torch.tensor(
        [x - (1 << 64) if x >= 1 << 63 else x for x in words] * batch_size,
        dtype=torch.int64,
        device=device,
    )
    samples = []
    for kv_len in lengths:
        prefix = torch.full((batch_size,), kv_len, dtype=torch.int32, device=device)
        seq_lens = prefix + window
        if causal:
            tables, prefix_lens, q_len = page_table, prefix, rows
        else:
            tables = page_table.repeat_interleave(rows, dim=0)
            prefix_lens, q_len = prefix.repeat_interleave(rows), 1

        def prefix_half() -> tuple[torch.Tensor, torch.Tensor]:
            if not trtllm and not causal:
                # Lanes ride as query heads of one decode per request, as
                # serving folds them (MHAAttnBackend._lane_prefix_decode).
                heads = q.shape[1]
                folded = q.view(batch_size, rows, heads, head_dim).transpose(1, 2)
                out, lse = mha_decode_with_kvcache(
                    q=folded.reshape(batch_size, heads * rows, head_dim),
                    k_cache=k_cache,
                    v_cache=v_cache,
                    page_table=page_table,
                    cache_seqlens=prefix,
                    max_seqlen_k=context_stop + window,
                    max_seqlen_q=1,
                    window_left=sliding_window - 1,
                    return_lse=True,
                    softmax_scale=scale,
                    solution="triton",
                    block_draft=False,
                    batch_invariant=False,
                )
                out = out.view(batch_size, heads, rows, -1).transpose(1, 2)
                lse = lse.view(batch_size, heads, rows).transpose(1, 2)
                # The window kernel merges in base 2.
                return (
                    out.reshape(q.shape[0], heads, -1),
                    lse.reshape(q.shape[0], heads) * 1.4426950408889634,
                )
            if not trtllm:
                # Pinned to Triton as serving pins it (MHAAttnBackend._tree_cascade).
                out, lse = mha_decode_with_kvcache(
                    q=q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    page_table=tables,
                    cache_seqlens=prefix_lens,
                    max_seqlen_k=context_stop + window,
                    max_seqlen_q=q_len,
                    window_left=-1,
                    logit_cap=0.0,
                    sinks=None,
                    return_lse=True,
                    softmax_scale=scale,
                    solution="triton",
                    block_draft=False,
                    batch_invariant=False,
                )
                # The window kernel merges in base 2.
                return out, lse * 1.4426950408889634
            return trtllm_batch_decode_with_kv_cache(
                query=q,
                kv_cache=(k_cache, v_cache),
                workspace_buffer=workspace,
                block_tables=tables,
                seq_lens=prefix_lens,
                max_seq_len=context_stop + window,
                bmm1_scale=scale,
                bmm2_scale=1.0,
                out_dtype=dtype,
                q_len_per_req=q_len,
                window_left=-1 if causal else sliding_window - 1,
                return_lse=True,
            )

        def layer() -> torch.Tensor:
            if tree_q_dtype is not None:
                return tree_decode_attention(
                    q.to(tree_q_dtype), k_cache, v_cache, page_table, seq_lens, mask,
                    rows_per_req=rows, window=window,
                    max_seqlen_k=context_stop + window,
                    window_left=-1 if causal else sliding_window - 1,
                    sm_scale=scale,
                )  # fmt: skip
            out, lse = prefix_half()
            return tree_window_attention(
                q, k_rows, v_rows, page_table, seq_lens, mask, out, lse,
                rows_per_req=rows, window=window, causal_prefix=causal,
                page_size=page, sm_scale=scale,
            )  # fmt: skip

        layer()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repeat):
                layer()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        elapsed = max(int(start.elapsed_time(end) * 1000), 1)
        samples += [
            MeasureRecord(elapsed, repeat, width, kv_len, category, batch_size)
            for width in widths
        ]
    return samples


def _attention_config(config) -> tuple[int, int, int, int]:
    """(query heads, key/value heads, head dim, sliding window) of a model's
    full-attention layers."""
    text = getattr(config, "text_config", None) or config
    heads = text.num_attention_heads
    kv_heads = text.num_key_value_heads
    head_dim = getattr(text, "head_dim", None) or text.hidden_size // heads
    window = getattr(text, "sliding_window", None) or 0
    return heads, kv_heads, head_dim, window


def _full_attention_layers(config) -> int:
    """A hybrid model's softmax-attention layers, or every layer."""
    text = getattr(config, "text_config", None) or config
    # Nemotron-H's layer_types name block kinds, so a hybrid config's full_attention_layer_ids wins.
    layer_ids = getattr(text, "full_attention_layer_ids", None)
    if layer_ids is not None:
        return len(layer_ids)
    types = getattr(text, "layer_types", None)
    if types is None:
        return text.num_hidden_layers
    return sum(t == "full_attention" for t in types)


def measure_batch(args, engine, input_ids, batch_size, target_cfg, draft_cfg) -> bool:
    """Measure one batch size; whether its averages converged."""
    from tokenspeed.runtime.entrypoints.wire_driver import generate_request

    ci = args.compute_intensity
    # The verify window: the widest swept verify width.
    verify_num = max(verify_widths(batch_size, ci))
    config_dir = os.path.join(args.run_dir, "config")
    os.makedirs(config_dir, exist_ok=True)
    with open(os.path.join(config_dir, "measure_config.json"), "w") as f:
        # tp_size: the server refuses the cost data at another TP size.
        json.dump({"batch_size": batch_size, "tp_size": args.tp_size}, f)
    engine.generate(
        [
            generate_request(
                input_ids, {"temperature": 0.0, "max_new_tokens": _MAX_NEW_TOKENS}
            )
            for _ in range(batch_size)
        ]
    )
    test = os.path.join(args.run_dir, "test", f"bs_{batch_size}")
    cost = os.path.join(args.run_dir, "cost", f"bs_{batch_size}")
    drafts = draft_widths(batch_size, ci, args.topk)
    verifies = sorted(
        w for w in verify_widths(batch_size, ci) if w <= args.num_draft_tokens
    )
    heads, kv_heads, head_dim, _ = _attention_config(target_cfg)
    d_heads, d_kv_heads, d_head_dim, d_window = _attention_config(draft_cfg)
    tp = args.tp_size
    repeat = 8 if args.fast else 16
    if args.context_stop >= 16384:
        repeat = max(repeat // 2, 1)
    for kind, widths, rows, window, shape, sliding in (
        ("llm", verifies, args.num_draft_tokens, args.num_draft_tokens,
         (heads, kv_heads, head_dim), 0),
        ("slm", drafts, args.topk, (args.num_steps - 1) * args.topk,
         (d_heads, d_kv_heads, d_head_dim), d_window),
    ):  # fmt: skip
        records = attention_samples(
            attention_backend=args.attention_backend,
            kv_cache_dtype=_KV_CACHE_DTYPES[args.kv_cache_dtype], batch_size=batch_size, rows=rows, window=window,
            num_q_heads=shape[0] // tp, num_kv_heads=max(1, shape[1] // tp),
            head_dim=shape[2], sliding_window=sliding, context_step=args.context_step,
            context_stop=args.context_stop, fast=args.fast, repeat=repeat,
            widths=widths, category=f"cache_{kind}",
        )  # fmt: skip
        save_records(test, records)
    rates = []
    for kind, widths, max_q, layers, window_layers, sliding in (
        ("slm", drafts, args.topk, 1, 1 if d_window else 0, d_window),
        ("llm", verifies, verify_num, _full_attention_layers(target_cfg), 0, 0),
    ):
        rates.append(process_cache(
            os.path.join(test, f"cache_{kind}"), os.path.join(cost, f"cache_{kind}"),
            widths=widths, max_query_length=max_q, cache_length_step=args.context_step,
            cache_length_stop=args.context_stop, batch_size=batch_size, fast=args.fast,
        ) < (0.20 if args.fast else 0.25))  # fmt: skip
        rates.append(process_query(
            os.path.join(test, f"model_{kind}"), os.path.join(cost, f"cache_{kind}"),
            os.path.join(cost, f"query_{kind}"), widths=widths,
            cache_length_step=args.context_step, attention_layers=layers,
            batch_size=batch_size, loose=kind == "slm" and (not args.fast or tp > 1),
            window_layers=window_layers, window=sliding,
        ) < 0.30)  # fmt: skip
        process_model(
            os.path.join(cost, f"query_{kind}"), os.path.join(cost, f"cache_{kind}"),
            os.path.join(cost, f"model_{kind}"), widths=widths,
            max_query_length=max_q, cache_length_step=args.context_step,
            attention_layers=layers, batch_size=batch_size,
            window_layers=window_layers, window=sliding,
        )  # fmt: skip
    return all(rates)


def engine_argv(
    args: argparse.Namespace, max_model_len: int, exec_mode: int
) -> list[str]:
    """The measuring engine's command line (the cost data's exec mode 2, the
    round pass's 0): serving's draft shape, TP size, attention backend,
    KV-cache and state dtypes. The cost data's verifies are greedy argmax;
    the round pass runs serving's sampling backend and capture size
    (``--sampling-backend``, ``--max-cudagraph-capture-size``; the server's
    defaults when unset)."""
    serving = ["--sampling-backend", "greedy"]
    if exec_mode == 0:
        serving = []
        if args.sampling_backend is not None:
            serving += ["--sampling-backend", args.sampling_backend]
        if args.max_cudagraph_capture_size is not None:
            serving += [
                "--max-cudagraph-capture-size",
                str(args.max_cudagraph_capture_size),
            ]
    return [
        "--model", args.model, "--attn-tp-size", str(args.tp_size),
        "--dtype", "bfloat16", "--max-model-len", str(max_model_len),
        "--max-num-seqs", str(args.max_bs), "--attention-backend", args.attention_backend,
        "--kv-cache-dtype", args.kv_cache_dtype,
        *serving, "--disable-kvstore",
        "--speculative-algorithm", "EAGLE4",
        "--speculative-draft-model-path", args.draft_model,
        "--speculative-eagle-topk", str(args.topk),
        "--speculative-num-steps", str(args.num_steps),
        "--speculative-num-draft-tokens", str(args.num_draft_tokens),
        "--speculative-exec-mode", str(exec_mode), "--speculative-data-path", args.run_dir,
        "--speculative-compute-intensity", args.compute_intensity,
        "--log-level", "warning", "--mamba-ssm-dtype", args.mamba_ssm_dtype,
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
    ]  # fmt: skip


def round_batch_sizes(args: argparse.Namespace, ladder: list[int]) -> list[int]:
    """The round pass's batch sizes within ``--start-bs``..``--max-bs``: the
    decode graphs' padded batches the engine captures (``ladder``), or those
    of ``--round-batch-sizes``. Another size's rounds pad to a larger graph
    or run eagerly, which the fit drops (:func:`round_costs.round_samples`)."""
    sizes = set(ladder)
    if args.round_batch_sizes:
        asked = {int(bs) for bs in args.round_batch_sizes.split(",")}
        if asked - sizes:
            print(
                f"[measure] rounds: skipping batch sizes {sorted(asked - sizes)}, "
                f"no decode graph's (the engine captures {ladder})",
                flush=True,
            )
        sizes &= asked
    return sorted(bs for bs in sizes if args.start_bs <= bs <= args.max_bs)


def _sample_files(sample_dir: str) -> list[tuple[str, dict]]:
    """The round sample files in ``sample_dir`` and their headers (each
    file's first line, see :class:`round_costs.RoundTimer`), oldest first."""
    files = []
    names = sorted(os.listdir(sample_dir)) if os.path.isdir(sample_dir) else []
    for name in names:
        if not (name.startswith(ROUND_SAMPLES_PREFIX) and name.endswith(".jsonl")):
            continue
        path = os.path.join(sample_dir, name)
        try:
            with open(path) as f:
                line = f.readline()
        except FileNotFoundError:  # A concurrent cut-short sweep removed it.
            continue
        header = json.loads(line) if line.strip() else {}
        if header.get("t") == "h":
            files.append((path, header))
    return sorted(files, key=lambda file: file[1]["time"])


def fit_rounds(run_dir: str) -> str:
    """Fit the round sample files in ``run_dir`` of the newest one's config
    (every round pass's of it, each batch size's fastest lines:
    :func:`round_costs.fit_round_costs`) into ``cost/round_costs.json``,
    replacing it; returns its path. Exits, leaving
    any earlier file, when no samples are there, the fit refuses (naming the
    batch sizes to measure again) or no decode graph's rounds price."""
    sample_dir = os.path.join(run_dir, ROUND_SAMPLES_DIR)
    files = _sample_files(sample_dir)
    if not files:
        raise SystemExit(f"round fit: no round samples in {sample_dir}")
    config = files[-1][1].get("config")
    paths = [path for path, header in files if header.get("config") == config]
    if len(paths) < len(files):
        print(
            f"[measure] rounds: fitting the {len(paths)} sample files of the "
            f"newest one's config, not the {len(files) - len(paths)} of others",
            flush=True,
        )
    records = read_round_samples(paths)
    try:
        fitted = fit_round_costs(records)
    except ValueError as e:
        raise SystemExit(
            f"round fit: {e} (--pass round --round-batch-sizes, then --pass "
            "fit; where that reads the same, a line reads fast: run the round "
            "pass two times in a new run directory); the round costs are "
            "unchanged"
        ) from None
    if not fitted["graph"]:
        timed = sum(r.get("t") == "r" for r in records)
        raise SystemExit(
            f"round fit: no decode graph priced: of {timed} timed rounds "
            f"{len(round_samples(records))} were undisturbed decode graph rounds "
            "at their padded batch with a short host gap, too few per graph and "
            "width (round_costs.fit_round_costs); the round costs are unchanged"
        )
    path = write_round_costs(os.path.join(run_dir, "cost"), fitted)
    keys = sorted(int(k) for k in fitted["graph"])
    print(
        f"[measure] rounds: wrote {path} from {len(paths)} sample files, "
        f"graph batches {keys}",
        flush=True,
    )
    return path


def measure_rounds(args: argparse.Namespace, input_ids: list[int]) -> list[str]:
    """The round pass (see the module): serve each batch size at each prompt
    length on a sweeping exec-mode-0 engine, which writes the rounds'
    samples; returns its sample files. Exits when the engine could not
    sweep."""
    from tokenspeed.runtime.entrypoints.wire_driver import WireDriver, generate_request
    from tokenspeed.runtime.utils.server_args import prepare_server_args

    # The sweep's preconditions known before an engine starts (it warns of
    # the rest and then writes no samples).
    if args.compute_intensity == "chain_intensity":
        raise SystemExit("--pass round: chain_intensity rounds verify the full window")
    if eagle_harness_device_chain_available():
        raise SystemExit("--pass round: device-chained rounds verify the full window")
    if not eagle_harness_policy_verify_cap_supported():
        raise SystemExit("--pass round: the policy kernels do not read a verify cap")
    contexts = [int(c) for c in args.round_contexts.split(",")]
    new_tokens = args.round_new_tokens
    max_model_len = max(contexts) + new_tokens + 4 * args.num_draft_tokens
    argv = engine_argv(args, max_model_len, exec_mode=0) + ["--disable-prefix-caching"]
    runs = [
        (batch_size, context)
        for batch_size in round_batch_sizes(
            args, decode_graph_ladder(prepare_server_args(argv))
        )
        for context in contexts
        if batch_size * (context + new_tokens) <= args.round_token_budget
    ]
    if not runs:
        raise SystemExit(
            "--pass round: no decode graph's batch size and --round-contexts "
            "prompt length within --round-token-budget"
        )
    sample_dir = os.path.join(args.run_dir, ROUND_SAMPLES_DIR)
    # Each request's prompt starts at its own token of the repeated text, so
    # the batch's trees (and their verify widths) differ as a served batch's.
    reps = -(-max(contexts) // max(len(input_ids), 1)) + 1
    tokens = input_ids * reps
    sweep = uuid.uuid4().hex
    engine = WireDriver(
        argv,
        num_engines=1,
        routing="round_robin",
        startup_timeout_s=3600,
        env={
            "TOKENSPEED_EAGLE_HARNESS_W_POLICY": "sweep",
            "TOKENSPEED_EAGLE_HARNESS_SWEEP_ID": sweep,
            "TOKENSPEED_EAGLE_HARNESS_SWEEP_BATCH_SIZES": ",".join(
                str(bs) for bs in sorted({bs for bs, _ in runs})
            ),
        },
    )
    swept = False
    try:
        for batch_size, context in runs:
            params = {
                "temperature": 0.0,
                "max_new_tokens": new_tokens,
                "ignore_eos": True,
            }
            starts = [i % len(input_ids) for i in range(batch_size)]
            completions = engine.generate(
                [generate_request(tokens[s : s + context], params) for s in starts]
            )
            short = [
                c
                for c in completions
                if c.finish_reason == "abort" or len(c.output_ids) != new_tokens
            ]
            if short:
                raise SystemExit(
                    f"--pass round: batch {batch_size}, context {context}: "
                    f"{len(short)} of {batch_size} requests finished "
                    f"{short[0].finish_reason!r} after {len(short[0].output_ids)} "
                    f"of {new_tokens} tokens ({short[0].finish_details}); the "
                    "round costs are unchanged"
                )
            print(
                f"[measure] rounds: batch {batch_size}, context {context}", flush=True
            )
        swept = True
    finally:
        engine.shutdown()
        if not swept:
            # A sweep cut short holds a batch size's rounds of some prompt
            # lengths only: the fit reads none of its rounds.
            for path, header in _sample_files(sample_dir):
                if header.get("sweep") == sweep:
                    os.remove(path)
    # Round passes splitting a run across GPUs share its sample directory.
    paths = [p for p, h in _sample_files(sample_dir) if h.get("sweep") == sweep]
    if not paths:
        raise SystemExit(
            f"--pass round: the engine wrote no round samples to {sample_dir}; "
            "see its TOKENSPEED_EAGLE_HARNESS_W_POLICY=sweep warning"
        )
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft-model", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--tp-size", type=int, required=True)
    parser.add_argument(
        "--attention-backend",
        required=True,
        choices=["trtllm", "mha"],
        help="the target's and draft's attention backend, as serving runs it",
    )
    parser.add_argument(
        "--kv-cache-dtype",
        required=True,
        choices=sorted(_KV_CACHE_DTYPES),
        help="the target's and draft's KV-cache dtype, as serving runs it",
    )
    parser.add_argument(
        "--compute-intensity",
        required=True,
        choices=["high_intensity", "low_intensity", "chain_intensity"],
    )
    parser.add_argument(
        "--topk", type=int, required=True, help="draft children per node"
    )
    parser.add_argument("--num-steps", type=int, required=True, help="draft depth")
    parser.add_argument(
        "--num-draft-tokens",
        type=int,
        required=True,
        help="verify window (the widest swept verify width)",
    )
    parser.add_argument("--start-bs", type=int, default=1)
    parser.add_argument("--max-bs", type=int, required=True)
    parser.add_argument(
        "--mamba-ssm-dtype",
        required=True,
        choices=["float32", "bfloat16"],
        help="linear-attention state dtype, as serving runs it (it picks the "
        "state's verify kernels)",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.85,
        help="the engine's share of each GPU; the rest leaves room for the "
        "attention microbenchmark on rank 0's GPU",
    )
    parser.add_argument("--context-step", type=int, default=64)
    parser.add_argument("--context-stop", type=int, default=8192)
    parser.add_argument(
        "--pass",
        dest="passes",
        default="model",
        choices=["all", "model", "round", "fit"],
        help="model (the default): the cost data (cost/bs_<n>); round: the "
        "round costs (cost/round_costs.json, on that cost data; run it two "
        "times at least, the fit reads each batch size's fastest lines), which "
        "only TOKENSPEED_EAGLE_HARNESS_W_POLICY=online reads; all: both; fit: "
        "the round costs from the round samples of every pass and "
        "--round-batch-sizes part, once all ran",
    )
    parser.add_argument(
        "--sampling-backend",
        default=None,
        help="the round pass engine's sampling backend, as serving runs it "
        "(the server default otherwise; the cost data verifies greedily)",
    )
    parser.add_argument(
        "--max-cudagraph-capture-size",
        type=int,
        default=None,
        help="the round pass engine's largest batch run in a CUDA graph, as "
        "serving runs it (the server default otherwise)",
    )
    parser.add_argument(
        "--round-batch-sizes",
        default="",
        help="the round pass's batch sizes, comma-separated (default: every "
        "decode graph's): a part of a run split across GPUs, which writes its "
        "round samples only (--pass fit fits every part's)",
    )
    parser.add_argument(
        "--round-contexts",
        default="256,2048,4096,7552",
        help="the round pass's prompt lengths, comma-separated",
    )
    parser.add_argument("--round-new-tokens", type=int, default=512)
    parser.add_argument(
        "--round-token-budget",
        type=int,
        default=1 << 21,
        help="skip a round pass batch whose tokens (batch size times prompt "
        "and new tokens) exceed this",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="fewer attention repetitions and context points, checked against "
        "a stricter convergence bar",
    )
    args = parser.parse_args(argv)  # fmt: skip
    if args.max_bs > min(
        max_batch_size(args.compute_intensity), CHAIN_RULE_MAX_BATCH_SIZE
    ):
        raise SystemExit(f"--max-bs above the {args.compute_intensity} batch cap")
    if args.compute_intensity == "chain_intensity":
        try:
            check_chain_measure_shape(args.num_steps, args.num_draft_tokens)
        except ValueError as e:
            raise SystemExit(str(e)) from None
    if args.passes == "fit":
        fit_rounds(args.run_dir)
        return

    from tokenspeed.runtime.configs.model_config import get_hf_text_config
    from tokenspeed.runtime.utils.hf_transformers_utils import (
        get_config,
        get_tokenizer,
    )

    # Read as serving does: a multimodal checkpoint's config class may not load without remote code.
    target_cfg = get_hf_text_config(get_config(args.model, trust_remote_code=True))
    draft_cfg = get_config(args.draft_model, trust_remote_code=True)
    tokenizer = get_tokenizer(args.model)
    input_ids = list(tokenizer(_PROMPT, add_special_tokens=False)["input_ids"])
    if args.passes in ("all", "model"):
        measure_models(args, input_ids, target_cfg, draft_cfg)
    if args.passes in ("all", "round"):
        paths = measure_rounds(args, input_ids)
        if args.round_batch_sizes:
            print(
                f"[measure] rounds: wrote {len(paths)} round sample files; "
                "--pass fit fits them once every --round-batch-sizes part ran",
                flush=True,
            )
        else:
            fit_rounds(args.run_dir)


def measure_models(args, input_ids, target_cfg, draft_cfg) -> None:
    """The cost data: every batch size on an exec-mode-2 engine."""
    from tokenspeed.runtime.entrypoints.wire_driver import WireDriver

    max_model_len = max(
        4096, len(input_ids) + _MAX_NEW_TOKENS + 2 * args.num_draft_tokens
    )
    engine = WireDriver(
        engine_argv(args, max_model_len, exec_mode=2),
        num_engines=1,
        routing="round_robin",
        startup_timeout_s=3600,
    )
    try:
        for batch_size in COST_BATCH_SIZES:
            if not args.start_bs <= batch_size <= args.max_bs:
                continue
            for attempt in range(4):
                if measure_batch(
                    args, engine, input_ids, batch_size, target_cfg, draft_cfg
                ):
                    print(f"[measure] batch {batch_size}: done", flush=True)
                    break
                if attempt < 3:
                    print(
                        f"[measure] batch {batch_size}: unstable, retry {attempt + 1}/3",
                        flush=True,
                    )
            else:
                raise SystemExit(f"batch {batch_size} stayed unstable")
    finally:
        engine.shutdown()


if __name__ == "__main__":
    sys.exit(main())

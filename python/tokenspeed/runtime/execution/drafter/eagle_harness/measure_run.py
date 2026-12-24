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

For each sampled batch size the driver writes ``config/measure_config.json``
(the batch size and the run's setup), serves that many identical greedy
requests on an exec-mode-2 engine (whose rounds record the draft and verify
stage samples, see :mod:`measurement`), then times one attention layer of the
target's verify and of the draft's lanes over the context range with the
kernels serving runs
(:func:`attention_samples`, at the rows the engine's verifies forwarded per its
full-window record), and processes everything into
``cost/bs_<n>/model_{slm,llm}`` (:mod:`cost`), keeping the record there for
``offline_w``. A batch whose averages do not converge is measured again (three
retries). A run directory holds one setup's cost data: a run with another
setup refuses it.

Serving reads the run directory as its ``--speculative-data-path``, with the
same draft shape, TP size, attention backends, KV-cache dtype and state dtype
(``check_cost_config`` checks the record).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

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
    eagle_harness_sampled_max_rows,
    eagle_harness_sampled_trees_available,
)
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.execution.drafter.eagle_harness.config import (
    MAX_SERVING_TREE_STEPS,
    TREE_REJECTION_SAMPLING_BACKENDS,
    check_chain_measure_shape,
    load_run_config,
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
from tokenspeed.runtime.execution.drafter.eagle_harness.verify_graphs import (
    read_full_window,
    verify_graph_width,
    write_full_window,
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

    Each sample stands for every width in ``widths``: the caller times each
    verify graph's rows once (``verify_graph_width``).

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


def measure_batch(
    args, engine, input_ids, batch_size, target_cfg, draft_cfg, setup
) -> bool:
    """Measure one batch size; whether its averages converged. ``setup``: the
    measurement's setup, recorded with the batch size."""
    from tokenspeed.runtime.entrypoints.wire_driver import generate_request

    ci = args.compute_intensity
    # The verify window: the widest swept verify width.
    verify_num = max(verify_widths(batch_size, ci))
    config_dir = os.path.join(args.run_dir, "config")
    os.makedirs(config_dir, exist_ok=True)
    with open(os.path.join(config_dir, "measure_config.json"), "w") as f:
        json.dump({"batch_size": batch_size, **setup}, f)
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
    full_window = read_full_window(test)
    if full_window is None:
        raise RuntimeError(f"{test}: the engine wrote no full-window record")
    # Each verify graph's rows per request, timed once for the widths it serves.
    verify_rows: dict[int, list[int]] = {}
    for w in verifies:
        rows = verify_graph_width(w, args.num_draft_tokens, full_only=full_window)
        verify_rows.setdefault(rows, []).append(w)
    for kind, widths, rows, window, shape, sliding in (
        *(("llm", widths, rows, args.num_draft_tokens, (heads, kv_heads, head_dim), 0)
          for rows, widths in sorted(verify_rows.items())),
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
    # The engine's full-window record, kept with the cost for offline_w. Written
    # last: a batch whose timing failed leaves no cost dir for serving to load.
    write_full_window(cost, full_window)
    return all(rates)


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
        default=0.80,
        help="the engine's share of each GPU; the rest leaves room for the "
        "attention microbenchmark on rank 0's GPU (a tree rejection "
        "sampling engine holds more than a greedy one)",
    )
    parser.add_argument(
        "--max-cudagraph-capture-size",
        type=int,
        default=None,
        help="largest batch run in a CUDA graph, as serving runs it (the "
        "server default otherwise; larger batches measure eager rounds)",
    )
    parser.add_argument(
        "--sampling-backend",
        default="triton",
        choices=["triton", "flashinfer", "greedy"],
        help="the engine's sampling backend, as serving runs it: under triton "
        "or flashinfer the measured (greedy) requests' rounds verify by tree "
        "rejection sampling, as serving's greedy requests' do; greedy times "
        "argmax verifies",
    )
    parser.add_argument("--context-step", type=int, default=64)
    parser.add_argument("--context-stop", type=int, default=8192)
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
    elif args.num_steps > MAX_SERVING_TREE_STEPS:
        raise SystemExit(
            f"--num-steps {args.num_steps}: servers decide tree rounds for at most "
            f"{MAX_SERVING_TREE_STEPS} steps and serve only cost data of their own "
            "step count"
        )
    batch_sizes = [b for b in COST_BATCH_SIZES if args.start_bs <= b <= args.max_bs]
    if not batch_sizes:
        raise SystemExit(
            f"--start-bs {args.start_bs} to --max-bs {args.max_bs} holds none of "
            f"the measured batch sizes {', '.join(map(str, COST_BATCH_SIZES))}"
        )
    # The engine refuses these too, but only once its model has loaded.
    if args.sampling_backend in TREE_REJECTION_SAMPLING_BACKENDS:
        if not eagle_harness_sampled_trees_available():
            raise SystemExit(
                "this platform registers no EAGLE-Harness sampled-tree kernels: "
                "measure argmax rounds with --sampling-backend greedy"
            )
        sampled_rows = eagle_harness_sampled_max_rows()
        if args.max_bs * args.topk > sampled_rows:
            raise SystemExit(
                f"--max-bs * --topk must be <= {sampled_rows} under "
                f"--sampling-backend {args.sampling_backend} (the rows a sampled "
                f"round draws per depth), got {args.max_bs} * {args.topk}: lower "
                "--max-bs or measure argmax rounds with --sampling-backend greedy"
            )
    platform = current_platform()
    # One setup per run directory: serving prices a batch with its nearest
    # measured one's costs.
    setup = {
        "model": args.model, "draft_model": args.draft_model,
        "platform": f"{platform.vendor}:{platform.arch}", "tp_size": args.tp_size,
        "attention_backend": args.attention_backend,
        "kv_cache_dtype": args.kv_cache_dtype, "mamba_ssm_dtype": args.mamba_ssm_dtype,
        "compute_intensity": args.compute_intensity, "topk": args.topk,
        "num_steps": args.num_steps, "num_draft_tokens": args.num_draft_tokens,
        "sampling_backend": args.sampling_backend,
        "max_cudagraph_capture_size": args.max_cudagraph_capture_size,
        "context_step": args.context_step, "context_stop": args.context_stop,
    }  # fmt: skip
    cost_dir = os.path.join(args.run_dir, "cost")
    if os.path.isdir(cost_dir) and os.listdir(cost_dir):
        path = os.path.join(args.run_dir, "config", "measure_config.json")
        recorded = load_run_config(path) if os.path.exists(path) else {}
        other = [k for k, v in setup.items() if k not in recorded or recorded[k] != v]
        if other:
            raise SystemExit(
                f"{cost_dir} holds batches measured with another (or an "
                f"unrecorded) {', '.join(other)}: measure into a new --run-dir"
            )

    from transformers import AutoConfig, AutoTokenizer

    from tokenspeed.runtime.configs.model_config import get_hf_text_config
    from tokenspeed.runtime.entrypoints.wire_driver import WireDriver
    from tokenspeed.runtime.utils.hf_transformers_utils import get_config

    # Read as serving does: a multimodal checkpoint's config class may not load without remote code.
    target_cfg = get_hf_text_config(get_config(args.model, trust_remote_code=True))
    draft_cfg = AutoConfig.from_pretrained(args.draft_model, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    input_ids = list(tokenizer(_PROMPT, add_special_tokens=False)["input_ids"])
    max_model_len = max(
        4096, len(input_ids) + _MAX_NEW_TOKENS + 2 * args.num_draft_tokens
    )
    capture_size = []
    if args.max_cudagraph_capture_size is not None:
        capture_size = [
            "--max-cudagraph-capture-size",
            str(args.max_cudagraph_capture_size),
        ]
    engine = WireDriver(
        [
            "--model", args.model, "--attn-tp-size", str(args.tp_size),
            "--dtype", "bfloat16", "--max-model-len", str(max_model_len),
            "--max-num-seqs", str(args.max_bs), "--attention-backend", args.attention_backend,
            "--kv-cache-dtype", args.kv_cache_dtype,
            "--sampling-backend", args.sampling_backend, "--disable-kvstore",
            "--speculative-algorithm", "EAGLE4",
            "--speculative-draft-model-path", args.draft_model,
            "--speculative-eagle-topk", str(args.topk),
            "--speculative-num-steps", str(args.num_steps),
            "--speculative-num-draft-tokens", str(args.num_draft_tokens),
            "--speculative-exec-mode", "2", "--speculative-data-path", args.run_dir,
            "--speculative-compute-intensity", args.compute_intensity,
            "--log-level", "warning", "--mamba-ssm-dtype", args.mamba_ssm_dtype,
            "--gpu-memory-utilization", str(args.gpu_memory_utilization),
            *capture_size,
        ],
        num_engines=1,
        routing="round_robin",
        startup_timeout_s=3600,
    )  # fmt: skip
    try:
        for batch_size in batch_sizes:
            for attempt in range(4):
                if measure_batch(
                    args, engine, input_ids, batch_size, target_cfg, draft_cfg, setup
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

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

"""EAGLE-4 serving of a Qwen3.8 target on one GPU, without a checkpoint.

The target and draft are the Qwen3.8-27B and Qwen3.8-27B-EAGLE4 configs,
shrunk (four target layers, narrow widths, a small vocabulary) and served with
dummy weights, so nothing is downloaded. Each speculative mode starts an
engine the way ``ts serve`` does (server args, startup's draft config keys,
the ``llama_eagle4`` draft config check, CUDA graphs) and serves a batch of
requests:

- ``chain``: EAGLE-Harness chain, top-k 1, 7 steps, 8 draft tokens;
- ``tree``: static tree, top-k 4, 5 steps, 16 draft tokens;
- ``harness``: EAGLE-Harness (exec mode 0), top-k 4, 12 steps, 16 draft
  tokens, on synthetic cost data.

With unrelated dummy weights, acceptance is unpredictable. Each request
must finish with all its tokens through speculative verify rounds.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci

from tokenspeed.runtime.entrypoints.wire_driver import WireDriver, generate_request
from tokenspeed.runtime.utils.network import get_free_port

register_cuda_ci(
    est_time=180,
    suite="runtime-1gpu",
    exclusive_gpu="starts an engine, which sizes its cache from device free memory",
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

_VOCAB = 4096
_HIDDEN = 512
_NUM_LAYERS = 4
_MAX_NUM_SEQS = 8
_MAX_NEW_TOKENS = 32


def _write_target(directory: Path, vocab: int = _VOCAB) -> None:
    """Qwen3.8-27B's config with four layers (three linear, one full
    attention), narrow widths and a small vocabulary; its head dims and RoPE
    stay as released, and a word-level tokenizer stands in for its own."""
    directory.mkdir()
    text_config = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "bos_token_id": 1,
        "dtype": "bfloat16",
        "eos_token_id": 1,
        "full_attention_interval": 4,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": _HIDDEN,
        "initializer_range": 0.02,
        "intermediate_size": 1024,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 6,
        "linear_value_head_dim": 128,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 262144,
        "model_type": "qwen3_5_text",
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "num_attention_heads": 4,
        "num_hidden_layers": _NUM_LAYERS,
        "num_key_value_heads": 2,
        "output_gate_type": "swish",
        "pad_token_id": None,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": vocab,
    }
    config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "image_token_id": vocab - 8,
        "language_model_only": False,
        "model_type": "qwen3_5",
        "text_config": text_config,
        "tie_word_embeddings": False,
        "video_token_id": vocab - 7,
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 1,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 128,
            "in_channels": 3,
            "initializer_range": 0.02,
            "intermediate_size": 256,
            "model_type": "qwen3_5",
            "num_heads": 2,
            "num_position_embeddings": 2304,
            "out_hidden_size": _HIDDEN,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        "vision_end_token_id": vocab - 6,
        "vision_start_token_id": vocab - 5,
    }
    (directory / "config.json").write_text(json.dumps(config, indent=2))
    tokenizer = Tokenizer(
        models.WordLevel({f"t{i}": i for i in range(vocab)}, unk_token="t0")
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="t0", eos_token="t1", pad_token="t2"
    ).save_pretrained(directory)


def _write_draft(directory: Path, vocab: int = _VOCAB) -> None:
    """The Qwen3.8-27B-EAGLE4 draft's config (dense SwiGLU layer, low-rank
    candidate head, three aux states, sliding window) at the target's width."""
    directory.mkdir()
    config = {
        "_torchspec_version": "0.1.0",
        "architectures": ["LlamaForCausalLMEagle4"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "draft_vocab_size": vocab,
        "dtype": "bfloat16",
        "eagle_config": {
            "eagle_aux_hidden_state_layer_ids": [0, 1, 2],
            "use_aux_hidden_state": True,
        },
        "efficient_lm_head_config": {
            "num_candidates": 128,
            "rank": 64,
            "type": "low_rank",
        },
        "eos_token_id": 1,
        "fc_norm": True,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": _HIDDEN,
        "initializer_range": 0.02,
        "intermediate_size": 1024,
        "layer_types": ["sliding_attention"],
        "max_position_embeddings": 262144,
        "mlp_bias": False,
        "model_type": "llama",
        "norm_output": True,
        "num_attention_heads": 4,
        "num_aux_hidden_states": 3,
        "num_hidden_layers": 1,
        "num_key_value_heads": 4,
        "pad_token_id": 1,
        "pretraining_tp": 1,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {"rope_theta": 10000000.0, "rope_type": "default"},
        "sliding_window": 64,
        "target_hidden_size": _HIDDEN,
        "tie_word_embeddings": False,
        "use_cache": True,
        "use_sliding_window": True,
        "vocab_size": vocab,
        "torch_dtype": "bfloat16",
    }
    (directory / "config.json").write_text(json.dumps(config, indent=2))


def _write_harness_cost_data(root: Path) -> None:
    """Synthetic EAGLE-Harness cost data at batch sizes 1, 2, 4 and 8, three
    512-token context intervals each (the harness only ranks widths by it)."""
    for bs in (1, 2, 4, 8):
        for model, widths, base in (
            ("model_llm", [0, 1, 3, 5, 7, 9, 11, 13, 15], 4000.0),
            ("model_slm", [0, 1, 3], 170.0),
        ):
            path = root / "cost" / f"bs_{bs}" / model
            path.mkdir(parents=True)
            for interval in range(3):
                v0 = base * (1 + 0.15 * (bs - 1)) * (1 + 0.05 * interval)
                values = [v0 * (1 + 0.01 * w * bs) for w in widths]
                (path / f"model_interval_{interval}.json").write_text(
                    json.dumps(
                        {
                            "value": values,
                            "index": widths,
                            "ratio": [v / values[0] for v in values],
                            "cache_length_step": 512,
                        }
                    )
                )


# mode: (top-k, steps, draft tokens, EAGLE-Harness)
_MODES = {
    "chain": (1, 7, 8, True),
    "tree": (4, 5, 16, False),
    "harness": (4, 12, 16, True),
}


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("eagle4_dummy")
    _write_target(root / "target")
    _write_draft(root / "draft")
    _write_harness_cost_data(root / "harness")
    return root


def _engine_args(
    checkpoints: Path,
    mode: str | None,
    max_num_seqs: int = _MAX_NUM_SEQS,
    tp_size: int = 1,
    data_path: Path | None = None,
) -> list[str]:
    """``ts serve``'s arguments for ``mode`` (None: no speculative decoding),
    EAGLE-Harness data from ``data_path`` (default: the checkpoints')."""
    harness = mode is not None and _MODES[mode][3]
    args = [
        "--model",
        str(checkpoints / "target"),
        "--load-format",
        "dummy",
        "--dist-init-addr",
        f"127.0.0.1:{get_free_port()}",
        "--tensor-parallel-size",
        str(tp_size),
        "--attention-backend",
        "mha",
        "--sampling-backend",
        "triton" if harness else "greedy",
        "--mamba-ssm-dtype",
        "float32",
        "--max-model-len",
        "1024",
        "--max-num-seqs",
        str(max_num_seqs),
        "--gpu-memory-utilization",
        "0.3",
        "--disable-kvstore",
    ]
    if mode is None:
        return args
    topk, steps, draft_tokens, _ = _MODES[mode]
    args += [
        "--speculative-algorithm",
        "EAGLE4",
        "--speculative-draft-model-path",
        str(checkpoints / "draft"),
        "--speculative-eagle-topk",
        str(topk),
        "--speculative-num-steps",
        str(steps),
        "--speculative-num-draft-tokens",
        str(draft_tokens),
    ]
    if harness:
        args += [
            "--speculative-exec-mode",
            "0",
            "--speculative-compute-intensity",
            "chain_intensity" if mode == "chain" else "high_intensity",
            "--speculative-data-path",
            str(data_path or checkpoints / "harness"),
        ]
    return args


def _serve(
    args: list[str],
    prompts: list[list[int]],
    max_new_tokens: list[int],
    sampling: list[dict] | None = None,
):
    """Completions of ``prompts``, ``max_new_tokens`` each: greedy, or with
    each request's ``sampling`` parameters."""
    sampling = sampling or [{"temperature": 0.0}] * len(prompts)
    with WireDriver(
        args, num_engines=1, routing="round_robin", startup_timeout_s=1200
    ) as driver:
        return driver.generate(
            [
                generate_request(
                    prompt, {**params, "max_new_tokens": n, "ignore_eos": True}
                )
                for prompt, n, params in zip(prompts, max_new_tokens, sampling)
            ]
        )


@pytest.mark.parametrize("mode", list(_MODES))
def test_eagle4_serves_a_batch_with_dummy_weights(checkpoints: Path, mode: str):
    prompts = [
        [(17 * i + 5 * j) % (_VOCAB - 16) + 3 for j in range(16 + 8 * i)]
        for i in range(_MAX_NUM_SEQS)
    ]
    results = _serve(
        _engine_args(checkpoints, mode), prompts, [_MAX_NEW_TOKENS] * len(prompts)
    )
    for result in results:
        assert result.finish_reason == "length", result.finish_details
        assert result.completion_tokens == _MAX_NEW_TOKENS
        assert len(result.output_ids) == _MAX_NEW_TOKENS
        # Every token after the prefill's came from a verify round.
        assert 1 <= result.spec_verify_ct <= _MAX_NEW_TOKENS - 1
        assert result.accept_draft_tokens is not None


def test_eagle_harness_large_batch_keeps_greedy_outputs(checkpoints: Path, capfd):
    """An EAGLE-Harness tree batch past 128 requests (the ranking's grouped
    single-column and split column-mean orders) serves every request's
    greedy tokens of plain decoding; requests of different lengths finish
    one after another, so the rounds pass through every smaller batch.
    Platforms whose trees serve 32 requests (NVIDIA) skip."""
    from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (
        max_batch_size,
    )

    num_seqs = min(max_batch_size("high_intensity"), 160)
    if num_seqs <= 32:
        pytest.skip("trees serve at most 32 requests on this platform")
    prompts = [
        [(13 * i + 7 * j) % (_VOCAB - 16) + 3 for j in range(16 + 4 * (i % 32))]
        for i in range(num_seqs)
    ]
    lengths = [8 + (5 * i) % 24 for i in range(num_seqs)]
    plain = _serve(_engine_args(checkpoints, None, num_seqs), prompts, lengths)
    capfd.readouterr()
    harness = _serve(
        _engine_args(checkpoints, "harness", num_seqs) + ["--decode-log-interval", "1"],
        prompts,
        lengths,
    )
    # The engine logs every decode round's batch: the rounds ran past 128 requests.
    logs = "".join(capfd.readouterr())
    print(logs, end="")
    running = [
        int(n) for n in re.findall(r"Decode batch\..*?#running-req: (\d+)", logs)
    ]
    assert running and max(running) > 128, running[:8]
    for n, a, b in zip(lengths, plain, harness):
        assert len(a.output_ids) == len(b.output_ids) == n
        assert b.output_ids == a.output_ids, (n, a.output_ids, b.output_ids)
        # Every token after the prefill's came from a verify round.
        assert 1 <= b.spec_verify_ct <= n - 1


def check_verify_caps_keep_greedy_tokens(
    checkpoints: Path,
    tmp_path: Path,
    monkeypatch,
    tp_size: int,
    vocab: int = _VOCAB,
    extra_args: list[str] | None = None,
) -> None:
    """The sweep verify caps (``TOKENSPEED_EAGLE_HARNESS_W_POLICY=sweep``)
    move a served batch's rounds between verify widths 16 and 8 and W=0 (the
    root's one row) on the same graphs. Three times ``--max-num-seqs``
    requests of different lengths make prefills join running batches and
    finishing requests leave batches below their graph's size; every fourth
    request samples (top-k 4), which puts the rounds on the sampled verify.
    Each greedy request serves plain decoding's tokens. Where the rounds
    chain on the device or the policy kernels do not read a verify cap
    (CUDA), the server runs without caps: the full window, untimed.
    ``extra_args`` go to both engines; ``vocab`` is the checkpoints'
    vocabulary size."""
    from tokenspeed.runtime.execution.drafter.eagle_harness.device_policy import (
        eagle_harness_device_chain_available,
        eagle_harness_policy_verify_cap_supported,
    )
    from tokenspeed.runtime.execution.drafter.eagle_harness.round_costs import (
        ROUND_SAMPLES_DIR,
    )

    num_requests = 3 * _MAX_NUM_SEQS
    prompts = [
        [(11 * i + 3 * j) % (_VOCAB - 16) + 3 for j in range(12 + 7 * (i % 8))]
        for i in range(num_requests)
    ]
    lengths = [24 + (9 * i) % 25 for i in range(num_requests)]
    sampled = [i % 4 == 3 for i in range(num_requests)]
    sampling = [
        {"temperature": 1.0, "top_k": 4, "seed": i} if s else {"temperature": 0.0}
        for i, s in enumerate(sampled)
    ]
    extra = extra_args or []
    plain = _serve(
        _engine_args(checkpoints, None, tp_size=tp_size) + extra, prompts, lengths
    )
    data_path = tmp_path / "harness"
    _write_harness_cost_data(data_path)
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_W_POLICY", "sweep")
    capped = _serve(
        _engine_args(checkpoints, "harness", tp_size=tp_size, data_path=data_path)
        + extra,
        prompts,
        lengths,
        sampling,
    )
    for n, s, a, b in zip(lengths, sampled, plain, capped):
        assert len(b.output_ids) == n, b.finish_details
        assert all(0 <= t < vocab for t in b.output_ids)
        assert 1 <= b.spec_verify_ct <= n - 1
        if not s:
            assert b.output_ids == a.output_ids, (n, a.output_ids, b.output_ids)
    # The sweep's timed rounds: what each verified, of trees under which cap.
    rounds = [
        record
        for path in sorted((data_path / ROUND_SAMPLES_DIR).glob("*.jsonl"))
        for record in map(json.loads, path.read_text().splitlines())
        if record["t"] == "r"
    ]
    if (
        eagle_harness_device_chain_available()
        or not eagle_harness_policy_verify_cap_supported()
    ):
        assert not rounds, rounds[:8]
        return
    assert {1, 8, 16} <= {r["vw"] for r in rounds}, rounds[:8]
    assert {0, 8, 16} <= {r["cap"] for r in rounds}, rounds[:8]
    # Graph rounds of fewer requests than the graph holds, and a W=0 round's
    # one-row verify followed by a wider one on the same graph.
    assert any(r["graph"] and r["bs"] < r["key"] for r in rounds)
    assert any(
        a["vw"] == 1 and b["vw"] > 1 and a["key"] == b["key"]
        for a, b in zip(rounds, rounds[1:])
    )


def test_eagle_harness_verify_caps_keep_greedy_tokens(
    checkpoints: Path, tmp_path: Path, monkeypatch
):
    """TP 2: test_eagle4_serving_dummy_tp2.py."""
    check_verify_caps_keep_greedy_tokens(checkpoints, tmp_path, monkeypatch, 1)

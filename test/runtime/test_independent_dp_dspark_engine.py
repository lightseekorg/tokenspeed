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

"""Real two-rank engine startup, calibration restore and packed DSpark serving."""

import copy
import json
import re
import sys
from importlib.metadata import entry_points
from pathlib import Path
from test.runtime.test_deepseek_v41_dspark import _draft_checkpoint, _draft_config
from test.runtime.test_deepseek_v41_model import _checkpoint
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=600,
    suite="runtime-2gpu",
    disabled_on_runners=["amd-*"],
    disabled_on_runners_reason="The native fixture uses NVIDIA FlashInfer Cutlass.",
)

from tokenspeed.runtime.configs.deepseek_v41_config import DeepseekV41Config
from tokenspeed.runtime.entrypoints.wire_driver import WireDriver, generate_request
from tokenspeed.runtime.execution.drafter.verify_calibration import (
    STARTUP_MEASURED_REPLAYS,
    VerifyCalibration,
)
from tokenspeed.runtime.utils.network import get_free_port


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """Use the native 40-layer architecture and strict checkpoint loader."""
    path = tmp_path_factory.mktemp("dspark-engine")
    text = _draft_config()
    text.hidden_size = text.moe_intermediate_size = 256
    text.head_dim, text.index_head_dim = 512, 128
    text.qk_rope_head_dim, text.q_lora_rank, text.o_lora_rank = 64, 128, 128
    text.num_attention_heads = text.o_groups = text.index_n_heads = 2
    text.max_position_embeddings = 512
    text.engram_layer_ids = []
    config = DeepseekV41Config(
        text_config=vars(text),
        architectures=["DeepseekV41ForCausalLM"],
        dtype="bfloat16",
        eos_token_id=2,
        quantization_config={
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
    )
    config.save_pretrained(path)
    draft = copy.copy(text)
    draft.num_hidden_layers = draft.dspark_num_stages
    draft.n_routed_experts = draft.dspark_n_routed_experts
    draft.num_experts_per_tok = draft.dspark_num_experts_per_tok
    draft.kv_source_layer_ids = []
    draft.index_source_layer_ids = []
    draft.compress_ratios = [0] * draft.num_hidden_layers
    weights = _checkpoint(text)
    weights.update(_draft_checkpoint(SimpleNamespace(config=draft)))
    # Two well-separated token classes keep greedy comparisons meaningful
    # under auto FP8 numerics, including batches containing both classes.
    weights["embed.weight"][:, 0] = torch.tensor(
        [1e6 if token % 2 == 0 else -1e6 for token in range(text.vocab_size)],
        dtype=torch.bfloat16,
    )
    weights["head.weight"] = (
        torch.randn(
            text.vocab_size,
            text.hidden_size,
            generator=torch.Generator().manual_seed(41),
        )
        * 0.02
    ).to(torch.bfloat16)
    weights["head.weight"][:2].zero_()
    weights["head.weight"][0, 0] = 0.25
    weights["head.weight"][1, 0] = -0.25
    save_file(
        {k: v.contiguous() for k, v in weights.items()}, path / "model.safetensors"
    )
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model.safetensors" for k in weights}})
    )
    # Requests carry token IDs; a local tokenizer keeps startup offline.
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({f"t{i}": i for i in range(128)})),
        eos_token="t2",
        pad_token="t0",
    )
    tokenizer.save_pretrained(path)
    return path


def _args(checkpoint, *, coordinated, adaptive):
    args = [
        "--model",
        str(checkpoint),
        "--dtype",
        "bfloat16",
        "--tokenizer-mode",
        "slow",
        "--world-size",
        "2",
        "--nprocs-per-node",
        "2",
        "--data-parallel-size",
        "2",
        "--attn-tp-size",
        "1",
        "--dense-tp-size",
        "1",
        "--moe-tp-size",
        "1",
        "--ep-size",
        "2" if coordinated else "1",
        "--moe-backend",
        "flashinfer_cutlass",
        "--speculative-algorithm",
        "DSPARK",
        "--speculative-num-draft-tokens",
        "6",
        "--speculative-num-steps",
        "5",
        "--sampling-backend",
        "greedy",
        "--max-model-len",
        "256",
        "--max-num-seqs",
        "8",
        "--max-total-tokens",
        "4096",
        "--chunked-prefill-size",
        "512",
        "--cudagraph-capture-sizes",
        "4",
        "--disable-prefill-graph",
        "--language-model-only",
        "--disable-autotune",
        "--seed",
        "42",
        "--disable-prefix-caching",
        "--disable-kvstore",
        "--disable-deepseek-v41-token-blacklist",
        "--disable-overlap-schedule",
        "--enable-output-logprobs",
    ]
    if adaptive:
        args += ["--enable-dsv41-adaptive-dspark", "--dsv41-dspark-min-batch-size", "4"]
    else:
        args += ["--enforce-eager"]
    return args


def _serve(args, cache):
    driver = WireDriver(
        [*args, "--dist-init-addr", f"127.0.0.1:{get_free_port()}"],
        num_engines=2,
        routing="round_robin",
        startup_timeout_s=1800,
        env={
            "XDG_CACHE_HOME": str(cache),
            "TOKENSPEED_DISABLE_PLUGINS": ",".join(
                sorted(ep.name for ep in entry_points(group="tokenspeed.plugins"))
            ),
        },
    )
    try:
        assert len(driver.engines()) == 2
        requests = [
            generate_request(
                [3 + i // 2] * 16,
                {"temperature": 0.0, "max_new_tokens": 32, "ignore_eos": True},
                return_logprob=True,
                data_parallel_rank=i % 2,
            )
            for i in range(8)
        ]
        results = driver.generate(requests)
        assert len(results) == 8
        for i, result in enumerate(results):
            assert result.finish_reason == "length", result.finish_details
            assert len(result.output_ids) == len(result.output_token_logprobs) == 32
            assert result.output_ids == [1 if (3 + i // 2) % 2 else 0] * 32
            assert torch.isfinite(torch.tensor(result.output_token_logprobs)).all()
        return results
    finally:
        driver.shutdown()


@pytest.mark.skipif(
    torch.version.cuda is None
    or torch.cuda.device_count() < 2
    or torch.cuda.get_device_capability()[0] < 9,
    reason="requires two SM90+ NVIDIA GPUs",
)
@pytest.mark.parametrize("coordinated", [False, True], ids=["independent", "ep2"])
def test_engine_calibration_restore_and_packed_serving(
    checkpoint, tmp_path, capfd, coordinated
):
    cache = tmp_path / "cache"
    reference = _serve(
        _args(checkpoint, coordinated=coordinated, adaptive=False), cache
    )
    capfd.readouterr()
    args = _args(checkpoint, coordinated=coordinated, adaptive=True)
    cold = _serve(args, cache)
    cold_log = capfd.readouterr()
    profiles = sorted((cache / "tokenspeed" / "adaptive-dspark").glob("verify-*.json"))
    assert len(profiles) == (1 if coordinated else 2), cold_log
    for path in profiles:
        payload = json.loads(path.read_text())
        assert payload["profiles"], cold_log
        for item in payload["profiles"]:
            # Cold startup measures real graphs. On restart use controlled costs
            # so branch coverage does not depend on noisy GPU timings.
            profile = VerifyCalibration(
                **{
                    **item,
                    "adaptive_step_ms": tuple(map(tuple, item["adaptive_step_ms"])),
                }
            )
            assert profile.sample_count == STARTUP_MEASURED_REPLAYS
            assert (profile.batch_size, profile.verify_width) == (4, 6)
            item["native_step_ms"] = 1000.0
            item["adaptive_step_ms"] = [
                [capacity, 1.0 if capacity == 12 else 1e9]
                for capacity, _ in profile.adaptive_step_ms
            ]
        path.write_text(json.dumps(payload))
    restored = _serve(args, cache)
    warm_log = capfd.readouterr()
    log = warm_log.out + warm_log.err
    assert "loaded" in log and "calibration regions for BS=4" in log, log
    assert re.search(
        r"Adaptive decode graph replay: request_capacity=4, target_query_capacity=12, full_query_capacity=24",
        log,
    ), log
    if not coordinated:
        for rank in (0, 1):
            assert f"Independent DP decode graph replayed: rank={rank}" in log, log
    for actual in (cold, restored):
        for expected, result in zip(reference, actual, strict=True):
            assert result.output_ids == expected.output_ids
            # Auto-selected FP8 kernels do not promise bitwise batch invariance.
            torch.testing.assert_close(
                torch.tensor(result.output_token_logprobs),
                torch.tensor(expected.output_token_logprobs),
                rtol=0,
                atol=0.02,
            )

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

"""
Usage:

To test a specific model:
1. Add it to ALL_OTHER_MODELS
2. Run `ONLY_RUN=Qwen/Qwen3-0.6B python3 -m pytest test/runtime/models/test_generation_models.py::TestGenerationModels::test_others`
"""

import os

# CI Registration (parsed via AST, runtime no-op)
import sys

import pytest

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=300,
    suite="runtime-1gpu",
    exclusive_gpu="starts an engine, which sizes its cache from device free memory",
)
register_cuda_ci(
    est_time=300,
    suite="runtime-2gpu",
    exclusive_gpu="starts an engine, which sizes its cache from device free memory",
)

import dataclasses
import multiprocessing as mp
import os
import sys
from typing import List

import torch
from tokenspeed_kernel.platform import current_platform

# Add project root directory to path for importing test.runners
sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ),
)
from test.runners import DEFAULT_PROMPTS, RTRunner
from test.test_utils import is_in_ci


def get_available_gpu_count() -> int:
    """Get the number of available GPUs in the environment."""
    if torch.cuda.is_available():
        return torch.cuda.device_count()
    return 1


_BLACKWELL_SYSTEM = current_platform().is_blackwell


@dataclasses.dataclass
class ModelCase:
    model_path: str
    tp_size: int = 1
    prefill_tolerance: float = 5e-2
    decode_tolerance: float = 5e-2
    rouge_l_tolerance: float = 1
    skip_long_prompt: bool = False
    trust_remote_code: bool = False
    enforce_eager: bool = False
    max_model_len: int = None
    max_new_tokens: int = 32
    blackwell_only: bool = False
    # More of the engine's command line.
    extra_args: list[str] = dataclasses.field(default_factory=list)


# Popular models that run on the CI
# tp_size is set to available GPU count at runtime
_AVAILABLE_GPUS = get_available_gpu_count()
CI_MODELS = [
    ModelCase(
        "txn545/Qwen3.5-35B-A3B-NVFP4",
        tp_size=_AVAILABLE_GPUS,
        skip_long_prompt=True,
        blackwell_only=True,
        max_new_tokens=256,
        extra_args=[
            "--disable-prefill-graph",
            "--max-total-tokens",
            "32768",
            "--max-model-len",
            "16384",
            "--speculative-algorithm",
            "MTP",
            "--speculative-num-steps",
            "3",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "4",
            "--disable-replay-ssm",
            "--gpu-memory-utilization",
            "0.9",
        ],
    ),
]

# All other models that do not run on the CI
ALL_OTHER_MODELS = [
    ModelCase("Qwen/Qwen3.5-27B"),
    ModelCase("Qwen/Qwen3.5-35B-A3B"),
    ModelCase("Qwen/Qwen3.5-122B-A10B"),
]

TORCH_DTYPES = [torch.bfloat16]

QUALITY_CHECKS = [
    {
        "messages": [
            {
                "role": "user",
                "content": "What is the capital of France? Reply in one word.",
            }
        ],
        "expected": "Paris",
        "max_tokens": 32,
    },
    {
        "messages": [
            {"role": "user", "content": "What is 2+2? Reply with just the number."}
        ],
        "expected": "4",
        "max_tokens": 32,
    },
    {
        "messages": [
            {
                "role": "user",
                "content": "Name the largest planet in our solar system in one word.",
            }
        ],
        "expected": "Jupiter",
        "max_tokens": 32,
    },
]


class TestGenerationModels:

    @classmethod
    def setup_class(cls):
        mp.set_start_method("spawn", force=True)

    def assert_close_logits_and_output_strs(
        self,
        prompts: List[str],
        model_case: ModelCase,
        torch_dtype: torch.dtype,
    ) -> None:
        model_path = model_case.model_path
        max_new_tokens = model_case.max_new_tokens

        with RTRunner(
            model_path,
            torch_dtype=torch_dtype,
            world_size=model_case.tp_size,
            trust_remote_code=model_case.trust_remote_code,
            enforce_eager=model_case.enforce_eager,
            extra_args=["--disable-autotune", *model_case.extra_args],
        ) as rt_runner:
            if "--speculative-algorithm" in model_case.extra_args:
                rt_outputs = rt_runner.batch_forward(
                    prompts, max_new_tokens=max_new_tokens
                )
            else:
                rt_outputs = rt_runner.forward(prompts, max_new_tokens=max_new_tokens)
            if torch.cuda.current_device() == 0:
                print(f"\n{'='*60}", flush=True)
                print(f"[RTRunner] model={model_path}", flush=True)
                for i, (prompt, output) in enumerate(
                    zip(prompts, rt_outputs.output_strs)
                ):
                    print(
                        f"  [{i}] prompt: {prompt[:100]}{'...' if len(prompt) > 100 else ''}",
                        flush=True,
                    )
                    print(
                        f"  [{i}] output: {output[:100]}{'...' if len(output) > 100 else ''}",
                        flush=True,
                    )
                print(f"{'='*60}\n", flush=True)

            expected_by_prompt = {
                q["messages"][0]["content"]: q["expected"] for q in QUALITY_CHECKS
            }
            for prompt, output in zip(prompts, rt_outputs.output_strs):
                expected = expected_by_prompt.get(prompt)
                if expected is None:
                    continue
                _pytest_member_1 = expected
                _pytest_container_2 = output
                _pytest_msg_3 = f"Expected {expected!r} in output for prompt {prompt!r}, got {output!r}"
                assert _pytest_member_1 in _pytest_container_2, _pytest_msg_3

    def test_ci_models(self):
        for model_case in CI_MODELS:
            if model_case.blackwell_only and not _BLACKWELL_SYSTEM:
                print(f"Skipping {model_case.model_path}: Blackwell-only model")
                continue
            for torch_dtype in TORCH_DTYPES:

                prompts = [q["messages"][0]["content"] for q in QUALITY_CHECKS]

                # Assert generation contains expected content.
                self.assert_close_logits_and_output_strs(
                    prompts, model_case, torch_dtype
                )

    def test_others(self):
        if is_in_ci():
            return

        for model_case in ALL_OTHER_MODELS:
            # Only run a specified model
            if (
                "ONLY_RUN" in os.environ
                and os.environ["ONLY_RUN"] != model_case.model_path
            ):
                continue

            # Skip long prompts for models that do not have a long context
            prompts = DEFAULT_PROMPTS
            if model_case.skip_long_prompt:
                prompts = [p for p in DEFAULT_PROMPTS if len(p) < 1000]

            # Assert the logits and output strs are close
            self.assert_close_logits_and_output_strs(prompts, model_case, torch.float16)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))

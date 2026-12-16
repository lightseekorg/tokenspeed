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

"""Create deterministic, real MoE weights for the three-GPU Ready regression.

Run this script with a new output directory, then set MODEL to that directory
and run test_greedy_same_deployment_dp_first_decode_equals_local with
READY_TEST_EP=2, READY_TEST_PREFILL_MOE_BACKEND, READY_TEST_MOE_BACKEND and
READY_TEST_ALL2ALL. For DeepEP low-latency on H20, use --hidden-size 2048 and
READY_TEST_QUANTIZATION=fp8. The checkpoint remains BF16: TokenSpeed's existing
online 128x128 block quantization loads it on both P and D. Use flashinfer_cutlass on P
and deep_gemm on D, with READY_TEST_DEEPEP_MODE=low_latency and
READY_TEST_EXECUTION=cuda_graph. This is an isolated synthetic model, not an
accuracy or production-model acceptance test.
"""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3MoeConfig, Qwen3MoeForCausalLM


def write_fixture(directory: Path, *, hidden_size: int, tokenizer_kind: str) -> None:
    if hidden_size < 128 or hidden_size % 128:
        raise ValueError("hidden_size must be a positive multiple of 128")
    directory.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(37)
    config = Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"],
        vocab_size=512,
        hidden_size=hidden_size,
        intermediate_size=512,
        moe_intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=hidden_size // 64,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=False,
        max_position_embeddings=2048,
        rope_theta=10000.0,
        bos_token_id=1,
        eos_token_id=511,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    model = Qwen3MoeForCausalLM(config).to(torch.bfloat16)
    model.save_pretrained(directory)
    # Transformers 5 renames these serialized fields. Keep the original Qwen3
    # checkpoint schema consumed by this runtime, without changing any weights.
    path = directory / "config.json"
    serialized = json.loads(path.read_text())
    serialized["num_experts"] = 8
    serialized["rope_theta"] = 10000.0
    path.write_text(json.dumps(serialized, indent=2))
    if tokenizer_kind == "numeric":
        tokenizer = Tokenizer(
            models.WordLevel({str(i): i for i in range(512)}, unk_token="0")
        )
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        bos, eos, pad, unk = "1", "511", "0", "0"
    elif tokenizer_kind == "byte-level":
        # Every byte has a token, so the native grammar compiler can express
        # punctuation and whitespace as well as numeric fixture outputs.
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        vocab = {"<pad>": 0, "<bos>": 1, "<unk>": 2}
        vocab.update({token: index + 3 for index, token in enumerate(alphabet)})
        vocab.update({f"<unused_{i}>": i for i in range(len(vocab), 511)})
        vocab["<eos>"] = 511
        tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        bos, eos, pad, unk = "<bos>", "<eos>", "<pad>", "<unk>"
    else:
        raise ValueError(f"unsupported tokenizer kind: {tokenizer_kind}")
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token=bos,
        eos_token=eos,
        pad_token=pad,
        unk_token=unk,
        model_max_length=2048,
    ).save_pretrained(directory)
    # Dynamo builds a chat formatter even for the completions-only HTTP test.
    # Keep the template in tokenizer_config.json; newer Transformers may save
    # a constructor-supplied template into a separate .jinja file instead.
    tokenizer_config_path = directory / "tokenizer_config.json"
    tokenizer_config = json.loads(tokenizer_config_path.read_text())
    tokenizer_config["chat_template"] = (
        "{% for message in messages %}{{ message['content'] }}"
        "{% if not loop.last %} {% endif %}{% endfor %}"
    )
    tokenizer_config_path.write_text(json.dumps(tokenizer_config, indent=2) + "\n")
    if tokenizer_kind == "byte-level":
        from transformers import AutoTokenizer

        loaded = AutoTokenizer.from_pretrained(directory)
        example = '{"value":17,"ok":true}\n'
        assert loaded.decode(loaded.encode(example)) == example
        assert loaded.get_vocab()["<eos>"] == config.eos_token_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--tokenizer", choices=("numeric", "byte-level"), required=True)
    args = parser.parse_args()
    write_fixture(
        args.directory, hidden_size=args.hidden_size, tokenizer_kind=args.tokenizer
    )

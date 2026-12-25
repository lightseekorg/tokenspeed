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

import argparse
import ast
import os
import re
import subprocess
import tomllib
from collections import Counter
from pathlib import Path

KERNEL_SOURCE_ROOT = "tokenspeed-kernel/python/tokenspeed_kernel/"
KERNEL_TRITON_ADAPTER = KERNEL_SOURCE_ROOT + "_triton.py"
KERNEL_STOCK_TRITON_INTEROP = frozenset(
    {
        KERNEL_SOURCE_ROOT + "ops/attention/kda/_triton/fla.py",
        KERNEL_SOURCE_ROOT + "thirdparty/msa/cute/src/common/cute_dsl_utils.py",
    }
)
KERNEL_STOCK_TRITON_ROOT = KERNEL_SOURCE_ROOT + "thirdparty/gluon_petit/"
SCHEDULER_FORBIDDEN_IDENTIFIERS = re.compile(
    r"\b(?:page_size|rows_per_page|entry_stride_tokens)\b"
)
AMD_DISTRIBUTION = re.compile(
    r"(?<![A-Za-z0-9_.-])tokenspeed[-_]kernel(?![A-Za-z0-9_.-])",
    re.IGNORECASE,
)
SCHEDULER_SOURCE_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".py",
}
VENDOR_TEST_MARKERS = {
    "amd": re.compile(r"(?:^|_)(?:amd|rocm|gfx(?:950|1201|1250)|gluon)(?:_|\.|$)"),
    "nvidia": re.compile(
        r"(?:^|_)(?:nvidia|cuda|cute_dsl|cutedsl|cutlass|deep_gemm|deepgemm|"
        r"flashinfer|flash_mla|trtllm|sm(?:90|100|103|107))(?:_|\.|$)"
    ),
    "npu": re.compile(r"(?:^|_)(?:ascend|npu)(?:_|\.|$)"),
}
MIT_LICENSE_BODY = (
    "Permission is hereby granted, free of charge, to any person obtaining a copy "
    'of this software and associated documentation files (the "Software"), to deal '
    "in the Software without restriction, including without limitation the rights "
    "to use, copy, modify, merge, publish, distribute, sublicense, and/or sell "
    "copies of the Software, and to permit persons to whom the Software is "
    "furnished to do so, subject to the following conditions: "
    "The above copyright notice and this permission notice shall be included in "
    "all copies or substantial portions of the Software. "
    'THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR '
    "IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, "
    "FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE "
    "AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER "
    "LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, "
    "OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE "
    "SOFTWARE."
)

# These counters are ratchets: removing legacy imports is allowed, adding any
# occurrence beyond the recorded count for the same file and module is not.
RELATIVE_IMPORT_BASELINE = {
    "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsa/__init__.py": {
        (1, "attention"): 1,
    },
    "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/gemm/fp16/__init__.py": {
        (1, "linear_attnres_partials_gfx1250"): 1,
        (1, "mm"): 1,
    },
    "tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/rmha/_cute_dsl/cu_blocks_kernels.py": {
        (1, "fmha_bias_helper"): 1,
    },
    "tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/rmha/_cute_dsl/flash_fwd_combine.py": {
        (1, None): 1,
    },
    "tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/rmha/_cute_dsl/flash_fwd_sm100_bias.py": {
        (1, "fmha_bias_helper"): 1,
    },
    "tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/rmha/_cute_dsl/rel_decode.py": {
        (1, "flash_fwd_combine"): 1,
        (1, "flash_fwd_sm100_bias"): 1,
    },
    "tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/rmha/_cute_dsl/rel_decode_v2.py": {
        (1, "flash_fwd_sm100_bias_decode"): 2,
    },
    "tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/rmha/_cute_dsl/rel_extend.py": {
        (1, "cu_blocks_kernels"): 1,
        (1, "flash_fwd_sm100_bias"): 1,
        (1, "shearing_bias"): 1,
    },
    "tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/rmha/_cute_dsl/shearing_bias.py": {
        (1, "fmha_bias_helper"): 1,
    },
    "tokenspeed-kernel/python/tokenspeed_kernel/ops/sampling/triton/__init__.py": {
        (1, "common"): 1,
        (1, "generic"): 1,
        (1, "gumbel"): 1,
        (1, "logprobs"): 1,
        (1, "min_p"): 1,
        (1, "penalties"): 1,
        (1, "probability"): 1,
        (1, "spec_path"): 1,
        (1, "topk_topp"): 1,
        (1, "topp"): 1,
        (1, "verify"): 1,
    },
    "tokenspeed-kernel/python/tokenspeed_kernel/ops/sampling/triton/min_p.py": {
        (1, "gumbel"): 1,
    },
}
AMD_IMPORT_BASELINE = {
    "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py": {
        "tokenspeed_kernel.ops.attention.dsv41": 1,
    },
    "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/kda/prefill.py": {
        "tokenspeed_kernel.ops.attention.gdn.triton": 1,
    },
    "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py": {
        "tokenspeed_kernel.ops.attention.dsv41": 1,
    },
    "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/kda/prefill.py": {
        "tokenspeed_kernel.ops.attention.gdn.triton": 1,
    },
}
SCHEDULER_IDENTIFIER_BASELINE = {
    "tokenspeed-scheduler/tests/clang_tidy/ceil_div_test.cpp": 9,
    "tokenspeed-scheduler/tests/cpp/benchmark_decode_rounds.cpp": 3,
    "tokenspeed-scheduler/tests/cpp/benchmark_full_cache.cpp": 3,
    "tokenspeed-scheduler/tests/cpp/decode_round_benchmark.h": 13,
    "tokenspeed-scheduler/tests/cpp/full_cache_benchmark.h": 21,
    "tokenspeed-scheduler/tests/cpp/test_full_cache_benchmark.cpp": 7,
}
MIT_HEADER_EXCEPTIONS = frozenset(
    {
        "python/tokenspeed/runtime/engine/zmq_msgpack.py",
        "python/tokenspeed/runtime/execution/drafter/dflash.py",
        "python/tokenspeed/runtime/execution/drafter/dspark.py",
        "python/tokenspeed/runtime/layers/attention/kv_cache/recipes/spec.py",
        "python/tokenspeed/runtime/layers/attention/page_table.py",
        "python/tokenspeed/runtime/layers/dense/mxfp4.py",
        "python/tokenspeed/runtime/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_int8.py",
        "test/runtime/distributed/test_mla_dsa_pd_contract.py",
        "test/runtime/layers/test_gdn_qkv_split_fused.py",
        "test/runtime/layers/test_mla_decode_dcp.py",
        "test/runtime/layers/test_situ_activation.py",
        "test/runtime/test_deepseek_v4_mega_moe.py",
        "test/runtime/test_deepseek_v4_mtp_prefix_cache.py",
        "test/runtime/test_mxfp8_kv_pool.py",
        "test/runtime/test_v4_sliding_window_groups_smoke.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/activation/__init__.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/activation/cuda.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/activation/flashinfer.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/gdn/flashinfer.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mha/cuda.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/rmha/cuda.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/__init__.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/cuda.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/flashinfer.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/int8.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/layernorm/cuda.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/layernorm/flashinfer.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/quantization/__init__.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/quantization/cuda.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/quantization/flashinfer.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/quantization/triton.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/sampling/cuda.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/sampling/flashinfer.py",
        "tokenspeed-kernel/test/nvidia/ops/test_attention_rel_bias_fused.py",
        "tokenspeed-kernel/test/nvidia/ops/test_mxfp8_attention.py",
        "tokenspeed-kernel/test/ops/test_attention_dsv4.py",
        "tokenspeed-kernel/test/ops/test_attention_gdn.py",
        "tokenspeed-kernel/test/ops/test_store_sf_interleaved.py",
        "tokenspeed-mla/scripts/bench_k3_mla_decode.py",
        "python/tokenspeed/runtime/engine/zmq_wire.py",
        "python/tokenspeed/runtime/layers/attention/kv_cache/msa.py",
        "python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py",
        "test/ci_system/ci_utils.py",
        "test/runtime/distributed/test_multimodal_encoder_parallelism.py",
        "test/runtime/distributed/test_multimodal_shm_multinode.py",
        "test/runtime/test_ascend_dsa_verify.py",
        "test/runtime/test_async_llm_load_snapshot.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsa/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/kda/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/mha/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/mla/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/mla/_common.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/mla/extend.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/moe/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/moe/mxfp4/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/moe/mxfp4/routing.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsa/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/kda/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/mha/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/mla/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/mla/normalize_project_query.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/mla/reduce_project_value.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/rmha/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/fp16/__init__.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/latent_shared_decode.py",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/sampling/__init__.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kda/triton.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/msa/cuda.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/msa/cute_dsl.py",
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/msa/triton.py",
        "tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsa_amd.py",
        "tokenspeed-kernel/test/amd/ops/attention/test_gluon_kda_prefill_gfx950.py",
        "tokenspeed-kernel/test/amd/ops/attention/test_gluon_mla_decode_gfx950.py",
        "tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx1250.py",
        "tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py",
        "tokenspeed-kernel/test/ops/moe/test_latent_input.py",
        "tokenspeed-kernel/test/ops/test_attention_msa.py",
        "tokenspeed-kernel/test/ops/test_communication_policy.py",
        "tokenspeed-kernel/test/test_kimi_prefill_ops.py",
    }
)
VENDOR_TEST_PATH_EXCEPTIONS = frozenset(
    {
        "tokenspeed-kernel/test/ops/attention/test_ascend_gqa_prologue_dispatch.py",
        "tokenspeed-kernel/test/ops/test_ascend_memcpy.py",
        "tokenspeed-kernel/test/test_rocm_platform.py",
    }
)


def _error(path, line, rule, message):
    return f"{path}:{line}: {rule}: {message}"


def _repository_files(root):
    result = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode == 0:
        return sorted(os.fsdecode(name) for name in result.stdout.split(b"\0") if name)

    files = []
    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            name
            for name in dirnames
            if name != "__pycache__" and not name.startswith(".")
        ]
        for filename in filenames:
            path = Path(directory, filename)
            files.append(path.relative_to(root).as_posix())
    return sorted(files)


def _is_vendored(path):
    return path.startswith(KERNEL_SOURCE_ROOT + "thirdparty/")


def _imported_modules(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node, alias.name
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            yield node, node.module


def _check_relative_imports(path, tree):
    if _is_vendored(path):
        return []
    errors = []
    seen = Counter()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.level == 0:
            continue
        key = (node.level, node.module)
        seen[key] += 1
        allowed = RELATIVE_IMPORT_BASELINE.get(path, {}).get(key, 0)
        if seen[key] > allowed:
            errors.append(
                _error(
                    path,
                    node.lineno,
                    "absolute-imports",
                    "first-party Python must use absolute imports",
                )
            )
    return errors


def _normalized_python_comments(lines):
    normalized = []
    for line in lines:
        line = line.strip()
        if line.startswith("#"):
            line = line[1:].strip()
        normalized.append(line)
    return " ".join(" ".join(normalized).split())


def _check_mit_header(path, text):
    if _is_vendored(path) or path in MIT_HEADER_EXCEPTIONS:
        return []
    lines = text.splitlines()
    copyright_notice = any(
        re.search(r"copyright.*lightseek foundation", line, re.IGNORECASE)
        for line in lines[:8]
    )
    if not copyright_notice:
        return []
    if MIT_LICENSE_BODY in _normalized_python_comments(lines[:60]):
        return []
    return [
        _error(
            path,
            1,
            "mit-header",
            "LightSeek copyright notices must include the full MIT license header",
        )
    ]


def _check_scheduler_identifiers(path, text):
    if not path.startswith("tokenspeed-scheduler/"):
        return []
    allowed = SCHEDULER_IDENTIFIER_BASELINE.get(path, 0)
    errors = []
    seen = 0
    for match in SCHEDULER_FORBIDDEN_IDENTIFIERS.finditer(text):
        seen += 1
        if seen <= allowed:
            continue
        errors.append(
            _error(
                path,
                text.count("\n", 0, match.start()) + 1,
                "scheduler-token-quantities",
                f"{match.group()} is forbidden; use an explicit token quantity",
            )
        )
    return errors


def _check_kernel_boundaries(path, tree):
    if not path.startswith(KERNEL_SOURCE_ROOT):
        return []
    errors = []
    if (
        path != KERNEL_TRITON_ADAPTER
        and path not in KERNEL_STOCK_TRITON_INTEROP
        and not path.startswith(KERNEL_STOCK_TRITON_ROOT)
    ):
        for node, module in _imported_modules(tree):
            root_module = module.split(".", 1)[0]
            if root_module in {"triton", "tokenspeed_triton"}:
                errors.append(
                    _error(
                        path,
                        node.lineno,
                        "kernel-triton-adapter",
                        "import Triton through tokenspeed_kernel._triton",
                    )
                )

    torch_aliases = {"torch"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch":
                    torch_aliases.add(alias.asname or "torch")
                elif alias.name == "torch.compile":
                    errors.append(
                        _error(
                            path,
                            node.lineno,
                            "kernel-no-torch-compile",
                            "use an explicit fused kernel instead of torch.compile",
                        )
                    )
        elif isinstance(node, ast.ImportFrom) and node.module == "torch":
            for alias in node.names:
                if alias.name == "compile":
                    errors.append(
                        _error(
                            path,
                            node.lineno,
                            "kernel-no-torch-compile",
                            "use an explicit fused kernel instead of torch.compile",
                        )
                    )
        elif (
            isinstance(node, ast.Attribute)
            and node.attr == "compile"
            and isinstance(node.value, ast.Name)
            and node.value.id in torch_aliases
        ):
            errors.append(
                _error(
                    path,
                    node.lineno,
                    "kernel-no-torch-compile",
                    "use an explicit fused kernel instead of torch.compile",
                )
            )
    return errors


def _check_amd_imports(path, tree):
    if not path.startswith("tokenspeed-kernel-amd/"):
        return []
    errors = []
    seen = Counter()
    for node, module in _imported_modules(tree):
        if module != "tokenspeed_kernel" and not module.startswith(
            "tokenspeed_kernel."
        ):
            continue
        seen[module] += 1
        allowed = AMD_IMPORT_BASELINE.get(path, {}).get(module, 0)
        if seen[module] > allowed:
            errors.append(
                _error(
                    path,
                    node.lineno,
                    "amd-kernel-independence",
                    "tokenspeed-kernel-amd must not import tokenspeed_kernel",
                )
            )
    return errors


def _check_amd_manifest(root):
    path = root / "tokenspeed-kernel-amd/pyproject.toml"
    if not path.is_file():
        return []
    relative_path = path.relative_to(root).as_posix()
    try:
        with path.open("rb") as stream:
            data = tomllib.load(stream)
    except tomllib.TOMLDecodeError as error:
        return [_error(relative_path, 1, "amd-kernel-independence", str(error))]

    dependencies = []
    dependencies.extend(data.get("build-system", {}).get("requires", []))
    project = data.get("project", {})
    dependencies.extend(project.get("dependencies", []))
    for group in project.get("optional-dependencies", {}).values():
        dependencies.extend(group)
    return [
        _error(
            relative_path,
            1,
            "amd-kernel-independence",
            f"tokenspeed-kernel dependency is forbidden: {dependency}",
        )
        for dependency in dependencies
        if AMD_DISTRIBUTION.search(dependency)
    ]


def _check_amd_requirements(path, text):
    if not path.startswith("tokenspeed-kernel-amd/"):
        return []
    name = Path(path).name
    if not name.startswith("requirements") or not name.endswith(".txt"):
        return []
    errors = []
    for line_number, line in enumerate(text.splitlines(), 1):
        requirement = line.split("#", 1)[0]
        match = AMD_DISTRIBUTION.search(requirement)
        if match:
            errors.append(
                _error(
                    path,
                    line_number,
                    "amd-kernel-independence",
                    "tokenspeed-kernel dependency is forbidden",
                )
            )
    return errors


def _check_vendor_test_path(path):
    filename = Path(path).name
    if not filename.startswith(("test_", "check_")):
        return []
    if path.startswith("tokenspeed-kernel-amd/"):
        return [
            _error(
                path,
                1,
                "vendor-test-path",
                "AMD kernel tests belong under tokenspeed-kernel/test/amd",
            )
        ]
    prefix = "tokenspeed-kernel/test/"
    if not path.startswith(prefix) or path in VENDOR_TEST_PATH_EXCEPTIONS:
        return []
    owner = path[len(prefix) :].split("/", 1)[0]
    if owner in VENDOR_TEST_MARKERS and VENDOR_TEST_MARKERS[owner].search(filename):
        return []
    for vendor, marker in VENDOR_TEST_MARKERS.items():
        if marker.search(filename) and owner != vendor:
            return [
                _error(
                    path,
                    1,
                    "vendor-test-path",
                    f"{vendor}-specific tests belong under tokenspeed-kernel/test/{vendor}",
                )
            ]
    return []


def check_repository(root):
    root = Path(root).resolve()
    errors = []
    errors.extend(_check_amd_manifest(root))
    for relative_path in _repository_files(root):
        path = root / relative_path
        if not path.is_file():
            continue
        errors.extend(_check_vendor_test_path(relative_path))
        suffix = path.suffix
        if (
            suffix == ".py"
            or (
                relative_path.startswith("tokenspeed-scheduler/")
                and suffix in SCHEDULER_SOURCE_SUFFIXES
            )
            or relative_path.startswith("tokenspeed-kernel-amd/")
        ):
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            errors.extend(_check_scheduler_identifiers(relative_path, text))
            errors.extend(_check_amd_requirements(relative_path, text))
            if suffix != ".py":
                continue
            try:
                tree = ast.parse(text, filename=relative_path)
            except SyntaxError as error:
                errors.append(
                    _error(
                        relative_path,
                        error.lineno or 1,
                        "python-syntax",
                        error.msg,
                    )
                )
                continue
            errors.extend(_check_relative_imports(relative_path, tree))
            errors.extend(_check_mit_header(relative_path, text))
            errors.extend(_check_kernel_boundaries(relative_path, tree))
            errors.extend(_check_amd_imports(relative_path, tree))
    return sorted(errors)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    args = parser.parse_args(argv)
    errors = check_repository(args.repo_root)
    for error in errors:
        print(error)
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())

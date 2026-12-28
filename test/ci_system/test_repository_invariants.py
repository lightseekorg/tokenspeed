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

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / ".github/scripts/check_repository_invariants.py"
SPEC = importlib.util.spec_from_file_location("repository_invariants", SCRIPT)
invariants = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(invariants)

FULL_MIT_HEADER = """\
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


def write_source(root, relative_path, text=""):
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_first_party_relative_import_fails_but_vendored_import_is_allowed(tmp_path):
    first_party = "python/tokenspeed/runtime/example.py"
    write_source(tmp_path, first_party, "from . import sibling\n")
    vendored = invariants.KERNEL_SOURCE_ROOT + "thirdparty/example/module.py"
    write_source(tmp_path, vendored, "from . import sibling\n")

    errors = invariants.check_repository(tmp_path)

    assert len(errors) == 1
    assert first_party in errors[0]
    assert "absolute-imports" in errors[0]


def test_amd_import_baseline_only_allows_existing_count(tmp_path):
    path = "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py"
    write_source(
        tmp_path, path, "from tokenspeed_kernel.ops.attention.dsv41 import x\n"
    )
    assert invariants.check_repository(tmp_path) == []

    write_source(
        tmp_path,
        path,
        "from tokenspeed_kernel.ops.attention.dsv41 import x\n"
        "from tokenspeed_kernel.ops.attention.dsv41 import y\n",
    )
    errors = invariants.check_repository(tmp_path)
    assert len(errors) == 1
    assert ":2: amd-kernel-independence:" in errors[0]


@pytest.mark.parametrize(
    "identifier", ["page_size", "rows_per_page", "entry_stride_tokens"]
)
def test_scheduler_rejects_backend_geometry_identifiers(tmp_path, identifier):
    path = "tokenspeed-scheduler/src/cache.cpp"
    write_source(tmp_path, path, f"int {identifier} = 16;\n")

    errors = invariants.check_repository(tmp_path)

    assert len(errors) == 1
    assert "scheduler-token-quantities" in errors[0]
    assert identifier in errors[0]


def test_scheduler_identifier_baseline_only_allows_existing_count(tmp_path):
    path = "tokenspeed-scheduler/tests/clang_tidy/ceil_div_test.cpp"
    allowed = invariants.SCHEDULER_IDENTIFIER_BASELINE[path]
    write_source(tmp_path, path, "int page_size = 1;\n" * allowed)
    assert invariants.check_repository(tmp_path) == []

    write_source(tmp_path, path, "int page_size = 1;\n" * (allowed + 1))
    errors = invariants.check_repository(tmp_path)
    assert len(errors) == 1
    assert f"{path}:{allowed + 1}: scheduler-token-quantities:" in errors[0]


def test_scheduler_allows_explicit_token_quantity_names(tmp_path):
    write_source(
        tmp_path,
        "tokenspeed-scheduler/python/cache.py",
        "page_size_tokens = 16\nrows_per_page_tokens = 8\n",
    )

    assert invariants.check_repository(tmp_path) == []


@pytest.mark.parametrize(
    ("path", "source", "expected_errors"),
    [
        (
            invariants.KERNEL_SOURCE_ROOT + "ops/gemm/example.py",
            "import triton\n",
            1,
        ),
        (
            invariants.KERNEL_SOURCE_ROOT + "ops/gemm/example.py",
            "import tokenspeed_triton\n",
            1,
        ),
        (invariants.KERNEL_TRITON_ADAPTER, "import tokenspeed_triton\n", 0),
        (
            invariants.KERNEL_SOURCE_ROOT + "ops/attention/kda/_triton/fla.py",
            "from triton.runtime.jit import ConstexprFunction\n",
            0,
        ),
        (
            invariants.KERNEL_SOURCE_ROOT
            + "thirdparty/msa/cute/src/common/cute_dsl_utils.py",
            "from triton.tools.disasm import extract\n",
            0,
        ),
        (
            invariants.KERNEL_SOURCE_ROOT + "thirdparty/example/module.py",
            "from .triton import helper\n",
            0,
        ),
        ("tokenspeed-kernel/test/test_triton_adapter.py", "import triton\n", 0),
    ],
)
def test_kernel_triton_import_boundary_and_exact_exceptions(
    tmp_path, path, source, expected_errors
):
    write_source(tmp_path, path, source)

    errors = invariants.check_repository(tmp_path)

    assert len(errors) == expected_errors
    if expected_errors:
        assert "kernel-triton-adapter" in errors[0]


@pytest.mark.parametrize(
    "source",
    [
        "import torch\n@torch.compile\ndef kernel(): pass\n",
        "from torch import compile\n",
        "import torch.compile\n",
        "import torch as th\nth.compile(kernel)\n",
        "if True:\n    if True:\n        import torch as th\n@th.compile\ndef kernel(): pass\n",
    ],
)
def test_kernel_rejects_torch_compile(tmp_path, source):
    write_source(
        tmp_path, invariants.KERNEL_SOURCE_ROOT + "ops/gemm/example.py", source
    )

    errors = invariants.check_repository(tmp_path)

    assert len(errors) == 1
    assert "kernel-no-torch-compile" in errors[0]


def test_kernel_allows_torch_compiler_disable(tmp_path):
    write_source(
        tmp_path,
        invariants.KERNEL_SOURCE_ROOT + "ops/gemm/example.py",
        "import torch\ntorch.compiler.disable(kernel)\n",
    )

    assert invariants.check_repository(tmp_path) == []


def test_amd_rejects_kernel_import_but_allows_its_own_package(tmp_path):
    path = "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/example.py"
    write_source(tmp_path, path, "from tokenspeed_kernel.ops import example\n")
    write_source(
        tmp_path,
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/other.py",
        "from tokenspeed_kernel_amd.ops import example\n",
    )

    errors = invariants.check_repository(tmp_path)

    assert len(errors) == 1
    assert "amd-kernel-independence" in errors[0]
    assert path in errors[0]


def test_amd_rejects_kernel_manifest_and_requirements_dependencies(tmp_path):
    write_source(
        tmp_path,
        "tokenspeed-kernel-amd/pyproject.toml",
        '[project]\ndependencies = ["tokenspeed-kernel>=1", "tokenspeed-kernel-amd"]\n',
    )
    write_source(
        tmp_path,
        "tokenspeed-kernel-amd/requirements-rocm.txt",
        "tokenspeed-kernel @ file:///workspace/tokenspeed-kernel\n",
    )

    errors = invariants.check_repository(tmp_path)

    assert len(errors) == 2
    assert all("amd-kernel-independence" in error for error in errors)


@pytest.mark.parametrize(
    ("path", "expected_vendor"),
    [
        ("tokenspeed-kernel/test/ops/test_gluon_example.py", "amd"),
        ("tokenspeed-kernel/test/ops/test_cuda_example.py", "nvidia"),
        ("tokenspeed-kernel/test/ops/test_ascend_example.py", "npu"),
        ("tokenspeed-kernel/test/nvidia/ops/test_gluon_example.py", "amd"),
        ("tokenspeed-kernel/test/amd/ops/test_gluon_example.py", None),
        (
            "tokenspeed-kernel/test/amd/gfx950/ops/attention/"
            "test_gluon_dsa_flashinfer_topk_gfx950.py",
            None,
        ),
        ("tokenspeed-kernel/test/ops/test_triton_example.py", None),
        ("tokenspeed-kernel/test/test_rocm_platform.py", None),
    ],
)
def test_vendor_tests_use_vendor_directories(tmp_path, path, expected_vendor):
    write_source(tmp_path, path)

    errors = invariants.check_repository(tmp_path)

    if expected_vendor is None:
        assert errors == []
    else:
        assert len(errors) == 1
        assert f"tokenspeed-kernel/test/{expected_vendor}" in errors[0]


def test_amd_package_tests_belong_with_shared_kernel_test_utilities(tmp_path):
    write_source(
        tmp_path,
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/test_example.py",
    )

    errors = invariants.check_repository(tmp_path)

    assert len(errors) == 1
    assert "tokenspeed-kernel/test/amd" in errors[0]


def test_lightseek_copyright_requires_complete_mit_header(tmp_path):
    path = "python/tokenspeed/runtime/example.py"
    write_source(tmp_path, path, "# Copyright (c) 2026 LightSeek Foundation\n")

    errors = invariants.check_repository(tmp_path)

    assert len(errors) == 1
    assert "mit-header" in errors[0]

    write_source(tmp_path, path, FULL_MIT_HEADER)
    assert invariants.check_repository(tmp_path) == []


def test_mit_check_rejects_partial_license_text(tmp_path):
    path = "python/tokenspeed/runtime/example.py"
    partial = FULL_MIT_HEADER.replace(
        "# The above copyright notice and this permission notice shall be included in\n"
        "# all copies or substantial portions of the Software.\n",
        "",
    )
    write_source(tmp_path, path, partial)

    errors = invariants.check_repository(tmp_path)

    assert len(errors) == 1
    assert "mit-header" in errors[0]


def test_mit_check_ignores_other_copyrights_and_vendored_sources(tmp_path):
    write_source(
        tmp_path,
        "python/tokenspeed/runtime/external.py",
        "# Copyright (c) 2026 Example Project\n",
    )
    write_source(
        tmp_path,
        invariants.KERNEL_SOURCE_ROOT + "thirdparty/example/module.py",
        "# Copyright (c) 2026 LightSeek Foundation\n",
    )

    assert invariants.check_repository(tmp_path) == []


def test_cli_reports_violations_and_returns_failure(tmp_path, capsys):
    write_source(
        tmp_path,
        "tokenspeed-scheduler/python/cache.py",
        "page_size = 16\n",
    )

    assert invariants.main(["--repo-root", str(tmp_path)]) == 1
    output = capsys.readouterr().out
    assert "scheduler-token-quantities" in output
    assert "cache.py:1" in output


def test_runtime_rejects_vendor_kernel_imports_but_allows_public_kernel_api(tmp_path):
    runtime = "python/tokenspeed/runtime/layers/example.py"
    write_source(
        tmp_path,
        "python/tokenspeed/runtime/layers/allowed.py",
        "from tokenspeed_kernel.platform import current_platform\n",
    )
    write_source(
        tmp_path,
        runtime,
        "import triton\nfrom tokenspeed_kernel_amd.ops import gemm\n",
    )

    errors = invariants.check_repository(tmp_path)

    assert len(errors) == 2
    assert all("runtime-kernel-boundary" in error for error in errors)
    assert all(runtime in error for error in errors)


def test_runtime_kernel_import_baseline_only_allows_existing_count(tmp_path):
    path = "python/tokenspeed/runtime/layers/attention/dcp/comm.py"
    write_source(tmp_path, path, "from tokenspeed_kernel_amd.ops import dcp_value\n")
    assert invariants.check_repository(tmp_path) == []

    write_source(
        tmp_path,
        path,
        "from tokenspeed_kernel_amd.ops import dcp_value\n"
        "from tokenspeed_kernel_amd.ops import other\n",
    )
    errors = invariants.check_repository(tmp_path)
    assert len(errors) == 1
    assert f"{path}:2: runtime-kernel-boundary:" in errors[0]


@pytest.mark.parametrize(
    "path",
    [
        invariants.KERNEL_SOURCE_ROOT + "ops/gemm/example.py",
        "tokenspeed-kernel/test/ops/test_example.py",
    ],
)
def test_kernel_packages_and_tests_reject_runtime_imports(tmp_path, path):
    write_source(tmp_path, path, "from tokenspeed.runtime import engine\n")

    errors = invariants.check_repository(tmp_path)

    assert len(errors) == 1
    assert "kernel-runtime-boundary" in errors[0]


def test_repository_has_no_unapproved_invariant_violations():
    assert invariants.check_repository(REPO_ROOT) == []

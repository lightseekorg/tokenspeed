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

"""Optional CUDA artifacts must not make ordinary startup depend on a valid build."""

import importlib.util
import shutil
from pathlib import Path

import pytest
from tokenspeed_kernel.thirdparty.cuda import full_vocab_scoring as scoring


@pytest.mark.parametrize("manifest", ["{", "null", "[]", "{}", "\udcff"])
def test_invalid_optional_manifest_is_unavailable(tmp_path, manifest):
    source = Path(scoring.__file__)
    copied = tmp_path / source.name
    shutil.copyfile(source, copied)
    spec = importlib.util.spec_from_file_location("optional_scoring_artifact", copied)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    library = module._library()
    library.parent.mkdir(parents=True)
    library.touch()
    library.with_suffix(".json").write_bytes(
        manifest.encode("utf-8", errors="surrogateescape")
    )
    assert not module.available()

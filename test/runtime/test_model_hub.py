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

"""Exercise the internal model repository adapter."""

import os
import sys

import httpx
import huggingface_hub
from huggingface_hub.utils import HfHubHTTPError, LocalEntryNotFoundError

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime import model_hub


def test_download_wrappers_forward_arguments_and_resolve_dynamically(
    monkeypatch,
) -> None:
    calls: list[tuple[tuple, dict]] = []

    def fake_snapshot(*args, **kwargs):
        calls.append((args, kwargs))
        return "/snapshot"

    def fake_file(*args, **kwargs):
        calls.append((args, kwargs))
        return "/snapshot/config.json"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_file)

    assert (
        model_hub.snapshot_download(
            "org/model", revision="main", ignore_patterns=["*.bin"]
        )
        == "/snapshot"
    )
    assert (
        model_hub.snapshot_download(repo_id="org/model", allow_patterns=["*.json"])
        == "/snapshot"
    )
    assert (
        model_hub.hf_hub_download("org/model", "config.json", revision="main")
        == "/snapshot/config.json"
    )
    assert calls == [
        (("org/model",), {"revision": "main", "ignore_patterns": ["*.bin"]}),
        ((), {"repo_id": "org/model", "allow_patterns": ["*.json"]}),
        (("org/model", "config.json"), {"revision": "main"}),
    ]


def test_cache_lookup_reads_local_cache_and_normalizes_missing_sentinel(
    tmp_path,
) -> None:
    revision = "a" * 40
    repo_dir = tmp_path / "models--org--model"
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "refs" / "main").write_text(revision)
    snapshot_dir = repo_dir / "snapshots" / revision
    snapshot_dir.mkdir(parents=True)
    config_file = snapshot_dir / "config.json"
    config_file.write_text("{}")
    no_exist_dir = repo_dir / ".no_exist" / revision
    no_exist_dir.mkdir(parents=True)
    (no_exist_dir / "missing.json").write_text("")

    assert model_hub.try_to_load_from_cache(
        "org/model", "config.json", cache_dir=tmp_path
    ) == str(config_file)
    # huggingface_hub returns a non-str sentinel for cached-as-missing entries;
    # the adapter normalizes both that sentinel and uncached lookups to None.
    assert not isinstance(
        huggingface_hub.try_to_load_from_cache(
            "org/model", "missing.json", cache_dir=tmp_path
        ),
        (str, type(None)),
    )
    assert (
        model_hub.try_to_load_from_cache(
            "org/model", "missing.json", cache_dir=tmp_path
        )
        is None
    )
    assert (
        model_hub.try_to_load_from_cache(
            "org/uncached", "config.json", cache_dir=tmp_path
        )
        is None
    )


def test_list_repo_root_entries_uses_the_backend_filesystem(monkeypatch) -> None:
    seen: list[tuple] = []

    class FakeFS:
        def ls(self, path, *, detail, revision):
            seen.append((path, detail, revision))
            return ["org/model/a.safetensors", "org/model/b.bin"]

    monkeypatch.setattr(huggingface_hub, "HfFileSystem", FakeFS)
    assert model_hub.list_repo_root_entries("org/model", revision="abc") == [
        "org/model/a.safetensors",
        "org/model/b.bin",
    ]
    assert seen == [("org/model", False, "abc")]


def test_offline_reads_the_backend_constant_dynamically(monkeypatch) -> None:
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    assert model_hub.is_offline() is True
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)
    assert model_hub.is_offline() is False


def test_enable_hf_transfer_respects_environment(monkeypatch) -> None:
    monkeypatch.delenv("HF_HUB_ENABLE_HF_TRANSFER", raising=False)
    monkeypatch.setattr(
        huggingface_hub.constants, "HF_HUB_ENABLE_HF_TRANSFER", False, raising=False
    )
    model_hub.enable_hf_transfer()
    assert huggingface_hub.constants.HF_HUB_ENABLE_HF_TRANSFER is True

    monkeypatch.setattr(
        huggingface_hub.constants, "HF_HUB_ENABLE_HF_TRANSFER", False, raising=False
    )
    monkeypatch.setenv("HF_HUB_ENABLE_HF_TRANSFER", "0")
    model_hub.enable_hf_transfer()
    assert huggingface_hub.constants.HF_HUB_ENABLE_HF_TRANSFER is False

    monkeypatch.delenv("HF_HUB_ENABLE_HF_TRANSFER", raising=False)
    monkeypatch.delattr(
        huggingface_hub.constants, "HF_HUB_ENABLE_HF_TRANSFER", raising=False
    )
    model_hub.enable_hf_transfer()
    assert not hasattr(huggingface_hub.constants, "HF_HUB_ENABLE_HF_TRANSFER")


def test_error_classification_supports_hub_and_httpx_errors() -> None:
    request = httpx.Request("GET", "https://huggingface.co/api/models/org/model")
    response = httpx.Response(429, request=request)
    hub_error = HfHubHTTPError("429", response=response)
    assert model_hub.http_response(hub_error) is response
    assert (
        model_hub.http_response(
            httpx.HTTPStatusError("429", request=request, response=response)
        )
        is response
    )
    assert model_hub.http_response(RuntimeError("other")) is None

    cause = httpx.ConnectTimeout("timeout")
    cache_error = LocalEntryNotFoundError("missing")
    cache_error.__cause__ = cause
    assert model_hub.cache_miss_cause(cache_error) is cause
    assert model_hub.cache_miss_cause(RuntimeError("other")) is None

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
        model_hub.snapshot_download(
            repo_id="org/model", allow_patterns=["*.json"]
        )
        == "/snapshot"
    )
    assert (
        model_hub.hf_hub_download(
            "org/model", "config.json", revision="main"
        )
        == "/snapshot/config.json"
    )
    assert calls == [
        (("org/model",), {"revision": "main", "ignore_patterns": ["*.bin"]}),
        ((), {"repo_id": "org/model", "allow_patterns": ["*.json"]}),
        (("org/model", "config.json"), {"revision": "main"}),
    ]


def test_cache_lookup_normalizes_missing_sentinel(monkeypatch) -> None:
    class Missing:
        pass

    monkeypatch.setattr(
        huggingface_hub, "try_to_load_from_cache", lambda *a, **k: Missing()
    )
    assert model_hub.try_to_load_from_cache("org/model", "config.json") is None

    monkeypatch.setattr(
        huggingface_hub, "try_to_load_from_cache", lambda *a, **k: "/cache/file"
    )
    assert (
        model_hub.try_to_load_from_cache("org/model", "config.json")
        == "/cache/file"
    )


def test_list_repo_files_uses_the_backend_filesystem(monkeypatch) -> None:
    seen: list[tuple] = []

    class FakeFS:
        def ls(self, path, *, detail, revision):
            seen.append((path, detail, revision))
            return ["org/model/a.safetensors", "org/model/b.bin"]

    monkeypatch.setattr(huggingface_hub, "HfFileSystem", FakeFS)
    assert model_hub.list_repo_files("org/model", revision="abc") == [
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
    monkeypatch.setattr(model_hub.importlib.util, "find_spec", lambda name: object())
    model_hub.enable_hf_transfer()
    assert huggingface_hub.constants.HF_HUB_ENABLE_HF_TRANSFER is True

    monkeypatch.setattr(
        huggingface_hub.constants, "HF_HUB_ENABLE_HF_TRANSFER", False, raising=False
    )
    monkeypatch.setenv("HF_HUB_ENABLE_HF_TRANSFER", "0")
    model_hub.enable_hf_transfer()
    assert huggingface_hub.constants.HF_HUB_ENABLE_HF_TRANSFER is False


def test_error_classification_supports_hub_and_httpx_errors() -> None:
    request = httpx.Request("GET", "https://huggingface.co/api/models/org/model")
    response = httpx.Response(429, request=request)
    hub_error = HfHubHTTPError("429", response=response)
    assert model_hub.http_response(hub_error) is response
    assert (
        model_hub.http_response(httpx.HTTPStatusError("429", request=request, response=response))
        is response
    )
    assert model_hub.http_response(RuntimeError("other")) is None

    cause = httpx.ConnectTimeout("timeout")
    cache_error = LocalEntryNotFoundError("missing")
    cache_error.__cause__ = cause
    assert model_hub.cache_miss_cause(cache_error) is cause
    assert model_hub.cache_miss_cause(RuntimeError("other")) is None


def test_disable_progress_bars_is_lazy(monkeypatch) -> None:
    called: list[bool] = []
    monkeypatch.setattr(
        "huggingface_hub.utils.disable_progress_bars",
        lambda: called.append(True),
    )
    model_hub.disable_progress_bars()
    assert called == [True]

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

"""Internal adapter for model repository downloads and local cache lookups.

Every Hugging Face Hub operation in TokenSpeed goes through this module.
Callers must not import ``huggingface_hub`` directly, so the backend can be
replaced or made optional without touching model loading and configuration.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Any

import httpx
import huggingface_hub  # noqa: TID251
from huggingface_hub.utils import (  # noqa: TID251
    EntryNotFoundError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
)

__all__ = [
    "EntryNotFoundError",
    "HfHubHTTPError",
    "LocalEntryNotFoundError",
    "cache_miss_cause",
    "disable_progress_bars",
    "enable_hf_transfer",
    "hf_hub_download",
    "http_response",
    "is_offline",
    "list_repo_root_entries",
    "snapshot_download",
    "try_to_load_from_cache",
]


def is_offline() -> bool:
    """Whether the repository backend is configured to use only local files."""
    return bool(huggingface_hub.constants.HF_HUB_OFFLINE)


def enable_hf_transfer() -> None:
    """Enable ``hf_transfer`` for hub downloads when supported and installed."""
    if "HF_HUB_ENABLE_HF_TRANSFER" in os.environ:
        return
    if not hasattr(huggingface_hub.constants, "HF_HUB_ENABLE_HF_TRANSFER"):
        return
    if importlib.util.find_spec("hf_transfer") is not None:
        huggingface_hub.constants.HF_HUB_ENABLE_HF_TRANSFER = True


def disable_progress_bars() -> None:
    """Disable the backend's download progress bars."""
    from huggingface_hub.utils import disable_progress_bars as disable  # noqa: TID251

    disable()


def snapshot_download(*args: Any, **kwargs: Any) -> str:
    """Download a repository snapshot and return its local directory."""
    return huggingface_hub.snapshot_download(*args, **kwargs)


def hf_hub_download(*args: Any, **kwargs: Any) -> str:
    """Download one repository file and return its local path."""
    return huggingface_hub.hf_hub_download(*args, **kwargs)


def try_to_load_from_cache(*args: Any, **kwargs: Any) -> str | None:
    """Return a cached file path, or None when the file is absent."""
    path = huggingface_hub.try_to_load_from_cache(*args, **kwargs)
    return path if isinstance(path, str) else None


def list_repo_root_entries(repo_id: str, *, revision: str | None = None) -> list[str]:
    """List root-level entries in a repository at an optional revision.

    This is non-recursive and includes both files and subdirectories directly
    under the repository root, matching ``HfFileSystem.ls(repo_id, detail=False)``.

    Args:
        repo_id: Repository identifier (for example ``"org/model"``).
        revision: Optional branch, tag, or commit hash.

    Returns:
        Root-level entry paths prefixed with ``repo_id`` (for example
        ``"org/model/model.safetensors"``).
    """
    filesystem = huggingface_hub.HfFileSystem()
    return list(filesystem.ls(repo_id, detail=False, revision=revision))


def http_response(error: BaseException) -> httpx.Response | None:
    """Return the HTTP response carried by a backend HTTP error, if any."""
    if isinstance(error, HfHubHTTPError):
        return error.response
    if isinstance(error, httpx.HTTPStatusError):
        return error.response
    return None


def cache_miss_cause(error: BaseException) -> BaseException | None:
    """Return the underlying network error of a cache-miss error, if any."""
    if isinstance(error, LocalEntryNotFoundError):
        return error.__cause__
    return None

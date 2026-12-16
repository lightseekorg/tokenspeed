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

from contextlib import contextmanager
from contextvars import ContextVar

_prefill_workspaces: ContextVar[dict | None] = ContextVar(
    "dsa_prefill_workspaces", default=None
)


@contextmanager
def dsa_prefill_workspaces(*, enabled: bool, scratch=None):
    """Share scratch between indexer layers for one forward, then release all references."""
    token = _prefill_workspaces.set({"scratch": scratch} if enabled else None)
    try:
        yield
    finally:
        _prefill_workspaces.reset(token)


def current_dsa_prefill_workspaces():
    """Return this forward's stream-local workspace owners, if enabled."""
    return _prefill_workspaces.get()


_query_range_rows: ContextVar[int] = ContextVar(
    "dsa_prefill_query_range_rows", default=0
)


@contextmanager
def dsa_prefill_query_ranges(max_rows: int):
    """Size the shared query tile for the largest eligible range on this rank."""
    token = _query_range_rows.set(max_rows)
    try:
        yield
    finally:
        _query_range_rows.reset(token)


def current_dsa_prefill_query_rows() -> int:
    return _query_range_rows.get()

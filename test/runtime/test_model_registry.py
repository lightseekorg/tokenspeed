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

"""Every published in-tree model remains reachable through the model loader."""

import importlib
import pkgutil
import sys
from pathlib import Path

import tokenspeed.runtime.models as models
from tokenspeed.runtime.models.registry import ModelRegistry
from tokenspeed.runtime.plugins import ensure_loaded
from tokenspeed.runtime.plugins import registry as plugin_registry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")


def test_loader_resolves_every_published_model(monkeypatch):
    ensure_loaded()
    monkeypatch.setattr(plugin_registry, "_MODELS", {})
    # EntryClass is the published architecture contract used by model CI. Exercise
    # actual loader dispatch so a missing catalog entry or wrong reference fails.
    published = set()
    for info in pkgutil.iter_modules(models.__path__, prefix=f"{models.__name__}."):
        module = importlib.import_module(info.name)
        entries = vars(module).get("EntryClass", ())
        if isinstance(entries, type):
            entries = (entries,)
        for entry in entries:
            published.add(entry.__name__)
            assert ModelRegistry.resolve_model_cls(entry.__name__) == (
                entry,
                entry.__name__,
            )
    assert ModelRegistry.get_supported_archs() == published

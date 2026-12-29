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

"""Read test producers through the production multiprocess collector."""

import argparse
import importlib.util
import json
from pathlib import Path


def collect_samples(directory):
    from prometheus_client import CollectorRegistry

    path = (
        Path(__file__).resolve().parents[2]
        / "python/tokenspeed/runtime/metrics/multiprocess.py"
    )
    spec = importlib.util.spec_from_file_location("ts_test_multiprocess", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    registry = CollectorRegistry()
    module.MultiProcessCollector(registry, path=directory)
    return [
        {
            "name": sample.name,
            "value": sample.value,
            "labels": sample.labels,
            "kind": family.type,
        }
        for family in registry.collect()
        for sample in family.samples
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--samples", action="store_true")
    args = parser.parse_args()
    samples = collect_samples(args.directory)
    print(
        json.dumps(
            samples if args.samples else {row["name"]: row["value"] for row in samples}
        )
    )

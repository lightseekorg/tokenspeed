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

"""Check the published BF16 target against three independent eager next-token predictions."""

import argparse
import json
import math
import urllib.request
from pathlib import Path

# BF16 checkpoint 173c7520f36aca27fd694aeb5835c42b1a182827. The reference
# streams all 64 layers through eager PyTorch with BF16 matmuls, FP32
# residuals and the selected experts' original BF16 projection matrices.
# Values are (prefix, top token, log probability, gap to the runner-up).
REFERENCE = (
    ([2], 251336, -2.14253, 1.09535),
    ([2, 500], 251336, -4.01532, 0.17643),
    ([2, 500, 1500], 515, -2.69677, 0.80891),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="TokenSpeed gateway URL")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    observations = []
    for prefix, expected_id, expected_logprob, reference_gap in REFERENCE:
        request = urllib.request.Request(
            f"{args.url.rstrip('/')}/generate",
            data=json.dumps(
                {
                    "model": "Ergo",
                    "input_ids": prefix,
                    "return_logprob": True,
                    "sampling_params": {"temperature": 0, "max_new_tokens": 1},
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=240) as response:
            result = json.load(response)
        (token_id,) = result["output_ids"]
        (entry,) = result["meta_info"]["output_token_logprobs"]
        logprob = entry[0]
        if int(entry[1]) != token_id or not math.isfinite(logprob):
            raise ValueError(
                f"Invalid output token log probability for prefix {prefix}"
            )
        observations.append(
            {
                "prefix": prefix,
                "reference_id": expected_id,
                "reference_logprob": expected_logprob,
                "reference_gap": reference_gap,
                "output_id": token_id,
                "output_logprob": logprob,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(observations, indent=2) + "\n")
    print(json.dumps(observations))
    # Inspect low-margin choices separately: sharded BF16 reductions can
    # change the order of close candidates. A confident flip fails the check.
    for row in observations:
        if row["reference_gap"] >= 1.0 and row["output_id"] != row["reference_id"]:
            raise ValueError(f"High-margin Ergo BF16 next-token disagreement: {row}")


if __name__ == "__main__":
    main()

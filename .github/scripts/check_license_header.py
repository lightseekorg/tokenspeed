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

"""Require the full MIT text under a LightSeek-only copyright notice.

Files with another copyright holder keep their own license terms.
"""

import sys

MIT_TEXT = (
    "Permission is hereby granted, free of charge,",
    'THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,',
)
COMMENTS = ("#", "//", "/*", "*")


def header(path: str) -> str:
    lines = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.lstrip().startswith(COMMENTS) or not line.strip():
                lines.append(line)
            else:
                break
    return "".join(lines)


def main(paths: list[str]) -> int:
    failed = []
    for path in paths:
        text = header(path)
        notices = [line for line in text.splitlines() if "Copyright" in line]
        if (
            len(notices) == 1
            and "LightSeek Foundation" in notices[0]
            and not all(part in text for part in MIT_TEXT)
        ):
            failed.append(path)
    for path in failed:
        print(f"{path}: use the full MIT license header under the copyright notice")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

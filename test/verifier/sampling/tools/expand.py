"""Turn a small solver model into larger, exactly normalized zero-padded probes."""

import argparse
import json
from itertools import groupby
from pathlib import Path


def expand(data, width, layout, radius):
    k = data["k"]
    tile = data["tile"]
    ws = data["weights"]
    bits = data["bits"]
    if (
        not ws
        or tile <= 0
        or tile & (tile - 1)
        or len(ws) % tile
        or len(ws) != data["size"]
        or not 24 <= bits <= 40
        or min(ws) < 0
        or sum(ws) != 1 << bits
        or not 0 < k < 1 << 24
        or width < tile
        or width & (width - 1)
        or radius < 0
    ):
        raise ValueError("invalid row, physical tile or coin radius")
    expanded = [0] * (len(ws) // tile * width)
    for i, w in enumerate(ws):
        block, j = divmod(i, tile)
        column = {"left": j, "right": width - tile + j, "spread": j * (width // tile)}[
            layout
        ]
        expanded[block * width + column] = w << (40 - bits)
    runs = ",".join(
        f"{sum(1 for _ in group)}:{value}" for value, group in groupby(expanded)
    )
    coins = ",".join(map(str, range(max(1, k - radius), min(1 << 24, k + radius + 1))))
    return f"{layout}\tprob\t{len(expanded)}\t{runs}\t{coins}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result", type=Path)
    p.add_argument("--tile", type=int, required=True)
    p.add_argument("--radius", type=int, default=0)
    args = p.parse_args()
    result = json.loads(args.result.read_text())
    for layout in ("left", "spread", "right"):
        print(expand(result, args.tile, layout, args.radius))


if __name__ == "__main__":
    main()

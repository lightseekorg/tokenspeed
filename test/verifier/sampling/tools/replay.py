"""On-demand device replay. No model, accelerator allocation or network required.

A sampler is a callable taking FP32 (probabilities[B,V], coins[B]) and returning
integer IDs[B] on the same device. An external adapter is trusted local code.
"""

import argparse
import importlib
import json
import platform
from pathlib import Path

import torch


def cdf(probs, coins):
    """Example PyTorch sampler. The final row sum and prefix use the same scan."""
    cumulative = probs.cumsum(dim=1)
    targets = (coins * cumulative[:, -1]).unsqueeze(1)
    return torch.searchsorted(cumulative, targets, right=True).squeeze(1)


def adapter(name):
    if name == "torch":
        return cdf
    module, sep, entry = name.partition(":")
    if not sep or not module or not entry:
        raise ValueError("use torch or module:callable")
    return getattr(importlib.import_module(module), entry)


def parse(line):
    label, kind, length, runs, coins = line.split("\t")
    width = int(length)
    if not label or kind != "prob" or width <= 0:
        raise ValueError("expected a nonempty probability row")
    parts = [tuple(map(int, piece.split(":"))) for piece in runs.split(",")]
    ks = list(map(int, coins.split(",")))
    if (
        not all(n > 0 and 0 <= v <= 1 << 40 for n, v in parts)
        or sum(n for n, _ in parts) != width
        or sum(n * v for n, v in parts) != 1 << 40
        or not all(0 < k < 1 << 24 for k in ks)
    ):
        raise ValueError("bad geometry, probabilities or coin")
    values = [v / (1 << 40) for _, v in parts]
    compact = torch.tensor(values, dtype=torch.float32, device="cpu")
    if compact.double().tolist() != values:
        raise ValueError("probabilities must be exact in FP32")
    p = torch.cat([compact[i].expand(n) for i, (n, _) in enumerate(parts)])
    return p, torch.tensor(ks, dtype=torch.float32, device="cpu") / (1 << 24)


@torch.inference_mode()
def measure(line, sample, device, batch):
    p, u = parse(line)
    p = p.to(device)
    ids = []
    for coins in u.split(batch):
        output = sample(p.repeat(len(coins), 1), coins.to(device))
        if (
            not isinstance(output, torch.Tensor)
            or output.shape != (len(coins),)
            or output.device != p.device
            or output.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "sampler must return one integer ID per coin on the input device"
            )
        ids.extend(output.cpu().tolist())
    return line + "\t" + ",".join(map(str, ids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--device",
        required=True,
        help="cpu, cuda:0 (NVIDIA or AMD), or a registered torch device",
    )
    parser.add_argument(
        "--sampler", required=True, help="torch or importable module:callable"
    )
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("batch size must be positive")
    sample = adapter(args.sampler)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested GPU is unavailable")
    meta = {
        "torch": str(torch.__version__),
        "platform": platform.machine(),
        "device": str(device),
        "sampler": args.sampler,
        "batch": args.batch,
    }
    if device.type == "cuda":
        meta.update(
            card=torch.cuda.get_device_name(device),
            cuda=torch.version.cuda,
            hip=torch.version.hip,
        )
    rows = args.input.read_text().splitlines()
    if not rows:
        parser.error("empty input")
    with args.output.open("x") as output:
        for line in rows:
            print(measure(line, sample, device, args.batch), file=output)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()

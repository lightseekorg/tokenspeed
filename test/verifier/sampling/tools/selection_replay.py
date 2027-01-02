"""Replay sensitivity examples using PyTorch primitives or a custom sampler.

A custom select(profile, values, parameter) returns a Boolean tensor with
the same shape and device as values. For rejection, values contains [p, q],
parameter is the acceptance draw and the mask is [accept, reject].
"""

import argparse
import importlib
import json
import math
from pathlib import Path

import torch


def inputs(data, device):
    f = data["family"]
    k = data["k"]
    ws = data["values"]
    if f == "reject":
        return torch.tensor(ws, dtype=torch.float32, device=device) / 2**24, k / 2**24
    if f == "gumbel":
        r, d = data["params"]
        return torch.tensor([k, ws[0]], dtype=torch.float32, device=device) / 2**24, (
            r,
            d,
        )
    scale = 2**25 if f == "topP" else 2**24
    if sum(ws) != scale:
        raise ValueError("invalid total")
    p = torch.tensor(ws, dtype=torch.float32, device=device) / scale
    if p.double().cpu().tolist() != [x / scale for x in ws]:
        raise ValueError("unrepresentable probability")
    return p, k if f == "topK" else k / 2**24


def torch_select(profile, x, param):
    if profile == "reject":
        accepted = param * x[1] < x[0]
        return torch.stack((accepted, ~accepted))
    if profile == "topK":
        order = torch.argsort(x.bfloat16(), descending=True, stable=True)
        keep = torch.zeros_like(x, dtype=torch.bool)
        keep[order[:param]] = True
        return keep
    if profile == "topP":
        # Round each addition to binary32 to reproduce the sequential model.
        acc = x.new_zeros(())
        keep = []
        for w in x:
            keep.append((w > 0) & (acc < param))
            acc = acc + w
        return torch.stack(keep)
    if profile == "minP":
        return (x > 0) & (x >= x.max() * param)
    if profile == "gumbel":
        r, den = param
        scores = x.new_tensor([math.log(r), 0]) - torch.log(
            -torch.log(x.clamp_min(1 / den))
        )
        return torch.arange(2, device=x.device) == scores.argmax()
    raise ValueError(profile)


@torch.no_grad()
def inspect(data, device, select):
    x, param = inputs(data, device)
    out = select(data["family"], x, param)
    if (
        not isinstance(out, torch.Tensor)
        or out.device != x.device
        or out.dtype != torch.bool
        or out.shape != x.shape
    ):
        raise ValueError("expected a Boolean selection mask on the input device")
    mask = out.cpu().tolist()
    return dict(
        family=data["family"],
        observed=mask,
        reference=data["reference"],
        matches_reference=mask == data["reference"],
        matches_variant=mask == data["variant"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--device", required=True)
    p.add_argument("--adapter", required=True, help="torch or module:function")
    a = p.parse_args()
    select = torch_select
    if a.adapter != "torch":
        module, fn = a.adapter.split(":", 1)
        select = getattr(importlib.import_module(module), fn)
    for path in a.results:
        result = inspect(json.loads(path.read_text()), torch.device(a.device), select)
        print(json.dumps({**result, "device": a.device, "adapter": a.adapter}))


if __name__ == "__main__":
    main()

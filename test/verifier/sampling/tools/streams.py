"""Check top-token frequencies and repeated draws at fixed logits across positions."""

import argparse
import json
import random
import struct
import sys
import tempfile
from decimal import Decimal, localcontext
from pathlib import Path

from tools import audit
from tools.problems import M, fields, integer


def grid(value):
    """Use the FP32 parameter received by the backend, in grid units."""
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("filter parameter outside [0,1]")
    k = struct.unpack(">f", struct.pack(">f", value))[0] * M
    if int(k) != k:
        raise ValueError("filter parameter outside the 24-bit grid")
    return int(k)


def cases(plan):
    fields(
        plan,
        [
            "vocab",
            "active",
            "bits",
            "start",
            "stride",
            "samples",
            "batch",
            "seed",
            "position",
            "lag",
            "targets",
            "filters",
        ],
    )
    vocab = integer(plan["vocab"], 512, M)
    bits = integer(plan["bits"], 0, 24)
    n = integer(plan["active"], 1, min(vocab, 64 << bits))
    start = integer(plan["start"], 0, vocab - 1)
    stride = integer(plan["stride"], 1, vocab)
    if start + (n - 1) * stride >= vocab:
        raise ValueError("live token outside vocabulary")
    samples = integer(plan["samples"], 1, (1 << 30) - 3)
    if samples % integer(plan["batch"], 1, samples):
        raise ValueError("samples must be a multiple of batch")
    integer(plan["seed"], 0, 2**32 - 1)
    pos = integer(plan["position"], 1, (1 << 31) - 3)
    integer(plan["lag"], 2, (1 << 31) - 1 - pos)
    if not plan["targets"] or not plan["filters"]:
        raise ValueError("empty stream plan")
    for name, stream, order in plan["targets"]:
        if order not in ("sequential", "joint"):
            raise ValueError("declare the Top-K / Top-P order")
        if name not in ("flashinfer", "triton", "sonic", "deepinfer"):
            raise ValueError("unsupported stream backend")
        # Every backend ignores the selector: FlashInfer draws from its batch stream, DeepInfer from per-request ones.
        if stream != "batch":
            raise ValueError("unsupported stream selector")
        for k, p, m in plan["filters"]:
            if integer(k, -1, 127) == 0 or not grid(p):
                raise ValueError("invalid Top-K or Top-P")
            if grid(m) and name in ("triton", "flashinfer"):
                raise ValueError("selected backend does not implement Min-P")
            if name == "sonic" and n > 128 and k == -1 and (p < 1 or m > 0):
                raise ValueError("filtered Sonic uses a capped candidate set")
            yield {
                "backend": name,
                "stream": stream,
                "order": order,
                "top_k": k,
                "top_p": p,
                "min_p": m,
            }


def retained(n, bits, k, p, m):
    """Propose the cutoff by binary search. Lean checks its two neighbours."""
    with localcontext() as ctx:
        ctx.prec = 80
        step = Decimal(-1) / (1 << bits)
        end = n if k == -1 else min(k, n)
        limit = Decimal(p) / M * (1 - (step * end).exp())
        low, high = 0, end
        while low + 1 < high:
            j = (low + high) // 2
            weight = (step * j).exp()
            if 1 - weight < limit and weight * M >= m:
                low = j
            else:
                high = j
        return low + 1


def counts(plan, case, tokens, comparisons, *, joint=False):
    n, bits = plan["active"], plan["bits"]
    k, p, m = case["top_k"], grid(case["top_p"]), grid(case["min_p"])
    cap = n if k == -1 else min(k, n)
    keep = min(cap, retained(n, bits, -1 if joint else k, p, m))
    start, step = plan["start"], plan["stride"]
    if not isinstance(tokens, list) or len(tokens) != plan["samples"]:
        raise ValueError("incomplete position observations")
    first = near = far = outside = 0
    for row in tokens:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("expected three positions per seed")
        for token in row:
            if type(token) is not int:
                raise ValueError("expected integer token")
            rank, rem = divmod(token - start, step)
            outside += int(rem != 0 or not 0 <= rank < keep)
        x, y, z = row
        first += x == start
        near += x == y
        far += x == z
    return {
        "active": n,
        "bits": bits,
        "topK": cap,
        "topP": p,
        "minP": m,
        "joint": joint,
        "kept": keep,
        "samples": len(tokens),
        "first": first,
        "adjacent": near,
        "separated": far,
        "outside": outside,
        "comparisons": comparisons,
    }


def execute(plan, folder):
    jobs = list(cases(plan))
    from tools.stream_target import measure

    folder.mkdir(parents=True)
    audit.save(folder / "plan.json", plan)
    rng = random.Random(plan["seed"])
    seeds = rng.sample(range(1, (1 << 30) - 2), plan["samples"])
    with (folder / "tokens.jsonl").open("x") as f:
        for case, tokens, identity in measure(plan, seeds, jobs):
            print(
                audit.encode({"case": case, "tokens": tokens, "device": identity}),
                file=f,
                flush=True,
            )
    audit.save(folder / "receipt.json", audit.inventory(folder))


def finish(folder, dest):
    plan = audit.load(folder / "plan.json")
    for file in ("plan.json", "tokens.jsonl"):
        if audit.digest(folder / file) != audit.load(folder / "receipt.json")[file]:
            raise ValueError(f"changed stream evidence in {file}")
    jobs = list(cases(plan))
    # Compare both published conventions on exactly the same tokens.
    compare = [0 < c["top_k"] < plan["active"] and grid(c["top_p"]) < M for c in jobs]
    comparisons = 3 * (len(jobs) + sum(compare))
    raw = dest / "counts.jsonl"
    rows = []
    with (folder / "tokens.jsonl").open() as f, raw.open("x") as out:
        for case, line, alternate in zip(jobs, f, compare, strict=True):
            item = json.loads(line)
            if audit.encode(item["case"]) != audit.encode(case):
                raise ValueError("stream case does not match plan")
            primary = case["order"] == "joint"
            for alt in range(2 if alternate else 1):
                row = counts(
                    plan, case, item["tokens"], comparisons, joint=primary != bool(alt)
                )
                rows.append((case, row, item["device"], alt))
                print(audit.encode(row), file=out)
    output = audit.lean("streams", raw, dest / "evidence")
    report = []
    for index, ((case, row, device, alt), line) in enumerate(
        zip(rows, output.stdout.splitlines(), strict=True)
    ):
        result = json.loads(line)
        flags = [
            key for key in ("first", "adjacent", "separated") if result[key + "Flag"]
        ]
        if row["outside"]:
            flags.append("support")
        observation = {
            "counts": row,
            "result": result,
            "alerts": flags,
            "theorem": f"counts_{index}",
        }
        if alt:
            report[-1]["alternative"] = observation
            report[-1]["order_sensitive"] = row["kept"] != report[-1]["counts"]["kept"]
        else:
            report.append({**case, **observation, "device": device})
    audit.save(dest / "report.json", report)
    return 2 if any(x["alerts"] for x in report) else 0


def verify(folder):
    if audit.inventory(folder) != audit.load(folder / "sha256.json"):
        raise ValueError("stream archive inventory mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        finish(folder, dest)
        for key, value in audit.inventory(dest).items():
            if audit.digest(folder / key) != value:
                raise ValueError(f"stream replay mismatch in {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for cmd in ("execute", "finish", "verify"):
        p = commands.add_parser(cmd)
        if cmd == "execute":
            p.add_argument("plan", type=Path)
        p.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder.resolve()
    if args.command == "execute":
        execute(audit.load(args.plan), folder)
    elif args.command == "finish":
        code = finish(folder, folder)
        audit.save(folder / "sha256.json", audit.inventory(folder))
        print(folder / "report.json")
        return code
    else:
        verify(folder)
        print("Stream replay matched.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

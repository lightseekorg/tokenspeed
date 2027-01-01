"""Learn high-discrepancy events on one capture and confirm on fresh draws."""

import argparse
import itertools
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

from tools import audit, streams
from tools.problems import D, fields, integer


def read_rows(path):
    seen = set()
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            fields(
                row,
                ["name", "seed", "identity", "ids", "units", "kind", "vocab", "tokens"],
            )
            name = row["name"]
            if not isinstance(name, str) or not name or name in seen:
                raise ValueError("case names must be unique nonempty strings")
            seen.add(name)
            if not isinstance(row["identity"], dict) or not row["identity"]:
                raise ValueError("missing sampler identity")
            integer(row["seed"], 0, 2**64 - 1)
            v = integer(row["vocab"], 1, 2**31 - 1)
            ids, weights = row["ids"], row["units"]
            if (
                not isinstance(ids, list)
                or not ids
                or not isinstance(weights, list)
                or len(ids) != len(weights)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError("expected distinct live IDs and one weight per ID")
            for i in ids:
                integer(i, 0, v - 1)
            if row["kind"] == "probs":
                for x in weights:
                    integer(x, 1, D)
                if sum(weights) != D:
                    raise ValueError("probability numerators must sum to 2^40")
            elif row["kind"] == "logits":
                for x in weights:
                    integer(x, 0, 64 << 149)
                if min(weights) != 0:
                    raise ValueError("logits must be centered")
            else:
                raise ValueError("expected probs or logits")
            if any(x % (1 << max(0, x.bit_length() - 24)) for x in weights):
                raise ValueError("input is not exactly representable in FP32")
            tokens = row["tokens"]
            if not isinstance(tokens, list) or not tokens or len(tokens) % 2:
                raise ValueError("expected a positive even sample count")
            if not isinstance(tokens[0], list) or not tokens[0]:
                raise ValueError("empty draw")
            for t in tokens:
                if (
                    not isinstance(t, list)
                    or len(t) != len(tokens[0])
                    or any(type(x) is not int for x in t)
                ):
                    raise ValueError("expected a rectangular integer draw table")
            yield row
    if not seen:
        raise ValueError("empty capture")


def support(row):
    live = set(row["ids"])
    first = None
    count = 0
    for i, draw in enumerate(row["tokens"]):
        for j, token in enumerate(draw):
            if token not in live:
                count += 1
                if first is None:
                    first = [i, j, token]
    return {"count": count, "first": first}


def contract(row):
    return {
        **{k: v for k, v in row.items() if k not in ("tokens", "seed")},
        "positions": len(row["tokens"][0]),
    }


def histograms(row):
    """Emit single-coordinate and sparse joint tables without target-specific tests."""
    columns = list(zip(*row["tokens"], strict=True))
    margins = list(map(Counter, columns))
    for i, freq in enumerate(margins):
        yield (
            [i],
            row["ids"],
            {
                "kind": row["kind"],
                "units": row["units"],
                "counts": [freq[x] for x in row["ids"]],
            },
        )
    for i, j in itertools.combinations(range(len(columns)), 2):
        counts = Counter(zip(columns[i], columns[j], strict=True))
        keys = sorted(counts)
        products = [margins[i][x] * margins[j][y] for x, y in keys]
        # The last bucket holds unobserved cells. It can never have positive excess.
        products.append(len(columns[i]) ** 2 - sum(products))
        yield (
            [i, j],
            keys,
            {
                "kind": "pairs",
                "units": products,
                "counts": [counts[k] for k in keys] + [0],
            },
        )


def discover(src, dest):
    selection = {}
    tables = dest / "histograms.jsonl"
    mapping = []
    with tables.open("x") as f:
        for row in read_rows(src):
            group = {
                "contract": contract(row),
                "seed": row["seed"],
                "support": support(row),
                "events": [],
            }
            selection[row["name"]] = group
            if group["support"]["count"]:
                continue
            for axes, keys, table in histograms(row):
                mapping.append((group, axes, keys))
                print(audit.encode(table), file=f)
    if mapping:
        output = audit.lean("events", tables)
        for (group, axes, keys), line in zip(
            mapping, output.stdout.splitlines(), strict=True
        ):
            event = json.loads(line)
            cells = [keys[i] for i in event["indices"]]
            group["events"].append(
                {
                    "axes": axes,
                    "cells": cells,
                    "low": event["low"],
                    "high": event["high"],
                }
            )
    audit.save(dest / "selection.json", selection)


def learn(source, folder):
    folder.mkdir(parents=True)
    shutil.copyfile(source, folder / "discovery.jsonl")
    discover(folder / "discovery.jsonl", folder)
    audit.save(folder / "lock.json", audit.inventory(folder))


def trial(event, columns, comparisons):
    axes = event["axes"]
    xs = columns[axes[0]]
    paired = len(axes) == 2
    swapped = 0
    if paired:
        ys = columns[axes[1]]
        chosen = {tuple(t) for t in event["cells"]}
        hits = sum(pair in chosen for pair in zip(xs, ys, strict=True))
        swapped = sum((x, ys[j ^ 1]) in chosen for j, x in enumerate(xs))
    else:
        chosen = set(event["cells"])
        hits = sum(x in chosen for x in xs)
    return {
        "samples": len(xs),
        "hits": hits,
        "swapped": swapped,
        "paired": paired,
        "low": 0 if paired else event["low"],
        "high": 0 if paired else event["high"],
        "comparisons": comparisons,
    }


def confirm(folder, source, dest):
    lock = audit.load(folder / "lock.json")
    for key in ("selection.json", "discovery.jsonl", "histograms.jsonl"):
        if audit.digest(folder / key) != lock[key]:
            raise ValueError(f"modified discovery artifact {key}")
    frozen = audit.load(folder / "selection.json")
    used = {g["seed"] for g in frozen.values()}
    comparisons = sum(len(g["events"]) for g in frozen.values())
    cases = {}
    checks = []
    for row in read_rows(source):
        name = row["name"]
        if row["seed"] in used:
            raise ValueError("confirmation reused a discovery seed")
        if name not in frozen or audit.encode(contract(row)) != audit.encode(
            frozen[name]["contract"]
        ):
            raise ValueError(f"case or sampler changed in {name}")
        group = frozen[name]
        info = {
            "discovery": group["support"],
            "confirmation": support(row),
            "checks": [],
        }
        cases[name] = info
        if info["discovery"]["count"] or info["confirmation"]["count"]:
            continue
        columns = list(zip(*row["tokens"], strict=True))
        for event in group["events"]:
            t = trial(event, columns, comparisons)
            info["checks"].append(
                {
                    "axes": event["axes"],
                    "size": len(event["cells"]),
                    "theorem": f"event_{len(checks)}",
                    "trial": t,
                }
            )
            checks.append(info["checks"][-1])
    if cases.keys() != frozen.keys():
        raise ValueError("incomplete confirmation suite")
    if checks:
        trials = dest / "trials.jsonl"
        with trials.open("x") as f:
            for check in checks:
                print(audit.encode(check["trial"]), file=f)
        result = audit.lean("confirm", trials, dest / "evidence")
        for check, line in zip(checks, result.stdout.splitlines(), strict=True):
            check["alert"] = json.loads(line)
    violations = sum(
        c[stage]["count"]
        for c in cases.values()
        for stage in ("discovery", "confirmation")
    )
    alerts = sum(c["alert"] for c in checks)
    report = {
        "cases": cases,
        "comparisons": comparisons,
        "tested": len(checks),
        "support_violations": violations,
        "alerts": alerts,
    }
    audit.save(dest / "report.json", report)
    (dest / "report.md").write_text(summary(report), encoding="utf8")
    return 2 if violations or alerts else 0


def summary(report):
    lines = [
        "# Held-out event checks",
        "",
        (
            f"{report['tested']} checks, {report['alerts']} statistical alerts, "
            f"{report['support_violations']} out-of-support tokens."
        ),
        "",
        (
            "Each row uses the event frozen in selection.json. The reference is a probability "
            "interval for one position or a swapped-pair frequency for two. Statistical "
            "interpretation assumes independent trials and fresh confirmation data."
        ),
        "",
        "| Case | Axes | Cells | Hits | Target or swapped | Alert |",
        "|---|---|---:|---:|---:|---|",
    ]
    for name, group in report["cases"].items():
        label = name.replace("|", "&#124;").replace("\n", " ").replace("<", "&lt;")
        for phase in ("discovery", "confirmation"):
            bad = group[phase]
            if bad["count"]:
                lines.append(
                    f"| {label} | {phase} | | {bad['count']} | outside support | yes |"
                )
        for item in group["checks"]:
            t = item["trial"]
            ref = (
                f"{t['swapped']}/{t['samples']}"
                if t["paired"]
                else f"[{t['low'] / 10**9:.9f}, {t['high'] / 10**9:.9f}]"
            )
            lines.append(
                f"| {label} | {item['axes']} | {item['size']} | {t['hits']}/{t['samples']} | "
                f"{ref} | {'yes' if item['alert'] else ''} |"
            )
    return "\n".join(lines) + "\n"


def check(folder, source):
    if audit.inventory(folder) != {
        **audit.load(folder / "lock.json"),
        "lock.json": audit.digest(folder / "lock.json"),
    }:
        raise ValueError("expected an unchanged discovery directory")
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        dest = Path(tmp)
        shutil.copyfile(source, dest / "confirmation.jsonl")
        code = confirm(folder, dest / "confirmation.jsonl", dest)
        for item in dest.iterdir():
            item.rename(folder / item.name)
    audit.save(folder / "sha256.json", audit.inventory(folder))
    return code


def verify(folder):
    if not (folder / "sha256.json").is_file() or audit.load(
        folder / "sha256.json"
    ) != audit.inventory(folder):
        raise ValueError("missing or modified event evidence")
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        discover(folder / "discovery.jsonl", dest)
        confirm(folder, folder / "confirmation.jsonl", dest)
        for name, value in audit.inventory(dest).items():
            if value != audit.digest(folder / name):
                raise ValueError(f"replay mismatch in {name}")


def export_streams(folder, path):
    """Translate a verified fixed-logit stream capture to conditional event laws."""
    streams.verify(folder)
    plan = audit.load(folder / "plan.json")
    report = audit.load(folder / "report.json")
    with (folder / "tokens.jsonl").open() as f, path.open("x") as out:
        for i, (r, line) in enumerate(zip(report, f, strict=True)):
            entry = json.loads(line)
            kept = r["counts"]["kept"]
            print(
                audit.encode(
                    {
                        "name": f"stream-{i}",
                        "identity": {
                            "device": entry["device"],
                            "case": entry["case"],
                            "lag": plan["lag"],
                            "position": plan["position"],
                            "batch": plan["batch"],
                        },
                        "vocab": plan["vocab"],
                        "seed": plan["seed"],
                        "kind": "logits",
                        "ids": [
                            plan["start"] + j * plan["stride"] for j in range(kept)
                        ],
                        "units": [j << (149 - plan["bits"]) for j in range(kept)],
                        "tokens": entry["tokens"],
                    }
                ),
                file=out,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for cmd in ("learn", "check", "verify", "export-streams"):
        parser = sub.add_parser(cmd)
        if cmd == "learn":
            parser.add_argument("source", type=Path)
        parser.add_argument("folder", type=Path)
        if cmd in ("check", "export-streams"):
            parser.add_argument("file", type=Path)
    args = p.parse_args()
    folder = args.folder.resolve()
    if args.command == "learn":
        learn(args.source, folder)
        print(f"Frozen selection SHA256 {audit.digest(folder / 'selection.json')}")
        print(f"Discovery lock SHA256 {audit.digest(folder / 'lock.json')}")
    elif args.command == "check":
        result = check(folder, args.file)
        print(folder / "report.json")
        return result
    elif args.command == "export-streams":
        export_streams(folder, args.file)
    else:
        verify(folder)
        print("Event discovery and confirmation replay matched.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

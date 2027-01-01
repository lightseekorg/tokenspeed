"""Run complete sampling audits or split a run at the device boundary."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from tools.adapters import Device
from tools.problems import from_solver, integer, measure_input, problem, validate
from tools.search import explore

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / ".lake/build/bin/samplecheck"


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        f.write(
            json.dumps(
                data, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
            )
            + "\n"
        )


def load(path):
    def reject_duplicates(pairs):
        item = dict(pairs)
        if len(pairs) != len(item):
            raise ValueError(f"duplicate field in {path}")
        return item

    return json.loads(path.read_text(), object_pairs_hook=reject_duplicates)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker_id():
    files = ["adapters.py", "problems.py", "search.py", "targets.py", "audit.py"]
    return hashlib.sha256(
        "".join(digest(ROOT / "tools" / f) for f in files).encode()
    ).hexdigest()


def build():
    subprocess.run(["lake", "--wfail", "build", "samplecheck"], cwd=ROOT, check=True)


def lean(*args, allowed=(0,)):
    result = subprocess.run(
        [CLI, *map(str, args)], cwd=ROOT, text=True, capture_output=True, check=False
    )
    if result.returncode not in allowed:
        raise RuntimeError(f"samplecheck {args[0]} failed: {result.stderr[-800:]}")
    return result


def query(config, path, options):
    """Only a synthesized input is forwarded. No predicted ID guides mutation."""
    a, d = config["algorithm"], config["domain"]
    kind = a["name"]
    if options["blind"]:
        return {"status": "BLIND"}, []
    n = max(d["sizes"])
    if kind == "cdf" and "schedule" in a:
        plan = {
            **a["schedule"],
            "input": d["input"],
            "bits": d["bits"],
        }
        if config.get("budget") is not None:
            plan["budget"] = config["budget"]["grid"]
        desc = path.with_suffix(".json")
        save(desc, plan)
        args = ["synthesize", desc, path, options["timeout_ms"], options["seed"]]
    elif kind == "topk" and a["k"] < min(n, 16):
        args = ["topk", min(n, max(4, a["k"] + 1)), a["k"], path]
    elif kind == "topp" and n > 1 and "p" not in a:
        args = ["topp", min(n, 4), path]
    elif kind == "minp" and a["m"] > 0 and n > 1:
        args = ["minp", min(n, 3), a["m"], path]
    elif kind == "gumbel" and "floor_den" in a:
        args = ["gumbel", d["weights"][0], a["floor_den"], path]
    elif kind == "reject" and n >= 2:
        args = ["reject", path]
    else:
        return {"status": "BLACK_BOX"}, []
    if kind != "cdf":
        args.extend([options["timeout_ms"], options["seed"]])
    lean(*args, allowed=(0, 3))
    solution = load(path / "result.json")
    status = solution["status"]
    details = {"status": status, "model": path.name}
    if status in ("UNSAT", "UNKNOWN"):
        return {**details, "reason": solution.get("reason", "")}, []
    if status not in ("CERTIFIED", "CERTIFIED_SENSITIVITY"):
        raise ValueError("uncertified model")
    seeds = list({encode(q): q for q in from_solver(config, solution)}.values())
    return {**details, "admitted": len(seeds)}, seeds


def prepare(configs, folder, options):
    if not isinstance(configs, list):
        configs = [configs]
    if not configs:
        raise ValueError("empty suite")
    for config in configs:
        validate(config)
    integer(options["seed"], 0, 2**32 - len(configs))
    for key in ("steps", "shrink"):
        integer(options[key], 0, 2**31 - 1)
    integer(options["timeout_ms"], 1, 2**32 - 1)
    folder.mkdir(parents=True)
    jobs = []
    for number, config in enumerate(configs):
        selected = {**options, "seed": options["seed"] + number}
        solver, seeds = query(config, folder / f"model-{number}", selected)
        jobs.append(
            {"config": config, "options": selected, "solver": solver, "seeds": seeds}
        )
    save(folder / "plan.json", {"worker": worker_id(), "jobs": jobs})


def plan(folder, *, executing=False):
    p = load(folder / "plan.json")
    if executing and p["worker"] != worker_id():
        raise ValueError("different worker code, use the same verifier revision")
    if not p["jobs"]:
        raise ValueError("missing jobs")
    for job in p["jobs"]:
        validate(job["config"])
    return p["jobs"]


def execute(folder):
    jobs = plan(folder, executing=True)
    devices = []
    dest = folder / "trace.jsonl"
    with dest.open("x", encoding="utf8") as out:
        for j, job in enumerate(jobs):
            config = job["config"]
            device = Device(config)
            devices.append(device.identity)

            def measure(
                q, i, phase, parent, device=device, seed=job["options"]["seed"]
            ):
                return device.measure(q, (seed << 31) + i)

            records = explore(config, job["seeds"], job["options"], measure)
            for row in records:
                print(encode({"job": j, **row}), file=out)
            out.flush()
            print(
                f"{j} {config['algorithm']['name']} {len(records)} measurements on {device.device}",
                flush=True,
            )
    save(
        folder / "receipt.json",
        {
            "plan": digest(folder / "plan.json"),
            "worker": worker_id(),
            "trace": digest(dest),
            "devices": devices,
        },
    )


def reassemble(folder):
    jobs = plan(folder)
    receipt = load(folder / "receipt.json")
    trace = folder / "trace.jsonl"
    if (
        receipt["plan"] != digest(folder / "plan.json")
        or receipt["worker"] != load(folder / "plan.json")["worker"]
        or receipt["trace"] != digest(trace)
        or len(receipt["devices"]) != len(jobs)
    ):
        raise ValueError("plan or trace integrity error")
    with trace.open(encoding="utf8") as file:
        for j, job in enumerate(jobs):
            config = job["config"]
            identity = receipt["devices"][j]
            requested = config["kernel"]["device"]
            resolved = identity["device"]
            if (
                identity["adapter"] != config["kernel"]["adapter"]
                or identity.get("requested", resolved) != requested
                or not (
                    resolved == requested
                    or (
                        requested in ("cuda", "npu")
                        and resolved.startswith(requested + ":")
                        and resolved.split(":")[1].isdigit()
                    )
                )
            ):
                raise ValueError("wrong device or adapter")
            raw = []

            def consume(q, i, phase, parent, raw=raw):
                line = file.readline()
                if not line:
                    raise ValueError("incomplete trace")
                item = json.loads(line)
                raw.append(item)
                return item["answer"]

            records = explore(config, job["seeds"], job["options"], consume)
            for row, stored in zip(records, raw, strict=True):
                if encode({"job": j, **row}) != encode(stored):
                    raise ValueError("changed question or feedback history")
            yield job, identity, records
        if file.readline():
            raise ValueError("unexpected extra measurement")


def archived(src, obs, folder, grid, label):
    """Import a pair of TSVs with explicit questions and observed IDs."""
    if grid is not None:
        integer(grid, 0, 1 << 24)
    folder.mkdir(parents=True)
    for name, f in (("input.tsv", src), ("observed.tsv", obs)):
        shutil.copyfile(f, folder / name)
    save(folder / "import.json", {"grid": grid, "label": label})


def load_archive(folder):
    meta = load(folder / "import.json")
    src = folder / "input.tsv"
    obs = folder / "observed.tsv"
    source = src.read_text().splitlines()
    if not source:
        raise ValueError("empty archive")
    kinds = {row.split("\t")[1] for row in source if len(row.split("\t")) == 5}
    if kinds not in ({"prob"}, {"logit"}):
        raise ValueError("expected uniformly prob or logit TSV rows")
    kind = "cdf" if kinds == {"prob"} else "logit_cdf"
    grid = meta["grid"]
    if grid is not None:
        integer(grid, 0, 1 << 24)
    if kind == "cdf":
        lean("check", src, obs, *([] if grid is None else [grid]), allowed=(0, 2))
    records = []
    for question, row in zip(source, obs.read_text().splitlines(), strict=True):
        if row.rsplit("\t", 1)[0] != question:
            raise ValueError("altered archive question")
        label, _, n, runs, coins, ids = row.split("\t")
        weights = [list(map(int, r.split(":"))) for r in runs.split(",")]
        if int(n) < 1 or sum(length for length, _ in weights) != int(n):
            raise ValueError("wrong width in archive")
        if kind == "logit_cdf":
            drops = [integer(w, 0, 64) for _, w in weights]
            peak = min(drops)
            weights = [[length, 1 + ((w - peak) << 149)] for length, w in weights]
        for k, token in zip(coins.split(","), ids.split(","), strict=True):
            records.append(
                {
                    "phase": "archive",
                    "label": label,
                    "parent": None,
                    "problem": problem(kind, weights, coins=[int(k)]),
                    "answer": {"ids": [int(token)], "mass": [], "route": meta["label"]},
                }
            )
    yield (
        {
            "config": {
                "algorithm": {"name": kind},
                "budget": None if grid is None else {"grid": grid},
            },
            "solver": {"status": "ARCHIVE"},
        },
        {"device": "archived", "adapter": meta["label"]},
        records,
    )


def readings(jobs):
    for job, _, rows in jobs:
        for item in rows:
            out = item["answer"]
            yield measure_input(job["config"], item["problem"], out["ids"], out["mass"])


def apply_contracts(jobs, config):
    """Only change scoring. Generation, observations and adapters stay frozen."""
    configs = config if isinstance(config, list) else [config]
    for (job, _, _), c in zip(jobs, configs, strict=True):
        validate(c)

        def inputs(x):
            algorithm = {
                k: v for k, v in x["algorithm"].items() if k not in ("ties", "multiply")
            }
            return algorithm, x["domain"], x["kernel"]

        if inputs(c) != inputs(job["config"]):
            raise ValueError("a scoring override cannot change the inputs or adapter")
        job["config"] = c


def finalize(folder, dest):
    from tools.report import markdown, summarize

    if (dest / "report.json").exists():
        raise FileExistsError("choose a fresh evidence folder")
    dest.mkdir(exist_ok=True)
    jobs = list(
        load_archive(folder)
        if (folder / "import.json").exists()
        else reassemble(folder)
    )
    if (folder / "contract.json").exists():
        apply_contracts(jobs, load(folder / "contract.json"))
    observations = dest / "measurements.jsonl"
    comparisons = {}
    reference = {
        "topp_all": "topp",
        "logit_topp_all": "logit_topp",
        "minp_fp32": "minp",
    }
    with observations.open("x") as f:
        for i, r in enumerate(readings(jobs)):
            print(encode(r), file=f)
            q = r["problem"]
            if q["kind"] in reference:
                comparisons[i] = {**r, "problem": {**q, "kind": reference[q["kind"]]}}
    result = lean("grade", observations, allowed=(0, 2, 3))
    verdicts = [json.loads(v) for v in result.stdout.splitlines()]
    if len(verdicts) != sum(len(j[2]) for j in jobs):
        raise ValueError("incomplete Lean output")
    (dest / "grades.jsonl").write_text(result.stdout)
    ideal = {}
    if comparisons:
        second = dest / "ideal.jsonl"
        with second.open("x") as f:
            for r in comparisons.values():
                print(encode(r), file=f)
        graded = lean("grade", second, allowed=(0, 2, 3))
        ideal = dict(
            zip(comparisons, map(json.loads, graded.stdout.splitlines()), strict=True)
        )
        save(dest / "ideal-grades.json", ideal)
    report, proofs = summarize(jobs, verdicts, ideal)
    report["rescored"] = (folder / "contract.json").exists()
    for name, r in proofs:
        path = dest / f"{name}.json"
        save(path, r)
        lean("attest", path, dest / name)
    save(dest / "report.json", report)
    (dest / "report.md").write_text(markdown(report), encoding="utf8")
    return report["exit"]


def inventory(folder):
    return {
        str(f.relative_to(folder)): digest(f)
        for f in sorted(folder.rglob("*"))
        if f.is_file() and f != folder / "sha256.json"
    }


def finish(folder):
    result = finalize(folder, folder)
    save(folder / "sha256.json", inventory(folder))
    print(folder / "report.md")
    return result


def verify(folder):
    if load(folder / "sha256.json") != inventory(folder):
        raise ValueError("archived file missing, modified or unexpected")
    # Rebuild certificates from plain observations; never run an adapter
    # or execute arbitrary source code contained in the evidence folder.
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        finalize(folder, dest)
        for key, value in inventory(dest).items():
            if digest(folder / key) != value:
                raise ValueError(f"recheck mismatch in {key}")
        if not (folder / "import.json").exists():
            for i, job in enumerate(plan(folder)):
                solver = job["solver"]
                model = folder / f"model-{i}"
                if solver["status"] in ("BLACK_BOX", "BLIND"):
                    if job["seeds"]:
                        raise ValueError("unexpected directed seed")
                    continue
                if solver["model"] != model.name:
                    raise ValueError("wrong model index")
                solution = load(model / "result.json")
                if solution["status"] != solver["status"]:
                    raise ValueError("wrong solver status")
                if not solver["status"].startswith("CERTIFIED"):
                    if job["seeds"]:
                        raise ValueError("seed for an unresolved model")
                    continue
                regenerated = dest / model.name
                lean("reprove", model, regenerated)
                for name in ("result.json", "Witness.lean"):
                    if digest(model / name) != digest(regenerated / name):
                        raise ValueError(
                            f"model recheck mismatch in {model.name}/{name}"
                        )
                seeds = list(
                    {
                        encode(q): q for q in from_solver(job["config"], solution)
                    }.values()
                )
                if seeds != job["seeds"]:
                    raise ValueError("mismatched solver seed")
    print("Replay matched. See report.md for findings.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for cmd in ("run", "prepare"):
        p = subs.add_parser(cmd)
        p.add_argument("config", type=Path)
        p.add_argument("folder", type=Path)
        p.add_argument("--seed", type=int, default=17)
        p.add_argument("--steps", type=int, default=32)
        p.add_argument("--shrink", type=int, default=32)
        p.add_argument("--timeout-ms", type=int, default=20000)
        p.add_argument(
            "--blind",
            action="store_true",
            help="omit solver guidance for every algorithm",
        )
    p = subs.add_parser("recorded")
    p.add_argument("source", type=Path)
    p.add_argument("observed", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--grid", type=int, help="optional acceptance limit in coin steps")
    p.add_argument("--label", required=True)
    subs.add_parser("finish").add_argument("folder", type=Path)
    subs.choices["finish"].add_argument(
        "--contract", type=Path, help="optional scoring override on frozen questions"
    )
    for cmd in ("execute", "verify"):
        subs.add_parser(cmd).add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder.resolve()
    cmd = args.command
    if cmd != "execute":
        build()
    if cmd in ("run", "prepare"):
        keys = ("seed", "steps", "shrink", "timeout_ms", "blind")
        prepare(load(args.config), folder, {k: vars(args)[k] for k in keys})
    if cmd in ("run", "execute"):
        execute(folder)
    if cmd == "recorded":
        archived(
            args.source.resolve(),
            args.observed.resolve(),
            folder,
            args.grid,
            args.label,
        )
    if cmd == "finish" and args.contract:
        if (folder / "report.json").exists():
            raise FileExistsError("already graded")
        config = load(args.contract)
        apply_contracts([(job, None, None) for job in plan(folder)], config)
        save(folder / "contract.json", config)
    if cmd in ("run", "finish", "recorded"):
        return finish(folder)
    if cmd == "verify":
        verify(folder)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"audit error: {error}", file=sys.stderr)
        sys.exit(1)

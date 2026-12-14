"""In-kernel timeline of the kimi_k31 experts launch (stages up and down) from the mailbox trace
stamps, cold caches, plus the compiled kernels' resources. Times are relative to the first CTA's
first stamp of the launch; per stage: medians over the CTAs that worked.
Usage: python3 k31_experts_trace.py PKGS [tokens,...] [programs_per_cu] [down_tiles] [fit_grid 0/1]"""
import sys, statistics, torch
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, "/d04/bench")
from k31_common import *  # noqa: E402,F401,F403
from k31_common import _bump  # noqa: E402
TOKS = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "8").split(",")]
PPC = int(sys.argv[3]) if len(sys.argv) > 3 else 3
DT = int(sys.argv[4]) if len(sys.argv) > 4 else 2
FIT = (sys.argv[5] if len(sys.argv) > 5 else "1") == "1"
DBN = int(sys.argv[6]) if len(sys.argv) > 6 else 256
DNB = int(sys.argv[7]) if len(sys.argv) > 7 else 3
import os
PUB = os.environ.get("TS_MK_PUBLISH", "2")


def med(v):
    return statistics.median(v) if v else float("nan")


def resources(kern, name):
    try:
        for dev, entry in kern.device_caches.items():
            for sig, ck in entry[0].items():
                md = ck.metadata
                d = md._asdict() if hasattr(md, "_asdict") else vars(md)
                keep = {k: v for k, v in d.items() if any(w in k.lower() for w in ("shared", "lds", "gpr", "spill", "stack", "warps", "scratch"))}
                print(f"   compiled {name}: {keep}", flush=True)
    except Exception as e:
        print(f"   compiled {name}: unavailable ({type(e).__name__}: {str(e)[:120]})", flush=True)


for t in TOKS:
    req = BenchmarkRequest("moe", "apply", dict(P, tokens=t), None, None, True, 4300 + t)
    prep = prepare_moe_apply(req, current_platform())
    cap.clear(); prep.invocation.invoke(); torch.cuda.synchronize()
    (x, w, ws, b, ids), gk = cap["gu"][0][:5], cap["gu"][1]
    (inter, w2, s2, b2, ids2), dk = cap["dn"][0][:5], cap["dn"][1]
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    grid_max = cus * PPC

    def run(trace_buf):
        _bump[(1,)](step)
        return L.launch_gluon_kimi_k31_experts_gfx1250(
            x, w, ws, b, ids, **gk, w2=w2, w2_mx_scale=s2, b2=b2,
            x2_global_scale=dk.get("x_global_scale"), out_dtype=dk["out_dtype"], step=step,
            programs_per_cu=PPC, down_tiles=DT, trace_buf=trace_buf, fit_grid=FIT, publish=7,
            down_block_n=DBN, down_buffers=DNB)

    ref = orig_dn(orig_gu(x, w, ws, b, ids, **gk), w2, s2, b2, ids, **dk).clone()
    buf = torch.zeros((grid_max, 128, 8), dtype=torch.int64, device="cuda")
    for _ in range(3):
        got = run(buf)
    torch.cuda.synchronize()
    same = torch.equal(got, ref)
    acc = {}
    spans = []
    for rep in range(7):
        buf.zero_(); scratch.fill_(1); torch.cuda.synchronize()
        run(buf); torch.cuda.synchronize()
        st = buf.cpu()
        ev = st.max(dim=2).values          # [grid, events]: the CTA's last wave
        lo = st.clone(); lo[lo == 0] = 1 << 62
        first = int(lo.min())
        last = int(st.max())
        spans.append((last - first) * 0.01)

        def col(e):
            v = ev[:, e]; return v[v > 0]

        def add(name, vals):
            acc.setdefault(name, []).extend(vals)

        up = ev[ev[:, 3] > 0]
        add("up: CTAs", [len(up)])
        add("up start", ((up[:, 0] - first).float() * 0.01).tolist())
        add("up issue loads", ((up[:, 1] - up[:, 0]).float() * 0.01).tolist())
        add("up K loop + math", ((up[:, 2] - up[:, 1]).float() * 0.01).tolist())
        add("up stores issued", ((up[:, 8] - up[:, 2]).float() * 0.01).tolist())
        add("up wait + flag", ((up[:, 3] - up[:, 8]).float() * 0.01).tolist())
        add("up end", ((up[:, 3] - first).float() * 0.01).tolist())
        dn = ev[ev[:, 7] > 0]
        add("down: CTAs", [len(dn)])
        add("down start", ((dn[:, 4] - first).float() * 0.01).tolist())
        add("down issue W", ((dn[:, 9] - dn[:, 4]).float() * 0.01).tolist())
        add("down wait for flags", ((dn[:, 5] - dn[:, 9]).float() * 0.01).tolist())
        add("down X + K loops + stores", ((dn[:, 7] - dn[:, 5]).float() * 0.01).tolist())
        add("down ready at", ((dn[:, 5] - first).float() * 0.01).tolist())
        add("down end", ((dn[:, 7] - first).float() * 0.01).tolist())
    # Who is late: the last replay's up end and down end by program-id block, by XCD (pid % 8)
    # and by gate/up N tile.
    upm = ev[:, 3] > 0
    pid = torch.arange(ev.shape[0])
    rel = lambda col: (ev[:, col] - first).float() * 0.01
    blocks = 8
    G = int(upm.sum())
    def grp(mask, col):
        v = rel(col)[mask]
        return f"{v.median().item():5.1f}/{v.max().item():5.1f}" if len(v) else "  -  "
    print("   up start  by pid block (median/max): " + "  ".join(grp(upm & (pid * blocks // max(G, 1) == b), 0) for b in range(blocks)), flush=True)
    print("   up end    by pid block (median/max): " + "  ".join(grp(upm & (pid * blocks // max(G, 1) == b), 3) for b in range(blocks)), flush=True)
    print("   up K loop by pid block (median/max): " + "  ".join(
        (lambda v: f"{v.median().item():5.1f}/{v.max().item():5.1f}")(((ev[:, 2] - ev[:, 1]).float() * 0.01)[upm & (pid * blocks // max(G, 1) == b)]) for b in range(blocks)), flush=True)
    print("   up end    by XCD (pid % 8):          " + "  ".join(grp(upm & (pid % 8 == x), 3) for x in range(8)), flush=True)
    print("   up end    by N tile (pid % 48 // 8): " + "  ".join(grp(upm & (pid % 48 // 8 == n), 3) for n in range(6)), flush=True)
    dnm = ev[:, 7] > 0
    GD_ = ev.shape[0]
    print("   down end  by pid block (median/max): " + "  ".join(grp(dnm & (pid * blocks // max(int(dnm.sum()), 1) == b), 7) for b in range(blocks)), flush=True)
    print("   down wait by pid block (median/max): " + "  ".join(
        (lambda v: f"{v.median().item():5.1f}/{v.max().item():5.1f}" if len(v) else "  -  ")(((ev[:, 5] - ev[:, 9]).float() * 0.01)[dnm & (pid * blocks // max(int(dnm.sum()), 1) == b)]) for b in range(blocks)), flush=True)
    plan_grid = max(st_.tasks for st_ in L.experts_plan(t, grid_max, DT, None, DBN).stages) if FIT else grid_max
    plan_grid = min(plan_grid, grid_max)
    print(f"== tokens {t}, {PPC} CTAs/CU max, down tiles {DT}, fit_grid {FIT} (grid {plan_grid}), down {DBN} cols ring {DNB}: same={same}; "
          f"in-kernel span (first stamp -> last stamp) median {med(spans):.2f} us", flush=True)
    for k, v in acc.items():
        v = sorted(v)
        print(f"   {k:28s} median {med(v):7.2f}   p10 {v[int(0.1 * (len(v) - 1))]:7.2f}   p90 {v[int(0.9 * (len(v) - 1))]:7.2f}   max {v[-1]:7.2f}", flush=True)
import tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4.decode_warp_pipelined as DWP
import tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4.decode as DEC
resources(L.gluon_kimi_k31_experts_gfx1250, "experts launch")
resources(DWP.gluon_moe_decode_routes_gate_up_gfx1250, "regular gate/up")
resources(DEC._matmul_decode_routes, "regular down")

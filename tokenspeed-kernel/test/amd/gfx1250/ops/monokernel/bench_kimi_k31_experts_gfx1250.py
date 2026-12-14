"""kimi_k31 experts launch vs the regular route-free gate/up + down launches: cold-cache CUDA-graph
times (a 1 GB scratch overwrite before every call, its time subtracted), bitwise check, fail word.
Both sides carry the same step-counter bump launch, so the comparison needs no correction.
Configs: CTAs/CU : down tiles per task : publish : down ring depth [: down tile columns [: d = down tasks on their own CTAs, s = shared [: up K tile [: up ring]]]].
Usage: python3 k31_experts_bench.py PKGS [tokens,...] [cfg,cfg,...] [rounds]"""
import sys, statistics, torch
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, "/d04/bench")
from k31_common import *  # noqa: E402,F401,F403
from k31_common import _bump  # noqa: E402

TOKS = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "1,8,16").split(",")]
CFGS = (sys.argv[3] if len(sys.argv) > 3 else "3:2:7:3").split(",")
ROUNDS = int(sys.argv[4]) if len(sys.argv) > 4 else 9


def gt(fn):
    """(median, min) us per call of ``fn`` after a cache flush, flush time not subtracted."""
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        if fn is not None:
            fn()
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            for _ in range(REPS):
                scratch.fill_(1)
                if fn is not None:
                    fn()
    ts = []
    for _ in range(ROUNDS):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / REPS)
    return statistics.median(ts), min(ts)


def bumped(fn):
    def run():
        _bump[(1,)](step)
        return fn()
    return run


for t in TOKS:
    req = BenchmarkRequest("moe", "apply", dict(P, tokens=t), None, None, True, 4300 + t)
    prep = prepare_moe_apply(req, current_platform())
    cap.clear(); prep.invocation.invoke(); torch.cuda.synchronize()
    (x, w, ws, b, ids), gk = cap["gu"][0][:5], cap["gu"][1]
    (inter, w2, s2, b2, ids2), dk = cap["dn"][0][:5], cap["dn"][1]

    def prod():
        return orig_dn(orig_gu(x, w, ws, b, ids, **gk), w2, s2, b2, ids, **dk)

    def gu_only():
        return orig_gu(x, w, ws, b, ids, **gk)

    def launch(cfg, only=None):
        f = cfg.split(":")
        g2 = dict(gk)
        if len(f) > 6:
            g2["block_k"] = int(f[6])
        if len(f) > 7:
            g2["num_buffers"] = int(f[7])
        def run():
            return L.launch_gluon_kimi_k31_experts_gfx1250(
                x, w, ws, b, ids, **g2, w2=w2, w2_mx_scale=s2, b2=b2,
                x2_global_scale=dk.get("x_global_scale"), out_dtype=dk["out_dtype"], step=step,
                programs_per_cu=int(f[0]), down_tiles=int(f[1]), publish=int(f[2]),
                down_buffers=int(f[3]), down_block_n=int(f[4]) if len(f) > 4 else 128,
                dedicated=(f[5] == "d") if len(f) > 5 else True, only=only)
        return run

    ref = prod().clone()
    # Interleave: base, production, each config, production again, base again.
    base0 = gt(bumped(lambda: None))
    p0 = gt(bumped(prod)); g0 = gt(bumped(gu_only))
    rows = []
    for cfg in CFGS:
        try:
            got = bumped(launch(cfg))().clone(); torch.cuda.synchronize()
            same = torch.equal(got, ref)
            lds = "?"
            try:
                for dev, entry in L.gluon_kimi_k31_experts_gfx1250.device_caches.items():
                    lds = list(entry[0].values())[-1].metadata.shared
            except Exception:
                pass
            same = f"{same}, LDS {lds} B"
            full = gt(bumped(launch(cfg)))
            up = gt(bumped(launch(cfg, ("up",))))
            rows.append((cfg, full, up, same))
        except Exception as e:
            msg, c = [], e
            while c is not None:
                msg.append(f"{type(c).__name__}: {str(c).strip().splitlines()[-1][:160] if str(c).strip() else ''}")
                c = c.__cause__ or c.__context__
            rows.append((cfg, None, None, " <- ".join(msg[-3:])))
    p1 = gt(bumped(prod)); base1 = gt(bumped(lambda: None))
    base = (base0[0] + base1[0]) / 2
    fail = sum(int(v[1].item()) for v in L._state.values())
    print(f"   (regular gate/up config: block_k {gk.get('block_k')}, ring {gk.get('num_buffers')}, in place {gk.get('x_in_place')})", flush=True)
    print(f"== tokens {t}: flush+bump base {base0[0]:.1f}/{base1[0]:.1f} us; regular gate/up + down "
          f"{p0[0] - base:6.2f} / {p1[0] - base:6.2f} us (two passes; min {min(p0[1], p1[1]) - base:6.2f}); "
          f"regular gate/up alone {g0[0] - base:6.2f}; fail word {fail}", flush=True)
    for cfg, full, up, same in rows:
        if full is None:
            print(f"   {cfg:16s} failed: {same}", flush=True)
        else:
            print(f"   {cfg:16s} one launch {full[0] - base:6.2f} us (min {full[1] - base:6.2f}), up stage alone "
                  f"{up[0] - base:6.2f}; same bits: {same}", flush=True)

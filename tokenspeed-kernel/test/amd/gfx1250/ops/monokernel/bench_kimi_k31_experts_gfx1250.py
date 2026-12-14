"""Prototype check: route-free gate/up + down in one launch (fused_mlp_proto) vs production's two
launches. Same inputs (benchmark moe.apply at 1-16 tokens), bitwise comparison of the down's route
rows, fail word, and cold-cache graph timing (1 GB scratch overwrite per step, subtracted).
Usage: python3 mlp_proto_ab.py PKGS [tokens,...]"""
import sys, torch
sys.path.insert(0, sys.argv[1])
from tokenspeed_kernel.benchmark.harness import BenchmarkRequest
from tokenspeed_kernel.benchmark.generators.moe import prepare_moe_apply
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4 import fused as F
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4 import warp_pipelined as WP
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.kimi_k31 import layer as L
from tokenspeed_kernel_amd._triton import gl, gluon


@gluon.jit
def _bump(step_ptr):
    gl.store(step_ptr, gl.load(step_ptr) + 1)


step = torch.zeros(1, dtype=torch.int32, device="cuda")

TOKS = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "1,4,8,16").split(",")]
P = {"hidden_size": 3584, "intermediate_size": 3072, "num_local_experts": 896, "topk": 16, "tp_size": 8,
     "ep_size": 1, "ep_rank": 0, "input_dtype": "bfloat16", "router_logits_dtype": "float32",
     "weight_dtype": "mxfp4", "activation": "situ", "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0,
     "routing_mode": "precomputed_topk", "route_scope": "global", "route_distribution": "router",
     "model_profile": "kimi_k3_tp8", "num_experts": 896, "routed_scaling_factor": 1.0,
     "normalize_topk_weights": True, "internal_activation_dtype": "input", "token_count_scope": "global"}
scratch = torch.empty(1 << 30, dtype=torch.uint8, device="cuda")
REPS = 10


def gtime(fn, rounds=7):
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
    for _ in range(rounds):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / REPS)
    return sorted(ts)[len(ts) // 2]


cap = {}
orig_gu = WP.launch_gluon_moe_decode_routes_gate_up_gfx1250
orig_dn = F._launch_decode_routes_down


def spy_gu(*a, **k):
    cap["gu"] = (a, k)
    return orig_gu(*a, **k)


def spy_dn(*a, **k):
    cap["dn"] = (a, k)
    return orig_dn(*a, **k)


WP.launch_gluon_moe_decode_routes_gate_up_gfx1250 = spy_gu
F._launch_decode_routes_down = spy_dn
base = gtime(None)
for t in TOKS:
    req = BenchmarkRequest("moe", "apply", dict(P, tokens=t), None, None, True, 4300 + t)
    prep = prepare_moe_apply(req, current_platform())
    cap.clear()
    prep.invocation.invoke(); torch.cuda.synchronize()
    if "gu" not in cap or "dn" not in cap:
        print(f"tokens {t}: route-free path not taken", flush=True)
        continue
    (x, w, ws, b, ids), gk = cap["gu"][0][:5], cap["gu"][1]
    (inter, w2, s2, b2, ids2), dk = cap["dn"][0][:5], cap["dn"][1]

    def prod():
        y = orig_gu(x, w, ws, b, ids, **gk)
        return orig_dn(y, w2, s2, b2, ids, **dk)

    def fused():
        import os
        _bump[(1,)](step)
        return L.launch_gluon_kimi_k31_experts_gfx1250(
            x, w, ws, b, ids, **gk, w2=w2, w2_mx_scale=s2, b2=b2,
            x2_global_scale=dk.get("x_global_scale"), out_dtype=dk["out_dtype"], step=step,
            programs_per_cu=int(os.environ.get("TS_MLP_PROGS", "3")),
            down_tiles=int(os.environ.get("TS_MLP_DOWN_TILES", "2")),
            only=(("up",) if os.environ.get("TS_MK_ONLY") == "up" else None))

    ref = prod().clone()
    try:
        got = fused().clone()
        torch.cuda.synchronize()
    except Exception as e:
        c = e
        while c is not None:
            print(f"tokens {t}: fused failed: {type(c).__name__}: {str(c)[-1200:]}", flush=True)
            c = c.__cause__ or (c.__context__ if c.__context__ is not c else None)
            if c is not None and str(c) == "":
                break
        break
    fail = sum(int(v[1].item()) for v in L._state.values())
    same = torch.equal(ref.view(torch.uint8) if ref.dtype == torch.float8_e4m3fn else ref, got.view(torch.uint8) if got.dtype == torch.float8_e4m3fn else got)
    diff = (ref.float() - got.float()).abs().max().item()
    t_prod = gtime(prod) - base
    t_bump = gtime(lambda: _bump[(1,)](step)) - base
    import os
    res = {}
    for cfg in os.environ.get("CFGS", "2:2").split(","):
        pr, dt = cfg.split(":")[:2]
        os.environ["TS_MK_PUBLISH"] = cfg.split(":")[2] if cfg.count(":") == 2 else "2"
        os.environ["TS_MLP_PROGS"] = pr; os.environ["TS_MLP_DOWN_TILES"] = dt
        g2 = fused().clone(); torch.cuda.synchronize()
        ok = torch.equal(g2.view(torch.uint8) if g2.dtype == torch.float8_e4m3fn else g2, ref.view(torch.uint8) if ref.dtype == torch.float8_e4m3fn else ref)
        res[cfg] = (gtime(fused) - base - t_bump, ok)
    os.environ["TS_MK_ONLY"] = "up"
    for pub in ("2", "6"):
        os.environ["TS_MK_PUBLISH"] = pub
        os.environ["TS_MLP_PROGS"] = "3"
        print(f"   up stage alone, publish level {pub} (0: no store, 1: store, 2: store + flag): {gtime(fused) - base - t_bump:6.2f}", flush=True)
    os.environ["TS_MK_PUBLISH"] = "2"
    t_up = {}
    for cfg in os.environ.get("CFGS", "2:2").split(","):
        pr, dt = cfg.split(":")[:2]
        os.environ["TS_MLP_PROGS"] = pr; os.environ["TS_MLP_DOWN_TILES"] = dt
        t_up[pr] = gtime(fused) - base - t_bump
    os.environ["TS_MK_ONLY"] = ""
    print("   up stage alone (programs/CU): " + "  ".join(f"{k}: {v:6.2f}" for k, v in t_up.items()), flush=True)
    print("   persistent (programs/CU:down tiles): " + "  ".join(f"{k}: {v[0]:6.2f}{'' if v[1] else ' DIFF'}" for k, v in res.items()), flush=True)
    t_fused = min(v[0] for v in res.values())
    t_gu = gtime(lambda: orig_gu(x, w, ws, b, ids, **gk)) - base
    print(f"tokens {t:2d}: production gate/up+down {t_prod:6.2f} us (gate/up alone {t_gu:5.2f}), one launch {t_fused:6.2f} us "
          f"({t_prod - t_fused:+.2f}); same={same} maxdiff={diff:.3g} fail={fail} (step bump alone {t_bump:.2f} us, subtracted)", flush=True)

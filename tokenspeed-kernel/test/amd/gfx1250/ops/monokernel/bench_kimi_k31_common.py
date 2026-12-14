"""Shared setup of the kimi_k31 experts benches (import it; argv[1] is the package path). Prototype check: route-free gate/up + down in one launch (fused_mlp_proto) vs production's two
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

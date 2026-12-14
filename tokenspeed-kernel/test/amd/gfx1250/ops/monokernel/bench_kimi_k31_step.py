"""Decode-step harness with the routed experts of 8-row MoE layers in one launch (the kimi_k31
monokernel experts stage) instead of the regular route-free gate/up + down launches.
  MK=0  the regular launches (same script, so both sides carry the same wrappers)
  MK=1  one launch per layer; the step counter advances once a step (in layer 0's call)
  MK_CFG  CTAs/CU : down chunks per route : publish : down ring : down tile columns : d|s
  MK_CHECK=1  at eager calls also run the regular pair and compare the route rows bitwise
Usage: python3 x8mk_step.py [point] [samples]"""
import atexit, os, sys
import torch

sys.path.insert(0, "/d04/xarch")
import x8dtm_step1 as S  # noqa: E402
import x8gtl_c24diag3 as D3  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4 import fused as F  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4 import warp_pipelined as WP  # noqa: E402

MK = os.environ.get("MK", "1") == "1"
CHECK = os.environ.get("MK_CHECK", "0") == "1"
CFG = os.environ.get("MK_CFG", "3:7:7:4:256:d").split(":")
ROWS = {int(v) for v in os.environ.get("MK_ROWS", "8").split(",")}


@gluon.jit
def _bump(step_ptr):
    gl.store(step_ptr, gl.load(step_ptr) + 1)


orig_gu = WP.launch_gluon_moe_decode_routes_gate_up_gfx1250
orig_dn = F._launch_decode_routes_down
stats = {"mk": 0, "regular": 0, "checked": 0, "bad": 0, "bumps": 0}
layers: dict = {}
pending: list = []
step = None


def gate_up(x, w, ws, b, ids, **k):
    if not MK or int(x.shape[0]) not in ROWS:
        stats["regular"] += 1
        return orig_gu(x, w, ws, b, ids, **k)
    pending.append((x, w, ws, b, ids, k))
    return None


def down(inter, w2, s2, b2, ids2, **k2):
    global step
    if inter is not None:
        return orig_dn(inter, w2, s2, b2, ids2, **k2)
    from tokenspeed_kernel_amd.ops.gfx1250.monokernel.kimi_k31 import layer as L

    x, w, ws, b, ids, k = pending.pop()
    if step is None:
        step = torch.zeros(1, dtype=torch.int32, device=x.device)
    slot = layers.setdefault(w.data_ptr(), len(layers))
    if slot == 0:
        _bump[(1,)](step)
        stats["bumps"] += 1
    out = L.launch_gluon_kimi_k31_experts_gfx1250(
        x, w, ws, b, ids, **k, w2=w2, w2_mx_scale=s2, b2=b2,
        x2_global_scale=k2.get("x_global_scale"), out_dtype=k2["out_dtype"], step=step,
        programs_per_cu=int(CFG[0]), down_tiles=int(CFG[1]), publish=int(CFG[2]),
        down_buffers=int(CFG[3]), down_block_n=int(CFG[4]), dedicated=CFG[5] == "d", layer=slot)
    stats["mk"] += 1
    if CHECK and not torch.cuda.is_current_stream_capturing():
        want = orig_dn(orig_gu(x, w, ws, b, ids, **k), w2, s2, b2, ids2, **k2)
        ok = torch.equal(out, want)
        stats["checked"] += 1
        stats["bad"] += int(not ok)
        if stats["checked"] in (1, 92) or stats["checked"] % 460 == 0 or not ok:
            report()
    return out


def report():
    fail = "-"
    try:
        from tokenspeed_kernel_amd.ops.gfx1250.monokernel.kimi_k31 import layer as L
        fail = sum(int(v[1].item()) for v in L._state.values())
    except Exception:  # noqa: BLE001
        pass
    print(f"MK-STEP MK={int(MK)} cfg {':'.join(CFG)}: one-launch calls {stats['mk']}, regular {stats['regular']}, "
          f"layers {len(layers)}, step bumps {stats['bumps']}, compared {stats['checked']}, mismatches {stats['bad']}, "
          f"fail word {fail}", flush=True)


WP.launch_gluon_moe_decode_routes_gate_up_gfx1250 = gate_up
F._launch_decode_routes_down = down

if __name__ == "__main__":
    D3.IB.InputBuffers.__init__ = D3.init
    D3.IB.InputBuffers.reset_row_slots = D3.reset
    sys.argv = ["x8gtm_stepslots.py"] + (sys.argv[1:] or ["c1", "10"])
    try:
        S.main()
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
    finally:
        report()
        sys.stdout.flush()
        os._exit(0)

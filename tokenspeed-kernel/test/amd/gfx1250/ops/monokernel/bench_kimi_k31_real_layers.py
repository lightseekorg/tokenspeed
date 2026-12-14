"""Why do the routed expert kernels cost more inside the decode step than alone? Run the decode-step
harness, keep every MoE layer's real gate/up and down arguments (the model's weights, the step's
inputs and routes), and after the harness finishes time those same calls in graphs of their own:
  cold   1 GB overwrite before each layer's pair (the isolated benches' method)
  seq    the 92 layers' pairs back to back, nothing in between
  gu     gate/up alone (cold / seq), dn = pair - gu
The harness's own in-step numbers for the two kernels are in its log just above.
Usage: python3 x8ex_gap.py [point] [samples]"""
import os, statistics, sys
import torch

sys.path.insert(0, "/d04/xarch")
import x8dtm_step1 as S  # noqa: E402
import x8gtl_c24diag3 as D3  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4 import fused as F  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4 import warp_pipelined as WP  # noqa: E402

NAMES = [n for n in dir(WP) if n.startswith("launch_gluon_moe_decode") ] + [n for n in dir(F) if n.startswith("_launch_decode")]
print("EXGAP launchers:", NAMES, flush=True)
calls = []          # (kind, name, args, kwargs) in call order while a graph is captured
orig = {}


def spy(mod, name, kind):
    fn = getattr(mod, name)
    orig[(kind, name)] = fn

    def wrapped(*a, **k):
        if torch.cuda.is_current_stream_capturing():
            calls.append((kind, name, a, k))
        return fn(*a, **k)

    setattr(mod, name, wrapped)


for n in dir(WP):
    if n.startswith("launch_gluon_moe_decode") and callable(getattr(WP, n)):
        spy(WP, n, "gu")
for n in dir(F):
    if n.startswith("_launch_decode") and callable(getattr(F, n)):
        spy(F, n, "dn")


def graph_time(fns, flush, scratch, rounds=9):
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for fn in fns[:2]:
            if fn is not None:
                fn()
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            for fn in fns:
                if flush:
                    scratch.fill_(1)
                if fn is not None:
                    fn()
    ts = []
    for _ in range(rounds):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / len(fns))
    return statistics.median(ts), min(ts)


def measure():
    kinds = [c[0] for c in calls]
    print(f"EXGAP captured {len(calls)} launches in graphs: {kinds.count('gu')} gate/up, {kinds.count('dn')} down; "
          f"names {sorted({c[1] for c in calls})}", flush=True)
    # Pair each gate/up with the down that follows it; keep the last 92 pairs (the step graph).
    pairs = []
    i = 0
    while i + 1 < len(calls):
        if calls[i][0] == "gu" and calls[i + 1][0] == "dn":
            pairs.append((calls[i], calls[i + 1])); i += 2
        else:
            i += 1
    # The target model's layers only: the largest group of pairs sharing a gate/up shape.
    by = {}
    for p in pairs:
        by.setdefault((p[0][1], tuple(p[0][2][0].shape)), []).append(p)
    key, group = max(by.items(), key=lambda kv: len(kv[1]))
    seen, layers = set(), []
    for p in reversed(group):          # the last capture of each layer's bank
        w = p[0][2][1].data_ptr()
        if w not in seen:
            seen.add(w); layers.append(p)
    layers.reverse()
    print(f"EXGAP {len(pairs)} pairs, {len(by)} shapes; using {key} with {len(layers)} distinct banks", flush=True)
    g0, d0 = layers[0]
    print("EXGAP gate/up args:", [tuple(v.shape) if isinstance(v, torch.Tensor) else v for v in g0[2]],
          {k: (tuple(v.shape) if isinstance(v, torch.Tensor) else v) for k, v in g0[3].items()}, flush=True)
    print("EXGAP down args:", [tuple(v.shape) if isinstance(v, torch.Tensor) else v for v in d0[2]],
          {k: (tuple(v.shape) if isinstance(v, torch.Tensor) else v) for k, v in d0[3].items()}, flush=True)
    ids = g0[2][4]
    print(f"EXGAP routes of layer 0: {tuple(ids.shape)}, {ids.unique().numel()} experts", flush=True)
    scratch = torch.empty(1 << 30, dtype=torch.uint8, device="cuda")

    def gu_fn(p):
        (_, name, a, k), _ = p
        f = orig[("gu", name)]
        return lambda: f(*a, **k)

    def pair_fn(p):
        (_, name, a, k), (_, name2, a2, k2) = p
        f, f2 = orig[("gu", name)], orig[("dn", name2)]

        def run():
            y = f(*a, **k)
            f2(a2[0] if y is None else y, *a2[1:], **k2)
        return run

    n = len(layers)
    mk_report(layers, scratch, graph_time)
    for rep in range(1):
        base = graph_time([None] * n, True, scratch)[0]
        cold_pair = graph_time([pair_fn(p) for p in layers], True, scratch)
        cold_gu = graph_time([gu_fn(p) for p in layers], True, scratch)
        seq_pair = graph_time([pair_fn(p) for p in layers], False, scratch)
        seq_gu = graph_time([gu_fn(p) for p in layers], False, scratch)
        one_pair = graph_time([pair_fn(layers[0])] * n, True, scratch)
        print(f"EXGAP rep {rep}: flush base {base:.1f} us | cold pair {cold_pair[0] - base:.2f} (gate/up {cold_gu[0] - base:.2f}, "
              f"down {cold_pair[0] - cold_gu[0]:.2f}) | back to back pair {seq_pair[0]:.2f} (gate/up {seq_gu[0]:.2f}, "
              f"down {seq_pair[0] - seq_gu[0]:.2f}) | one layer's bank cold pair {one_pair[0] - base:.2f}", flush=True)


@gluon.jit
def _bump(step_ptr):
    gl.store(step_ptr, gl.load(step_ptr) + 1)


def mk_report(layers, scratch, graph_time):
    """The one-launch experts on the same layers: cold and back to back, per config."""
    try:
        from tokenspeed_kernel_amd.ops.gfx1250.monokernel.kimi_k31 import layer as L
    except Exception as e:  # noqa: BLE001
        print("EXGAP no monokernel in this package copy:", e, flush=True)
        return
    step = torch.zeros(1, dtype=torch.int32, device="cuda")
    n = len(layers)

    def mk_fn(i, p, cfg):
        (_, _, a, k), (_, _, a2, k2) = p
        f = cfg.split(":")

        def run():
            if i == 0:
                _bump[(1,)](step)
            return L.launch_gluon_kimi_k31_experts_gfx1250(
                *a, **k, w2=a2[1], w2_mx_scale=a2[2], b2=a2[3], x2_global_scale=k2.get("x_global_scale"),
                out_dtype=k2["out_dtype"], step=step, programs_per_cu=int(f[0]), down_tiles=int(f[1]),
                publish=int(f[2]), down_buffers=int(f[3]), down_block_n=int(f[4]), dedicated=f[5] == "d", layer=i)
        return run

    def reg_fn(p):
        (_, name, a, k), (_, name2, a2, k2) = p
        f, f2 = orig[("gu", name)], orig[("dn", name2)]
        return lambda: f2(f(*a, **k), *a2[1:], **k2)

    w = layers[0][0][2][1]
    print(f"EXGAP weights: kplane_rows {getattr(w, 'kplane_rows', None)}, kplane_bytes {getattr(w, 'kplane_bytes', None)}, "
          f"strides {w.stride()}, x strides {layers[0][0][2][0].stride()}", flush=True)
    base = graph_time([None] * n, True, scratch)[0]
    reg_cold = graph_time([reg_fn(p) for p in layers], True, scratch)[0] - base
    reg_seq = graph_time([reg_fn(p) for p in layers], False, scratch)[0]
    print(f"EXGAP regular pair: cold {reg_cold:.2f}, back to back {reg_seq:.2f} (flush base {base:.1f})", flush=True)
    for cfg in os.environ.get("MK_CFGS", "3:7:7:4:256:d").split(","):
        try:
            cold = graph_time([mk_fn(i, p, cfg) for i, p in enumerate(layers)], True, scratch)[0] - base
            seq = graph_time([mk_fn(i, p, cfg) for i, p in enumerate(layers)], False, scratch)[0]
            one = graph_time([mk_fn(i, layers[0], cfg) for i in range(n)], True, scratch)[0] - base
            lds = "?"
            try:
                for dev, entry in L.gluon_kimi_k31_experts_gfx1250.device_caches.items():
                    lds = [v.metadata.shared for v in entry[0].values()]
            except Exception:  # noqa: BLE001
                pass
            fail = sum(int(v[1].item()) for v in L._state.values())
            print(f"EXGAP one launch {cfg}: cold {cold:.2f}, back to back {seq:.2f}, layer 0's bank cold {one:.2f}; "
                  f"LDS {lds}, fail word {fail}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"EXGAP one launch {cfg} failed: {type(e).__name__}: {str(e)[-300:]}", flush=True)


if __name__ == "__main__":
    D3.IB.InputBuffers.__init__ = D3.init
    D3.IB.InputBuffers.reset_row_slots = D3.reset
    sys.argv = ["x8gtm_stepslots.py"] + (sys.argv[1:] or ["c1", "3"])
    try:
        S.main()
        measure()
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        os._exit(0)

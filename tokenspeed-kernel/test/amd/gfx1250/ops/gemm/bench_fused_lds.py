"""A latency-bound producer and a GEMV-sized weight read in ONE launch, with the consumer's whole
weight slice staged in LDS while the producer works: each consumer program owns R contiguous weight
rows ([R, KB] bytes, at most ~300 KB), issues tensor-DMA loads for all of it at once, waits until
they have landed, polls the producers' count, then reads its LDS copy once (stand-in for the WMMA).
Synthetic: producer = 8 programs spinning SPIN iterations. Cold weights, CUDA graph.
Rows per line: wall time of (a) producer + ring-streaming consumer as two launches (today's shape),
(b) the staged consumer alone, (c) the fused launch; then the fused launch's in-kernel timeline.
Usage: python3 fused_lds.py [NxKB,...] [spin]"""
import sys, torch
from tokenspeed_kernel_amd._triton import gl, gluon


@gluon.jit
def _now():
    return gl.inline_asm("s_sendmsg_rtn_b64 $0, sendmsg(MSG_RTN_GET_REALTIME)\ns_wait_kmcnt 0x0", "=s", [], gl.int64, is_pure=False)


@gluon.jit
def _sleep():
    gl.inline_asm("s_sleep 2\ns_mov_b32 $0, 0", "=s", [], gl.int32, is_pure=False)


@gluon.jit
def _bump(step_ptr):
    gl.store(step_ptr, gl.load(step_ptr) + 1)


@gluon.jit
def _producer(out_ptr, SPIN: gl.constexpr):
    pid = gl.program_id(0)
    x = pid.to(gl.float32) + 1.0
    for i in range(SPIN):
        x = x * 1.0000001 + 0.5
    gl.store(out_ptr + pid, x)


@gluon.jit
def _ring(w_ptr, out_ptr, KB: gl.constexpr, NB: gl.constexpr, TN: gl.constexpr, BKB: gl.constexpr):
    """Today's shape: a ring of NB tiles recycled along K (no staging)."""
    tile = gl.program_id(0)
    layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[BKB, 16]], [TN, BKB], [1, 0])
    smem = gl.allocate_shared_memory(gl.uint8, [NB, TN, BKB], layout)
    KT: gl.constexpr = KB // BKB
    P: gl.constexpr = NB - 1
    desc = gl.amd.cdna5.tdm.make_tensor_descriptor(base=w_ptr + (tile * TN).to(gl.int64) * KB, shape=(TN, KB),
                                                   strides=(KB, 1), block_shape=(TN, BKB), layout=layout)
    for kt in gl.static_range(P):
        gl.amd.cdna5.tdm.async_load(desc, [0, kt * BKB], smem.index(kt % NB))
    acc = gl.zeros([TN, BKB], gl.int32, gl.BlockedLayout([1, 16], [4, 8], [gl.num_warps(), 1], [1, 0]))
    for kt in range(KT):
        if kt + P < KT:
            gl.amd.cdna5.tdm.async_load(desc, [0, (kt + P) * BKB], smem.index((kt + P) % NB))
            gl.amd.cdna5.tdm.async_wait(P)
        else:
            gl.amd.cdna5.tdm.async_wait(0)
        acc += smem.index(kt % NB).load(acc.type.layout).to(gl.int32)
    gl.store(out_ptr + tile, gl.sum(gl.sum(acc, axis=1), axis=0))


@gluon.jit
def _staged(w_ptr, out_ptr, pout_ptr, flag, step_ptr, fail, tr, KB: gl.constexpr, R: gl.constexpr,
            BKB: gl.constexpr, NB: gl.constexpr, SPIN: gl.constexpr, PRODUCERS: gl.constexpr,
            FLAG: gl.constexpr, TRACE: gl.constexpr):
    """NB of the slice's KB // BKB tiles are staged before the poll (NB = all of them: the whole
    slice); the rest stream into slots as the read-out frees them. FLAG 0: the last producer adds
    to the flag word with a device-scope release; 1: it stores the step with a relaxed store."""
    pid = gl.program_id(0)
    if TRACE:
        gl.store(tr + pid * 8, _now())
    if pid < PRODUCERS:
        x = pid.to(gl.float32) + 1.0
        for i in range(SPIN):
            x = x * 1.0000001 + 0.5
        gl.store(pout_ptr + pid, x)
        if TRACE:
            gl.store(tr + pid * 8 + 1, _now())
        if pid == 0:
            if FLAG == 0:
                gl.atomic_xchg(flag, gl.load(step_ptr), sem="release", scope="gpu")
            else:
                gl.atomic_store(flag, gl.load(step_ptr), sem="relaxed", scope="gpu")
    else:
        tile = pid - PRODUCERS
        KT: gl.constexpr = KB // BKB
        layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[BKB, 16]], [R, BKB], [1, 0])
        smem = gl.allocate_shared_memory(gl.uint8, [NB, R, BKB], layout)
        desc = gl.amd.cdna5.tdm.make_tensor_descriptor(base=w_ptr + (tile * R).to(gl.int64) * KB, shape=(R, KB),
                                                       strides=(KB, 1), block_shape=(R, BKB), layout=layout)
        for kt in gl.static_range(NB):
            gl.amd.cdna5.tdm.async_load(desc, [0, kt * BKB], smem.index(kt))
        if TRACE:
            gl.store(tr + pid * 8 + 1, _now())
        gl.amd.cdna5.tdm.async_wait(0)
        if TRACE:
            gl.store(tr + pid * 8 + 4, _now())
        want = gl.load(step_ptr)
        seen = gl.load(flag, cache_modifier=".cg", volatile=True)
        tries = 0
        while (seen != want) & (tries < 20000):
            seen = gl.load(flag, cache_modifier=".cg", volatile=True)
            tries += 1
        if seen != want:
            gl.atomic_add(fail, 1, sem="relaxed", scope="gpu")
        if TRACE:
            gl.store(tr + pid * 8 + 5, tries.to(gl.int64))
            gl.store(tr + pid * 8 + 2, _now())
        acc = gl.zeros([R, BKB], gl.int32, gl.BlockedLayout([1, 16], [4, 8], [gl.num_warps(), 1], [1, 0]))
        for kt in gl.static_range(KT):
            if kt >= NB:
                gl.amd.cdna5.tdm.async_wait(NB - 1)
            acc += smem.index(kt % NB).load(acc.type.layout).to(gl.int32)
            if kt + NB < KT:
                gl.amd.cdna5.tdm.async_load(desc, [0, (kt + NB) * BKB], smem.index(kt % NB))
        gl.store(out_ptr + tile, gl.sum(gl.sum(acc, axis=1), axis=0))
        if TRACE:
            gl.store(tr + pid * 8 + 3, _now())


def bench(fn, reps=10, rounds=7):
    torch.cuda.synchronize(); fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g):
            for _ in range(reps):
                fn()
    ts = []
    for _ in range(rounds):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); b.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / reps)
    return sorted(ts)[len(ts) // 2]


# N, KB, rows per consumer, tile bytes, staged tiles, warps, real kernel's time in the c1 step (us, with its boundary)
SHAPES = [(7168, 7168, 32, 1024, 7, 4, 5.64), (7168, 7168, 32, 1024, 7, 8, 5.64), (7168, 3072, 32, 512, 6, 4, 4.2),
          (6016, 14336, 32, 1024, 9, 8, 9.08), (6016, 14336, 16, 1024, 9, 4, 9.08), (6272, 14336, 32, 1024, 9, 8, 8.24)]
if len(sys.argv) > 1 and sys.argv[1] != "-":
    SHAPES = [tuple(float(v) if "." in v else int(v) for v in s.split("x")) for s in sys.argv[1].split(",")]
SPIN = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
flag = torch.zeros(2, device="cuda", dtype=torch.int32)
step = torch.zeros(1, device="cuda", dtype=torch.int32)
stepf = torch.zeros(1, device="cuda", dtype=torch.int32)
fail = torch.zeros(1, device="cuda", dtype=torch.int32)
pout = torch.empty(64, device="cuda", dtype=torch.float32)
out = torch.empty(8192, device="cuda", dtype=torch.int32)
med = lambda v: float(v.float().median()) * 0.01
mx = lambda v: float(v.max()) * 0.01
bump_only = bench(lambda: _bump[(1,)](step))
prod = bench(lambda: (_bump[(1,)](step), _producer[(8,)](pout, SPIN=SPIN, num_warps=4)))
print(f"bump launch alone {bump_only:.2f} us; producer launch (spin {SPIN}) {prod - bump_only:.2f} us", flush=True)
for N, KB, R, BKB, NB, W, real in SHAPES:
    tiles = N // R
    copies = max(12, int(2.5e9 // (N * KB)) + 1)
    Ws = [torch.randint(0, 255, (N, KB), device="cuda", dtype=torch.uint8) for _ in range(copies)]
    it = {"i": 0}
    tr = torch.zeros((8 + tiles, 8), dtype=torch.int64, device="cuda")

    def nxt():
        i = it["i"] % copies; it["i"] += 1
        return Ws[i]

    try:
        for fl in (0, 1):
            def staged(trace=False, spin=SPIN):
                _bump[(1,)](stepf)
                _staged[(8 + tiles,)](nxt(), out, pout, flag, stepf, fail, tr, KB=KB, R=R, BKB=BKB, NB=NB, SPIN=spin,
                                      PRODUCERS=8, FLAG=fl, TRACE=trace, num_warps=W)
            alone = bench(lambda: staged(False, 1)) - bump_only
            fused = bench(staged) - bump_only
            rows = []
            for _ in range(7):
                tr.zero_(); staged(True); torch.cuda.synchronize()
                t = tr.cpu(); t0 = int(t[:, 0].min()); p, c = t[:8], t[8:]
                rows.append((med(p[:1, 1] - t0), med(c[:, 0] - t0), mx(c[:, 0] - t0), med(c[:, 1] - t0), med(c[:, 4] - t0), mx(c[:, 4] - t0),
                             med(c[:, 2] - t0), mx(c[:, 2] - t0), med(c[:, 3] - t0), mx(c[:, 3] - t0), float(c[:, 5].float().median())))
            r = torch.tensor(rows).median(dim=0).values.tolist()
            lds = "?"
            try:
                for dev, entry in _staged.device_caches.items():
                    lds = max(v.metadata.shared for v in entry[0].values())
            except Exception:  # noqa: BLE001
                pass
            print(f"{N}x{KB} ({N * KB / 1e6:.0f} MB) {tiles} consumers x {R} rows, {NB} of {KB // BKB} tiles staged, {W} warps, flag {fl}: "
                  f"two real launches {prod - bump_only + real:.2f} | fused {fused:.2f} | this consumer alone {alone:.2f} (real kernel {real:.2f}) || "
                  f"timeline: flag producer end {r[0]:.2f} | consumer start {r[1]:.2f} (max {r[2]:.2f}) loads issued {r[3]:.2f} "
                  f"staged {r[4]:.2f} (max {r[5]:.2f}) | flag seen {r[6]:.2f} (max {r[7]:.2f}) | done {r[8]:.2f} (max {r[9]:.2f}) | poll rounds {r[10]:.0f} | "
                  f"LDS <= {lds}, fail {int(fail.item())}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"{N}x{KB} R {R} tile {BKB} failed: {type(e).__name__}: {str(e)[-400:]}", flush=True)
    del Ws
    torch.cuda.empty_cache()

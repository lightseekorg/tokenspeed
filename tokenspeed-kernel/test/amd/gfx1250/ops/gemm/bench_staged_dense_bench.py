"""The real decode dense tile (mm._wmma_tdm_dense_tile) in STAGED mode behind a stand-in producer in
one launch: all weight tiles go to LDS at launch start, the tile waits for the producers' count,
loads A past the caches and runs the unchanged K loop. Checks the output bits against the
production launch and times, with cold weights in CUDA graphs (us per call, launch boundary in):
production dense alone; producer launch + production dense (two launches); the fused launch with
the tile in production's shape and with 8 warps (32-row tile, for launches whose producer needs 8).
Usage: python3 staged_dense_bench.py PKGS [KxN,...] [spin]"""
import sys, torch
sys.path.insert(0, sys.argv[1])
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16 import mm

SHAPES = [tuple(int(v) for v in s.split("x")) for s in (sys.argv[2] if len(sys.argv) > 2 else "1536x7168").split(",")]
SPIN = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
ROWS = 8


@gluon.jit
def _producer(out_ptr, SPIN: gl.constexpr):
    pid = gl.program_id(0)
    x = pid.to(gl.float32) + 1.0
    for i in range(SPIN):
        x = x * 1.0000001 + 0.5
    gl.store(out_ptr + pid, x)


@gluon.jit(do_not_specialize=["tokens", "producers", "total"])
def _fused(a_ptr, b_ptr, out_ptr, stride_am, stride_bn, stride_om, tokens, ready, producers, total, pout,
           N: gl.constexpr, K: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, BLOCK_K: gl.constexpr,
           NUM_BUFFERS: gl.constexpr, WARP_BASES: gl.constexpr, NUM_XCDS: gl.constexpr, PARTITIONED: gl.constexpr,
           B_CACHE_MODIFIER: gl.constexpr, COLUMN_PROGRAMS: gl.constexpr, SPIN: gl.constexpr, PRODUCERS: gl.constexpr):
    program = gl.program_id(0)
    if program < PRODUCERS:
        x = program.to(gl.float32) + 1.0
        for i in range(SPIN):
            x = x * 1.0000001 + 0.5
        gl.store(pout + program, x)
        gl.atomic_add(ready, 1, sem="relaxed", scope="gpu")
    else:
        tile = program - PRODUCERS
        mm._wmma_tdm_dense_tile(
            tile, tile - tile, tile - tile, COLUMN_PROGRAMS, 1,
            a_ptr, b_ptr, out_ptr, stride_am, 1, stride_bn, 1, stride_om, 1,
            out_ptr, stride_om, 1, None, None, None, None, 0, 0, 0, None, 0, None, 0, 0, 0,
            ACTUAL_M=tokens, N=N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, NUM_BUFFERS=NUM_BUFFERS, K=K,
            SPLIT_K=1, WARP_BASES=WARP_BASES, EVEN_N=N % BLOCK_N == 0, ADD3=False, GROUPS=1, GATE=False,
            NUM_XCDS=NUM_XCDS, PARTITIONED=PARTITIONED, SIGMOID_COLUMNS=False, B_CACHE_MODIFIER=B_CACHE_MODIFIER,
            ROLLED_K=False, STAGED=True, ready_ptr=ready, ready_producers=producers, ready_total=total,
        )


def bench(fn, reps=10, rounds=9):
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


ready = torch.zeros(1, dtype=torch.int32, device="cuda")
pout = torch.empty(64, dtype=torch.float32, device="cuda")
P = 8
prod = bench(lambda: _producer[(P,)](pout, SPIN=SPIN, num_warps=4))
print(f"producer launch (spin {SPIN}) {prod:.2f} us", flush=True)
for K, N in SHAPES:
    copies = max(12, int(2.5e9 // (N * K * 2)) + 1)
    Ws = [torch.randn((N, K), device="cuda", dtype=torch.bfloat16) for _ in range(copies)]
    x = torch.randn((ROWS, K), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((ROWS, N), device="cuda", dtype=torch.bfloat16)
    out2 = torch.empty((ROWS, N), device="cuda", dtype=torch.bfloat16)
    it = {"i": 0}

    def nxt():
        i = it["i"] % copies; it["i"] += 1
        return Ws[i]

    captured = []
    mm.gluon_wmma_tdm_dense_gfx1250(x, Ws[0], out=out, split_k=None, tile_launch=lambda *l: captured.append(l))
    (cols, _, row_tiles), _, tile = captured[0]
    k_tiles = K // tile["BLOCK_K"]
    print(f"K {K} N {N}: production tile BLOCK_M {tile['BLOCK_M']} BLOCK_N {tile['BLOCK_N']} BLOCK_K {tile['BLOCK_K']} ring {tile['NUM_BUFFERS']} "
          f"warps {tile['num_warps']} programs {cols} x {row_tiles}, XCDs {tile['NUM_XCDS']}, partitioned {tile['PARTITIONED']}, "
          f"B cache '{tile['B_CACHE_MODIFIER']}', rolled {tile['ROLLED_K']}; K tiles {k_tiles}", flush=True)

    def production(w=None):
        mm.gluon_wmma_tdm_dense_gfx1250(x, nxt() if w is None else w, out=out, split_k=None)

    def two():
        _producer[(P,)](pout, SPIN=SPIN, num_warps=4)
        production()

    def fused(variant, spin, w=None, dst=None):
        block_m, bases, warps = (tile["BLOCK_M"], tile["WARP_BASES"], tile["num_warps"]) if variant == "same" else \
            (2 * tile["BLOCK_M"], tuple(tile["WARP_BASES"]) + ((1, 0),), 2 * tile["num_warps"])
        dst = out2 if dst is None else dst
        _fused[(P + cols,)](
            x, nxt() if w is None else w, dst, x.stride(0), Ws[0].stride(0), dst.stride(0), ROWS, ready, P, P + cols, pout,
            N=N, K=K, BLOCK_M=block_m, BLOCK_N=tile["BLOCK_N"], BLOCK_K=tile["BLOCK_K"], NUM_BUFFERS=k_tiles + 1,
            WARP_BASES=bases, NUM_XCDS=tile["NUM_XCDS"], PARTITIONED=tile["PARTITIONED"],
            B_CACHE_MODIFIER=tile["B_CACHE_MODIFIER"], COLUMN_PROGRAMS=cols, SPIN=spin, PRODUCERS=P,
            num_warps=warps, num_stages=1, waves_per_eu=1)

    res = {"production dense": bench(production), "producer + production (two launches)": bench(two)}
    for variant in ("same", "8warp") if tile["num_warps"] <= 4 else ("same",):
        try:
            same = []
            for w in Ws[:3]:
                production(w); fused(variant, 1, w); torch.cuda.synchronize()
                same.append(torch.equal(out, out2))
            lds = "?"
            try:
                for dev, entry in _fused.device_caches.items():
                    lds = [v.metadata.shared for v in entry[0].values()][-1]
            except Exception:  # noqa: BLE001
                pass
            res[f"fused {variant} (bits {all(same)}, LDS {lds}, ready word {int(ready.item())})"] = bench(lambda: fused(variant, SPIN))
            res[f"staged {variant} alone"] = bench(lambda: fused(variant, 1))
        except Exception as e:  # noqa: BLE001
            msg, c = [], e
            while c is not None:
                msg.append(f"{type(c).__name__}: {str(c).strip().splitlines()[-1][:200] if str(c).strip() else ''}")
                c = c.__cause__ or c.__context__
            print(f"   fused {variant} failed: " + " <- ".join(msg[-3:]), flush=True)
    print(f"K {K} N {N}: " + " | ".join(f"{k} {v:.2f}" for k, v in res.items()), flush=True)
    del Ws
    torch.cuda.empty_cache()

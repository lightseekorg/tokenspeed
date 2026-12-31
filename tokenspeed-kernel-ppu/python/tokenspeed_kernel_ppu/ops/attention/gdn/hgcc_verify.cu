// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <hggc_bf16.h>
#include <hggc_runtime.h>

#include <cstdint>

// One warp handles one (sequence, value head). Each TC02 fragment has
// 16 rows and 16 columns. Lane 4*r+c owns pairs of adjacent columns starting
// at 2*c for rows r and r+8, followed by the same pairs eight columns later.
namespace {
using U = uint16_t;

// Mirrors _Args in hgcc_verify.py. Strides count elements, not bytes.
struct Args {
  const U *q, *k, *v, *a, *b;
  const float *loga, *bias;
  U* state;
  const int* ids;
  const U* payload;
  const int *codes, *steps, *pages;
  U* out;
  int64_t page_stride, bank_stride, page_bank;
  int rows, H, V, cap, qs, ks, vs, as, bs, group, prepared_lengths;
  float scale;
};
// PPU 1.5 tensor core, one 16 x 16 x 16 BF16 product with FP32 accumulators.
__device__ __forceinline__ void mma(float (&d)[8], uint4 a, uint4 b) {
  asm volatile(
      "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
      "{%16,%17,%18,%19,%20,%21,%22,%23};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]),
        "=f"(d[7])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w), "f"(d[0]),
        "f"(d[1]), "f"(d[2]), "f"(d[3]), "f"(d[4]), "f"(d[5]), "f"(d[6]), "f"(d[7]));
}
// Match tl.sigmoid on the PPU, including the division used by its lowering.
__device__ __forceinline__ float gate_sigmoid(float value) {
  float exponent, reciprocal;
  asm("ppu.ex2.approx.f32 %0, %1;" : "=f"(exponent) : "f"(-value * 0x1.715476p+0f));
  asm("ppu.div.full.f32 %0, %1, %2;" : "=f"(reciprocal) : "f"(1.f), "f"(1.f + exponent));
  return reciprocal;
}

// The vector epilogue in the PPU Triton reference rounds this product before
// addition. Back substitution below uses fused multiply-add instead.
__device__ __forceinline__ float mul(float x, float y) {
  float p;
  asm("ppu.mul.rn.f32 %0, %1, %2;" : "=f"(p) : "f"(x), "f"(y));
  return p;
}
__device__ __forceinline__ float exp_ppu(float x) {
  float v;
  asm("ppu.ex2.approx.f32 %0, %1;" : "=f"(v) : "f"(x * 0x1.715476p+0f));
  return v;
}
__device__ __forceinline__ float fp(U a) { return __uint_as_float(unsigned(a) << 16); }
__device__ __forceinline__ U bf(float a) { return __bfloat16_as_ushort(__float2bfloat16_rn(a)); }
__device__ __forceinline__ unsigned pack(float x, float y) {
  unsigned v;
  asm("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(y), "f"(x));
  return v;
}
__device__ __forceinline__ unsigned low(float x, float y, unsigned p) {
  return pack(x - fp(U(p)), y - fp(U(p >> 16)));
}
__device__ __forceinline__ unsigned get(const U* p) {
  return *reinterpret_cast<const unsigned*>(p);
}
__device__ __forceinline__ void put(U* p, unsigned v) { *reinterpret_cast<unsigned*>(p) = v; }
__device__ __forceinline__ float broadcast(float x, int l) {
  return __shfl_sync(0xffffffffu, x, l);
}
__device__ __forceinline__ uint4 as_rhs(uint4 b) { return make_uint4(b.x, b.z, b.y, b.w); }
__device__ __forceinline__ unsigned shared_address(void const* ptr) {
  unsigned addr;
  asm volatile(
      "{ .reg .u64 sp; ppu.cvta.to.shared.u64 sp, %1; "
      "ppu.cvt.u32.u64 %0, sp; }"
      : "=r"(addr)
      : "l"(ptr));
  return addr;
}

__device__ __forceinline__ uint4 ldm(const U* p) {
  uint4 b;
  asm volatile("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
               : "r"(shared_address(p))
               : "memory");
  return b;
}
using BF16 = __ppu_bfloat16;
constexpr int kGroup = 64;
template <int Height, int Width = kGroup, int RowStep = 1>
__device__ __forceinline__ void read_tile(BF16* dst, const BF16* src, int rows, int ld, int row,
                                          int col) {
  const int64_t pitch = int64_t(ld) * RowStep * sizeof(BF16);
  asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b16 "
      "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;" ::"r"(shared_address(dst)),
      "l"(src), "r"(ld), "r"(rows), "r"(1), "r"(Width), "r"(Height), "r"(1), "l"(pitch),
      "l"(pitch * rows), "r"(col), "r"(row), "r"(0), "r"(Width == 32 ? 1 : 0)
      : "memory");
}

template <bool Transpose, int Width = kGroup>
__device__ __forceinline__ void read_fragment(unsigned addr, uint4& reg) {
  asm volatile(
      "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 "
      "{%0,%1,%2,%3}, [%4], %5,%6,%7;"
      : "=r"(reg.x), "=r"(reg.y), "=r"(reg.z), "=r"(reg.w)
      : "l"(static_cast<int64_t>(addr)), "r"(Transpose ? Width : 1), "r"(Transpose ? 1 : Width),
        "r"(Width == 32 ? 1 : 0)
      : "memory");
}

template <int D>
__device__ __forceinline__ void stage(U* smem, const U* src, bool valid) {
#pragma unroll
  for (int l = 0; l < D / 64; l++)
    read_tile<16>(reinterpret_cast<BF16*>(smem) + l * 1024, reinterpret_cast<const BF16*>(src), 16,
                  D, valid ? 0 : 16, l * 64);
  asm volatile("ppu.cp.async.commit_group;" ::: "memory");
}
template <int D>
__global__ void verify(Args a) {
  static_assert(D == 64 || D == 128);
  constexpr int LD = D + 8;
  constexpr int Lanes = D / 8, Rows = 32 / Lanes, Tiles = D / 16;
  // The 16x64 state transpose and four output rows are live alongside V.
  constexpr int StateScratch = 16 * 64, Scratch = StateScratch + 4 * 16;
  // Each lane group normalizes one row per iteration and elects lane j in iteration j.
  auto norm_lane = [](int i) { return (i % Rows) * Lanes + i / Rows; };
  const int lane = threadIdx.x, r = lane / 4, c = (lane % 4) * 2;
  const int hv = blockIdx.y, h = hv / a.group, row = blockIdx.z;
  // Pending codes index two banks, each sized by capacity, independent
  // of the active batch. Stale or padded rows never commit a state.
  const int code = a.codes[row], page = a.ids[row];
  const bool valid = code >= 0 && int64_t(code) < int64_t(2) * a.cap;
  const int safe = valid ? code : 0, bank = safe >= a.cap, old = safe - bank * a.cap;
  // Snapshots match pages once and store lengths in current request order.
  const bool matched = a.prepared_lengths || a.pages[bank * a.page_bank + old] == page;
  const int count = valid && page > 0 && matched
                        ? min(4, max(0, a.steps[a.prepared_lengths ? row : safe]))
                        : 0;
  const int width = (a.H + a.V) * D + 2 * a.V;
  const U* base = a.payload + bank * a.bank_stride + int64_t(old) * 4 * width;
  static_assert(16 * LD <= Scratch + 8 * LD);
  __shared__ __align__(128) U sm[Scratch + 8 * LD];
  float local_norm = 0.f;
  __shared__ __align__(128) U slot[16 * D];
  U* store = sm;
  // Widen the page index before multiplying by the interleaved layer stride.
  U* pool = a.state + int64_t(max(page, 0)) * a.page_stride + hv * D * D;
  stage<D>(slot, pool, page >= 0);
  const int x = 8 * (lane % Lanes);
  // Fetch old and new values early, while the warp builds the solve.
  uint4 vreg[8 / Rows];
#pragma unroll
  for (int q = 0; q < 8 / Rows; q++) {
    int t = lane / Lanes + q * Rows;
    const U* from = t < 4 ? base + t * width + (a.H + hv) * D
                          : a.v + (int64_t(row) * 4 + (t & 3)) * a.vs + hv * D;
    vreg[q] =
        (t < count || t >= 4) ? *reinterpret_cast<const uint4*>(from + x) : make_uint4(0, 0, 0, 0);
  }
  const int tok = r & 3;
  const int64_t t = int64_t(row) * 4 + tok;
  const U* gate = base + tok * width + (a.H + a.V) * D + hv;
  bool active = r < count || r >= 4;
  float ga = fp(r < 4 ? (active ? gate[0] : 0) : a.a[t * a.as + hv]) + a.bias[hv];
  float gb = fp(r < 4 ? (active ? gate[a.V] : 0) : a.b[t * a.bs + hv]);
  float log_decay =
      active ? -exp_ppu(a.loga[hv]) * (ga > 20.f ? ga : logf(1.f + exp_ppu(ga))) : 0.f;
  float beta = active ? gate_sigmoid(gb) : 0.f;

// Basis rows 0..3 are accepted keys, 4..7 new keys, 8..11 queries.
// Match the original eight-element sum and per-row XOR reduction.
#pragma unroll
  for (int j = 0; j < 12 / Rows; j++) {
    int i = lane / Lanes + Rows * j;
    int64_t ix = int64_t(row) * 4 + (i & 3);
    const U* src = i < 4 ? base + i * width : (i < 8 ? a.k + ix * a.ks : a.q + ix * a.qs);
    uint4 val = make_uint4(0, 0, 0, 0);
    if (i < count || i >= 4) val = *reinterpret_cast<const uint4*>(src + h * D + x);
    *reinterpret_cast<uint4*>(sm + i * LD + x) = val;
    float sum = 0;
#pragma unroll
    for (int u = 0; u < 8; u++) {
      float f = __bfloat162float(reinterpret_cast<__ppu_bfloat16*>(&val)[u]);
      sum += f * f;
    }
#pragma unroll
    for (int d = Lanes / 2; d > 0; d /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (j == (lane % Lanes)) local_norm = rsqrtf(sum + 1.e-6f) * (i >= 8 ? a.scale : 1.f);
  }
  __syncwarp();
  uint4 basis[Tiles], keys_t[Tiles];
  float gram[8] = {};
#pragma unroll
  for (int z = 0; z < Tiles; z++) {
    // Columns of the product for basis rows 12..15 are unused. Duplicate
    // the last query for those lanes to keep every matrix load initialized.
    basis[z] = ldm(sm + min(lane & 15, 11) * LD + 16 * z + 8 * (lane >> 4));
    mma(gram, basis[z], as_rhs(basis[z]));
    unsigned a0, a1;
    asm volatile("ppu.tc02.ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0,%1}, [%2];"
                 : "=r"(a0), "=r"(a1)
                 : "r"(shared_address(sm + (lane & 7) * LD + 16 * z + 8 * ((lane >> 3) & 1)))
                 : "memory");
    keys_t[z] = make_uint4(a0, 0, a1, 0);
  }
  // Inactive rows have zero gate and beta. For key j, accumulate decay
  // through each target, excluding j itself from the segment.
  float g[8], prefix = 0, seg[2] = {}, oldseg = 0, qseg[2] = {};
#pragma unroll
  for (int j = 0; j < 8; j++) {
    g[j] = broadcast(log_decay, j * 4);
    if (r >= j) prefix += g[j];
    if (j > r && j < 4) oldseg += g[j];
#pragma unroll
    for (int i = 0; i < 2; i++) {
      if (j > c + i && j <= r) seg[i] += g[j];
      if (j > c + i && j <= r + 4) qseg[i] += g[j];
    }
  }
  float decay = exp_ppu(prefix), old_decay = exp_ppu((g[0] + g[2]) + (g[1] + g[3]));
  float m[2], s[2], u[2], f[2], fq[2], p[2], pq[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    int j = c + i;
    f[i] = broadcast(local_norm, norm_lane(j));
    fq[i] = broadcast(local_norm, norm_lane(8 + (j & 3)));
    float rf = broadcast(local_norm, norm_lane(r));
    float rq = broadcast(local_norm, norm_lane(8 + (r & 3)));
    p[i] = broadcast(decay, j * 4);
    pq[i] = broadcast(decay, ((j + 4) & 7) * 4);
    m[i] = r > j ? beta * exp_ppu(seg[i]) * (gram[i] * rf * f[i]) : 0.f;
    s[i] = r < 4 && r == j ? exp_ppu(oldseg) : 0.f;
    u[i] = r < 4 && r + 4 >= j ? exp_ppu(qseg[i]) * (gram[2 + i] * rq * f[i]) : 0.f;
  }
// Solve both right-hand sides together. s reconstructs only the accepted
// state. u includes the current chain up to each query position.
#pragma unroll
  for (int j = 7; j > 0; j--) {
    float state_col = broadcast(s[j & 1], 4 * r + j / 2);
    float uv = broadcast(u[j & 1], 4 * r + j / 2);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      float mv = broadcast(m[i], 4 * j + lane % 4);
      if (j < 4) s[i] = fmaf(-state_col, mv, s[i]);
      u[i] = fmaf(-uv, mv, u[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < 2; i++) {
    float b = broadcast(beta, (c + i) * 4);
    s[i] *= b;
    u[i] *= b;
  }
  uint4 coeff_hi = make_uint4(pack(s[0], s[1]), 0, pack(u[0], u[1]), 0);
  uint4 coeff_lo = make_uint4(low(s[0], s[1], coeff_hi.x), 0, low(u[0], u[1], coeff_hi.z), 0);

  __syncwarp();
  // Once the basis is in registers, reuse its storage for scratch and V.
  U* values_smem = sm + Scratch;
#pragma unroll
  for (int q = 0; q < 8 / Rows; q++) {
    int t = lane / Lanes + q * Rows;
    *reinterpret_cast<uint4*>(values_smem + t * LD + x) = vreg[q];
  }
  __syncwarp();
// One outstanding AIU group. Load all 16x64 panels into registers
// before the next state read overwrites the shared slot.
#pragma unroll 1
  for (int ofs = 0; ofs < Tiles; ofs++) {
    int val = ofs * 16 + r;
    asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    uint4 state[Tiles];
    float y[8] = {};
#pragma unroll
    for (int z = 0; z < Tiles; z++) {
      read_fragment<false>(shared_address(slot) / 16 + (z / 4) * 128 + (z % 4) * 2, state[z]);
    }
    // AIU may overwrite the same slot as soon as the copy is issued.
    // A warp fence alone is insufficient on PPU 1.5, even in a one-warp CTA.
    __syncthreads();
    if (ofs + 1 < Tiles) stage<D>(slot, pool + (ofs + 1) * 16 * D, page >= 0);
    unsigned values[2];
    asm volatile(
        "ppu.tc02.ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0,%1}, [%2];"
        : "=r"(values[0]), "=r"(values[1])
        : "r"(shared_address(values_smem + (lane & 7) * LD + ofs * 16 + 8 * ((lane >> 3) & 1)))
        : "memory");
#pragma unroll
    for (int z = 0; z < Tiles; z++) mma(y, state[z], as_rhs(basis[z]));
    float delta[4];
#pragma unroll
    for (int i = 0; i < 2; i++) {
#pragma unroll
      for (int l = 0; l < 2; l++) {
        float value = fp(U(values[l] >> (i * 16)));
        delta[2 * l + i] = value - mul(y[2 * l + i] * f[i], p[i]);
      }
    }
    uint4 delta_hi = make_uint4(pack(delta[0], delta[1]), pack(delta[2], delta[3]), 0, 0);
    uint4 delta_lo =
        make_uint4(low(delta[0], delta[1], delta_hi.x), low(delta[2], delta[3], delta_hi.y), 0, 0);
    // Preserve the three MMA rounding points of the BF16 residual expansion.
    float terms[8] = {};
    mma(terms, delta_hi, coeff_lo);
    mma(terms, delta_lo, coeff_hi);
    mma(terms, delta_hi, coeff_hi);
    U* output_smem = store + StateScratch;
    if (c < 4) {
#pragma unroll
      for (int i = 0; i < 2; i++) {
#pragma unroll
        for (int l = 0; l < 2; l++) {
          int j = 4 + 2 * l + i;
          output_smem[(c + i) * 16 + r + 8 * l] = bf(terms[j] + mul(y[j] * fq[i], pq[i]));
        }
      }
    }
    __syncwarp();
    put(a.out + ((int64_t(row) * 4 + lane / 8) * a.V + hv) * D + val - r + 2 * (lane % 8),
        get(output_smem + 2 * lane));
    if (count) {
      float up[4];
#pragma unroll
      for (int i = 0; i < 4; i++) up[i] = c < 4 ? terms[i] * f[i % 2] : 0.f;
      uint4 update_hi = make_uint4(pack(up[0], up[1]), pack(up[2], up[3]), 0, 0);
      uint4 update_lo =
          make_uint4(low(up[0], up[1], update_hi.x), low(up[2], up[3], update_hi.y), 0, 0);
      float state_acc[Tiles][8];
#pragma unroll
      for (int z = 0; z < Tiles; z++) {
#pragma unroll
        for (int i = 0; i < 8; i++)
          state_acc[z][i] = old_decay * fp(reinterpret_cast<U*>(&state[z])[i]);
        mma(state_acc[z], update_hi, keys_t[z]);
      }
      // Convert the warp fragments to contiguous 16-byte stores via shared
      // memory. XOR both indices identically to reduce bank conflicts.
      uint4 buf[2];
#pragma unroll
      for (int z = 0; z < Tiles; z++) {
        float (&w)[8] = state_acc[z];
        mma(w, update_lo, keys_t[z]);
#pragma unroll
        for (int l = 0; l < 2; l++) {
          unsigned p = pack(w[2 * l], w[2 * l + 1]), q = pack(w[4 + 2 * l], w[5 + 2 * l]);
          if (z % 2 == 0) {
            buf[l].x = p;
            buf[l].y = q;
          } else {
            buf[l].z = p;
            buf[l].w = q;
          }
        }
        if (z % 2) {
          int i = lane;
          int j = (lane & 7) * 4 + (lane >> 3);
          i ^= i >> 3;
          j ^= j >> 3;
#pragma unroll
          for (int l = 0; l < 2; l++) {
            *reinterpret_cast<uint4*>(store + ((z / 2) % 2 * 2 + l) * 256 + i * 8) = buf[l];
          }
          if ((z / 2 + 1) % 2 == 0) {
            __syncwarp();
#pragma unroll
            for (int k = 0; k < 4; k++) {
              uint4 v = ldm(store + k * 256 + j * 8);
              int rx = r + 8 * (k & 1);
              int cx = (z / 2 - 1 + k / 2) * 32 + (lane & 3) * 8;
              *reinterpret_cast<uint4*>(pool + (ofs * 16 + rx) * D + cx) = v;
            }
            __syncwarp();
          }
        }
      }
    }
  }
}
}  // namespace

extern "C" int gdn_verify(const Args* args, void* stream, int dim) {
  const dim3 grid(1, args->V, args->rows);
  const auto s = static_cast<hggcStream_t>(stream);
  if (dim == 64)
    verify<64><<<grid, 32, 0, s>>>(*args);
  else if (dim == 128)
    verify<128><<<grid, 32, 0, s>>>(*args);
  else
    return -1;
  return int(hggcGetLastError());
}

extern "C" int gdn_residency(int dim) {
  int active = 0;
  if (dim != 64 && dim != 128) return 0;
  const auto kernel = dim == 64 ? verify<64> : verify<128>;
  if (hggcOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, 32, 0) != hggcSuccess)
    return 0;
  return active;
}

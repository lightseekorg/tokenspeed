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

using Int32 = int;
using Uint32 = unsigned int;
using Uint8 = unsigned char;
using Int64 = long long;
using Uint64 = unsigned long long;
using Size = decltype(sizeof(0));

Int32 CheckedInt32(Int64 value);
void acceptInt32(Int32 value);
void acceptUint32(Uint32 value);

template <typename T>
Int32 narrowReturn(T value) {
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    return value;
}
template Int32 narrowReturn<Int64>(Int64);

#define ASSIGN_NARROW(dst, src) ((dst) = (src))

void examples(Int64 s64, Uint64 u64, Size sz, Int32 s32, Uint32 u32, Uint8 b8, bool flag) {
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    Int32 from_s64 = s64;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    Int32 from_sz = sz;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    Uint32 from_u64 = u64;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    Uint8 from_s64_byte = s64;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    acceptInt32(s64);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    acceptUint32(sz);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    from_s64 += s64;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    from_u64 -= u64;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    from_s64 *= s64;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    s32 += 1LL;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    s32 *= 2LL;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    s32 &= u64;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    s32 &= s64;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    s32 %= u64;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    ASSIGN_NARROW(from_s64, s64);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    Int32 overflow_signed_const = 3000000000LL;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    Int32 overflow_unsigned_const = 2147483648ULL;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    Int32 overflow_u64_max = ~0ULL;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-implicit-narrowing]
    Uint32 negative_const = -1LL;
    (void)(from_s64 + from_sz + from_u64 + from_s64_byte + overflow_signed_const + overflow_unsigned_const +
           overflow_u64_max + negative_const);

    // Safe: explicit conversions, CheckedInt32, in-range constants, same-width, or <= 32-bit promotions.
    Int32 checked = CheckedInt32(s64);
    Int32 explicit_static = static_cast<Int32>(s64);
    Int32 explicit_func = Int32(s64);
    Int32 explicit_c = (Int32)s64;
    Uint32 explicit_u = static_cast<Uint32>(sz);
    Int32 const_fit = 42LL;
    Int32 const_u_fit = 2147483647ULL;
    Uint32 const_u32_fit = 4000000000ULL;
    Int32 same_width_s = u32;
    Uint32 same_width_u = s32;
    Uint8 promoted_byte = flag ? b8 : 0;
    u32 &= u64;
    u32 &= s64;
    u32 %= u64;
    u32 %= s64;
    s32 %= s64;
    (void)(checked + explicit_static + explicit_func + explicit_c + explicit_u + const_fit + const_u_fit +
           const_u32_fit + same_width_s + same_width_u + promoted_byte + s32 + u32);
}

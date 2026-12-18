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
using Uint16 = unsigned short;
using Int64 = long long;
using Uint64 = unsigned long long;
using Size = decltype(sizeof(0));
using PtrDiff = decltype(static_cast<const int*>(nullptr) - static_cast<const int*>(nullptr));

Int32 CheckedInt32(Int64 value);

struct Buffer {
    int operator[](Size index) const;
};

template <typename T>
Int64 multiplyAndWiden(T a, T b) {
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    return a * b;
}
template Int64 multiplyAndWiden<Int32>(Int32, Int32);

template <typename T>
const T* offsetPointer(const T* p, Int32 row, Int32 stride) {
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    return p + row * stride;
}
template const int* offsetPointer<int>(const int*, Int32, Int32);

#define WIDE_PRODUCT(a, b) (static_cast<Int64>((a) * (b)))

void examples(Int32 a, Int32 b, Int32 c, Uint32 u1, Uint32 u2, Uint16 h1, Uint16 h2, bool flag, const int* ptr,
              const Buffer& buf) {
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)static_cast<Int64>(a * b);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)Int64(a * b);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)Int64{a * b};
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)(Int64)(a * b);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)static_cast<Size>(a * b);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)static_cast<Uint64>(u1 * u2);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    Int64 assigned = a * b;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    assigned += a * b;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)CheckedInt32(a * b);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)(Int64{c} + 2 * (b - 1));
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)static_cast<Int64>(a * b + c);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)CheckedInt32(a * b - c);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)CheckedInt32((u1 * u2) / 1024u);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)static_cast<Int64>((a * b) / c);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)static_cast<Int64>(a / (b * c));
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)CheckedInt32((u1 * u2) % 1024u);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)static_cast<Int64>((a * b) % c);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)CheckedInt32((u1 * u2) >> 10);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)static_cast<Int64>((a * b) >> 10);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)static_cast<Int64>((a * b) << 2);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    Int64 negated = -(a * b);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    Int64 branch = flag ? a * b : c;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)(Int64{a} * (b * c));
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)static_cast<Int64>(h1 * h2);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)(ptr + a * b);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)(a * b + ptr);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    ptr += a * b;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)ptr[a * b];
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)buf[a * b];
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-widen-before-multiply]
    (void)WIDE_PRODUCT(a, b);
    (void)(assigned + negated + branch);

    // Safe: a factor is widened before multiplying, stays 32-bit, or is constant.
    constexpr Int32 kRows = 64;
    constexpr Int32 kCols = 1024;
    (void)(static_cast<Int64>(a) * b);
    (void)(Int64{a} * b);
    (void)(a * Int64{b});
    (void)(Size{u1} * u2);
    (void)(Int64{c} + Int64{2} * (b - 1));
    (void)CheckedInt32(Int64{a} * b - c);
    (void)CheckedInt32((Uint64{u1} * u2) / 1024u);
    (void)static_cast<Int64>((Int64{a} * b) / c);
    (void)static_cast<Int64>(a / (Int64{b} * c));
    (void)CheckedInt32((Uint64{u1} * u2) % 1024u);
    (void)static_cast<Int64>((Int64{a} * b) % c);
    (void)CheckedInt32((Uint64{u1} * u2) >> 10);
    (void)static_cast<Int64>((Int64{a} * b) >> 10);
    (void)static_cast<Int64>((Int64{a} * b) << 2);
    (void)(ptr + static_cast<PtrDiff>(a) * b);
    (void)ptr[static_cast<Size>(a) * b];
    (void)buf[static_cast<Size>(a) * b];
    Int32 narrow_only = a * b;
    Int64 const_product = 64 * 1024;
    Int64 constexpr_product = kRows * kCols;
    (void)(ptr + 2 * 4);
    double as_double = a * b;
    (void)(narrow_only + const_product + constexpr_product + as_double);
}

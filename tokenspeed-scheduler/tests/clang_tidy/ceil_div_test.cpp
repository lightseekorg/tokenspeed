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

using Wide = long long;
using Size = decltype(sizeof(0));
struct Geometry {
    int page_size;
    int BlockGranularity() const noexcept { return page_size; }
};

struct Store {
    const Geometry& operator[](int i) const { return items[i]; }
    Geometry& at(int i) { return items[i]; }
    int PrefixGranularity() const noexcept { return items[0].page_size; }
    Geometry items[2];
};

namespace tokenspeed {
int CeilDiv(int n, int d) {
    return (n + d - 1) / d;
}
}  // namespace tokenspeed

template <typename T>
T divide(T n, T d) {
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    return (n + d - 1) / d;
}
template int divide<int>(int, int);

int freeDivisor(int x);

template <int N>
[[gnu::const]] int count(int n);

#define ROUND_UP(n, d) (((n) + (d) - 1) / (d))

void examples(int n, int d, int k, int shift, int a, int b, unsigned u, Size sn, Size sd, Geometry* cfg,
              Geometry* other, Store& store, volatile int& vol) {
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((n + d - 1) / d);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((d + n - 1u) / d);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((n + (d - 1)) / d);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((static_cast<Wide>(n) + cfg->page_size - 1) / cfg->page_size);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)(((n + (1 << shift)) - 1) / (1 << shift));
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((count<1 << 3>(n) + d - 1) / d);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((n + static_cast<Wide>(cfg->page_size) * k - 1) / (cfg->page_size * k));
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((n + Wide(a < b ? a : b) * k - 1) / ((a < b ? a : b) * k));
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)ROUND_UP(n, d);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((n + Wide(a << shift) * k - 1) / ((a << shift) * k));
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((n + Wide(count<1 <= 3>(n) + b) * k - 1) / ((count<1 <= 3>(n) + b) * k));
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)(((d - 1) + (k - 1)) / d);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((d - 1 + k - 1) / d);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((n + d - 1) / Wide{d});
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((n + store.PrefixGranularity() - 1) / store.PrefixGranularity());
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((n + store[k].BlockGranularity() - 1) / store[k].BlockGranularity());
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((n + store.at(k).BlockGranularity() - 1) / store.at(k).BlockGranularity());
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((static_cast<Wide>(n) + cfg->BlockGranularity() - 1) / cfg->BlockGranularity());
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((n + freeDivisor(k) - 1) / freeDivisor(k));
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((sn + sd - Size{1}) / sd);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((sn + sd - static_cast<Size>(1)) / sd);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-ceil-div]
    (void)((sn + (sd - Size{1})) / sd);

    constexpr int kConst = 4;
    constexpr bool kExcludeEnd = true;
    (void)((n + d - kExcludeEnd) / d);
    (void)((sn + sd - Size{2}) / sd);
    (void)((n + k - 1) / d);
    (void)((Wide(n) + static_cast<int>(u) - 1) / u);
    (void)((Wide(n) + static_cast<unsigned>(d) - 1) / d);
    (void)((n + kConst - 1) / unsigned{kConst});
    (void)((n + Wide{static_cast<unsigned char>(d)} - 1) / d);
    (void)((n + vol - 1) / vol);
    (void)((n + ++d - 1) / ++d);
    (void)((n + d - 1) / (d + 1));
    (void)((d - 1 - k) / d);
    (void)((n + d - 1) / k / d);
    (void)((n + d - 1) / static_cast<double>(d));
    (void)((n + static_cast<unsigned char>(d) - 1) / d);
    (void)((n + cfg->page_size - 1) / other->page_size);
    (void)((n + (d - 1)) / (d - 1));
    (void)(((d - 1) + n) / (d - 1));
    (void)((n + Wide(a < b ? a : b) * k - 1) / (a < b ? a : b * k));
    (void)((n + Wide(a << shift) * k - 1) / (a << (shift * k)));
    (void)(n / d + (n % d != 0));
}

double weighted(double n, double d) {
    return (n + d - 1) / d;
}

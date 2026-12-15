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
struct Geometry {
    int page_size;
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

int nextDivisor();

template <int N>
[[gnu::const]] int count(int n);

#define ROUND_UP(n, d) (((n) + (d) - 1) / (d))

void examples(int n, int d, int k, int shift, int a, int b, unsigned u, Geometry* cfg, Geometry* other) {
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

    constexpr int kConst = 4;
    (void)((n + k - 1) / d);
    (void)((Wide(n) + static_cast<int>(u) - 1) / u);
    (void)((Wide(n) + static_cast<unsigned>(d) - 1) / d);
    (void)((n + kConst - 1) / unsigned{kConst});
    (void)((n + Wide{static_cast<unsigned char>(d)} - 1) / d);
    (void)((n + nextDivisor() - 1) / nextDivisor());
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

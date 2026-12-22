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

using Size = decltype(sizeof(0));
using SSize = long long;

namespace std {

template <typename T, typename Alloc = void>
struct vector {
    void reserve(Size n);
    Size size() const noexcept;
    Size capacity() const noexcept;
    T& operator[](Size i);
    const T& operator[](Size i) const;
    T& at(Size i);
    const T& at(Size i) const;
};

template <typename CharT, typename Traits = void, typename Alloc = void>
struct basic_string {
    void reserve(Size n);
    Size size() const noexcept;
    Size length() const noexcept;
    Size capacity() const noexcept;
};

using string = basic_string<char>;

template <typename Key, typename Hash = void, typename Equal = void, typename Alloc = void>
struct unordered_set {
    void reserve(Size n);
    Size size() const noexcept;
};

template <typename Key, typename T, typename Hash = void, typename Equal = void, typename Alloc = void>
struct unordered_map {
    void reserve(Size n);
    Size size() const noexcept;
};

template <typename T>
struct unique_ptr {
    T* operator->() const noexcept;
    T& operator*() const noexcept;
};

template <typename C>
Size size(const C& c) noexcept {
    return c.size();
}

template <typename C>
SSize ssize(const C& c) noexcept {
    return static_cast<SSize>(c.size());
}

template <typename T>
const T& max(const T& a, const T& b) noexcept {
    return a < b ? b : a;
}

template <typename T>
T bit_ceil(T x) noexcept {
    return x;
}

namespace pmr {
struct polymorphic_allocator {};
template <typename T>
using vector = ::std::vector<T, polymorphic_allocator>;
using string = ::std::basic_string<char, void, polymorphic_allocator>;
}  // namespace pmr

namespace ranges {
struct SizeFn {
    template <typename C>
    Size operator()(const C& c) const noexcept {
        return c.size();
    }
};
inline constexpr SizeFn size{};
}  // namespace ranges

}  // namespace std

struct FlatHashSet {
    void reserve(Size n);
    Size size() const noexcept;
};

struct BlockTable {
    std::vector<int> blocks_;
    void reserve(Size slots);
};

struct Holder {
    std::vector<int> items;
    std::vector<int>& vec() { return items; }
    const std::vector<int>& vec() const { return items; }

    void growMember(Size extra) {
        // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
        items.reserve(items.size() + extra);
        // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
        this->items.reserve(items.size() + 1);
        // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
        items.reserve(this->items.size() + extra);
    }
};

template <typename T>
void templateGrow(std::vector<T>& v, Size extra) {
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(v.size() + extra);
}
template void templateGrow<int>(std::vector<int>&, Size);

#define RESERVE_MORE(vec, n) (vec).reserve((vec).size() + (n))

using IntVec = std::vector<int>;

void positives(std::vector<int>& v, std::pmr::vector<int>& pmr_v, IntVec& alias_v, std::string& s,
               std::pmr::string& pmr_s, std::vector<int>* ptr, std::unique_ptr<std::vector<int>>& uptr,
               std::vector<std::vector<int>>& nested, Holder& holder, Size n, Size m, Size i) {
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(v.size() + 1);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(n + v.size());
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(v.size() + n + m);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(v.size() + n - m);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(v.size() - m + n);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(v.capacity() + n);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(std::size(v) + n);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(static_cast<Size>(std::ssize(v) + static_cast<SSize>(n)));
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(std::ranges::size(v) + n);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(Size{v.size() + n});

    const Size needed = v.size() + n;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(needed);

    const Size base = v.size();
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(base + n);

    const Size brace_needed{v.size() + n};
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(brace_needed);

    const Size brace_base{v.size()};
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(brace_base + n);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(v.size() - (1 - 2));
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    v.reserve(static_cast<Size>(std::ssize(v) - (1 - 2)));

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    pmr_v.reserve(pmr_v.size() + n);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    alias_v.reserve(alias_v.size() + n);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    s.reserve(s.size() + n);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    s.reserve(s.length() + n);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    pmr_s.reserve(pmr_s.length() + n);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    ptr->reserve(ptr->size() + n);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    (*ptr).reserve(ptr->size() + n);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    ptr->reserve((*ptr).size() + n);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    uptr->reserve(uptr->size() + n);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    uptr->reserve((*uptr).size() + n);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    nested[i].reserve(nested[i].size() + n);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    nested.at(i).reserve(nested.at(i).size() + n);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    holder.vec().reserve(holder.vec().size() + n);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-incremental-reserve]
    RESERVE_MORE(v, n);
}

void negatives(std::vector<int>& v, const std::vector<int>& other, std::string& s, const std::string& other_s,
               std::unordered_set<int>& uset, std::unordered_map<int, int>& umap, FlatHashSet& flat_set,
               BlockTable& table, std::vector<std::vector<int>>& nested, Holder& h1, Holder& h2, Size n, Size i, Size j,
               volatile Size& vol) {
    // Different containers or plain counts.
    v.reserve(n);
    v.reserve(other.size() + n);
    v.reserve(other.size() + 1);
    s.reserve(other_s.size() + n);
    nested[i].reserve(nested[j].size() + n);
    h1.items.reserve(h2.items.size() + n);
    h1.vec().reserve(h2.vec().size() + n);

    // Non-positive or no-op reserve relative to current size.
    v.reserve(v.size());
    v.reserve(v.size() + 0);
    v.reserve(v.size() - n);
    v.reserve(n - v.size());
    constexpr Size zero_padding = alignof(char) - 1;
    v.reserve(v.size() + zero_padding);
    const Size brace_zero{alignof(char) - 1};
    v.reserve(v.size() + brace_zero);
    v.reserve(v.size() + (alignof(char) - 1));
    v.reserve(v.size() + 1 - 1);
    v.reserve(v.size() + 1 - 2);

    // Geometric growth patterns.
    v.reserve(v.size() * 2);
    v.reserve(2 * v.capacity());
    v.reserve(2 * v.size() + n);
    v.reserve(v.size() + v.size());
    v.reserve(v.size() + v.size() / 2);
    v.reserve(v.capacity() + (v.capacity() >> 1));
    v.reserve(std::max(v.size() + n, 2 * v.size()));
    v.reserve(std::max(v.size() + n, 2 * v.capacity()));
    v.reserve(std::bit_ceil(v.size() + n));
    v.reserve(v.capacity() * 2 > v.size() + n ? v.capacity() * 2 : v.size() + n);

    const Size cur = v.size();
    v.reserve(cur + cur);

    const Size half = v.size() / 2;
    v.reserve(v.size() + half);

    // Non-const local holding a geometric growth amount is not flagged.
    Size growth = v.size() / 2;
    v.reserve(v.size() + growth);
    Size max_growth = std::max(n, v.size());
    v.reserve(v.size() + max_growth);
    Size brace_growth{v.size() / 2};
    v.reserve(v.size() + brace_growth);

    const Size needed = v.size() + n;
    if (needed > v.capacity()) {
        v.reserve(std::max(needed, 2 * v.capacity()));
    }

    // Reassignable non-const local is not traced through its initializer.
    Size cap = v.size() + n;
    cap = std::max(cap, 2 * v.capacity());
    v.reserve(cap);

    // Side-effecting or volatile receiver expressions are skipped.
    nested[i++].reserve(nested[i++].size() + n);
    nested[vol].reserve(nested[vol].size() + n);

    // Hash containers and custom wrappers have their own growth policies.
    uset.reserve(uset.size() + n);
    umap.reserve(umap.size() + n);
    flat_set.reserve(flat_set.size() + n);
    table.reserve(table.blocks_.size() + n);
}

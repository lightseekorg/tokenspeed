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

namespace std {

template <typename T>
struct vector {
    T* begin() const;
    T* end() const;
};

template <typename T, decltype(sizeof(0)) N>
struct array {
    T data[N];
    T* begin();
    T* end();
    const T* begin() const;
    const T* end() const;
};

template <typename Key, typename T, typename Hash = void, typename Equal = void, typename Alloc = void>
struct unordered_map {
    struct value_type {
        using second_type = T;
        Key first;
        T second;
    };
    using const_iterator = const value_type*;
    value_type* begin();
    value_type* end();
    const value_type* begin() const;
    const value_type* end() const;
    const value_type* cbegin() const;
    const value_type* cend() const;
    value_type* find(const Key&) const;
    bool contains(const Key&) const;
    void erase(const Key&);
};

template <typename Key, typename Hash = void, typename Equal = void, typename Alloc = void>
struct unordered_set {
    using const_iterator = const Key*;
    Key* begin();
    Key* end();
    const Key* begin() const;
    const Key* end() const;
    const Key* cbegin() const;
    const Key* cend() const;
    const Key* find(const Key&) const;
    bool contains(const Key&) const;
    void insert(const Key&);
};

template <typename Key, typename T, typename Hash = void, typename Equal = void, typename Alloc = void>
struct unordered_multimap {
    struct value_type {
        Key first;
        T second;
    };
    using const_iterator = const value_type*;
    value_type* begin();
    value_type* end();
    const value_type* begin() const;
    const value_type* end() const;
};

template <typename Key, typename Hash = void, typename Equal = void, typename Alloc = void>
struct unordered_multiset {
    using const_iterator = const Key*;
    Key* begin();
    Key* end();
    const Key* begin() const;
    const Key* end() const;
};

namespace pmr {
struct polymorphic_allocator {};
template <typename Key, typename T, typename Hash = void, typename Equal = void>
using unordered_map = ::std::unordered_map<Key, T, Hash, Equal, polymorphic_allocator>;
template <typename Key, typename Hash = void, typename Equal = void>
using unordered_set = ::std::unordered_set<Key, Hash, Equal, polymorphic_allocator>;
}  // namespace pmr

template <typename Container>
typename Container::const_iterator begin(const Container& c);

template <typename Container>
typename Container::const_iterator cbegin(const Container& c);

namespace ranges {
template <typename R>
struct ref_view {};

template <typename T>
struct single_view {};

template <typename V>
struct take_view {};

template <typename V>
struct join_view {};

template <typename V, typename P>
struct split_view {};

template <typename... Views>
struct zip_view {};

template <typename T, typename U>
struct is_same {
    static constexpr bool value = false;
};
template <typename T>
struct is_same<T, T> {
    static constexpr bool value = true;
};
template <bool B, typename T, typename F>
struct conditional {
    using type = T;
};
template <typename T, typename F>
struct conditional<false, T, F> {
    using type = F;
};

template <typename R, typename = void>
struct range_elem;
template <typename R>
struct range_elem<R, decltype((void)sizeof(typename decltype(static_cast<const R*>(nullptr)->begin())::value_type))> {
    using type = typename decltype(static_cast<const R*>(nullptr)->begin())::value_type;
};
template <typename T>
struct range_elem<vector<T>> {
    using type = T;
};
template <typename T, decltype(sizeof(0)) N>
struct range_elem<array<T, N>> {
    using type = T;
};
template <typename Key, typename Hash, typename Equal, typename Alloc>
struct range_elem<unordered_set<Key, Hash, Equal, Alloc>> {
    using type = Key;
};
template <typename Key, typename T, typename Hash, typename Equal, typename Alloc>
struct range_elem<unordered_map<Key, T, Hash, Equal, Alloc>> {
    using type = typename unordered_map<Key, T, Hash, Equal, Alloc>::value_type;
};
template <typename V>
struct range_elem<ref_view<V>> {
    using type = typename range_elem<V>::type;
};
template <typename V>
struct range_elem<take_view<V>> {
    using type = typename range_elem<V>::type;
};
template <typename V>
struct range_elem<join_view<V>> {
    using type = typename range_elem<typename range_elem<V>::type>::type;
};

template <typename V, decltype(sizeof(0)) N>
struct elements_view {};
template <typename V>
struct elements_view<V, 1> {
    using value_type = typename range_elem<V>::type::second_type;
};
template <typename V>
struct range_elem<elements_view<V, 1>> {
    using type = typename range_elem<V>::type::second_type;
};

struct for_each_fn {
    template <typename Range, typename Fn>
    void operator()(const Range&, Fn) const {}
};
inline constexpr for_each_fn for_each{};

struct empty_fn {
    template <typename Range>
    bool operator()(const Range&) const;
};
inline constexpr empty_fn empty{};

struct equal_fn {
    template <typename Range1, typename Range2>
    bool operator()(const Range1&, const Range2&) const;
};
inline constexpr equal_fn equal{};

struct swap_fn {
    template <typename Range>
    void operator()(Range&, Range&) const;
};
inline constexpr swap_fn swap{};

struct distance_fn {
    template <typename Range>
    long operator()(const Range&) const;
};
inline constexpr distance_fn distance{};

struct fill_fn {
    template <typename Range, typename T>
    void operator()(Range&, const T&) const;
};
inline constexpr fill_fn fill{};

struct find_fn {
    template <typename Range, typename T>
    void operator()(const Range&, const T&) const;
};
inline constexpr find_fn find{};

struct size_fn {
    template <typename Range>
    decltype(sizeof(0)) operator()(const Range&) const;
};
inline constexpr size_fn size{};

struct less {};

struct min_fn {
    template <typename T, typename Comp = less, typename Proj = int>
    const T& operator()(const T&, const T&, Comp = {}, Proj = {}) const;

    template <typename Range, typename Proj = int>
    int operator()(const Range&, less = {}, Proj = {}) const;
};
inline constexpr min_fn min{};

namespace views {
struct adaptor_closure {
    template <typename Range>
    vector<int> operator()(const Range&) const;
};

template <typename Range>
vector<int> operator|(const Range&, const adaptor_closure&);

adaptor_closure operator|(const adaptor_closure&, const adaptor_closure&);

template <typename Pattern>
struct split_closure : adaptor_closure {};

template <typename Range, typename Pattern>
auto operator|(const Range&, const split_closure<Pattern>&)
    -> split_view<ref_view<Range>, typename conditional<is_same<typename range_elem<Range>::type, Pattern>::value,
                                                        single_view<Pattern>, ref_view<Pattern>>::type>;

template <typename A, typename B>
struct composed_closure : adaptor_closure {};

struct join_fn : adaptor_closure {
    template <typename Range>
    join_view<ref_view<Range>> operator()(const Range&) const;
};
inline constexpr join_fn join{};

template <typename Range>
join_view<ref_view<Range>> operator|(const Range&, const join_fn&);

template <typename Pattern>
composed_closure<join_fn, split_closure<Pattern>> operator|(const join_fn&, const split_closure<Pattern>&);

template <typename Range, typename Pattern>
auto operator|(const Range&, const composed_closure<join_fn, split_closure<Pattern>>&)
    -> split_view<join_view<ref_view<Range>>,
                  typename conditional<is_same<typename range_elem<join_view<ref_view<Range>>>::type, Pattern>::value,
                                       single_view<Pattern>, ref_view<Pattern>>::type>;

struct keys_fn : adaptor_closure {
    using adaptor_closure::operator();
};
inline constexpr keys_fn keys{};

struct values_fn : adaptor_closure {
    template <typename Range>
    elements_view<ref_view<Range>, 1> operator()(const Range&) const;
};
inline constexpr values_fn values{};

struct take_fn {
    template <typename Range>
    take_view<ref_view<Range>> operator()(const Range&, int) const;
    adaptor_closure operator()(int) const;
};
inline constexpr take_fn take{};

struct zip_fn {
    template <typename... Ranges>
    zip_view<ref_view<Ranges>...> operator()(const Ranges&...) const;
};
inline constexpr zip_fn zip{};

struct split_fn {
    template <typename Range, typename Pattern>
    auto operator()(const Range&, const Pattern&) const
        -> split_view<ref_view<Range>, typename conditional<is_same<typename range_elem<Range>::type, Pattern>::value,
                                                            single_view<Pattern>, ref_view<Pattern>>::type>;
    template <typename Pattern>
    split_closure<Pattern> operator()(const Pattern&) const;
};
inline constexpr split_fn split{};

struct lazy_split_fn {
    template <typename Range, typename Pattern>
    vector<int> operator()(const Range&, const Pattern&) const;
    template <typename Pattern>
    adaptor_closure operator()(const Pattern&) const;
};
inline constexpr lazy_split_fn lazy_split{};

struct join_with_fn {
    template <typename Range, typename Pattern>
    vector<int> operator()(const Range&, const Pattern&) const;
    template <typename Pattern>
    adaptor_closure operator()(const Pattern&) const;
};
inline constexpr join_with_fn join_with{};
}  // namespace views
}  // namespace ranges

namespace views = ranges::views;

// Simulates libc++ adaptor closures declared in std:: outside std::ranges::.
inline namespace __libcpp_abi {
struct external_take_closure {
    template <typename Range>
    ranges::take_view<ranges::ref_view<Range>> operator()(const Range&) const;
};

template <typename Range>
ranges::take_view<ranges::ref_view<Range>> operator|(const Range&, const external_take_closure&);

struct external_take_fn {
    external_take_closure operator()(int) const;
};
inline constexpr external_take_fn external_take{};

template <typename Pattern>
struct external_split_closure {
    template <typename Range>
    auto operator()(const Range&) const
        -> ranges::split_view<
            ranges::ref_view<Range>,
            typename ranges::conditional<ranges::is_same<typename ranges::range_elem<Range>::type, Pattern>::value,
                                         ranges::single_view<Pattern>, ranges::ref_view<Pattern>>::type>;
};

template <typename Range, typename Pattern>
auto operator|(const Range&, const external_split_closure<Pattern>&)
    -> ranges::split_view<
        ranges::ref_view<Range>,
        typename ranges::conditional<ranges::is_same<typename ranges::range_elem<Range>::type, Pattern>::value,
                                     ranges::single_view<Pattern>, ranges::ref_view<Pattern>>::type>;

struct external_split_fn {
    template <typename Pattern>
    external_split_closure<Pattern> operator()(const Pattern&) const;
};
inline constexpr external_split_fn external_split{};
}  // namespace __libcpp_abi

}  // namespace std

std::__libcpp_abi::external_take_closure makeTakeAdaptor();

struct Node {
    int id;
};

std::__libcpp_abi::external_split_closure<std::unordered_set<Node*>> makePtrSplitAdaptor();

using NestedNodeMap = std::unordered_map<const Node*, std::vector<int>>;

struct Holder {
    std::unordered_map<const Node*, int> member_map;
};

template <typename T>
struct BaseIterator {
    using value_type = T;
};

template <typename T>
struct InheritedIterator : BaseIterator<T> {};

template <typename T>
struct SubrangeView {
    explicit SubrangeView(int);
    InheritedIterator<T> current;
    InheritedIterator<T> begin() const;
    InheritedIterator<T> end() const;
};

template <typename T>
int sumPointerSet(const std::unordered_set<T*>& nodes) {
    int total = 0;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    for (T* node : nodes) {
        total += node->id;
    }
    return total;
}
template int sumPointerSet<const Node>(const std::unordered_set<const Node*>&);

std::vector<int> makeRange(const Node* const* first, const Node* const* last);

void examples(std::unordered_map<const Node*, int>& ptr_map, std::unordered_set<Node*>& ptr_set,
              std::unordered_multimap<const Node*, int>& ptr_multimap, std::unordered_multiset<Node*>& ptr_multiset,
              std::pmr::unordered_map<const Node*, int>& pmr_map, NestedNodeMap& aliased_map,
              std::array<std::unordered_set<const Node*>, 4>& levels, Holder& holder, const Holder* holder_ptr,
              const std::unordered_set<const Node*>* set_ptr, std::unordered_map<int, Node*>& value_ptr_map,
              std::unordered_set<int>& int_set, const std::vector<Node*>& ordered_ptrs, const Node* key) {
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    for (const auto& entry : ptr_map) {
        (void)entry;
    }

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    for (Node* node : ptr_set) {
        (void)node;
    }

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    for (const auto& entry : ptr_multimap) {
        (void)entry;
    }

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    for (Node* node : ptr_multiset) {
        (void)node;
    }

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    for (const auto& entry : pmr_map) {
        (void)entry;
    }

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    for (const auto& entry : aliased_map) {
        (void)entry;
    }

    for (auto& level : levels) {
        // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
        for (const Node* node : level) {
            (void)node;
        }
    }

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    for (const auto& entry : holder.member_map) {
        (void)entry;
    }

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    for (const auto& entry : holder_ptr->member_map) {
        (void)entry;
    }

    // Explicit iterator acquisition, including inside a range-for initializer.
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    for (auto it = ptr_map.begin(); it != ptr_map.end(); ++it) {
        (void)it;
    }

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)ptr_map.cbegin();

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)set_ptr->begin();

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)std::begin(ptr_set);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    for (int x : makeRange(set_ptr->begin(), set_ptr->end())) {
        (void)x;
    }

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    std::ranges::for_each(ptr_set, [](Node*) {});

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)std::views::keys(ptr_map);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)std::ranges::equal(ordered_ptrs, ptr_set);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)std::views::zip(int_set, int_set, ptr_set);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)std::views::split(ordered_ptrs, ptr_set);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)std::views::lazy_split(ordered_ptrs, ptr_set);

    const SubrangeView<Node*> subrange_ptrs(1);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)std::views::split(subrange_ptrs, ptr_set);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)std::views::lazy_split(subrange_ptrs, ptr_set);

    const std::vector<std::unordered_set<Node*>> vec_of_ptr_sets{};
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)std::views::join_with(vec_of_ptr_sets, ptr_set);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)std::views::join_with(vec_of_ptr_sets, key);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)std::views::join(levels);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(levels | std::views::join);

    // Pipe-form and locally bound standard view adaptors.
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(ptr_map | std::views::keys);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(ptr_set | std::views::take(2));

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(std::ranges::min(ptr_set, ptr_set, {}, std::ranges::size) | std::views::take(2));

    const auto& smallest_ptr_set = std::ranges::min(ptr_set, ptr_set, {}, std::ranges::size);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(smallest_ptr_set | std::views::take(2));

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(std::views::take(ordered_ptrs, 2) | std::views::split(ptr_set));

    const auto taken_ptrs = std::views::take(ordered_ptrs, 2);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(taken_ptrs | std::views::split(ptr_set));

    // A second independent pointer-unordered source must still be diagnosed even
    // when the piped-in or primary view already traverses a pointer-unordered set.
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    const auto taken_ptr_set = std::views::take(ptr_set, 2);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(taken_ptr_set | std::views::split(ptr_set));

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)std::views::split(taken_ptr_set, ptr_set);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)std::views::zip(taken_ptr_set, ptr_set);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)std::views::lazy_split(taken_ptr_set, ptr_set);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(taken_ptr_set | std::views::lazy_split(ptr_set));

    const auto& split_alias = std::views::split;
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)split_alias(ordered_ptrs, ptr_set);

    const auto first = std::views::take(1);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)first(ptr_set);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(ptr_set | first);

    const auto ptr_splitter = std::views::split(ptr_set);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)ptr_splitter(ordered_ptrs);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(ordered_ptrs | ptr_splitter);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(taken_ptr_set | ptr_splitter);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)ptr_splitter(taken_ptr_set);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(ordered_ptrs | std::views::split(ptr_set));

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(vec_of_ptr_sets | std::views::join_with(ptr_set));

    const auto composed_ptr_split = std::views::take(2) | std::views::split(ptr_set);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(ordered_ptrs | composed_ptr_split);

    const std::vector<std::vector<Node*>> nested_ordered_ptrs{};
    const auto join_then_ptr_split = std::views::join | std::views::split(ptr_set);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(nested_ordered_ptrs | join_then_ptr_split);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)std::ranges::min(ptr_set);

    // Type-first view detection (covers libc++ closures outside std::ranges and helper-returned adaptors).
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(ptr_set | std::external_take(2));

    const auto external_first = std::external_take(1);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)external_first(ptr_set);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)makeTakeAdaptor()(ptr_set);

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(ptr_set | makeTakeAdaptor());

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(taken_ptr_set | std::external_split(ptr_set));

    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(taken_ptr_set | makePtrSplitAdaptor());

    const std::unordered_map<const Node*, std::unordered_set<const Node*>> ptr_map_of_sets{};
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    const auto mapped_ptr_sets = std::views::values(ptr_map_of_sets);
    // CHECK: :[[#@LINE+1]]:{{[0-9]+}}: warning: {{.*}} [tokenspeed-pointer-unordered-iteration]
    (void)(mapped_ptr_sets | std::views::join);

    // Safe: non-pointer keys (even when mapped values are pointers), lookups/mutations,
    // non-iterating ranges CPOs, already-diagnosed view chains with no new source, or explicit NOLINT.
    (void)(taken_ptr_set | std::views::take(1));
    (void)(taken_ptr_set | std::external_take(1));
    (void)std::views::take(taken_ptr_set, 1);
    (void)std::views::zip(taken_ptr_set, ordered_ptrs);
    (void)std::views::zip(taken_ptr_set, taken_ptr_set);
    (void)(taken_ptr_set | std::views::split(ordered_ptrs));
    (void)std::views::split(taken_ptr_set, ordered_ptrs);
    for (const auto& entry : value_ptr_map) {
        (void)entry;
    }
    for (int v : int_set) {
        (void)v;
    }
    (void)std::ranges::empty(ptr_set);
    std::ranges::swap(ptr_set, ptr_set);
    (void)std::ranges::distance(ptr_set);
    const std::unordered_set<const Node*> empty_set{};
    (void)(mapped_ptr_sets | std::views::split(empty_set));
    (void)std::views::split(mapped_ptr_sets, empty_set);
    (void)(mapped_ptr_sets | std::views::lazy_split(empty_set));
    (void)std::views::lazy_split(mapped_ptr_sets, empty_set);
    std::ranges::fill(levels, empty_set);
    std::ranges::find(levels, empty_set);
    (void)std::views::split(levels, empty_set);
    (void)split_alias(levels, empty_set);
    (void)std::views::lazy_split(levels, empty_set);
    const auto empty_splitter = std::views::split(empty_set);
    (void)empty_splitter(levels);
    (void)(levels | empty_splitter);
    (void)(levels | std::views::split(empty_set));
    (void)(levels | std::views::lazy_split(empty_set));
    const auto composed_empty_split = std::views::take(2) | std::views::split(empty_set);
    (void)(levels | composed_empty_split);
    const std::vector<std::array<std::unordered_set<const Node*>, 4>> nested_levels{};
    const auto join_then_empty_split = std::views::join | std::views::split(empty_set);
    (void)(nested_levels | join_then_empty_split);
    (void)std::views::join_with(nested_levels, empty_set);
    (void)(nested_levels | std::views::join_with(empty_set));
    (void)first(int_set);
    (void)(int_set | first);
    (void)std::views::zip(ordered_ptrs, int_set);
    (void)(int_set | std::external_take(2));
    (void)external_first(int_set);
    (void)makeTakeAdaptor()(int_set);
    const SubrangeView<std::unordered_set<const Node*>> subrange_levels(1);
    (void)std::views::split(subrange_levels, empty_set);
    (void)std::views::lazy_split(subrange_levels, empty_set);
    (void)std::ranges::min(ptr_set, ptr_set, {}, std::ranges::size);
    std::ranges::for_each(int_set, [](int) {});
    if (ptr_map.find(key) != ptr_map.end() && ptr_map.contains(key)) {
        ptr_map.erase(key);
    }
    // NOLINTNEXTLINE(tokenspeed-pointer-unordered-iteration): order-independent check
    for (const auto& entry : ptr_map) {
        (void)entry;
    }
}

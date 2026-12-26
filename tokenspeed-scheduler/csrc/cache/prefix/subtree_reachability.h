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

#pragma once

// Reusable Boolean-OR subtree reachability + direct-child count primitives.
//
// For any node property Self(u) in {false, true} on a dynamic tree, maintaining
// the exact subtree sum takes O(depth) per update because addition has no
// absorbing element. When queries only need subtree emptiness, leaf detection,
// or sibling-branch exclusivity, we compress each subtree to a 1-bit Boolean OR
// paired with a direct-child count:
//
//   HasInSubtree(u) = Self(u) || (ChildCount(u) > 0)
//   ChildCount(u)   = |{ c in children(u) : HasInSubtree(c) }|
//
// Because `true` is an absorbing element for OR (`true || x == true`), upward
// propagation stops at the first ancestor that already satisfies `Self(p)` or
// holds another active child branch (`ChildCount(p) >= 2`).
//
// A Trait over NodeHandle exposes:
//   - NodeHandle Parent(NodeHandle) const
//   - bool Valid(NodeHandle) const
//   - bool Self(NodeHandle) const
//   - std::int32_t ChildCount(NodeHandle) const
//   - ChildCountChange AddChildDelta(NodeHandle, std::int32_t delta)  (mutating ops)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>

namespace tokenspeed::subtree_or {

struct ChildCountChange {
    std::int32_t old_count{0};
    std::int32_t new_count{0};
};

template <typename Trait, typename NodeHandle>
constexpr bool HasInSubtree(const Trait& trait, NodeHandle node) noexcept {
    return trait.Self(node) || trait.ChildCount(node) > 0;
}

template <typename Trait, typename NodeHandle>
constexpr bool IsLeaf(const Trait& trait, NodeHandle node) noexcept {
    return trait.ChildCount(node) == 0;
}

// True iff some direct child of `parent` other than `prev_child` has HasInSubtree == true.
template <typename Trait, typename NodeHandle>
constexpr bool HasOtherActiveChild(const Trait& trait, NodeHandle parent, NodeHandle prev_child) noexcept {
    const std::int32_t other_children = trait.ChildCount(parent) - (HasInSubtree(trait, prev_child) ? 1 : 0);
    return other_children > 0;
}

// True iff walking upward from `prev_child` to `parent` encounters neither `Self(parent)`
// nor any sibling branch with HasInSubtree == true.
template <typename Trait, typename NodeHandle>
constexpr bool CanWalkExclusiveParent(const Trait& trait, NodeHandle parent, NodeHandle prev_child) noexcept {
    return !trait.Self(parent) && !HasOtherActiveChild(trait, parent, prev_child);
}

// Applies one upward step of `delta` (+1 or -1) to `parent`, returning the resulting
// delta (+1, -1, or 0) to carry to `parent`'s own parent. Useful when fusing multiple
// OR reachability dimensions into a single parent-pointer pass for cache locality.
template <typename Trait, typename NodeHandle>
constexpr std::int32_t ApplyParentStep(Trait& trait, NodeHandle parent, std::int32_t delta) {
    if (delta == 0) return 0;
    const ChildCountChange change = trait.AddChildDelta(parent, delta);
    if (change.old_count > 0 && change.new_count > 0) return 0;
    const bool self = trait.Self(parent);
    const bool old_has = self || change.old_count > 0;
    const bool new_has = self || change.new_count > 0;
    return (new_has ? 1 : 0) - (old_has ? 1 : 0);
}

// Propagates a flip in `node`'s HasInSubtree (from `old_has` to its current value) upward
// until an ancestor absorbs the change. Invokes `on_parent_updated(parent, old_count, new_count,
// old_parent_has, new_parent_has)` for every parent whose ChildCount changed (including the
// absorbing stop node).
template <typename Trait, typename NodeHandle, typename OnParentUpdated>
void PropagateFlip(Trait& trait, NodeHandle node, bool old_has, OnParentUpdated&& on_parent_updated,
                   std::size_t max_hops = std::numeric_limits<std::size_t>::max()) {
    bool prev_has = old_has;
    bool cur_has = HasInSubtree(trait, node);
    std::size_t hops = 0;
    for (NodeHandle cur = node; cur_has != prev_has && hops < max_hops; ++hops) {
        NodeHandle parent = trait.Parent(cur);
        if (!trait.Valid(parent)) break;
        const ChildCountChange change = trait.AddChildDelta(parent, cur_has ? 1 : -1);
        const bool both_nonzero = (change.old_count > 0) && (change.new_count > 0);
        const bool parent_self = both_nonzero ? false : trait.Self(parent);
        const bool old_parent_has = both_nonzero || parent_self || change.old_count > 0;
        const bool new_parent_has = both_nonzero || parent_self || change.new_count > 0;
        on_parent_updated(parent, change.old_count, change.new_count, old_parent_has, new_parent_has);
        if (old_parent_has == new_parent_has) break;
        prev_has = old_parent_has;
        cur_has = new_parent_has;
        cur = parent;
    }
}

template <typename Trait, typename NodeHandle>
void PropagateFlip(Trait& trait, NodeHandle node, bool old_has,
                   std::size_t max_hops = std::numeric_limits<std::size_t>::max()) {
    PropagateFlip(trait, node, old_has, [](NodeHandle, std::int32_t, std::int32_t, bool, bool) {}, max_hops);
}

// Propagates attaching (`delta == +1`) or detaching (`delta == -1`) a child subtree with
// HasInSubtree(child) == true directly under `parent`.
template <typename Trait, typename NodeHandle, typename OnParentUpdated>
void PropagateChildLinkChange(Trait& trait, NodeHandle parent, std::int32_t delta, OnParentUpdated&& on_parent_updated,
                              std::size_t max_hops = std::numeric_limits<std::size_t>::max()) {
    if (!trait.Valid(parent) || delta == 0) return;
    const ChildCountChange change = trait.AddChildDelta(parent, delta);
    const bool both_nonzero = (change.old_count > 0) && (change.new_count > 0);
    const bool parent_self = both_nonzero ? false : trait.Self(parent);
    const bool old_parent_has = both_nonzero || parent_self || change.old_count > 0;
    const bool new_parent_has = both_nonzero || parent_self || change.new_count > 0;
    on_parent_updated(parent, change.old_count, change.new_count, old_parent_has, new_parent_has);
    if (old_parent_has != new_parent_has && max_hops > 0) {
        PropagateFlip(trait, parent, old_parent_has, on_parent_updated, max_hops - 1);
    }
}

template <typename Trait, typename NodeHandle>
void PropagateChildLinkChange(Trait& trait, NodeHandle parent, std::int32_t delta,
                              std::size_t max_hops = std::numeric_limits<std::size_t>::max()) {
    PropagateChildLinkChange(trait, parent, delta, [](NodeHandle, std::int32_t, std::int32_t, bool, bool) {}, max_hops);
}

// Read-only trait over an immutable pointer tree plus an optional cleared-children delta map.
// A delta entry stores how many direct children have flipped `true -> false` in the shadow view
// relative to the immutable base tree (`base_count(n) - cleared_delta[n]`).
template <typename Node, typename SelfFn, typename BaseCountFn>
class ShadowViewTrait {
public:
    using DeltaMap = std::unordered_map<const Node*, std::int32_t>;

    ShadowViewTrait(const DeltaMap* cleared_delta, SelfFn self_fn, BaseCountFn base_count_fn) noexcept
        : cleared_delta_{cleared_delta}, self_fn_{std::move(self_fn)}, base_count_fn_{std::move(base_count_fn)} {}

    const Node* Parent(const Node* node) const noexcept { return node->parent; }
    bool Valid(const Node* node) const noexcept { return node != nullptr; }
    bool Self(const Node* node) const noexcept { return self_fn_(*node); }
    std::int32_t ChildCount(const Node* node) const noexcept {
        const std::int32_t base = base_count_fn_(*node);
        if (cleared_delta_ == nullptr || cleared_delta_->empty()) return base;
        const auto it = cleared_delta_->find(node);
        const std::int32_t cleared = (it == cleared_delta_->end()) ? 0 : it->second;
        return std::max<std::int32_t>(0, base - cleared);
    }

private:
    const DeltaMap* cleared_delta_;
    SelfFn self_fn_;
    BaseCountFn base_count_fn_;
};

// Mutable trait over an immutable pointer tree plus a caller-owned cleared-children delta map.
// Supports both monotonic clearing (`delta == -1`) and reversible rollback (`delta == +1`)
// via `PropagateFlip` with a single map lookup per ancestor hop.
template <typename Node, typename SelfFn, typename BaseCountFn>
class ShadowOverlayTrait {
public:
    using DeltaMap = std::unordered_map<const Node*, std::int32_t>;

    ShadowOverlayTrait(DeltaMap& cleared_delta, SelfFn self_fn, BaseCountFn base_count_fn) noexcept
        : cleared_delta_{cleared_delta}, self_fn_{std::move(self_fn)}, base_count_fn_{std::move(base_count_fn)} {}

    const Node* Parent(const Node* node) const noexcept { return node->parent; }
    bool Valid(const Node* node) const noexcept { return node != nullptr; }
    bool Self(const Node* node) const noexcept { return self_fn_(*node); }
    std::int32_t ChildCount(const Node* node) const noexcept {
        const std::int32_t base = base_count_fn_(*node);
        if (cleared_delta_.empty()) return base;
        const auto it = cleared_delta_.find(node);
        const std::int32_t cleared = (it == cleared_delta_.end()) ? 0 : it->second;
        return std::max<std::int32_t>(0, base - cleared);
    }
    ChildCountChange AddChildDelta(const Node* node, std::int32_t delta) {
        const std::int32_t base = base_count_fn_(*node);
        std::int32_t& cleared = cleared_delta_[node];
        const std::int32_t old_count = std::max<std::int32_t>(0, base - cleared);
        cleared -= delta;
        const std::int32_t new_count = std::max<std::int32_t>(0, base - cleared);
        return {old_count, new_count};
    }

private:
    DeltaMap& cleared_delta_;
    SelfFn self_fn_;
    BaseCountFn base_count_fn_;
};

// Updates one field of a packed cleared-children shadow delta entry and returns the
// next upward delta (+1, -1, or 0), evaluating `self_fn` lazily only on 0 <-> 1 crossings.
template <typename SelfFn>
constexpr std::int32_t ApplyShadowStep(std::int32_t base, std::int32_t& cleared, std::int32_t delta,
                                       SelfFn&& self_fn) noexcept {
    if (delta == 0) return 0;
    const std::int32_t old_count = std::max<std::int32_t>(0, base - cleared);
    cleared -= delta;
    const std::int32_t new_count = std::max<std::int32_t>(0, base - cleared);
    if (old_count > 0 && new_count > 0) return 0;
    const bool self = self_fn();
    const bool old_has = self || old_count > 0;
    const bool new_has = self || new_count > 0;
    return (new_has ? 1 : 0) - (old_has ? 1 : 0);
}

// Read-only trait over an immutable pointer tree plus a packed cleared-children delta struct map.
template <typename Node, typename Entry, std::int32_t Entry::*Field, typename SelfFn, typename BaseCountFn>
class PackedShadowViewTrait {
public:
    using DeltaMap = std::unordered_map<const Node*, Entry>;

    PackedShadowViewTrait(const DeltaMap* cleared_delta, SelfFn self_fn, BaseCountFn base_count_fn) noexcept
        : cleared_delta_{cleared_delta}, self_fn_{std::move(self_fn)}, base_count_fn_{std::move(base_count_fn)} {}

    const Node* Parent(const Node* node) const noexcept { return node->parent; }
    bool Valid(const Node* node) const noexcept { return node != nullptr; }
    bool Self(const Node* node) const noexcept { return self_fn_(*node); }
    std::int32_t ChildCount(const Node* node) const noexcept {
        const std::int32_t base = base_count_fn_(*node);
        if (cleared_delta_ == nullptr || cleared_delta_->empty()) return base;
        const auto it = cleared_delta_->find(node);
        const std::int32_t cleared = (it == cleared_delta_->end()) ? 0 : (it->second.*Field);
        return std::max<std::int32_t>(0, base - cleared);
    }

private:
    const DeltaMap* cleared_delta_;
    SelfFn self_fn_;
    BaseCountFn base_count_fn_;
};

template <auto Field, typename Node, typename Entry, typename SelfFn, typename BaseCountFn>
PackedShadowViewTrait<Node, Entry, Field, SelfFn, BaseCountFn> MakePackedShadowView(
    const std::unordered_map<const Node*, Entry>* delta, SelfFn&& self_fn, BaseCountFn&& base_count_fn) noexcept {
    return {delta, std::forward<SelfFn>(self_fn), std::forward<BaseCountFn>(base_count_fn)};
}

template <typename Node, typename SelfFn, typename BaseCountFn>
ShadowViewTrait<Node, SelfFn, BaseCountFn> MakeShadowView(const std::unordered_map<const Node*, std::int32_t>* delta,
                                                          SelfFn&& self_fn, BaseCountFn&& base_count_fn) noexcept {
    return {delta, std::forward<SelfFn>(self_fn), std::forward<BaseCountFn>(base_count_fn)};
}

template <typename Node, typename SelfFn, typename BaseCountFn>
ShadowOverlayTrait<Node, SelfFn, BaseCountFn> MakeShadowOverlay(std::unordered_map<const Node*, std::int32_t>& delta,
                                                                SelfFn&& self_fn,
                                                                BaseCountFn&& base_count_fn) noexcept {
    return {delta, std::forward<SelfFn>(self_fn), std::forward<BaseCountFn>(base_count_fn)};
}

}  // namespace tokenspeed::subtree_or

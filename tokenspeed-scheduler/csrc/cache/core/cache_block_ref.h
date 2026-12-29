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

#include <cstddef>
#include <cstdint>
#include <functional>

#include "cache/core/prefetch.h"

namespace tokenspeed {

class BlockPool;
class CacheBlockRef;
class CacheBlockUniqueObserver;
class CacheBlockReleaseObserver;
class CacheBlockPinnedCounterBinding;

// Stable logical placement of one cache block inside an LCM-sized physical
// block. LCM block 0 remains reserved as the kernel null page.
struct CacheBlockLocation {
    std::int32_t lcm_block_id{0};
    std::int32_t slot_index{0};

    bool operator==(const CacheBlockLocation&) const noexcept = default;
};

struct CacheBlockLocationHash {
    std::size_t operator()(CacheBlockLocation location) const noexcept {
        const std::size_t parent = std::hash<std::int32_t>{}(location.lcm_block_id);
        const std::size_t slot = std::hash<std::int32_t>{}(location.slot_index);
        return parent ^ (slot + 0x9e3779b9U + (parent << 6U) + (parent >> 2U));
    }
};

class CacheBlock {
public:
    CacheBlock(BlockPool& pool, CacheBlockLocation location, std::uint64_t generation) noexcept
        : pool_{&pool}, location_{location}, generation_{generation} {}
    CacheBlock(const CacheBlock&) = delete;
    CacheBlock& operator=(const CacheBlock&) = delete;
    ~CacheBlock() noexcept;

    std::uint64_t Generation() const noexcept { return generation_; }
    CacheBlockLocation Location() const noexcept { return location_; }
    const BlockPool& OwnerPool() const noexcept { return *pool_; }
    bool IsOwnedBy(const BlockPool& pool) const noexcept { return pool_ == &pool; }

private:
    BlockPool* pool_{nullptr};
    CacheBlockLocation location_{};
    std::uint64_t generation_;
};

namespace internal_cache_block_ref {

class CacheBlockControl;

// Intrusive doubly-linked node shared by unique-owner and release observers so
// CacheBlockControl keeps a single observer list pointer (64-byte control).
class CacheBlockObserverNode {
public:
    using Callback = void (*)(void*) noexcept;

    CacheBlockObserverNode() noexcept = default;
    CacheBlockObserverNode(const CacheBlockObserverNode&) = delete;
    CacheBlockObserverNode& operator=(const CacheBlockObserverNode&) = delete;
    ~CacheBlockObserverNode() noexcept { Reset(); }

    void Reset() noexcept {
        if (head_ != nullptr) {
            unlink();
        }
    }

    void Link(CacheBlockObserverNode*& head, Callback callback, void* context, bool on_release) noexcept;

private:
    friend class CacheBlockControl;

    void unlink() noexcept;

    CacheBlockObserverNode** head_{nullptr};
    CacheBlockObserverNode* previous_{nullptr};
    CacheBlockObserverNode* next_{nullptr};
    Callback callback_{nullptr};
    void* context_{nullptr};
    bool on_release_{false};
};

// Pool-owned, stable shared-ownership control. The embedded CacheBlock is
// destroyed together with the control when the last CacheBlockRef releases it.
class CacheBlockControl {
public:
    CacheBlockControl(BlockPool& owner_pool, CacheBlockLocation location, std::uint64_t generation) noexcept
        : object_{owner_pool, location, generation} {}
    CacheBlockControl(const CacheBlockControl&) = delete;
    CacheBlockControl& operator=(const CacheBlockControl&) = delete;
    CacheBlockControl(CacheBlockControl&&) = delete;
    CacheBlockControl& operator=(CacheBlockControl&&) = delete;
    ~CacheBlockControl() = default;

private:
    friend class ::tokenspeed::BlockPool;
    friend class ::tokenspeed::CacheBlockRef;
    friend class ::tokenspeed::CacheBlockUniqueObserver;
    friend class ::tokenspeed::CacheBlockReleaseObserver;
    friend class ::tokenspeed::CacheBlockPinnedCounterBinding;

    void retain() noexcept;
    void release() noexcept;
    std::uint32_t useCount() const noexcept { return strong_count_; }
    bool hasPinnedCounters() const noexcept {
        return pinned_counter_ != nullptr || secondary_pinned_counter_ != nullptr ||
               tertiary_pinned_counter_ != nullptr;
    }
    void bindPinnedCounters(std::int32_t* primary, std::int32_t* secondary, std::int32_t* tertiary) noexcept;
    void unbindPinnedCounters() noexcept;

    CacheBlock& object() noexcept { return object_; }
    const CacheBlock& object() const noexcept { return object_; }
    bool isOwnedBy(const BlockPool& pool) const noexcept;

    CacheBlock object_;
    std::uint32_t strong_count_{1};
    CacheBlockObserverNode* observers_{nullptr};
    // Optional scheduler-thread counters incremented on 1 -> 2 and decremented
    // on 2 -> 1. A CacheBlock belongs to at most one PrefixCacheIndex entry at a time.
    std::int32_t* pinned_counter_{nullptr};
    std::int32_t* secondary_pinned_counter_{nullptr};
    std::int32_t* tertiary_pinned_counter_{nullptr};
};

}  // namespace internal_cache_block_ref

// Pool-scoped shared owner. Its BlockPool must outlive every non-empty copy.
// All handles to the same block require exclusive cache access, including
// count reads and destruction. A synchronized handoff may change threads.
class CacheBlockRef {
public:
    CacheBlockRef() noexcept = default;
    CacheBlockRef(const CacheBlockRef& other) noexcept;
    CacheBlockRef& operator=(const CacheBlockRef& other) noexcept;
    CacheBlockRef(CacheBlockRef&& other) noexcept;
    CacheBlockRef& operator=(CacheBlockRef&& other) noexcept;
    ~CacheBlockRef() noexcept;

    const CacheBlock* operator->() const noexcept;
    const CacheBlock& operator*() const noexcept;
    explicit operator bool() const noexcept { return control_ != nullptr; }

    std::uint32_t use_count() const noexcept;
    bool unique() const noexcept { return use_count() == 1; }
    bool HasPinnedCounterBinding() const noexcept { return control_ != nullptr && control_->hasPinnedCounters(); }
    // A hint for reading or releasing the block: prefetches its shared
    // control (owner count, location, pool) without reading it.
    void Prefetch() const noexcept {
        if (control_ != nullptr) PrefetchObject(*control_);
    }
    bool IsOwnedBy(const BlockPool& pool) const noexcept;
    void reset() noexcept;
    void swap(CacheBlockRef& other) noexcept;

    bool operator==(const CacheBlockRef&) const noexcept = default;

private:
    friend class BlockPool;
    friend class CacheBlockUniqueObserver;
    friend class CacheBlockReleaseObserver;
    friend class CacheBlockPinnedCounterBinding;

    explicit CacheBlockRef(internal_cache_block_ref::CacheBlockControl& control) noexcept : control_{&control} {}

    internal_cache_block_ref::CacheBlockControl* control_{nullptr};
};

// Inline: index scans and evictions read these once per cache entry.
inline const CacheBlock* CacheBlockRef::operator->() const noexcept {
    return control_ == nullptr ? nullptr : &control_->object();
}

inline const CacheBlock& CacheBlockRef::operator*() const noexcept {
    return control_->object();
}

inline std::uint32_t CacheBlockRef::use_count() const noexcept {
    return control_ == nullptr ? 0 : control_->useCount();
}

inline void swap(CacheBlockRef& lhs, CacheBlockRef& rhs) noexcept {
    lhs.swap(rhs);
}

// One-shot, non-owning notification when a block has only one owner left.
// Like CacheBlockRef, this requires exclusive access to the cache.
class CacheBlockUniqueObserver {
public:
    using Callback = void (*)(void*) noexcept;

    CacheBlockUniqueObserver() noexcept = default;
    CacheBlockUniqueObserver(const CacheBlockUniqueObserver&) = delete;
    CacheBlockUniqueObserver& operator=(const CacheBlockUniqueObserver&) = delete;
    ~CacheBlockUniqueObserver() noexcept = default;

    // A unique block invokes callback immediately; an empty reference cancels
    // any previous observation. The observer does not keep the block alive.
    void Observe(const CacheBlockRef& block, Callback callback, void* context) noexcept;
    void Reset() noexcept { node_.Reset(); }

private:
    internal_cache_block_ref::CacheBlockObserverNode node_;
};

// One-shot, non-owning notification when a block's last owner releases it
// (immediately before the block returns to its BlockPool). Like CacheBlockRef,
// this requires exclusive access to the cache.
class CacheBlockReleaseObserver {
public:
    using Callback = void (*)(void*) noexcept;

    CacheBlockReleaseObserver() noexcept = default;
    CacheBlockReleaseObserver(const CacheBlockReleaseObserver&) = delete;
    CacheBlockReleaseObserver& operator=(const CacheBlockReleaseObserver&) = delete;
    ~CacheBlockReleaseObserver() noexcept = default;

    // An empty reference cancels any previous observation. The observer does
    // not keep the block alive.
    void Observe(const CacheBlockRef& block, Callback callback, void* context) noexcept;
    void Reset() noexcept { node_.Reset(); }

private:
    internal_cache_block_ref::CacheBlockObserverNode node_;
};

// Binds up to three scheduler-thread pinned-entry counters to a CacheBlock's
// 1 <-> 2 ownership transitions for the lifetime of this handle. Requires
// exclusive cache access. A CacheBlock may hold at most one active
// binding at a time, and destruction unbinds before the block or counters go
// away.
class CacheBlockPinnedCounterBinding {
public:
    CacheBlockPinnedCounterBinding() noexcept = default;
    CacheBlockPinnedCounterBinding(const CacheBlockPinnedCounterBinding&) = delete;
    CacheBlockPinnedCounterBinding& operator=(const CacheBlockPinnedCounterBinding&) = delete;
    ~CacheBlockPinnedCounterBinding() noexcept { Reset(); }

    void Bind(const CacheBlockRef& block, std::int32_t* primary, std::int32_t* secondary = nullptr,
              std::int32_t* tertiary = nullptr) noexcept;
    void Reset() noexcept;

private:
    internal_cache_block_ref::CacheBlockControl* control_{nullptr};
};

}  // namespace tokenspeed

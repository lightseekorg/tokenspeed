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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>

#include "cache/core/prefetch.h"

namespace tokenspeed {

class BlockPool;
class CacheBlockRef;
class CacheBlockUniqueObserver;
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
    friend class ::tokenspeed::CacheBlockPinnedCounterBinding;

    void retain() noexcept;
    void release() noexcept;
    // A pending owner callback keeps the control alive without pinning the page.
    static constexpr std::uint32_t kPending = 1u << 31;
    std::uint32_t useCount() const noexcept { return strong_count_.load(std::memory_order_acquire) & ~kPending; }
    // True when another strong owner exists OR a peer thread released its ref
    // via releaseFromPeer() and finishPeerRelease() has not yet run on the
    // scheduler thread.
    bool isSharedOrPending() const noexcept { return strong_count_.load(std::memory_order_acquire) > 1; }
    bool hasPinnedCounters() const noexcept {
        return pinned_counter_ != nullptr || secondary_pinned_counter_ != nullptr ||
               tertiary_pinned_counter_ != nullptr;
    }
    void bindPinnedCounters(std::int32_t* primary, std::int32_t* secondary, std::int32_t* tertiary) noexcept;
    void unbindPinnedCounters() noexcept;
    void finishRelease(std::uint32_t state) noexcept;

    CacheBlock& object() noexcept { return object_; }
    const CacheBlock& object() const noexcept { return object_; }
    bool isOwnedBy(const BlockPool& pool) const noexcept;

    CacheBlock object_;
    std::atomic<std::uint32_t> strong_count_{1};
    CacheBlockUniqueObserver* unique_observers_{nullptr};
    // Optional scheduler-thread counters incremented on 1 -> 2 and decremented
    // on 2 -> 1 (including deferred peer releases at finishPeerRelease). A
    // CacheBlock belongs to at most one PrefixCacheIndex entry at a time.
    std::int32_t* pinned_counter_{nullptr};
    std::int32_t* secondary_pinned_counter_{nullptr};
    std::int32_t* tertiary_pinned_counter_{nullptr};
};

}  // namespace internal_cache_block_ref

// Pool-scoped shared owner. Its BlockPool must outlive every non-empty copy.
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
    bool IsSharedOrPending() const noexcept { return control_ != nullptr && control_->isSharedOrPending(); }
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
    friend class PeerPinRelease;
    friend class CacheBlockUniqueObserver;
    friend class CacheBlockPinnedCounterBinding;
    void releaseFromPeer() noexcept;
    void finishPeerRelease() noexcept;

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
// Like CacheBlockRef, this is confined to the scheduler's control thread.
class CacheBlockUniqueObserver {
public:
    using Callback = void (*)(void*) noexcept;

    CacheBlockUniqueObserver() noexcept = default;
    CacheBlockUniqueObserver(const CacheBlockUniqueObserver&) = delete;
    CacheBlockUniqueObserver& operator=(const CacheBlockUniqueObserver&) = delete;
    ~CacheBlockUniqueObserver() noexcept { Reset(); }

    // A unique block invokes callback immediately; an empty reference cancels
    // any previous observation. The observer does not keep the block alive.
    void Observe(const CacheBlockRef& block, Callback callback, void* context) noexcept;
    void Reset() noexcept {
        // An observer Observe has not linked has every field null already.
        if (head_ != nullptr) {
            unlink();
        }
    }

private:
    friend class internal_cache_block_ref::CacheBlockControl;

    void unlink() noexcept;

    CacheBlockUniqueObserver** head_{nullptr};
    CacheBlockUniqueObserver* previous_{nullptr};
    CacheBlockUniqueObserver* next_{nullptr};
    Callback callback_{nullptr};
    void* context_{nullptr};
};

// Binds up to two scheduler-thread pinned-entry counters to a CacheBlock's
// 1 <-> 2 ownership transitions for the lifetime of this handle. Confined to
// the scheduler control thread; a CacheBlock may hold at most one active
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

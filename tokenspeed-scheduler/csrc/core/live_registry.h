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
#include <utility>
#include <vector>

#include "utils.h"

namespace tokenspeed {

class LiveCountGuard;

// O(1) RAII live-instance counter without per-move rebinding. Use this when
// callers only query Size()/Empty() and handles move frequently on hot paths.
// The counter must outlive every LiveCountGuard it issues.
class LiveCounter {
public:
    LiveCounter() = default;
    LiveCounter(const LiveCounter&) = delete;
    LiveCounter& operator=(const LiveCounter&) = delete;
    LiveCounter(LiveCounter&&) = delete;
    LiveCounter& operator=(LiveCounter&&) = delete;
    ~LiveCounter() { FatalCheck(count_ == 0, "LiveCounter destroyed while guards are still active"); }

    std::size_t Size() const noexcept { return count_; }
    bool Empty() const noexcept { return count_ == 0; }

    [[nodiscard]] LiveCountGuard Acquire() noexcept;

private:
    friend class LiveCountGuard;

    std::size_t count_{0};
};

// Move-only RAII guard issued by LiveCounter. Moving transfers the pointer
// without touching the counter; destruction or reset() decrements in O(1).
class LiveCountGuard {
public:
    LiveCountGuard() noexcept = default;
    LiveCountGuard(const LiveCountGuard&) = delete;
    LiveCountGuard& operator=(const LiveCountGuard&) = delete;
    LiveCountGuard(LiveCountGuard&& other) noexcept : counter_{std::exchange(other.counter_, nullptr)} {}
    LiveCountGuard& operator=(LiveCountGuard&& other) noexcept {
        if (this != &other) {
            reset();
            counter_ = std::exchange(other.counter_, nullptr);
        }
        return *this;
    }
    ~LiveCountGuard() { reset(); }

    explicit operator bool() const noexcept { return counter_ != nullptr; }

    void reset() noexcept {
        if (counter_ != nullptr) {
            FatalCheck(counter_->count_ > 0, "LiveCounter underflow");
            --counter_->count_;
            counter_ = nullptr;
        }
    }

private:
    friend class LiveCounter;

    explicit LiveCountGuard(LiveCounter& counter) noexcept : counter_{&counter} { ++counter_->count_; }

    LiveCounter* counter_{nullptr};
};

inline LiveCountGuard LiveCounter::Acquire() noexcept {
    return LiveCountGuard{*this};
}

class LiveHandle;

// Type-erased storage backing LiveRegistry<T>. Keeps registered pointers in a
// contiguous vector so registration, move-rebinding, and unregistration are all
// O(1) without hashing or per-node allocations. The registry must outlive every
// LiveHandle it issues.
class LiveRegistryBase {
public:
    LiveRegistryBase() = default;
    LiveRegistryBase(const LiveRegistryBase&) = delete;
    LiveRegistryBase& operator=(const LiveRegistryBase&) = delete;
    LiveRegistryBase(LiveRegistryBase&&) = delete;
    LiveRegistryBase& operator=(LiveRegistryBase&&) = delete;
    ~LiveRegistryBase() { FatalCheck(entries_.empty(), "LiveRegistry destroyed while handles are still active"); }

    std::size_t Size() const noexcept { return entries_.size(); }
    bool Empty() const noexcept { return entries_.empty(); }
    std::size_t Capacity() const noexcept { return entries_.capacity(); }

    void Reserve(std::size_t capacity) { entries_.reserve(capacity); }

protected:
    friend class LiveHandle;

    struct Entry {
        void* item;
        LiveHandle* owner;
    };

    std::size_t attach(void* item, LiveHandle* owner) {
        const std::size_t slot = entries_.size();
        entries_.push_back(Entry{.item = item, .owner = owner});
        return slot;
    }

    std::size_t attachReserved(void* item, LiveHandle* owner) noexcept {
        FatalCheck(entries_.size() < entries_.capacity(),
                   "LiveRegistry::attachReserved requires pre-reserved capacity");
        const std::size_t slot = entries_.size();
        entries_.push_back(Entry{.item = item, .owner = owner});
        return slot;
    }

    void detach(std::size_t slot) noexcept;

    void rebind(std::size_t slot, LiveHandle* owner) noexcept {
        FatalCheck(slot < entries_.size(), "LiveRegistry rebind slot out of range");
        entries_[slot].owner = owner;
    }

    std::vector<Entry> entries_;
};

// Move-only RAII registration handle issued by LiveRegistry<T>. Moving updates
// the registry's owner pointer in O(1); destruction or reset() unregisters in
// O(1) without allocating or throwing.
class LiveHandle {
public:
    LiveHandle() noexcept = default;
    LiveHandle(const LiveHandle&) = delete;
    LiveHandle& operator=(const LiveHandle&) = delete;
    LiveHandle(LiveHandle&& other) noexcept : registry_{std::exchange(other.registry_, nullptr)}, slot_{other.slot_} {
        if (registry_ != nullptr) {
            registry_->rebind(slot_, this);
        }
    }
    LiveHandle& operator=(LiveHandle&& other) noexcept {
        if (this != &other) {
            reset();
            registry_ = std::exchange(other.registry_, nullptr);
            slot_ = other.slot_;
            if (registry_ != nullptr) {
                registry_->rebind(slot_, this);
            }
        }
        return *this;
    }
    ~LiveHandle() { reset(); }

    explicit operator bool() const noexcept { return registry_ != nullptr; }

    void reset() noexcept {
        if (registry_ != nullptr) {
            registry_->detach(slot_);
            registry_ = nullptr;
            slot_ = 0;
        }
    }

private:
    friend class LiveRegistryBase;
    template <typename T>
    friend class LiveRegistry;

    struct ReservedTag {};

    LiveHandle(LiveRegistryBase& registry, void* item) : registry_{&registry}, slot_{registry.attach(item, this)} {}
    LiveHandle(LiveRegistryBase& registry, void* item, ReservedTag) noexcept
        : registry_{&registry}, slot_{registry.attachReserved(item, this)} {}

    LiveRegistryBase* registry_{nullptr};
    std::size_t slot_{0};
};

inline void LiveRegistryBase::detach(std::size_t slot) noexcept {
    FatalCheck(slot < entries_.size() && entries_[slot].owner != nullptr, "LiveRegistry detach slot out of range");
    const std::size_t last = entries_.size() - 1;
    if (slot != last) {
        entries_[slot] = entries_[last];
        entries_[slot].owner->slot_ = slot;
    }
    entries_.pop_back();
}

// Type-safe registry of live non-null T* pointers whose membership is tied to
// move-only LiveHandle instances.
template <typename T>
class LiveRegistry : private LiveRegistryBase {
public:
    using LiveRegistryBase::Capacity;
    using LiveRegistryBase::Empty;
    using LiveRegistryBase::Reserve;
    using LiveRegistryBase::Size;

    [[nodiscard]] LiveHandle Register(T* item) {
        _assert(item != nullptr, "LiveRegistry item must not be null");
        return LiveHandle{*this, static_cast<void*>(item)};
    }

    // Registers an item using capacity previously reserved with Reserve().
    [[nodiscard]] LiveHandle RegisterReservedNoExcept(T* item) noexcept {
        FatalCheck(item != nullptr, "LiveRegistry item must not be null");
        return LiveHandle{*this, static_cast<void*>(item), LiveHandle::ReservedTag{}};
    }

    // Returns a snapshot safe to iterate while callers mutate LiveHandles.
    std::vector<T*> Snapshot() const {
        std::vector<T*> out;
        out.reserve(entries_.size());
        for (const Entry& entry : entries_) {
            out.push_back(static_cast<T*>(entry.item));
        }
        return out;
    }
};

}  // namespace tokenspeed

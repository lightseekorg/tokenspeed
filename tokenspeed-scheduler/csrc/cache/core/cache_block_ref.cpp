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

#include "cache/core/cache_block_ref.h"

#include <limits>
#include <utility>

#include "cache/core/block_pool.h"
#include "utils.h"

namespace tokenspeed {

CacheBlock::~CacheBlock() noexcept {
    FatalCheck(pool_ != nullptr, "CacheBlock requires a live BlockPool");
    pool_->Release(location_);
}

namespace internal_cache_block_ref {

void CacheBlockControl::retain() noexcept {
    const auto prior = strong_count_++;
    // Preserve the original 31-bit owner limit.
    FatalCheck(prior != 0 && prior < static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()),
               "cannot retain a destroyed or saturated CacheBlockControl");
    if (prior == 1) {
        if (pinned_counter_ != nullptr) {
            ++(*pinned_counter_);
        }
        if (secondary_pinned_counter_ != nullptr) {
            ++(*secondary_pinned_counter_);
        }
        if (tertiary_pinned_counter_ != nullptr) {
            ++(*tertiary_pinned_counter_);
        }
    }
}

void CacheBlockControl::bindPinnedCounters(std::int32_t* primary, std::int32_t* secondary,
                                           std::int32_t* tertiary) noexcept {
    FatalCheck(
        pinned_counter_ == nullptr && secondary_pinned_counter_ == nullptr && tertiary_pinned_counter_ == nullptr,
        "a CacheBlockControl binds pinned counters at most once");
    pinned_counter_ = primary;
    secondary_pinned_counter_ = secondary;
    tertiary_pinned_counter_ = tertiary;
    if (useCount() > 1) {
        if (primary != nullptr) {
            ++(*primary);
        }
        if (secondary != nullptr) {
            ++(*secondary);
        }
        if (tertiary != nullptr) {
            ++(*tertiary);
        }
    }
}

void CacheBlockControl::unbindPinnedCounters() noexcept {
    std::int32_t* primary = std::exchange(pinned_counter_, nullptr);
    std::int32_t* secondary = std::exchange(secondary_pinned_counter_, nullptr);
    std::int32_t* tertiary = std::exchange(tertiary_pinned_counter_, nullptr);
    if ((primary != nullptr || secondary != nullptr || tertiary != nullptr) && useCount() > 1) {
        if (primary != nullptr) {
            FatalCheck(*primary > 0, "pinned entry count underflowed");
            --(*primary);
        }
        if (secondary != nullptr) {
            FatalCheck(*secondary > 0, "secondary pinned entry count underflowed");
            --(*secondary);
        }
        if (tertiary != nullptr) {
            FatalCheck(*tertiary > 0, "tertiary pinned entry count underflowed");
            --(*tertiary);
        }
    }
}

void CacheBlockObserverNode::Link(CacheBlockObserverNode*& head, Callback callback, void* context,
                                  bool on_release) noexcept {
    Reset();
    head_ = &head;
    next_ = head;
    if (next_ != nullptr) {
        next_->previous_ = this;
    }
    head = this;
    callback_ = callback;
    context_ = context;
    on_release_ = on_release;
}

void CacheBlockObserverNode::unlink() noexcept {
    if (previous_ != nullptr) {
        previous_->next_ = next_;
    } else {
        *head_ = next_;
    }
    if (next_ != nullptr) {
        next_->previous_ = previous_;
    }
    head_ = nullptr;
    previous_ = nullptr;
    next_ = nullptr;
    callback_ = nullptr;
    context_ = nullptr;
    on_release_ = false;
}

void CacheBlockControl::release() noexcept {
    const auto prior = strong_count_--;
    FatalCheck(prior != 0, "CacheBlockControl release requires a live reference");
    if (prior == 1) {
        if (observers_ != nullptr) {
            CacheBlockObserverNode* pending = std::exchange(observers_, nullptr);
            for (auto* observer = pending; observer != nullptr; observer = observer->next_) {
                observer->head_ = &pending;
            }
            while (pending != nullptr) {
                const bool fire = pending->on_release_;
                const auto callback = pending->callback_;
                void* context = pending->context_;
                pending->Reset();
                if (fire) {
                    FatalCheck(callback != nullptr, "a release observer holds a callback");
                    callback(context);
                }
            }
        }
        FatalCheck(
            pinned_counter_ == nullptr && secondary_pinned_counter_ == nullptr && tertiary_pinned_counter_ == nullptr,
            "a bound pinned counter must unbind before final block destruction");
        object_.OwnerPool().destroyBlockControl(this);
        return;
    }
    if (prior == 2) {
        if (pinned_counter_ != nullptr) {
            FatalCheck(*pinned_counter_ > 0, "pinned entry count underflowed");
            --(*pinned_counter_);
        }
        if (secondary_pinned_counter_ != nullptr) {
            FatalCheck(*secondary_pinned_counter_ > 0, "secondary pinned entry count underflowed");
            --(*secondary_pinned_counter_);
        }
        if (tertiary_pinned_counter_ != nullptr) {
            FatalCheck(*tertiary_pinned_counter_ > 0, "tertiary pinned entry count underflowed");
            --(*tertiary_pinned_counter_);
        }
        if (observers_ != nullptr) {
            // Detach unique-owner observers before callbacks: a callback can
            // cancel another observer or release the last owner (triggering
            // release observers and destroying this control). Release observers
            // stay linked on observers_.
            CacheBlockObserverNode* pending = nullptr;
            CacheBlockObserverNode* pending_tail = nullptr;
            for (CacheBlockObserverNode* cur = observers_; cur != nullptr;) {
                CacheBlockObserverNode* next = cur->next_;
                if (!cur->on_release_) {
                    if (cur->previous_ != nullptr) {
                        cur->previous_->next_ = next;
                    } else {
                        observers_ = next;
                    }
                    if (next != nullptr) {
                        next->previous_ = cur->previous_;
                    }
                    cur->head_ = &pending;
                    cur->previous_ = pending_tail;
                    cur->next_ = nullptr;
                    if (pending_tail != nullptr) {
                        pending_tail->next_ = cur;
                    } else {
                        pending = cur;
                    }
                    pending_tail = cur;
                }
                cur = next;
            }
            while (pending != nullptr) {
                const auto callback = pending->callback_;
                FatalCheck(callback != nullptr, "a unique-owner observer holds a callback");
                void* context = pending->context_;
                pending->Reset();
                callback(context);
            }
        }
    }
}

bool CacheBlockControl::isOwnedBy(const BlockPool& pool) const noexcept {
    return object_.IsOwnedBy(pool);
}

}  // namespace internal_cache_block_ref

CacheBlockRef::CacheBlockRef(const CacheBlockRef& other) noexcept : control_{other.control_} {
    if (control_ != nullptr) {
        control_->retain();
    }
}

CacheBlockRef& CacheBlockRef::operator=(const CacheBlockRef& other) noexcept {
    if (this != &other) {
        CacheBlockRef copy{other};
        swap(copy);
    }
    return *this;
}

CacheBlockRef::CacheBlockRef(CacheBlockRef&& other) noexcept : control_{std::exchange(other.control_, nullptr)} {}

CacheBlockRef& CacheBlockRef::operator=(CacheBlockRef&& other) noexcept {
    if (this != &other) {
        reset();
        control_ = std::exchange(other.control_, nullptr);
    }
    return *this;
}

CacheBlockRef::~CacheBlockRef() noexcept {
    reset();
}

bool CacheBlockRef::IsOwnedBy(const BlockPool& pool) const noexcept {
    return control_ != nullptr && control_->isOwnedBy(pool);
}

void CacheBlockRef::reset() noexcept {
    internal_cache_block_ref::CacheBlockControl* control = std::exchange(control_, nullptr);
    if (control != nullptr) {
        control->release();
    }
}

void CacheBlockRef::swap(CacheBlockRef& other) noexcept {
    std::swap(control_, other.control_);
}

void CacheBlockUniqueObserver::Observe(const CacheBlockRef& block, Callback callback, void* context) noexcept {
    node_.Reset();
    if (!block) {
        return;
    }
    FatalCheck(callback != nullptr, "a unique-owner observer requires a callback");
    if (block.unique()) {
        callback(context);
        return;
    }
    node_.Link(block.control_->observers_, callback, context, /*on_release=*/false);
}

void CacheBlockReleaseObserver::Observe(const CacheBlockRef& block, Callback callback, void* context) noexcept {
    node_.Reset();
    if (!block) {
        return;
    }
    FatalCheck(callback != nullptr, "a release observer requires a callback");
    node_.Link(block.control_->observers_, callback, context, /*on_release=*/true);
}

void CacheBlockPinnedCounterBinding::Bind(const CacheBlockRef& block, std::int32_t* primary, std::int32_t* secondary,
                                          std::int32_t* tertiary) noexcept {
    Reset();
    if (!block || (primary == nullptr && secondary == nullptr && tertiary == nullptr)) {
        return;
    }
    control_ = block.control_;
    control_->bindPinnedCounters(primary, secondary, tertiary);
}

void CacheBlockPinnedCounterBinding::Reset() noexcept {
    if (auto* control = std::exchange(control_, nullptr)) {
        control->unbindPinnedCounters();
    }
}

}  // namespace tokenspeed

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

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/core/cache_block_ref.h"
#include "utils.h"

namespace tokenspeed {

struct HostTailConfig {
    std::uint32_t group;
    std::int32_t parts;
    std::int32_t tail_slots_per_parent;

    std::int64_t ParentsNeeded(std::int64_t blocks, std::int64_t holes) const {
        // No pool can hold more than INT32_MAX blocks of this group.
        if (blocks > std::numeric_limits<std::int32_t>::max())
            return static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()) + 1;
        const auto missing = std::max<std::int64_t>(0, blocks * parts - holes);
        return missing / tail_slots_per_parent + (missing % tail_slots_per_parent != 0);
    }
};

// The scheduler owns the slots while the transfer thread reports spills.
class HostTailPool {
    enum class State { Reserved, Writing, Reported, Ready };
    struct Row {
        State state{State::Reserved};
        std::vector<CacheBlockRef> slots;
        std::vector<std::uint8_t> spilled;
    };

public:
    struct Write {
        std::vector<std::int32_t> ids;

    private:
        friend class HostTailPool;
        // The row identity distinguishes stale completions after block reuse.
        std::vector<std::pair<std::int32_t, std::weak_ptr<Row>>> rows;
    };

    HostTailPool(HostTailConfig config, std::int32_t parents, const std::vector<std::int32_t>& packing)
        : config_(config), parents_(parents), packing_(packing) {
        if (packing.size() > std::numeric_limits<std::uint32_t>::max() || config.group >= packing.size() ||
            config.parts <= 0 || config.tail_slots_per_parent <= 0 ||
            static_cast<std::int64_t>(parents) * config.tail_slots_per_parent >
                std::numeric_limits<std::int32_t>::max())
            throw std::invalid_argument("invalid Host tail geometry");
    }

    const HostTailConfig& Config() const { return config_; }
    std::int32_t Parents() const { return parents_; }
    const std::vector<std::int32_t>& Packing() const { return packing_; }
    bool Owns(std::uint32_t group_id) const { return group_id == config_.group; }

    // A placement group only. Tails have no prefix keys or Device counterpart.
    std::uint32_t SpillGroupId() const { return static_cast<std::uint32_t>(packing_.size()); }

    std::size_t Occupied() const {
        std::lock_guard lock(mutex_);
        std::size_t count = 0;
        for (const auto& [_, row] : rows_)
            for (const auto& slot : row->slots)
                if (slot) ++count;
        return count;
    }

    template <class Visit>
    void VisitSpills(std::int32_t block, Visit visit) const {
        std::lock_guard lock(mutex_);
        const auto& row = *rows_.at(block);
        if (row.state != State::Ready) return;
        for (const auto& slot : row.slots)
            if (slot) visit(slot->Location());
    }

    template <class Visit>
    void VisitSpillOwners(Visit visit) const {
        std::lock_guard lock(mutex_);
        for (const auto& [owner_block_id, row] : rows_) {
            const bool ready = row->state == State::Ready;
            for (const auto& slot : row->slots)
                if (slot) visit(slot->Location().lcm_block_id, owner_block_id, ready);
        }
    }

    class Reservation {
    public:
        Reservation() = default;
        Reservation(const Reservation&) = delete;
        Reservation& operator=(const Reservation&) = delete;
        Reservation(Reservation&& other) noexcept : pool_(std::exchange(other.pool_, nullptr)), block_(other.block_) {}
        ~Reservation() noexcept {
            if (pool_) pool_->release(block_);
        }

    private:
        friend class HostTailPool;
        Reservation(HostTailPool& pool, std::int32_t block) noexcept : pool_(&pool), block_(block) {}
        HostTailPool* pool_{nullptr};
        std::int32_t block_{0};
    };

    [[nodiscard]] Reservation Reserve(std::int32_t block, std::span<CacheBlockRef> slots) {
        if (slots.size() != static_cast<std::size_t>(config_.parts))
            throw std::logic_error("Host reservation requires one slot per part");
        auto row = std::make_shared<Row>();
        row->spilled.resize(slots.size());
        row->slots.assign(std::make_move_iterator(slots.begin()), std::make_move_iterator(slots.end()));
        std::lock_guard lock(mutex_);
        if (!rows_.emplace(block, std::move(row)).second) throw std::logic_error("duplicate Host tail reservation");
        return Reservation{*this, block};
    }

    Write BeginWrite(const std::vector<std::int32_t>& blocks) {
        std::lock_guard lock(mutex_);
        Write write;
        std::unordered_set<std::int32_t> seen;
        for (auto block : blocks) {
            auto it = rows_.find(block);
            if (it == rows_.end() || it->second->state != State::Reserved || !seen.insert(block).second)
                throw std::logic_error("Host block has no unique pending tail reservation");
            write.rows.emplace_back(block, it->second);
            appendIds(*it->second, write.ids);
        }
        for (const auto& item : write.rows) rows_.at(item.first)->state = State::Writing;
        return write;
    }

    void Report(const Write& write, const std::vector<std::uint8_t>& spilled) {
        std::lock_guard lock(mutex_);
        if (spilled.size() != write.ids.size() || std::ranges::any_of(spilled, [](auto v) { return v > 1; }))
            throw std::invalid_argument("expected one raw flag per Host tail");
        for (const auto& [block, weak] : write.rows) {
            const auto row = weak.lock();
            auto it = rows_.find(block);
            if (it == rows_.end() || it->second != row || row->state != State::Writing)
                throw std::logic_error("stale Host tail report");
        }
        auto flag = spilled.begin();
        for (const auto& item : write.rows) {
            auto& row = *rows_.at(item.first);
            for (auto& part : row.spilled) part = *flag++;
            row.state = State::Reported;
        }
    }

    void Commit(const std::vector<std::int32_t>& blocks) {
        std::lock_guard lock(mutex_);
        for (auto block : blocks) {
            if (rows_.at(block)->state != State::Reported)
                throw std::logic_error("Host write ACK missing tail feedback");
        }
        for (auto block : blocks) {
            auto& row = *rows_.at(block);
            for (std::size_t i = 0; i < row.slots.size(); ++i)
                if (!row.spilled[i]) row.slots[i].reset();
            row.state = State::Ready;
        }
    }

    std::vector<std::int32_t> ReadIds(const std::vector<std::int32_t>& blocks) const {
        std::lock_guard lock(mutex_);
        std::vector<std::int32_t> ids;
        for (auto block : blocks) {
            auto it = rows_.find(block);
            if (it == rows_.end() || it->second->state != State::Ready)
                throw std::logic_error("Host tails not ready for load");
            appendIds(*it->second, ids);
        }
        return ids;
    }

private:
    void appendIds(const Row& row, std::vector<std::int32_t>& ids) const {
        for (const auto& slot : row.slots) {
            if (!slot) {
                ids.push_back(-1);
                continue;
            }
            const auto loc = slot->Location();
            const auto id =
                static_cast<std::int64_t>(loc.lcm_block_id - 1) * config_.tail_slots_per_parent + loc.slot_index;
            ids.push_back(static_cast<std::int32_t>(id));
        }
    }

    void release(std::int32_t block) noexcept {
        std::lock_guard lock(mutex_);
        const auto it = rows_.find(block);
        FatalCheck(it != rows_.end(), "released Host tail reservation has no row");
        rows_.erase(it);
    }

    const HostTailConfig config_;
    const std::int32_t parents_;
    const std::vector<std::int32_t> packing_;
    mutable std::mutex mutex_;
    std::unordered_map<std::int32_t, std::shared_ptr<Row>> rows_;
};
}  // namespace tokenspeed

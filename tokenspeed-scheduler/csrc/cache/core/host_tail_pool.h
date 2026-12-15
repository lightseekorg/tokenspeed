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
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "utils.h"

namespace tokenspeed {

struct HostTailConfig {
    std::uint32_t group;
    std::int32_t parts;
    std::int32_t capacity;
};

// One local Host group can spill each part of a block into a separate slot.
// BlockPool owns reservations. The worker only reads IDs and reports spills.
// The scheduler and transfer thread can access different batches concurrently.
class HostTailPool {
    enum class State { Reserved, Writing, Reported, Ready };
    struct Row {
        State state{State::Reserved};
        std::vector<std::int32_t> ids;
        std::vector<std::uint8_t> raw;
    };

public:
    struct Write {
        std::vector<std::int32_t> ids;

    private:
        friend class HostTailPool;
        // The row identity distinguishes stale completions after block reuse.
        std::vector<std::pair<std::int32_t, std::shared_ptr<Row>>> rows;
    };

    HostTailPool(HostTailConfig config, std::int32_t parents, const std::vector<std::int32_t>& packing)
        : config_(config), parents_(parents), packing_(packing) {
        if (config.group >= packing.size() || config.parts <= 0 || config.capacity < config.parts)
            throw std::invalid_argument("invalid Host tail geometry");
        free_.reserve(config.capacity);
        for (auto i = config.capacity; i > 0; --i) free_.push_back(i - 1);
    }

    const HostTailConfig& Config() const { return config_; }
    std::int32_t Parents() const { return parents_; }
    const std::vector<std::int32_t>& Packing() const { return packing_; }
    std::size_t Available() const {
        std::lock_guard lock(mutex_);
        return free_.size();
    }

    // Only published rows can be eviction victims. Unused slots were
    // returned at ACK and cannot be counted a second time.
    std::int64_t Reclaimable(std::int32_t block) const {
        std::lock_guard lock(mutex_);
        const auto& row = *rows_.at(block);
        if (row.state != State::Ready) return 0;
        return std::ranges::count_if(row.ids, [](auto id) { return id >= 0; });
    }

    // A write ticket observes a row but never owns its slots. Only the
    // block's reservation can retire the row, even if a ticket outlives it.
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

    [[nodiscard]] Reservation Reserve(std::int32_t block) {
        std::lock_guard lock(mutex_);
        const auto count = static_cast<std::size_t>(config_.parts);
        if (free_.size() < count) throw std::logic_error("Host placement exceeded tail capacity");
        auto row = std::make_shared<Row>();
        row->ids.assign(free_.end() - config_.parts, free_.end());
        row->raw.resize(count);
        if (!rows_.emplace(block, std::move(row)).second) throw std::logic_error("duplicate Host tail reservation");
        free_.resize(free_.size() - count);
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
            const auto& ids = it->second->ids;
            write.ids.insert(write.ids.end(), ids.begin(), ids.end());
        }
        for (auto& item : write.rows) item.second->state = State::Writing;
        return write;
    }

    void Report(const Write& write, const std::vector<std::uint8_t>& raw) {
        std::lock_guard lock(mutex_);
        if (raw.size() != write.ids.size() || std::ranges::any_of(raw, [](auto v) { return v > 1; }))
            throw std::invalid_argument("expected one raw flag per Host tail");
        for (const auto& [block, row] : write.rows) {
            auto it = rows_.find(block);
            if (it == rows_.end() || it->second != row || row->state != State::Writing)
                throw std::logic_error("stale Host tail report");
        }
        auto flag = raw.begin();
        for (const auto& item : write.rows) {
            auto& row = *item.second;
            for (auto& part : row.raw) part = *flag++;
            row.state = State::Reported;
        }
    }

    // Validate the entire op before returning credits or publishing any row.
    void Commit(const std::vector<std::int32_t>& blocks) {
        std::lock_guard lock(mutex_);
        for (auto block : blocks) {
            if (rows_.at(block)->state != State::Reported)
                throw std::logic_error("Host write ACK missing tail feedback");
        }
        for (auto block : blocks) {
            auto& row = *rows_.at(block);
            for (std::size_t i = 0; i < row.ids.size(); ++i) {
                if (!row.raw[i]) {
                    free_.push_back(row.ids[i]);
                    row.ids[i] = -1;
                }
            }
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
            ids.insert(ids.end(), it->second->ids.begin(), it->second->ids.end());
        }
        return ids;
    }

private:
    void release(std::int32_t block) noexcept {
        std::lock_guard lock(mutex_);
        const auto it = rows_.find(block);
        FatalCheck(it != rows_.end(), "released Host tail reservation has no row");
        for (auto id : it->second->ids)
            if (id >= 0) free_.push_back(id);
        rows_.erase(it);
    }

    const HostTailConfig config_;
    const std::int32_t parents_;
    const std::vector<std::int32_t> packing_;
    mutable std::mutex mutex_;
    std::vector<std::int32_t> free_;
    std::unordered_map<std::int32_t, std::shared_ptr<Row>> rows_;
};
}  // namespace tokenspeed

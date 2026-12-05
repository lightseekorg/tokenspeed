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
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

#include "cache/coordinator/prefix_prober.h"
#include "cache/prefix/prefix_hasher.h"
#include "scheduler/request.h"

namespace tokenspeed {

// Prepares only immutable prompt data. Residency, matching and adoption
// of the result belong to the scheduler. An unstarted task expires when
// its request is cancelled or computes the result inline.
class PromptPreparation {
public:
    explicit PromptPreparation(const PrefixProber& prober)
        : prober_{prober}, worker_{[this](std::stop_token stop) { run(stop); }} {}

    bool Submit(Request& request, const std::vector<std::int32_t>& tokens, std::int32_t page_size,
                bool include_final_page) {
        const std::lock_guard lock{mutex_};
        std::erase_if(pending_, [](const auto& task) { return task.expired(); });
        constexpr std::size_t max_queued = 4;
        if (pending_.size() >= max_queued) {
            return false;
        }
        auto task = std::make_shared<Request::PromptPreparationTask>(
            [tokens, page_size, include_final_page, prober = &prober_] {
                const auto prompt = std::span{tokens};
                const auto size = static_cast<std::size_t>(page_size);
                std::vector<std::span<const std::int32_t>> pages;
                pages.reserve(prompt.size() / size);
                for (std::size_t offset = 0; offset + size <= prompt.size(); offset += size) {
                    pages.push_back(prompt.subspan(offset, size));
                }
                auto hashes = ComputePrefixHashes(pages, {});
                const std::size_t key_pages = (prompt.size() - (include_final_page ? 0u : 1u)) / size;
                auto keys = prober->PreparePrefixKeys(std::span{hashes}.first(key_pages));
                return Request::PreparedPrompt{std::move(hashes), std::move(keys)};
            });
        request.SetPromptPreparation(task);
        pending_.push_back(task);
        changed_.notify_one();
        return true;
    }

private:
    void run(std::stop_token stop) {
        std::unique_lock lock{mutex_};
        while (changed_.wait(lock, stop, [this] { return !pending_.empty(); })) {
            if (stop.stop_requested()) {
                break;
            }
            auto task = pending_.front().lock();
            pending_.pop_front();
            lock.unlock();
            if (task) {
                (*task)();
            }
            lock.lock();
        }
    }

    const PrefixProber& prober_;
    std::mutex mutex_;
    std::condition_variable_any changed_;
    std::deque<std::weak_ptr<Request::PromptPreparationTask>> pending_;
    // Destroyed first. A running job must finish before the cache geometry
    // or the queue is destroyed.
    std::jthread worker_;
};

}  // namespace tokenspeed

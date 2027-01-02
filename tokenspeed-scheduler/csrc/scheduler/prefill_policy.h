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
#include <memory>
#include <optional>
#include <span>

namespace tokenspeed {

class Request;
struct SchedulerConfig;
enum class ShortPrefillAging : std::uint8_t;
enum class PrefillSchedulingPolicyKind : std::uint8_t;

enum class PrefillCompletion : std::uint8_t { kAllowPartial, kRequireComplete };

// A borrowed request and its position in this round's stable candidate span.
// The context checks both before admission.
struct PrefillCandidate {
    std::size_t index;
    Request* request;
};

struct PrefillAllocation {
    PrefillCandidate candidate;
    // Total forward input budget, including replay. Admission may shorten it
    // at a cache junction or checkpoint; it never exceeds this quota.
    std::int32_t max_tokens;
    std::int32_t yield_tokens;
    // Requiring completion is supported for a new prompt's first chunk.
    PrefillCompletion completion;
};

struct PrefillBudget {
    std::int32_t tokens;
    std::int32_t kv_pages;
    std::int32_t request_slots;
    std::int32_t batch_slots;
    bool stopped;
};

enum class PrefillAdmissionStatus : std::uint8_t {
    kScheduled,
    kUnavailable,
    kCapacityBlocked,
    kStopped,
};

struct PrefillAdmission {
    PrefillAdmissionStatus status{PrefillAdmissionStatus::kUnavailable};
    std::int32_t input_tokens{0};
    bool incomplete{false};
    bool chunk_gave_way{false};
};

struct CarryCacheState {
    std::uint64_t cache_membership{0};
    std::uint64_t pending_settlements{0};
    std::uint64_t submit_epoch{0};

    bool operator==(const CarryCacheState&) const = default;
};

// Borrowed for one round. Policies choose requests, quotas and stop conditions;
// this context reuses existing prefix checks, serial admission and progress.
// Normal selections resolve peer work and the prefill gate before probing
// carry candidates. Admit performs local admission; complete-only carry calls
// it directly. Estimates are advisory: earlier admissions can invalidate a prefix.
class PrefillSchedulingContext {
public:
    virtual ~PrefillSchedulingContext() = default;
    virtual std::span<Request* const> Candidates() const = 0;
    virtual const SchedulerConfig& Config() const = 0;
    virtual PrefillBudget Budget() const = 0;
    virtual bool Eligible(const Request& request) const = 0;
    // Whether the fused prefill gate (and watermark for new prompts) allows
    // scheduling a prefill for this request in the current round. False means
    // the gate is closed and the policy must skip this candidate.
    virtual bool PrefillAllowed(const Request& request) const = 0;
    virtual std::int32_t EstimateRemaining(Request& request) = 0;
    // Returns EstimateRemaining(request) when it is at most max_remaining, or
    // std::nullopt otherwise. May reject prompts that cannot fit without
    // walking their full cached prefix.
    virtual std::optional<std::int32_t> EstimateRemainingWithin(Request& request, std::int32_t max_remaining) = 0;
    // Monotonic cache and submission state observed by carry scans. While
    // unchanged, no waiting prompt's cache hit can grow and no newly submitted
    // request can reuse an old Request* address.
    virtual CarryCacheState CarryState() const = 0;
    // Maximum tokens this holder can yield from the remaining round budget
    // while retaining its minimum aligned chunk and replay (at most the
    // configured prefill_chunk_yield_tokens; 0 if it fits or cannot yield).
    virtual std::int32_t MaxYieldTokens(Request& holder) = 0;
    virtual std::optional<std::int32_t> WholePromptTokens(Request& request, Request* resident_holder) = 0;
    virtual PrefillAdmission Admit(const PrefillAllocation& allocation) = 0;
};

class PrefillPolicy {
public:
    virtual ~PrefillPolicy() = default;
    virtual void Schedule(PrefillSchedulingContext& context) = 0;
    // Also dispatched for a first admission granted by capacity recovery.
    virtual void FirstAdmissionSucceeded(std::span<Request* const> fifo, const Request& admitted) = 0;
};

std::unique_ptr<PrefillPolicy> MakePrefillPolicy(PrefillSchedulingPolicyKind kind, ShortPrefillAging aging);

}  // namespace tokenspeed

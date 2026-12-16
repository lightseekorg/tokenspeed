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

#include "scheduler/scheduler.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace tokenspeed {

namespace {

bool isUnclaimedReady(const Request& request) {
    return request.Is<fsm::PrefillDone>() && request.RemainingNewTokens() > 0 && !request.ImportedReady() &&
           !request.Claim();
}

bool sameClaim(const Request& request, const std::string& claim_id, const std::string& executor_id,
               const std::string& reservation_id) {
    const auto& claim = request.Claim();
    return claim && claim->claim_id == claim_id && claim->executor_id == executor_id &&
           claim->reservation_id == reservation_id;
}

}  // namespace

void Scheduler::refreshCompletionPressure() {
    // Real page commitments live in active parents. Keep the two gates
    // independent so a falling water level reopens local landings first.
    const std::int64_t active = std::int64_t{coordinator_.NumActiveLcmBlocks()} * 100;
    const std::int64_t capacity = coordinator_.TotalLcmBlocks();
    ready_import_paused_ = active >= capacity * (ready_import_paused_ ? 70 : 80);
    bootstrap_paused_ = active >= capacity * (bootstrap_paused_ ? 85 : 95);
}

Scheduler::ReadySupplySnapshot Scheduler::ReadySupply() const {
    ReadySupplySnapshot supply;
    if (!config_.require_ready_claim) return supply;
    supply.imports_paused = ready_import_paused_;
    supply.free_execution = static_cast<std::size_t>(decode_slots_.AvailableSlots());
    supply.free_resident = static_cast<std::size_t>(req_pool_allocator_.AvailableSlots());
    for (const auto& request : requests_) {
        if (request->Is<fsm::Finished>()) continue;
        if (request->IsAnyOf<fsm::Bootstrapping, fsm::Submitted>()) ++supply.pending_admission;
        if (request->ImportedReady()) {
            ++supply.imports;
        }
        if (isUnclaimedReady(*request)) {
            ++supply.unclaimed;
        } else if (request->Is<fsm::PdTransferring>()) {
            if (request->ImportedReady() || (request->Claim() && request->Claim()->local_executor))
                ++supply.preparing_cancelled;
        } else if (request->Is<fsm::PrefillDone>() && request->Claim() && request->Claim()->accepted) {
            ++supply.accepted_waiting;
        } else if ((request->ImportedReady() && !request->IsAnyOf<fsm::Decoding, fsm::Finishing>()) ||
                   (request->Is<fsm::PrefillDone>() && request->Claim() && request->Claim()->local_executor)) {
            ++supply.preparing_local;
        }
    }
    for (const auto& [id, request] : admission_reservations_->pending) {
        ++supply.pending_admission;
        if (request->ImportedReady()) {
            ++supply.imports;
            ++supply.preparing_local;
        }
    }
    return supply;
}

std::vector<Scheduler::ReadyCandidate> Scheduler::ReadyCandidates() const {
    std::vector<ReadyCandidate> candidates;
    if (!config_.require_ready_claim) return candidates;
    for (const auto& request : requests_) {
        if (isUnclaimedReady(*request)) {
            candidates.push_back(
                {request->Id(), request->AdmissionId(), request->RequestPoolIndex(), request->ReadySequence()});
        }
    }
    std::ranges::sort(candidates, {}, &ReadyCandidate::ready_sequence);
    return candidates;
}

bool Scheduler::ClaimReady(const std::string& request_id, std::uint64_t admission_id, const std::string& claim_id,
                           const std::string& executor_id, const std::string& reservation_id, bool local_executor) {
    Request* request = findRequest(request_id);
    if (!config_.require_ready_claim || !request || request->AdmissionId() != admission_id || claim_id.empty() ||
        executor_id.empty() || reservation_id.empty())
        return false;
    if (request->Claim()) {
        return request->IsAnyOf<fsm::PrefillDone, fsm::Decoding>() &&
               request->Claim()->local_executor == local_executor &&
               sameClaim(*request, claim_id, executor_id, reservation_id);
    }
    if (!request->Is<fsm::PrefillDone>() || request->RemainingNewTokens() == 0) return false;
    if (!local_executor) {
        if (request->ImportedReady()) return false;
        const ReadySupplySnapshot supply = ReadySupply();
        if (supply.unclaimed + supply.preparing_local + supply.accepted_waiting <= supply.free_execution) return false;
    }
    request->HoldReadyClaim({claim_id, executor_id, reservation_id, local_executor});
    return true;
}

bool Scheduler::AcceptReady(const std::string& request_id, std::uint64_t admission_id, const std::string& claim_id,
                            const std::string& executor_id, const std::string& reservation_id) {
    Request* request = findRequest(request_id);
    if (!request || request->AdmissionId() != admission_id ||
        !sameClaim(*request, claim_id, executor_id, reservation_id) || !request->Claim()->local_executor ||
        !request->IsAnyOf<fsm::PrefillDone, fsm::Decoding>())
        return false;
    request->AcceptReadyClaim();
    return true;
}

bool Scheduler::RetireReady(const std::string& request_id, std::uint64_t admission_id, const std::string& claim_id,
                            const std::string& executor_id, const std::string& reservation_id) {
    Request* request = findRequest(request_id);
    if (!request || request->AdmissionId() != admission_id ||
        !sameClaim(*request, claim_id, executor_id, reservation_id) || !request->ExportingReady())
        return false;
    if (request->Is<fsm::Finished>()) return true;
    if (request->Is<fsm::PrefillDone>()) request->Apply(fsm::StopPdTransferEvent{});
    if (!request->Is<fsm::PdTransferring>()) return false;
    request->Apply(fsm::TransferStoppedEvent{&coordinator_});
    return true;
}

void Scheduler::markReady(Request& request, std::int32_t bootstrap_token) {
    if (bootstrap_token < 0) throw std::invalid_argument("a Ready landing requires a nonnegative bootstrap token");
    if (config_.require_ready_claim) {
        if (ready_sequence_ == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("Ready sequence exhausted");
        request.MarkReady(++ready_sequence_);
    }
    request.Apply(fsm::RemotePrefillDoneEvent{bootstrap_token});
}

bool Scheduler::CompleteReadyImport(const std::string& request_id, std::uint64_t admission_id,
                                    std::int32_t bootstrap_token) {
    Request* request = findRequest(request_id);
    if (!request || !request->ImportedReady() || request->AdmissionId() != admission_id) return false;
    if (request->IsAnyOf<fsm::PrefillDone, fsm::Decoding>()) {
        return bootstrap_token == request->TokenSlice(request->PrefillSize(), 1).front();
    }
    if (!request->Is<fsm::RemotePrefilling>()) return false;
    markReady(*request, bootstrap_token);
    return true;
}

bool Scheduler::RetireReadyImport(const std::string& request_id, std::uint64_t admission_id) {
    Request* request = findRequest(request_id);
    if (!request || !request->ImportedReady() || request->AdmissionId() != admission_id) return false;
    if (request->Is<fsm::Finished>()) return true;
    if (!request->Is<fsm::PdTransferring>()) return false;
    request->Apply(fsm::TransferStoppedEvent{&coordinator_});
    return true;
}

}  // namespace tokenspeed

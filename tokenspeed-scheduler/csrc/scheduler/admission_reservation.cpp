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

#include "scheduler/admission_reservation.h"

#include <utility>

#include "scheduler/request.h"
#include "scheduler/scheduler.h"

namespace tokenspeed {

namespace fsm {

AdmissionResources::AdmissionResources(TokenContainer* tokens, std::int32_t granularity)
    : token_container{tokens}, prefix_granularity{granularity} {}
AdmissionResources::AdmissionResources(AdmissionResources&&) noexcept = default;
AdmissionResources& AdmissionResources::operator=(AdmissionResources&&) noexcept = default;
AdmissionResources::~AdmissionResources() = default;

}  // namespace fsm

AdmissionReservation::AdmissionReservation(Scheduler& owner, std::shared_ptr<AdmissionReservations> registrations,
                                           RequestSpec spec, std::unique_ptr<Request> request)
    : owner_{&owner}, registrations_{std::move(registrations)}, spec_{std::move(spec)}, request_{std::move(request)} {
    const bool inserted = registrations_->pending.emplace(spec_.request_id, request_.get()).second;
    FatalCheck(inserted, "an admission reservation registered the same request twice");
}

AdmissionReservation::~AdmissionReservation() {
    if (request_) registrations_->pending.erase(spec_.request_id);
}

std::unique_ptr<Request> AdmissionReservation::TakeRequest() {
    registrations_->pending.erase(spec_.request_id);
    return std::move(request_);
}

}  // namespace tokenspeed

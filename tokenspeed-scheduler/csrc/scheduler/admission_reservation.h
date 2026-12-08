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

#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "fsm/forward_events.h"
#include "scheduler/execution_plan.h"
#include "scheduler/request_spec.h"

namespace tokenspeed {

class Request;
class Scheduler;

// The ordinary first-chunk event already owns every allocated page. Delaying
// its execution preserves that ownership while grammar/bootstrap is pending.
struct PreparedAdmission {
    fsm::SchedulePrefillFirstChunkEvent event;
    ExecutionPlan plan;
    bool state_prefix_cached;
};

class AdmissionBusy : public std::runtime_error {
public:
    AdmissionBusy() : std::runtime_error("Scheduler: Ready admission capacity is busy") {}
};

// Identity registration only: capacity is owned by the request's actual slot
// and block tables, never by this index or a second logical budget.
struct AdmissionReservations {
    std::unordered_map<std::string, Request*> pending;
};

// A scheduler must outlive its reservations, just as it must outlive its
// request-pool indexes and cache block references. No transfer is submitted
// while this guard is outside the scheduler; dropping it rolls admission back.
class AdmissionReservation {
public:
    AdmissionReservation(const AdmissionReservation&) = delete;
    AdmissionReservation& operator=(const AdmissionReservation&) = delete;
    ~AdmissionReservation();

private:
    friend class Scheduler;
    AdmissionReservation(Scheduler& owner, std::shared_ptr<AdmissionReservations> registrations, RequestSpec spec,
                         std::unique_ptr<Request> request);
    std::unique_ptr<Request> TakeRequest();

    Scheduler* owner_;
    std::shared_ptr<AdmissionReservations> registrations_;
    RequestSpec spec_;
    std::unique_ptr<Request> request_;
};

}  // namespace tokenspeed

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

#include "fsm/pd_events.h"

#include <array>
#include <utility>
#include <vector>

#include "core/token_container.h"
#include "fsm/pd_states.h"
#include "fsm/storage_states.h"
#include "scheduler/operations/cache.h"
#include "utils.h"

namespace tokenspeed {
namespace fsm {

Submitted BootstrappedEvent::operator()(Bootstrapping&& state) {
    return Submitted{std::move(state.admission)};
}

Prefetching BootstrappedEvent::operator()(Prefetching&& state) {
    if (auto* pending = std::get_if<Bootstrapping>(&state.continuation)) {
        state.continuation = Submitted{std::move(pending->admission)};
    }
    return std::move(state);
}

PrefillDone DestinationReadyEvent::operator()(PrefillAwaitingDestination&& state) {
    return PrefillDone{std::move(state.resources), state.window, state.ReserveNumTokensInNextScheduleEvent()};
}

Finished SucceededEvent::operator()(Decoding&& /*state*/) {
    return Finished{};
}

PrefillDone RemotePrefillDoneEvent::operator()(RemotePrefilling&& state) {
    PrefillDone prefill_done{std::move(state.resources), state.window, state.ReserveNumTokensInNextScheduleEvent()};
    const std::array<std::int32_t, 1> token{bootstrap_token};
    prefill_done.ExtendResultTokens(token);
    return prefill_done;
}

Finished TransferStoppedEvent::operator()(PdTransferring&& state) {
    _assert(coordinator_ != nullptr, "TransferStoppedEvent requires a cache coordinator");
    // A local forward still out against the pages is ordered ahead of any
    // reuse on the device stream, as at an abort; only the transfer was not.
    FreeRequest(*coordinator_, state.resources.block_tables);
    return Finished{};
}

}  // namespace fsm
}  // namespace tokenspeed

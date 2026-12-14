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

#include <type_traits>
#include <utility>
#include <variant>

#include "fsm/forward_states.h"
#include "fsm/pd_states.h"
#include "fsm/peer_states.h"
#include "fsm/storage_states.h"
#include "utils.h"

// Put resources into each particular state
namespace tokenspeed::fsm {

using State = std::variant<Bootstrapping, Submitted, Prefetching, PeerLooking, Prefilling, RemotePrefilling,
                           PrefillAwaitingResult, PrefillAwaitingDestination, PrefillDone, Decoding, PdTransferring,
                           Retracted, Restoring, Finishing, Finished>;

static_assert(std::is_nothrow_move_constructible_v<State> && std::is_nothrow_move_assignable_v<State>,
              "fsm::State must be nothrow-movable so std::variant transitions never copy or go valueless");

inline State ToState(State&& state) noexcept {
    return std::move(state);
}

template <typename StateT>
    requires IsAlternativeOf<std::remove_cvref_t<StateT>, State>
inline State ToState(StateT&& state) noexcept(std::is_nothrow_constructible_v<State, StateT&&>) {
    return State{std::forward<StateT>(state)};
}

template <typename... StateTs>
inline State ToState(std::variant<StateTs...>&& state) noexcept {
    return std::visit([](auto&& inner) noexcept -> State { return State{std::forward<decltype(inner)>(inner)}; },
                      std::move(state));
}

}  // namespace tokenspeed::fsm

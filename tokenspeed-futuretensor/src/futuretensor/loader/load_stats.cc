// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/load_stats.h"

#include <fmt/format.h>

namespace futuretensor {

LoadSummary LoadStats::Summary() const {
  LoadSummary summary{
      {"open_files_ns", open_files_ns},
      {"allocate_staging_ns", allocate_staging_ns},
      {"allocate_device_ns", allocate_device_ns},
      {"open_ns", open_ns},
      {"register_window_ns", register_window_ns},
      {"join_ns", join_ns},
      {"destroy_buffers_ns", destroy_buffers_ns},
      {"close_ns", close_ns},
      {"lifetime_ns", lifetime_ns},
      {"read_bytes", read_bytes.value()},
      {"read_retries", read_retries.value()},
      {"copied_bytes", copied_bytes.value()},
      {"put_bytes", put_bytes.value()},
      {"received_bytes", received_bytes.value()},
  };
  const babylon::ConcurrentSummer::Summary delivered_totals = delivered.value();
  summary.emplace_back("delivered_tensors", static_cast<std::int64_t>(delivered_totals.num));
  summary.emplace_back("delivered_bytes", delivered_totals.sum);
  consumer_hold.AppendTo(summary, "consumer_hold");
  next_wait.AppendTo(summary, "next_wait");
  claim.AppendTo(summary, "claim");
  read_chunk.AppendTo(summary, "read_chunk");
  io_slots.AppendTo(summary, "io_slots");
  staging_bytes.AppendTo(summary, "staging_bytes");
  copy.AppendTo(summary, "copy");
  put.AppendTo(summary, "put");
  wait.AppendTo(summary, "wait");
  device_bytes.AppendTo(summary, "device_bytes");
  offer_wait.AppendTo(summary, "offer_wait");
  transfer_hop.AppendTo(summary, "transfer_hop");
  put_request.AppendTo(summary, "put_request");
  waiting_offers.AppendTo(summary, "waiting_offers");
  summary.emplace_back("offers_received", offers_received.value());
  summary.emplace_back("forwarded_tensors", forwarded_tensors.value());
  summary.emplace_back("forwarded_bytes", forwarded_bytes.value());
  control.handshake.AppendTo(summary, "control_handshake");
  control.frame_queue.AppendTo(summary, "control_frame_queue");
  drain.AppendTo(summary, "drain");
  summary.emplace_back("control_frames_sent", control.sent.frames.value());
  summary.emplace_back("control_frames_received", control.received.frames.value());
  summary.emplace_back("control_bytes_sent", control.sent.bytes.value());
  summary.emplace_back("control_bytes_received", control.received.bytes.value());
  summary.emplace_back("control_replies_sent", control.sent.replies.value());
  summary.emplace_back("control_replies_received", control.received.replies.value());
  summary.emplace_back("control_outgoing_connections", control.outgoing_connections.value());
  summary.emplace_back("control_incoming_connections", control.incoming_connections.value());
  summary.emplace_back("control_outgoing_queue_peak", control.outgoing_queue_peak.value());
  summary.emplace_back("control_submitted_queue_peak", control.submitted_queue_peak.value());
  const auto append_kind = [&](std::string_view name, ControlKind kind) {
    summary.emplace_back(fmt::format("control_sent_{}", name), control.sent.Count(kind));
    summary.emplace_back(fmt::format("control_received_{}", name), control.received.Count(kind));
  };
  append_kind("claim", ControlKind::kClaim);
  append_kind("offer", ControlKind::kTransferOffer);
  append_kind("drained", ControlKind::kRankDrained);
  append_kind("failed", ControlKind::kFailed);
  append_kind("shutdown", ControlKind::kShutdown);
  append_kind("put", ControlKind::kPut);
  return summary;
}

}  // namespace futuretensor

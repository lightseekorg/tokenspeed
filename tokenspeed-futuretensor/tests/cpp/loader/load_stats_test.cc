// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/load_stats.h"

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>

#include "base/test_macros.h"
#include "futuretensor/base/stats.h"
#include "futuretensor/control/control_protocol.h"

namespace futuretensor::test {

namespace {

// The keys of the FUTURETENSOR_LOAD JSON line in the order they are printed, which AGENTS.md keeps unchanged.
// Each value is what Summary() reports under that key after Populate().
LoadSummary PopulatedSummary() {
  return {
      {"open_files_ns", 2},
      {"allocate_staging_ns", 3},
      {"allocate_device_ns", 4},
      {"open_ns", 5},
      {"register_window_ns", 6},
      {"join_ns", 7},
      {"destroy_buffers_ns", 8},
      {"close_ns", 9},
      {"lifetime_ns", 10},
      {"read_bytes", 11},
      {"read_retries", 12},
      {"copied_bytes", 13},
      {"put_bytes", 14},
      {"received_bytes", 15},
      {"delivered_tensors", 2},
      {"delivered_bytes", 1700},
      {"consumer_hold_count", 2},
      {"consumer_hold_total_ns", 2001},
      {"consumer_hold_max_ns", 2000},
      {"next_wait_count", 2},
      {"next_wait_total_ns", 2101},
      {"next_wait_max_ns", 2100},
      {"claim_count", 2},
      {"claim_total_ns", 2201},
      {"claim_max_ns", 2200},
      {"read_chunk_count", 2},
      {"read_chunk_total_ns", 2301},
      {"read_chunk_max_ns", 2300},
      {"io_slots_peak", 24},
      {"io_slots_mean", 18},
      {"staging_bytes_peak", 26 * 1024},
      {"staging_bytes_mean", 26 * 768},
      {"copy_count", 2},
      {"copy_total_ns", 2601},
      {"copy_max_ns", 2600},
      {"put_count", 2},
      {"put_total_ns", 2701},
      {"put_max_ns", 2700},
      {"wait_count", 2},
      {"wait_total_ns", 2801},
      {"wait_max_ns", 2800},
      {"device_bytes_peak", 30 * 1024},
      {"device_bytes_mean", 30 * 768},
      {"offer_wait_count", 2},
      {"offer_wait_total_ns", 3001},
      {"offer_wait_max_ns", 3000},
      {"transfer_hop_count", 2},
      {"transfer_hop_total_ns", 3101},
      {"transfer_hop_max_ns", 3100},
      {"put_request_count", 2},
      {"put_request_total_ns", 3201},
      {"put_request_max_ns", 3200},
      {"waiting_offers_peak", 40},
      {"waiting_offers_mean", 30},
      {"offers_received", 34},
      {"forwarded_tensors", 35},
      {"forwarded_bytes", 36},
      {"control_handshake_count", 2},
      {"control_handshake_total_ns", 3701},
      {"control_handshake_max_ns", 3700},
      {"control_frame_queue_count", 2},
      {"control_frame_queue_total_ns", 3801},
      {"control_frame_queue_max_ns", 3800},
      {"drain_count", 2},
      {"drain_total_ns", 3901},
      {"drain_max_ns", 3900},
      {"control_frames_sent", 21},
      {"control_frames_received", 27},
      {"control_bytes_sent", 21 * 32 + 3 * 8},
      {"control_bytes_received", 27 * 32 + 5 * 8},
      {"control_replies_sent", 1},
      {"control_replies_received", 2},
      {"control_outgoing_connections", 44},
      {"control_incoming_connections", 45},
      {"control_outgoing_queue_peak", 46},
      {"control_submitted_queue_peak", 47},
      {"control_sent_claim", 1},
      {"control_received_claim", 2},
      {"control_sent_offer", 2},
      {"control_received_offer", 3},
      {"control_sent_drained", 3},
      {"control_received_drained", 4},
      {"control_sent_failed", 4},
      {"control_received_failed", 5},
      {"control_sent_shutdown", 5},
      {"control_received_shutdown", 6},
      {"control_sent_put", 6},
      {"control_received_put", 7},
  };
}

// Two durations that differ by one give each DurationStat its own total and maximum.
void RecordDurations(DurationStat& stat, std::int64_t longest_ns) {
  stat.Record(1);
  stat.Record(longest_ns);
}

// In use for one microsecond at half the peak, then for one at the peak: the mean is three quarters of it.
// Byte peaks are an even number of KiB, the unit their means are weighted in.
void RecordOccupancy(OccupancyStat& stat, std::int64_t peak) {
  stat.Add(peak / 2, 1000);
  stat.Add(peak / 2, 2000);
  stat.Add(-peak, 3000);
}

// `count` frames of one kind. The first carries `tail_words` and the last `replies` are replies.
void RecordFrames(ControlFrameStats& stats, ControlKind kind, int count, std::size_t tail_words, int replies) {
  for (int i = 0; i < count; ++i) {
    ControlFrame frame{.kind = kind, .is_reply = i >= count - replies};
    frame.tail.resize(i == 0 ? tail_words : 0);
    stats.Record(frame);
  }
}

void Populate(LoadStats& stats) {
  // The summary leaves out when the loader was created.
  stats.created_ns = 1;
  stats.open_files_ns = 2;
  stats.allocate_staging_ns = 3;
  stats.allocate_device_ns = 4;
  stats.open_ns = 5;
  stats.register_window_ns = 6;
  stats.join_ns = 7;
  stats.destroy_buffers_ns = 8;
  stats.close_ns = 9;
  stats.lifetime_ns = 10;
  stats.read_bytes << 11;
  stats.read_retries << 12;
  stats.copied_bytes << 13;
  stats.put_bytes << 14;
  stats.received_bytes << 15;
  stats.delivered << 1600;
  stats.delivered << 100;
  RecordDurations(stats.consumer_hold, 2000);
  RecordDurations(stats.next_wait, 2100);
  RecordDurations(stats.claim, 2200);
  RecordDurations(stats.read_chunk, 2300);
  RecordOccupancy(stats.io_slots, 24);
  RecordOccupancy(stats.staging_bytes, 26 * 1024);
  RecordDurations(stats.copy, 2600);
  RecordDurations(stats.put, 2700);
  RecordDurations(stats.wait, 2800);
  RecordOccupancy(stats.device_bytes, 30 * 1024);
  RecordDurations(stats.offer_wait, 3000);
  RecordDurations(stats.transfer_hop, 3100);
  RecordDurations(stats.put_request, 3200);
  RecordOccupancy(stats.waiting_offers, 40);
  stats.offers_received << 34;
  stats.forwarded_tensors << 35;
  stats.forwarded_bytes << 36;
  RecordDurations(stats.control.handshake, 3700);
  RecordDurations(stats.control.frame_queue, 3800);
  RecordDurations(stats.drain, 3900);
  stats.control.outgoing_connections << 44;
  stats.control.incoming_connections << 45;
  stats.control.outgoing_queue_peak << 46;
  stats.control.submitted_queue_peak << 47;
  // One to six frames sent and two to seven received, by kind in wire order.
  int sent_frames = 1;
  for (const ControlKind kind : {ControlKind::kClaim, ControlKind::kTransferOffer, ControlKind::kRankDrained,
                                 ControlKind::kFailed, ControlKind::kShutdown, ControlKind::kPut}) {
    const bool is_claim = kind == ControlKind::kClaim;
    RecordFrames(stats.control.sent, kind, sent_frames, is_claim ? 3 : 0, is_claim ? 1 : 0);
    RecordFrames(stats.control.received, kind, sent_frames + 1, is_claim ? 5 : 0, is_claim ? 2 : 0);
    ++sent_frames;
  }
}

}  // namespace

CATCH_TEST_CASE("LoadStatsTest.SummaryReportsEachCounterUnderItsFrozenKey") {
  LoadStats stats;
  Populate(stats);
  const LoadSummary summary = stats.Summary();
  const LoadSummary expected = PopulatedSummary();
  CATCH_REQUIRE(summary.size() == expected.size());
  for (std::size_t i = 0; i < summary.size(); ++i) {
    CATCH_CAPTURE(i, expected[i].first);
    CATCH_CHECK(summary[i] == expected[i]);
  }
}

CATCH_TEST_CASE("LoadStatsTest.SummaryOfAnIdleLoadListsEveryKeyOnceWithZero") {
  LoadStats stats;
  const LoadSummary summary = stats.Summary();
  const LoadSummary expected = PopulatedSummary();
  CATCH_REQUIRE(summary.size() == expected.size());
  std::set<std::string> keys;
  for (std::size_t i = 0; i < summary.size(); ++i) {
    CATCH_CAPTURE(i, summary[i].first);
    CATCH_CHECK(summary[i].first == expected[i].first);
    CATCH_CHECK(summary[i].second == 0);
    // The Python binding turns the summary into a dict, where a repeated key would hide a counter.
    CATCH_CHECK(keys.insert(summary[i].first).second);
  }
}

}  // namespace futuretensor::test

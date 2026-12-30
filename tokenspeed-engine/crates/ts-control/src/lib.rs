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

//! The engine's control plane for one rank: admitting requests, the
//! scheduling loop, committing forward results, the control operations and
//! the disaggregated transfers' bookkeeping; and an EPD encode rank's loop
//! ([`encode`]).

#![forbid(unsafe_code)]

pub mod batch_log;
pub mod cache_ops;
pub mod calls;
mod codec;
pub mod control;
pub mod disk;
pub mod encode;
mod epd_admission;
pub mod eplb;
pub mod event_loop;
mod forward_health;
pub mod grammar;
pub mod health;
pub mod image_shm;
pub mod ingress;
pub mod json_framing;
pub mod kv_events;
pub mod l3;
pub mod output;
pub mod peer;
pub mod prefill_work;
pub mod relay;
pub mod request;
pub mod request_stats;
mod request_timing;
pub mod sampling;
pub mod shared_l2;
pub mod startup;
pub mod trace;
pub mod transport;

/// Convert a scheduler transfer batch view into the PD peer's batch rows.
pub fn batch_rows(view: ts_scheduler::TransferBatchView) -> ts_pd::BatchRows {
    let spec_candidate_ids = view
        .spec_candidate_offsets
        .windows(2)
        .map(|bounds| view.spec_candidate_ids[bounds[0]..bounds[1]].to_vec())
        .collect();
    let tables: ts_pd::layout::manifest::BlockTables = view
        .block_tables
        .into_iter()
        .map(|table| {
            let blocks = table.blocks.into_iter().map(i64::from).collect();
            (
                table.group_id,
                ts_pd::layout::manifest::BlockTable {
                    columns: table.columns,
                    blocks,
                },
            )
        })
        .collect();
    ts_pd::BatchRows {
        request_ids: view.request_ids,
        request_pool_indices: view.request_pool_indices,
        input_lengths: view.input_lengths,
        prefill_lengths: view.prefill_lengths,
        extend_prefix_lens: view.extend_prefix_lens,
        state_prefix_cached: view.state_prefix_cached,
        decode_input_ids: view.decode_input_ids,
        spec_candidate_ids,
        num_extends: view.num_extends,
        tables,
    }
}

#[cfg(test)]
fn init_test_scheduler() {
    use pyo3::Python;
    use std::sync::Once;
    static START: Once = Once::new();
    START.call_once(|| {
        // The test binary is not in a Python prefix; point at the one the
        // crate was built against.
        std::env::set_var("PYTHONHOME", env!("TS_CONTROL_TEST_PYTHONHOME"));
        Python::initialize();
        // The scheduler's module, loaded once: the tests' threads find it
        // loaded.
        Python::attach(|py| ts_scheduler::python_module(py).map(drop)).unwrap();
    });
}

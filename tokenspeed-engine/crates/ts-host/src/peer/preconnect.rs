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

//! Warm transfer sessions during KV resume, before publishing any layout.

use std::{sync::Arc, time::Instant};

use pyo3::{prelude::*, types::PyDict};
use ts_collective::{Group, Mesh};
use ts_mooncake::Engine;

use super::NativeRegistration;

const BYTES: usize = 4096;

// The engine owns the pinned allocation through deregistration, including
// quarantine. No model, KV or staging addresses participate in a warmup.
struct Buffer {
    address: u64,
    tensor: Arc<Py<PyAny>>,
}

impl Buffer {
    fn register(
        registration: &mut NativeRegistration,
        engine: &Engine,
        value: usize,
    ) -> Result<Self, String> {
        let (address, tensor) = Python::attach(|py| -> PyResult<_> {
            let torch = py.import("torch")?;
            let options = PyDict::new(py);
            options.set_item("device", "cpu")?;
            options.set_item("dtype", torch.getattr("int64")?)?;
            options.set_item("pin_memory", true)?;
            let data = torch.call_method("full", ((BYTES / 8,), value), Some(&options))?;
            let address = data.call_method0("data_ptr")?.extract::<usize>()?;
            Ok((address, Arc::new(data.unbind())))
        })
        .map_err(|e| e.to_string())?;
        engine
            .register_owned(address, BYTES, tensor.clone())
            .map_err(|e| e.to_string())?;
        registration.regions.push(address);
        Ok(Self {
            address: address as u64,
            tensor,
        })
    }

    fn verify(&self, value: usize) -> Result<(), String> {
        let matches = Python::attach(|py| -> PyResult<bool> {
            self.tensor
                .bind(py)
                .call_method1("eq", (value,))?
                .call_method0("all")?
                .call_method0("item")?
                .extract()
        })
        .map_err(|e| e.to_string())?;
        if !matches {
            return Err("peer preconnect returned unexpected data".into());
        }
        Ok(())
    }
}

// Even a rank that skips the rotation participates in the agreement. No
// rank may start registration while another has already left the collective.
fn agree(
    mesh: &mut Mesh,
    domain: &Group,
    requested: bool,
    accepts_reads: bool,
) -> Result<bool, String> {
    let enabled = requested && accepts_reads;
    let flags = mesh
        .all_gather_i64(domain, &[i64::from(requested), i64::from(enabled)])
        .map_err(|e| e.to_string())?;
    if flags.iter().any(|v| v != &flags[0]) {
        return Err("inconsistent peer preconnect settings across the memory domain".into());
    }
    Ok(enabled)
}

pub(super) fn warm(
    registration: &mut NativeRegistration,
    mesh: &mut Mesh,
    domain: &Group,
) -> Result<(), String> {
    if domain.size() < 2 {
        return Ok(());
    }
    if !agree(
        mesh,
        domain,
        registration.preconnect,
        registration.accepts_reads,
    )? {
        return Ok(());
    }
    let start = Instant::now();
    let rank = domain.index();
    let buffers = (|| -> Result<_, String> {
        let engine = registration
            .reader
            .0
            .read()
            .clone()
            .ok_or("missing restored peer engine")?;
        let source = Buffer::register(registration, &engine, rank + 1)?;
        let sink = Buffer::register(registration, &engine, 0)?;
        Ok((engine, source, sink))
    })();
    // An empty record tells every member to leave before any reads begin.
    let payload = buffers
        .as_ref()
        .map_err(Clone::clone)
        .and_then(|(engine, source, _)| {
            serde_json::to_vec(&(engine.session_id(), source.address)).map_err(|e| e.to_string())
        });
    let records = mesh
        .all_gather(domain, payload.as_deref().unwrap_or_default())
        .map_err(|e| e.to_string())?;
    if records.iter().any(Vec::is_empty) {
        return Err(payload
            .err()
            .unwrap_or_else(|| "a peer could not register its preconnect buffers".into()));
    }
    let (engine, _, sink) = buffers?;
    let peers = records
        .iter()
        .map(|record| serde_json::from_slice::<(String, u64)>(record))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    let result = rotate(mesh, domain, |peer| {
        let (session, src) = &peers[peer];
        engine
            .read(session, &[*src], &[sink.address], &[BYTES as u64])
            .map_err(|e| e.to_string())?;
        sink.verify(peer + 1)
    });
    if result.is_err() {
        // Native retirement is uncertain after a failed read or agreement.
        engine.quarantine();
    }
    result?;
    tracing::info!(
        rank,
        peers = domain.size() - 1,
        elapsed_ms = start.elapsed().as_millis(),
        "restored peer links ready"
    );
    Ok(())
}

// Every step is a permutation: a rank serves one read and issues one read.
// Agree on the result before another step can overwrite a destination.
fn rotate(
    mesh: &mut Mesh,
    domain: &Group,
    mut read: impl FnMut(usize) -> Result<(), String>,
) -> Result<(), String> {
    for step in 1..domain.size() {
        let peer = (domain.index() + step) % domain.size();
        let result = read(peer);
        let votes = mesh
            .all_gather_i64(domain, &[i64::from(result.is_ok())])
            .map_err(|e| e.to_string())?;
        if votes.iter().any(|v| v[0] == 0) {
            return Err(result.err().unwrap_or_else(|| {
                format!("peer preconnect failed at step {step} on another rank")
            }));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{thread, time::Duration};
    use ts_collective::Listener;

    fn run(size: usize, fail: Option<(usize, usize)>, readers: usize) -> Vec<(Vec<usize>, bool)> {
        let listeners: Vec<_> = (0..size)
            .map(|_| Listener::bind("127.0.0.1").unwrap())
            .collect();
        let addresses: Vec<_> = listeners
            .iter()
            .map(|l| format!("127.0.0.1:{}", l.port().unwrap()))
            .collect();
        let jobs: Vec<_> = listeners
            .into_iter()
            .enumerate()
            .map(|(rank, listener)| {
                let addrs = addresses.clone();
                thread::spawn(move || {
                    let mut mesh =
                        Mesh::connect(rank, listener, &addrs, Duration::from_secs(5)).unwrap();
                    let domain = Group::new(0, (0..size).collect(), rank).unwrap();
                    let mut visited = Vec::new();
                    match agree(&mut mesh, &domain, true, rank < readers) {
                        Ok(false) => return (visited, true),
                        Err(_) => return (visited, false),
                        Ok(true) => {}
                    }
                    let result = rotate(&mut mesh, &domain, |peer| {
                        visited.push(peer);
                        if fail == Some((rank, peer)) {
                            Err("read failed".into())
                        } else {
                            Ok(())
                        }
                    });
                    (visited, result.is_ok())
                })
            })
            .collect();
        jobs.into_iter().map(|job| job.join().unwrap()).collect()
    }
    #[test]
    fn decode_only_skips_rotation_and_mixed_flags_fail_together() {
        for (readers, expected) in [(0, true), (1, false)] {
            let rows = run(3, None, readers);
            assert!(rows
                .iter()
                .all(|(peers, ok)| peers.is_empty() && *ok == expected));
        }
    }

    #[test]
    fn every_direction_once_without_hotspots() {
        for n in [1, 2, 3, 4, 8] {
            let rows = run(n, None, n);
            for (rank, (peers, ok)) in rows.iter().enumerate() {
                assert!(ok);
                let mut sorted = peers.clone();
                sorted.sort_unstable();
                assert_eq!(sorted, (0..n).filter(|&p| p != rank).collect::<Vec<_>>());
            }
            for step in 0..n - 1 {
                let mut served: Vec<_> = rows.iter().map(|row| row.0[step]).collect();
                served.sort_unstable();
                assert_eq!(served, (0..n).collect::<Vec<_>>());
            }
        }
    }
    #[test]
    fn a_failed_direction_stops_every_rank_at_the_same_step() {
        let rows = run(4, Some((3, 1)), 4);
        assert!(rows.iter().all(|(peers, ok)| !ok && peers.len() == 2));
    }
}

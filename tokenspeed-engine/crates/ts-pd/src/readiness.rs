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

//! Read-only embedding readiness discovery for early PD. Unknown rooms never
//! acquire transfer state. Only the decode replica owner runs a query worker.
use crate::{bootstrap, decode::join_host_port, BootstrapInfo};
use std::{
    collections::{BTreeMap, VecDeque},
    io,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Weak,
    },
    thread,
    time::{Duration, Instant},
};

const BATCH: usize = 32;
const PERIOD: Duration = Duration::from_millis(100);
const IO_TIMEOUT: Duration = Duration::from_millis(500);

pub(crate) fn serve(
    host: &str,
    stop: Arc<AtomicBool>,
    read: impl Fn(&[u64]) -> Vec<i8> + Send + 'static,
) -> io::Result<(String, String)> {
    let listener = bootstrap::bind(0)?;
    let endpoint = join_host_port(host, listener.local_addr()?.port());
    let instance = crate::new_instance_id()?;
    let identity = instance.clone();
    listener.set_nonblocking(true)?;
    thread::Builder::new()
        .name("ts-epd-status".into())
        .spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let (stream, _) = match listener.accept() {
                    Ok(pair) => pair,
                    Err(_) => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                };
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
                let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
                let Some(req) = bootstrap::read_request(&stream) else {
                    continue;
                };
                if req.method != "GET"
                    || req.path != "/ready"
                    || req.query.get("instance") != Some(&identity)
                {
                    bootstrap::reply(&stream, 409, "text/plain", "invalid readiness route");
                    continue;
                }
                let rooms = req.query.get("rooms").and_then(|s| {
                    s.split(',')
                        .take(BATCH + 1)
                        .map(|r| r.parse::<u64>().ok())
                        .collect::<Option<Vec<_>>>()
                });
                if let Some(rooms) = rooms.filter(|r| !r.is_empty() && r.len() <= BATCH) {
                    bootstrap::reply(
                        &stream,
                        200,
                        "application/json",
                        &serde_json::json!(read(&rooms)).to_string(),
                    );
                } else {
                    bootstrap::reply(&stream, 400, "text/plain", "invalid readiness batch");
                }
            }
        })?;
    Ok((endpoint, instance))
}

/// The rank that submitted a query keeps its ticket until the attempt ends.
pub struct Ticket {
    _live: Arc<()>,
}

struct Job {
    id: u64,
    bootstrap: BootstrapInfo,
    live: Weak<()>,
    version: Option<String>,
    deadline: Instant,
}

/// The ordered result names the replica-local attempt id, independent of rid reuse.
pub type Decision = (u64, u64, Result<String, String>);

/// Background discovery, bounded independently of regular PD transfers.
pub struct Queries {
    submit: mpsc::SyncSender<Job>,
    completed: mpsc::Receiver<Decision>,
}

impl Queries {
    /// Start one worker with capacity for the replica's pending attempts.
    pub fn start(limit: usize) -> io::Result<Self> {
        let (submit, input) = mpsc::sync_channel::<Job>(limit);
        let (output, completed) = mpsc::sync_channel(limit);
        thread::Builder::new()
            .name("ts-epd-query".into())
            .spawn(move || {
                let agent = ureq::AgentBuilder::new().timeout(IO_TIMEOUT).build();
                let mut pending = VecDeque::new();
                loop {
                    if pending.is_empty() {
                        match input.recv() {
                            Ok(job) => pending.push_back(job),
                            Err(_) => break,
                        }
                    }
                    pending.extend(input.try_iter().take(limit.saturating_sub(pending.len())));
                    let mut by_node: BTreeMap<String, Vec<Job>> = BTreeMap::new();
                    for job in pending.drain(..pending.len().min(BATCH)) {
                        if job.live.strong_count() == 0 || Instant::now() >= job.deadline {
                            continue;
                        }
                        by_node
                            .entry(join_host_port(&job.bootstrap.host, job.bootstrap.port))
                            .or_default()
                            .push(job);
                    }
                    for (addr, mut jobs) in by_node {
                        let results = probe(&agent, &addr, &mut jobs);
                        for (job, result) in jobs.into_iter().zip(results) {
                            if job.live.strong_count() == 0 {
                                continue;
                            }
                            if let Some(result) = result {
                                if output.send((job.id, job.bootstrap.room, result)).is_err() {
                                    return;
                                }
                            } else {
                                pending.push_back(job);
                            }
                        }
                    }
                    thread::sleep(PERIOD);
                }
            })?;
        Ok(Self { submit, completed })
    }

    /// Start watching one attempt. A full queue refuses only this EPD request.
    pub fn watch(&self, id: u64, bootstrap: BootstrapInfo, deadline: Instant) -> Option<Ticket> {
        let live = Arc::new(());
        self.submit
            .try_send(Job {
                id,
                bootstrap,
                deadline,
                version: None,
                live: Arc::downgrade(&live),
            })
            .ok()?;
        Some(Ticket { _live: live })
    }

    /// Read at most one promotion batch without waiting for the network.
    pub fn decisions(&self) -> impl Iterator<Item = Decision> + '_ {
        self.completed.try_iter().take(BATCH)
    }
}

type Route = (String, Vec<Vec<(String, String)>>);
type Outcome = Option<Result<String, String>>;

fn probe(agent: &ureq::Agent, addr: &str, jobs: &mut [Job]) -> Vec<Outcome> {
    let mut result = vec![None; jobs.len()];
    let response = match agent.get(&format!("http://{addr}/epd-route")).call() {
        Ok(response) => response,
        Err(ureq::Error::Status(404 | 409, _)) => {
            return vec![
                Some(Err("P route does not support embedding admission".into()));
                jobs.len()
            ]
        }
        Err(_) => return result,
    };
    let Ok((version, groups)) = response.into_json::<Route>() else {
        return result;
    };
    if groups.is_empty() {
        return result;
    }
    let mut grouped = BTreeMap::<usize, Vec<usize>>::new();
    for (i, job) in jobs.iter_mut().enumerate() {
        if job.version.get_or_insert_with(|| version.clone()) != &version {
            result[i] = Some(Err("P route changed during embedding admission".into()));
            continue;
        }
        grouped
            .entry((job.bootstrap.room % groups.len() as u64) as usize)
            .or_default()
            .push(i);
    }
    for (group, indices) in grouped {
        let rooms = indices
            .iter()
            .map(|&i| jobs[i].bootstrap.room.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let mut states = vec![1; indices.len()];
        if groups[group].is_empty() {
            continue;
        }
        for (endpoint, instance) in &groups[group] {
            let url = format!("http://{endpoint}/ready?instance={instance}&rooms={rooms}");
            let codes = match agent.get(&url).call() {
                Ok(r) => r.into_json::<Vec<i8>>().ok(),
                Err(ureq::Error::Status(409, _)) => Some(vec![-1; indices.len()]),
                Err(_) => None,
            };
            let codes = codes
                .filter(|v| v.len() == indices.len() && v.iter().all(|v| (-1..=1).contains(v)));
            for (pos, state) in states.iter_mut().enumerate() {
                *state = (*state).min(codes.as_ref().map_or(0, |v| v[pos]));
            }
        }
        for (i, status) in indices.into_iter().zip(states) {
            result[i] = match status {
                1 => Some(Ok(version.clone())),
                -1 => Some(Err(
                    "P rejected the embedding attempt or its route changed".into()
                )),
                _ => None,
            };
        }
    }
    result
}

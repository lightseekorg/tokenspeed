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

//! Peer prefix sharing on the host (`docs/rfcs/0004-peer-prefix-sharing.md`):
//! the endpoint and reads of ts-control's `peer` module, started from the
//! bootstrap's `PeerSharingSettings` (`cache/peer.py`), and the outbox the
//! data plane reports each plan's landing fence through.

use std::{
    collections::HashSet,
    path::PathBuf,
    sync::{Arc, OnceLock},
    time::Duration,
};

use parking_lot::{Mutex, RwLock};
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use ts_collective::{Group, Mesh};
use ts_control::{
    disk::DiskTier,
    peer::{
        geometry::{DeviceField, HostGroup, HostPool, RankGeometry, Spans},
        landing::Timeouts,
        push::{EngineWriter, PushEndpoint, PushSource},
        read::{EngineReader, PageReader},
        registered::{Member, Replica},
        Peer, PeerFence, PeerListener, PeerSettings, PeerTransfers, Registration,
        RegistrationGeometry,
    },
};
use ts_scheduler::Scheduler;

/// Where the data plane tells the host that a plan's landings may be read
/// (`DeviceHandle.execute`).
#[pyclass(frozen, name = "PeerOutbox")]
pub struct Outbox {
    fence: OnceLock<PeerFence>,
}

impl Outbox {
    /// An outbox whose peer starts later.
    pub fn new() -> Self {
        Self {
            fence: OnceLock::new(),
        }
    }
}

#[pymethods]
impl Outbox {
    /// The oldest plan with landings not yet reported ran its device
    /// prerequisites. The forward thread runs this, inside the plan's
    /// execution.
    fn reads_ready(&self) -> PyResult<()> {
        self.fence
            .get()
            .ok_or_else(|| PyRuntimeError::new_err("the host's peer has not started"))?
            .ready();
        Ok(())
    }
}

/// What the bootstrap resolved for this rank.
pub struct Settings {
    peer: PeerSettings,
    node_leaders: Vec<(usize, u32)>,
    bind_host: String,
    port: u16,
    /// The host other replicas reach this rank's push endpoint at.
    push_host: String,
    library: PathBuf,
    local_ip: String,
    protocol: String,
    ib_device: String,
    regions: Vec<(usize, usize)>,
    device: Vec<DeviceField>,
    host: Option<HostPool>,
    contract: Vec<u8>,
    host_bounds: Vec<i64>,
    semantic_id: Vec<u8>,
    source_role: String,
}

fn micros(seconds: f64) -> i64 {
    (seconds.max(0.0) * 1e6) as i64
}

impl Settings {
    /// Whether this peer sharing configuration uses AscendDirect to register
    /// the local Host L2 mapping.
    pub fn owns_cann_host_registration(&self) -> bool {
        self.host.is_some()
            && crate::is_ascend_direct_protocol(&self.protocol)
            && !crate::ascend_direct_buffer_pool_enabled()
    }

    /// The contiguous registered Host L2 region lengths starting at `host.address`.
    pub fn cann_host_region_lengths(&self) -> Option<Vec<usize>> {
        let host = self.host.as_ref()?;
        let mut cursor = usize::try_from(host.address).ok()?;
        let mut lengths = Vec::new();
        for &(addr, len) in &self.regions {
            if addr == cursor && len > 0 {
                lengths.push(len);
                cursor = cursor.checked_add(len)?;
            }
        }
        (!lengths.is_empty()).then_some(lengths)
    }

    /// The weight version the cache namespace starts at.
    pub fn weight_version(&self) -> &str {
        &self.peer.weight_version
    }

    /// The settings of `PeerSharingSettings`, or `None` for None.
    pub fn from_python(settings: &Bound<'_, PyAny>) -> PyResult<Option<Self>> {
        if settings.is_none() {
            return Ok(None);
        }
        let geometry = settings.getattr("geometry")?;
        let RegistrationGeometry {
            device,
            host,
            regions,
            contract,
            host_bounds,
            semantic,
        } = registration_geometry(&geometry)?;
        Ok(Some(Self {
            peer: PeerSettings {
                name: settings.getattr("name")?.extract()?,
                incarnation: settings.getattr("incarnation")?.extract()?,
                deployment_id: settings.getattr("deployment_id")?.extract()?,
                weight_version: settings.getattr("weight_version")?.extract()?,
                timeouts: Timeouts {
                    answer_us: micros(settings.getattr("answer_timeout_s")?.extract()?),
                    quarantine_us: micros(settings.getattr("quarantine_s")?.extract()?),
                    push_us: micros(settings.getattr("push_timeout_s")?.extract()?),
                },
                record_lifetime: Duration::from_secs_f64(
                    settings
                        .getattr("record_lifetime_s")?
                        .extract::<f64>()?
                        .max(0.0),
                ),
            },
            node_leaders: settings.getattr("node_leaders")?.extract()?,
            bind_host: settings.getattr("bind_host")?.extract()?,
            port: settings.getattr("port")?.extract()?,
            push_host: settings.getattr("push_host")?.extract()?,
            library: PathBuf::from(settings.getattr("library")?.extract::<String>()?),
            local_ip: settings.getattr("local_ip")?.extract()?,
            protocol: settings.getattr("protocol")?.extract()?,
            ib_device: settings.getattr("ib_device")?.extract()?,
            regions,
            contract,
            host_bounds,
            semantic_id: semantic.into(),
            source_role: settings.getattr("source_role")?.extract()?,
            device,
            host,
        }))
    }
}

pub(crate) fn registration_geometry(geometry: &Bound<'_, PyAny>) -> PyResult<RegistrationGeometry> {
    let device = geometry
        .getattr("device")?
        .try_iter()?
        .map(|field| {
            let field = field?;
            Ok(DeviceField {
                group_id: field.getattr("group")?.extract()?,
                field_id: field.getattr("field_id")?.extract()?,
                address: field.getattr("address")?.extract()?,
                page_stride: field.getattr("page_stride")?.extract()?,
                bytes: field.getattr("bytes")?.extract()?,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let host = geometry.getattr("host")?;
    let host = if host.is_none() {
        None
    } else {
        Some(HostPool {
            address: host.getattr("address")?.extract()?,
            groups: host
                .getattr("groups")?
                .try_iter()?
                .map(|group| {
                    let group = group?;
                    Ok(HostGroup {
                        parent_bytes: group.getattr("parent_bytes")?.extract()?,
                        packing: group.getattr("packing")?.extract()?,
                        block_bytes: group.getattr("block_bytes")?.extract()?,
                        field_offsets: group.getattr("field_offsets")?.extract()?,
                    })
                })
                .collect::<PyResult<Vec<_>>>()?,
        })
    };
    Ok(RegistrationGeometry {
        device,
        host,
        regions: geometry.getattr("regions")?.extract()?,
        contract: geometry.getattr("transfer_contract")?.extract()?,
        host_bounds: geometry.getattr("host_virtual_bounds")?.extract()?,
        semantic: geometry.getattr("semantic_id")?.extract()?,
    })
}

#[derive(Default)]
struct RemappableReader(RwLock<Option<Arc<ts_mooncake::Engine>>>);

impl PageReader for RemappableReader {
    fn quarantine(&self) {
        if let Some(engine) = self.0.read().as_ref() {
            engine.quarantine();
        }
    }

    fn read(&self, session: &str, spans: &Spans) -> Result<(), String> {
        let engine = self.0.read();
        engine
            .as_ref()
            .ok_or("peer cache is not registered")?
            .read(session, &spans.sources, &spans.destinations, &spans.lengths)
            .map_err(|error| error.to_string())
    }
}

struct NativeRegistration {
    reader: Arc<RemappableReader>,
    library: PathBuf,
    local_ip: String,
    protocol: String,
    ib_device: String,
    regions: Vec<usize>,
    sessions: HashSet<String>,
    push: String,
    accepts_reads: bool,
    cache_owner: Arc<dyn Send + Sync>,
}

// Keep collided listeners alive during selection so the allocator cannot
// repeatedly hand this rank the very same retired port on the next attempt.
const SESSION_ATTEMPTS: usize = 16;

fn open_fresh_session<T>(
    used: &mut HashSet<String>,
    mut open: impl FnMut() -> Result<T, String>,
    name: impl Fn(&T) -> &str,
) -> Result<T, String> {
    let mut collisions = Vec::new();
    for _ in 0..SESSION_ATTEMPTS {
        let session = open()?;
        if used.insert(name(&session).to_owned()) {
            return Ok(session);
        }
        collisions.push(session);
    }
    Err(format!(
        "Mooncake returned retired peer sessions in {SESSION_ATTEMPTS} attempts"
    ))
}

impl Registration for NativeRegistration {
    fn release(&mut self) -> Result<(), String> {
        let mut engine = self.reader.0.write();
        while let Some(&address) = self.regions.last() {
            engine
                .as_ref()
                .expect("registration owns its engine")
                .unregister(address)
                .map_err(|error| error.to_string())?;
            self.regions.pop();
        }
        engine.take();
        Ok(())
    }

    fn prepare(&mut self, geometry: RegistrationGeometry) -> Result<Arc<Replica>, String> {
        let mut current = self.reader.0.write();
        if current.is_some() {
            return Err("the previous peer session still owns registered memory".into());
        }
        let library =
            ts_mooncake::Library::load(&self.library).map_err(|error| error.to_string())?;
        let engine = Arc::new(open_fresh_session(
            &mut self.sessions,
            || {
                ts_mooncake::Engine::start(
                    library.clone(),
                    &self.local_ip,
                    &self.protocol,
                    &self.ib_device,
                )
                .map_err(|error| error.to_string())
            },
            ts_mooncake::Engine::session_id,
        )?);
        let session = engine.session_id().to_owned();
        let member = Member {
            geometry: RankGeometry {
                session,
                device: geometry.device,
                host: geometry.host,
                push: Some(self.push.clone()),
            },
            bounds: geometry.host_bounds,
            disk_bounds: Vec::new(),
            regions: geometry
                .regions
                .iter()
                .map(|&(a, n)| (a as u64, n as u64))
                .collect(),
        };
        let layout = Replica::register(
            geometry.semantic,
            &geometry.contract,
            &[member.encode(0)],
            self.accepts_reads,
        )
        .ok_or("restored peer cache has an invalid registered layout")?;
        *current = Some(engine.clone());
        for (address, length) in geometry.regions {
            engine
                .register_owned(address, length, self.cache_owner.clone())
                .map_err(|error| error.to_string())?;
            self.regions.push(address);
        }
        Ok(Arc::new(layout))
    }
}

/// Start this rank's peer sharing over `scheduler`: its transfer engine with
/// the cache registered, its push endpoint, serving `disk`'s pages when the
/// rank has a Disk tier, the replica's geometries gathered over `mesh` (every
/// member of `replica` calls this), and `outbox` connected to the reads.
#[allow(clippy::too_many_arguments)]
pub fn start(
    settings: Settings,
    mesh: &mut Mesh,
    replica: &Group,
    scheduler: Arc<Mutex<Scheduler>>,
    outbox: &Outbox,
    disk: Option<&DiskTier>,
    remappable: bool,
    cache_owner: Arc<dyn Send + Sync>,
) -> Result<Peer, String> {
    if remappable && (replica.size() != 1 || disk.is_some()) {
        return Err(
            "remappable peer cache requires one member per replica and no Disk tier".into(),
        );
    }
    let library =
        ts_mooncake::Library::load(&settings.library).map_err(|error| error.to_string())?;
    if !library.reads() {
        return Err(format!(
            "{} has no READ entry points: peer prefix sharing needs a \
             tokenspeed-mooncake build with ts_mooncake_read",
            settings.library.display()
        ));
    }
    let engine = ts_mooncake::Engine::start(
        library,
        &settings.local_ip,
        &settings.protocol,
        &settings.ib_device,
    )
    .map_err(|error| error.to_string())?;
    for &(address, length) in &settings.regions {
        engine
            .register_owned(address, length, cache_owner.clone())
            .map_err(|error| error.to_string())?;
    }
    let engine = Arc::new(engine);
    // Every rank answers its own pushes here; one with a Disk tier also
    // pushes its Disk pages from the staging ring, registered for the writes.
    let push = PushEndpoint::bind(
        &settings.bind_host,
        0,
        &settings.push_host,
        settings.peer.incarnation,
    )
    .map_err(|error| error.to_string())?;
    let push_source = disk.and_then(DiskTier::push_source);
    if let Some((_, _, ref ring, _, _)) = push_source {
        engine
            .register_owned(ring.address(), ring.size(), ring.clone())
            .map_err(|error| error.to_string())?;
    }
    let local = RankGeometry {
        session: engine.session_id().to_owned(),
        device: settings.device,
        host: settings.host,
        push: Some(push.name().to_owned()),
    };
    // Agree capability and rank-independent contract before any conditional
    // collective. All ranks participate even when one lacks a pinned identity.
    let mut capability = Vec::new();
    if !settings.contract.is_empty()
        && settings.semantic_id.len() == 32
        && matches!(
            (settings.source_role.as_str(), replica.size()),
            ("prefill" | "null", 1..=256) | ("decode", 1..=256)
        )
    {
        capability.extend_from_slice(&settings.semantic_id);
        capability.extend_from_slice(&settings.contract);
    }
    let capabilities = mesh
        .all_gather(replica, &capability)
        .map_err(|e| e.to_string())?;
    let disk_bounds = match &push_source {
        Some((_, disk_layout, _, _, _)) => disk_layout
            .groups
            .iter()
            .map(|group| {
                let count = disk_layout
                    .num_lcm_blocks
                    .checked_mul(group.packing)?
                    .checked_mul(group.shard_count)?
                    .checked_add(1)?;
                i64::try_from(count).ok()
            })
            .collect::<Option<Vec<_>>>()
            .ok_or("Disk virtual block bound overflow")?,
        None => Vec::new(),
    };
    let registered =
        if !capability.is_empty() && capabilities.iter().all(|other| other == &capability) {
            let member = Member {
                geometry: local.clone(),
                bounds: settings.host_bounds,
                disk_bounds,
                regions: settings
                    .regions
                    .iter()
                    .map(|&(a, n)| (a as u64, n as u64))
                    .collect(),
            };
            let members = mesh
                .all_gather(replica, &member.encode(replica.index()))
                .map_err(|e| e.to_string())?;
            let digest = settings
                .semantic_id
                .as_slice()
                .try_into()
                .map_err(|_| "invalid peer semantic digest")?;
            Some(Arc::new(
                Replica::register(
                    digest,
                    &settings.contract,
                    &members,
                    settings.source_role != "decode",
                )
                .ok_or("invalid registered peer layout")?,
            ))
        } else {
            None
        };
    let layout = registered.ok_or(
        "peer sharing requires a common identity and registered layout on every replica member",
    )?;
    let retirement_bound_ms =
        resolve_retirement_bound_ms(std::env::var("TOKENSPEED_PEER_READ_RETIREMENT_BOUND_MS"))?;
    if let Some((executor, disk_layout, ring, slot_bytes, pack_slots)) = push_source {
        let read_ahead = match std::env::var("TOKENSPEED_PEER_PUSH_READ_AHEAD") {
            Ok(value) => value
                .parse::<usize>()
                .map_err(|error| format!("TOKENSPEED_PEER_PUSH_READ_AHEAD: {error}"))?,
            Err(std::env::VarError::NotPresent) => 24,
            Err(error) => return Err(error.to_string()),
        };
        push.serve_bounded(
            PushSource {
                pack_slots,
                read_ahead,
                verifier: None,
                executor,
                disk_layout,
                ring,
                slot_bytes,
                writer: Arc::new(EngineWriter(engine.clone())),
            },
            std::time::Duration::from_millis(retirement_bound_ms.into()),
        )
        .map_err(|error| error.to_string())?;
    }
    tracing::debug!(
        regions = ?settings
            .regions
            .iter()
            .map(|(address, length)| format!("{address:#x}+{length:#x}"))
            .collect::<Vec<_>>(),
        fields = ?local
            .device
            .iter()
            .map(|field| format!("{}@{:#x}/{:#x}", field.field_id, field.address, field.page_stride))
            .collect::<Vec<_>>(),
        "peer geometry"
    );
    // Replicas read only holders of the same namespace; a mismatch answers
    // as a miss, so the namespace is worth seeing in the log.
    tracing::info!(
        members = replica.size(),
        name = settings.peer.name,
        session = engine.session_id(),
        incarnation = settings.peer.incarnation,
        deployment_id = settings.peer.deployment_id,
        weight_version = settings.peer.weight_version,
        "peer prefix sharing up"
    );
    let listener = if replica.index() == 0 {
        Some(
            PeerListener::bind_node(
                mesh,
                super::PEER_NODE_GROUP,
                &settings.node_leaders,
                &settings.bind_host,
                settings.port,
            )
            .map_err(|error| error.to_string())?,
        )
    } else {
        None
    };
    let (reader, registration): (Arc<dyn PageReader>, Option<NativeRegistration>) = if remappable {
        let reader = Arc::new(RemappableReader::default());
        let registration = NativeRegistration {
            reader: reader.clone(),
            library: settings.library,
            local_ip: settings.local_ip,
            protocol: settings.protocol,
            ib_device: settings.ib_device,
            regions: settings.regions.iter().map(|&(a, _)| a).collect(),
            sessions: HashSet::from([engine.session_id().to_owned()]),
            push: push.name().to_owned(),
            accepts_reads: settings.source_role != "decode",
            cache_owner,
        };
        *reader.0.write() = Some(engine);
        (reader, Some(registration))
    } else {
        (Arc::new(EngineReader(engine)), None)
    };
    let mut peer = Peer::start(
        settings.peer,
        replica.index(),
        layout,
        listener,
        scheduler,
        PeerTransfers {
            reader,
            pusher: Arc::new(push),
        },
        retirement_bound_ms,
    )
    .map_err(|error| error.to_string())?;
    if let Some(registration) = registration {
        peer.enable_memory_transitions(Box::new(registration));
    }
    let progress_mesh = if replica.size() > 1 {
        let listener =
            ts_collective::Listener::bind(&settings.bind_host).map_err(|e| e.to_string())?;
        let port = listener.port().map_err(|e| e.to_string())?;
        let address = format!("{}:{port}", settings.push_host);
        let addresses = mesh
            .all_gather(replica, address.as_bytes())
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(String::from_utf8)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        let rank = replica.index();
        let group =
            Group::new(0, (0..addresses.len()).collect(), rank).map_err(|e| e.to_string())?;
        let transport = Mesh::connect(rank, listener, &addresses, Duration::from_secs(60))
            .map_err(|e| e.to_string())?;
        Some((transport, group))
    } else {
        None
    };
    peer.start_versioned_progress(progress_mesh)
        .map_err(|e| e.to_string())?;
    // A second start would be a second peer; there is one per process.
    if outbox.fence.set(peer.fence()).is_err() {
        return Err("the host's peer started twice".to_owned());
    }
    Ok(peer)
}

fn resolve_retirement_bound_ms(env_var: Result<String, std::env::VarError>) -> Result<u32, String> {
    match env_var {
        Ok(s) => Ok(s
            .parse::<std::num::NonZeroU32>()
            .map_err(|_| "TOKENSPEED_PEER_READ_RETIREMENT_BOUND_MS must be a positive u32")?
            .get()),
        Err(std::env::VarError::NotPresent) => Ok(ts_control::peer::DEFAULT_RETIREMENT_BOUND_MS),
        Err(e) => Err(e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retries_a_retired_session_without_reusing_it() {
        let mut used = HashSet::from(["retired".to_owned()]);
        let mut opened = ["retired", "fresh"].into_iter();
        let session = open_fresh_session(
            &mut used,
            || Ok(opened.next().expect("one collision then a fresh session")),
            |value| value,
        )
        .unwrap();
        assert_eq!(session, "fresh");
        assert_eq!(
            used,
            HashSet::from(["retired".to_owned(), "fresh".to_owned()])
        );
    }

    #[test]
    fn applies_a_bound_to_repeated_session_collisions() {
        let mut used = HashSet::from(["retired".to_owned()]);
        let mut attempts = 0;
        let result = open_fresh_session(
            &mut used,
            || {
                attempts += 1;
                Ok("retired")
            },
            |value| value,
        );
        assert!(result.is_err());
        assert_eq!(attempts, SESSION_ATTEMPTS);
        assert_eq!(used.len(), 1);
    }

    #[test]
    fn retirement_bound_is_shared_by_readers_and_holders() {
        assert_eq!(
            resolve_retirement_bound_ms(Err(std::env::VarError::NotPresent)),
            Ok(300_000)
        );
        assert_eq!(resolve_retirement_bound_ms(Ok("45000".into())), Ok(45_000));
        assert!(resolve_retirement_bound_ms(Ok("0".into())).is_err());
    }

    #[test]
    fn remappable_registration_retains_cache_owner_when_quarantined_and_drops_on_release() {
        use std::sync::atomic::{AtomicBool, Ordering};

        // Compile a minimal C stub implementing the ts_mooncake ABI so the test
        // exercises the real NativeRegistration + RemappableReader + Engine lifecycle.
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ts_host_peer_stub_{}_{}",
            std::process::id(),
            stamp
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("stub.c");
        let lib = dir.join("libstub.so");
        std::fs::write(
            &src,
            r#"
#include <stdint.h>
#include <stdlib.h>
static int next_port = 41000;
int ts_mooncake_abi_version(void) { return 1; }
void* ts_mooncake_create(const char* h, const char* m, const char* p, const char* d) {
    (void)h; (void)m; (void)p; (void)d;
    int* port = (int*)malloc(sizeof(int));
    *port = next_port++;
    return port;
}
void ts_mooncake_destroy(void* raw) { free(raw); }
int ts_mooncake_rpc_port(void* raw) { return *(int*)raw; }
int ts_mooncake_register(void* raw, void* addr, size_t len) {
    (void)raw; (void)addr; (void)len;
    return 0;
}
int ts_mooncake_unregister(void* raw, void* addr) {
    (void)raw; (void)addr;
    return 0;
}
int ts_mooncake_write(void* r, const char* t, const uint64_t* s, const uint64_t* d, const uint64_t* l, size_t n) {
    (void)r; (void)t; (void)s; (void)d; (void)l; (void)n;
    return 0;
}
int ts_mooncake_write_pages(void* r, const char* t, const int64_t* sp, const int64_t* dp, size_t np, const int64_t* f, size_t nf, size_t mb) {
    (void)r; (void)t; (void)sp; (void)dp; (void)np; (void)f; (void)nf; (void)mb;
    return 0;
}
int ts_mooncake_read(void* r, const char* t, const uint64_t* s, const uint64_t* d, const uint64_t* l, size_t n) {
    (void)r; (void)t; (void)s; (void)d; (void)l; (void)n;
    return 0;
}
int ts_mooncake_read_pages(void* r, const char* t, const int64_t* sp, const int64_t* dp, size_t np, const int64_t* f, size_t nf, size_t mb) {
    (void)r; (void)t; (void)sp; (void)dp; (void)np; (void)f; (void)nf; (void)mb;
    return 0;
}
"#,
        )
        .unwrap();
        let status = std::process::Command::new("cc")
            .args(["-shared", "-fPIC", "-o"])
            .arg(&lib)
            .arg(&src)
            .status()
            .expect("compile mooncake test stub");
        assert!(status.success(), "cc failed compiling stub library");

        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let contract = serde_json::json!({
            "plan": {
                "prefix_granularity": 4,
                "lcm_block_bytes": 64,
                "num_lcm_blocks": 8,
                "groups": [
                    { "group_id": "full", "cache_blocks_per_lcm_block": 1, "page_count": 9 }
                ],
                "planes": [
                    { "plane_id": "kv", "bytes_per_lcm_block": 64, "arena_offset_bytes": 0 }
                ],
                "fields": [
                    {
                        "group_id": "full",
                        "field_id": "layer.0.kv",
                        "plane_id": "kv",
                        "shape": [4, 16],
                        "dtype": "uint8",
                        "field_offset_bytes": 0,
                        "page_stride_bytes": 64
                    }
                ]
            },
            "group_specs": [
                {
                    "group_id": "full",
                    "attn_kind": "full_history",
                    "rows_per_page": 4,
                    "entry_stride_tokens": 1,
                    "replayable": false,
                    "transfer_policy": "full_suffix",
                    "shard_count": 1
                }
            ],
            "transfer_schema": {
                "fields": []
            }
        })
        .to_string()
        .into_bytes();

        let make_geometry = |addr: usize| RegistrationGeometry {
            device: vec![DeviceField {
                group_id: 0,
                field_id: "layer.0.kv".into(),
                address: addr as u64,
                page_stride: 64,
                bytes: 64,
            }],
            host: None,
            regions: vec![(addr, 4096)],
            contract: contract.clone(),
            host_bounds: vec![1],
            semantic: [7u8; 32],
        };

        // 1. Normal prepare() + release() unregisters cleanly and drops cache_owner.
        let dropped = Arc::new(AtomicBool::new(false));
        let owner: Arc<dyn Send + Sync> = Arc::new(DropFlag(dropped.clone()));
        let reader = Arc::new(RemappableReader::default());
        let mut reg = NativeRegistration {
            reader: reader.clone(),
            library: lib.clone(),
            local_ip: "127.0.0.1".into(),
            protocol: "ascend_direct".into(),
            ib_device: String::new(),
            regions: Vec::new(),
            sessions: HashSet::new(),
            push: "127.0.0.1:9000".into(),
            accepts_reads: true,
            cache_owner: owner.clone(),
        };
        reg.prepare(make_geometry(0x10000)).unwrap();
        // Engine holds a clone of cache_owner in its registered table.
        assert!(Arc::strong_count(&owner) >= 3);
        reg.release().unwrap();
        // After unregister(), only `owner` + `reg.cache_owner` remain.
        assert_eq!(Arc::strong_count(&owner), 2);
        drop(reg);
        drop(reader);
        drop(owner);
        assert!(dropped.load(Ordering::SeqCst));

        // 2. Quarantined remappable engine retains cache_owner past drop.
        let dropped_q = Arc::new(AtomicBool::new(false));
        let owner_q: Arc<dyn Send + Sync> = Arc::new(DropFlag(dropped_q.clone()));
        let reader_q = Arc::new(RemappableReader::default());
        let mut reg_q = NativeRegistration {
            reader: reader_q.clone(),
            library: lib.clone(),
            local_ip: "127.0.0.1".into(),
            protocol: "ascend_direct".into(),
            ib_device: String::new(),
            regions: Vec::new(),
            sessions: HashSet::new(),
            push: "127.0.0.1:9001".into(),
            accepts_reads: true,
            cache_owner: owner_q.clone(),
        };
        reg_q.prepare(make_geometry(0x20000)).unwrap();
        reader_q.quarantine();
        // Quarantined engine refuses release() and leaks its registered owners on drop.
        assert!(reg_q.release().is_err());
        drop(reg_q);
        drop(reader_q);
        drop(owner_q);
        assert!(!dropped_q.load(Ordering::SeqCst));

        let _ = std::fs::remove_dir_all(&dir);
    }
}

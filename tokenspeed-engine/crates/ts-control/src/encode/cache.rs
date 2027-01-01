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

//! Per-rank embedding cache. Rust owns residency; the forward
//! thread applies each plan in FIFO order on a single cache copy stream.

use super::CacheDecision;
use std::{
    collections::{BTreeMap, HashMap},
    num::NonZeroU64,
    sync::Arc,
};

use parking_lot::Mutex;

/// One change to tensor storage. A lookup loads all Host hits before any
/// eviction can overwrite their pages. A fill takes a finished tower output.
#[derive(Default, Debug)]
pub struct CachePlan {
    /// Host -> device: content key and the ordered, zero-based page indices.
    pub loads: Vec<(u64, Vec<usize>)>,
    /// Attach resident device tensors to these (admission, key) pairs.
    pub hits: Vec<(u64, u64)>,
    /// Install a tower output under its key (admission, key).
    pub fill: Option<(u64, u64)>,
    /// Remove device victims, copying to Host when the page list is nonempty.
    pub evictions: Vec<(u64, Vec<usize>)>,
    /// Forget the layouts of Host victims.
    pub discard: Vec<u64>,
}

pub(super) struct Change {
    pub plan: CachePlan,
    pub pins: Vec<Arc<HostEntry>>,
}

struct Lru<T> {
    entries: HashMap<u64, (u64, T)>,
    order: BTreeMap<u64, u64>,
    clock: u64,
}

impl<T> Lru<T> {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            order: BTreeMap::new(),
            clock: 0,
        }
    }

    fn remove(&mut self, key: u64) -> Option<T> {
        let (age, entry) = self.entries.remove(&key)?;
        self.order.remove(&age);
        Some(entry)
    }

    fn insert(&mut self, key: u64, entry: T) {
        self.clock += 1;
        self.order.insert(self.clock, key);
        self.entries.insert(key, (self.clock, entry));
    }

    fn pop_oldest(&mut self) -> (u64, T) {
        let (_, key) = self.order.pop_first().expect("nonempty tier");
        (key, self.entries.remove(&key).expect("resident victim").1)
    }
}

/// Storage workers run independently of the copy stream. Each outstanding
/// transfer holds the entry until its last access to the pages retires.
#[derive(Debug)]
pub(super) struct HostEntry {
    pub(super) bytes: u64,
    pub(super) pages: Vec<usize>,
    free: Arc<Mutex<Vec<usize>>>,
}

impl Drop for HostEntry {
    fn drop(&mut self) {
        self.free.lock().append(&mut self.pages);
    }
}

pub(super) struct EmbeddingCache {
    capacity: u64,
    used: u64,
    device: Lru<u64>,
    host: Lru<Arc<HostEntry>>,
    pub(super) shared: bool,
    page_count: usize,
    page_bytes: NonZeroU64,
    free: Arc<Mutex<Vec<usize>>>,
}

impl EmbeddingCache {
    pub(super) fn new(capacity: u64, page_count: usize, page_bytes: NonZeroU64) -> Self {
        Self {
            capacity,
            used: 0,
            device: Lru::new(),
            host: Lru::new(),
            shared: false,
            page_count,
            page_bytes,
            free: Arc::new(Mutex::new((0..page_count).rev().collect())),
        }
    }

    pub(super) fn probe(&self, key: u64) -> CacheDecision {
        // A write-through mirror can be present in both tiers.
        if self.device.entries.contains_key(&key) {
            CacheDecision::Device
        } else if self.host.entries.contains_key(&key) {
            CacheDecision::Host
        } else {
            CacheDecision::Miss
        }
    }

    /// All hits refer to one snapshot. Repeated keys load once, and an
    /// eviction caused by a promotion cannot invalidate a later hit.
    pub(super) fn lookup(&mut self, hits: Vec<(u64, u64)>) -> Change {
        let mut pins = Vec::new();
        let mut plan = CachePlan {
            hits,
            ..CachePlan::default()
        };
        for &(_, key) in &plan.hits {
            let bytes = match self.device.remove(key) {
                Some(bytes) => bytes,
                None => {
                    let entry = self.host.remove(key).expect("agreed cache hit");
                    plan.loads.push((key, entry.pages.clone()));
                    if self.shared {
                        pins.push(entry.clone());
                    }
                    self.used += entry.bytes;
                    entry.bytes
                }
            };
            self.device.insert(key, bytes);
        }
        self.trim(&mut plan, &mut pins);
        Change { plan, pins }
    }

    pub(super) fn fill(&mut self, admission: u64, key: u64, bytes: u64) -> Option<Change> {
        if bytes == 0 || bytes > self.capacity {
            return None;
        }
        let mut pins = Vec::new();
        let mut plan = CachePlan {
            fill: Some((admission, key)),
            ..CachePlan::default()
        };
        if let Some(old) = self.device.remove(key) {
            self.used -= old;
        }
        if self.host.remove(key).is_some() {
            plan.discard.push(key);
        }
        self.device.insert(key, bytes);
        self.used += bytes;
        self.trim(&mut plan, &mut pins);
        Some(Change { plan, pins })
    }

    fn trim(&mut self, plan: &mut CachePlan, pins: &mut Vec<Arc<HostEntry>>) {
        while self.used > self.capacity {
            let (key, bytes) = self.device.pop_oldest();
            self.used -= bytes;
            // A write-through fill can already have a Host copy.
            let pages = if self.host.entries.contains_key(&key) {
                Vec::new()
            } else if let Some(entry) = self.reserve(bytes, plan) {
                if self.shared {
                    pins.push(entry.clone());
                }
                let pages = entry.pages.clone();
                self.host.insert(key, entry);
                pages
            } else {
                Vec::new()
            };
            plan.evictions.push((key, pages));
        }
        // Demoting one victim may reclaim a later victim's mirror.
        // Its new store replaces the layout before Python runs discards.
        plan.discard
            .retain(|key| !self.host.entries.contains_key(key));
    }

    /// All ranks consume the agreed GET, even if a single rank retained
    /// an older local copy. Python replaces its layout before the load.
    pub(super) fn restore(&mut self, key: u64, entry: Arc<HostEntry>) {
        if let Some(bytes) = self.device.remove(key) {
            self.used -= bytes;
        }
        self.host.remove(key);
        self.install(key, entry);
    }

    pub(super) fn install(&mut self, key: u64, entry: Arc<HostEntry>) {
        self.host.insert(key, entry);
    }

    pub(super) fn reserve(&mut self, bytes: u64, plan: &mut CachePlan) -> Option<Arc<HostEntry>> {
        let count = usize::try_from(bytes.div_ceil(self.page_bytes.get())).ok()?;
        if count > self.page_count {
            return None;
        }
        let mut available = self.free.lock().len();
        if available < count {
            // Don't evict anything if in-flight I/O prevents a complete allocation.
            let mut victims = Vec::new();
            for &key in self.host.order.values() {
                let entry = &self.host.entries[&key].1;
                if Arc::strong_count(entry) == 1 {
                    victims.push(key);
                    available += entry.pages.len();
                    if available >= count {
                        break;
                    }
                }
            }
            if available < count {
                return None;
            }
            for key in victims {
                self.host.remove(key);
                plan.discard.push(key);
            }
        }
        let mut free = self.free.lock();
        let start = free.len() - count;
        Some(Arc::new(HostEntry {
            bytes,
            pages: free.split_off(start),
            free: self.free.clone(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE_BYTES: u64 = 128;

    fn cache(device_bytes: u64, host_pages: usize) -> EmbeddingCache {
        EmbeddingCache::new(
            device_bytes,
            host_pages,
            NonZeroU64::new(PAGE_BYTES).unwrap(),
        )
    }

    #[test]
    fn device_budget_uses_bytes_and_updated_recency() {
        let mut cache = cache(100, 0);
        cache.fill(1, 1, 60).unwrap();
        cache.fill(2, 2, 40).unwrap();
        cache.lookup(vec![(3, 1)]);
        assert!(cache.fill(4, 4, 101).is_none());
        let plan = cache.fill(5, 5, 36).unwrap().plan;
        assert_eq!(plan.evictions, [(2, vec![])]);
        assert!(!cache.probe(2).hit());
        cache.fill(6, 1, 28).unwrap();
        assert!(cache.fill(7, 7, 36).unwrap().plan.evictions.is_empty());
    }

    #[test]
    fn repeated_hits_load_once_before_a_full_arena_is_reused() {
        let mut cache = cache(100, 1);
        cache.fill(1, 11, 100).unwrap();
        let store = cache.fill(2, 22, 100).unwrap().plan;
        assert_eq!(store.evictions, [(11, vec![0])]);
        let hits = vec![(3, 11), (4, 22), (5, 11)];
        let plan = cache.lookup(hits.clone()).plan;
        assert_eq!(plan.hits, hits);
        assert_eq!(plan.loads, [(11, vec![0])]);
        assert_eq!(plan.evictions, [(22, vec![0])]);
        let next = cache.lookup(vec![(6, 22)]).plan;
        assert_eq!(next.loads, plan.evictions);
        assert_eq!(next.evictions, plan.loads);
    }

    #[test]
    fn host_pressure_reclaims_whole_objects_and_replacement_returns_pages() {
        let mut cache = cache(PAGE_BYTES + 1, 3);
        cache.fill(1, 1, PAGE_BYTES + 1).unwrap();
        let first = cache.fill(2, 2, PAGE_BYTES).unwrap().plan;
        assert_eq!(first.evictions[0].1.len(), 2);
        cache.fill(3, 3, PAGE_BYTES + 1).unwrap();
        let next = cache.fill(4, 4, PAGE_BYTES + 1).unwrap().plan;
        assert_eq!(next.discard, [1]);
        assert!(!cache.probe(1).hit());
        assert!(cache.probe(2).hit());
        assert_eq!(next.evictions[0].1.len(), 2);
        let replace = cache.fill(5, 3, PAGE_BYTES).unwrap().plan;
        assert_eq!(replace.discard, [3]);
        assert!(cache.lookup(vec![(6, 3)]).plan.loads.is_empty());
        assert_eq!(cache.lookup(vec![(7, 4)]).plan.loads.len(), 1);
    }

    #[test]
    fn demotion_can_replace_a_mirror_evicted_in_the_same_plan() {
        let mut cache = cache(PAGE_BYTES, 2);
        cache.shared = true;
        let small = PAGE_BYTES / 4;
        // A, B and C fit on device. Only B and C still have mirrors.
        for key in 1..=3 {
            let mut change = cache.fill(key, key, small).unwrap();
            let entry = cache.reserve(small, &mut change.plan).unwrap();
            cache.install(key, entry);
        }
        // Demoting A reclaims B's old mirror. B then takes C's page.
        let change = cache.fill(4, 4, PAGE_BYTES).unwrap();
        assert_eq!(
            change.plan.evictions,
            [(1, vec![1]), (2, vec![0]), (3, vec![])]
        );
        assert_eq!(change.plan.discard, [3]);
        drop(change);
        assert_eq!(cache.lookup(vec![(5, 2)]).plan.loads, [(2, vec![0])]);
    }

    #[test]
    fn storage_cannot_overwrite_pages_until_the_copy_retires() {
        let mut cache = cache(128, 2);
        cache.shared = true;
        cache.fill(1, 1, 128).unwrap();
        let write = cache.fill(2, 2, 128).unwrap();
        let mut plan = CachePlan::default();
        assert!(cache.reserve(256, &mut plan).is_none());
        assert!(cache.probe(1).hit());
        drop(write);
        let read = cache.lookup(vec![(3, 1)]);
        assert_ne!(read.plan.loads[0].1, read.plan.evictions[0].1);
        assert!(cache.reserve(128, &mut plan).is_none());
        drop(read);
        assert!(cache.reserve(256, &mut plan).is_some());
    }

    #[test]
    fn oversized_demotion_preserves_host_entries() {
        let mut cache = cache(PAGE_BYTES + 1, 1);
        cache.fill(1, 1, 64).unwrap();
        cache.fill(2, 2, PAGE_BYTES + 1).unwrap();
        let plan = cache.fill(3, 3, 64).unwrap().plan;
        assert_eq!(plan.evictions, [(2, vec![])]);
        assert!(cache.probe(1).hit());
        assert!(!cache.probe(2).hit());
    }
}

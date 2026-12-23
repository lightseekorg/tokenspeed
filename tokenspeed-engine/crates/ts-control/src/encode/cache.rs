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

//! Exclusive per-rank embedding cache. Rust owns residency; the forward
//! thread applies each plan in FIFO order on a single cache copy stream.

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

/// A page can be reassigned after its last read is planned. All reads and
/// writes, including the next owner's first write, share one ordered stream.
struct HostEntry {
    bytes: u64,
    pages: Vec<usize>,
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
    host: Lru<HostEntry>,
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
            page_count,
            page_bytes,
            free: Arc::new(Mutex::new((0..page_count).rev().collect())),
        }
    }

    pub(super) fn contains(&self, key: u64) -> bool {
        self.device.entries.contains_key(&key) || self.host.entries.contains_key(&key)
    }

    /// All hits refer to one snapshot. Repeated keys load once, and an
    /// eviction caused by a promotion cannot invalidate a later hit.
    pub(super) fn lookup(&mut self, hits: Vec<(u64, u64)>) -> CachePlan {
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
                    self.used += entry.bytes;
                    entry.bytes
                }
            };
            self.device.insert(key, bytes);
        }
        self.trim(&mut plan);
        plan
    }

    pub(super) fn fill(&mut self, admission: u64, key: u64, bytes: u64) -> Option<CachePlan> {
        if bytes == 0 || bytes > self.capacity {
            return None;
        }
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
        self.trim(&mut plan);
        Some(plan)
    }

    fn trim(&mut self, plan: &mut CachePlan) {
        while self.used > self.capacity {
            let (key, bytes) = self.device.pop_oldest();
            self.used -= bytes;
            let count = bytes.div_ceil(self.page_bytes.get()) as usize;
            if count > self.page_count {
                plan.evictions.push((key, Vec::new()));
                continue;
            }
            while self.free.lock().len() < count {
                let (victim, _) = self.host.pop_oldest();
                plan.discard.push(victim);
            }
            let pages = {
                let mut free = self.free.lock();
                let start = free.len() - count;
                free.split_off(start)
            };
            plan.evictions.push((key, pages.clone()));
            self.host.insert(
                key,
                HostEntry {
                    bytes,
                    pages,
                    free: self.free.clone(),
                },
            );
        }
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
        let plan = cache.fill(5, 5, 36).unwrap();
        assert_eq!(plan.evictions, [(2, vec![])]);
        assert!(!cache.contains(2));
        cache.fill(6, 1, 28).unwrap();
        assert!(cache.fill(7, 7, 36).unwrap().evictions.is_empty());
    }

    #[test]
    fn repeated_hits_load_once_before_a_full_arena_is_reused() {
        let mut cache = cache(100, 1);
        cache.fill(1, 11, 100).unwrap();
        let store = cache.fill(2, 22, 100).unwrap();
        assert_eq!(store.evictions, [(11, vec![0])]);
        let hits = vec![(3, 11), (4, 22), (5, 11)];
        let plan = cache.lookup(hits.clone());
        assert_eq!(plan.hits, hits);
        assert_eq!(plan.loads, [(11, vec![0])]);
        assert_eq!(plan.evictions, [(22, vec![0])]);
        let next = cache.lookup(vec![(6, 22)]);
        assert_eq!(next.loads, plan.evictions);
        assert_eq!(next.evictions, plan.loads);
    }

    #[test]
    fn host_pressure_reclaims_whole_objects_and_replacement_returns_pages() {
        let mut cache = cache(PAGE_BYTES + 1, 3);
        cache.fill(1, 1, PAGE_BYTES + 1).unwrap();
        let first = cache.fill(2, 2, PAGE_BYTES).unwrap();
        assert_eq!(first.evictions[0].1.len(), 2);
        cache.fill(3, 3, PAGE_BYTES + 1).unwrap();
        let next = cache.fill(4, 4, PAGE_BYTES + 1).unwrap();
        assert_eq!(next.discard, [1]);
        assert!(!cache.contains(1));
        assert!(cache.contains(2));
        assert_eq!(next.evictions[0].1.len(), 2);
        let replace = cache.fill(5, 3, PAGE_BYTES).unwrap();
        assert_eq!(replace.discard, [3]);
        assert!(cache.lookup(vec![(6, 3)]).loads.is_empty());
        assert_eq!(cache.lookup(vec![(7, 4)]).loads.len(), 1);
    }

    #[test]
    fn oversized_demotion_preserves_host_entries() {
        let mut cache = cache(PAGE_BYTES + 1, 1);
        cache.fill(1, 1, 64).unwrap();
        cache.fill(2, 2, PAGE_BYTES + 1).unwrap();
        let plan = cache.fill(3, 3, 64).unwrap();
        assert_eq!(plan.evictions, [(2, vec![])]);
        assert!(cache.contains(1));
        assert!(!cache.contains(2));
    }
}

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

//! Complete-prefix SSD lookup and source preparation, independent of admission.
//!
//! These methods run on I/O workers. They own only bounded source leases and
//! immutable metadata; ordinary peer admission owns all destination pages.
//! No L3 object list is published into a router's hot-cache index.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::{Arc, Mutex},
    time::Duration,
};

use ts_l3::{keys::object_key, layout::HostLayout};
use ts_mooncake::offload::{self, Ready, Replica};
use ts_scheduler::Scheduler;

use crate::peer::{prepared::PreparedObject, read::ReadOutcome};

/// A bounded query, shape, or source-lifetime failure. No prefix is published.
#[derive(Debug, thiserror::Error)]
#[error("L3 prepared prefix: {0}")]
pub struct Error(pub String);

impl From<offload::Error> for Error {
    fn from(error: offload::Error) -> Self {
        Self(error.to_string())
    }
}

/// One rank's dependency at a complete resumable boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Object {
    /// Persistent object key, including namespace and shard identity.
    pub key: String,
    /// Reader member owning this destination shard.
    pub rank: usize,
    /// Cache group index.
    pub group_id: u32,
    /// Logical page slot, including the ordinary State slot.
    pub slot: i32,
    /// Full packed object size, including fields and padding.
    pub bytes: u64,
    /// Field slices selected by the existing Peer layout planner.
    pub fragments: Arc<[super::prepared::StoredFragment]>,
}

/// Immutable complete dependencies. Construction never reserves L1 or L2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixPlan {
    /// Exact complete boundary, not a raw Full-attention overlap.
    pub num_tokens: i32,
    /// Replica member count, including owners with no missing fields.
    pub members: usize,
    /// Dependencies across all members; shared physical objects may repeat.
    pub objects: Vec<Object>,
}

impl PrefixPlan {
    /// Use the scheduler's existing Full/SWA/State dependency planner and the
    /// persistent L3 key format. Call while holding the scheduler only for
    /// metadata construction, then release it before any network operation.
    pub fn from_scheduler(
        scheduler: &Scheduler,
        tokens: &[i32],
        boundary: i32,
        key_prefix: &str,
        layouts: &[HostLayout],
        max_keys: usize,
    ) -> Result<Option<Self>, Error> {
        if layouts.is_empty() || key_prefix.is_empty() || max_keys == 0 || max_keys > 1024 {
            return Err(Error("invalid prefix metadata budget or namespace".into()));
        }
        let metadata = scheduler
            .storage_prefix_plan(tokens, boundary, max_keys)
            .map_err(|e| Error(e.to_string()))?;
        Self::from_metadata(metadata, key_prefix, layouts, max_keys)
    }

    /// Preserve the request's content hashes; never rehash a peer's media or
    /// tenant-sensitive prefix as plain token IDs. The boundary is full-page.
    pub fn from_prompt(
        scheduler: &Scheduler,
        prompt: &super::wire::Prompt,
        boundary: i32,
        key_prefix: &str,
        layouts: &[HostLayout],
        max_keys: usize,
    ) -> Result<Option<Self>, Error> {
        if layouts.is_empty() || key_prefix.is_empty() || max_keys == 0 || max_keys > 1024 {
            return Err(Error("invalid prefix metadata budget or namespace".into()));
        }
        let metadata = scheduler
            .storage_prefix_plan_from_hashes(
                &prompt.tokens,
                &prompt.prefix_hashes,
                boundary,
                max_keys,
            )
            .map_err(|e| Error(e.to_string()))?;
        Self::from_metadata(metadata, key_prefix, layouts, max_keys)
    }

    /// Expand logical metadata through the existing rank/packed-block layout.
    pub fn from_metadata(
        metadata: ts_scheduler::StoragePrefixPlanView,
        key_prefix: &str,
        layouts: &[HostLayout],
        max_keys: usize,
    ) -> Result<Option<Self>, Error> {
        if metadata.max_tokens <= 0 {
            return Ok(None);
        }
        let mut objects = Vec::new();
        let mut keys = HashSet::new();
        for (rank, layout) in layouts.iter().enumerate() {
            for object in &metadata.objects {
                let key = &object.key;
                let shard = layout
                    .key_rank(key.group_id)
                    .map_err(|e| Error(e.to_string()))?;
                let key_string = object_key(
                    key_prefix,
                    &key.content_hash,
                    key.group_id,
                    key.page_offset,
                    shard,
                );
                keys.insert(key_string.clone());
                if keys.len() > max_keys {
                    return Ok(None);
                }
                let bytes = layout
                    .block_bytes(key.group_id)
                    .map_err(|e| Error(e.to_string()))? as u64;
                objects.push(Object {
                    key: key_string,
                    rank,
                    group_id: key.group_id,
                    slot: object.slot,
                    bytes,
                    fragments: Arc::from([]),
                });
            }
        }
        Ok(Some(Self {
            num_tokens: metadata.max_tokens,
            members: layouts.len(),
            objects,
        }))
    }
}

/// A State object's checkpoint and stable physical shard identity.
pub struct Checkpoint {
    /// Prefix boundary in tokens.
    pub num_tokens: i32,
    /// Source layout containing the complete checkpoint.
    pub layout: usize,
    /// Physical key identity with its content hash removed.
    pub family: usize,
}

/// One linear object inventory and the native matcher's interpretation of hits.
pub struct LookupPlan {
    /// Absolute logical bound of this inventory, including its resource budget.
    pub max_tokens: i32,
    /// Physical objects in logical prefix order, possibly shared across ranks.
    pub objects: Vec<Object>,
    /// Source checkpoint objects; native inventories retain State only.
    pub fallback_tokens: HashMap<String, Checkpoint>,
    /// Prefix-closed Full groups; sliding-window holes do not bound State search.
    pub full_history_groups: HashSet<u32>,
    /// Resolve available physical keys and already supplied hot pages into one prefix.
    pub resolve: Arc<
        dyn Fn(
                &HashSet<String>,
                &[ts_scheduler::PeerPageSlotView],
            ) -> Result<Option<PrefixPlan>, Error>
            + Send
            + Sync,
    >,
}
impl From<Vec<PrefixPlan>> for LookupPlan {
    fn from(candidates: Vec<PrefixPlan>) -> Self {
        let mut fallback_tokens: HashMap<String, Checkpoint> = HashMap::new();
        let mut families = HashMap::new();
        for candidate in &candidates {
            for object in &candidate.objects {
                let next = families.len();
                let family = *families
                    .entry((object.group_id, object.rank))
                    .or_insert(next);
                fallback_tokens
                    .entry(object.key.clone())
                    .and_modify(|bound| {
                        bound.num_tokens = bound.num_tokens.min(candidate.num_tokens)
                    })
                    .or_insert(Checkpoint {
                        num_tokens: candidate.num_tokens,
                        layout: 0,
                        family,
                    });
            }
        }
        Self {
            max_tokens: candidates.iter().map(|p| p.num_tokens).max().unwrap_or(0),
            objects: candidates.iter().flat_map(|p| p.objects.clone()).collect(),
            fallback_tokens,
            full_history_groups: HashSet::new(),
            resolve: Arc::new(move |hits, reused| {
                let reused: HashSet<_> = reused.iter().map(|p| (p.group_id, p.slot)).collect();
                Ok(candidates
                    .iter()
                    .find(|p| {
                        p.objects.iter().all(|o| {
                            hits.contains(&o.key)
                                || (o.slot >= 0 && reused.contains(&(o.group_id, o.slot)))
                        })
                    })
                    .cloned())
            }),
        }
    }
}

/// Query each physical key once, in bounded RPC batches. Failed object rows are
/// unavailable facts; only the native matcher decides whether a prefix resumes.
pub fn query_inventory<B: Backend>(
    backend: &B,
    plan: LookupPlan,
    reused: &[ts_scheduler::PeerPageSlotView],
    limits: Limits,
    deadline: std::time::Instant,
) -> Result<Option<Hit>, Error> {
    if limits.max_query_keys == 0 || limits.max_query_keys > 1024 {
        return Err(Error("invalid query batch size".into()));
    }
    let reused_pages: HashSet<_> = reused.iter().map(|p| (p.group_id, p.slot)).collect();
    let is_reused = |o: &Object| o.slot >= 0 && reused_pages.contains(&(o.group_id, o.slot));
    struct ObjectIndex {
        bytes: u64,
        position: usize,
    }
    let mut keys = Vec::new();
    let mut inventory: HashMap<String, ObjectIndex> = HashMap::new();
    let mut checkpoint_families: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for object in &plan.objects {
        if is_reused(object) {
            continue;
        }
        if let Some(index) = inventory.get(&object.key) {
            if index.bytes != object.bytes {
                return Err(Error("conflicting object sizes".into()));
            }
        } else {
            let position = keys.len();
            inventory.insert(
                object.key.clone(),
                ObjectIndex {
                    bytes: object.bytes,
                    position,
                },
            );
            if let Some(checkpoint) = plan.fallback_tokens.get(&object.key) {
                checkpoint_families
                    .entry((checkpoint.layout, checkpoint.family))
                    .or_default()
                    .push(position);
            }
            keys.push(object.key.clone());
        }
    }
    let mut locations = HashMap::new();
    let mut checked = HashSet::new();
    let mut missed_checkpoints: Vec<&Checkpoint> = Vec::new();
    let mut selected = (plan.resolve)(&HashSet::new(), reused)?;
    loop {
        if selected
            .as_ref()
            .is_some_and(|hit| hit.num_tokens >= plan.max_tokens)
        {
            break;
        }
        let potential: HashSet<String> = inventory
            .keys()
            .filter(|key| !checked.contains(*key) || locations.contains_key(*key))
            .cloned()
            .collect();
        let possible = (plan.resolve)(&potential, reused)?;
        if possible.as_ref().map_or(0, |p| p.num_tokens)
            <= selected.as_ref().map_or(0, |p| p.num_tokens)
        {
            break;
        }
        if std::time::Instant::now() >= deadline {
            break;
        }
        // The native matcher has already accounted for history holes, local
        // pages, State boundaries and byte budgets. Prioritize dependencies
        // of its best remaining prefix, preserving the inventory's KV order.
        let possible = possible.expect("a positive bound has a prefix plan");
        let needed: HashSet<_> = possible
            .objects
            .iter()
            .filter(|o| !is_reused(o))
            .map(|o| o.key.as_str())
            .collect();
        let mut positions: Vec<_> = needed
            .iter()
            .filter_map(|key| (!checked.contains(*key)).then(|| inventory[*key].position))
            .collect();
        positions.sort_unstable();
        positions.truncate(limits.max_query_keys);
        let mut batch: Vec<_> = positions.into_iter().map(|i| keys[i].clone()).collect();
        // Once the history is confirmed, batch lower checkpoints so sparse
        // State does not cost one RPC per boundary. A cold complete prefix
        // first queries only its own dependencies, without speculative keys.
        let history_ready = possible
            .objects
            .iter()
            .filter(|o| plan.full_history_groups.contains(&o.group_id))
            .all(|o| is_reused(o) || locations.contains_key(&o.key));
        let checkpoint_pending = possible
            .objects
            .iter()
            .any(|o| plan.fallback_tokens.contains_key(&o.key) && !locations.contains_key(&o.key));
        if !checked.is_empty()
            && history_ready
            && checkpoint_pending
            && batch.len() < limits.max_query_keys
        {
            let source = possible
                .objects
                .iter()
                .find_map(|o| plan.fallback_tokens.get(&o.key).map(|entry| entry.layout));
            // Probe the same physical shard that ruled out a higher checkpoint.
            // Other groups and owners remain mandatory in the selected plan.
            let family = missed_checkpoints
                .iter()
                .copied()
                .filter(|entry| {
                    Some(entry.layout) == source && entry.num_tokens >= possible.num_tokens
                })
                .min_by_key(|entry| (entry.num_tokens, entry.family))
                .map(|entry| (entry.layout, entry.family));
            if let Some(family) = family.and_then(|key| checkpoint_families.get(&key)) {
                batch.extend(
                    family
                        .iter()
                        .map(|&i| &keys[i])
                        .filter(|key| {
                            !checked.contains(*key)
                                && !needed.contains(key.as_str())
                                && plan.fallback_tokens.get(*key).is_some_and(|entry| {
                                    Some(entry.layout) == source
                                        && entry.num_tokens < possible.num_tokens
                                })
                        })
                        .take(limits.max_query_keys - batch.len())
                        .cloned(),
                );
            }
        }
        if batch.is_empty() {
            return Err(Error(
                "unresolved prefix has no unqueried dependencies".into(),
            ));
        }
        let rows = backend.query(&batch)?;
        if rows.len() != batch.len() {
            return Err(Error("query result shape mismatch".into()));
        }
        for (key, row) in batch.iter().zip(rows) {
            if let Some(replica) = row
                .into_iter()
                .filter(|r| r.bytes == inventory[key].bytes && !r.endpoint.is_empty())
                .min_by(|a, b| a.endpoint.cmp(&b.endpoint))
            {
                locations.insert(key.clone(), replica);
            } else if let Some(checkpoint) = plan.fallback_tokens.get(key) {
                missed_checkpoints.push(checkpoint);
            }
        }
        checked.extend(batch.iter().cloned());
        let available = locations.keys().cloned().collect();
        selected = (plan.resolve)(&available, reused)?;
    }
    let Some(mut selected) = selected else {
        return Ok(None);
    };
    selected.objects.retain(|o| !is_reused(o));
    let mut unique = BTreeMap::new();
    for object in &selected.objects {
        let Some(replica) = locations.get(&object.key) else {
            return Err(Error("matched dependency absent from query results".into()));
        };
        unique.insert(object.key.clone(), replica.clone());
    }
    let bytes = unique
        .values()
        .try_fold(0u64, |n, r| n.checked_add(r.bytes))
        .ok_or_else(|| Error("prefix byte count overflow".into()))?;
    if unique.is_empty() || bytes > limits.max_prepare_bytes {
        return Ok(None);
    }
    Ok(Some(Hit {
        plan: selected,
        unique: unique.into_iter().collect(),
        bytes,
    }))
}

/// Immutable layout context shared by metadata queries and CPU integration tests.
pub struct LookupContext {
    /// Scheduler metadata; never held during backend calls.
    pub scheduler: Arc<parking_lot::Mutex<Scheduler>>,
    /// Reader member layouts.
    pub layouts: Vec<HostLayout>,
    /// Registered field/ownership contract for cross-layout reads.
    pub registered: Option<Arc<super::registered::Replica>>,
    /// Bounded address-free source layout catalog.
    pub catalog: Option<super::catalog::Catalog>,
    /// Shared prefix hash granularity.
    pub grain: i32,
    /// Maximum logical restoration boundary.
    pub max_restore: i32,
    /// Backend batch and source limits.
    pub limits: Limits,
}
impl LookupContext {
    /// Build one ordered inventory and use the native recovery matcher on results.
    pub fn plan(
        &self,
        prompt: &super::wire::Prompt,
        weight_version: &str,
        prefix: &str,
        reused: &[ts_scheduler::PeerPageSlotView],
    ) -> Result<LookupPlan, Error> {
        let scheduler = &self.scheduler;
        let layouts = &self.layouts;
        let registered = &self.registered;
        let members = layouts.len();
        let grain = self.grain;
        let max_restore = self.max_restore;
        let limits = self.limits;
        let stored = self
            .catalog
            .as_ref()
            .map(|c| c.snapshot())
            .unwrap_or_default();
        let mut boundary = prompt.max_tokens.min(max_restore) / grain * grain;
        if boundary <= 0 || members == 0 {
            return Ok(Vec::<PrefixPlan>::new().into());
        }
        let (mut metadata, state_groups, full_history_groups) = {
            let scheduler = scheduler.lock();
            let metadata = scheduler
                .storage_query_objects_from_hashes(&prompt.tokens, &prompt.prefix_hashes, boundary)
                .map_err(|e| Error(e.to_string()))?;
            let state_groups: HashSet<_> = scheduler.state_cache_groups().into_iter().collect();
            let full_history_groups: HashSet<_> =
                scheduler.full_history_cache_groups().into_iter().collect();
            (metadata, state_groups, full_history_groups)
        };
        // Bound physical expansion by the existing byte budget before making
        // one object per checkpoint and reader rank. Costs are optimistic over
        // source layouts; actual presence and per-layout costs are checked later.
        let reused: HashSet<_> = reused.iter().map(|p| (p.group_id, p.slot)).collect();
        let mut group_costs = HashMap::new();
        for object in &metadata.objects {
            let group = object.key.group_id;
            if group_costs.contains_key(&group) {
                continue;
            }
            let mut physical = HashMap::new();
            for layout in layouts {
                let rank = layout.key_rank(group).map_err(|e| Error(e.to_string()))?;
                let bytes = layout
                    .block_bytes(group)
                    .map_err(|e| Error(e.to_string()))? as u64;
                if physical.insert(rank, bytes).is_some_and(|old| old != bytes) {
                    return Err(Error("conflicting source group sizes".into()));
                }
            }
            let bytes = physical
                .values()
                .try_fold(0u64, |sum, &bytes| sum.checked_add(bytes))
                .ok_or_else(|| Error("source cost overflow".into()))?;
            group_costs.insert(group, bytes);
        }
        // Full history and one State checkpoint are a cheap admission trigger.
        // The exact matcher below includes window ranges and current local hits.
        let base_cost = |costs: &HashMap<u32, u64>| -> Result<u64, Error> {
            let mut states = HashSet::new();
            metadata.objects.iter().try_fold(0u64, |sum, object| {
                let group = object.key.group_id;
                if !state_groups.contains(&group) && !full_history_groups.contains(&group) {
                    return Ok(sum);
                }
                if reused.contains(&(group, object.slot))
                    || (state_groups.contains(&group) && !states.insert(group))
                {
                    return Ok(sum);
                }
                sum.checked_add(costs[&group])
                    .ok_or_else(|| Error("source cost overflow".into()))
            })
        };
        if base_cost(&group_costs)? > limits.max_prepare_bytes {
            if let Some(target) = registered {
                for layout in &stored {
                    if layout.semantic != target.semantic || layout.weight_version != weight_version
                    {
                        continue;
                    }
                    let Ok(source) = layout.parsed() else {
                        continue;
                    };
                    for (&group, bytes) in &mut group_costs {
                        let Some(target_group) = target.contract.group_specs.get(group as usize)
                        else {
                            continue;
                        };
                        if let Some(index) = source
                            .group_specs
                            .iter()
                            .position(|g| g.group_id == target_group.group_id)
                        {
                            *bytes = (*bytes).min(layout.groups[index].bytes);
                        }
                    }
                }
            }
            if base_cost(&group_costs)? > limits.max_prepare_bytes {
                let hits: Vec<_> = metadata
                    .objects
                    .iter()
                    .map(|object| object.key.clone())
                    .collect();
                let costs: Vec<_> = metadata
                    .objects
                    .iter()
                    .map(|object| {
                        if reused.contains(&(object.key.group_id, object.slot)) {
                            0
                        } else {
                            group_costs[&object.key.group_id]
                        }
                    })
                    .collect();
                let scheduler = scheduler.lock();
                let feasible = scheduler
                    .resumable_storage_objects_with_budget(
                        &prompt.tokens,
                        &prompt.prefix_hashes,
                        boundary,
                        &hits,
                        &costs,
                        limits.max_prepare_bytes,
                    )
                    .map_err(|e| Error(e.to_string()))?
                    .max_tokens;
                if feasible <= 0 {
                    return Ok(Vec::<PrefixPlan>::new().into());
                }
                if feasible < boundary {
                    boundary = feasible;
                    metadata = scheduler
                        .storage_query_objects_from_hashes(
                            &prompt.tokens,
                            &prompt.prefix_hashes,
                            boundary,
                        )
                        .map_err(|e| Error(e.to_string()))?;
                }
            }
        }
        let inventory_limit = 1_048_576;
        let mut variants = Vec::new();
        if let Some(plan) =
            PrefixPlan::from_metadata(metadata.clone(), &prefix, &layouts, inventory_limit)?
        {
            variants.push(plan);
        }
        if let Some(target) = &registered {
            for layout in &stored {
                match layout.plan(&metadata, target, weight_version, inventory_limit) {
                    Ok(Some(plan)) => variants.push(plan),
                    Ok(None) => {}
                    Err(error) => {
                        tracing::debug!(%error, "incompatible persistent source layout")
                    }
                }
            }
        }
        // Group all target ranks of one logical key before querying the next.
        // This also preserves the physical field routes for cross-layout reads.
        struct PhysicalKeys {
            indices: Vec<usize>,
            bytes: u64,
        }
        struct Dependencies {
            objects: Vec<Object>,
            physical: Arc<PhysicalKeys>,
            slot: i32,
        }
        let mut choices: HashMap<(u32, String, i32), Vec<Dependencies>> = HashMap::new();
        let mut physical_groups = HashMap::new();
        let boundaries: HashMap<_, _> = prompt
            .prefix_hashes
            .iter()
            .enumerate()
            .map(|(index, hash)| (hash.as_str(), (index as i32 + 1) * grain))
            .collect();
        let mut fallback_tokens = HashMap::new();
        let mut families: HashMap<usize, HashMap<String, usize>> = HashMap::new();
        let mut shard_families = HashMap::new();
        let state_boundaries: Vec<_> = metadata
            .objects
            .iter()
            .map(|object| {
                if state_groups.contains(&object.key.group_id) {
                    boundaries
                        .get(object.key.content_hash.as_str())
                        .copied()
                        .map(Some)
                        .ok_or_else(|| Error("checkpoint hash has no prompt boundary".into()))
                } else {
                    Ok(None)
                }
            })
            .collect::<Result<_, _>>()?;
        let mut ordered = Vec::new();
        for (variant, plan) in variants.into_iter().enumerate() {
            if metadata.objects.is_empty() {
                continue;
            }
            let mut per_key: HashMap<(u32, String, i32), Vec<Object>> = HashMap::new();
            for (index, object) in plan.objects.into_iter().enumerate() {
                let dependency = &metadata.objects[index % metadata.objects.len()];
                let logical = &dependency.key;
                if let Some(boundary) = state_boundaries[index % metadata.objects.len()] {
                    let shard = (variant, logical.group_id, object.rank, logical.page_offset);
                    let family = if let Some(&family) = shard_families.get(&shard) {
                        family
                    } else {
                        let (_, suffix) = object
                            .key
                            .rsplit_once(logical.content_hash.as_str())
                            .ok_or_else(|| Error("checkpoint key has no content hash".into()))?;
                        let families = families.entry(variant).or_default();
                        let family = if let Some(&family) = families.get(suffix) {
                            family
                        } else {
                            let family = families.len();
                            families.insert(suffix.to_owned(), family);
                            family
                        };
                        shard_families.insert(shard, family);
                        family
                    };
                    fallback_tokens.insert(
                        object.key.clone(),
                        Checkpoint {
                            num_tokens: boundary,
                            layout: variant,
                            family,
                        },
                    );
                }
                per_key
                    .entry((
                        logical.group_id,
                        logical.content_hash.clone(),
                        logical.page_offset,
                    ))
                    .or_default()
                    .push(object);
            }
            for object in &metadata.objects {
                let key = (
                    object.key.group_id,
                    object.key.content_hash.clone(),
                    object.key.page_offset,
                );
                if let Some(objects) = per_key.remove(&key) {
                    let slot = objects[0].slot;
                    if objects
                        .iter()
                        .any(|o| o.group_id != key.0 || o.slot != slot)
                    {
                        return Err(Error("logical dependency has inconsistent slots".into()));
                    }
                    // Shard aliases and packed sizes depend on group geometry,
                    // not on the checkpoint's content hash or page slot.
                    let physical = match physical_groups.entry((variant, key.0)) {
                        std::collections::hash_map::Entry::Occupied(entry) => {
                            Arc::clone(entry.get())
                        }
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            let keys: HashMap<_, _> = objects
                                .iter()
                                .enumerate()
                                .map(|(i, o)| (o.key.as_str(), (i, o.bytes)))
                                .collect();
                            let bytes = keys
                                .values()
                                .try_fold(0u64, |n, &(_, size)| n.checked_add(size))
                                .ok_or_else(|| Error("source cost overflow".into()))?;
                            let mut indices: Vec<_> = keys.into_values().map(|(i, _)| i).collect();
                            indices.sort_unstable();
                            Arc::clone(entry.insert(Arc::new(PhysicalKeys { indices, bytes })))
                        }
                    };
                    choices.entry(key).or_default().push(Dependencies {
                        objects,
                        physical,
                        slot,
                    });
                }
            }
        }
        for logical in &metadata.objects {
            let key = (
                logical.key.group_id,
                logical.key.content_hash.clone(),
                logical.key.page_offset,
            );
            if let Some(variants) = choices.get(&key) {
                for objects in variants {
                    ordered.extend(objects.objects.iter().cloned());
                }
            }
        }
        let prompt = prompt.clone();
        let resolver = scheduler.clone();
        Ok(LookupPlan {
            max_tokens: boundary,
            objects: ordered,
            fallback_tokens,
            full_history_groups,
            resolve: Arc::new(move |available, reused| {
                let reused: HashSet<_> = reused.iter().map(|p| (p.group_id, p.slot)).collect();
                let variants = choices.values().next().map_or(0, Vec::len);
                let mut best: Option<PrefixPlan> = None;
                // A persistent checkpoint must be complete in one source layout.
                // Hot Peer pages are the explicitly composed, independent prefix.
                for variant in 0..variants {
                    let mut chosen = HashMap::new();
                    let mut hits = Vec::new();
                    let mut costs = Vec::new();
                    for (logical, alternatives) in &choices {
                        let Some(dependencies) = alternatives.get(variant) else {
                            continue;
                        };
                        let objects = &dependencies.objects;
                        // The native hot-prefix page list contains KV only, never State.
                        let reused = dependencies.slot >= 0
                            && reused.contains(&(logical.0, dependencies.slot));
                        if reused
                            || dependencies
                                .physical
                                .indices
                                .iter()
                                .all(|&i| available.contains(&objects[i].key))
                        {
                            costs.push(if reused {
                                0
                            } else {
                                dependencies.physical.bytes
                            });
                            chosen.insert((logical.0, logical.1.as_str(), logical.2), objects);
                            hits.push(ts_scheduler::StorageKeyView {
                                group_id: logical.0,
                                content_hash: logical.1.clone(),
                                page_offset: logical.2,
                            });
                        }
                    }
                    let matched = resolver
                        .lock()
                        .resumable_storage_objects_with_budget(
                            &prompt.tokens,
                            &prompt.prefix_hashes,
                            boundary,
                            &hits,
                            &costs,
                            limits.max_prepare_bytes,
                        )
                        .map_err(|e| Error(e.to_string()))?;
                    if matched.max_tokens <= best.as_ref().map_or(0, |p| p.num_tokens) {
                        continue;
                    }
                    let mut objects = Vec::new();
                    for dependency in matched.objects {
                        let key = (
                            dependency.key.group_id,
                            dependency.key.content_hash.as_str(),
                            dependency.key.page_offset,
                        );
                        let Some(sources) = chosen.get(&key) else {
                            return Err(Error(
                                "native match requires an unavailable dependency".into(),
                            ));
                        };
                        objects.extend(sources.iter().cloned());
                    }
                    best = Some(PrefixPlan {
                        num_tokens: matched.max_tokens,
                        members,
                        objects,
                    });
                }
                Ok(best)
            }),
        })
    }
}

/// Backend source ownership before the read. Dropping this releases unused
/// staging; implementations must not expose addresses before `begin_read`.
pub trait PreparedSource: Send {
    /// The source ownership once reads may have been submitted.
    type Reading: ReadingSource;
    /// Check the remaining source TTL before any native read is submitted.
    fn begin_read(self) -> Result<Self::Reading, Error>;
}

/// An issued source lease. Drop must NOT release it before native retirement.
pub trait ReadingSource: Send {
    /// The registered source descriptors in preparation key order.
    fn source(&self) -> &Ready;
    /// Called only after every reader retired; confirms the lease was alive.
    fn release_retired(self) -> Result<bool, Error>;
}

impl PreparedSource for offload::PreparedLease {
    type Reading = offload::ReadingLease;
    fn begin_read(self) -> Result<Self::Reading, Error> {
        offload::PreparedLease::begin_read(self).map_err(Into::into)
    }
}
impl ReadingSource for offload::ReadingLease {
    fn source(&self) -> &Ready {
        offload::ReadingLease::source(self)
    }
    fn release_retired(self) -> Result<bool, Error> {
        self.retired().release().map_err(Into::into)
    }
}

/// Only the storage network is abstracted; planning and lifetime logic are shared.
pub trait Backend: Send + Sync {
    /// Observe optional native metadata stages without exposing scheduler state.
    fn observe_queries(&self, _observer: Option<offload::QueryObserver>) {}
    /// Prepared source ownership.
    type Prepared: PreparedSource;
    /// Complete SSD replicas, in input key order. Empty rows are misses.
    fn query(&self, keys: &[String]) -> Result<Vec<Vec<Replica>>, Error>;
    /// Prepare exactly these objects at one provider without reader destinations.
    fn prepare(
        &self,
        endpoint: &str,
        keys: &[String],
        bytes: &[u64],
        generations: &[[u64; 2]],
    ) -> Result<Self::Prepared, Error>;
}

/// The deployed Mooncake SDK, selected explicitly at startup.
pub struct Mooncake {
    /// Native RPC adapter loaded separately from the transfer engine.
    pub client: Arc<offload::Client>,
    /// Master RPC endpoint.
    pub master: String,
    /// Object tenant.
    pub tenant: String,
    /// Per-RPC deadline, including connection setup.
    pub timeout: Duration,
}

impl Backend for Mooncake {
    fn observe_queries(&self, observer: Option<offload::QueryObserver>) {
        self.client.set_query_observer(observer);
    }
    type Prepared = offload::PreparedLease;
    fn query(&self, keys: &[String]) -> Result<Vec<Vec<Replica>>, Error> {
        self.client
            .query(&self.master, &self.tenant, keys, self.timeout)
            .map_err(Into::into)
    }
    fn prepare(
        &self,
        endpoint: &str,
        keys: &[String],
        bytes: &[u64],
        generations: &[[u64; 2]],
    ) -> Result<Self::Prepared, Error> {
        self.client
            .prepare(
                endpoint,
                &self.tenant,
                keys,
                bytes,
                generations,
                self.timeout,
            )
            .map_err(Into::into)
    }
}

/// One bounded request's source work. These are not inference memory limits.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Unique object keys across all candidate boundaries.
    pub max_query_keys: usize,
    /// Candidate complete boundaries, longest first.
    pub max_candidates: usize,
    /// Bytes staged for this request, deduplicated across owners.
    pub max_prepare_bytes: u64,
    /// Bytes in each provider prepare RPC, within the provider's arena limit.
    pub max_source_batch_bytes: u64,
    /// Provider batches per request, bounding RPC and lease bookkeeping.
    pub max_source_batches: usize,
}

/// Source staging reserved by this reader, including unknown native lifetimes.
#[derive(Clone)]
pub struct SourceBudget(Arc<Mutex<BudgetState>>);

struct BudgetState {
    limit: u64,
    held: u64,
    quarantined: u64,
}
struct Credit {
    budget: SourceBudget,
    bytes: u64,
}

impl SourceBudget {
    /// An explicit byte budget shared by all preparations on this worker.
    pub fn new(limit: u64) -> Result<Self, Error> {
        if limit == 0 {
            return Err(Error("zero source staging budget".into()));
        }
        Ok(Self(Arc::new(Mutex::new(BudgetState {
            limit,
            held: 0,
            quarantined: 0,
        }))))
    }
    /// (held bytes, bytes withheld after unproven retirement).
    pub fn usage(&self) -> (u64, u64) {
        let state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        (state.held, state.quarantined)
    }
    /// Advisory remaining bytes; only reserve performs admission.
    pub fn available(&self) -> u64 {
        let state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        state.limit - state.held
    }
    fn reserve(&self, bytes: u64) -> Option<Credit> {
        let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let held = state.held.checked_add(bytes)?;
        if held > state.limit {
            return None;
        }
        state.held = held;
        Some(Credit {
            budget: self.clone(),
            bytes,
        })
    }
}
impl Credit {
    fn quarantine(mut self) {
        let mut state = self.budget.0.lock().unwrap_or_else(|e| e.into_inner());
        state.quarantined += self.bytes;
        // Keep the charge until worker restart. A timer is not DMA retirement.
        self.bytes = 0;
    }
}
impl Drop for Credit {
    fn drop(&mut self) {
        self.budget.0.lock().unwrap_or_else(|e| e.into_inner()).held -= self.bytes;
    }
}

/// A queried complete boundary. It owns no source lease or destination pages.
pub struct Hit {
    plan: PrefixPlan,
    unique: Vec<(String, Replica)>,
    bytes: u64,
}
impl Hit {
    /// Prepare only the pages ordinary admission actually needs. Query may
    /// have included pages that became local while the metadata was in flight.
    pub fn restrict_to(
        mut self,
        destinations: &[ts_scheduler::PeerPageSlotView],
    ) -> Result<Self, Error> {
        for destination in destinations {
            for rank in 0..self.plan.members {
                if !self.plan.objects.iter().any(|object| {
                    object.rank == rank
                        && object.group_id == destination.group_id
                        && object.slot == destination.slot
                }) {
                    return Err(Error(
                        "admitted destination missing from storage plan".into(),
                    ));
                }
            }
        }
        self.plan.objects.retain(|object| {
            destinations
                .iter()
                .any(|page| page.group_id == object.group_id && page.slot == object.slot)
        });
        if self.plan.objects.is_empty() {
            return Err(Error("empty storage preparation".into()));
        }
        let keys: HashSet<_> = self
            .plan
            .objects
            .iter()
            .map(|object| object.key.as_str())
            .collect();
        self.unique.retain(|(key, _)| keys.contains(key.as_str()));
        self.bytes = self
            .unique
            .iter()
            .try_fold(0u64, |sum, (_, replica)| sum.checked_add(replica.bytes))
            .ok_or_else(|| Error("prefix byte count overflow".into()))?;
        Ok(self)
    }

    /// Exact boundary to consider in a routing/admission cost estimate.
    pub fn num_tokens(&self) -> i32 {
        self.plan.num_tokens
    }
    /// Bytes copied to all reader owners, including replicated destinations.
    pub fn transfer_bytes(&self) -> Result<u64, Error> {
        self.plan.objects.iter().try_fold(0u64, |n, object| {
            let bytes = if object.fragments.is_empty() {
                object.bytes
            } else {
                object.fragments.iter().try_fold(0u64, |sum, fragment| {
                    fragment
                        .bytes
                        .checked_mul(fragment.rows)
                        .and_then(|bytes| sum.checked_add(bytes))
                        .ok_or_else(|| Error("fragment transfer byte count overflow".into()))
                })?
            };
            n.checked_add(bytes)
                .ok_or_else(|| Error("prefix transfer byte count overflow".into()))
        })
    }
    /// Physical bytes to stage, deduplicated across logical owners.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// Query only the supplied bounded complete-boundary candidates. A Full hit
/// without its SWA/State/owner dependencies cannot become a hit.
pub fn query<B: Backend>(
    backend: &B,
    candidates: &[PrefixPlan],
    limits: Limits,
) -> Result<Option<Hit>, Error> {
    if limits.max_query_keys == 0
        || limits.max_query_keys > 1024
        || limits.max_candidates == 0
        || limits.max_prepare_bytes == 0
        || limits.max_source_batch_bytes == 0
        || limits.max_source_batch_bytes > (1 << 31)
        || limits.max_source_batches == 0
        || candidates.len() > limits.max_candidates
    {
        return Err(Error("invalid or exceeded source limits".into()));
    }
    let mut keys = Vec::new();
    let mut sizes = HashMap::new();
    let mut previous = i32::MAX;
    let mut members = None;
    for (index, plan) in candidates.iter().enumerate() {
        if candidates[..index].contains(plan) {
            return Err(Error("duplicate complete-boundary candidate".into()));
        }
        if plan.num_tokens <= 0
            || plan.num_tokens > previous
            || plan.members == 0
            || members.is_some_and(|n| n != plan.members)
            || plan.objects.is_empty()
        {
            return Err(Error(
                "invalid complete-boundary candidate order/shape".into(),
            ));
        }
        previous = plan.num_tokens;
        members = Some(plan.members);
        let mut slots = HashSet::new();
        for object in &plan.objects {
            if object.rank >= plan.members
                || object.slot < 0
                || object.bytes == 0
                || object.key.is_empty()
                || !slots.insert((object.rank, object.group_id, object.slot))
            {
                return Err(Error("invalid or duplicated prefix dependency".into()));
            }
            if let Some(bytes) = sizes.insert(object.key.clone(), object.bytes) {
                if bytes != object.bytes {
                    return Err(Error("conflicting object sizes".into()));
                }
            } else {
                keys.push(object.key.clone());
                if keys.len() > limits.max_query_keys {
                    return Err(Error("query key budget exceeded".into()));
                }
            }
        }
        if (0..plan.members).any(|rank| !plan.objects.iter().any(|o| o.rank == rank)) {
            return Err(Error("missing owner's dependency plan".into()));
        }
    }
    if keys.is_empty() {
        return Ok(None);
    }
    let rows = backend.query(&keys)?;
    if rows.len() != keys.len() {
        return Err(Error("query result shape mismatch".into()));
    }
    let locations: HashMap<_, _> = keys.into_iter().zip(rows).collect();
    for plan in candidates {
        let mut selected = BTreeMap::new();
        let mut complete = true;
        for object in &plan.objects {
            let location = locations[&object.key]
                .iter()
                .filter(|r| r.bytes == object.bytes && !r.endpoint.is_empty())
                .min_by(|a, b| a.endpoint.cmp(&b.endpoint));
            let Some(replica) = location else {
                complete = false;
                break;
            };
            selected.insert(object.key.clone(), replica.clone());
        }
        if !complete {
            continue;
        }
        let bytes = selected
            .values()
            .try_fold(0u64, |sum, replica| sum.checked_add(replica.bytes))
            .ok_or_else(|| Error("prefix byte count overflow".into()))?;
        if bytes > limits.max_prepare_bytes {
            continue;
        }
        return Ok(Some(Hit {
            plan: plan.clone(),
            bytes,
            unique: selected.into_iter().collect(),
        }));
    }
    Ok(None)
}

struct Batch<S> {
    keys: Vec<String>,
    source: S,
}

/// Prepared source buffers waiting for ordinary L1 admission. Dropping an
/// unadmitted prefix releases sources and credits; it never touches L1/L2.
pub struct PreparedPrefix<P: PreparedSource> {
    plan: PrefixPlan,
    batches: Vec<Batch<P>>,
    credit: Credit,
}

/// Stage a queried hit. Errors unwind all earlier source batches. The caller
/// must discard stale hits and reacquire on a later attempt, not publish them.
pub fn prepare<B: Backend>(
    backend: &B,
    hit: Hit,
    limits: Limits,
    budget: &SourceBudget,
) -> Result<Option<PreparedPrefix<B::Prepared>>, Error> {
    let Some(credit) = budget.reserve(hit.bytes) else {
        return Ok(None);
    };
    if hit.bytes > limits.max_prepare_bytes
        || limits.max_source_batch_bytes == 0
        || limits.max_source_batch_bytes > (1 << 31)
        || limits.max_source_batches == 0
    {
        return Err(Error("invalid preparation limits".into()));
    }
    let mut by_owner: BTreeMap<String, Vec<(String, Replica)>> = BTreeMap::new();
    for (key, replica) in hit.unique {
        by_owner
            .entry(replica.endpoint.clone())
            .or_default()
            .push((key, replica));
    }
    let mut jobs = Vec::new();
    for (endpoint, objects) in by_owner {
        let mut keys = Vec::new();
        let mut sizes = Vec::new();
        let mut generations = Vec::new();
        let mut total = 0u64;
        for (key, replica) in objects {
            let bytes = replica.bytes;
            if bytes > limits.max_source_batch_bytes {
                return Err(Error("object exceeds source batch capacity".into()));
            }
            if keys.len() == 1024 || total > limits.max_source_batch_bytes - bytes {
                jobs.push((
                    endpoint.clone(),
                    std::mem::take(&mut keys),
                    std::mem::take(&mut sizes),
                    std::mem::take(&mut generations),
                ));
                total = 0;
            }
            keys.push(key);
            sizes.push(bytes);
            generations.push(replica.generation);
            total += bytes;
        }
        if !keys.is_empty() {
            jobs.push((endpoint, keys, sizes, generations));
        }
    }
    if jobs.len() > limits.max_source_batches {
        return Err(Error("source batch budget exceeded".into()));
    }
    let mut batches = Vec::new();
    for (endpoint, keys, sizes, generations) in jobs {
        let source = backend.prepare(&endpoint, &keys, &sizes, &generations)?;
        batches.push(Batch { keys, source });
    }
    Ok(Some(PreparedPrefix {
        plan: hit.plan,
        batches,
        credit,
    }))
}

impl<P: PreparedSource> PreparedPrefix<P> {
    /// Boundary prepared for admission. It is not published in the reader cache.
    pub fn num_tokens(&self) -> i32 {
        self.plan.num_tokens
    }
    /// After ordinary admission and its Device fence, reject expired source
    /// leases before exposing addresses. On partial failure no read was submitted.
    pub fn begin_read(self) -> Result<ReadingPrefix<P::Reading>, Error> {
        let mut batches: Vec<Batch<P::Reading>> = Vec::new();
        for batch in self.batches {
            match batch.source.begin_read() {
                Ok(source) => batches.push(Batch {
                    keys: batch.keys,
                    source,
                }),
                Err(error) => {
                    for batch in batches {
                        let _ = batch.source.release_retired();
                    }
                    return Err(error);
                }
            }
        }
        Ok(ReadingPrefix {
            plan: self.plan,
            batches,
            credit: Some(self.credit),
            retired: false,
        })
    }
}

/// Sources possibly in use by native readers. Dropping without `finish` keeps
/// leases at their providers and quarantines credits. The caller must also
/// keep destination pages until native retirement or terminate the worker.
pub struct ReadingPrefix<R: ReadingSource> {
    plan: PrefixPlan,
    batches: Vec<Batch<R>>,
    credit: Option<Credit>,
    retired: bool,
}

/// Facts to feed into ordinary landing agreement; only Complete publishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Completion {
    /// Every owner read and retired, and every provider confirmed its live lease.
    Complete,
    /// Safe to retry/recompute: no writes remain, but some bytes are not vouched for.
    FailedRetired,
    /// Destination ownership must be retained; do not turn a timeout into success.
    Unretired,
}

impl<R: ReadingSource> ReadingPrefix<R> {
    /// The exact boundary represented by these sources.
    pub fn num_tokens(&self) -> i32 {
        self.plan.num_tokens
    }
    /// Immutable sources for one rank's admitted destinations. This includes
    /// all dependencies; ordinary admission may already hold some of them.
    pub fn objects(&self, rank: usize) -> Result<Vec<PreparedObject>, Error> {
        if rank >= self.plan.members {
            return Err(Error("unknown read owner".into()));
        }
        let mut sources = HashMap::new();
        for batch in &self.batches {
            let source = batch.source.source();
            if source.addresses.len() != batch.keys.len() || source.session.is_empty() {
                return Err(Error("prepared source shape mismatch".into()));
            }
            for (key, address) in batch.keys.iter().zip(&source.addresses) {
                sources.insert(key, (source.session.as_str(), *address));
            }
        }
        self.plan
            .objects
            .iter()
            .filter(|o| o.rank == rank)
            .map(|o| {
                let (session, address) = sources
                    .get(&o.key)
                    .ok_or_else(|| Error("missing prepared dependency".into()))?;
                if *address == 0 || address.checked_add(o.bytes).is_none() {
                    return Err(Error("invalid prepared address range".into()));
                }
                Ok(PreparedObject {
                    group_id: o.group_id,
                    slot: o.slot,
                    session: (*session).into(),
                    address: *address,
                    bytes: o.bytes,
                    fragments: o.fragments.to_vec(),
                })
            })
            .collect()
    }
    /// Apply the agreed outcomes, one per reader member. A malformed/missing
    /// report cannot prove retirement. Release all retired sources even if one
    /// provider has restarted, expired its lease or failed its release RPC.
    pub fn finish(mut self, outcomes: &[ReadOutcome]) -> Completion {
        if outcomes.len() != self.plan.members || outcomes.iter().any(|o| !o.retired()) {
            return Completion::Unretired;
        }
        self.retired = true;
        let mut complete = outcomes.iter().all(|o| o.succeeded());
        for batch in self.batches.drain(..) {
            complete &= batch.source.release_retired().unwrap_or(false);
        }
        if complete {
            Completion::Complete
        } else {
            Completion::FailedRetired
        }
    }
}
impl<R: ReadingSource> Drop for ReadingPrefix<R> {
    fn drop(&mut self) {
        if !self.retired {
            if let Some(credit) = self.credit.take() {
                credit.quarantine();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peer::{
        geometry::{DeviceField, HostGroup, HostPool, RankGeometry},
        prepared::read_spans,
        read::{Arena, PageReader},
    };
    use ts_scheduler::PeerPageView;

    // Substitute only the remote storage provider. Source bytes are copied by
    // the same scatter planner used for native reads, using a real CPU arena.
    #[derive(Default)]
    struct State {
        queries: usize,
        next: u64,
        live: HashSet<u64>,
        calls: usize,
        fail_call: Option<usize>,
        expire_call: Option<usize>,
    }
    #[derive(Clone)]
    struct Store {
        state: Arc<Mutex<State>>,
        values: BTreeMap<String, (String, Vec<u8>)>,
        arena: Arena,
    }
    struct Prepared {
        store: Store,
        id: u64,
        ready: Ready,
        expires: bool,
        release: bool,
    }
    struct Reading(Prepared);
    impl Drop for Prepared {
        fn drop(&mut self) {
            if self.release {
                self.store.state.lock().unwrap().live.remove(&self.id);
            }
        }
    }
    impl PreparedSource for Prepared {
        type Reading = Reading;
        fn begin_read(mut self) -> Result<Reading, Error> {
            if self.expires {
                return Err(Error("source TTL too short".into()));
            }
            self.release = false;
            Ok(Reading(self))
        }
    }
    impl ReadingSource for Reading {
        fn source(&self) -> &Ready {
            &self.0.ready
        }
        fn release_retired(self) -> Result<bool, Error> {
            Ok(self.0.store.state.lock().unwrap().live.remove(&self.0.id))
        }
    }
    impl Backend for Store {
        type Prepared = Prepared;
        fn query(&self, keys: &[String]) -> Result<Vec<Vec<Replica>>, Error> {
            self.state.lock().unwrap().queries += 1;
            Ok(keys
                .iter()
                .map(|key| {
                    self.values
                        .get(key)
                        .map(|(endpoint, bytes)| {
                            vec![Replica {
                                endpoint: endpoint.clone(),
                                bytes: bytes.len() as u64,
                                generation: [1, key.len() as u64],
                            }]
                        })
                        .unwrap_or_default()
                })
                .collect())
        }
        fn prepare(
            &self,
            endpoint: &str,
            keys: &[String],
            sizes: &[u64],
            generations: &[[u64; 2]],
        ) -> Result<Prepared, Error> {
            let mut state = self.state.lock().unwrap();
            state.calls += 1;
            if state.fail_call == Some(state.calls) {
                return Err(Error("source arena full".into()));
            }
            state.next += 1;
            let id = state.next;
            let expires = state.expire_call == Some(state.calls);
            state.live.insert(id);
            let mut addresses = Vec::new();
            assert_eq!(generations.len(), keys.len());
            for (i, (key, bytes)) in keys.iter().zip(sizes).enumerate() {
                assert_eq!(generations[i], [1, key.len() as u64]);
                let (owner, value) = &self.values[key];
                assert_eq!(owner, endpoint);
                assert_eq!(value.len() as u64, *bytes);
                let address = id * 1024 + i as u64 * 64;
                self.arena.write(address, value);
                addresses.push(address);
            }
            Ok(Prepared {
                store: self.clone(),
                id,
                expires,
                release: true,
                ready: Ready {
                    batch_id: id,
                    addresses,
                    session: endpoint.into(),
                    ttl_ms: 60_000,
                },
            })
        }
    }
    fn store() -> Store {
        Store {
            state: Arc::new(Mutex::new(State::default())),
            arena: Arena::new(100_000),
            values: BTreeMap::from([
                ("full".into(), ("owner-a".into(), vec![11; 16])),
                ("state".into(), ("owner-b".into(), vec![22; 16])),
            ]),
        }
    }
    const LIMITS: Limits = Limits {
        max_query_keys: 8,
        max_candidates: 4,
        max_prepare_bytes: 1024,
        max_source_batch_bytes: 64,
        max_source_batches: 4,
    };
    fn plan(members: usize) -> PrefixPlan {
        PrefixPlan {
            num_tokens: 128,
            members,
            objects: (0..members)
                .flat_map(|rank| {
                    [
                        Object {
                            key: "full".into(),
                            rank,
                            group_id: 0,
                            slot: 0,
                            bytes: 16,
                            fragments: Arc::from([]),
                        },
                        Object {
                            key: "state".into(),
                            rank,
                            group_id: 1,
                            slot: 0,
                            bytes: 16,
                            fragments: Arc::from([]),
                        },
                    ]
                })
                .collect(),
        }
    }
    fn prepared(store: &Store, budget: &SourceBudget, members: usize) -> PreparedPrefix<Prepared> {
        let hit = query(store, &[plan(members)], LIMITS).unwrap().unwrap();
        prepare(store, hit, LIMITS, budget).unwrap().unwrap()
    }

    #[test]
    fn inventory_stops_after_checked_dependencies_rule_out_the_suffix() {
        let backend = store();
        let mut candidate = plan(1);
        candidate.objects[0].key = "missing-first-kv".into();
        for slot in 2..32 {
            candidate.objects.push(Object {
                key: format!("later-{slot}"),
                rank: 0,
                group_id: 0,
                slot,
                bytes: 16,
                fragments: Arc::from([]),
            });
        }
        let limits = Limits {
            max_query_keys: 2,
            ..LIMITS
        };
        let result = query_inventory(
            &backend,
            vec![candidate].into(),
            &[],
            limits,
            std::time::Instant::now() + Duration::from_secs(1),
        )
        .unwrap();
        assert!(result.is_none());
        assert_eq!(backend.state.lock().unwrap().queries, 1);
    }

    #[test]
    fn inventory_batches_unique_physical_keys_without_losing_rank_coverage() {
        let backend = store();
        let limits = Limits {
            max_query_keys: 1,
            ..LIMITS
        };
        let hit = query_inventory(
            &backend,
            vec![plan(2)].into(),
            &[],
            limits,
            std::time::Instant::now() + Duration::from_secs(1),
        )
        .unwrap()
        .unwrap();
        assert_eq!(hit.num_tokens(), 128);
        assert_eq!(hit.bytes(), 32);
        assert_eq!(backend.state.lock().unwrap().queries, 2);
    }

    #[test]
    fn inventory_skips_dependencies_of_a_prefix_already_ruled_out() {
        let backend = store();
        let mut long = plan(1);
        long.num_tokens = 102_400;
        long.objects[1].key = "missing-history-page".into();
        for slot in 2..1024 {
            long.objects.push(Object {
                key: format!("unreachable-state-{slot}"),
                rank: 0,
                group_id: 1,
                slot: 1,
                bytes: 16,
                fragments: Arc::from([]),
            });
        }
        let hit = query_inventory(
            &backend,
            vec![long, plan(1)].into(),
            &[],
            Limits {
                max_query_keys: 2,
                ..LIMITS
            },
            std::time::Instant::now() + Duration::from_secs(1),
        )
        .unwrap()
        .unwrap();
        assert_eq!(hit.num_tokens(), 128);
        assert_eq!(hit.bytes(), 32);
        assert_eq!(backend.state.lock().unwrap().queries, 2);
    }

    #[test]
    fn inventory_batches_lower_state_checkpoints_when_snapshots_are_sparse() {
        let backend = store();
        let candidates: Vec<_> = (1..=4)
            .rev()
            .map(|page| {
                let mut candidate = plan(1);
                candidate.num_tokens = page * 128;
                candidate.objects[1].slot = 1;
                if page != 1 {
                    candidate.objects[1].key = format!("absent-state-{page}");
                }
                candidate
            })
            .collect();
        let hit = query_inventory(
            &backend,
            candidates.into(),
            &[],
            LIMITS,
            std::time::Instant::now() + Duration::from_secs(1),
        )
        .unwrap()
        .unwrap();
        assert_eq!(hit.num_tokens(), 128);
        assert_eq!(hit.bytes(), 32);
        assert_eq!(backend.state.lock().unwrap().queries, 2);
    }

    #[test]
    fn a_raw_full_hit_without_the_checkpoint_is_not_a_resumable_hit() {
        let mut backend = store();
        backend.values.remove("state");
        assert!(query(&backend, &[plan(2)], LIMITS).unwrap().is_none());
        assert_eq!(backend.state.lock().unwrap().calls, 0);
    }
    #[test]
    fn only_a_complete_shorter_candidate_can_replace_an_incomplete_longer_one() {
        let backend = store();
        let mut long = plan(1);
        long.num_tokens = 256;
        long.objects[1].key = "state-at-256".into();
        let hit = query(&backend, &[long, plan(1)], LIMITS).unwrap().unwrap();
        assert_eq!(hit.num_tokens(), 128);
        assert_eq!(hit.bytes(), 32);
    }
    #[test]
    fn query_checks_all_owners_and_exact_object_sizes() {
        let backend = store();
        let mut candidate = plan(2);
        candidate.objects[3].key = "state-owner-1-missing".into();
        assert!(query(&backend, &[candidate], LIMITS).unwrap().is_none());
        let mut candidate = plan(1);
        candidate.objects[0].bytes = 15;
        assert!(query(&backend, &[candidate], LIMITS).unwrap().is_none());
    }
    #[test]
    fn queued_sources_are_bounded_and_cancellation_releases_them() {
        let backend = store();
        let budget = SourceBudget::new(32).unwrap();
        let ready = prepared(&backend, &budget, 2);
        assert_eq!(budget.usage(), (32, 0), "shared objects charged once");
        let hit = query(&backend, &[plan(1)], LIMITS).unwrap().unwrap();
        assert!(prepare(&backend, hit, LIMITS, &budget).unwrap().is_none());
        assert_eq!(backend.state.lock().unwrap().live.len(), 2);
        drop(ready);
        assert_eq!(budget.usage(), (0, 0));
        assert!(backend.state.lock().unwrap().live.is_empty());
    }
    #[test]
    fn partial_prepare_or_ttl_failure_releases_all_unused_sources() {
        for expire in [false, true] {
            let backend = store();
            let budget = SourceBudget::new(64).unwrap();
            if expire {
                backend.state.lock().unwrap().expire_call = Some(2);
            } else {
                backend.state.lock().unwrap().fail_call = Some(2);
            }
            let hit = query(&backend, &[plan(1)], LIMITS).unwrap().unwrap();
            let ready = prepare(&backend, hit, LIMITS, &budget);
            if expire {
                assert!(ready.unwrap().unwrap().begin_read().is_err());
            } else {
                assert!(ready.is_err());
            }
            assert!(backend.state.lock().unwrap().live.is_empty());
            assert_eq!(budget.usage(), (0, 0));
        }
    }
    #[test]
    fn unretired_or_missing_owner_reports_never_release_or_recycle_the_sources() {
        for outcomes in [
            vec![ReadOutcome::Unretired],
            vec![],
            vec![ReadOutcome::Complete, ReadOutcome::Complete],
        ] {
            let backend = store();
            let budget = SourceBudget::new(64).unwrap();
            let read = prepared(&backend, &budget, 1).begin_read().unwrap();
            assert_eq!(read.finish(&outcomes), Completion::Unretired);
            assert_eq!(backend.state.lock().unwrap().live.len(), 2);
            assert_eq!(budget.usage(), (32, 32));
        }
    }
    #[test]
    fn source_expiry_or_owner_read_failure_prevents_publication() {
        for expire in [false, true] {
            let backend = store();
            let budget = SourceBudget::new(64).unwrap();
            let read = prepared(&backend, &budget, 2).begin_read().unwrap();
            if expire {
                backend.state.lock().unwrap().live.remove(&1);
            }
            let outcome = if expire {
                ReadOutcome::Complete
            } else {
                ReadOutcome::FailedRetired
            };
            assert_eq!(
                read.finish(&[ReadOutcome::Complete, outcome]),
                Completion::FailedRetired
            );
            assert!(backend.state.lock().unwrap().live.is_empty());
            assert_eq!(budget.usage(), (0, 0));
        }
    }
    #[test]
    fn prepared_objects_from_multiple_owners_land_directly_and_release_together() {
        let backend = store();
        let budget = SourceBudget::new(64).unwrap();
        let read = prepared(&backend, &budget, 2).begin_read().unwrap();
        for rank in 0..2 {
            let base = 50_000 + rank as u64 * 1024;
            let geometry = RankGeometry {
                session: "reader".into(),
                push: None,
                host: Some(HostPool {
                    address: 0,
                    groups: (0..2)
                        .map(|_| HostGroup {
                            parent_bytes: 16,
                            packing: 1,
                            block_bytes: 16,
                            field_offsets: vec![("state-or-kv".into(), 0)],
                        })
                        .collect(),
                }),
                device: (0..2)
                    .map(|group_id| DeviceField {
                        group_id,
                        field_id: "state-or-kv".into(),
                        address: base + group_id as u64 * 256,
                        page_stride: 32,
                        bytes: 16,
                    })
                    .collect(),
            };
            let destinations: Vec<_> = (0..2)
                .map(|group_id| PeerPageView {
                    group_id,
                    slot: 0,
                    tier: ts_scheduler::PeerTier::Device,
                    block_id: 1,
                })
                .collect();
            let sources = read.objects(rank).unwrap();
            for (session, spans) in read_spans(&sources, &geometry, &destinations).unwrap() {
                assert_eq!(
                    backend.arena.read_outcome(&session, &spans),
                    ReadOutcome::Complete
                );
            }
            for group in 0..2 {
                assert_eq!(
                    backend.arena.read_bytes(base + group * 256 + 32, 16),
                    vec![11 * (group as u8 + 1); 16]
                );
                assert_eq!(
                    backend.arena.read_bytes(base + group * 256 + 48, 16),
                    vec![0; 16],
                    "padding untouched"
                );
            }
        }
        assert_eq!(
            read.finish(&[ReadOutcome::Complete; 2]),
            Completion::Complete
        );
        assert!(backend.state.lock().unwrap().live.is_empty());
        assert_eq!(budget.usage(), (0, 0));
    }
    #[test]
    fn bounded_queries_and_prepares_reject_before_staging() {
        let backend = store();
        assert!(query(
            &backend,
            &[plan(1)],
            Limits {
                max_query_keys: 1,
                ..LIMITS
            }
        )
        .is_err());
        assert!(query(&backend, &[plan(1), plan(1)], LIMITS).is_err());
        assert!(query(
            &backend,
            &[plan(1)],
            Limits {
                max_prepare_bytes: 31,
                ..LIMITS
            }
        )
        .unwrap()
        .is_none());
        let hit = query(&backend, &[plan(1)], LIMITS).unwrap().unwrap();
        let budget = SourceBudget::new(64).unwrap();
        assert!(prepare(
            &backend,
            hit,
            Limits {
                max_source_batches: 1,
                ..LIMITS
            },
            &budget
        )
        .is_err());
        assert_eq!(backend.state.lock().unwrap().calls, 0);
        assert_eq!(budget.usage(), (0, 0));
    }
    #[test]
    fn equal_boundary_layouts_require_one_complete_variant() {
        let mut backend = store();
        let mut private = plan(1);
        for object in &mut private.objects {
            object.key = format!("private-{}", object.key);
        }
        let shared = plan(1);
        let hit = query(&backend, &[private.clone(), shared.clone()], LIMITS)
            .unwrap()
            .unwrap();
        assert_eq!(hit.num_tokens(), 128);
        backend.values.remove("state");
        backend
            .values
            .insert("private-state".into(), ("owner-b".into(), vec![22; 16]));
        // Full in Decode's layout plus State in Prefill's layout is not a checkpoint.
        assert!(query(&backend, &[private, shared], LIMITS)
            .unwrap()
            .is_none());
    }
    #[test]
    fn sliced_network_bytes_do_not_reduce_source_staging_budget() {
        let backend = store();
        let mut candidate = plan(2);
        for object in &mut candidate.objects {
            object.fragments = Arc::from([super::super::prepared::StoredFragment {
                field: "state".into(),
                source_offset: 0,
                target_offset: 0,
                source_stride: 8,
                target_stride: 2,
                bytes: 2,
                rows: 2,
            }]);
        }
        let hit = query(&backend, &[candidate], LIMITS).unwrap().unwrap();
        assert_eq!(hit.bytes(), 32);
        assert_eq!(hit.transfer_bytes().unwrap(), 16);
    }
}

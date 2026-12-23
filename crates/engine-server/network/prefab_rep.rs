//! Server-side prefab replication: baseline spawn + hot deltas.
//!
//! Per-entity replication state lives in ECS components — [`NetworkEntity`]
//! (net id + paths), [`NetworkBaseline`] (last values known sent), the
//! [`NetworkDirty`] tag (written since the last emit). This module keeps only
//! the process-wide singletons (net id counter, prefab id registry, AOI slot
//! sets, staged input/output) and drives the work through two Flecs systems
//! run in order: spawn gate → hot deltas, plus Flecs observers (`OnSet`
//! dirty marks, `OnRemove` unbinds + destroy stream-outs). Relevance is
//! AOI AND PVS ([`Visibility`]); the slot's own pawn bypasses the PVS.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::path::Path;
use std::slice;
use std::sync::Arc;

use crate::network::visibility::Visibility;
use deerpunk_engine_common::components::{
    BaselineEntry, NetworkBaseline, NetworkDirty, NetworkEntity, TransformComponent, NET_FIELDS_MAX,
};
use deerpunk_engine_common::network::field_apply::{read_field, stream_in_field_snapshot};
use deerpunk_engine_common::network::field_path::FieldValue;
use deerpunk_engine_common::network::{
    encode_update_batch_packet, PrefabDefRpc, PrefabNetId, PrefabNetRegistry, SendTable,
    StreamEntityUpdate, StreamInRpc, StreamOutRpc,
};
use deerpunk_engine_common::property::{PropertyId, PropertyRegistry};
use deerpunk_engine_common::scene::{normalize_prefab_classname, PrefabManager};
use deerpunk_engine_common::string_pool::StringPool;
use deerpunk_engine_common::world::{
    ComponentId, EntityId, SystemId, SystemSchedule, WatchEvent, World,
};

/// One replication target's AOI state: player slot + pawn anchor.
#[derive(Clone, Copy, Debug)]
pub struct AoiSlot {
    pub slot: u32,
    /// Pawn position in world coords; `None` → slot is unfiltered (full stream).
    pub anchor: Option<[f32; 3]>,
}

/// Per-tick replication output: broadcast packets plus AOI-gated per-slot packets.
#[derive(Default)]
pub struct ReplicationOutput {
    pub broadcast: Vec<Vec<u8>>,
    /// `(slot, packets)` — delivered via the per-slot S2C path only.
    pub per_slot: Vec<(u32, Vec<Vec<u8>>)>,
    /// Hot updates staged by the `rep.hot_delta` system; split into one
    /// `StreamUpdate` batch per holding slot in [`ServerPrefabReplication::take_output`].
    updates: Vec<StreamEntityUpdate>,
}

impl ReplicationOutput {
    fn push_slot(&mut self, slot: u32, packet: Vec<u8>) {
        if let Some(entry) = self.per_slot.iter_mut().find(|(s, _)| *s == slot) {
            entry.1.push(packet);
        } else {
            self.per_slot.push((slot, vec![packet]));
        }
    }
}

/// Relevance of an entity at `pos` for one slot. `radius <= 0` disables AOI.
fn aoi_relevant(anchor: Option<[f32; 3]>, pos: Option<[f32; 3]>, radius: f32) -> bool {
    if radius <= 0.0 {
        return true;
    }
    match (anchor, pos) {
        // No pawn anchor or no entity position → cannot gate, stay relevant.
        (None, _) | (_, None) => true,
        (Some(a), Some(p)) => {
            let d2 = (a[0] - p[0]).powi(2) + (a[1] - p[1]).powi(2) + (a[2] - p[2]).powi(2);
            d2 <= radius * radius
        }
    }
}

/// Bind result for one [`NetworkEntity`] pass of the spawn gate / snapshot.
struct BindOutcome {
    net_id: u16,
    prefab_id: PrefabNetId,
    /// The net id was not bound before this pass (first bind, or re-bind after
    /// the binding was dropped) — dormant entities stream in exactly once.
    newly_bound: bool,
    dormant: bool,
}

// Bit i addresses hot[i], not a component id or a negotiated wire index.
const _: () = assert!(NET_FIELDS_MAX < u32::BITS as usize);
type HotPlan = Arc<[(ComponentId, u32)]>;

struct BoundEntity {
    net_id: u16,
    plan: HotPlan,
    pending: u32,
    layout_changed: bool,
}

pub struct ServerPrefabReplication {
    /// Zone/PVS visibility filter (unconfigured = no restriction).
    pub visibility: Visibility,
    next_net_id: u16,
    /// net_ids currently bound to a live server [`NetworkEntity`] → the prefab
    /// id resolved at bind time (re-entry `stream.in` skips the name lookup).
    bindings: HashMap<u16, PrefabNetId>,
    /// Reverse of [`Self::bindings`]: entity → net id. Lets the OnRemove
    /// observer unbind without reading the (possibly already freed) component.
    entity_net: HashMap<EntityId, BoundEntity>,
    /// Resolve names in this world once per distinct ordered set of hot paths.
    hot_plans: HashMap<Vec<u32>, HotPlan>,
    /// Net ids whose entity / component went away since the last
    /// [`Self::run_systems`], with the slots that held them; drained as
    /// per-holder `StreamOut`s at the next run (invisible recipients —
    /// slots not holding the entity — never see a destroy for it).
    pending_stream_out: Vec<(u16, Vec<u32>)>,
    /// Delivery sets: which net_ids each play-phase slot currently holds
    /// (non-dormant entities via the AOI gate, dormant ones via the join
    /// snapshot / bind broadcast).
    per_slot_spawned: HashMap<u32, HashSet<u16>>,
    prefab_ids: PrefabNetRegistry,
    fields: SendTable,
    /// Pending classname candidates for dynamic spawns. A spelling is interned
    /// only after its definition is loaded and fits on the wire.
    catalog_prefabs: HashSet<String>,
    /// Staged input for the replication systems (written by [`Self::stage_aoi`]).
    staged_slots: Vec<AoiSlot>,
    staged_radius: f32,
    /// Per-slot anchor from the last [`Self::stage_aoi`]: slots whose anchor
    /// moved (or were seen for the first time) re-run the full AOI sweep that
    /// tick; static anchors skip per-entity re-evaluation in the spawn gate.
    slot_anchor_cache: HashMap<u32, Option<[f32; 3]>>,
    /// Staged slots whose anchor moved since the previous stage (full sweep).
    moved_slots: Vec<u32>,
    /// Accumulated output of the last system run; taken by [`Self::take_output`].
    output: ReplicationOutput,
    /// `(slot, net_id)` pairs the spawn gate streamed in during the current
    /// run: their hot deltas would duplicate the stream.in payload, so
    /// [`Self::take_output`] suppresses them for that slot this tick.
    staged_stream_ins: HashSet<(u32, u16)>,
    /// Flecs `OnSet`/`OnRemove` observers + replication systems registered
    /// (once per world).
    systems_registered: bool,
    /// Manual system ids (0 until registered): spawn gate → hot delta.
    sys_gate: SystemId,
    sys_delta: SystemId,
}

impl Default for ServerPrefabReplication {
    fn default() -> Self {
        Self::new()
    }
}

impl ServerPrefabReplication {
    pub fn new() -> Self {
        Self::with_strings(Arc::default())
    }

    pub(crate) fn with_strings(strings: Arc<StringPool>) -> Self {
        Self {
            visibility: Visibility::default(),
            next_net_id: 1,
            bindings: HashMap::new(),
            entity_net: HashMap::new(),
            hot_plans: HashMap::new(),
            pending_stream_out: Vec::new(),
            per_slot_spawned: HashMap::new(),
            prefab_ids: PrefabNetRegistry::with_strings(strings),
            fields: SendTable::default(),
            catalog_prefabs: HashSet::new(),
            staged_slots: Vec::new(),
            staged_radius: 0.0,
            slot_anchor_cache: HashMap::new(),
            moved_slots: Vec::new(),
            output: ReplicationOutput::default(),
            staged_stream_ins: HashSet::new(),
            systems_registered: false,
            sys_gate: 0,
            sys_delta: 0,
        }
    }

    /// Reset per-map replication state. The Flecs observers and systems stay
    /// registered — they belong to the world, which outlives map loads.
    pub fn clear(&mut self) {
        let systems_registered = self.systems_registered;
        let (sys_gate, sys_delta) = (self.sys_gate, self.sys_delta);
        *self = Self::with_strings(Arc::clone(self.prefab_ids.strings()));
        self.systems_registered = systems_registered;
        self.sys_gate = sys_gate;
        self.sys_delta = sys_delta;
    }

    /// Register a classname so its [`PrefabDefRpc`] is sent at connect even if no entity exists yet.
    pub fn catalog_prefab(&mut self, classname: &str) {
        let name = normalize_prefab_classname(classname);
        if !name.is_empty() && !self.catalog_prefabs.contains(name) {
            self.catalog_prefabs.insert(name.to_owned());
        }
    }

    /// Net id `entity` is currently bound under (`None` = unbound / not a
    /// [`NetworkEntity`]). Reads the component, so dead entities return `None`
    /// (flecs rejects `get_raw` for non-alive ids).
    pub fn net_id_of(&self, world: &World, entity: EntityId) -> Option<u16> {
        if !world.is_alive(entity) {
            return None;
        }
        let ne_id = world.component_init::<NetworkEntity>();
        let ptr = world.get_raw(entity, ne_id) as *const NetworkEntity;
        if ptr.is_null() {
            return None;
        }
        let net_id = unsafe { &*ptr }.net_id;
        (net_id != 0).then_some(net_id)
    }

    /// Full baseline after map load / reconnect.
    pub fn baseline(&mut self, world: &World) -> Vec<Vec<u8>> {
        self.clear();
        self.snapshot(world)
    }

    /// The same mapping must precede every slot's first baseline, including late joins.
    pub fn field_table_packet(&mut self) -> &[u8] {
        self.fields.join_packet()
    }

    /// Prefab bodies for all classnames referenced in the current world (connect init).
    pub fn prefab_definition_packets(&mut self, gamedir: &Path, world: &World) -> Vec<Vec<u8>> {
        self.prefab_ids.clear();
        let disk_names = PrefabManager::list_disk_classnames(gamedir);
        let names = Self::collect_prefab_catalog(&disk_names, &self.catalog_prefabs, world);
        let mut out = Vec::with_capacity(names.len());
        for name in names {
            let Ok(next) = u16::try_from(out.len() + 1) else {
                log::warn!("[prefab_rep] prefab id space exhausted");
                break;
            };
            let def = match PrefabManager::read_from_disk(gamedir, &name) {
                Ok(def) => def,
                Err(e) => {
                    log::warn!("[prefab_rep] skip def '{name}': {e}");
                    continue;
                }
            };
            let prefab_id = PrefabNetId(next);
            let rpc = PrefabDefRpc {
                prefab_id,
                name: &name,
                def,
            };
            let Some(packet) = rpc.to_packet() else {
                log::warn!("[prefab_rep] skip def '{name}': definition does not fit on the wire");
                continue;
            };
            if let Err(e) = self.prefab_ids.register(prefab_id, &name) {
                log::warn!("[prefab_rep] skip def '{name}': {e}");
                continue;
            }
            out.push(packet);
        }
        out
    }

    fn collect_prefab_catalog<'a>(
        disk_names: &'a [String],
        catalog_prefabs: &'a HashSet<String>,
        world: &World,
    ) -> Vec<Cow<'a, str>> {
        let mut set: HashSet<Cow<'_, str>> = disk_names
            .iter()
            .map(|name| Cow::Borrowed(normalize_prefab_classname(name)))
            .chain(
                catalog_prefabs
                    .iter()
                    .map(|name| Cow::Borrowed(name.as_str())),
            )
            .collect();
        let ne_id = world.component_init::<NetworkEntity>();
        world.for_each_with_component(ne_id, |entity| {
            let ptr = world.get_raw(entity, ne_id) as *const NetworkEntity;
            if ptr.is_null() {
                return;
            }
            // SAFETY: `get_raw` returned non-null for this live entity, and the
            // pointer targets the registered `NetworkEntity` layout.
            let prefab = normalize_prefab_classname(unsafe { &*ptr }.prefab_str());
            if !prefab.is_empty() && !set.contains(prefab) {
                set.insert(Cow::Owned(prefab.to_owned()));
            }
        });
        let mut names: Vec<_> = set.into_iter().collect();
        names.sort_unstable();
        names
    }

    /// Join init: `stream.in` for every [`NetworkEntity`] (static scene, player, doors, …).
    pub fn snapshot(&mut self, world: &World) -> Vec<Vec<u8>> {
        self.ensure_systems(world);
        let ne_id = world.component_init::<NetworkEntity>();
        let mut out = Vec::new();
        world.for_each_with_component(ne_id, |entity| {
            let Some(bind) = self.bind_entity(world, entity, ne_id) else {
                return;
            };
            if let Some(packet) = self.build_stream_in(world, entity, &bind) {
                out.push(packet);
            }
        });
        out
    }

    /// Per-frame replication entry point for tests: one unfiltered virtual
    /// slot that already holds the full join snapshot, AOI disabled
    /// (radius 0 = relevant everywhere).
    #[cfg(test)]
    pub(crate) fn tick(&mut self, world: &World) -> Vec<Vec<u8>> {
        self.mark_slot_full(0);
        let out = self.tick_aoi(
            world,
            &[AoiSlot {
                slot: 0,
                anchor: None,
            }],
            0.0,
        );
        let mut all = out.broadcast;
        for (_, packets) in out.per_slot {
            all.extend(packets);
        }
        all
    }

    /// Stage the per-tick AOI input for the replication systems. Call before
    /// [`Self::run_systems`]; `radius <= 0` disables AOI (everything relevant
    /// everywhere, packets still split per slot).
    ///
    /// Per-slot anchors are diffed against the previous stage: a slot whose
    /// anchor moved (or is staged for the first time) re-runs the full AOI
    /// sweep that tick; otherwise the spawn gate only re-evaluates entities
    /// written since the last pass.
    pub fn stage_aoi(&mut self, slots: &[AoiSlot], radius: f32) {
        // Prune state for disconnected slots.
        self.per_slot_spawned
            .retain(|slot, _| slots.iter().any(|s| s.slot == *slot));
        self.slot_anchor_cache
            .retain(|slot, _| slots.iter().any(|s| s.slot == *slot));
        self.moved_slots.clear();
        // A radius change re-classifies every entity at once: treat it like
        // an anchor move so the gate re-runs the full sweep.
        let radius_changed = self.staged_radius != radius;
        // A PVS membership change (zone assignment, mask or player-zone edit)
        // re-classifies stationary entities: force the full sweep.
        let pvs_changed = self.visibility.take_changed();
        for slot in slots {
            let moved = radius_changed
                || pvs_changed
                || match self.slot_anchor_cache.get(&slot.slot) {
                    Some(prev) => prev != &slot.anchor,
                    None => true,
                };
            self.slot_anchor_cache.insert(slot.slot, slot.anchor);
            if moved {
                self.moved_slots.push(slot.slot);
            }
        }
        self.staged_slots = slots.to_vec();
        self.staged_radius = radius;
    }

    /// Run the replication systems in order: destroy flush → spawn gate →
    /// hot deltas. Packets accumulate into [`Self::take_output`].
    pub fn run_systems(&mut self, world: &World) {
        self.ensure_systems(world);
        self.output = ReplicationOutput::default();
        self.staged_stream_ins.clear();
        // Stream-outs for entities destroyed since the last pass (staged by
        // the OnRemove observer, including during map teardown — `clear()`
        // drops them again before the next snapshot). Delivered per holder
        // only: a slot whose PVS hid the entity never held it.
        for (net_id, holders) in std::mem::take(&mut self.pending_stream_out) {
            let packet = StreamOutRpc { net_id }.to_packet();
            for slot in holders {
                self.output.push_slot(slot, packet.clone());
            }
        }
        let (gate, delta) = (self.sys_gate, self.sys_delta);
        world.run_system(gate, 0.0);
        world.run_system(delta, 0.0);
    }

    /// Take the accumulated output of the last [`Self::run_systems`] pass,
    /// splitting staged hot updates into one batch packet per holding slot.
    pub fn take_output(&mut self) -> ReplicationOutput {
        let mut out = std::mem::take(&mut self.output);
        let updates = std::mem::take(&mut out.updates);
        if updates.is_empty() {
            return out;
        }
        // Hot deltas reach exactly the slots currently holding the entity
        // (AOI set); unfiltered slots hold everything. Split per recipient
        // before encoding — the wire holds at most 255 updates per packet, so
        // larger delivery sets chunk into several packets, each changed
        // entity arriving exactly once. Borrowed encoding: no field clones.
        for (&slot, spawned) in &self.per_slot_spawned {
            let mut batch: Vec<&StreamEntityUpdate> = Vec::new();
            for update in &updates {
                if spawned.contains(&update.net_id)
                    && !self.staged_stream_ins.contains(&(slot, update.net_id))
                {
                    batch.push(update);
                    if batch.len() == 255 {
                        out.push_slot(
                            slot,
                            encode_update_batch_packet(batch.drain(..), &self.fields),
                        );
                    }
                }
            }
            if !batch.is_empty() {
                out.push_slot(
                    slot,
                    encode_update_batch_packet(batch.drain(..), &self.fields),
                );
            }
        }
        out
    }

    /// AOI-aware replication pass (test helper): stage, run the systems, take.
    #[cfg(test)]
    pub(crate) fn tick_aoi(
        &mut self,
        world: &World,
        slots: &[AoiSlot],
        radius: f32,
    ) -> ReplicationOutput {
        self.stage_aoi(slots, radius);
        self.run_systems(world);
        self.take_output()
    }

    /// Record that `slot` received the full join snapshot (its AOI set starts
    /// at "everything bound"); later out-of-radius ticks trim it via StreamOut.
    pub fn mark_slot_full(&mut self, slot: u32) {
        let all: HashSet<u16> = self.bindings.keys().copied().collect();
        self.per_slot_spawned.insert(slot, all);
    }

    fn alloc_net_id(&mut self) -> Option<u16> {
        // Walk the whole id space once before reporting exhaustion: skip id 0
        // and every live binding, including after counter wrap.
        for _ in 0..u16::MAX {
            let id = self.next_net_id;
            self.next_net_id = self.next_net_id.wrapping_add(1);
            if self.next_net_id == 0 {
                self.next_net_id = 1;
            }
            if id != 0 && !self.bindings.contains_key(&id) {
                return Some(id);
            }
        }
        log::error!(
            "[prefab_rep] net id space exhausted (65535 live bindings) — entity not streamed"
        );
        None
    }

    fn hot_plan(&mut self, world: &World, net: &NetworkEntity) -> HotPlan {
        let paths = &net.hot[..net.hot_count as usize];
        if let Some(plan) = self.hot_plans.get(paths) {
            return Arc::clone(plan);
        }
        let reg = PropertyRegistry::global()
            .lock()
            .expect("property registry");
        let mut owners: Vec<(ComponentId, u32)> = Vec::new();
        for (index, &path) in paths.iter().enumerate() {
            // Registry descriptors can originate in another world. Resolve
            // the local Flecs id even if the entity lacks this component yet.
            let Some(id) = reg
                .component_key(PropertyId::from_u32(path))
                .and_then(|key| world.component_lookup(key))
            else {
                log::warn!(
                    "[prefab_rep] unresolved hot property {path} on {}",
                    net.prefab_str()
                );
                continue;
            };
            let bit = 1 << index;
            if let Some((_, mask)) = owners.iter_mut().find(|(owner, _)| *owner == id) {
                *mask |= bit;
            } else {
                owners.push((id, bit));
            }
        }
        let plan = HotPlan::from(owners);
        self.hot_plans.insert(paths.to_vec(), Arc::clone(&plan));
        plan
    }

    /// Bind one [`NetworkEntity`]: validate the prefab, assign/keep `net_id`
    /// (in-place component write — no Flecs event, no dirty mark) and record
    /// the binding. Returns `None` for entities that cannot stream (empty
    /// prefab name, unknown prefab id).
    fn bind_entity(
        &mut self,
        world: &World,
        entity: EntityId,
        ne_id: ComponentId,
    ) -> Option<BindOutcome> {
        let ptr = world.get_raw(entity, ne_id) as *mut NetworkEntity;
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `get_raw` returned non-null for this live entity; the write
        // below patches `net_id` in place, mirroring the previous plain-struct
        // bookkeeping (no OnSet event → no dirty mark for id assignment).
        let net = unsafe { &mut *ptr };
        // Fast path: already bound by THIS entity (the common per-tick case).
        // The prefab id was resolved at bind time; no name work, no registry
        // lookups. A binding recorded under another entity's id is not ours.
        if let Some(bound) = self
            .entity_net
            .get(&entity)
            .filter(|b| b.net_id == net.net_id)
        {
            if let Some(&prefab_id) = self.bindings.get(&net.net_id) {
                if bound.layout_changed {
                    let plan = self.hot_plan(world, net);
                    let bound = self.entity_net.get_mut(&entity).unwrap();
                    bound.plan = plan;
                    bound.layout_changed = false;
                    bound.pending = (1u32 << net.hot_count) - 1;
                }
                return Some(BindOutcome {
                    net_id: net.net_id,
                    prefab_id,
                    newly_bound: false,
                    dormant: net.is_dormant(),
                });
            }
        }
        let prefab = net.prefab_str();
        if prefab.is_empty() {
            log::warn!("[prefab_rep] NetworkEntity {entity:#x} has empty prefab name — skip");
            return None;
        }
        let prefab_id = self
            .prefab_ids
            .id_of(prefab)
            .unwrap_or(PrefabNetId::INVALID);
        if !prefab_id.is_valid() {
            log::warn!(
                "[prefab_rep] unknown prefab id for '{prefab}' ent={entity:#x} — skip stream.in"
            );
            return None;
        }
        let net_id = if net.net_id != 0 {
            if self.bindings.contains_key(&net.net_id) {
                // Explicit id still owned by another live entity: report the
                // conflict instead of overwriting its binding.
                log::error!(
                    "[prefab_rep] explicit net id {} already owned by another entity (claimant {entity:#x}) — skip",
                    net.net_id
                );
                return None;
            }
            net.net_id
        } else {
            self.alloc_net_id()?
        };
        let newly_bound = !self.bindings.contains_key(&net_id);
        // A replaced `NetworkEntity` (component re-`set` with a fresh id) is
        // not an OnRemove: retire the entity's previous binding so the client
        // sees StreamOut(old) before StreamIn(new).
        if let Some(old_net_id) = self.entity_net.get(&entity).map(|b| b.net_id) {
            if old_net_id != net_id && self.bindings.remove(&old_net_id).is_some() {
                self.retire_binding(old_net_id);
            }
        }
        net.net_id = net_id;
        self.bindings.insert(net_id, prefab_id);
        let plan = self.hot_plan(world, net);
        self.entity_net.insert(
            entity,
            BoundEntity {
                net_id,
                plan,
                pending: 0,
                layout_changed: false,
            },
        );
        Some(BindOutcome {
            net_id,
            prefab_id,
            newly_bound,
            dormant: net.is_dormant(),
        })
    }

    /// Drop a live binding and stage a holder-aware `StreamOut` for the next
    /// [`Self::run_systems`].
    fn retire_binding(&mut self, net_id: u16) {
        let mut holders = Vec::new();
        for (&slot, set) in &mut self.per_slot_spawned {
            if set.remove(&net_id) {
                holders.push(slot);
            }
        }
        if !holders.is_empty() {
            self.pending_stream_out.push((net_id, holders));
        }
    }

    /// Join init for one slot: `stream.in` for every [`NetworkEntity`] the
    /// slot's PVS allows (no AOI radius at join). Seeds the slot's AOI set
    /// with exactly the delivered net ids, so hot deltas and destroys reach
    /// only what the slot actually holds.
    pub fn snapshot_for_slot(&mut self, world: &World, slot: u32) -> Vec<Vec<u8>> {
        self.ensure_systems(world);
        let ne_id = world.component_init::<NetworkEntity>();
        let mut out = Vec::new();
        let mut delivered = HashSet::new();
        world.for_each_with_component(ne_id, |entity| {
            let Some(bind) = self.bind_entity(world, entity, ne_id) else {
                return;
            };
            // Dormant entities broadcast to everyone (existing contract);
            // the slot's own pawn bypasses PVS; otherwise the slot's PVS
            // decides.
            if !bind.dormant
                && !(self.visibility.is_pawn(slot, entity) || self.visibility.visible(slot, entity))
            {
                return;
            }
            if let Some(packet) = self.build_stream_in(world, entity, &bind) {
                delivered.insert(bind.net_id);
                out.push(packet);
            }
        });
        // A reconnect can reuse a slot before the previous world's removals
        // have drained. Its new snapshot supersedes those removals.
        for (_, holders) in &mut self.pending_stream_out {
            holders.retain(|&holder| holder != slot);
        }
        self.slot_anchor_cache.remove(&slot);
        self.per_slot_spawned.insert(slot, delivered);
        out
    }

    /// Build (and record) one `stream.in` packet for a bound entity: the hot
    /// snapshot becomes the entity's [`NetworkBaseline`], and a pending dirty
    /// mark is dropped (the baseline already holds the current values).
    fn build_stream_in(
        &mut self,
        world: &World,
        entity: EntityId,
        bind: &BindOutcome,
    ) -> Option<Vec<u8>> {
        let ne_id = world.component_init::<NetworkEntity>();
        let ptr = world.get_raw(entity, ne_id) as *const NetworkEntity;
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `get_raw` returned non-null for this live entity, and the
        // pointer targets the registered `NetworkEntity` layout.
        let net = unsafe { &*ptr };
        let (cold, hot) = stream_in_field_snapshot(world, entity, net);
        // Delta bookkeeping follows stream-in only when no recipient holds
        // the entity yet: the snapshot carries current values for the new
        // slot, while existing holders still delta against the shared
        // baseline — a re-stream-in must not replace it or clear the tag.
        let baseline_id = world.component_init::<NetworkBaseline>();
        let fresh = !world.has(entity, baseline_id);
        let generation = self.record_baseline(world, entity, &hot, fresh);
        if fresh {
            let dirty_id = world.component_init::<NetworkDirty>();
            if world.has(entity, dirty_id) {
                world.remove(entity, dirty_id);
            }
        }
        Some(StreamInRpc {
            net_id: bind.net_id,
            generation,
            prefab_id: bind.prefab_id,
            cold,
            hot,
        })
        .map(|rpc| rpc.to_packet(&self.fields))
    }

    /// Store `hot` as the entity's delta baseline and return the stream
    /// generation for this `stream.in` (`0` for the first, bumps after — the
    /// client drops same-generation re-streams as duplicates).
    fn record_baseline(
        &mut self,
        world: &World,
        entity: EntityId,
        hot: &[(PropertyId, FieldValue)],
        upsert_entries: bool,
    ) -> u8 {
        let baseline_id = world.component_init::<NetworkBaseline>();
        let generation = if world.has(entity, baseline_id) {
            let ptr = world.get_raw(entity, baseline_id) as *const NetworkBaseline;
            // SAFETY: existence checked above; the pointer targets the
            // registered `NetworkBaseline` layout.
            unsafe { &*ptr }.generation.wrapping_add(1)
        } else {
            0
        };
        let ptr = world.get_raw(entity, baseline_id) as *mut NetworkBaseline;
        if ptr.is_null() {
            // Deferred Flecs run (spawn gate): the component add is queued, so
            // route the first write through the API. The observer ignores
            // baseline bookkeeping.
            let mut value = NetworkBaseline {
                generation,
                ..Default::default()
            };
            for (path, field) in hot {
                value.upsert(BaselineEntry::from_field_value(*path, field));
            }
            world.set(entity, baseline_id, value);
        } else {
            // SAFETY: component existence checked above; the in-place write
            // keeps the baseline silent to the `OnSet` observer (bookkeeping,
            // not replicated game data). With `upsert_entries == false` only
            // the generation bumps: the entries stay as the shared delta
            // state the current holders still compare against.
            let baseline = unsafe { &mut *ptr };
            if upsert_entries {
                for (path, field) in hot {
                    baseline.upsert(BaselineEntry::from_field_value(*path, field));
                }
            }
            baseline.generation = generation;
        }
        generation
    }

    /// Register the Flecs observers (`OnSet` dirty marks, `OnRemove` unbinds)
    /// and the two replication systems. Idempotent, called lazily from the
    /// emit / run paths — they always receive the same world.
    fn ensure_systems(&mut self, world: &World) {
        if self.systems_registered {
            return;
        }
        self.systems_registered = true;
        let ne_id = world.component_init::<NetworkEntity>();
        let dirty_id = world.component_init::<NetworkDirty>();
        let baseline_id = world.component_init::<NetworkBaseline>();
        let ctx: &'static mut RepFfiCtx = Box::leak(Box::new(RepFfiCtx {
            world,
            rep: self,
            ne_id,
            transform_id: world.component_init::<TransformComponent>(),
            dirty_id,
            baseline_id,
        }));
        let ctx_ptr = (ctx as *mut RepFfiCtx) as *mut c_void;
        if world
            .register_component_observer("_", &[WatchEvent::OnSet], ctx_ptr, on_set_mark_dirty)
            .is_err()
        {
            log::warn!("[prefab_rep] OnSet observer failed — replicated writes stay unmarked");
        }
        // Entities whose `NetworkEntity` goes away (component removed or the
        // entity deleted) unbind immediately and stage a broadcast StreamOut
        // for the next [`Self::run_systems`]. The observer reads only the
        // rep-owned reverse map — the component may already be freed.
        if world
            .register_observer(
                "NetworkEntity",
                &[WatchEvent::OnRemove],
                ctx_ptr,
                on_net_entity_removed,
            )
            .is_err()
        {
            log::warn!(
                "[prefab_rep] NetworkEntity OnRemove observer failed — destroys stay unannounced"
            );
        }
        // Only entities written since the last emit (O(dirty), not O(all)).
        self.sys_gate = world.register_system(
            "rep.spawn_gate",
            "NetworkEntity",
            SystemSchedule::Manual,
            ctx_ptr,
            rep_spawn_gate_system,
        );
        self.sys_delta = world.register_system(
            "rep.hot_delta",
            "NetworkDirty",
            SystemSchedule::Manual,
            ctx_ptr,
            rep_hot_delta_system,
        );
        log::info!(
            "[prefab_rep] OnSet/OnRemove observers + rep.spawn_gate/rep.hot_delta registered"
        );
    }
}

/// Leaked FFI context shared by the replication observer and systems.
///
/// # SAFETY (dereferenced inside the Flecs callbacks)
/// `world` points into `ServerEngine` inside the address-stable
/// `ServerThreadCtx` whose raw pointer is already handed to the gamelib, and
/// `rep` points at the `ServerEngine.rep` field — both live for the whole
/// server process. Tests register from the same stack frame that owns the
/// `World` / `ServerPrefabReplication` locals, so the pointers stay valid for
/// every callback they can reach. Registration happens once per world and is
/// never torn down (the server world lives for the process).
#[repr(C)]
struct RepFfiCtx {
    world: *const World,
    rep: *mut ServerPrefabReplication,
    ne_id: ComponentId,
    transform_id: ComponentId,
    dirty_id: ComponentId,
    baseline_id: ComponentId,
}

/// Merge all component writes before the next emit, even while Flecs defers
/// structural changes (an added tag may not yet be visible to `has`).
fn on_set_mark_dirty(entities: &[EntityId], component: ComponentId, ctx: *mut c_void) {
    // SAFETY: see RepFfiCtx. Replication's own component writes must not
    // re-enter the binding map while stream-in is recording a baseline.
    let c = unsafe { &*(ctx as *const RepFfiCtx) };
    if component == c.baseline_id || component == c.dirty_id {
        return;
    }
    let world = unsafe { &*c.world };
    for &entity in entities {
        // SAFETY: server writes and replication run serially. Release the
        // binding borrow before adding a tag, which can fire other observers.
        let bindings = unsafe { &mut (*c.rep).entity_net };
        let Some(bound) = bindings.get_mut(&entity) else {
            continue; // first stream-in always reads the whole entity
        };
        if component == c.ne_id {
            bound.layout_changed = true;
        } else if let Some((_, mask)) = bound.plan.iter().find(|(id, _)| *id == component) {
            bound.pending |= mask;
        } else if component != c.transform_id {
            continue;
        }
        // Movement matters for AOI even when the transform is cold.
        if !world.has(entity, c.dirty_id) {
            world.add_component(entity, c.dirty_id);
        }
    }
}

/// `NetworkEntity` OnRemove bridge: unbind the entity and stage a broadcast
/// `StreamOut` for the next [`ServerPrefabReplication::run_systems`].
///
/// Replaces the former per-tick destroy sweep (a full `NetworkEntity` walk +
/// live-id set rebuild every tick). The id-reuse guard is implicit: only
/// [`ServerPrefabReplication::bind_entity`] assigns net ids and records them
/// in the reverse map, so a binding removed here is exactly a component /
/// entity that went away.
extern "C-unwind" fn on_net_entity_removed(
    entities: *const EntityId,
    count: u32,
    _dt: f32,
    ctx: *mut c_void,
) {
    if entities.is_null() || count == 0 {
        return;
    }
    // SAFETY: `ctx` is the `RepFfiCtx` leaked at registration (see its SAFETY
    // contract); `rep` is address-stable for the server lifetime.
    let c = unsafe { &*(ctx as *const RepFfiCtx) };
    let rep = unsafe { &mut *c.rep };
    for i in 0..count as usize {
        let entity = unsafe { *entities.add(i) };
        // Stale membership must not bleed into a reused entity id.
        rep.visibility.remove_entity(entity);
        let Some(BoundEntity { net_id, .. }) = rep.entity_net.remove(&entity) else {
            continue;
        };
        if rep.bindings.remove(&net_id).is_none() {
            continue;
        }
        rep.retire_binding(net_id);
    }
}

/// `rep.spawn_gate` — bind new [`NetworkEntity`] bindings, then per slot
/// stream in / stream out non-dormant entities by pawn distance. Dormant
/// entities broadcast once at bind; their hot paths still replicate.
extern "C-unwind" fn rep_spawn_gate_system(
    entities: *const EntityId,
    count: u32,
    _dt: f32,
    ctx: *mut c_void,
) {
    if entities.is_null() || count == 0 {
        return;
    }
    // SAFETY: `ctx` is the `RepFfiCtx` leaked at registration (see its SAFETY
    // contract); both pointers are address-stable for the server lifetime.
    let c = unsafe { &*(ctx as *const RepFfiCtx) };
    let world = unsafe { &*c.world };
    let rep = unsafe { &mut *c.rep };
    // Copy the batch out: binding below queues structural changes (baseline
    // add, tag drop) that Flecs applies after the run — never iterate storage
    // that callbacks mutate.
    let ids = unsafe { slice::from_raw_parts(entities, count as usize) }.to_vec();
    // AOI membership for an entity can only change when the entity moved
    // (OnSet dirty tag this tick) or a slot's pawn anchor moved (full sweep,
    // see `stage_aoi`). Static world + static entities → skip the position
    // read and the per-slot distance checks entirely.
    let full_sweep = !rep.moved_slots.is_empty();
    for entity in ids {
        let Some(bind) = rep.bind_entity(world, entity, c.ne_id) else {
            continue;
        };
        if bind.dormant {
            // Streamed to everyone once at bind (no AOI spawn/stream-out);
            // later hot-path changes flow through `rep.hot_delta`.
            if bind.newly_bound {
                if let Some(packet) = rep.build_stream_in(world, entity, &bind) {
                    rep.output.broadcast.push(packet);
                    // Every staged slot received the broadcast, so they all
                    // hold the entity: its hot deltas deliver to them (join
                    // slots are already recorded by `mark_slot_full`).
                    for set in rep.per_slot_spawned.values_mut() {
                        set.insert(bind.net_id);
                    }
                }
            }
            continue;
        }
        if !bind.newly_bound && !full_sweep && !world.has(entity, c.dirty_id) {
            continue;
        }
        let pos = read_field(world, entity, PropertyId::TRANSFORM_POSITION).and_then(|v| match v {
            FieldValue::Vec3(p) => Some(p),
            _ => None,
        });
        for slot_index in 0..rep.staged_slots.len() {
            // Copy the slot out: the loop body mutates `rep` state, so no
            // borrow into `staged_slots` may survive an iteration.
            let slot = rep.staged_slots[slot_index];
            let relevant = rep.visibility.is_pawn(slot.slot, entity)
                || (aoi_relevant(slot.anchor, pos, rep.staged_radius)
                    && rep.visibility.visible(slot.slot, entity));
            let spawned = rep
                .per_slot_spawned
                .get(&slot.slot)
                .is_some_and(|s| s.contains(&bind.net_id));
            if relevant && !spawned {
                if let Some(packet) = rep.build_stream_in(world, entity, &bind) {
                    rep.output.push_slot(slot.slot, packet);
                    rep.staged_stream_ins.insert((slot.slot, bind.net_id));
                }
                rep.per_slot_spawned
                    .entry(slot.slot)
                    .or_default()
                    .insert(bind.net_id);
            } else if !relevant && spawned {
                if let Some(set) = rep.per_slot_spawned.get_mut(&slot.slot) {
                    set.remove(&bind.net_id);
                }
                rep.output.push_slot(
                    slot.slot,
                    StreamOutRpc {
                        net_id: bind.net_id,
                    }
                    .to_packet(),
                );
            }
        }
    }
}

/// `rep.hot_delta` — compare each tagged entity's hot paths against its
/// [`NetworkBaseline`] and stage changed fields as updates. The tag is
/// drained either way: an entity compared and found clean sends nothing,
/// and an entity without a baseline was never streamed in (its updates
/// could not be delivered).
///
/// Dormancy does not suppress hot deltas: a dormant entity opts out of the
/// AOI spawn gate (streamed to everyone once at bind, never stream.out), but
/// its `NetworkEntity` hot paths still replicate — e.g. a map-placed prop
/// with an authored hot animation field. Its delivery set is the slots
/// holding it (every joined slot, via the join snapshot or the bind
/// broadcast).
extern "C-unwind" fn rep_hot_delta_system(
    entities: *const EntityId,
    count: u32,
    _dt: f32,
    ctx: *mut c_void,
) {
    if entities.is_null() || count == 0 {
        return;
    }
    // SAFETY: `ctx` is the `RepFfiCtx` leaked at registration (see its SAFETY
    // contract); `world` is address-stable and alive for the server lifetime.
    let c = unsafe { &*(ctx as *const RepFfiCtx) };
    let world = unsafe { &*c.world };
    let rep = unsafe { &mut *c.rep };
    // Copy the batch out (see rep_spawn_gate_system).
    let ids = unsafe { slice::from_raw_parts(entities, count as usize) }.to_vec();
    // Reused across the batch: one buffer for the whole pass, not one per
    // changed entity.
    let mut changed: Vec<(PropertyId, FieldValue)> = Vec::new();
    for entity in ids {
        let ne_ptr = world.get_raw(entity, c.ne_id) as *const NetworkEntity;
        if ne_ptr.is_null() {
            // Written but not a NetworkEntity (inspector / non-replicated
            // write): drain the mark like the old static set did.
            world.remove(entity, c.dirty_id);
            continue;
        }
        // SAFETY: `get_raw` returned non-null for this live entity, and the
        // pointer targets the registered `NetworkEntity` layout.
        let net = unsafe { &*ne_ptr };
        if net.net_id == 0 {
            // Not bound yet — the spawn gate streams full state on bind.
            world.remove(entity, c.dirty_id);
            continue;
        }
        let Some(bound) = rep.entity_net.get_mut(&entity) else {
            world.remove(entity, c.dirty_id);
            continue;
        };
        let mut pending = std::mem::take(&mut bound.pending);
        let baseline_ptr = world.get_raw(entity, c.baseline_id) as *mut NetworkBaseline;
        let baseline = unsafe { baseline_ptr.as_ref() };
        let Some(baseline) = baseline else {
            // Never streamed in (unknown prefab at bind, or the first
            // stream.in's baseline add is still queued this run): nothing to
            // compare against, and no slot holds the entity yet.
            world.remove(entity, c.dirty_id);
            continue;
        };
        changed.clear();
        while pending != 0 {
            let index = pending.trailing_zeros() as usize;
            pending &= pending - 1;
            let path = PropertyId::from_u32(net.hot[index]);
            let Some(val) = read_field(world, entity, path) else {
                continue;
            };
            if baseline
                .entry_for(path.as_u32())
                .is_some_and(|entry| entry.matches(&val))
            {
                continue;
            }
            changed.push((path, val));
        }
        // Delta semantics compare against the LAST SENT values: the tag is
        // drained once the comparison ran, clean or not.
        world.remove(entity, c.dirty_id);
        if changed.is_empty() {
            continue;
        }
        // Record what was just sent so the next delta compares against it.
        // SAFETY: existence checked above (`baseline` is non-null); the
        // in-place write stays silent to the `OnSet` observer.
        let baseline = unsafe { &mut *baseline_ptr };
        for (path, value) in &changed {
            baseline.upsert(BaselineEntry::from_field_value(*path, value));
        }
        rep.output.updates.push(StreamEntityUpdate {
            net_id: net.net_id,
            fields: std::mem::take(&mut changed),
        });
    }
}

#[cfg(test)]
mod prefab_catalog_tests {
    use super::*;

    #[test]
    fn prefab_wire_ids_are_sorted_after_validation_not_pool_insertion_order() {
        let gamedir = tempfile::tempdir().unwrap();
        let prefabs = gamedir.path().join("prefabs");
        std::fs::create_dir(&prefabs).unwrap();
        for name in ["zeta", "alpha"] {
            std::fs::write(
                prefabs.join(format!("{name}.prefab")),
                r#"{"components":{"TransformComponent":{}}}"#,
            )
            .unwrap();
        }
        std::fs::write(prefabs.join("bad.prefab"), "{invalid json").unwrap();
        std::fs::write(
            prefabs.join("oversized.prefab"),
            format!(r#"{{"meta":"{}"}}"#, "x".repeat(512 * 1024)),
        )
        .unwrap();

        let world = World::new();
        let component = world.component_init::<NetworkEntity>();
        let entity = world.spawn();
        let mut net = NetworkEntity::default();
        net.set_prefab("missing");
        world.set(entity, component, net);

        let catalogs = [["zeta", "alpha"], ["alpha", "zeta"]].map(|order| {
            let strings = Arc::new(StringPool::default());
            for name in order {
                strings.intern(name).unwrap();
            }
            let mut rep = ServerPrefabReplication::with_strings(Arc::clone(&strings));
            rep.catalog_prefab(" alpha.prefab.jsonc ");
            let packets = rep.prefab_definition_packets(gamedir.path(), &world);
            let entries: Vec<_> = packets
                .iter()
                .map(|packet| {
                    let rpc = PrefabDefRpc::decode(&packet[1..]).unwrap();
                    (rpc.prefab_id, rpc.name.to_owned())
                })
                .collect();
            assert_eq!(
                rep.prefab_ids.id_of("alpha.jsonc.prefab"),
                Some(PrefabNetId(1))
            );
            for rejected in ["bad", "oversized", "missing"] {
                assert!(rep.prefab_ids.id_of(rejected).is_none());
                assert!(strings.find(rejected).is_none());
            }

            let alpha = strings.find("alpha").unwrap();
            rep.clear();
            assert!(rep.prefab_ids.id_of("alpha").is_none());
            assert_eq!(rep.prefab_ids.strings().find("alpha"), Some(alpha));
            entries
        });
        let expected = [
            (PrefabNetId(1), "alpha".to_owned()),
            (PrefabNetId(2), "zeta".to_owned()),
        ];
        assert_eq!(catalogs[0], expected);
        assert_eq!(catalogs[1], expected);
    }
}

#[cfg(test)]
mod dirty_delta_tests {
    use super::*;
    use deerpunk_engine_common::components::{NetworkDirty, TransformComponent};
    use deerpunk_engine_common::network::protocol::SVC;
    use deerpunk_engine_common::network::{StreamInRpc, StreamOutRpc, StreamUpdateBatchRpc};
    use deerpunk_engine_common::property::{register_engine_layout_properties, PropertyRegistry};
    use glam::Vec3;

    /// Dirty-tag hot deltas: no changes → no packets; one field write → exactly
    /// that field's delta; spawn still sends full state; destroyed entities
    /// sweep their binding into a broadcast `StreamOut`.
    #[test]
    fn hot_deltas_follow_dirty_marks_only() {
        let mut rep = ServerPrefabReplication::new();
        rep.prefab_ids
            .register(PrefabNetId(1), "test_ent")
            .expect("register test prefab");
        // `rep` must outlive `world`: flecs fires OnRemove observers during
        // `ecs_fini` teardown, and the observer ctx points at `rep`.
        let world = World::new();
        register_engine_layout_properties(&world);
        let pos = PropertyRegistry::global()
            .lock()
            .unwrap()
            .resolve_path("TransformComponent.position")
            .expect("position property registered");

        let t_id = world.component_init::<TransformComponent>();
        let ne_id = world.component_init::<NetworkEntity>();
        let dirty_id = world.component_init::<NetworkDirty>();
        let spawn_ent = |y: f32| {
            let e = world.spawn();
            world.set(
                e,
                t_id,
                TransformComponent {
                    position: Vec3::new(0.0, y, 0.0),
                    ..Default::default()
                },
            );
            let mut ne = NetworkEntity::from_paths(&[pos], &[]);
            ne.set_prefab("test_ent");
            world.set(e, ne_id, ne);
            e
        };
        let e1 = spawn_ent(1.0);
        let e2 = spawn_ent(2.0);

        // Spawn: full initial state via `stream.in` for both entities.
        let spawn_packets = rep.snapshot(&world);
        let stream_ins = spawn_packets
            .iter()
            .filter(|p| StreamInRpc::decode(&p[1..], &Default::default()).is_some())
            .count();
        assert_eq!(stream_ins, 2, "snapshot sends full state per entity");

        // No writes since spawn: no delta work, dirty tags fully drained.
        assert!(rep.tick(&world).is_empty(), "no changes → no packets");
        assert!(
            !world.has(e1, dirty_id) && !world.has(e2, dirty_id),
            "marks drained"
        );

        // One field write on e1: the OnSet observer tags exactly that entity.
        world.set(
            e1,
            t_id,
            TransformComponent {
                position: Vec3::new(5.0, 1.0, 0.0),
                ..Default::default()
            },
        );
        assert!(world.has(e1, dirty_id), "OnSet observer marks the write");
        assert!(!world.has(e2, dirty_id), "unwritten entity stays clean");
        let packets = rep.tick(&world);
        assert_eq!(packets.len(), 1, "one update batch packet");
        let batch = StreamUpdateBatchRpc::decode(&packets[0][1..], &Default::default())
            .expect("decode batch");
        assert_eq!(batch.updates.len(), 1, "only the written entity");
        assert_eq!(batch.updates[0].net_id, rep.net_id_of(&world, e1).unwrap());
        assert_eq!(batch.updates[0].fields.len(), 1, "only the changed field");
        assert_eq!(batch.updates[0].fields[0].0, pos);
        match &batch.updates[0].fields[0].1 {
            FieldValue::Vec3(v) => assert_eq!(v, &[5.0, 1.0, 0.0]),
            other => panic!("expected Vec3 delta, got {other:?}"),
        }
        assert!(!world.has(e1, dirty_id), "compared entity is untagged");

        // Idle again: nothing.
        assert!(rep.tick(&world).is_empty());

        // Destroying an entity sweeps its binding into a broadcast StreamOut.
        let e2_net = rep.net_id_of(&world, e2).expect("e2 bound");
        world.destroy(e2);
        let packets = rep.tick(&world);
        assert_eq!(packets.len(), 1, "destroy sweep emits one stream.out");
        assert_eq!(
            StreamOutRpc::decode(&packets[0][1..])
                .expect("decode stream.out")
                .net_id,
            e2_net
        );
        assert!(rep.net_id_of(&world, e2).is_none());
    }

    #[test]
    fn movement_does_not_resend_hot_uri_and_rejoin_keeps_pending_edits() {
        use deerpunk_engine_common::components::Mesh3D;
        use deerpunk_engine_common::network::field_apply::apply_field;

        let mut rep = ServerPrefabReplication::new();
        rep.prefab_ids.register(PrefabNetId(1), "actor").unwrap();
        let world = World::new();
        register_engine_layout_properties(&world);
        let actor = world.spawn();
        let mesh = world.component_init::<Mesh3D>();
        let position = PropertyId::TRANSFORM_POSITION;
        let uri = PropertyId::MESH3D_MESH;
        let mut net = NetworkEntity::from_paths(&[uri, position], &[]);
        net.set_prefab("actor");
        world.set(actor, mesh, Mesh3D::with_uri("original"));
        world.set(
            actor,
            world.component_init::<TransformComponent>(),
            TransformComponent::default(),
        );
        world.set(actor, world.component_init::<NetworkEntity>(), net);
        let snapshot = rep.snapshot_for_slot(&world, 0);
        let initial = StreamInRpc::decode(&snapshot[0][1..], &Default::default()).unwrap();
        assert_eq!(initial.hot.len(), 2);
        assert!(rep.tick(&world).is_empty());

        // An indirect URI has no POD baseline and would always be sent if read.
        apply_field(&world, actor, position, &FieldValue::Vec3([1.0; 3]));
        let packets = rep.tick(&world);
        let batch = StreamUpdateBatchRpc::decode(&packets[0][1..], &Default::default()).unwrap();
        assert!(matches!(
            batch.updates[0].fields.as_slice(),
            [(p, FieldValue::Vec3(v))] if *p == position && *v == [1.0; 3]
        ));

        // Repeated writes coalesce; an intervening snapshot must neither
        // consume the existing holder's update nor serve stale data.
        world.set(actor, mesh, Mesh3D::with_uri("intermediate"));
        apply_field(&world, actor, position, &FieldValue::Vec3([2.0; 3]));
        world.set(actor, mesh, Mesh3D::with_uri("final"));
        let check = |fields: &[(PropertyId, FieldValue)]| {
            assert!(matches!(
                fields,
                [(u, FieldValue::Str(s)), (p, FieldValue::Vec3(v))]
                    if *u == uri && s == "final" && *p == position && *v == [2.0; 3]
            ));
        };
        for _ in 0..2 {
            let packets = rep.snapshot_for_slot(&world, 1);
            let join = StreamInRpc::decode(&packets[0][1..], &Default::default()).unwrap();
            check(&join.hot);
        }
        let packets = rep.tick(&world);
        let batch = StreamUpdateBatchRpc::decode(&packets[0][1..], &Default::default()).unwrap();
        check(&batch.updates[0].fields);
        assert!(rep.tick(&world).is_empty());
    }

    /// AOI: near slot gets `stream.in` + hot deltas, far slot gets nothing,
    /// leaving the radius emits `stream.out`, re-entering re-streams in.
    #[test]
    fn aoi_gates_spawns_and_hot_per_slot() {
        let mut rep = ServerPrefabReplication::new();
        rep.prefab_ids
            .register(PrefabNetId(1), "test_ent")
            .expect("register test prefab");
        // `rep` must outlive `world`: flecs fires OnRemove observers during
        // `ecs_fini` teardown, and the observer ctx points at `rep`.
        let world = World::new();
        register_engine_layout_properties(&world);
        let pos = PropertyRegistry::global()
            .lock()
            .unwrap()
            .resolve_path("TransformComponent.position")
            .expect("position property registered");

        let t_id = world.component_init::<TransformComponent>();
        let ne_id = world.component_init::<NetworkEntity>();
        let e = world.spawn();
        world.set(
            e,
            t_id,
            TransformComponent {
                position: Vec3::new(0.0, 1.0, 0.0),
                ..Default::default()
            },
        );
        let mut ne = NetworkEntity::from_paths(&[pos], &[]);
        ne.set_prefab("test_ent");
        world.set(e, ne_id, ne);

        let near = AoiSlot {
            slot: 1,
            anchor: Some([0.0, 0.0, 0.0]),
        };
        let far = AoiSlot {
            slot: 2,
            anchor: Some([100.0, 0.0, 0.0]),
        };
        let net_id = |p: &[(u32, Vec<Vec<u8>>)], slot: u32| {
            p.iter()
                .find(|(s, _)| *s == slot)
                .map(|(_, pkts)| pkts.len())
                .unwrap_or(0)
        };

        // Spawn: near slot receives stream.in, far slot nothing.
        let out = rep.tick_aoi(&world, &[near, far], 64.0);
        assert!(out.broadcast.is_empty());
        assert_eq!(net_id(&out.per_slot, 1), 1, "near slot gets stream.in");
        assert_eq!(net_id(&out.per_slot, 2), 0, "far slot gets nothing");
        let pkt = &out.per_slot.iter().find(|(s, _)| *s == 1).unwrap().1[0];
        let stream_in =
            StreamInRpc::decode(&pkt[1..], &Default::default()).expect("decode stream.in");
        assert_eq!(stream_in.net_id, rep.net_id_of(&world, e).unwrap());

        // No writes: idle.
        let out = rep.tick_aoi(&world, &[near, far], 64.0);
        assert!(out.broadcast.is_empty() && out.per_slot.is_empty());

        // Hot write: only the near slot sees the delta.
        world.set(
            e,
            t_id,
            TransformComponent {
                position: Vec3::new(1.0, 1.0, 0.0),
                ..Default::default()
            },
        );
        let out = rep.tick_aoi(&world, &[near, far], 64.0);
        assert_eq!(net_id(&out.per_slot, 1), 1, "near slot gets hot delta");
        assert_eq!(net_id(&out.per_slot, 2), 0, "far slot gets no hot delta");

        // Entity walks out of the near slot's radius → stream.out to slot 1.
        world.set(
            e,
            t_id,
            TransformComponent {
                position: Vec3::new(90.0, 1.0, 0.0),
                ..Default::default()
            },
        );
        let out = rep.tick_aoi(&world, &[near, far], 64.0);
        let pkt = &out
            .per_slot
            .iter()
            .find(|(s, _)| *s == 1)
            .expect("slot 1 gets a packet")
            .1[0];
        // Gate order: the walk-out tick carries the stream.out (the delta for
        // the move is computed but no longer reaches a slot that dropped it).
        let decoded = StreamOutRpc::decode(&pkt[1..]);
        assert!(decoded.is_some(), "far move emits stream.out to slot 1");

        // Walk back in → re-stream in.
        world.set(
            e,
            t_id,
            TransformComponent {
                position: Vec3::new(2.0, 1.0, 0.0),
                ..Default::default()
            },
        );
        let out = rep.tick_aoi(&world, &[near, far], 64.0);
        assert_eq!(
            net_id(&out.per_slot, 1),
            1,
            "re-entry: stream.in carries the current pose (no redundant delta)"
        );

        // Unfiltered slot (no pawn anchor) gets everything.
        let any = AoiSlot {
            slot: 3,
            anchor: None,
        };
        let out = rep.tick_aoi(&world, &[any], 64.0);
        assert_eq!(
            net_id(&out.per_slot, 3),
            1,
            "unfiltered slot gets stream.in"
        );
    }

    /// The pawn anchor drives AOI on its own: moving the pawn (without any
    /// entity write) re-runs the full sweep — far entities stream in / out as
    /// the radius crosses them — while a static pawn costs nothing per tick.
    #[test]
    fn aoi_anchor_move_triggers_full_sweep() {
        let mut rep = ServerPrefabReplication::new();
        rep.prefab_ids
            .register(PrefabNetId(1), "test_ent")
            .expect("register test prefab");
        // `rep` must outlive `world`: flecs fires OnRemove observers during
        // `ecs_fini` teardown, and the observer ctx points at `rep`.
        let world = World::new();
        register_engine_layout_properties(&world);
        let pos = PropertyRegistry::global()
            .lock()
            .unwrap()
            .resolve_path("TransformComponent.position")
            .expect("position property registered");

        let t_id = world.component_init::<TransformComponent>();
        let ne_id = world.component_init::<NetworkEntity>();
        let spawn_at = |x: f32| {
            let e = world.spawn();
            world.set(
                e,
                t_id,
                TransformComponent {
                    position: Vec3::new(x, 0.0, 0.0),
                    ..Default::default()
                },
            );
            let mut ne = NetworkEntity::from_paths(&[pos], &[]);
            ne.set_prefab("test_ent");
            world.set(e, ne_id, ne);
            e
        };
        let _near = spawn_at(10.0);
        let far = spawn_at(100.0);

        let slot1 = |x: f32| AoiSlot {
            slot: 1,
            anchor: Some([x, 0.0, 0.0]),
        };
        let net_id = |p: &[(u32, Vec<Vec<u8>>)], slot: u32| {
            p.iter()
                .find(|(s, _)| *s == slot)
                .map(|(_, pkts)| pkts.len())
                .unwrap_or(0)
        };

        // Pawn at 0: near streams in on the first (full) sweep, far not.
        let out = rep.tick_aoi(&world, &[slot1(0.0)], 64.0);
        assert_eq!(net_id(&out.per_slot, 1), 1, "near streams in");

        // Static pawn + static entities: no evaluation, no packets.
        let out = rep.tick_aoi(&world, &[slot1(0.0)], 64.0);
        assert!(
            out.broadcast.is_empty() && out.per_slot.is_empty(),
            "static world is free"
        );

        // Pawn walks toward the far entity (no entity writes): full sweep
        // streams it in; the near one is already held.
        let out = rep.tick_aoi(&world, &[slot1(60.0)], 64.0);
        let pkts = &out
            .per_slot
            .iter()
            .find(|(s, _)| *s == 1)
            .expect("slot 1 gets packets")
            .1;
        let stream_ins = pkts
            .iter()
            .filter(|p| StreamInRpc::decode(&p[1..], &Default::default()).is_some())
            .count();
        assert_eq!(stream_ins, 1, "far entity streams in on pawn approach");

        // Static again: free.
        let out = rep.tick_aoi(&world, &[slot1(60.0)], 64.0);
        assert!(out.broadcast.is_empty() && out.per_slot.is_empty());

        // Pawn walks back: the far entity falls out of radius → stream.out.
        let out = rep.tick_aoi(&world, &[slot1(0.0)], 64.0);
        let pkts = &out
            .per_slot
            .iter()
            .find(|(s, _)| *s == 1)
            .expect("slot 1 gets packets")
            .1;
        assert_eq!(pkts.len(), 1, "only the stream.out for the far entity");
        assert_eq!(
            StreamOutRpc::decode(&pkts[0][1..])
                .expect("decode stream.out")
                .net_id,
            rep.net_id_of(&world, far).unwrap()
        );
    }

    /// CharacterController move state flows through the generic hot-field
    /// path: the pawn delta carries velocity (`Vec3`) and grounded (`U32`)
    /// raw, and rewriting the same state emits nothing.
    #[test]
    fn character_controller_hot_fields_flow_as_deltas() {
        use deerpunk_engine_common::physics::CharacterController;

        let mut rep = ServerPrefabReplication::new();
        rep.prefab_ids
            .register(PrefabNetId(1), "test_ent")
            .expect("register test prefab");
        // `rep` must outlive `world`: flecs fires OnRemove observers during
        // `ecs_fini` teardown, and the observer ctx points at `rep`.
        let world = World::new();
        register_engine_layout_properties(&world);
        let (velocity, grounded) = {
            let reg = PropertyRegistry::global().lock().unwrap();
            (
                reg.resolve_path("CharacterController.velocity")
                    .expect("velocity property registered"),
                reg.resolve_path("CharacterController.grounded")
                    .expect("grounded property registered"),
            )
        };

        let cc_id = world.component_init::<CharacterController>();
        let ne_id = world.component_init::<NetworkEntity>();
        let pawn = world.spawn();
        let mut ne = NetworkEntity::from_paths(&[velocity, grounded], &[]);
        ne.set_prefab("test_ent");
        world.set(pawn, ne_id, ne);
        world.set(pawn, cc_id, CharacterController::default());

        // Spawn: stream.in carries the initial move state.
        let packets = rep.snapshot(&world);
        assert_eq!(packets.len(), 1, "pawn binds with one stream.in");
        let stream_in =
            StreamInRpc::decode(&packets[0][1..], &Default::default()).expect("decode stream.in");
        assert_eq!(stream_in.hot.len(), 2, "velocity + grounded in baseline");

        // No writes since spawn: no packets.
        assert!(rep.tick(&world).is_empty(), "no changes → no packets");

        // Server move tick: velocity + grounded change → one two-field delta.
        let mut cc = CharacterController::default();
        cc.velocity = [6.0, -1.0, 0.5];
        cc.grounded = 1;
        world.set(pawn, cc_id, cc);
        let packets = rep.tick(&world);
        assert_eq!(packets.len(), 1, "one update batch packet");
        let batch = StreamUpdateBatchRpc::decode(&packets[0][1..], &Default::default())
            .expect("decode batch");
        assert_eq!(batch.updates.len(), 1, "only the pawn");
        let fields = &batch.updates[0].fields;
        assert_eq!(fields.len(), 2, "velocity + grounded changed together");
        assert_eq!(fields[0].0, velocity);
        match &fields[0].1 {
            FieldValue::Vec3(v) => assert_eq!(v, &[6.0, -1.0, 0.5]),
            other => panic!("expected Vec3 velocity, got {other:?}"),
        }
        assert_eq!(fields[1].0, grounded);
        match &fields[1].1 {
            FieldValue::U32(g) => assert_eq!(*g, 1),
            other => panic!("expected U32 grounded, got {other:?}"),
        }

        // Rewriting the same state emits nothing (grounded equality, vel epsilon).
        world.set(pawn, cc_id, cc);
        assert!(
            rep.tick(&world).is_empty(),
            "unchanged move state → no delta"
        );
    }

    /// An entity whose hot list names CharacterController fields but which
    /// has no such component skips the fields silently — spawn baseline stays
    /// empty and no delta ever fires.
    #[test]
    fn character_controller_fields_skip_without_component() {
        let mut rep = ServerPrefabReplication::new();
        rep.prefab_ids
            .register(PrefabNetId(1), "test_ent")
            .expect("register test prefab");
        // `rep` must outlive `world`: flecs fires OnRemove observers during
        // `ecs_fini` teardown, and the observer ctx points at `rep`.
        let world = World::new();
        register_engine_layout_properties(&world);
        let (velocity, grounded) = {
            let reg = PropertyRegistry::global().lock().unwrap();
            (
                reg.resolve_path("CharacterController.velocity")
                    .expect("velocity property registered"),
                reg.resolve_path("CharacterController.grounded")
                    .expect("grounded property registered"),
            )
        };

        let ne_id = world.component_init::<NetworkEntity>();
        let ghost = world.spawn();
        let mut ne = NetworkEntity::from_paths(&[velocity, grounded], &[]);
        ne.set_prefab("test_ent");
        world.set(ghost, ne_id, ne);

        // Bind: the hot snapshot skips the missing component.
        let packets = rep.snapshot(&world);
        assert_eq!(packets.len(), 1, "ghost binds with one stream.in");
        let stream_in =
            StreamInRpc::decode(&packets[0][1..], &Default::default()).expect("decode stream.in");
        assert!(
            stream_in.hot.is_empty(),
            "missing component → no hot values"
        );
        assert!(
            rep.tick(&world).is_empty(),
            "nothing to send without the component"
        );
    }

    /// Issue 1: 400 changed entities must all arrive exactly once — the
    /// per-recipient split chunks the batch at the wire's 255-update limit
    /// instead of silently dropping the tail.
    #[test]
    fn batch_over_255_splits_and_delivers_each_once() {
        let mut rep = ServerPrefabReplication::new();
        rep.prefab_ids
            .register(PrefabNetId(1), "test_ent")
            .expect("register test prefab");
        let world = World::new();
        register_engine_layout_properties(&world);
        let pos = PropertyRegistry::global()
            .lock()
            .unwrap()
            .resolve_path("TransformComponent.position")
            .expect("position property registered");
        let t_id = world.component_init::<TransformComponent>();
        let ne_id = world.component_init::<NetworkEntity>();
        let mut ents = Vec::new();
        for i in 0..400u32 {
            let e = world.spawn();
            ents.push(e);
            world.set(
                e,
                t_id,
                TransformComponent {
                    position: Vec3::new(i as f32, 0.0, 0.0),
                    ..Default::default()
                },
            );
            let mut ne = NetworkEntity::from_paths(&[pos], &[]);
            ne.set_prefab("test_ent");
            world.set(e, ne_id, ne);
        }

        let packets = rep.snapshot(&world);
        assert_eq!(packets.len(), 400, "join snapshot streams every entity");

        // Move every entity: 400 changed entities in one delta pass.
        for (i, &e) in ents.iter().enumerate() {
            world.set(
                e,
                t_id,
                TransformComponent {
                    position: Vec3::new(i as f32 + 1000.0, 1.0, 0.0),
                    ..Default::default()
                },
            );
        }
        let packets = rep.tick(&world);
        assert_eq!(packets.len(), 2, "400 updates split into 255 + 145 packets");
        let mut seen: HashMap<u16, FieldValue> = HashMap::new();
        for pkt in &packets {
            assert_eq!(pkt[0], SVC::StreamUpdate as u8);
            let batch =
                StreamUpdateBatchRpc::decode(&pkt[1..], &Default::default()).expect("decode batch");
            assert!(batch.updates.len() <= 255);
            for u in batch.updates {
                // "exactly once without another change": each net id once,
                // only the moved position field, new value.
                assert!(seen.insert(u.net_id, u.fields[0].1.clone()).is_none());
                assert_eq!(u.fields.len(), 1);
            }
        }
        assert_eq!(seen.len(), 400, "every changed entity delivered once");
        let mut expected: Vec<[f32; 3]> =
            (0..400u32).map(|i| [i as f32 + 1000.0, 1.0, 0.0]).collect();
        expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut got: Vec<[f32; 3]> = seen
            .values()
            .map(|v| match v {
                FieldValue::Vec3(p) => *p,
                other => panic!("expected Vec3 delta, got {other:?}"),
            })
            .collect();
        got.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(got, expected, "all 400 new positions delivered");
        // Baseline advanced: nothing more to send.
        assert!(rep.tick(&world).is_empty());
    }

    /// Issue 2: a stream-in for a newly-relevant slot must not replace the
    /// shared delta baseline or clear the dirty tag — the recipient already
    /// holding the entity still gets the delta to the new value.
    #[test]
    fn stream_in_for_new_slot_preserves_pending_delta() {
        let mut rep = ServerPrefabReplication::new();
        rep.prefab_ids
            .register(PrefabNetId(1), "test_ent")
            .expect("register test prefab");
        let world = World::new();
        register_engine_layout_properties(&world);
        let pos = PropertyRegistry::global()
            .lock()
            .unwrap()
            .resolve_path("TransformComponent.position")
            .expect("position property registered");
        let t_id = world.component_init::<TransformComponent>();
        let ne_id = world.component_init::<NetworkEntity>();
        let e = world.spawn();
        world.set(
            e,
            t_id,
            TransformComponent {
                position: Vec3::new(10.0, 0.0, 0.0),
                ..Default::default()
            },
        );
        let mut ne = NetworkEntity::from_paths(&[pos], &[]);
        ne.set_prefab("test_ent");
        world.set(e, ne_id, ne);

        let slot_a = AoiSlot {
            slot: 1,
            anchor: Some([10.0, 0.0, 0.0]),
        };
        let slot_b_far = AoiSlot {
            slot: 2,
            anchor: Some([10_000.0, 0.0, 0.0]),
        };
        let per_slot = |out: &ReplicationOutput, slot: u32| {
            out.per_slot
                .iter()
                .find(|(s, _)| *s == slot)
                .map(|(_, p)| p)
                .unwrap_or(&Vec::new())
                .clone()
        };
        let out = rep.tick_aoi(&world, &[slot_a, slot_b_far], 64.0);
        let a_pkts = per_slot(&out, 1);
        assert_eq!(a_pkts.len(), 1, "A streams the entity in");
        let stream_in =
            StreamInRpc::decode(&a_pkts[0][1..], &Default::default()).expect("decode stream.in");
        let net_id = stream_in.net_id;
        match &stream_in.hot[0].1 {
            FieldValue::Vec3(v) => assert_eq!(v, &[10.0, 0.0, 0.0]),
            other => panic!("expected Vec3 hot state, got {other:?}"),
        }

        // The entity moves to X=20 in the same tick B enters range.
        world.set(
            e,
            t_id,
            TransformComponent {
                position: Vec3::new(20.0, 0.0, 0.0),
                ..Default::default()
            },
        );
        let slot_b_near = AoiSlot {
            slot: 2,
            anchor: Some([20.0, 0.0, 0.0]),
        };
        let out = rep.tick_aoi(&world, &[slot_a, slot_b_near], 64.0);
        let b_pkts = per_slot(&out, 2);
        // B's stream.in carries current state; B (now holding the entity)
        // may additionally receive the same-tick delta idempotently.
        let b_in = b_pkts
            .iter()
            .map(|p| StreamInRpc::decode(&p[1..], &Default::default()))
            .find(|d| d.is_some())
            .expect("B streams in with current state")
            .expect("decode B stream.in");
        assert_eq!(b_in.net_id, net_id);
        assert_eq!(
            b_in.generation,
            stream_in.generation.wrapping_add(1),
            "re-stream bumps generation"
        );
        match &b_in.hot[0].1 {
            FieldValue::Vec3(v) => assert_eq!(v, &[20.0, 0.0, 0.0], "B sees X=20"),
            other => panic!("expected Vec3 hot state, got {other:?}"),
        }
        let a_pkts = per_slot(&out, 1);
        assert_eq!(
            a_pkts.len(),
            1,
            "A — already holding the entity — gets the delta"
        );
        let batch = StreamUpdateBatchRpc::decode(&a_pkts[0][1..], &Default::default())
            .expect("decode A delta");
        assert_eq!(batch.updates.len(), 1);
        assert_eq!(batch.updates[0].net_id, net_id);
        match &batch.updates[0].fields[0].1 {
            FieldValue::Vec3(v) => assert_eq!(v, &[20.0, 0.0, 0.0], "A also reaches X=20"),
            other => panic!("expected Vec3 delta, got {other:?}"),
        }

        // The entity stops moving: both clients are current, nothing resent.
        let out = rep.tick_aoi(&world, &[slot_a, slot_b_near], 64.0);
        assert!(
            out.broadcast.is_empty() && out.per_slot.is_empty(),
            "no resend after the delta landed"
        );
    }

    /// Issue 3: the allocator skips live ids across wrap (ID 1 occupied),
    /// refuses a foreign explicit id instead of overwriting its binding, and
    /// reports exhaustion without clobbering live state.
    #[test]
    fn net_id_wrap_conflict_and_exhaustion() {
        let mut rep = ServerPrefabReplication::new();
        rep.prefab_ids
            .register(PrefabNetId(1), "test_ent")
            .expect("register test prefab");
        let world = World::new();
        register_engine_layout_properties(&world);
        let pos = PropertyRegistry::global()
            .lock()
            .unwrap()
            .resolve_path("TransformComponent.position")
            .expect("position property registered");
        let t_id = world.component_init::<TransformComponent>();
        let ne_id = world.component_init::<NetworkEntity>();
        let spawn_ne = |world: &World, net_id: u16| {
            let e = world.spawn();
            world.set(
                e,
                t_id,
                TransformComponent {
                    position: Vec3::ZERO,
                    ..Default::default()
                },
            );
            let mut ne = NetworkEntity::from_paths(&[pos], &[]);
            ne.set_prefab("test_ent");
            ne.net_id = net_id;
            world.set(e, ne_id, ne);
            e
        };

        // Wrap: counter at u16::MAX with ID 1 occupied — next alloc skips it.
        rep.next_net_id = u16::MAX;
        rep.bindings.insert(1, PrefabNetId(9));
        let e_wrap = spawn_ne(&world, 0);
        let e_next = spawn_ne(&world, 0);
        let packets = rep.snapshot(&world);
        assert_eq!(packets.len(), 2, "both entities stream in");
        assert_eq!(rep.bindings.get(&u16::MAX), Some(&PrefabNetId(1)));
        assert_eq!(rep.bindings.get(&2), Some(&PrefabNetId(1)));
        assert_eq!(
            rep.bindings.get(&1),
            Some(&PrefabNetId(9)),
            "occupied ID 1 not overwritten on wrap"
        );
        assert_eq!(rep.next_net_id, 3);
        let wrap_net = rep.net_id_of(&world, e_wrap).unwrap();
        let next_net = rep.net_id_of(&world, e_next).unwrap();
        assert_eq!(wrap_net, u16::MAX);
        assert_eq!(next_net, 2);

        // Explicit ownership conflict: a foreign entity claiming ID 1 is
        // skipped, the live binding survives untouched.
        let e_conflict = spawn_ne(&world, 1);
        let packets = rep.tick(&world);
        assert!(packets.is_empty(), "conflicting claimant gets no stream.in");
        assert_eq!(
            rep.bindings.get(&1),
            Some(&PrefabNetId(9)),
            "foreign binding not overwritten"
        );
        assert!(rep.entity_net.get(&e_conflict).is_none());
        assert_eq!(
            rep.net_id_of(&world, e_conflict),
            Some(1),
            "component untouched"
        );

        // Exhaustion: every id live → no id, no overwrite, entity unstreamed.
        for id in 3..=u16::MAX {
            if id != u16::MAX {
                rep.bindings.entry(id).or_insert(PrefabNetId(9));
            }
        }
        let e_exhaust = spawn_ne(&world, 0);
        let packets = rep.tick(&world);
        assert!(packets.is_empty(), "exhausted allocator streams nothing");
        assert_eq!(rep.net_id_of(&world, e_exhaust), None);
        assert_eq!(
            rep.bindings.get(&u16::MAX),
            Some(&PrefabNetId(1)),
            "live binding intact at exhaustion"
        );
        assert_eq!(wrap_net, rep.net_id_of(&world, e_wrap).unwrap());
    }
}
/// PVS integration: join filtering, AOI AND PVS, stationary flips on zone /
/// mask changes, pawn exemption, hot-delta and destroy delivery sets.
#[cfg(test)]
mod pvs_tests {
    use super::*;
    use deerpunk_engine_common::components::TransformComponent;
    use deerpunk_engine_common::network::protocol::SVC;
    use deerpunk_engine_common::network::StreamInRpc;
    use deerpunk_engine_common::property::{register_engine_layout_properties, PropertyRegistry};
    use glam::Vec3;

    /// Spawn a bound entity at `x` in `zones`. `world` is declared before
    /// `rep` so it drops first (the OnRemove observer ctx points at `rep`).
    struct Fixture {
        world: World,
        rep: ServerPrefabReplication,
        pos: PropertyId,
        t_id: ComponentId,
        ne_id: ComponentId,
    }

    impl Fixture {
        fn new(zones: u32) -> Self {
            let mut rep = ServerPrefabReplication::new();
            rep.prefab_ids
                .register(PrefabNetId(1), "test_ent")
                .expect("register test prefab");
            rep.visibility
                .configure(zones)
                .expect("configure visibility");
            let world = World::new();
            register_engine_layout_properties(&world);
            let pos = PropertyRegistry::global()
                .lock()
                .unwrap()
                .resolve_path("TransformComponent.position")
                .expect("position property registered");
            let t_id = world.component_init::<TransformComponent>();
            let ne_id = world.component_init::<NetworkEntity>();
            Self {
                world,
                rep,
                pos,
                t_id,
                ne_id,
            }
        }

        fn spawn(&mut self, x: f32, zones: &[u32]) -> EntityId {
            let e = self.world.spawn();
            self.world.set(
                e,
                self.t_id,
                TransformComponent {
                    position: Vec3::new(x, 0.0, 0.0),
                    ..Default::default()
                },
            );
            let mut ne = NetworkEntity::from_paths(&[self.pos], &[]);
            ne.set_prefab("test_ent");
            self.world.set(e, self.ne_id, ne);
            if !zones.is_empty() {
                self.rep
                    .visibility
                    .set_zones(e, zones)
                    .expect("set entity zones");
            }
            e
        }

        /// Two fixed anchors; `radius <= 0` disables AOI (PVS-only filtering).
        fn tick(&mut self, radius: f32) -> ReplicationOutput {
            let slots = [
                AoiSlot {
                    slot: 1,
                    anchor: Some([0.0, 0.0, 0.0]),
                },
                AoiSlot {
                    slot: 2,
                    anchor: Some([500.0, 0.0, 0.0]),
                },
            ];
            self.rep.tick_aoi(&self.world, &slots, radius)
        }

        fn count_kind(out: &ReplicationOutput, slot: u32, kind: u8) -> usize {
            out.per_slot
                .iter()
                .find(|(s, _)| *s == slot)
                .map(|(_, pkts)| pkts.iter().filter(|p| p[0] == kind).count())
                .unwrap_or(0)
        }
    }

    /// Join snapshot per slot: PVS-hidden entities are not delivered and
    /// never leak hot deltas later; visible ones stream in and delta.
    #[test]
    fn pvs_filters_join_and_hot_delta() {
        let mut fx = Fixture::new(2);
        let hidden = fx.spawn(0.0, &[0]);
        let shown = fx.spawn(1.0, &[1]);
        fx.rep
            .visibility
            .set_player_pvs(1, &[0b00])
            .expect("slot 1 sees no zones");
        fx.rep
            .visibility
            .set_player_pvs(2, &[0b11])
            .expect("slot 2 sees both zones");

        let pkts1 = fx.rep.snapshot_for_slot(&fx.world, 1);
        assert!(pkts1.is_empty(), "fully-hidden slot gets no join stream");
        let pkts2 = fx.rep.snapshot_for_slot(&fx.world, 2);
        let delivered: HashSet<u16> = pkts2
            .iter()
            .filter_map(|p| StreamInRpc::decode(&p[1..], &Default::default()))
            .map(|d| d.net_id)
            .collect();
        assert!(delivered.contains(&fx.rep.net_id_of(&fx.world, shown).unwrap()));
        assert!(
            delivered.contains(&fx.rep.net_id_of(&fx.world, hidden).unwrap()),
            "slot 2 sees both zones"
        );

        // Hot write on the hidden entity: no leakage to slot 1 (it never
        // held it); slot 2 (holding it) gets the delta.
        fx.world.set(
            hidden,
            fx.t_id,
            TransformComponent {
                position: Vec3::new(5.0, 0.0, 0.0),
                ..Default::default()
            },
        );
        let out = fx.tick(0.0);
        assert_eq!(
            Fixture::count_kind(&out, 1, SVC::StreamUpdate as u8),
            0,
            "no hot delta to a slot that never received the entity"
        );
        assert_eq!(
            Fixture::count_kind(&out, 2, SVC::StreamUpdate as u8),
            1,
            "holding slot gets the delta"
        );
    }

    /// Entity zone change flips stationary entities per slot, in both
    /// directions, without any entity write.
    #[test]
    fn entity_zone_change_flips_stationary_delivery() {
        let mut fx = Fixture::new(2);
        let e = fx.spawn(10.0, &[0]);
        fx.rep
            .visibility
            .set_player_pvs(1, &[0b01])
            .expect("slot 1 sees zone 0");
        fx.rep
            .visibility
            .set_player_pvs(2, &[0b01])
            .expect("slot 2 sees zone 0");

        let out = fx.tick(0.0);
        assert_eq!(
            Fixture::count_kind(&out, 1, SVC::StreamIn as u8),
            1,
            "both slots stream the zoned entity in"
        );
        assert_eq!(Fixture::count_kind(&out, 2, SVC::StreamIn as u8), 1);

        // Idle: stationary world is free.
        let out = fx.tick(0.0);
        assert!(out.broadcast.is_empty() && out.per_slot.is_empty());

        // Move the entity to zone 1 (invisible to both): stream.out both.
        fx.rep.visibility.set_zones(e, &[1]).expect("rezone entity");
        let out = fx.tick(0.0);
        assert_eq!(
            Fixture::count_kind(&out, 1, SVC::StreamOut as u8),
            1,
            "zone-out emits stream.out to slot 1"
        );
        assert_eq!(Fixture::count_kind(&out, 2, SVC::StreamOut as u8), 1);

        // Back to zone 0: re-stream in (reentry).
        fx.rep
            .visibility
            .set_zones(e, &[0])
            .expect("rezone entity back");
        let out = fx.tick(0.0);
        assert_eq!(Fixture::count_kind(&out, 1, SVC::StreamIn as u8), 1);
        assert_eq!(Fixture::count_kind(&out, 2, SVC::StreamIn as u8), 1);
    }

    /// Player mask edits revisit stationary entities only for the edited
    /// slot; unrelated slots' delivery sets are untouched.
    #[test]
    fn player_mask_change_revisits_only_that_slot() {
        let mut fx = Fixture::new(1);
        fx.spawn(10.0, &[0]);
        fx.rep
            .visibility
            .set_player_pvs(1, &[0b1])
            .expect("slot 1 sees zone 0");
        fx.rep
            .visibility
            .set_player_pvs(2, &[0b0])
            .expect("slot 2 hides zone 0");

        let in1 = fx.rep.snapshot_for_slot(&fx.world, 1).len();
        let in2 = fx.rep.snapshot_for_slot(&fx.world, 2).len();
        assert_eq!(in1, 1, "slot 1 join delivers the entity");
        assert_eq!(in2, 0, "slot 2 join filters it out");

        // Slot 2 opens its mask: stationary entity streams in for it only.
        fx.rep
            .visibility
            .set_player_pvs(2, &[0b1])
            .expect("slot 2 opens zone 0");
        let out = fx.tick(0.0);
        assert_eq!(
            Fixture::count_kind(&out, 2, SVC::StreamIn as u8),
            1,
            "stationary entity streams in on mask open"
        );
        assert!(
            out.per_slot.iter().all(|(s, _)| *s == 2),
            "slot 1 untouched"
        );

        // Slot 2 closes it again: stream.out only to slot 2.
        fx.rep
            .visibility
            .set_player_pvs(2, &[0b0])
            .expect("slot 2 re-hides zone 0");
        let out = fx.tick(0.0);
        assert_eq!(Fixture::count_kind(&out, 2, SVC::StreamOut as u8), 1);
        assert!(out.per_slot.iter().all(|(s, _)| *s == 2));
    }

    /// Delivery is AOI AND PVS: in radius but hidden → nothing; visible but
    /// out of radius → nothing.
    #[test]
    fn delivery_requires_aoi_and_pvs() {
        let mut fx = Fixture::new(1);
        // In slot 1's radius, hidden by PVS.
        let hidden_near = fx.spawn(1.0, &[0]);
        // Out of both slots' radii, PVS-visible to slot 1.
        let shown_far = fx.spawn(200.0, &[]);
        fx.rep
            .visibility
            .set_player_pvs(1, &[0b0])
            .expect("slot 1 hides zone 0");
        fx.rep
            .visibility
            .set_player_pvs(2, &[0b1])
            .expect("slot 2 sees zone 0");

        let out = fx.tick(64.0);
        let hidden_net = fx.rep.net_id_of(&fx.world, hidden_near).unwrap();
        let shown_net = fx.rep.net_id_of(&fx.world, shown_far).unwrap();
        for slot in 1..=2 {
            let got: HashSet<u16> = out
                .per_slot
                .iter()
                .filter(|(s, _)| *s == slot)
                .flat_map(|(_, p)| p.iter())
                .filter_map(|p| StreamInRpc::decode(&p[1..], &Default::default()))
                .map(|d| d.net_id)
                .collect();
            assert!(!got.contains(&hidden_net), "PVS hides the near entity");
            assert!(!got.contains(&shown_net), "AOI hides the far entity");
        }
    }

    /// The slot's own pawn is always replicated regardless of its zones.
    #[test]
    fn own_pawn_bypasses_pvs() {
        let mut fx = Fixture::new(1);
        let pawn = fx.spawn(0.0, &[0]);
        fx.rep
            .visibility
            .set_player_pvs(1, &[0b0])
            .expect("slot 1 hides zone 0");
        fx.rep.visibility.set_pawn(1, Some(pawn));

        let pkts = fx.rep.snapshot_for_slot(&fx.world, 1);
        let delivered: HashSet<u16> = pkts
            .iter()
            .filter_map(|p| StreamInRpc::decode(&p[1..], &Default::default()))
            .map(|d| d.net_id)
            .collect();
        assert!(
            delivered.contains(&fx.rep.net_id_of(&fx.world, pawn).unwrap()),
            "own pawn streams despite a hiding mask"
        );
    }

    /// Destroy stream-outs reach exactly the slots holding the entity; a
    /// slot whose PVS hid it sees nothing (no broadcast leak).
    #[test]
    fn destroy_reaches_only_holders() {
        let mut fx = Fixture::new(1);
        let e = fx.spawn(10.0, &[0]);
        fx.rep
            .visibility
            .set_player_pvs(1, &[0b1])
            .expect("slot 1 sees zone 0");
        fx.rep
            .visibility
            .set_player_pvs(2, &[0b0])
            .expect("slot 2 hides zone 0");
        fx.rep.snapshot_for_slot(&fx.world, 1);
        fx.rep.snapshot_for_slot(&fx.world, 2);
        assert!(fx.rep.net_id_of(&fx.world, e).is_some());
        fx.world.destroy(e);
        let out = fx.tick(0.0);
        assert!(out.broadcast.is_empty(), "no broadcast destroy");
        assert_eq!(
            Fixture::count_kind(&out, 1, SVC::StreamOut as u8),
            1,
            "holder gets the stream.out"
        );
        assert!(
            out.per_slot.iter().all(|(s, _)| *s == 1),
            "non-holder slot gets nothing"
        );
        assert!(fx.rep.net_id_of(&fx.world, e).is_none());
    }

    /// All-zero player mask hides zoned objects but not unzoned ones; the
    /// unconfigured Visibility restricts nothing (legacy behavior).
    #[test]
    fn zero_mask_hides_zoned_only() {
        let mut fx = Fixture::new(1);
        let zoned = fx.spawn(0.0, &[0]);
        let unzoned = fx.spawn(1.0, &[]);
        fx.rep
            .visibility
            .set_player_pvs(1, &[0b0])
            .expect("slot 1 empty mask");

        let vis = &fx.rep.visibility;
        assert!(!vis.visible(1, zoned), "all-zero mask hides zoned objects");
        assert!(vis.visible(1, unzoned), "unzoned entities bypass PVS");

        let unconfigured = ServerPrefabReplication::new();
        assert!(unconfigured.visibility.visible(1, zoned));
    }
}

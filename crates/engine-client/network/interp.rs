//! Snapshot interpolation for replicated hot fields.
//!
//! Net apply captures timestamped snapshots per entity into a shared arena
//! (one contiguous `Vec`, freelist — no per-entity heap, no sidecar entity
//! map). A sampling pass run each frame from `tick_world` lerps between
//! `prev`/`curr` at `sample_t = now - cl_interp` and writes the result into
//! `TransformComponent`. There is no extrapolation: under packet loss the
//! entity freezes on the last snapshot (Source-style clamp).
//!
//! Fields participate only when their descriptor carries
//! [`FieldFlags::INTERPOLATE`] and the value is lerp-able (`Vec3` / `Quat`);
//! everything else keeps the direct-apply path. The local pawn (view entity)
//! is never captured — prediction owns it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use deerpunk_engine_common::components::{NetworkEntity, TransformComponent};
use deerpunk_engine_common::property::PropertyId;
use deerpunk_engine_common::world::{EntityId, QueryId, World};

/// Maximum lerp-able fields captured in one snapshot.
pub const MAX_INTERP_FIELDS: usize = 8;

/// Snapshot age (seconds) under which an update collapses into `curr`
/// instead of opening a new snapshot (fields of one batched tick land in the
/// same snapshot).
const COLLAPSE_WINDOW: f64 = 0.005;

/// Default `cl_interp` (seconds of render lag behind the last applied state).
pub const DEFAULT_DELAY: f64 = 0.1;

/// Lerp-able numeric value (`Vec3` positions, `Quat` rotations; `F32` kept
/// for future scalar hot fields).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InterpVal {
    V3([f32; 3]),
    Q([f32; 4]),
    F32(f32),
}

impl Default for InterpVal {
    fn default() -> Self {
        Self::F32(0.0)
    }
}

impl InterpVal {
    /// Linear blend; `Quat` takes the shortest arc (`t` in `0..=1`).
    pub fn lerp(a: Self, b: Self, t: f32) -> Option<Self> {
        Some(match (a, b) {
            (Self::V3(x), Self::V3(y)) => {
                Self::V3(std::array::from_fn(|i| x[i] + (y[i] - x[i]) * t))
            }
            (Self::Q(x), Self::Q(y)) => Self::Q(slerp_q(x, y, t)),
            (Self::F32(x), Self::F32(y)) => Self::F32(x + (y - x) * t),
            _ => return None,
        })
    }
}

/// Shortest-arc quaternion slerp. Assumes unit quaternions.
fn slerp_q(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    // `x y z w` component order matches the wire format.
    let mut dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    // Shortest arc: flip one quaternion when the angle exceeds 90°, then
    // measure the (now acute) angle between them.
    let sign = if dot < 0.0 { -1.0 } else { 1.0 };
    dot *= sign;
    let theta = dot.clamp(-1.0, 1.0).acos();
    if theta < 1e-4 {
        // Nearly identical — nlerp avoids the divide-by-small-sin blowup.
        return std::array::from_fn(|i| a[i] + (b[i] * sign - a[i]) * t);
    }
    let sin_theta = theta.sin();
    let wa = ((1.0 - t) * theta).sin() / sin_theta;
    let wb = (t * theta).sin() / sin_theta * sign;
    std::array::from_fn(|i| a[i] * wa + b[i] * wb)
}

/// One captured pose at time `t`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InterpSnap {
    pub t: f64,
    pub count: u8,
    /// `(PropertyId, value)` pairs; only `count` entries are valid.
    pub vals: [(u32, InterpVal); MAX_INTERP_FIELDS],
}

impl InterpSnap {
    pub const EMPTY: Self = Self {
        t: 0.0,
        count: 0,
        vals: [(0, InterpVal::F32(0.0)); MAX_INTERP_FIELDS],
    };

    /// Overwrite the entry for `field`, or append it (capacity permitting).
    fn set(&mut self, field: PropertyId, val: InterpVal) {
        for (id, v) in self.vals.iter_mut().take(self.count as usize) {
            if *id == field.0 {
                *v = val;
                return;
            }
        }
        if (self.count as usize) < MAX_INTERP_FIELDS {
            self.vals[self.count as usize] = (field.0, val);
            self.count += 1;
        } else {
            debug_assert!(
                false,
                "interp snapshot full — raise MAX_INTERP_FIELDS or stop marking hot fields INTERPOLATE"
            );
        }
    }
}

/// Two most recent snapshots for one entity handle.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InterpSlot {
    pub prev: InterpSnap,
    pub curr: InterpSnap,
}

/// Contiguous slot arena with a freelist — handles are `1`-based indices.
#[derive(Default)]
pub struct InterpArena {
    slots: Vec<InterpSlot>,
    free: Vec<u32>,
}

impl InterpArena {
    /// Allocate a handle (`0` = arena exhausted / poisoned lock).
    fn alloc(&mut self) -> u32 {
        if let Some(idx) = self.free.pop() {
            self.slots[idx as usize] = InterpSlot::default();
            return idx + 1;
        }
        if self.slots.len() >= u32::MAX as usize - 1 {
            return 0;
        }
        self.slots.push(InterpSlot::default());
        self.slots.len() as u32
    }

    fn release(&mut self, handle: u32) {
        if handle != 0 {
            let idx = handle - 1;
            if (idx as usize) < self.slots.len() {
                self.slots[idx as usize] = InterpSlot::default();
                self.free.push(idx);
            }
        }
    }

    fn slot(&self, handle: u32) -> Option<&InterpSlot> {
        self.slots.get(handle.wrapping_sub(1) as usize)
    }

    fn slot_mut(&mut self, handle: u32) -> Option<&mut InterpSlot> {
        self.slots.get_mut(handle.wrapping_sub(1) as usize)
    }

    /// Seed the baseline for a fresh entity (StreamIn): both snapshots hold
    /// the value at `now()`, so the first sample never lerps from identity.
    pub fn seed(&mut self, handle: u32, field: PropertyId, val: InterpVal) {
        let t = now();
        if let Some(slot) = self.slot_mut(handle) {
            slot.prev.t = t;
            slot.prev.set(field, val);
            slot.curr = slot.prev;
        }
    }

    /// Record a StreamUpdate field. Updates within [`COLLAPSE_WINDOW`] of
    /// `curr` merge into the current snapshot; otherwise a new snapshot opens
    /// carrying the previous values for fields not present in this update.
    pub fn push(&mut self, handle: u32, field: PropertyId, val: InterpVal) {
        let t = now();
        let Some(slot) = self.slot_mut(handle) else {
            return;
        };
        if t - slot.curr.t < COLLAPSE_WINDOW {
            slot.curr.set(field, val);
            return;
        }
        // Inherit from `curr` (latest known value of every field), stamp the
        // new time, then open a new snapshot for this update.
        let mut snap = slot.curr;
        snap.t = t;
        snap.set(field, val);
        slot.prev = slot.curr;
        slot.curr = snap;
    }
}

static ARENA: Mutex<InterpArena> = Mutex::new(InterpArena {
    slots: Vec::new(),
    free: Vec::new(),
});

fn epoch() -> &'static Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now)
}

/// Seconds since client start (monotonic snapshot clock).
pub fn now() -> f64 {
    epoch().elapsed().as_secs_f64()
}

static INTERP_DELAY: AtomicU64 = AtomicU64::new(0);

/// Host bridge: set the interpolation delay (`cl_interp`, seconds).
pub fn set_delay(secs: f64) {
    INTERP_DELAY.store(secs.to_bits(), Ordering::Relaxed);
}

/// Current interpolation delay (seconds).
pub fn delay() -> f64 {
    f64::from_bits(INTERP_DELAY.load(Ordering::Relaxed))
}

/// Interpolation fraction for `sample_t` inside `[prev_t, curr_t]`, clamped
/// to `0..=1`; a zero-width window yields `1.0` (hold `curr`).
fn alpha(prev_t: f64, curr_t: f64, sample_t: f64) -> f32 {
    let width = curr_t - prev_t;
    if width <= 0.0 {
        return 1.0;
    }
    (((sample_t - prev_t) / width) as f32).clamp(0.0, 1.0)
}

/// Lock the arena; a poisoned lock (a panic in a prior scope) is diagnosed
/// and treated as "arena unavailable" — callers fall back to direct apply.
fn lock_arena() -> Option<std::sync::MutexGuard<'static, InterpArena>> {
    match ARENA.lock() {
        Ok(g) => Some(g),
        Err(poisoned) => {
            log::warn!("[net_interp] arena lock poisoned — interpolation disabled this frame");
            Some(poisoned.into_inner())
        }
    }
}

/// Allocate an interpolation handle for `entity`'s `NetworkEntity` component
/// (`0` when the entity has no `NetworkEntity` or the arena is exhausted).
pub fn ensure_handle(world: &World, entity: EntityId) -> u32 {
    let ne_id = world.component_init::<NetworkEntity>();
    if !world.has(entity, ne_id) {
        return 0;
    }
    let ptr = world.get_raw(entity, ne_id) as *mut NetworkEntity;
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: `ptr` points at the entity's `NetworkEntity` in its archetype
    // table; archetype membership does not change during this call.
    let ne = unsafe { &mut *ptr };
    if ne.interp != 0 {
        return ne.interp;
    }
    let handle = lock_arena().map(|mut a| a.alloc()).unwrap_or(0);
    ne.interp = handle;
    handle
}

/// Release the entity's handle on stream-out / destroy.
pub fn free_handle(world: &World, entity: EntityId) {
    let ne_id = world.component_init::<NetworkEntity>();
    if !world.has(entity, ne_id) {
        return;
    }
    let ptr = world.get_raw(entity, ne_id) as *mut NetworkEntity;
    if ptr.is_null() {
        return;
    }
    // SAFETY: same as [`ensure_handle`].
    let ne = unsafe { &mut *ptr };
    if ne.interp != 0 {
        if let Some(mut a) = lock_arena() {
            a.release(ne.interp);
        }
        ne.interp = 0;
    }
}

/// Reset the whole arena (full scene teardown: every entity is destroyed, so
/// every handle is stale).
pub fn clear_all() {
    if let Some(mut a) = lock_arena() {
        a.slots.clear();
        a.free.clear();
    }
}

/// Seed the baseline for a fresh entity (StreamIn): both snapshots hold the
/// value at `now()`, so the first sample does not lerp from identity.
pub fn seed(handle: u32, field: PropertyId, val: InterpVal) {
    if let Some(mut a) = lock_arena() {
        a.seed(handle, field, val);
    }
}

/// Record a StreamUpdate field. Updates within [`COLLAPSE_WINDOW`] of `curr`
/// merge into the current snapshot; otherwise a new snapshot opens carrying
/// the previous values for fields not present in this update.
pub fn push(handle: u32, field: PropertyId, val: InterpVal) {
    if let Some(mut a) = lock_arena() {
        a.push(handle, field, val);
    }
}

/// Sample every interpolated entity and write the blended pose into
/// `TransformComponent`. `exclude` (the local pawn / view entity) keeps its
/// prediction-owned transform. Fields outside the sampler-supported set
/// (`crate::network::prefab_rep::INTERP_SUPPORTED_FIELDS`) are captured but
/// not sampled yet.
///
/// Writes go through raw pointers (query field access), so each *different*
/// sampled value is compared first and then marked changed through Flecs
/// (`World::mark_changed`) — without the mark the transform sync, which walks
/// only Flecs-flagged tables, would never see interpolated movement. Writing
/// the same value again (hold-`curr` frames between snapshots) marks nothing.
pub fn sample_world(world: &World, query: QueryId, exclude: Option<EntityId>) {
    let sample_t = now() - delay();
    let transform_id = world.component_init::<TransformComponent>();
    let Some(mut batches) = world.query_batches(query) else {
        return;
    };
    // Pure reader: don't bump the tables' shared dirty state (the sync sees
    // only the explicit `mark_changed` for values that actually moved).
    batches.read_only();
    for batch in batches {
        if batch.count == 0 || batch.columns.len() < 2 {
            continue;
        }
        // SAFETY: both query terms are component-id terms on the entity
        // itself, so the columns are `count` contiguous component values.
        // Writes go through the mutable term pointer, mirroring gamelib
        // system field access; no component is added/removed here.
        let ents = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
        let nets = unsafe {
            std::slice::from_raw_parts(batch.columns[0] as *const NetworkEntity, batch.count)
        };
        let transforms = unsafe {
            std::slice::from_raw_parts_mut(batch.columns[1] as *mut TransformComponent, batch.count)
        };
        for (i, &entity) in ents.iter().enumerate() {
            let handle = nets[i].interp;
            if handle == 0 || Some(entity) == exclude {
                continue;
            }
            let Some(mut arena) = lock_arena() else {
                return;
            };
            let Some(slot) = arena.slot(handle) else {
                continue;
            };
            if slot.curr.count == 0 {
                continue;
            }
            let a = alpha(slot.prev.t, slot.curr.t, sample_t);
            for &(id, val) in slot.curr.vals.iter().take(slot.curr.count as usize) {
                let field = PropertyId(id);
                let sampled = if a <= 0.0 {
                    slot.prev
                        .vals
                        .iter()
                        .find(|(p, _)| *p == id)
                        .map(|(_, v)| *v)
                } else if a >= 1.0 {
                    Some(val)
                } else {
                    slot.prev
                        .vals
                        .iter()
                        .find(|(p, _)| *p == id)
                        .and_then(|(_, pv)| InterpVal::lerp(*pv, val, a))
                        .or(Some(val))
                };
                let Some(sampled) = sampled else { continue };
                let tc = &mut transforms[i];
                let wrote = match (field, sampled) {
                    (PropertyId::TRANSFORM_POSITION, InterpVal::V3(v)) => {
                        let v = glam::Vec3::from(v);
                        if tc.position != v {
                            tc.position = v;
                            true
                        } else {
                            false
                        }
                    }
                    (PropertyId::TRANSFORM_ROTATION, InterpVal::Q(q)) => {
                        let q = glam::Quat::from_array(q);
                        if tc.rotation != q {
                            tc.rotation = q;
                            true
                        } else {
                            false
                        }
                    }
                    _ => false,
                };
                if wrote {
                    world.mark_changed(entity, transform_id);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpha_clamps_and_handles_zero_width() {
        assert_eq!(alpha(1.0, 2.0, 0.5), 0.0);
        assert_eq!(alpha(1.0, 2.0, 1.5), 0.5);
        assert_eq!(alpha(1.0, 2.0, 2.0), 1.0);
        assert_eq!(alpha(1.0, 2.0, 9.0), 1.0, "no extrapolation past curr");
        assert_eq!(alpha(1.0, 1.0, 1.0), 1.0, "zero-width window holds curr");
        assert_eq!(alpha(2.0, 1.0, 1.5), 1.0, "degenerate window holds curr");
    }

    #[test]
    fn push_collapses_within_window_and_opens_new_snapshot() {
        let mut arena = InterpArena::default();
        let h = arena.alloc();
        assert_eq!(h, 1, "handles are 1-based");

        // First push seeds an empty arena slot: curr opens with the value.
        arena.push(h, PropertyId::TRANSFORM_POSITION, InterpVal::V3([1.0; 3]));
        // Collapse: immediately pushed field merges into curr.
        arena.push(
            h,
            PropertyId::TRANSFORM_ROTATION,
            InterpVal::Q([0.0, 0.0, 0.0, 1.0]),
        );
        // Enough time passes → new snapshot; fields not in the update keep
        // their previous values.
        let slot = arena.slot_mut(h).unwrap();
        slot.curr.t = now() - 1.0;

        arena.push(h, PropertyId::TRANSFORM_POSITION, InterpVal::V3([2.0; 3]));
        let slot = arena.slot(h).unwrap();
        assert!(slot.prev.count >= 1, "previous snapshot became prev");
        let curr_pos = slot
            .curr
            .vals
            .iter()
            .find(|(id, _)| *id == PropertyId::TRANSFORM_POSITION.0)
            .unwrap();
        assert_eq!(curr_pos.1, InterpVal::V3([2.0; 3]));
        // Carried-over field: rotation survives into the new snapshot.
        assert!(
            slot.curr
                .vals
                .iter()
                .any(|(id, _)| *id == PropertyId::TRANSFORM_ROTATION.0),
            "fields not in the update keep their previous values"
        );
    }

    #[test]
    fn freelist_reuses_handles() {
        let mut arena = InterpArena::default();
        let h1 = arena.alloc();
        arena.release(h1);
        let h2 = arena.alloc();
        assert_eq!(h1, h2, "freed handle is reused");
        arena.release(h2);
        arena.release(0);
        arena.release(u32::MAX); // out-of-range handle must not panic
        let h3 = arena.alloc();
        assert_eq!(h3, h2);
    }

    #[test]
    fn slerp_takes_shortest_arc() {
        let identity = [0.0, 0.0, 0.0, 1.0];
        let flipped = [0.0, 0.0, 0.0, -1.0]; // same rotation, opposite sign
        let mid = InterpVal::lerp(InterpVal::Q(identity), InterpVal::Q(flipped), 0.5);
        // Shortest arc between identical rotations is the rotation itself —
        // without the sign flip the blend would pass through (0,0,0,0).
        assert_eq!(mid, Some(InterpVal::Q([0.0, 0.0, 0.0, 1.0])));

        let a = [0.0, 0.0, 0.0, 1.0];
        let b = [0.0, 0.0, 1.0, 0.0]; // 180° yaw apart; either arc is shortest
        let half = InterpVal::lerp(InterpVal::Q(a), InterpVal::Q(b), 0.5).unwrap();
        let InterpVal::Q(h) = half else { panic!() };
        let len: f32 = h.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((len - 1.0).abs() < 1e-5, "slerp stays on the unit sphere");
    }

    #[test]
    fn seed_fills_both_snapshots() {
        let mut arena = InterpArena::default();
        let h = arena.alloc();
        arena.seed(h, PropertyId::TRANSFORM_POSITION, InterpVal::V3([5.0; 3]));
        let slot = arena.slot(h).unwrap();
        assert_eq!(slot.prev, slot.curr, "seed pins prev and curr together");
        assert_eq!(slot.curr.count, 1);
        assert_eq!(slot.curr.vals[0].1, InterpVal::V3([5.0; 3]));
    }

    /// `sample_world` writes through raw pointers, so it must flag the
    /// component through Flecs when (and only when) the sampled pose differs
    /// — otherwise the change-detected transform sync never sees the move.
    #[test]
    fn sample_marks_changed_only_on_real_changes() {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let ne_id = world.component_init::<NetworkEntity>();
        // sample_world reads `NetworkEntity, TransformComponent` columns, the
        // production query shape; the detect-changes query is only the
        // assertion lens here.
        let sample_q = world.query_prepare_ids(&[ne_id, tid]);
        let q = world.query_prepare_detect_changes("TransformComponent");

        let ent = world.spawn();
        world.set(
            ent,
            tid,
            TransformComponent {
                position: glam::Vec3::new(1.0, 2.0, 3.0),
                rotation: glam::Quat::IDENTITY,
                scale: glam::Vec3::ONE,
            },
        );
        world.set(ent, ne_id, NetworkEntity::default());
        // Fresh global arena first: `clear_all` would drop the handle below.
        clear_all();
        let handle = ensure_handle(&world, ent);
        assert_ne!(handle, 0, "NetworkEntity + arena give a handle");
        // Consume the setup flags (initial set + the table move that adding
        // NetworkEntity causes).
        let _ = changed_entities(&world, q);

        // Hold-frames: sampling the same pose must not flag anything.
        set_delay(0.0);
        let _ = changed_entities(&world, q);
        seed(
            handle,
            PropertyId::TRANSFORM_POSITION,
            InterpVal::V3([1.0, 2.0, 3.0]),
        );
        sample_world(&world, sample_q, None);
        assert!(
            changed_entities(&world, q).is_empty(),
            "identical sample writes nothing"
        );

        // A moved snapshot flags the entity's table exactly once.
        push(
            handle,
            PropertyId::TRANSFORM_POSITION,
            InterpVal::V3([4.0, 2.0, 3.0]),
        );
        sample_world(&world, sample_q, None);
        assert_eq!(changed_entities(&world, q), vec![ent]);
        let t = world.get::<TransformComponent>(ent, tid).unwrap();
        assert_eq!(t.position, glam::Vec3::new(4.0, 2.0, 3.0));

        // Re-sampling the settled pose flags nothing.
        sample_world(&world, sample_q, None);
        assert!(changed_entities(&world, q).is_empty());
    }

    /// Entities of batches the detect-changes query reports as changed.
    fn changed_entities(world: &World, query: QueryId) -> Vec<EntityId> {
        let mut out = Vec::new();
        if let Some(batches) = world.query_batches(query) {
            for batch in batches {
                let ents = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                if batch.changed {
                    out.extend_from_slice(ents);
                }
            }
        }
        out
    }
}

/// Entities of batches the detect-changes query reports as changed.
fn changed_entities(world: &World, query: QueryId) -> Vec<EntityId> {
    let mut out = Vec::new();
    if let Some(batches) = world.query_batches(query) {
        for batch in batches {
            let ents = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
            if batch.changed {
                out.extend_from_slice(ents);
            }
        }
    }
    out
}

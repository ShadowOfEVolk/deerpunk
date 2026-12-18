//! Snapshot interpolation for replicated hot fields.
//!
//! Net apply captures timestamped snapshots per entity into that entity's own
//! [`NetworkInterp`] component (POD, fixed size — it lives and dies with the
//! entity, so stream-out / destroy cleanup is free). Snapshots form a small
//! ring ([`INTERP_HISTORY`] entries ≈ `INTERP_HISTORY` snapshot intervals of
//! history); a sampling pass run each frame from `tick_world` finds the two
//! snapshots bracketing `sample_t = now - cl_interp` and blends them into
//! `TransformComponent`. The ring is what lets the delay exceed one snapshot
//! interval: with `cl_interp` (100 ms) longer than the tick interval (33 ms
//! at 30 Hz), a two-snapshot buffer would already sit entirely behind
//! `sample_t`, so entities would clamp to one whole snapshot per interval and
//! step at the tick rate instead of blending. There is no extrapolation:
//! under packet loss the entity freezes on the last snapshot (Source-style
//! clamp).
//!
//! Fields participate only when their descriptor carries
//! [`FieldFlags::INTERPOLATE`] and the value is lerp-able (`Vec3` / `Quat`);
//! everything else keeps the direct-apply path. The local pawn (view entity)
//! is never captured — prediction owns it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;
use std::time::Instant;

use deerpunk_engine_common::components::{NetworkEntity, TransformComponent};
use deerpunk_engine_common::property::PropertyId;
use deerpunk_engine_common::world::{ComponentId, EntityId, QueryId, World};

/// Maximum lerp-able fields captured in one snapshot.
pub const MAX_INTERP_FIELDS: usize = 8;

/// Snapshots kept per entity. Eight entries cover ~264 ms at a 30 Hz tick —
/// the default `cl_interp` (100 ms) plus plenty of arrival jitter, so the
/// window around `sample_t` stays bracketed even when several snapshots land
/// in a burst after a stall.
pub const INTERP_HISTORY: usize = 8;

/// Position jump (engine units) between the two bracketing snapshots above
/// which the sample snaps to the newer pose instead of blending. Faster than
/// any legitimate entity covers within one snapshot interval (a 66 u/s scout
/// travels ~2.2 u per 33 ms tick), so only teleports and stream-in pops hit
/// it — blending those would visibly sweep the entity across the map.
pub const TELEPORT_SNAP_DIST: f32 = 256.0;

/// Snapshot age (seconds) under which an update collapses into the newest
/// snapshot instead of opening a new one (fields of one batched tick land in
/// the same snapshot).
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

    /// Newest value captured for `field`, if this snapshot carries one.
    fn get(&self, field: PropertyId) -> Option<InterpVal> {
        self.vals
            .iter()
            .take(self.count as usize)
            .find(|(id, _)| *id == field.0)
            .map(|(_, v)| *v)
    }
}

/// Client-side snapshot interpolation state for one replicated entity,
/// stored as an ECS component on the entity itself (POD, fixed size).
///
/// The snapshots form a ring: `head` is the slot the next snapshot will
/// occupy, `len` the number of valid entries (`0` = empty state — the
/// sampler skips such entities). Ring order is oldest first; slots beyond
/// `len` hold stale data and are never read. Once the ring is full, a new
/// snapshot overwrites the oldest entry.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NetworkInterp {
    /// Timestamped snapshot ring; the newest entry sits just before `head`.
    pub snaps: [InterpSnap; INTERP_HISTORY],
    /// Ring write cursor: index of the next snapshot slot.
    pub head: u8,
    /// Valid snapshot count (`0` = empty; capped at [`INTERP_HISTORY`]).
    pub len: u8,
}

impl Default for NetworkInterp {
    fn default() -> Self {
        Self {
            snaps: [InterpSnap::EMPTY; INTERP_HISTORY],
            head: 0,
            len: 0,
        }
    }
}

impl NetworkInterp {
    /// Ring slot of the snapshot at position `pos` (`0` = oldest,
    /// `len - 1` = newest).
    fn snap(&self, pos: usize) -> &InterpSnap {
        let oldest = (self.head as usize + INTERP_HISTORY - self.len as usize) % INTERP_HISTORY;
        &self.snaps[(oldest + pos) % INTERP_HISTORY]
    }

    /// Newest captured snapshot (the write cursor sits right after it).
    fn newest_mut(&mut self) -> &mut InterpSnap {
        let newest = (self.head as usize + INTERP_HISTORY - 1) % INTERP_HISTORY;
        &mut self.snaps[newest]
    }

    /// Ring positions of the two snapshots used to pose the entity at
    /// `sample_t` (`0` = oldest, `len - 1` = newest), clamped at both ends:
    /// older than the oldest holds the oldest (alpha clamps to 0), newer
    /// than the newest holds the newest — never extrapolate.
    fn bracket(&self, sample_t: f64) -> (usize, usize) {
        let len = self.len as usize;
        let mut a = 0;
        while a + 1 < len && self.snap(a + 1).t <= sample_t {
            a += 1;
        }
        (a, (a + 1).min(len - 1))
    }

    /// Seed the baseline for a fresh entity (StreamIn): the history resets to
    /// a single snapshot holding the field at `t`, so the first sample never
    /// lerps from identity. Consecutive seeds (one per StreamIn field)
    /// accumulate into that same baseline snapshot.
    pub fn seed(&mut self, field: PropertyId, val: InterpVal) {
        self.seed_at(now(), field, val);
    }

    fn seed_at(&mut self, t: f64, field: PropertyId, val: InterpVal) {
        if self.len == 1 {
            // Accumulate into the baseline snapshot opened by the first seed.
            self.newest_mut().t = t;
        } else {
            *self = Self::default();
            self.len = 1;
            self.head = 1;
            self.snaps[0].t = t;
        }
        self.newest_mut().set(field, val);
    }

    /// Record a StreamUpdate field. Updates within [`COLLAPSE_WINDOW`] of the
    /// newest snapshot merge into it; otherwise a new snapshot opens carrying
    /// the newest known value of every field, overwriting the oldest entry
    /// once the ring is full.
    pub fn push(&mut self, field: PropertyId, val: InterpVal) {
        self.push_at(now(), field, val);
    }

    fn push_at(&mut self, t: f64, field: PropertyId, val: InterpVal) {
        if self.len == 0 {
            // No baseline yet: the first update seeds one, so the sampler
            // never lerps from identity.
            self.seed_at(t, field, val);
            return;
        }
        let newest = self.newest_mut();
        if t - newest.t < COLLAPSE_WINDOW {
            newest.set(field, val);
            return;
        }
        // Inherit from the newest snapshot (latest known value of every
        // field), stamp the new time, then append it at the ring head.
        let mut snap = *newest;
        snap.t = t;
        snap.set(field, val);
        self.snaps[self.head as usize] = snap;
        self.head = ((self.head as usize + 1) % INTERP_HISTORY) as u8;
        self.len = (self.len as usize + 1).min(INTERP_HISTORY) as u8;
    }
}

static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Seconds since client start (monotonic snapshot clock).
pub fn now() -> f64 {
    EPOCH.elapsed().as_secs_f64()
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

/// Distance between the two snapshots' positions, if both carry one — the
/// basis for the [`TELEPORT_SNAP_DIST`] snap.
fn bracket_gap(older: &InterpSnap, newer: &InterpSnap) -> Option<f32> {
    let (InterpVal::V3(a), InterpVal::V3(b)) = (
        older.get(PropertyId::TRANSFORM_POSITION)?,
        newer.get(PropertyId::TRANSFORM_POSITION)?,
    ) else {
        return None;
    };
    Some(glam::Vec3::from(a).distance(glam::Vec3::from(b)))
}

/// Mutable access to the entity's [`NetworkInterp`] component, attaching an
/// empty one on first capture. `None` when the entity is not a networked
/// replica (static scene entities never interpolate), its prefab authored
/// `"interpolate": false` (direct apply), or is already gone.
pub fn component_mut(world: &World, entity: EntityId) -> Option<&mut NetworkInterp> {
    if !world.is_alive(entity) {
        return None;
    }
    let ne_id = world.component_init::<NetworkEntity>();
    // One `get_raw`: null covers "no NetworkEntity"; the flag is the prefab's
    // `interpolate: false` opt-out (stamped from the server-sent def at spawn).
    let ne_ptr = world.get_raw(entity, ne_id) as *const NetworkEntity;
    if ne_ptr.is_null() || unsafe { (*ne_ptr).is_interp_opt_out() } {
        return None;
    }
    let id = world.component_init::<NetworkInterp>();
    if !world.has(entity, id) {
        // POD component added empty; `set` stores it bitwise and there is no
        // prior value to drop.
        world.set(entity, id, NetworkInterp::default());
    }
    let ptr = world.get_raw(entity, id) as *mut NetworkInterp;
    if ptr.is_null() {
        return None;
    }
    // SAFETY: `ptr` points at the entity's `NetworkInterp` in its archetype
    // table; no component is added/removed for the rest of this borrow.
    Some(unsafe { &mut *ptr })
}

/// Inspector dump for [`NetworkInterp`]: the ring cursor plus each slot's
/// timestamp, entry count and captured `(PropertyId, value)` pairs.
fn dump_network_interp(
    world: &World,
    entity: EntityId,
    comp: ComponentId,
) -> Result<serde_json::Value, String> {
    let s = world
        .get::<NetworkInterp>(entity, comp)
        .ok_or("NetworkInterp missing")?;
    let snaps: Vec<serde_json::Value> = s
        .snaps
        .iter()
        .map(|snap| {
            let vals: Vec<serde_json::Value> = snap.vals[..snap.count as usize]
                .iter()
                .map(|(id, v)| {
                    let value = match v {
                        InterpVal::V3(a) => serde_json::json!([a[0], a[1], a[2]]),
                        InterpVal::Q(q) => serde_json::json!([q[0], q[1], q[2], q[3]]),
                        InterpVal::F32(x) => serde_json::json!(x),
                    };
                    serde_json::json!({ "id": id, "value": value })
                })
                .collect();
            serde_json::json!({ "t": snap.t, "count": snap.count, "vals": vals })
        })
        .collect();
    Ok(serde_json::json!({ "head": s.head, "len": s.len, "snaps": snaps }))
}

/// Register the inspector dump for [`NetworkInterp`]. The type lives in this
/// crate (engine-common cannot name it), so its inspection is registered here
/// rather than in `register_engine_component_inspect`.
pub fn register_network_interp_inspect(world: &World) {
    let id = world.component_init::<NetworkInterp>();
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "head": { "type": "integer" },
            "len": { "type": "integer" },
            "snaps": { "type": "array" },
        }
    });
    if let Err(e) = world.register_native_inspect("NetworkInterp", id, schema, dump_network_interp)
    {
        log::warn!("[inspect] register NetworkInterp: {e}");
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
/// the same value again (hold frames between snapshots) marks nothing.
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
        if batch.count == 0 || batch.columns.len() < 3 {
            continue;
        }
        // SAFETY: all query terms are component-id terms on the entity itself,
        // so the columns are `count` contiguous component values. Writes go
        // through the mutable transform pointer, mirroring gamelib system
        // field access; no component is added/removed here.
        let ents = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
        let interps = unsafe {
            std::slice::from_raw_parts(batch.columns[1] as *const NetworkInterp, batch.count)
        };
        let transforms = unsafe {
            std::slice::from_raw_parts_mut(batch.columns[2] as *mut TransformComponent, batch.count)
        };
        for (i, &entity) in ents.iter().enumerate() {
            let interp = &interps[i];
            if Some(entity) == exclude || interp.len == 0 {
                continue;
            }
            let (older, newer) = interp.bracket(sample_t);
            let snap_a = interp.snap(older);
            let snap_b = interp.snap(newer);
            let a = alpha(snap_a.t, snap_b.t, sample_t);
            // Teleport guard: a jump larger than `TELEPORT_SNAP_DIST` between
            // adjacent snapshots outruns any legitimate motion — show the
            // newer pose directly instead of sweeping across the gap.
            let snapped = bracket_gap(snap_a, snap_b).is_some_and(|d| d > TELEPORT_SNAP_DIST);
            for &(id, val) in snap_b.vals.iter().take(snap_b.count as usize) {
                let field = PropertyId(id);
                let sampled = if snapped || a >= 1.0 {
                    val
                } else {
                    match snap_a.get(field) {
                        // `alpha` clamps at both ends, so this also holds the
                        // older pose when `sample_t` sits before the ring.
                        Some(older_val) => InterpVal::lerp(older_val, val, a).unwrap_or(val),
                        // Unknown when the older snapshot was captured — the
                        // field does not exist at `sample_t` yet; show `b`.
                        None => val,
                    }
                };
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
    use deerpunk_engine_common::world::ComponentId;
    use std::sync::Mutex;

    /// Sampling reads the global `cl_interp` delay, so tests that touch it
    /// serialize to stay deterministic under the parallel test runner.
    static SAMPLER_LOCK: Mutex<()> = Mutex::new(());

    /// A world with one networked entity carrying an identity transform at
    /// the origin, plus the production-shaped sample query
    /// (`NetworkEntity, NetworkInterp, TransformComponent`).
    fn interp_world() -> (World, EntityId, ComponentId, QueryId) {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let ne_id = world.component_init::<NetworkEntity>();
        let sample_q =
            world.query_prepare_ids(&[ne_id, world.component_init::<NetworkInterp>(), tid]);
        let ent = world.spawn();
        world.set(
            ent,
            tid,
            TransformComponent {
                position: glam::Vec3::ZERO,
                rotation: glam::Quat::IDENTITY,
                scale: glam::Vec3::ONE,
            },
        );
        world.set(ent, ne_id, NetworkEntity::default());
        (world, ent, tid, sample_q)
    }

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
        let t = now();
        let mut interp = NetworkInterp::default();

        // First push seeds an empty component: the baseline opens with the value.
        interp.push_at(t, PropertyId::TRANSFORM_POSITION, InterpVal::V3([1.0; 3]));
        // Collapse: immediately pushed field merges into the same snapshot.
        interp.push_at(
            t,
            PropertyId::TRANSFORM_ROTATION,
            InterpVal::Q([0.0, 0.0, 0.0, 1.0]),
        );
        assert_eq!(interp.len, 1);
        assert_eq!(interp.snap(0).count, 2);

        // Enough time passes → a second snapshot opens; fields not in the
        // update keep their previous values.
        interp.push_at(
            t + 1.0,
            PropertyId::TRANSFORM_POSITION,
            InterpVal::V3([2.0; 3]),
        );
        assert_eq!(interp.len, 2);
        assert_eq!(
            interp.snap(0).get(PropertyId::TRANSFORM_POSITION),
            Some(InterpVal::V3([1.0; 3])),
            "older snapshot keeps its own value"
        );
        assert_eq!(
            interp.snap(1).get(PropertyId::TRANSFORM_POSITION),
            Some(InterpVal::V3([2.0; 3]))
        );
        // Carried-over field: rotation survives into the new snapshot.
        assert_eq!(
            interp.snap(1).get(PropertyId::TRANSFORM_ROTATION),
            Some(InterpVal::Q([0.0, 0.0, 0.0, 1.0])),
            "fields not in the update keep their previous values"
        );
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
    fn seed_resets_history_to_a_single_snapshot() {
        let t = now();
        let mut interp = NetworkInterp::default();
        interp.seed_at(t, PropertyId::TRANSFORM_POSITION, InterpVal::V3([5.0; 3]));
        // Consecutive StreamIn seeds (one per field, same instant) accumulate
        // into the same baseline snapshot.
        interp.seed_at(
            t,
            PropertyId::TRANSFORM_ROTATION,
            InterpVal::Q([0.0, 0.0, 0.0, 1.0]),
        );
        assert_eq!(interp.len, 1);
        assert_eq!(interp.snap(0).count, 2);
        assert_eq!(
            interp.snap(0).get(PropertyId::TRANSFORM_POSITION),
            Some(InterpVal::V3([5.0; 3]))
        );

        // A seed after streamed updates resets the history to one snapshot.
        interp.push_at(
            t + 1.0,
            PropertyId::TRANSFORM_POSITION,
            InterpVal::V3([9.0; 3]),
        );
        assert_eq!(interp.len, 2);
        interp.seed_at(
            t + 2.0,
            PropertyId::TRANSFORM_POSITION,
            InterpVal::V3([7.0; 3]),
        );
        assert_eq!(interp.len, 1);
        assert_eq!(interp.snap(0).t, t + 2.0);
        assert_eq!(
            interp.snap(0).get(PropertyId::TRANSFORM_ROTATION),
            None,
            "reset drops streamed field values"
        );
    }

    /// Sampling halfway between two snapshots yields the blended position.
    #[test]
    fn sample_lerps_between_two_snapshots() {
        let _guard = SAMPLER_LOCK.lock().unwrap();
        let (mut world, ent, tid, sample_q) = interp_world();

        set_delay(0.5);
        let sample_t = now() - delay();
        {
            let interp = component_mut(&world, ent).expect("networked entity gets an interp");
            interp.push_at(
                sample_t - 1.0,
                PropertyId::TRANSFORM_POSITION,
                InterpVal::V3([0.0; 3]),
            );
            interp.push_at(
                sample_t + 1.0,
                PropertyId::TRANSFORM_POSITION,
                InterpVal::V3([10.0; 3]),
            );
        }

        sample_world(&world, sample_q, None);
        let t = world.get::<TransformComponent>(ent, tid).unwrap();
        assert!(
            t.position.abs_diff_eq(glam::Vec3::splat(5.0), 0.1),
            "halfway sample blends older → newer, got {:?}",
            t.position
        );
    }

    /// Regression: `cl_interp` (100 ms) longer than the snapshot interval
    /// (33 ms) must still blend. The old two-snapshot buffer sat entirely
    /// behind `sample_t`, so `alpha` clamped to 0 every frame and entities
    /// stepped at the tick rate — each sampled pose equalled one whole
    /// snapshot.
    #[test]
    fn delay_longer_than_interval_blends_instead_of_stepping() {
        let _guard = SAMPLER_LOCK.lock().unwrap();
        let (mut world, ent, tid, sample_q) = interp_world();

        set_delay(0.1);
        let sample_t = now() - delay();
        let dt = 1.0 / 30.0;
        // Phase offset like real arrival jitter: keeps `sample_t` strictly
        // inside a bracket even though 100 ms is exactly 3 × 33 ms.
        let phase = 0.6 * dt;
        {
            let interp = component_mut(&world, ent).unwrap();
            let iv = |x: f32| InterpVal::V3([x, 0.0, 0.0]);
            interp.push_at(
                sample_t - 2.0 * dt + phase,
                PropertyId::TRANSFORM_POSITION,
                iv(0.0),
            );
            interp.push_at(
                sample_t - dt + phase,
                PropertyId::TRANSFORM_POSITION,
                iv(5.0),
            );
            interp.push_at(sample_t + phase, PropertyId::TRANSFORM_POSITION, iv(10.0));
            interp.push_at(
                sample_t + dt + phase,
                PropertyId::TRANSFORM_POSITION,
                iv(15.0),
            );
        }

        sample_world(&world, sample_q, None);
        let t = world.get::<TransformComponent>(ent, tid).unwrap();
        // Bracketed by the 5.0 and 10.0 snapshots, 40 % of the way across;
        // tolerance absorbs the µs of clock drift between grid construction
        // and the sampler's own `now()`.
        assert!(
            t.position.x > 5.0 && t.position.x < 10.0,
            "sample blends across the delay gap, got {}",
            t.position.x
        );
        assert!(
            (t.position.x - 7.0).abs() < 0.1,
            "old bug: alpha clamped to 0 and stepped (5.0 exactly), got {}",
            t.position.x
        );
    }

    /// With ≥ 4 snapshots in the ring the sampler must pick the correct
    /// consecutive pair deep in the middle of the history.
    #[test]
    fn sample_brackets_across_five_snapshots() {
        let _guard = SAMPLER_LOCK.lock().unwrap();
        let (mut world, ent, tid, sample_q) = interp_world();

        set_delay(0.0);
        let base = now();
        {
            let interp = component_mut(&world, ent).unwrap();
            for k in 0..5_u32 {
                interp.push_at(
                    base + f64::from(k),
                    PropertyId::TRANSFORM_POSITION,
                    InterpVal::V3([10.0 * k as f32; 3]),
                );
            }
            // Rewind the whole grid so `sample_t` (≈ base) lands between
            // snapshot 2 (base − 0.5, pos 20) and snapshot 3 (base + 0.5,
            // pos 30) instead of past the newest.
            for snap in &mut interp.snaps {
                snap.t -= 2.5;
            }
        }
        let sample_t = now() - delay();
        assert_eq!(
            component_mut(&world, ent).unwrap().bracket(sample_t),
            (2, 3),
            "two snapshots before, one after — the middle pair brackets"
        );

        sample_world(&world, sample_q, None);
        let t = world.get::<TransformComponent>(ent, tid).unwrap();
        assert!(
            t.position.abs_diff_eq(glam::Vec3::splat(25.0), 0.5),
            "blend across snapshots 3 and 4 of 5, got {:?}",
            t.position
        );
    }

    /// Outside the captured window the pose holds: before the oldest
    /// snapshot it stays there, after the newest it freezes (no
    /// extrapolation), as today.
    #[test]
    fn sample_holds_before_oldest_and_after_newest() {
        let _guard = SAMPLER_LOCK.lock().unwrap();
        let (mut world, ent, tid, sample_q) = interp_world();

        set_delay(0.0);
        let sample_t = now();
        {
            let interp = component_mut(&world, ent).unwrap();
            let iv = |x: f32| InterpVal::V3([x, 0.0, 0.0]);
            interp.push_at(sample_t - 10.0, PropertyId::TRANSFORM_POSITION, iv(1.0));
            interp.push_at(sample_t - 5.0, PropertyId::TRANSFORM_POSITION, iv(2.0));
        }

        // `sample_t` past the newest snapshot → hold the newest pose.
        sample_world(&world, sample_q, None);
        let t = world.get::<TransformComponent>(ent, tid).unwrap();
        assert!(
            t.position.abs_diff_eq(glam::Vec3::new(2.0, 0.0, 0.0), 1e-4),
            "after the newest snapshot holds its pose, got {:?}",
            t.position
        );

        // Push `sample_t` before the oldest snapshot → hold the oldest pose.
        set_delay(20.0);
        sample_world(&world, sample_q, None);
        let t = world.get::<TransformComponent>(ent, tid).unwrap();
        assert!(
            t.position.abs_diff_eq(glam::Vec3::new(1.0, 0.0, 0.0), 1e-4),
            "before the oldest snapshot holds its pose, got {:?}",
            t.position
        );
    }

    /// Once the ring is full, new snapshots overwrite the oldest entry and
    /// the surviving history stays ordered oldest → newest across the wrap.
    #[test]
    fn ring_overwrites_oldest_when_full() {
        let t0 = now();
        let mut interp = NetworkInterp::default();
        for k in 0..(INTERP_HISTORY + 2) as u32 {
            interp.push_at(
                t0 + f64::from(k) * 0.01,
                PropertyId::TRANSFORM_POSITION,
                InterpVal::V3([k as f32; 3]),
            );
        }
        assert_eq!(
            interp.len as usize, INTERP_HISTORY,
            "ring capped at capacity"
        );
        assert_eq!(
            interp.snap(0).get(PropertyId::TRANSFORM_POSITION),
            Some(InterpVal::V3([2.0; 3])),
            "two oldest snapshots were overwritten"
        );
        assert_eq!(
            interp
                .snap(INTERP_HISTORY - 1)
                .get(PropertyId::TRANSFORM_POSITION),
            Some(InterpVal::V3([9.0; 3]))
        );
        for pos in 1..INTERP_HISTORY {
            assert!(
                interp.snap(pos).t >= interp.snap(pos - 1).t,
                "surviving history stays ordered across the wrap"
            );
        }
    }

    /// A position jump larger than `TELEPORT_SNAP_DIST` between the
    /// bracketing snapshots snaps to the newer pose instead of sweeping; a
    /// sub-threshold jump under the same window still blends.
    #[test]
    fn teleport_gap_snaps_instead_of_blending() {
        let _guard = SAMPLER_LOCK.lock().unwrap();
        let (mut world, ent, tid, sample_q) = interp_world();
        // Second entity in the same world walks the same sampling window
        // without a teleport, so one `sample_world` compares both paths.
        let ne_id = world.component_init::<NetworkEntity>();
        let walker = world.spawn();
        world.set(
            walker,
            tid,
            TransformComponent {
                position: glam::Vec3::ZERO,
                rotation: glam::Quat::IDENTITY,
                scale: glam::Vec3::ONE,
            },
        );
        world.set(walker, ne_id, NetworkEntity::default());

        let yaw_pi = [0.0, 0.0, 1.0, 0.0]; // 180° yaw, x y z w order
        set_delay(0.0);
        let sample_t = now();
        {
            // Teleporting entity: 1000 u between the bracketing snapshots.
            let interp = component_mut(&world, ent).unwrap();
            interp.push_at(
                sample_t - 0.033,
                PropertyId::TRANSFORM_POSITION,
                InterpVal::V3([0.0; 3]),
            );
            interp.push_at(
                sample_t - 0.033,
                PropertyId::TRANSFORM_ROTATION,
                InterpVal::Q(glam::Quat::IDENTITY.to_array()),
            );
            interp.push_at(
                sample_t + 0.033,
                PropertyId::TRANSFORM_POSITION,
                InterpVal::V3([1000.0, 0.0, 0.0]),
            );
            interp.push_at(
                sample_t + 0.033,
                PropertyId::TRANSFORM_ROTATION,
                InterpVal::Q(yaw_pi),
            );
            // Walking entity: 200 u across the same window — below
            // `TELEPORT_SNAP_DIST`, must blend.
            let walk = component_mut(&world, walker).unwrap();
            walk.push_at(
                sample_t - 0.033,
                PropertyId::TRANSFORM_POSITION,
                InterpVal::V3([0.0; 3]),
            );
            walk.push_at(
                sample_t + 0.033,
                PropertyId::TRANSFORM_POSITION,
                InterpVal::V3([200.0, 0.0, 0.0]),
            );
        }

        sample_world(&world, sample_q, None);
        let t = world.get::<TransformComponent>(ent, tid).unwrap();
        assert_eq!(
            t.position,
            glam::Vec3::new(1000.0, 0.0, 0.0),
            "teleport shows the newer snapshot instead of sweeping (unblended would be 500)"
        );
        assert_eq!(
            t.rotation,
            glam::Quat::from_array(yaw_pi),
            "teleport skips the rotation blend too"
        );
        let walk_t = world.get::<TransformComponent>(walker, tid).unwrap();
        assert!(
            walk_t
                .position
                .abs_diff_eq(glam::Vec3::new(100.0, 0.0, 0.0), 1.0),
            "sub-threshold jump blends halfway, got {:?}",
            walk_t.position
        );
    }

    /// `sample_world` writes through raw pointers, so it must flag the
    /// component through Flecs when (and only when) the sampled pose differs
    /// — otherwise the change-detected transform sync never sees the move.
    #[test]
    fn sample_marks_changed_only_on_real_changes() {
        let _guard = SAMPLER_LOCK.lock().unwrap();
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let ne_id = world.component_init::<NetworkEntity>();
        // sample_world reads `NetworkEntity, NetworkInterp, TransformComponent`
        // columns, the production query shape; the detect-changes query is
        // only the assertion lens here.
        let sample_q =
            world.query_prepare_ids(&[ne_id, world.component_init::<NetworkInterp>(), tid]);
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
        // Attaching the interp state adds a component (table move), so seed
        // first, then consume the setup flags (initial sets + table moves).
        component_mut(&world, ent).unwrap().seed(
            PropertyId::TRANSFORM_POSITION,
            InterpVal::V3([1.0, 2.0, 3.0]),
        );
        set_delay(0.0);
        let _ = changed_entities(&world, q);

        // Hold-frames: sampling the same pose must not flag anything.
        sample_world(&world, sample_q, None);
        assert!(
            changed_entities(&world, q).is_empty(),
            "identical sample writes nothing"
        );

        // A moved snapshot flags the entity's table exactly once.
        component_mut(&world, ent).unwrap().push(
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

    /// Snapshot state lives on the entity: despawn drops the component with
    /// it — nothing to free, no stale slots to leak.
    #[test]
    fn despawn_drops_interp_state() {
        let mut world = World::new();
        let ne_id = world.component_init::<NetworkEntity>();

        let ent = world.spawn();
        world.set(ent, ne_id, NetworkEntity::default());
        assert!(
            component_mut(&world, ent).is_some(),
            "capture attaches state"
        );
        world.destroy(ent);
        // The ECS layer rejects component access on dead ids: the interp
        // component cannot outlive the entity, and capture refuses the corpse.
        assert!(!world.is_alive(ent));
        assert!(
            component_mut(&world, ent).is_none(),
            "no capture on dead entity"
        );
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

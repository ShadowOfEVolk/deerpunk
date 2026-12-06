//! Snapshot interpolation for replicated hot fields.
//!
//! Net apply captures timestamped snapshots per entity into that entity's own
//! [`NetworkInterp`] component (POD, fixed size — it lives and dies with the
//! entity, so stream-out / destroy cleanup is free). A sampling pass run each
//! frame from `tick_world` lerps between `prev`/`curr` at
//! `sample_t = now - cl_interp` and writes the result into
//! `TransformComponent`. There is no extrapolation: under packet loss the
//! entity freezes on the last snapshot (Source-style clamp).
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

/// Client-side snapshot interpolation state for one replicated entity,
/// stored as an ECS component on the entity itself (POD, fixed size).
///
/// Empty state is `curr.count == 0` — the sampler skips such entities.
/// [`NetworkInterp::seed`] pins `prev` and `curr` together so the first
/// sample never lerps from identity.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NetworkInterp {
    /// Older of the two most recent snapshots.
    pub prev: InterpSnap,
    /// Newest applied snapshot.
    pub curr: InterpSnap,
}

impl NetworkInterp {
    /// Seed the baseline for a fresh entity (StreamIn): both snapshots hold
    /// the value at `now()`, so the first sample does not lerp from identity.
    pub fn seed(&mut self, field: PropertyId, val: InterpVal) {
        let t = now();
        self.prev.t = t;
        self.prev.set(field, val);
        self.curr = self.prev;
    }

    /// Record a StreamUpdate field. Updates within [`COLLAPSE_WINDOW`] of
    /// `curr` merge into the current snapshot; otherwise a new snapshot opens
    /// carrying the previous values for fields not present in this update.
    pub fn push(&mut self, field: PropertyId, val: InterpVal) {
        let t = now();
        if t - self.curr.t < COLLAPSE_WINDOW {
            self.curr.set(field, val);
            return;
        }
        // Inherit from `curr` (latest known value of every field), stamp the
        // new time, then open a new snapshot for this update.
        let mut snap = self.curr;
        snap.t = t;
        snap.set(field, val);
        self.prev = self.curr;
        self.curr = snap;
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

/// Mutable access to the entity's [`NetworkInterp`] component, attaching an
/// empty one on first capture. `None` when the entity is not a networked
/// replica (static scene entities never interpolate) or is already gone.
pub fn component_mut(world: &World, entity: EntityId) -> Option<&mut NetworkInterp> {
    if !world.is_alive(entity) {
        return None;
    }
    let ne_id = world.component_init::<NetworkEntity>();
    if !world.has(entity, ne_id) {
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
            if Some(entity) == exclude || interp.curr.count == 0 {
                continue;
            }
            let a = alpha(interp.prev.t, interp.curr.t, sample_t);
            for &(id, val) in interp.curr.vals.iter().take(interp.curr.count as usize) {
                let field = PropertyId(id);
                let sampled = if a <= 0.0 {
                    interp
                        .prev
                        .vals
                        .iter()
                        .find(|(p, _)| *p == id)
                        .map(|(_, v)| *v)
                } else if a >= 1.0 {
                    Some(val)
                } else {
                    interp
                        .prev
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
        let mut interp = NetworkInterp::default();

        // First push seeds an empty component: curr opens with the value.
        interp.push(PropertyId::TRANSFORM_POSITION, InterpVal::V3([1.0; 3]));
        // Collapse: immediately pushed field merges into curr.
        interp.push(
            PropertyId::TRANSFORM_ROTATION,
            InterpVal::Q([0.0, 0.0, 0.0, 1.0]),
        );
        // Enough time passes → new snapshot; fields not in the update keep
        // their previous values.
        interp.curr.t = now() - 1.0;

        interp.push(PropertyId::TRANSFORM_POSITION, InterpVal::V3([2.0; 3]));
        assert!(interp.prev.count >= 1, "previous snapshot became prev");
        let curr_pos = interp
            .curr
            .vals
            .iter()
            .find(|(id, _)| *id == PropertyId::TRANSFORM_POSITION.0)
            .unwrap();
        assert_eq!(curr_pos.1, InterpVal::V3([2.0; 3]));
        // Carried-over field: rotation survives into the new snapshot.
        assert!(
            interp
                .curr
                .vals
                .iter()
                .any(|(id, _)| *id == PropertyId::TRANSFORM_ROTATION.0),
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
    fn seed_fills_both_snapshots() {
        let mut interp = NetworkInterp::default();
        interp.seed(PropertyId::TRANSFORM_POSITION, InterpVal::V3([5.0; 3]));
        assert_eq!(interp.prev, interp.curr, "seed pins prev and curr together");
        assert_eq!(interp.curr.count, 1);
        assert_eq!(interp.curr.vals[0].1, InterpVal::V3([5.0; 3]));
    }

    /// Two snapshots one second apart: sampling halfway between them yields
    /// the blended position. Timestamps are derived from the current
    /// `cl_interp` so the sample lands mid-window regardless of other tests
    /// touching the global delay.
    #[test]
    fn sample_lerps_between_two_snapshots() {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let ne_id = world.component_init::<NetworkEntity>();
        let sample_q =
            world.query_prepare_ids(&[ne_id, world.component_init::<NetworkInterp>(), tid]);

        let ent = world.spawn();
        world.set(ent, ne_id, NetworkEntity::default());
        world.set(
            ent,
            tid,
            TransformComponent {
                position: glam::Vec3::ZERO,
                rotation: glam::Quat::IDENTITY,
                scale: glam::Vec3::ONE,
            },
        );

        set_delay(0.5);
        let sample_t = now() - delay();
        let interp = component_mut(&world, ent).expect("networked entity gets an interp component");
        interp.seed(PropertyId::TRANSFORM_POSITION, InterpVal::V3([0.0; 3]));
        // Age both snapshots around the sample time: prev a second before it,
        // curr a second after, then overwrite curr's position via a collapse
        // push (curr's future stamp keeps the merge inside the window).
        interp.prev.t = sample_t - 1.0;
        interp.curr.t = sample_t + 1.0;
        interp.push(PropertyId::TRANSFORM_POSITION, InterpVal::V3([10.0; 3]));

        sample_world(&world, sample_q, None);
        let t = world.get::<TransformComponent>(ent, tid).unwrap();
        assert!(
            t.position.abs_diff_eq(glam::Vec3::splat(5.0), 1e-3),
            "halfway sample blends prev → curr, got {:?}",
            t.position
        );
    }

    /// `sample_world` writes through raw pointers, so it must flag the
    /// component through Flecs when (and only when) the sampled pose differs
    /// — otherwise the change-detected transform sync never sees the move.
    #[test]
    fn sample_marks_changed_only_on_real_changes() {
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

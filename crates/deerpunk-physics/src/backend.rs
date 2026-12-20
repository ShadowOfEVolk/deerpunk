//! Pluggable physics backend (server now; client predict later).
//!
//! Same idea as client `AudioBackend`: engine owns ECS observers; backend owns
//! Rapier (or Null) + shape/parts arenas.
//!
//! Frame phases (names match game-lib):
//! `physics.prepare` (ECS → Rapier: BVH + `PhysicsSyncIn` system) → `physics.sim.step` → `physics.writeback` (`PhysicsWriteback*` systems).
//! Colliders attach via Flecs `Collider` OnSet; gamelib teleports via `set_body_transform`.

use super::abi::{Collider, ColliderPart, PartsHandle, PhysContactPair, ShapeGeom, ShapeHandle};

/// Result of [`PhysicsBackend::cast_capsule`] (world-space).
#[derive(Clone, Copy, Debug)]
pub struct CapsuleCastHit {
    /// Distance along unit `dir` to first hit.
    pub toi: f32,
    pub normal: [f32; 3],
    pub point: [f32; 3],
    /// Already overlapping at the start pose.
    pub start_solid: bool,
    /// ECS entity owning the hit collider (0 if unknown).
    pub entity: u64,
}

/// Result of [`PhysicsBackend::cast_ray`] (world-space segment).
#[derive(Clone, Copy, Debug)]
pub struct RayCastHit {
    pub fraction: f32,
    pub normal: [f32; 3],
    pub point: [f32; 3],
    pub entity: u64,
}

/// World-unit tuning the sim thread reads from cvars each tick (`ph_gravity`,
/// `ph_length_unit`, `ph_solver_iterations`, `ph_sleep_threshold`, plus the
/// contact/penetration knobs below) and hands to [`PhysicsBackend::set_units`].
/// All values are in engine units; Rapier works in meters/normalized scales
/// internally, so the backend translates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicsUnits {
    /// Gravity magnitude along -Z (units/s²).
    pub gravity: f32,
    /// Rapier solver `length_unit`: engine units per meter. Scales solver
    /// epsilons only — engine velocities/gravity stay in raw world units.
    pub length_unit: f32,
    /// Rapier `num_solver_iterations`.
    pub solver_iterations: usize,
    /// Rigid-body sleep threshold (units/s).
    pub sleep_threshold: f32,
    /// Rapier `num_internal_stabilization_iterations` (cvar
    /// `ph_stabilization_iterations`): small penetration-stabilization pass
    /// per solver iteration. Rapier default 1.
    pub stabilization_iterations: usize,
    /// Contact spring for dynamic-vs-dynamic pairs (cvars
    /// `ph_contact_frequency` / `ph_contact_damping`): natural frequency (Hz)
    /// and damping ratio. Rapier defaults 30 Hz / 10 (heavily overdamped).
    pub contact_natural_frequency: f32,
    pub contact_damping_ratio: f32,
    /// Contact spring for pairs against fixed world geometry — props on the
    /// brush world (cvars `ph_static_contact_frequency` /
    /// `ph_static_contact_damping`). Rapier defaults 60 Hz / 10: double the
    /// dynamic frequency so bodies are held firmly to floors/walls.
    pub static_contact_natural_frequency: f32,
    pub static_contact_damping_ratio: f32,
    /// Penetration slop in engine units (cvar `ph_allowed_linear_error`): how
    /// much contact overlap the solver leaves unresolved. 0 = Rapier default
    /// (normalized 0.005 × `length_unit`).
    pub allowed_linear_error: f32,
    /// Cap on the biased penetration push-out speed, units/s (cvar
    /// `ph_max_penetration_correction_speed`). 0 = Rapier default
    /// (normalized 3.0 × `length_unit`).
    pub max_penetration_correction_speed: f32,
    /// Speculative-contact margin in engine units (cvar
    /// `ph_prediction_distance`): contacts are generated when bodies come
    /// this close, so thin geometry is seen before tunneling. 0 = Rapier
    /// default (normalized 0.02 × `length_unit`).
    pub prediction_distance: f32,
}

impl PhysicsUnits {
    /// Rapier's normalized defaults for the length-scaled tolerances — what a
    /// 0 sentinel resolves to, independent of `length_unit`.
    const RAPIER_NORMALIZED_ALLOWED_LINEAR_ERROR: f32 = 0.005;
    const RAPIER_NORMALIZED_MAX_CORRECTIVE_VELOCITY: f32 = 3.0;
    const RAPIER_NORMALIZED_PREDICTION_DISTANCE: f32 = 0.02;

    /// [`PhysicsUnits::allowed_linear_error`] in Rapier's normalized scale
    /// (engine units ÷ `length_unit`); 0 keeps Rapier's default.
    pub fn normalized_allowed_linear_error(&self) -> f32 {
        if self.allowed_linear_error > 0.0 {
            self.allowed_linear_error / self.length_unit
        } else {
            Self::RAPIER_NORMALIZED_ALLOWED_LINEAR_ERROR
        }
    }

    /// [`PhysicsUnits::max_penetration_correction_speed`] in Rapier's
    /// normalized scale (units/s ÷ `length_unit`); 0 keeps Rapier's default.
    pub fn normalized_max_corrective_velocity(&self) -> f32 {
        if self.max_penetration_correction_speed > 0.0 {
            self.max_penetration_correction_speed / self.length_unit
        } else {
            Self::RAPIER_NORMALIZED_MAX_CORRECTIVE_VELOCITY
        }
    }

    /// [`PhysicsUnits::prediction_distance`] in Rapier's normalized scale
    /// (engine units ÷ `length_unit`); 0 keeps Rapier's default.
    pub fn normalized_prediction_distance(&self) -> f32 {
        if self.prediction_distance > 0.0 {
            self.prediction_distance / self.length_unit
        } else {
            Self::RAPIER_NORMALIZED_PREDICTION_DISTANCE
        }
    }
}

/// One fast awake dynamic body row for [`PhysicsStats::top_bodies`].
#[derive(Clone, Copy, Debug, Default)]
pub struct PhysicsBodyStat {
    /// ECS entity id (0 = world/tile body).
    pub entity: u64,
    /// |linear velocity| (units/s).
    pub lin_speed: f32,
    /// |angular velocity| (rad/s).
    pub ang_speed: f32,
    /// Body origin Z (units) — falling-into-the-void detector: a huge
    /// negative Z with a huge |v| means the body is below the collision
    /// world, not resting on it.
    pub z: f32,
}

/// Rows kept in [`PhysicsStats::top_bodies`], linear speed descending.
pub const PHYS_STATS_TOP_BODIES: usize = 5;

/// Per-tick physics snapshot for the `phys_speeds` infobox block. The server
/// sim thread fills it while the cvar is on; the host UI renders it from a
/// shared `Arc<Mutex<_>>` (engine-host side). Not replicated.
#[derive(Clone, Debug, Default)]
pub struct PhysicsStats {
    pub awake_bodies: usize,
    pub total_bodies: usize,
    /// Last completed step's Rapier pipeline timings (ms; 0 before any step).
    pub broad_phase_ms: f32,
    pub narrow_phase_ms: f32,
    pub solver_ms: f32,
    pub total_ms: f32,
    /// Fastest awake dynamic bodies (linear speed descending, ≤
    /// [`PHYS_STATS_TOP_BODIES`] rows).
    pub top_bodies: Vec<PhysicsBodyStat>,
}

/// Pluggable physics. Single-threaded (server sim thread).
pub trait PhysicsBackend: Send {
    fn init(&mut self) -> bool;

    fn shutdown(&mut self);

    /// Diagnostics for the `sv_thread_profile` tick log: (awake, total, max
    /// awake linear speed, max awake angular speed) — engine units. Speeds
    /// separate "contact jitter just above the sleep threshold" (small but
    /// nonzero) from "kept awake by a per-tick touch" (~zero).
    fn awake_bodies(&self) -> (usize, usize, f32, f32) {
        (0, 0, 0.0, 0.0)
    }

    /// Apply world-unit tuning (see [`PhysicsUnits`]). The sim thread calls
    /// this every tick with the current cvar values; backends write only what
    /// actually changed. Default: ignore (no parameters to tune).
    fn set_units(&mut self, _units: PhysicsUnits) {}

    /// [`PhysicsStats`] snapshot for the `phys_speeds` infobox block. Called
    /// once per tick while the cvar is on. Default: empty (nothing rendered).
    fn stats_snapshot(&self) -> PhysicsStats {
        PhysicsStats::default()
    }

    /// Register geometry from an ABI blob ([`super::abi::encode_shape_*`]).
    /// Returns a non-zero handle, or [`super::abi::SHAPE_HANDLE_INVALID`] on failure.
    fn create_shape(&mut self, abi: &[u8]) -> ShapeHandle;

    fn destroy_shape(&mut self, handle: ShapeHandle);

    /// Register a parts list (compound = N parts; boxes are just N box shapes).
    fn create_parts(&mut self, parts: &[ColliderPart]) -> PartsHandle;

    fn destroy_parts(&mut self, handle: PartsHandle);

    /// Debug: clone shape geom from the arena (`None` if missing / null backend).
    fn debug_shape(&self, handle: ShapeHandle) -> Option<ShapeGeom> {
        let _ = handle;
        None
    }

    /// Debug: clone parts list from the arena.
    fn debug_parts(&self, handle: PartsHandle) -> Option<Vec<ColliderPart>> {
        let _ = handle;
        None
    }

    /// Swept player hull (cylinder envelope, flat bottom — see the backend
    /// impl; the name predates the cylinder switch) along unit `dir` up to
    /// `max_dist`.
    /// `exclude_entity` skips that rigid body (0 = none).
    fn cast_capsule(
        &mut self,
        center: [f32; 3],
        half_height: f32,
        radius: f32,
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: u64,
    ) -> Option<CapsuleCastHit> {
        self.cast_capsule_masked(
            center,
            half_height,
            radius,
            dir,
            max_dist,
            exclude_entity,
            u32::MAX,
        )
    }

    /// As [`Self::cast_capsule`], restricted to colliders whose category
    /// intersects `mask`. Narrow the query, not the body's solver groups.
    fn cast_capsule_masked(
        &mut self,
        center: [f32; 3],
        half_height: f32,
        radius: f32,
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: u64,
        mask: u32,
    ) -> Option<CapsuleCastHit> {
        let _ = (
            center,
            half_height,
            radius,
            dir,
            max_dist,
            exclude_entity,
            mask,
        );
        None
    }

    /// Ray vs colliders along segment `origin` → `origin + dir * max_dist` (`dir` unit).
    fn cast_ray(
        &mut self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: u64,
    ) -> Option<RayCastHit> {
        let _ = (origin, dir, max_dist, exclude_entity);
        None
    }

    /// Multi-entity variant of [`PhysicsBackend::cast_capsule`] (server
    /// `v1:physics:cast_capsule_excluding`). `excluded` lists ECS entity ids
    /// whose bodies are skipped; entity `0` and unknown ids are never skipped.
    fn cast_capsule_excluding(
        &mut self,
        center: [f32; 3],
        half_height: f32,
        radius: f32,
        dir: [f32; 3],
        max_dist: f32,
        excluded: &[u64],
    ) -> Option<CapsuleCastHit> {
        let _ = (center, half_height, radius, dir, max_dist, excluded);
        None
    }

    /// Multi-entity variant of [`PhysicsBackend::cast_ray`] (server
    /// `v1:physics:trace_line_excluding` converts `origin`/`end` to
    /// `dir`/`max_dist` before calling this).
    fn cast_ray_excluding(
        &mut self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        excluded: &[u64],
    ) -> Option<RayCastHit> {
        let _ = (origin, dir, max_dist, excluded);
        None
    }

    /// Create or rebuild the body for `entity` from [`Collider`] + world transform.
    fn upsert_body(
        &mut self,
        entity: u64,
        position: [f32; 3],
        rotation_xyzw: [f32; 4],
        collider: &Collider,
    );

    fn remove_body(&mut self, entity: u64);

    fn set_body_transform(&mut self, entity: u64, position: [f32; 3], rotation_xyzw: [f32; 4]);

    /// Initial / gameplay velocity for dynamic bodies keyed by ECS entity id.
    fn set_body_linvel(&mut self, entity: u64, linvel: [f32; 3]);

    /// `physics.prepare` — BVH + manual `ecs_run(PhysicsSyncIn)`.
    fn prepare(&mut self, world: &deerpunk_engine_world::World, dt: f32);

    /// `physics.sim.step` — Rapier world step.
    fn step(&mut self, dt: f32);

    /// `physics.writeback` — Rapier → Transform + CharacterController.grounded.
    fn writeback(&mut self, world: &deerpunk_engine_world::World);

    /// Advance simulation by `dt` of server time.
    ///
    /// Default: single prepare→step→writeback pass. Backends may override to
    /// decouple their internal tick rate from the server tick rate (see
    /// `RapierPhysicsBackend::advance` for the fixed-timestep accumulator).
    fn advance(&mut self, world: &deerpunk_engine_world::World, dt: f32) {
        self.prepare(world, dt);
        self.step(dt);
        self.writeback(world);
    }

    /// Set the contact skin used by swept capsule casts (`target_distance`).
    /// Smaller = tighter collision (voxel scale); larger = air cushion (HL scale).
    /// Default is backend-specific (Rapier: 0.5).
    fn set_capsule_skin(&mut self, _skin: f32) {}

    /// Opt `entity`'s colliders into contact-force event reporting (`enabled`)
    /// or out of it. The request persists across body rebuilds and is applied
    /// when the body is next created, so it may be made before the body
    /// exists. Default: no-op (backend reports no contacts).
    fn set_contact_events(&mut self, _entity: u64, _enabled: bool) {}

    /// Drain contact pairs aggregated since the last call into `out`, writing
    /// at most `out.len()` of them. Returns the number written. Default: 0.
    fn pop_contacts(&mut self, _out: &mut [PhysContactPair]) -> usize {
        0
    }

    /// Wire Flecs OnSet/OnRemove for [`Collider`] / [`super::character::CharacterController`].
    fn attach_ecs(&mut self, _world: &deerpunk_engine_world::World) {}
}

/// No-op backend until a real one is installed.
#[derive(Default)]
pub struct NullPhysics;

impl PhysicsBackend for NullPhysics {
    fn init(&mut self) -> bool {
        false
    }

    fn shutdown(&mut self) {}

    fn create_shape(&mut self, _abi: &[u8]) -> ShapeHandle {
        0
    }

    fn destroy_shape(&mut self, _handle: ShapeHandle) {}

    fn create_parts(&mut self, _parts: &[ColliderPart]) -> PartsHandle {
        0
    }

    fn destroy_parts(&mut self, _handle: PartsHandle) {}

    fn upsert_body(
        &mut self,
        _entity: u64,
        _position: [f32; 3],
        _rotation_xyzw: [f32; 4],
        _collider: &Collider,
    ) {
    }

    fn remove_body(&mut self, _entity: u64) {}

    fn set_body_transform(&mut self, _entity: u64, _position: [f32; 3], _rotation_xyzw: [f32; 4]) {}

    fn set_body_linvel(&mut self, _entity: u64, _linvel: [f32; 3]) {}

    fn prepare(&mut self, _world: &deerpunk_engine_world::World, _dt: f32) {}

    fn step(&mut self, _dt: f32) {}

    fn writeback(&mut self, _world: &deerpunk_engine_world::World) {}
}

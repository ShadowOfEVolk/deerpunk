//! Rapier implementation of [`super::backend::PhysicsBackend`].

use glam::Quat;
use rapier3d::control::{CharacterLength, KinematicCharacterController};
use rapier3d::parry::query::{ShapeCastOptions, ShapeCastStatus};
use rapier3d::prelude::*;
use std::collections::HashMap;
use std::ffi::c_void;

use super::abi::{
    decode_shape, Collider, ColliderPart, PartsHandle, PhysContactPair, ShapeGeom, ShapeHandle,
    BODY_TYPE_DYNAMIC, BODY_TYPE_KINEMATIC, PARTS_HANDLE_INVALID, SHAPE_HANDLE_INVALID,
    VOXEL_VOLUME_SIZE,
};
use super::backend::{
    CapsuleCastHit, PhysicsBackend, PhysicsBodyStat, PhysicsStats, PhysicsUnits, RayCastHit,
    PHYS_STATS_TOP_BODIES,
};
use super::character::CharacterController;
use super::world::{categories, BodyType, PhysicsWorld};
use super::{
    restitution_combine, ArenaCollider, ArenaColliders, Collider as PodCollider, PhysBodyHandle,
    RigidBody, RigidBodyMotion, TransformView, Velocity, ARENA_COLLIDERS_MAX, SHAPE_DESC_KIND_BALL,
    SHAPE_DESC_KIND_BOX, SHAPE_DESC_KIND_CAPSULE,
};
use deerpunk_engine_world::{ComponentDescriptor, World};

/// Player capsules: collide with world, not with other players.
fn player_collision_groups() -> InteractionGroups {
    InteractionGroups {
        memberships: Group::from(categories::PLAYER),
        filter: Group::from(!categories::PLAYER),
        test_mode: InteractionTestMode::default(),
    }
}

fn player_query_filter(exclude_body: Option<RigidBodyHandle>) -> QueryFilter<'static> {
    let mut f = QueryFilter::default().groups(player_collision_groups());
    if let Some(rb) = exclude_body {
        f = f.exclude_rigid_body(rb);
    }
    f
}

/// High bit that tags voxel-volume shape handles. `shapes` (Rapier geometry)
/// and `voxel_shapes` (DDA volumes) are separate `Arena`s with independent
/// counters, so their raw indices overlap; the tag keeps the two handle spaces
/// disjoint and tells them apart at every use site.
const VOXEL_HANDLE_FLAG: u32 = 1 << 31;

/// Tolerance for the voxel collider pose invariant `debug_assert!`s (see
/// `upsert_body`).
const VOXEL_POSE_EPSILON: f32 = 1e-3;

/// Voxel DDA exclusion list for the casts: the old single-entity API becomes a
/// one-element slice, the list API passes through (no allocation either way).
/// Expands in the caller's frame so it can borrow the `exclude_entity` param.
macro_rules! voxel_excluded {
    ($ee:expr, $list:expr) => {
        if $list.is_empty() && $ee != 0 {
            std::slice::from_ref(&$ee)
        } else {
            $list
        }
    };
}

fn tag_voxel_shape_handle(handle: ShapeHandle) -> ShapeHandle {
    handle | VOXEL_HANDLE_FLAG
}

fn shape_arena_index(handle: ShapeHandle) -> ShapeHandle {
    handle & !VOXEL_HANDLE_FLAG
}

struct Arena<T> {
    slots: Vec<Option<T>>,
    free: Vec<u32>,
}

impl<T> Arena<T> {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
        }
    }

    fn insert(&mut self, value: T) -> u32 {
        if let Some(i) = self.free.pop() {
            self.slots[i as usize] = Some(value);
            i + 1
        } else {
            self.slots.push(Some(value));
            self.slots.len() as u32
        }
    }

    fn get(&self, handle: u32) -> Option<&T> {
        if handle == 0 {
            return None;
        }
        self.slots.get((handle - 1) as usize)?.as_ref()
    }

    fn remove(&mut self, handle: u32) -> Option<T> {
        if handle == 0 {
            return None;
        }
        let i = (handle - 1) as usize;
        let v = self.slots.get_mut(i)?.take()?;
        self.free.push(handle - 1);
        Some(v)
    }

    fn clear(&mut self) {
        self.slots.clear();
        self.free.clear();
    }
}

struct CharacterEntry {
    body: RigidBodyHandle,
    collider: ColliderHandle,
    shape: SharedShape,
    radius: f32,
    half_height: f32,
    step_height: f32,
    max_slope_deg: f32,
    grounded: bool,
}

/// Last velocity values applied from the `Velocity` component, per entity.
/// Change detection compares against this cache, never against the
/// solver-owned body velocities (which change legitimately every substep).
#[derive(Clone, Copy, Default, PartialEq)]
struct AppliedVelocity {
    linear: [f32; 3],
    angular: [f32; 3],
}

/// Last [`RigidBodyMotion`] override applied to a body, per entity.
#[derive(Clone, Copy, PartialEq)]
struct MotionOverride {
    gravity_scale: f32,
    /// 0 or 1.
    lock_rotations: u32,
}

struct VoxelBody {
    handles: Vec<ShapeHandle>,
    category_bits: u32,
}

/// Rapier backend + shape/parts arenas + kinematic characters.
pub struct RapierPhysicsBackend {
    world: PhysicsWorld,
    shapes: Arena<ShapeGeom>,
    parts: Arena<Vec<ColliderPart>>,
    characters: HashMap<u64, CharacterEntry>,
    /// Voxel volume shapes (host-side; not Rapier colliders). Indexed by the
    /// same `ShapeHandle` arena as `shapes` so `create_shape`/`destroy_shape`
    /// stay uniform. A voxel-volume shape handle is present in exactly one of
    /// `shapes` or `voxel_shapes`.
    voxel_shapes: Arena<super::voxel_query::VoxelVolume>,
    /// Entities whose `Collider` is a single voxel-volume part: their Rapier
    /// body uses a parry `Voxels` shape built through the generic
    /// `build_shared_shape`/`insert_body` pipeline, AND these volumes stay
    /// registered here for the DDA sweeps in `cast_ray`/`cast_capsule`.
    voxel_entities: HashMap<u64, VoxelBody>,
    /// Flecs world + component ids for observers (ecs_get_id fallback).
    transform_id: u64,
    collider_id: u64,
    char_id: u64,
    rigid_body_id: u64,
    pod_collider_id: u64,
    velocity_id: u64,
    phys_handle_id: u64,
    arena_colliders_id: u64,
    motion_id: u64,
    /// Server ECS world (for Flecs sync systems invoked from prepare/writeback).
    pub(crate) world_view: *const deerpunk_engine_world::World,
    sys_sync_in: u64,
    sys_rigid_body_prepare: u64,
    sys_writeback_characters: u64,
    sys_writeback_dynamics: u64,
    sys_rigid_body_writeback: u64,
    /// Leftover server time for the fixed-timestep physics loop (`advance`).
    step_accumulator: f32,
    /// Last velocity values applied from the `Velocity` component, per entity.
    /// Change detection: the component is only pushed into Rapier when it
    /// differs from this, never compared against the solver-owned body
    /// velocities (which change legitimately every substep — comparing against
    /// them made prepare resurrect stale writeback values and fight the
    /// contacts).
    applied_velocity: HashMap<u64, AppliedVelocity>,
    /// Last [`RigidBodyMotion`] override applied to a body, per entity. An
    /// entry without the component present means "override was removed —
    /// revert to the `RigidBody` baseline".
    applied_motion: HashMap<u64, MotionOverride>,
    /// Entities whose colliders report contact-force events (game opt-in via
    /// [`PhysicsBackend::set_contact_events`]). Persists across body rebuilds
    /// so a request made before the body exists still applies at creation.
    contact_opt_in: std::collections::HashSet<u64>,
    /// Reverse of `world.body_map` for O(1) contact-event collider→entity
    /// lookup. Maintained at every body insert/teardown.
    body_entity: HashMap<RigidBodyHandle, u64>,
    /// Peak `total_force_magnitude` per unordered entity pair accumulated this
    /// tick, deduplicated over substeps and collider parts. Drained by
    /// [`PhysicsBackend::pop_contacts`].
    contact_pairs: HashMap<(u64, u64), f32>,
    attached: bool,
    /// Contact skin (`target_distance`) for swept capsule casts. Smaller for
    /// voxel (1-unit) scale, larger for HL scale. Set via cvar `ph_capsule_skin`.
    capsule_skin: f32,
    /// World-unit tuning last applied via [`PhysicsBackend::set_units`]
    /// (cvars `ph_gravity` / `ph_length_unit` / `ph_solver_iterations` /
    /// `ph_sleep_threshold`). Baseline for the write-only-what-changed tick
    /// apply; `sleep_threshold` also feeds body-creation paths.
    units: PhysicsUnits,
}

// Flecs world pointer is only touched on the server sim thread.
unsafe impl Send for RapierPhysicsBackend {}

impl RapierPhysicsBackend {
    pub fn new() -> Self {
        Self {
            world: PhysicsWorld::new(),
            shapes: Arena::new(),
            parts: Arena::new(),
            voxel_shapes: Arena::new(),
            voxel_entities: HashMap::new(),
            characters: HashMap::new(),
            transform_id: 0,
            collider_id: 0,
            char_id: 0,
            rigid_body_id: 0,
            pod_collider_id: 0,
            velocity_id: 0,
            phys_handle_id: 0,
            arena_colliders_id: 0,
            motion_id: 0,
            world_view: std::ptr::null(),
            sys_sync_in: 0,
            sys_rigid_body_prepare: 0,
            sys_writeback_characters: 0,
            sys_writeback_dynamics: 0,
            sys_rigid_body_writeback: 0,
            step_accumulator: 0.0,
            applied_velocity: HashMap::new(),
            applied_motion: HashMap::new(),
            contact_opt_in: std::collections::HashSet::new(),
            body_entity: HashMap::new(),
            contact_pairs: HashMap::new(),
            attached: false,
            capsule_skin: 0.5,
            // Mirrors `PhysicsWorld::new` + the pre-cvar sleep constant, so
            // the first `set_units` writes exactly what the cvars changed.
            // The contact/penetration fields are Rapier's own defaults
            // (`IntegrationParameters::default`, untouched by `world.rs`) and
            // the three length-scaled tolerances carry the 0 sentinel, which
            // resolves to Rapier's normalized default at any length_unit.
            units: PhysicsUnits {
                gravity: 9.81,
                length_unit: 64.0,
                solver_iterations: 2,
                sleep_threshold: 0.2,
                stabilization_iterations: 1,
                contact_natural_frequency: 30.0,
                contact_damping_ratio: 10.0,
                static_contact_natural_frequency: 60.0,
                static_contact_damping_ratio: 10.0,
                allowed_linear_error: 0.0,
                max_penetration_correction_speed: 0.0,
                prediction_distance: 0.0,
            },
        }
    }

    fn shared_shape(geom: &ShapeGeom, ccd: bool) -> Option<SharedShape> {
        match geom {
            ShapeGeom::Box { half_extents } => Some(SharedShape::cuboid(
                half_extents[0],
                half_extents[1],
                half_extents[2],
            )),
            ShapeGeom::Ball { radius } => Some(SharedShape::ball(*radius)),
            ShapeGeom::Cylinder {
                radius,
                half_height,
            } => {
                if !ccd {
                    return Some(SharedShape::cylinder(*half_height, *radius));
                }
                // Rapier 0.35 can miss a flat cylinder cap sweeping through a
                // slab even with CCD enabled. Give the solver explicit faces
                // (max radial error 1.93%) without fitting a hull to the model.
                let cylinder = rapier3d::parry::shape::Cylinder::new(*half_height, *radius);
                let (points, indices) = cylinder.to_trimesh(16);
                SharedShape::convex_mesh(points, &indices)
            }
            ShapeGeom::Capsule {
                radius,
                half_height,
            } => Some(SharedShape::capsule_z(*half_height, *radius)),
            ShapeGeom::Convex { vertices } => {
                if vertices.len() < 4 {
                    log::warn!("[physics] convex needs ≥4 verts, got {}", vertices.len());
                    return None;
                }
                let pts: Vec<Vec3> = vertices
                    .iter()
                    .map(|v| Vec3::new(v[0], v[1], v[2]))
                    .collect();
                match SharedShape::convex_hull(&pts) {
                    Some(s) => Some(s),
                    None => {
                        log::warn!("[physics] convex_hull failed ({} verts)", pts.len());
                        None
                    }
                }
            }
            ShapeGeom::HalfSpace { outward_normal } => {
                let n = Vec3::from_array(*outward_normal);
                let n = if n.length_squared() < 1.0e-8 {
                    Vec3::Z
                } else {
                    n.normalize()
                };
                Some(SharedShape::halfspace(n))
            }
            ShapeGeom::TriMesh { vertices, indices } => {
                if vertices.len() < 3 || indices.len() < 3 || indices.len() % 3 != 0 {
                    log::warn!(
                        "[physics] trimesh needs ≥1 tri ({} verts, {} indices)",
                        vertices.len(),
                        indices.len()
                    );
                    return None;
                }
                let pts: Vec<rapier3d::math::Vector> = vertices
                    .iter()
                    .map(|v| rapier3d::math::Vector::new(v[0], v[1], v[2]))
                    .collect();
                let tris: Vec<[u32; 3]> = indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|c| [c[0], c[1], c[2]])
                    .collect();
                match SharedShape::trimesh(pts, tris) {
                    Ok(s) => Some(s),
                    Err(e) => {
                        log::warn!("[physics] trimesh build failed: {:?}", e);
                        None
                    }
                }
            }
            ShapeGeom::VoxelVolume { .. } => {
                // Voxel volumes never enter `shapes` (see `create_shape`); the
                // DDA volumes in `voxel_shapes` are converted to parry `Voxels`
                // shapes in `build_shared_shape` via `voxels_shape_by_handle`.
                None
            }
        }
    }

    /// True if `parts_handle` is a single voxel-volume part (voxel-only path:
    /// DDA registration + a static Rapier body with a parry `Voxels` shape,
    /// built through the same `build_shared_shape`/`insert_body` pipeline as
    /// every other collider).
    fn is_voxel_only(&self, parts_handle: PartsHandle) -> bool {
        let Some(parts) = self.parts.get(parts_handle) else {
            return false;
        };
        if parts.len() != 1 {
            return false;
        }
        parts[0].shape & VOXEL_HANDLE_FLAG != 0
    }

    /// True if any part of `parts_handle` is a voxel-volume shape.
    fn has_voxel_part(&self, parts_handle: PartsHandle) -> bool {
        self.parts
            .get(parts_handle)
            .is_some_and(|parts| parts.iter().any(|p| p.shape & VOXEL_HANDLE_FLAG != 0))
    }

    /// parry `Voxels` shape for a [`super::voxel_query::VoxelVolume`], with
    /// EXACTLY the mapping `voxel_query` DDA queries use:
    ///
    /// - DDA (`voxel_query`): cell `(x,y,z)` occupies the world AABB
    ///   `[origin + (x,y,z), origin + (x+1,y+1,z+1))`, and bit
    ///   `i = x + y*S + z*S*S` (LSB-first in `solid[i >> 3]`) marks it solid.
    /// - parry (`Voxels::new`): the voxel at grid coord `(x,y,z)` spans the
    ///   shape-local AABB `[(x,y,z) * cell_size, ((x,y,z)+1) * cell_size)`.
    ///
    /// With `cell_size = 1` and the body posed from the entity's
    /// `TransformComponent` with identity rotation — which the game guarantees
    /// to equal `volume.origin` for voxel colliders (asserted in
    /// `upsert_body`) — the two grids coincide cell-for-cell in world space,
    /// so DDA ray hits and contact geometry describe the same surface.
    ///
    /// Returns `None` when the volume has no solid cells (e.g. an emptied
    /// chunk) so the caller's generic empty/invalid handling applies.
    fn voxels_shape(vol: &super::voxel_query::VoxelVolume) -> Option<SharedShape> {
        let mut cells =
            Vec::with_capacity(VOXEL_VOLUME_SIZE * VOXEL_VOLUME_SIZE * VOXEL_VOLUME_SIZE / 4);
        for z in 0..VOXEL_VOLUME_SIZE {
            for y in 0..VOXEL_VOLUME_SIZE {
                for x in 0..VOXEL_VOLUME_SIZE {
                    if vol.is_solid(x, y, z) {
                        cells.push(IVector::new(x as i32, y as i32, z as i32));
                    }
                }
            }
        }
        if cells.is_empty() {
            return None;
        }
        Some(SharedShape::new(Voxels::new(Vector::ONE, &cells)))
    }

    /// Resolve the volume registered under a tagged voxel shape handle and
    /// build its parry `Voxels` shape (see `voxels_shape`).
    fn voxels_shape_by_handle(&self, handle: ShapeHandle) -> Option<SharedShape> {
        let vol = self.voxel_shapes.get(shape_arena_index(handle))?;
        Self::voxels_shape(vol)
    }

    /// Rapier compares sleep thresholds against velocity in meters
    /// (`v / IntegrationParameters::length_unit`), while this engine runs all
    /// velocities and gravity in raw world units (length_unit=64 exists only to
    /// scale solver epsilons). The default normalized threshold (0.05) therefore
    /// equals 3.2 units/s and force-sleeps bodies mid-fall (~0.5 s after spawn).
    /// Translate the desired engine-units threshold (cvar `ph_sleep_threshold`,
    /// carried in `self.units`) into the normalized scale.
    fn apply_units_sleep_threshold(&mut self, handle: RigidBodyHandle) {
        let units = self.units;
        let lu = units.length_unit;
        if lu > 0.0 {
            if let Some(body) = self.world.inner.bodies.get_mut(handle) {
                body.activation_mut().normalized_linear_threshold = units.sleep_threshold / lu;
            }
        }
    }

    /// Re-translate the sleep threshold for every registered body after the
    /// cvars changed at runtime: the normalized threshold is
    /// `sleep_threshold / length_unit`, so either input invalidates what the
    /// live bodies already carry. Only called from `set_units` on a change.
    fn reapply_sleep_thresholds(&mut self) {
        let handles: Vec<RigidBodyHandle> = self.world.body_map.values().copied().collect();
        for handle in handles {
            self.apply_units_sleep_threshold(handle);
        }
    }

    fn resolve_part(&self, part: &ColliderPart, ccd: bool) -> Option<(Pose, SharedShape)> {
        let mut rot = Quat::from_xyzw(
            part.local_rot[0],
            part.local_rot[1],
            part.local_rot[2],
            part.local_rot[3],
        );
        let shape = if part.shape & VOXEL_HANDLE_FLAG != 0 {
            self.voxels_shape_by_handle(part.shape)?
        } else {
            let Some(geom) = self.shapes.get(part.shape) else {
                log::warn!("[physics] missing shape handle {}", part.shape);
                return None;
            };
            if matches!(geom, ShapeGeom::Cylinder { .. }) {
                // Orient Rapier's Y-up primitive in the part pose. Wrapping
                // the primitive first would nest compounds for multi-part shapes.
                rot *= Quat::from_rotation_x(core::f32::consts::FRAC_PI_2);
            }
            Self::shared_shape(geom, ccd)?
        };
        Some((
            Pose::from_parts(Vec3::from_array(part.local_pos), rot),
            shape,
        ))
    }

    fn build_shared_shape(&self, parts_handle: PartsHandle, ccd: bool) -> Option<SharedShape> {
        if parts_handle == PARTS_HANDLE_INVALID {
            return None;
        }
        let parts = self.parts.get(parts_handle)?;
        if parts.is_empty() {
            return None;
        }
        if parts.len() == 1 {
            let (pose, shape) = self.resolve_part(&parts[0], ccd)?;
            if pose.translation == Vec3::ZERO && pose.rotation == Quat::IDENTITY {
                return Some(shape);
            }
            return Some(SharedShape::compound(vec![(pose, shape)]));
        }
        let mut compound = Vec::with_capacity(parts.len());
        compound.extend(parts.iter().filter_map(|part| self.resolve_part(part, ccd)));
        if compound.is_empty() {
            None
        } else {
            Some(SharedShape::compound(compound))
        }
    }

    fn body_type(t: u32) -> BodyType {
        match t {
            BODY_TYPE_DYNAMIC => BodyType::Dynamic,
            BODY_TYPE_KINEMATIC => BodyType::Kinematic,
            _ => BodyType::Static,
        }
    }

    fn insert_body(
        &mut self,
        entity: u64,
        position: [f32; 3],
        rotation_xyzw: [f32; 4],
        collider: &Collider,
        shape: SharedShape,
    ) {
        self.teardown_body(entity);

        let rot = Quat::from_xyzw(
            rotation_xyzw[0],
            rotation_xyzw[1],
            rotation_xyzw[2],
            rotation_xyzw[3],
        );
        let pose = Pose::from_parts(Vec3::from_array(position), rot);

        let rb = match Self::body_type(collider.body_type) {
            BodyType::Static => RigidBodyBuilder::fixed(),
            BodyType::Dynamic => RigidBodyBuilder::dynamic(),
            BodyType::Kinematic => RigidBodyBuilder::kinematic_position_based(),
        }
        .pose(pose);

        let groups = InteractionGroups {
            memberships: Group::from(collider.category_bits),
            filter: Group::from(collider.mask_bits),
            test_mode: InteractionTestMode::default(),
        };

        let mut cb = ColliderBuilder::new(shape)
            .friction(collider.friction)
            .restitution(collider.restitution)
            .collision_groups(groups);
        if collider.is_sensor() {
            cb = cb.sensor(true);
        }
        if collider.density > 0.0 {
            cb = cb.density(collider.density);
        }
        // Contact-force opt-in: sensors never solve, so they stay out.
        if !collider.is_sensor() && self.contact_opt_in.contains(&entity) {
            cb = cb
                .active_events(ActiveEvents::CONTACT_FORCE_EVENTS)
                .contact_force_event_threshold(0.0);
        }

        let (handle, _) = self.world.inner.insert(rb, cb);
        self.register_body(entity, handle);
        self.apply_units_sleep_threshold(handle);
        // One line per *dynamic* body only: static colliders (including voxel
        // volume terrain) and kinematic bodies would spam this on every chunk
        // load / prefab apply.
        if matches!(Self::body_type(collider.body_type), BodyType::Dynamic) {
            log::info!(
                "[physics] dynamic body entity={entity:#x} handle={handle:?} bodies={}",
                self.world.inner.bodies.len()
            );
        }
    }

    fn upsert_character(&mut self, entity: u64, position: [f32; 3], cc: &CharacterController) {
        let radius = cc.radius.max(0.1);
        let half_height = cc.half_height.max(0.1);
        let center_offset = half_height + radius;
        if let Some(entry) = self.characters.get_mut(&entity) {
            // Velocity and grounded updates must not disturb ongoing contacts.
            if entry.radius != radius || entry.half_height != half_height {
                let shape = SharedShape::capsule_z(half_height, radius);
                let collider = &mut self.world.inner.colliders[entry.collider];
                collider.set_shape(shape.clone());
                collider.set_translation_wrt_parent(Vec3::Z * center_offset);
                entry.shape = shape;
                entry.radius = radius;
                entry.half_height = half_height;
            }
            return;
        }
        // Centered capsule (KCC-stable). Body/ECS = feet; collider + move_shape use +Z offset.
        let shape = SharedShape::capsule_z(half_height, radius);
        let feet = Vec3::from_array(position);
        let pose = Pose::from_parts(feet, Quat::IDENTITY);

        let rb = RigidBodyBuilder::kinematic_position_based().pose(pose);
        let cb = ColliderBuilder::new(shape.clone())
            .position(Pose::from_parts(
                Vec3::new(0.0, 0.0, center_offset),
                Quat::IDENTITY,
            ))
            .friction(0.0)
            .restitution(0.0)
            .collision_groups(player_collision_groups())
            .solver_groups(player_collision_groups())
            .active_events(ActiveEvents::COLLISION_EVENTS);

        let (body, collider) = self.world.inner.insert(rb, cb);
        self.register_body(entity, body);
        self.characters.insert(
            entity,
            CharacterEntry {
                body,
                collider,
                shape,
                radius,
                half_height,
                step_height: cc.step_height.max(0.0),
                max_slope_deg: cc.max_slope_deg.max(1.0),
                grounded: false,
            },
        );
    }

    fn remove_character(&mut self, entity: u64) {
        if let Some(entry) = self.characters.remove(&entity) {
            self.world.inner.remove_body(entry.body);
            self.world.body_map.remove(&entity);
            self.body_entity.remove(&entry.body);
            self.contact_pairs
                .retain(|(a, b), _| *a != entity && *b != entity);
        }
    }

    /// Same shape as Rapier docs / bevy_rapier examples, Z-up + HL-ish absolutes.
    fn kcc_for(entry: &CharacterEntry) -> KinematicCharacterController {
        KinematicCharacterController {
            up: Vec3::Z,
            offset: CharacterLength::Absolute(0.5),
            slide: true,
            autostep: Some(rapier3d::control::CharacterAutostep {
                max_height: CharacterLength::Absolute(entry.step_height.clamp(1.0, 18.0)),
                min_width: CharacterLength::Absolute(2.0),
                include_dynamic_bodies: false,
            }),
            snap_to_ground: Some(CharacterLength::Absolute(8.0)),
            max_slope_climb_angle: entry.max_slope_deg.to_radians(),
            min_slope_slide_angle: (entry.max_slope_deg * 0.5).to_radians(),
            ..Default::default()
        }
    }

    /// Insert `entity`'s Rapier body into both the forward (`body_map`) and
    /// reverse (`body_entity`) maps.
    fn register_body(&mut self, entity: u64, handle: RigidBodyHandle) {
        self.world.body_map.insert(entity, handle);
        self.body_entity.insert(handle, entity);
    }

    /// Drop `entity`'s reverse-map entry and any pending contact pairs, then
    /// destroy its Rapier body. The contact-event opt-in is intentionally kept
    /// so a body rebuild (e.g. a prop rescue) keeps reporting.
    fn teardown_body(&mut self, entity: u64) {
        if let Some(handle) = self.world.body_map.get(&entity) {
            self.body_entity.remove(handle);
        }
        self.contact_pairs
            .retain(|(a, b), _| *a != entity && *b != entity);
        self.world.destroy_body(entity);
    }

    /// Shared by scene queries and contact events; unowned colliders return 0.
    fn entity_for_collider(&self, ch: ColliderHandle) -> u64 {
        let Some(rb) = self.world.inner.colliders.get(ch).and_then(|c| c.parent()) else {
            return 0;
        };
        self.body_entity.get(&rb).copied().unwrap_or(0)
    }

    /// Drain this tick's Rapier contact-force events into `contact_pairs`.
    /// Events fire per substep and per collider part, so the unordered entity
    /// pair is deduplicated keeping the peak force.
    fn collect_contact_events(&mut self) {
        // Bound the buffer: a pathological pile-up must not grow it without
        // limit. Existing pairs keep updating; new ones are dropped past the cap.
        const MAX_PAIRS: usize = 4096;
        while let Ok(ev) = self.world.contact_force_rx.try_recv() {
            let a = self.entity_for_collider(ev.collider1);
            let b = self.entity_for_collider(ev.collider2);
            let key = if a <= b { (a, b) } else { (b, a) };
            if self.contact_pairs.len() >= MAX_PAIRS && !self.contact_pairs.contains_key(&key) {
                continue;
            }
            let slot = self.contact_pairs.entry(key).or_insert(0.0);
            *slot = slot.max(ev.total_force_magnitude);
        }
    }

    /// Re-flag a live body's colliders to match `contact_opt_in`. No-op when
    /// the body does not exist yet — the flag is applied at creation instead.
    /// Sensors are skipped: they never solve, so they cannot report forces.
    fn apply_contact_events_to_body(&mut self, entity: u64) {
        let Some(&handle) = self.world.body_map.get(&entity) else {
            return;
        };
        let enabled = self.contact_opt_in.contains(&entity);
        let colliders: Vec<ColliderHandle> = match self.world.inner.bodies.get(handle) {
            Some(body) => body.colliders().to_vec(),
            None => return,
        };
        for ch in colliders {
            let Some(c) = self.world.inner.colliders.get_mut(ch) else {
                continue;
            };
            if c.is_sensor() {
                continue;
            }
            if enabled {
                c.set_active_events(c.active_events() | ActiveEvents::CONTACT_FORCE_EVENTS);
                c.set_contact_force_event_threshold(0.0);
            } else {
                c.set_active_events(c.active_events() - ActiveEvents::CONTACT_FORCE_EVENTS);
            }
        }
    }

    /// Drop opt-in requests whose ECS entity no longer exists. A body rebuild
    /// (rescue) keeps the entity alive, so temporary removals survive; only
    /// final despawns are pruned. Iterates the (small) opt-in set, never the
    /// body set.
    fn prune_dead_opt_ins(&mut self, world: &World) {
        if self.contact_opt_in.is_empty() {
            return;
        }
        self.contact_opt_in.retain(|entity| world.is_alive(*entity));
    }

    /// Per-entity sync (Flecs system `PhysicsSyncIn`).
    pub(crate) fn integrate_character(&mut self, world: &World, entity: u64, dt: f32) {
        let Some(cc) = world.get::<CharacterController>(entity, self.char_id) else {
            return;
        };
        let Some(t) = world.get::<TransformView>(entity, self.transform_id) else {
            return;
        };
        // A prefab may set its controller before the transform exists.
        let entry = match self.characters.get(&entity) {
            Some(entry) => entry,
            None => {
                self.upsert_character(entity, t.position.to_array(), &cc);
                &self.characters[&entity]
            }
        };
        let body = entry.body;
        let shape = entry.shape.clone();
        let center_offset = cc.center_offset();
        let controller = Self::kcc_for(entry);
        let noclip = cc.noclip();
        let manual = cc.manual_move();

        let Some(rb) = self.world.inner.bodies.get_mut(body) else {
            return;
        };
        let feet = t.position;
        let rot = if manual { t.rotation } else { Quat::IDENTITY };
        rb.set_position(Pose::from_parts(feet, rot), true);

        if manual {
            if let Some(entry) = self.characters.get_mut(&entity) {
                entry.grounded = cc.grounded != 0;
                entry.step_height = cc.step_height.max(0.0);
                entry.max_slope_deg = cc.max_slope_deg.max(1.0);
            }
            return;
        }

        let desired = Vec3::from_array(cc.velocity) * dt;
        let (new_feet, grounded) = if noclip {
            (feet + desired, false)
        } else {
            let mut center = feet + Vec3::new(0.0, 0.0, center_offset);
            let filter = player_query_filter(Some(body));
            let queries = self.world.inner.query_pipeline_with_filter(filter);
            let movement = controller.move_shape(
                dt,
                &queries,
                shape.as_ref(),
                &Pose::from_parts(center, Quat::IDENTITY),
                desired,
                |_| {},
            );
            center += movement.translation;
            let grounded = movement.grounded && cc.velocity[2] <= 0.0;
            (center - Vec3::new(0.0, 0.0, center_offset), grounded)
        };

        if let Some(rb) = self.world.inner.bodies.get_mut(body) {
            rb.set_position(Pose::from_parts(new_feet, Quat::IDENTITY), true);
        }
        if let Some(entry) = self.characters.get_mut(&entity) {
            entry.grounded = grounded;
            entry.step_height = cc.step_height.max(0.0);
            entry.max_slope_deg = cc.max_slope_deg.max(1.0);
        }
    }

    pub(crate) fn writeback_character(&mut self, world: &World, entity: u64) {
        let Some(entry) = self.characters.get(&entity) else {
            return;
        };
        let cc_id = world.component_init::<CharacterController>();
        let ptr = world.get_raw(entity, cc_id);
        let manual = if !ptr.is_null() {
            unsafe { (*(ptr as *const CharacterController)).manual_move() }
        } else {
            false
        };
        if manual {
            return;
        }
        let Some(rb) = self.world.inner.bodies.get(entry.body) else {
            return;
        };
        let feet = rb.translation();
        if let Some(mut t) = world.get::<TransformView>(entity, self.transform_id) {
            t.position = feet;
            world.set(entity, self.transform_id, t);
        }
        if !ptr.is_null() {
            let cc = unsafe { &mut *(ptr as *mut CharacterController) };
            cc.grounded = u32::from(entry.grounded);
            if entry.grounded && !cc.noclip() && cc.velocity[2] < 0.0 {
                cc.velocity[2] = cc.velocity[2].clamp(-80.0, 0.0);
            }
        }
    }

    pub(crate) fn writeback_dynamic(&mut self, world: &World, entity: u64) {
        if self.characters.contains_key(&entity) || self.voxel_entities.contains_key(&entity) {
            return;
        }
        let Some(&handle) = self.world.body_map.get(&entity) else {
            return;
        };
        let Some(rb) = self.world.inner.bodies.get(handle) else {
            return;
        };
        if !rb.is_dynamic() {
            return;
        }
        if let Some(mut t) = world.get::<TransformView>(entity, self.transform_id) {
            t.position = rb.translation();
            t.rotation = *rb.rotation();
            world.set(entity, self.transform_id, t);
        }
    }

    /// Bridge prepare pass for POD `RigidBody` entities (manual system, query
    /// `"RigidBody, TransformComponent"`). Prefab appliers `World::set` components in
    /// arbitrary order, so `RigidBody` may land before its `TransformComponent`;
    /// instead of an OnSet observer, this runs every prepare and:
    /// 1. creates any missing Rapier body (idempotent via body_map /
    ///    character / voxel checks) from Transform + `ArenaColliders` (one
    ///    collider per valid entry, each parts list resolved once) or
    ///    `Collider` + `Velocity`,
    /// 2. teleports static/kinematic bodies to Transform (Transform authority),
    /// 3. writes `Velocity.linear`/`Velocity.angular` → body velocities for
    ///    dynamic bodies (wakes) when gameplay changed them,
    /// 4. syncs the `RigidBodyMotion` override (apply on change, revert on
    ///    removal; both wake the body).
    pub(crate) fn prepare_rigid_body(&mut self, world: &World, entity: u64) {
        let Some(rb_desc) = world.get::<RigidBody>(entity, self.rigid_body_id) else {
            return;
        };
        let t_ptr = world.get_raw(entity, self.transform_id);
        if t_ptr.is_null() {
            return;
        }
        let t = unsafe { &*(t_ptr as *const TransformView) };
        let arena = world.get::<ArenaColliders>(entity, self.arena_colliders_id);
        let motion = world.get::<RigidBodyMotion>(entity, self.motion_id);
        if self.world.body_map.contains_key(&entity)
            || self.characters.contains_key(&entity)
            || self.voxel_entities.contains_key(&entity)
        {
            // Body already exists: static/kinematic teleports to Transform,
            // dynamic gets its Velocity component copied in (set_*vel wakes).
            let Some(&handle) = self.world.body_map.get(&entity) else {
                return;
            };
            match rb_desc.body_type {
                BODY_TYPE_DYNAMIC => {
                    // Apply the Velocity component only when gameplay CHANGED it
                    // since the last application (change detection against the
                    // last-applied values, not the solver-owned body velocities).
                    if let Some(v) = world.get::<Velocity>(entity, self.velocity_id) {
                        let applied = self
                            .applied_velocity
                            .get(&entity)
                            .copied()
                            .unwrap_or_default();
                        let mut next = applied;
                        // Linear gets the same finite gate as angular: a
                        // NaN/inf gameplay value must never reach the solver.
                        if applied.linear != v.linear && v.linear.iter().all(|c| c.is_finite()) {
                            if let Some(body) = self.world.inner.bodies.get_mut(handle) {
                                body.set_linvel(Vec3::from_array(v.linear), true);
                            }
                            next.linear = v.linear;
                        }
                        // Angular drives the engine the same way; non-finite
                        // gameplay values are never pushed into the solver.
                        if applied.angular != v.angular && v.angular.iter().all(|c| c.is_finite()) {
                            if let Some(body) = self.world.inner.bodies.get_mut(handle) {
                                body.set_angvel(Vec3::from_array(v.angular), true);
                            }
                            next.angular = v.angular;
                        }
                        if next != applied {
                            self.applied_velocity.insert(entity, next);
                        }
                    }
                }
                _ => {
                    // Static/kinematic: Transform is authority, but skip the
                    // teleport when the body already matches (keeps fixed
                    // geometry out of the broad-phase update path).
                    if let Some(body) = self.world.inner.bodies.get_mut(handle) {
                        // Quaternion dot error is quadratic in the angle and
                        // rounds away small visible hinge rotations.
                        let rotation = body.rotation();
                        let rotated = !rotation.abs_diff_eq(t.rotation, 1e-6)
                            && !rotation.abs_diff_eq(-t.rotation, 1e-6);
                        let moved =
                            (t.position - body.translation()).length_squared() > 1e-12 || rotated;
                        if moved {
                            body.set_position(Pose::from_parts(t.position, t.rotation), true);
                        }
                    }
                }
            }
            self.sync_motion_override(entity, handle, &rb_desc, motion);
            return;
        }
        // Fresh creation: colliders come from `ArenaColliders` (multi-collider
        // body, each parts list resolved once here) or the POD `Collider`.
        let pod_collider = world.get::<PodCollider>(entity, self.pod_collider_id);
        let initial_vel = world.get::<Velocity>(entity, self.velocity_id);
        let motion_override = motion.map(|m| Self::sanitize_motion(&rb_desc, m));
        let rot = t.rotation.to_array();
        let ccd = rb_desc.body_type == BODY_TYPE_DYNAMIC && rb_desc.ccd_enabled != 0;
        let arena_resolved = arena
            .filter(|a| a.count > 0)
            .map(|a| (a, self.resolve_arena_colliders(&a, ccd)));
        let handle = match arena_resolved {
            Some((_arena, resolved)) if !resolved.is_empty() => self.insert_arena_body(
                entity,
                t.position.to_array(),
                [rot[0], rot[1], rot[2], rot[3]],
                &rb_desc,
                motion_override,
                &resolved,
            ),
            _ => {
                if arena_resolved.is_some() {
                    // A present-but-unusable arena must not silently kill the
                    // entity's collision: fall back to the ordinary path.
                    log::warn!(
                        "[physics] entity={entity:#x}: ArenaColliders has no valid entries, falling back to Collider"
                    );
                }
                let shape = pod_collider.as_ref().and_then(pod_shared_shape);
                let handle = self.insert_rigid_body(
                    entity,
                    t.position.to_array(),
                    [rot[0], rot[1], rot[2], rot[3]],
                    &rb_desc,
                    pod_collider.as_ref(),
                    shape,
                );
                // Motion override on the fresh body (no wake needed at
                // creation; the body is active).
                if let Some(ovr) = motion_override {
                    if let Some(body) = self.world.inner.bodies.get_mut(handle) {
                        body.set_gravity_scale(ovr.gravity_scale, false);
                        body.lock_rotations(ovr.lock_rotations != 0, false);
                    }
                }
                handle
            }
        };
        if let Some(ovr) = motion_override {
            self.applied_motion.insert(entity, ovr);
        }
        world.set(
            entity,
            self.phys_handle_id,
            PhysBodyHandle(PhysBodyHandle::encode(handle)),
        );
        // Initial velocities from `Velocity` if present (dynamic only).
        if rb_desc.body_type == BODY_TYPE_DYNAMIC {
            if let Some(v) = initial_vel {
                let mut applied = AppliedVelocity::default();
                if let Some(body) = self.world.inner.bodies.get_mut(handle) {
                    if v.linear.iter().all(|c| c.is_finite()) {
                        body.set_linvel(Vec3::from_array(v.linear), true);
                        applied.linear = v.linear;
                    }
                    if v.angular.iter().all(|c| c.is_finite()) {
                        body.set_angvel(Vec3::from_array(v.angular), true);
                        applied.angular = v.angular;
                    }
                }
                self.applied_velocity.insert(entity, applied);
            }
        }
    }

    /// Sync the [`RigidBodyMotion`] override against the applied cache: apply
    /// (and wake) on change, revert to the `RigidBody` baseline gravity and
    /// unlock rotation (and wake) when the component is gone.
    fn sync_motion_override(
        &mut self,
        entity: u64,
        handle: RigidBodyHandle,
        rb_desc: &RigidBody,
        motion: Option<RigidBodyMotion>,
    ) {
        let (gravity, locked) = match motion.map(|m| Self::sanitize_motion(rb_desc, m)) {
            Some(ovr) => {
                if self.applied_motion.get(&entity) == Some(&ovr) {
                    return;
                }
                self.applied_motion.insert(entity, ovr);
                (ovr.gravity_scale, ovr.lock_rotations != 0)
            }
            None => {
                if self.applied_motion.remove(&entity).is_none() {
                    return;
                }
                (Self::sane_gravity(rb_desc.gravity_scale), false)
            }
        };
        if let Some(body) = self.world.inner.bodies.get_mut(handle) {
            // Rapier's set_gravity_scale(..., true) clears the asleep flag but
            // not the sleep timer. The body can sleep again before integrating.
            body.wake_up(true);
            body.set_gravity_scale(gravity, false);
            body.lock_rotations(locked, false);
        }
    }

    /// Non-finite values must never reach the solver; the neutral fallback for
    /// a broken gravity scale is "no gravity".
    fn sane_gravity(v: f32) -> f32 {
        if v.is_finite() {
            v
        } else {
            0.0
        }
    }

    /// Validated [`RigidBodyMotion`]: gravity finite (non-finite → the
    /// `RigidBody` baseline), lock flag normalized to 0/1.
    fn sanitize_motion(rb_desc: &RigidBody, m: RigidBodyMotion) -> MotionOverride {
        MotionOverride {
            gravity_scale: if m.gravity_scale.is_finite() {
                m.gravity_scale
            } else {
                Self::sane_gravity(rb_desc.gravity_scale)
            },
            lock_rotations: u32::from(m.lock_rotations != 0),
        }
    }

    /// Resolve each valid [`ArenaColliders`] entry's parts list once into an
    /// owned shape. Invalid entries (no parts, unresolvable parts, beyond the
    /// 4-slot count) are skipped with a warning. The game keeps the shape/
    /// parts arena entries alive until its map is cleared — bodies own the
    /// resolved shapes.
    fn resolve_arena_colliders(
        &self,
        arena: &ArenaColliders,
        ccd: bool,
    ) -> Vec<(SharedShape, ArenaCollider)> {
        let count = (arena.count as usize).min(ARENA_COLLIDERS_MAX);
        let mut out = Vec::with_capacity(count);
        for entry in &arena.entries[..count] {
            if entry.parts == PARTS_HANDLE_INVALID {
                continue;
            }
            match self.build_shared_shape(entry.parts, ccd) {
                Some(shape) => out.push((shape, *entry)),
                None => log::warn!(
                    "[physics] arena collider: unresolvable parts {} (entry skipped)",
                    entry.parts
                ),
            }
        }
        out
    }

    /// Insert a rigid body with one independent collider per resolved arena
    /// entry (own groups, mass, contact skin). The body owns the resolved
    /// shapes; arena entries stay game-owned.
    fn insert_arena_body(
        &mut self,
        entity: u64,
        position: [f32; 3],
        rotation_xyzw: [f32; 4],
        rb_desc: &RigidBody,
        motion_override: Option<MotionOverride>,
        resolved: &[(SharedShape, ArenaCollider)],
    ) -> rapier3d::prelude::RigidBodyHandle {
        self.teardown_body(entity);
        let rot = Quat::from_xyzw(
            rotation_xyzw[0],
            rotation_xyzw[1],
            rotation_xyzw[2],
            rotation_xyzw[3],
        );
        let pose = Pose::from_parts(Vec3::from_array(position), rot);
        let (gravity, lock_rotations) = match motion_override {
            Some(ovr) => (ovr.gravity_scale, ovr.lock_rotations != 0),
            None => (Self::sane_gravity(rb_desc.gravity_scale), false),
        };
        let mut rb = match Self::body_type(rb_desc.body_type) {
            BodyType::Static => RigidBodyBuilder::fixed(),
            BodyType::Dynamic => RigidBodyBuilder::dynamic(),
            BodyType::Kinematic => RigidBodyBuilder::kinematic_position_based(),
        }
        .pose(pose)
        .gravity_scale(gravity)
        .linear_damping(rb_desc.linear_damping)
        .angular_damping(rb_desc.angular_damping)
        .can_sleep(rb_desc.can_sleep != 0);
        if rb_desc.ccd_enabled != 0 {
            rb = rb.ccd_enabled(true);
        }
        if lock_rotations {
            rb = rb.lock_rotations();
        }
        let handle = self.world.inner.insert_body(rb);
        for (shape, entry) in resolved {
            let groups = InteractionGroups {
                memberships: Group::from(entry.category_bits),
                filter: Group::from(entry.mask_bits),
                test_mode: InteractionTestMode::default(),
            };
            let mut cb = ColliderBuilder::new(shape.clone()).collision_groups(groups);
            // Unset fields fall back to the Rapier/engine defaults; invalid
            // gameplay input must degrade, never poison the solver.
            if entry.friction.is_finite() {
                cb = cb.friction(entry.friction);
            }
            if entry.restitution.is_finite() {
                let rule = match entry.restitution_combine {
                    restitution_combine::MIN => CoefficientCombineRule::Min,
                    restitution_combine::MULTIPLY => CoefficientCombineRule::Multiply,
                    restitution_combine::MAX => CoefficientCombineRule::Max,
                    restitution_combine::CLAMPED_SUM => CoefficientCombineRule::ClampedSum,
                    restitution_combine::GEOMETRIC_MEAN => CoefficientCombineRule::GeometricMean,
                    _ => CoefficientCombineRule::Average,
                };
                cb = cb
                    .restitution(entry.restitution)
                    .restitution_combine_rule(rule);
            }
            if entry.mass.is_finite() && entry.mass > 0.0 {
                cb = cb.mass(entry.mass);
            }
            if entry.contact_skin.is_finite() && entry.contact_skin > 0.0 {
                cb = cb.contact_skin(entry.contact_skin);
            }
            // Arena entries are never sensors, so the opt-in applies directly.
            if self.contact_opt_in.contains(&entity) {
                cb = cb
                    .active_events(ActiveEvents::CONTACT_FORCE_EVENTS)
                    .contact_force_event_threshold(0.0);
            }
            self.world.inner.insert_collider(cb, Some(handle));
        }
        self.register_body(entity, handle);
        self.apply_units_sleep_threshold(handle);
        handle
    }

    /// Bridge writeback pass for POD `RigidBody` entities (manual system, query
    /// `"RigidBody, TransformComponent"`). Dynamic bodies copy pose → `TransformView`
    /// and body linvel → `Velocity`.
    pub(crate) fn writeback_rigid_body(&mut self, world: &World, entity: u64) {
        let Some(rb_desc) = world.get::<RigidBody>(entity, self.rigid_body_id) else {
            return;
        };
        if rb_desc.body_type != BODY_TYPE_DYNAMIC {
            return;
        }
        let Some(&handle) = self.world.body_map.get(&entity) else {
            return;
        };
        let Some(body) = self.world.inner.bodies.get(handle) else {
            return;
        };
        let linvel = body.linvel();
        let angvel = body.angvel();
        if let Some(mut t) = world.get::<TransformView>(entity, self.transform_id) {
            // Skip the write when the body did not move (bit-identical while
            // asleep): avoids per-frame component churn for resting bodies.
            if t.position != body.translation() || t.rotation != *body.rotation() {
                t.position = body.translation();
                t.rotation = *body.rotation();
                world.set(entity, self.transform_id, t);
            }
        }
        let lin = [linvel.x, linvel.y, linvel.z];
        let ang = [angvel.x, angvel.y, angvel.z];
        if let Some(mut v) = world.get::<Velocity>(entity, self.velocity_id) {
            // Skip the write when the component already mirrors the solver
            // (bit-identical while resting): no component churn, and the body
            // is never touched here, so resting bodies stay asleep.
            if v.linear != lin || v.angular != ang {
                v.linear = lin;
                v.angular = ang;
                world.set(entity, self.velocity_id, v);
            }
        }
        // The component now mirrors the solver-owned velocities; record them
        // as the last-applied values so prepare does not treat the writeback
        // as a gameplay change and re-apply them over the next substeps.
        self.applied_velocity.insert(
            entity,
            AppliedVelocity {
                linear: lin,
                angular: ang,
            },
        );
    }

    /// Insert a Rapier rigid body from the bridge's POD descriptor path
    /// (`RigidBody` + optional `Collider` component). Returns the encoded
    /// Rapier handle for `PhysBodyHandle`.
    fn insert_rigid_body(
        &mut self,
        entity: u64,
        position: [f32; 3],
        rotation_xyzw: [f32; 4],
        rb_desc: &RigidBody,
        collider: Option<&PodCollider>,
        shape: Option<SharedShape>,
    ) -> rapier3d::prelude::RigidBodyHandle {
        self.teardown_body(entity);
        let rot = Quat::from_xyzw(
            rotation_xyzw[0],
            rotation_xyzw[1],
            rotation_xyzw[2],
            rotation_xyzw[3],
        );
        let pose = Pose::from_parts(Vec3::from_array(position), rot);
        let rb = match rb_desc.body_type {
            BODY_TYPE_DYNAMIC => RigidBodyBuilder::dynamic(),
            BODY_TYPE_KINEMATIC => RigidBodyBuilder::kinematic_position_based(),
            _ => RigidBodyBuilder::fixed(),
        }
        .pose(pose)
        .gravity_scale(rb_desc.gravity_scale)
        .linear_damping(rb_desc.linear_damping)
        .angular_damping(rb_desc.angular_damping)
        .can_sleep(rb_desc.can_sleep != 0);
        let rb = if rb_desc.ccd_enabled != 0 {
            rb.ccd_enabled(true)
        } else {
            rb
        };
        let Some(shape) = shape else {
            let handle = self.world.inner.insert_body(rb);
            self.register_body(entity, handle);
            self.apply_units_sleep_threshold(handle);
            log::info!("[physics] bridge body entity={entity:#x} handle={handle:?} (no collider)");
            return handle;
        };
        let Some(c) = collider else {
            let handle = self.world.inner.insert_body(rb);
            self.register_body(entity, handle);
            self.apply_units_sleep_threshold(handle);
            log::info!("[physics] bridge body entity={entity:#x} handle={handle:?} (no collider)");
            return handle;
        };
        let groups = InteractionGroups {
            memberships: Group::from(c.category_bits),
            filter: Group::from(c.mask_bits),
            test_mode: InteractionTestMode::default(),
        };
        let mut cb = ColliderBuilder::new(shape)
            .friction(c.friction)
            .restitution(c.restitution)
            .collision_groups(groups);
        if c.sensor != 0 {
            cb = cb.sensor(true);
        }
        if c.density > 0.0 {
            cb = cb.density(c.density);
        }
        if c.sensor == 0 && self.contact_opt_in.contains(&entity) {
            cb = cb
                .active_events(ActiveEvents::CONTACT_FORCE_EVENTS)
                .contact_force_event_threshold(0.0);
        }
        let (handle, _) = self.world.inner.insert(rb, cb);
        self.register_body(entity, handle);
        self.apply_units_sleep_threshold(handle);
        log::info!("[physics] bridge body entity={entity:#x} handle={handle:?}");
        handle
    }

    pub(crate) fn set_sync_system_ids(
        &mut self,
        rigid_body_prepare: u64,
        sync_in: u64,
        writeback_characters: u64,
        writeback_dynamics: u64,
        rigid_body_writeback: u64,
    ) {
        self.sys_rigid_body_prepare = rigid_body_prepare;
        self.sys_sync_in = sync_in;
        self.sys_writeback_characters = writeback_characters;
        self.sys_writeback_dynamics = writeback_dynamics;
        self.sys_rigid_body_writeback = rigid_body_writeback;
    }

    /// Query filter for the scene casts. An empty `excluded` list keeps the fast
    /// single-body path (direct `exclude_rigid_body`, no per-collider closure);
    /// otherwise a predicate skips every body whose ECS entity id is listed.
    /// Entity `0` (world/tile bodies) is never skipped, matching `exclude_entity: 0`.
    fn cast_query_filter<'a>(
        &'a self,
        exclude_entity: u64,
        excluded: &'a [u64],
        predicate: Option<
            &'a dyn Fn(rapier3d::geometry::ColliderHandle, &rapier3d::geometry::Collider) -> bool,
        >,
    ) -> QueryFilter<'a> {
        let mut filter = QueryFilter::default().groups(player_collision_groups());
        if excluded.is_empty() {
            // Fast old path: direct body-handle exclusion, no per-collider closure.
            if exclude_entity != 0 {
                if let Some(&rb) = self.world.body_map.get(&exclude_entity) {
                    filter = filter.exclude_rigid_body(rb);
                }
            }
        } else {
            // The caller owns the predicate closure (it borrows `self.body_entity`).
            filter.predicate = predicate;
        }
        filter
    }

    /// Predicate skipping every body whose ECS entity id is in `excluded`.
    /// Entity `0` (world/tile bodies) is never skipped, matching `exclude_entity: 0`.
    fn not_excluded_predicate<'a>(
        &'a self,
        excluded: &'a [u64],
    ) -> impl Fn(rapier3d::geometry::ColliderHandle, &rapier3d::geometry::Collider) -> bool + 'a
    {
        let body_entity = &self.body_entity;
        move |_, collider: &rapier3d::geometry::Collider| match collider.parent() {
            Some(parent) => match body_entity.get(&parent).copied().unwrap_or(0) {
                0 => true,
                entity => !excluded.contains(&entity),
            },
            None => true,
        }
    }

    /// Sweep all registered voxel volumes with a ray; return the closest hit.
    fn cast_ray_volumes(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        excluded: &[u64],
    ) -> Option<RayCastHit> {
        let mut best: Option<RayCastHit> = None;
        for (entity, VoxelBody { handles, .. }) in &self.voxel_entities {
            if excluded.contains(entity) {
                continue;
            }
            for &h in handles {
                let Some(vol) = self.voxel_shapes.get(shape_arena_index(h)) else {
                    continue;
                };
                if let Some(hit) =
                    super::voxel_query::cast_ray_volume(vol, origin, dir, max_dist, *entity)
                {
                    let better = match &best {
                        None => true,
                        Some(b) => hit.fraction < b.fraction,
                    };
                    if better {
                        best = Some(hit);
                    }
                }
            }
        }
        best
    }

    /// Sweep all registered voxel volumes with a swept AABB (capsule approx);
    /// return the closest hit.
    fn cast_capsule_volumes(
        &self,
        center: [f32; 3],
        half_height: f32,
        radius: f32,
        dir: [f32; 3],
        max_dist: f32,
        excluded: &[u64],
        mask: u32,
    ) -> Option<CapsuleCastHit> {
        let mut best: Option<CapsuleCastHit> = None;
        for (entity, body) in &self.voxel_entities {
            if body.category_bits & mask == 0 || excluded.contains(entity) {
                continue;
            }
            for &h in &body.handles {
                let Some(vol) = self.voxel_shapes.get(shape_arena_index(h)) else {
                    continue;
                };
                if let Some(hit) = super::voxel_query::cast_capsule_volume(
                    vol,
                    center,
                    half_height,
                    radius,
                    dir,
                    max_dist,
                    *entity,
                ) {
                    let better = match &best {
                        None => true,
                        Some(b) => hit.toi < b.toi,
                    };
                    if better {
                        best = Some(hit);
                    }
                }
            }
        }
        best
    }

    /// Shared core of [`PhysicsBackend::cast_capsule_masked`] /
    /// [`PhysicsBackend::cast_capsule_excluding`]: exactly one of
    /// `exclude_entity` (single-body fast path) / `excluded` (list) is active.
    fn cast_capsule_impl(
        &mut self,
        center: [f32; 3],
        half_height: f32,
        radius: f32,
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: u64,
        excluded: &[u64],
        mask: u32,
    ) -> Option<CapsuleCastHit> {
        let half_height = half_height.max(0.1);
        let radius = radius.max(0.1);
        let max_dist = max_dist.max(0.0);
        if max_dist < 1e-8 {
            return None;
        }
        let mut d = Vec3::from_array(dir);
        let dlen = d.length();
        if dlen < 1e-8 {
            return None;
        }
        d /= dlen;

        // Player sweep hull: a cylinder, not a capsule. HL-style pmove needs a
        // flat bottom to rest on step treads — a capsule's round bottom
        // tangent-lands on tread edges, reports slope-like corner normals and
        // reads as airborne. Same envelope as the old capsule: total height
        // 2 * (half_height + radius). Rapier cylinders are Y-aligned; the cast
        // pose rotates the shape onto world Z (the sweep direction stays
        // world-space). ABI keeps the `cast_capsule` name and parameters.
        let shape = SharedShape::cylinder(half_height + radius, radius);
        let pose = Pose::from_parts(
            Vec3::from_array(center),
            Quat::from_rotation_x(core::f32::consts::FRAC_PI_2),
        );
        let skip = self.not_excluded_predicate(excluded);
        let mut filter = self.cast_query_filter(
            exclude_entity,
            excluded,
            (!excluded.is_empty()).then_some(&skip),
        );
        // Filter before selecting the closest hit: an ignored object can
        // overlap the hull or sit directly in front of a solid wall.
        if let Some(groups) = &mut filter.groups {
            groups.filter &= Group::from(mask);
        }
        let queries = self.world.inner.query_pipeline_with_filter(filter);
        // Contact skin so slide casts don't leave the capsule embedded
        // (HL DIST_EPSILON / Rapier KCC offset). stop_at_penetration=false lets
        // shallow overlaps resolve instead of toi=0 forever.
        //
        // The skin is configurable via cvar `ph_capsule_skin` (default 0.5).
        // HL scale: 0.5 is a tiny fraction of a ~72-unit player. Voxel scale
        // (1 block = 1 unit): 0.5 is half a block — far too large, it makes
        // every ground trace report `start_solid` and floats the player ~1
        // unit above the floor. A voxel game sets a small skin (e.g. 0.02).
        let skin = self.capsule_skin.max(0.0);
        let opts = ShapeCastOptions {
            max_time_of_impact: max_dist,
            target_distance: skin,
            stop_at_penetration: false,
            compute_impact_geometry_on_penetration: true,
        };
        // QueryPipeline: normal1/witness1 = hit collider, world space.
        let rapier_hit = queries
            .cast_shape(&pose, d, shape.as_ref(), opts)
            .map(|(ch, hit)| {
                let toi = hit.time_of_impact;
                let start_solid =
                    matches!(hit.status, ShapeCastStatus::PenetratingOrWithinTargetDist);
                let n = hit.normal1;
                let point = hit.witness1;
                CapsuleCastHit {
                    toi,
                    normal: [n.x, n.y, n.z],
                    point: [point.x, point.y, point.z],
                    start_solid,
                    entity: self.entity_for_collider(ch),
                }
            });
        // Merge with voxel-volume hits (DDA, no Rapier).
        let voxel_hit = self.cast_capsule_volumes(
            center,
            half_height,
            radius,
            dir,
            max_dist,
            voxel_excluded!(exclude_entity, excluded),
            mask,
        );
        merge_capsule(rapier_hit, voxel_hit)
    }

    /// Shared core of [`PhysicsBackend::cast_ray`] /
    /// [`PhysicsBackend::cast_ray_excluding`].
    fn cast_ray_impl(
        &mut self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: u64,
        excluded: &[u64],
    ) -> Option<RayCastHit> {
        let max_dist = max_dist.max(0.0);
        if max_dist < 1e-8 {
            return None;
        }
        let mut d = Vec3::from_array(dir);
        let dlen = d.length();
        if dlen < 1e-8 {
            return None;
        }
        d /= dlen;

        let skip = self.not_excluded_predicate(excluded);
        let filter = self.cast_query_filter(
            exclude_entity,
            excluded,
            (!excluded.is_empty()).then_some(&skip),
        );
        let queries = self.world.inner.query_pipeline_with_filter(filter);
        let ray = Ray::new(Vec3::from_array(origin), d);
        let rapier_hit = queries
            .cast_ray_and_get_normal(&ray, max_dist, true)
            .map(|(ch, hit)| {
                let toi = hit.time_of_impact;
                let n = hit.normal;
                let point = ray.point_at(toi);
                RayCastHit {
                    fraction: if max_dist > 0.0 { toi / max_dist } else { 1.0 },
                    normal: [n.x, n.y, n.z],
                    point: [point.x, point.y, point.z],
                    entity: self.entity_for_collider(ch),
                }
            });
        // Merge with voxel-volume hits (DDA, no Rapier).
        let voxel_hit = self.cast_ray_volumes(
            origin,
            dir,
            max_dist,
            voxel_excluded!(exclude_entity, excluded),
        );
        merge_ray(rapier_hit, voxel_hit)
    }
}

/// Merge Rapier + voxel ray hits: keep the closer fraction.
fn merge_ray(a: Option<RayCastHit>, b: Option<RayCastHit>) -> Option<RayCastHit> {
    match (a, b) {
        (Some(x), Some(y)) => Some(if x.fraction <= y.fraction { x } else { y }),
        (x, y) => x.or(y),
    }
}

/// Merge Rapier + voxel capsule hits: keep the smaller toi; `start_solid` wins.
fn merge_capsule(a: Option<CapsuleCastHit>, b: Option<CapsuleCastHit>) -> Option<CapsuleCastHit> {
    match (a, b) {
        (Some(x), Some(y)) => {
            if x.start_solid || y.start_solid {
                let mut z = if x.toi <= y.toi { x } else { y };
                z.start_solid = true;
                Some(z)
            } else {
                Some(if x.toi <= y.toi { x } else { y })
            }
        }
        (x, y) => x.or(y),
    }
}

impl Default for RapierPhysicsBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicsBackend for RapierPhysicsBackend {
    fn init(&mut self) -> bool {
        true
    }

    fn set_units(&mut self, units: PhysicsUnits) {
        if units == self.units {
            return;
        }
        if (units.gravity - self.units.gravity).abs() > f32::EPSILON {
            self.world.inner.gravity = Vec3::new(0.0, 0.0, -units.gravity);
        }
        let length_unit_changed = (units.length_unit - self.units.length_unit).abs() > f32::EPSILON;
        if length_unit_changed {
            self.world.inner.integration_parameters.length_unit = units.length_unit;
        }
        if units.solver_iterations != self.units.solver_iterations {
            self.world
                .inner
                .integration_parameters
                .num_solver_iterations = units.solver_iterations;
        }
        if units.stabilization_iterations != self.units.stabilization_iterations {
            self.world
                .inner
                .integration_parameters
                .num_internal_stabilization_iterations = units.stabilization_iterations;
        }
        if (units.contact_natural_frequency - self.units.contact_natural_frequency).abs()
            > f32::EPSILON
            || (units.contact_damping_ratio - self.units.contact_damping_ratio).abs() > f32::EPSILON
        {
            self.world.inner.integration_parameters.contact_softness = SpringCoefficients::new(
                units.contact_natural_frequency,
                units.contact_damping_ratio,
            );
        }
        if (units.static_contact_natural_frequency - self.units.static_contact_natural_frequency)
            .abs()
            > f32::EPSILON
            || (units.static_contact_damping_ratio - self.units.static_contact_damping_ratio).abs()
                > f32::EPSILON
        {
            self.world
                .inner
                .integration_parameters
                .static_contact_softness = SpringCoefficients::new(
                units.static_contact_natural_frequency,
                units.static_contact_damping_ratio,
            );
        }
        // The three length-scaled tolerances live normalized in Rapier: a set
        // cvar (engine units) divides by length_unit, a length_unit change
        // re-scales values that were set in engine units, and the 0 sentinel
        // re-resolves to Rapier's own normalized default every time.
        let allowed_error_changed =
            (units.allowed_linear_error - self.units.allowed_linear_error).abs() > f32::EPSILON;
        if allowed_error_changed || (length_unit_changed && units.allowed_linear_error > 0.0) {
            self.world
                .inner
                .integration_parameters
                .normalized_allowed_linear_error = units.normalized_allowed_linear_error();
        }
        let correction_speed_changed = (units.max_penetration_correction_speed
            - self.units.max_penetration_correction_speed)
            .abs()
            > f32::EPSILON;
        if correction_speed_changed
            || (length_unit_changed && units.max_penetration_correction_speed > 0.0)
        {
            self.world
                .inner
                .integration_parameters
                .normalized_max_corrective_velocity = units.normalized_max_corrective_velocity();
        }
        let prediction_changed =
            (units.prediction_distance - self.units.prediction_distance).abs() > f32::EPSILON;
        if prediction_changed || (length_unit_changed && units.prediction_distance > 0.0) {
            self.world
                .inner
                .integration_parameters
                .normalized_prediction_distance = units.normalized_prediction_distance();
        }
        let threshold_changed =
            (units.sleep_threshold - self.units.sleep_threshold).abs() > f32::EPSILON;
        if threshold_changed || length_unit_changed {
            self.reapply_sleep_thresholds();
        }
        self.units = units;
    }

    fn awake_bodies(&self) -> (usize, usize, f32, f32) {
        // Cheap full walk (~hundreds of bodies): only read by the throttled
        // `sv_thread_profile` tick log. Fixed bodies always report asleep.
        let mut awake = 0;
        let mut total = 0;
        let mut max_linvel = 0.0f32;
        let mut max_angvel = 0.0f32;
        for (_, body) in self.world.inner.bodies.iter() {
            total += 1;
            if body.is_sleeping() {
                continue;
            }
            awake += 1;
            if body.is_dynamic() {
                let lv = body.linvel().length();
                let av = body.angvel().length();
                max_linvel = max_linvel.max(lv);
                max_angvel = max_angvel.max(av);
            }
        }
        (awake, total, max_linvel, max_angvel)
    }

    fn stats_snapshot(&self) -> PhysicsStats {
        let profile = self.world.last_profile();
        // Every creation path registers in `body_map` (tiles under entity 0),
        // so walking it gives the same awake/total as `awake_bodies` plus the
        // entity ids the infobox rows need. Fixed bodies never report awake.
        let mut awake = 0usize;
        let mut total = 0usize;
        let mut moving: Vec<PhysicsBodyStat> = Vec::new();
        for (&entity, &handle) in &self.world.body_map {
            let Some(body) = self.world.inner.bodies.get(handle) else {
                continue;
            };
            total += 1;
            if body.is_sleeping() || !body.is_dynamic() {
                continue;
            }
            awake += 1;
            let z = body.translation().z;
            moving.push(PhysicsBodyStat {
                entity,
                lin_speed: body.linvel().length(),
                ang_speed: body.angvel().length(),
                z,
            });
        }
        // Full sort of the awake set (usually small) beats a partial selection
        // in clarity at this scale; the output is capped infobox rows anyway.
        moving.sort_by(|a, b| {
            b.lin_speed
                .partial_cmp(&a.lin_speed)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        moving.truncate(PHYS_STATS_TOP_BODIES);
        PhysicsStats {
            awake_bodies: awake,
            total_bodies: total,
            broad_phase_ms: profile.broad_phase_ms,
            narrow_phase_ms: profile.narrow_phase_ms,
            solver_ms: profile.solver_ms,
            total_ms: profile.total_ms,
            top_bodies: moving,
        }
    }

    fn shutdown(&mut self) {
        let ents: Vec<u64> = self.characters.keys().copied().collect();
        for e in ents {
            self.remove_character(e);
        }
        self.shapes.clear();
        self.voxel_shapes.clear();
        self.voxel_entities.clear();
        self.applied_velocity.clear();
        self.applied_motion.clear();
        self.parts.clear();
        self.world.body_map.clear();
        self.world.tile_body_map.clear();
        self.world.vehicle_map.clear();
        self.body_entity.clear();
        self.contact_opt_in.clear();
        self.contact_pairs.clear();
        self.attached = false;
    }

    fn create_shape(&mut self, abi: &[u8]) -> ShapeHandle {
        match decode_shape(abi) {
            Some(ShapeGeom::VoxelVolume { origin, solid }) => tag_voxel_shape_handle(
                self.voxel_shapes
                    .insert(super::voxel_query::VoxelVolume { origin, solid }),
            ),
            Some(geom) => self.shapes.insert(geom),
            None => {
                log::warn!("[physics] create_shape: bad ABI ({} bytes)", abi.len());
                SHAPE_HANDLE_INVALID
            }
        }
    }

    fn destroy_shape(&mut self, handle: ShapeHandle) {
        if handle & VOXEL_HANDLE_FLAG != 0 {
            let _ = self.voxel_shapes.remove(shape_arena_index(handle));
        } else {
            let _ = self.shapes.remove(handle);
        }
    }

    fn create_parts(&mut self, parts: &[ColliderPart]) -> PartsHandle {
        if parts.is_empty() {
            return PARTS_HANDLE_INVALID;
        }
        self.parts.insert(parts.to_vec())
    }

    fn destroy_parts(&mut self, handle: PartsHandle) {
        let _ = self.parts.remove(handle);
    }

    fn debug_shape(&self, handle: ShapeHandle) -> Option<ShapeGeom> {
        self.shapes.get(handle).cloned()
    }

    fn debug_parts(&self, handle: PartsHandle) -> Option<Vec<ColliderPart>> {
        self.parts.get(handle).cloned()
    }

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
        self.cast_capsule_impl(
            center,
            half_height,
            radius,
            dir,
            max_dist,
            exclude_entity,
            &[],
            mask,
        )
    }

    fn cast_capsule_excluding(
        &mut self,
        center: [f32; 3],
        half_height: f32,
        radius: f32,
        dir: [f32; 3],
        max_dist: f32,
        excluded: &[u64],
    ) -> Option<CapsuleCastHit> {
        self.cast_capsule_impl(
            center,
            half_height,
            radius,
            dir,
            max_dist,
            0,
            excluded,
            u32::MAX,
        )
    }

    fn cast_ray(
        &mut self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: u64,
    ) -> Option<RayCastHit> {
        self.cast_ray_impl(origin, dir, max_dist, exclude_entity, &[])
    }

    fn cast_ray_excluding(
        &mut self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        excluded: &[u64],
    ) -> Option<RayCastHit> {
        self.cast_ray_impl(origin, dir, max_dist, 0, excluded)
    }

    fn upsert_body(
        &mut self,
        entity: u64,
        position: [f32; 3],
        rotation_xyzw: [f32; 4],
        collider: &Collider,
    ) {
        let voxel_only = self.is_voxel_only(collider.parts);
        if !voxel_only && self.has_voxel_part(collider.parts) {
            // Mixed Rapier + voxel parts aren't supported; drop any DDA
            // registration left over from a previous voxel-only upsert.
            self.voxel_entities.remove(&entity);
            log::warn!(
                "[physics] upsert_body entity={entity:#x}: mixed voxel + non-voxel parts unsupported, skipping"
            );
            self.teardown_body(entity);
            return;
        }
        if voxel_only {
            // Voxel-volume-only colliders: registered for the DDA sweeps in
            // `cast_ray`/`cast_capsule` AND backed by a real static Rapier body
            // (parry `Voxels`) inserted through the generic pipeline below, so
            // dynamic bodies get contact physics against terrain. The body is
            // rebuilt on every OnSet (chunk bitset rebuild on block change);
            // `insert_body` destroys the previous body first.
            let parts = self.parts.get(collider.parts).cloned().unwrap_or_default();
            let handles: Vec<ShapeHandle> = parts.iter().map(|p| p.shape).collect();
            self.voxel_entities.insert(
                entity,
                VoxelBody {
                    handles,
                    category_bits: collider.category_bits,
                },
            );
            // Invariant (game-side): a voxel collider's `TransformComponent`
            // position equals its `VoxelVolume` origin and its rotation — like
            // every part's local pose — is identity. This pins the parry grid
            // onto the DDA grid (see `voxels_shape`); no runtime fallback.
            if let Some(vol) = self
                .voxel_entities
                .get(&entity)
                .and_then(|body| body.handles.first())
                .and_then(|h| self.voxel_shapes.get(shape_arena_index(*h)))
            {
                let origin = Vec3::new(
                    vol.origin[0] as f32,
                    vol.origin[1] as f32,
                    vol.origin[2] as f32,
                );
                debug_assert!(
                    (Vec3::from_array(position) - origin).length() < VOXEL_POSE_EPSILON,
                    "voxel collider invariant violated: entity position {position:?} != volume origin {origin:?}"
                );
                let rot = Quat::from_xyzw(
                    rotation_xyzw[0],
                    rotation_xyzw[1],
                    rotation_xyzw[2],
                    rotation_xyzw[3],
                );
                debug_assert!(
                    rot.dot(Quat::IDENTITY).abs() > 1.0 - VOXEL_POSE_EPSILON,
                    "voxel collider invariant violated: entity rotation must be identity, got {rotation_xyzw:?}"
                );
                for p in &parts {
                    debug_assert!(
                        p.local_pos.iter().all(|v| v.abs() < VOXEL_POSE_EPSILON)
                            && Quat::from_xyzw(
                                p.local_rot[0],
                                p.local_rot[1],
                                p.local_rot[2],
                                p.local_rot[3],
                            )
                            .dot(Quat::IDENTITY)
                            .abs()
                                > 1.0 - VOXEL_POSE_EPSILON,
                        "voxel collider invariant violated: part local pose must be identity, got {p:?}"
                    );
                }
                // An all-air chunk is a legitimate streaming state (sky columns
                // above the generated stack), not invalid input: register it for
                // DDA but skip the contact body — same outcome as the pre-unify
                // special path, without the generic empty-parts warning. A chunk
                // edited from solid to all-air must drop its previous body.
                if vol.solid.iter().all(|b| *b == 0) {
                    self.teardown_body(entity);
                    return;
                }
            }
        } else {
            self.voxel_entities.remove(&entity);
        }
        let Some(shape) = self.build_shared_shape(collider.parts, false) else {
            log::warn!(
                "[physics] upsert_body entity={entity:#x}: empty/invalid parts={}",
                collider.parts
            );
            self.teardown_body(entity);
            return;
        };
        self.insert_body(entity, position, rotation_xyzw, collider, shape);
    }

    fn remove_body(&mut self, entity: u64) {
        if self.characters.contains_key(&entity) {
            self.remove_character(entity);
            return;
        }
        // Deregister DDA volumes (absent for non-voxel entities), then destroy
        // the regular Rapier body: voxel entities live in `body_map` like every
        // other collider, and `destroy_body` is a safe no-op when the entity
        // has none.
        self.voxel_entities.remove(&entity);
        self.teardown_body(entity);
    }

    fn set_body_transform(&mut self, entity: u64, position: [f32; 3], rotation_xyzw: [f32; 4]) {
        let Some(&handle) = self.world.body_map.get(&entity) else {
            return;
        };
        let Some(rb) = self.world.inner.bodies.get_mut(handle) else {
            return;
        };
        let rot = Quat::from_xyzw(
            rotation_xyzw[0],
            rotation_xyzw[1],
            rotation_xyzw[2],
            rotation_xyzw[3],
        );
        rb.set_position(Pose::from_parts(Vec3::from_array(position), rot), true);
    }

    fn set_body_linvel(&mut self, entity: u64, linvel: [f32; 3]) {
        if self.voxel_entities.contains_key(&entity) || self.characters.contains_key(&entity) {
            return;
        }
        let Some(&handle) = self.world.body_map.get(&entity) else {
            return;
        };
        let Some(rb) = self.world.inner.bodies.get_mut(handle) else {
            return;
        };
        if !rb.is_dynamic() {
            return;
        }
        rb.set_linvel(Vec3::from_array(linvel), true);
    }

    fn prepare(&mut self, world: &World, dt: f32) {
        // Create missing bridge bodies first so sync/step see them
        // (`PhysicsRigidBodyPrepare`, query "RigidBody, TransformComponent").
        if self.sys_rigid_body_prepare != 0 {
            world.run_system(self.sys_rigid_body_prepare, 0.0);
        }
        if self.sys_sync_in != 0 {
            world.run_system(self.sys_sync_in, dt.max(0.0));
        }
    }

    fn step(&mut self, dt: f32) {
        self.world.step(dt);
        let quarantine = self.world.inner.quarantine();
        for handle in quarantine.bodies() {
            let body = &self.world.inner.bodies[*handle];
            let entity = self.body_entity.get(handle);
            log::error!(
                target: "physics",
                "non-finite body quarantined: entity={entity:?} handle={handle:?} \
                 type={:?} dt={dt} last_pose={:?} input={:?}",
                body.body_type(),
                body.position(),
                entity
                    .and_then(|id| self.applied_velocity.get(id))
                    .map(|v| (v.linear, v.angular)),
            );
        }
        for handle in quarantine.colliders() {
            log::error!(target: "physics", "non-finite collider quarantined: {handle:?}");
        }
    }

    fn writeback(&mut self, world: &World) {
        if self.sys_writeback_characters != 0 {
            world.run_system(self.sys_writeback_characters, 0.0);
        }
        if self.sys_writeback_dynamics != 0 {
            world.run_system(self.sys_writeback_dynamics, 0.0);
        }
        if self.sys_rigid_body_writeback != 0 {
            world.run_system(self.sys_rigid_body_writeback, 0.0);
        }
    }

    /// Fixed-timestep loop decoupled from the server tick rate: physics runs
    /// in 1/60 s steps (the server ticks at 20 TPS → 3 substeps per tick), so
    /// solver quality and CCD behave like a real-time simulation instead of
    /// integrating 50 ms chunks. Writeback runs once per server frame with the
    /// final state. The accumulator is clamped so a hitch cannot trigger a
    /// spiral of death (leftover time beyond MAX_SUBSTEPS is dropped).
    fn advance(&mut self, world: &World, dt: f32) {
        const FIXED_DT: f32 = 1.0 / 60.0;
        const MAX_SUBSTEPS: u32 = 5;

        // The pair buffer is per server tick: drop anything a caller left
        // undrained last tick so a missed pop cannot carry contacts across
        // ticks (the Rapier event channel is drained fully below regardless).
        self.contact_pairs.clear();
        // Prune opt-ins whose ECS entity is gone for good. A body rebuild
        // keeps the entity alive, so temporary removals survive; only final
        // despawns are dropped — no explicit game opt-out required.
        self.prune_dead_opt_ins(world);

        self.step_accumulator += dt;
        let max_acc = FIXED_DT * MAX_SUBSTEPS as f32;
        if self.step_accumulator > max_acc {
            self.step_accumulator = max_acc;
        }
        while self.step_accumulator >= FIXED_DT {
            self.prepare(world, FIXED_DT);
            self.step(FIXED_DT);
            self.step_accumulator -= FIXED_DT;
        }
        // Aggregate this tick's contact-force events once, after the substeps,
        // so multiple substeps collapse into one pair per unordered entity pair.
        self.collect_contact_events();
        self.writeback(world);
    }

    fn attach_ecs(&mut self, world: &World) {
        if self.attached {
            return;
        }
        self.world_view = world as *const World;
        // Legacy ABI collider: flecs component renamed "Collider" → "PhysCollider"
        // (Rust type `abi::Collider` is unchanged). Registered by raw descriptor
        // so the flecs name does not follow the Rust type name.
        self.collider_id = world.component_init_raw(&ComponentDescriptor {
            name: "PhysCollider".to_string(),
            size: std::mem::size_of::<Collider>(),
            align: std::mem::align_of::<Collider>(),
            prefab_apply_user: std::ptr::null_mut(),
            prefab_apply: None,
            inspect_schema_cbor: Vec::new(),
            inspect_dump_user: std::ptr::null_mut(),
            inspect_dump_native: None,
            inspect_dump_ffi: None,
            layout_meta: Vec::new(),
        });
        self.char_id = world.component_init::<CharacterController>();
        // POD bridge components (the prefab-facing contract types).
        self.rigid_body_id = world.component_init::<RigidBody>();
        self.pod_collider_id = world.component_init::<PodCollider>();
        self.velocity_id = world.component_init::<Velocity>();
        self.phys_handle_id = world.component_init::<PhysBodyHandle>();
        self.arena_colliders_id = world.component_init::<ArenaColliders>();
        self.motion_id = world.component_init::<RigidBodyMotion>();
        // Transform: layout-compatible raw registration (no engine-common dep).
        self.transform_id = world.component_init_raw(&ComponentDescriptor {
            name: "TransformComponent".to_string(),
            size: std::mem::size_of::<TransformView>(),
            align: std::mem::align_of::<TransformView>(),
            prefab_apply_user: std::ptr::null_mut(),
            prefab_apply: None,
            inspect_schema_cbor: Vec::new(),
            inspect_dump_user: std::ptr::null_mut(),
            inspect_dump_native: None,
            inspect_dump_ffi: None,
            layout_meta: Vec::new(),
        });

        let self_ptr = self as *mut RapierPhysicsBackend as *mut c_void;
        let on_collider_set = observer_collider_set as deerpunk_engine_world::EcsCallback;
        let on_collider_rm = observer_collider_remove as deerpunk_engine_world::EcsCallback;
        let on_char_set = observer_character_set as deerpunk_engine_world::EcsCallback;
        let on_char_rm = observer_character_remove as deerpunk_engine_world::EcsCallback;
        let on_rigid_body_rm = observer_rigid_body_remove as deerpunk_engine_world::EcsCallback;
        // OnSet/OnRemove on the legacy ABI collider (flecs name "PhysCollider").
        if world
            .register_observer(
                "PhysCollider",
                &[deerpunk_engine_world::WatchEvent::OnSet],
                self_ptr,
                on_collider_set,
            )
            .is_err()
        {
            log::error!("[physics] OnSet PhysCollider observer failed");
        }
        if world
            .register_observer(
                "PhysCollider",
                &[deerpunk_engine_world::WatchEvent::OnRemove],
                self_ptr,
                on_collider_rm,
            )
            .is_err()
        {
            log::error!("[physics] OnRemove PhysCollider observer failed");
        }
        // OnAdd runs before Flecs copies the value into the new component slot.
        // Only OnSet may read the authored radius and half-height.
        if world
            .register_observer(
                "CharacterController",
                &[deerpunk_engine_world::WatchEvent::OnSet],
                self_ptr,
                on_char_set,
            )
            .is_err()
        {
            log::error!("[physics] OnSet CharacterController observer failed");
        }
        if world
            .register_observer(
                "CharacterController",
                &[deerpunk_engine_world::WatchEvent::OnRemove],
                self_ptr,
                on_char_rm,
            )
            .is_err()
        {
            log::error!("[physics] OnRemove CharacterController observer failed");
        }
        // Removal observers are safe: OnRemove on "RigidBody" destroys the
        // body and clears `PhysBodyHandle`. No OnSet observer — prefab appliers
        // set components in arbitrary order, so body creation happens in the
        // PhysicsRigidBodyPrepare pass (see ecs_sync.rs / prepare).
        if world
            .register_observer(
                "RigidBody",
                &[deerpunk_engine_world::WatchEvent::OnRemove],
                self_ptr,
                on_rigid_body_rm,
            )
            .is_err()
        {
            log::error!("[physics] OnRemove RigidBody observer failed");
        }

        self.attached = true;
        super::ecs_sync::register_sync_systems(self, world);
    }

    fn set_capsule_skin(&mut self, skin: f32) {
        self.capsule_skin = skin;
    }

    fn set_contact_events(&mut self, entity: u64, enabled: bool) {
        if enabled {
            self.contact_opt_in.insert(entity);
        } else {
            self.contact_opt_in.remove(&entity);
            // Dropping interest also drops any pairs already buffered for it.
            self.contact_pairs
                .retain(|(a, b), _| *a != entity && *b != entity);
        }
        self.apply_contact_events_to_body(entity);
    }

    fn pop_contacts(&mut self, out: &mut [PhysContactPair]) -> usize {
        let mut written = 0;
        // `retain` visits every pair; keep the ones that don't fit in `out`.
        self.contact_pairs.retain(|&(a, b), force| {
            if written < out.len() {
                out[written] = PhysContactPair {
                    entity_a: a,
                    entity_b: b,
                    force: *force,
                };
                written += 1;
                false
            } else {
                true
            }
        });
        written
    }
}

extern "C-unwind" fn observer_collider_set(
    entities: *const deerpunk_engine_world::EntityId,
    count: u32,
    _dt: f32,
    ctx: *mut c_void,
) {
    if entities.is_null() || ctx.is_null() || count == 0 {
        return;
    }
    let backend = unsafe { &mut *(ctx as *mut RapierPhysicsBackend) };
    if backend.world_view.is_null() {
        return;
    }
    let world = unsafe { &*backend.world_view };
    for i in 0..count as usize {
        let e = unsafe { *entities.add(i) };
        let Some(c) = world.get::<Collider>(e, backend.collider_id) else {
            continue;
        };
        let t_ptr = world.get_raw(e, backend.transform_id);
        if t_ptr.is_null() {
            log::warn!("[physics] PhysCollider OnSet entity={e:#x}: no Transform");
            continue;
        }
        let t = unsafe { &*(t_ptr as *const TransformView) };
        let rot = t.rotation.to_array();
        backend.upsert_body(
            e,
            t.position.to_array(),
            [rot[0], rot[1], rot[2], rot[3]],
            &c,
        );
    }
}

extern "C-unwind" fn observer_collider_remove(
    entities: *const deerpunk_engine_world::EntityId,
    count: u32,
    _dt: f32,
    ctx: *mut c_void,
) {
    if entities.is_null() || ctx.is_null() || count == 0 {
        return;
    }
    let backend = unsafe { &mut *(ctx as *mut RapierPhysicsBackend) };
    for i in 0..count as usize {
        let e = unsafe { *entities.add(i) };
        backend.remove_body(e);
    }
}

extern "C-unwind" fn observer_character_set(
    entities: *const deerpunk_engine_world::EntityId,
    count: u32,
    _dt: f32,
    ctx: *mut c_void,
) {
    if entities.is_null() || ctx.is_null() || count == 0 {
        return;
    }
    let backend = unsafe { &mut *(ctx as *mut RapierPhysicsBackend) };
    if backend.world_view.is_null() {
        return;
    }
    let world = unsafe { &*backend.world_view };
    for i in 0..count as usize {
        let e = unsafe { *entities.add(i) };
        let Some(c) = world.get::<CharacterController>(e, backend.char_id) else {
            continue;
        };
        if let Some(t) = world.get::<TransformView>(e, backend.transform_id) {
            backend.upsert_character(e, t.position.to_array(), &c);
        }
    }
}

extern "C-unwind" fn observer_character_remove(
    entities: *const deerpunk_engine_world::EntityId,
    count: u32,
    _dt: f32,
    ctx: *mut c_void,
) {
    if entities.is_null() || ctx.is_null() || count == 0 {
        return;
    }
    let backend = unsafe { &mut *(ctx as *mut RapierPhysicsBackend) };
    for i in 0..count as usize {
        let e = unsafe { *entities.add(i) };
        backend.remove_character(e);
    }
}

/// Rapier geometry straight from the POD [`PodCollider`] shapes array (no
/// shape/parts arena round-trip: the descriptor stores the params inline).
fn pod_shared_shape(c: &PodCollider) -> Option<SharedShape> {
    if c.shape_count == 0 {
        return None;
    }
    let mut parts: Vec<(Pose, SharedShape)> = Vec::new();
    for desc in c.shapes.iter().take(c.shape_count as usize) {
        let shape = match desc.kind {
            SHAPE_DESC_KIND_BOX => Some(SharedShape::cuboid(
                desc.params[0],
                desc.params[1],
                desc.params[2],
            )),
            SHAPE_DESC_KIND_BALL => Some(SharedShape::ball(desc.params[0])),
            SHAPE_DESC_KIND_CAPSULE => Some(SharedShape::capsule_z(desc.params[0], desc.params[1])),
            other => {
                log::warn!("[physics] unknown POD collider shape kind {other}");
                None
            }
        };
        if let Some(shape) = shape {
            parts.push((
                Pose::from_parts(Vec3::from_array(desc.local_pos), Quat::IDENTITY),
                shape,
            ));
        }
    }
    match parts.len() {
        0 => None,
        1 => {
            let (pose, shape) = parts.pop().unwrap();
            if pose.translation == Vec3::ZERO && pose.rotation == Quat::IDENTITY {
                Some(shape)
            } else {
                Some(SharedShape::compound(vec![(pose, shape)]))
            }
        }
        _ => Some(SharedShape::compound(parts)),
    }
}

extern "C-unwind" fn observer_rigid_body_remove(
    entities: *const deerpunk_engine_world::EntityId,
    count: u32,
    _dt: f32,
    ctx: *mut c_void,
) {
    if entities.is_null() || ctx.is_null() || count == 0 {
        return;
    }
    let backend = unsafe { &mut *(ctx as *mut RapierPhysicsBackend) };
    if backend.world_view.is_null() {
        return;
    }
    let world = unsafe { &*backend.world_view };
    for i in 0..count as usize {
        let e = unsafe { *entities.add(i) };
        backend.remove_body(e);
        backend.applied_velocity.remove(&e);
        backend.applied_motion.remove(&e);
        // PhysBodyHandle is removed together with the body.
        world.remove(e, backend.phys_handle_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::{
        encode_shape_ball, encode_shape_box, encode_shape_voxel_volume, ColliderPart,
        COLLIDER_FLAG_SENSOR, VOXEL_VOLUME_BITSET_BYTES, VOXEL_VOLUME_SIZE,
    };

    const ENTITY: u64 = 0xA11CE;
    const ORIGIN: [i32; 3] = [100, 200, -50];

    #[test]
    fn epa_recovers_touching_boxes_after_edge_collapse() {
        use rapier3d::parry::query::epa::EPA;
        use rapier3d::parry::query::gjk::{CsoPoint, VoronoiSimplex};
        use rapier3d::parry::shape::Cuboid;

        let shape = Cuboid::new(Vec3::ONE);
        let pose = Pose::translation(2.0, 0.0, 0.0);
        let mut simplex = VoronoiSimplex::new();
        simplex.reset(CsoPoint::from_shapes(&pose, &shape, &shape, Vec3::X));
        assert!(simplex.add_point(CsoPoint::from_shapes(&pose, &shape, &shape, -Vec3::X)));
        // Moving the origin can round two distinct support points to the same location.
        simplex.modify_pnts(&|p| {
            p.translate_mut(Vec3::X * 1.0e9);
            p.translate_mut(-Vec3::X * 1.0e9);
        });
        let mut epa = EPA::new();
        let (a, b, normal) = epa.closest_points(&pose, &shape, &shape, &simplex).unwrap();
        assert!((a - b).length() < 1.0e-4);
        assert!(normal.x > 0.99, "expected a contact on the +X face: {normal:?}");

        // An edge whose squared length overflows cannot yield a basis.
        simplex.reset(CsoPoint::single_point(Vec3::X * 1.0e20));
        assert!(simplex.add_point(CsoPoint::single_point(-Vec3::X * 1.0e20)));
        assert!(epa.closest_points(&pose, &shape, &shape, &simplex).is_none());
    }

    /// Bitset with `i = x + y*S + z*S*S` (LSB-first in `solid[i >> 3]`), same
    /// encoding the game's `voxel_solid_bitset` produces.
    fn solid_bitset(cells: &[[usize; 3]]) -> Box<[u8; VOXEL_VOLUME_BITSET_BYTES]> {
        let mut bits = [0u8; VOXEL_VOLUME_BITSET_BYTES];
        for &[x, y, z] in cells {
            let i = x + y * VOXEL_VOLUME_SIZE + z * VOXEL_VOLUME_SIZE * VOXEL_VOLUME_SIZE;
            bits[i >> 3] |= 1 << (i & 7);
        }
        Box::new(bits)
    }

    /// One solid cell at (5,5,0) in a chunk at `ORIGIN`: its top face sits at
    /// `z = ORIGIN.z + 1`, so a downward ray from 5 units above must hit it.
    fn upsert_floor_chunk(backend: &mut RapierPhysicsBackend, entity: u64) {
        let abi = encode_shape_voxel_volume(ORIGIN, &solid_bitset(&[[5, 5, 0]]));
        let shape = backend.create_shape(&abi);
        let parts = backend.create_parts(&[ColliderPart::identity(shape)]);
        let collider = Collider::static_parts(parts, 1, 0xFFFF);
        backend.upsert_body(
            entity,
            [ORIGIN[0] as f32, ORIGIN[1] as f32, ORIGIN[2] as f32],
            [0.0, 0.0, 0.0, 1.0],
            &collider,
        );
    }

    #[test]
    fn voxel_upsert_creates_static_body_in_body_map() {
        let mut backend = RapierPhysicsBackend::new();
        upsert_floor_chunk(&mut backend, ENTITY);

        // Native pipeline: the body lands in `body_map` like every other
        // collider, is static/fixed, and its collider carries a `Voxels` shape.
        let &handle = backend.world.body_map.get(&ENTITY).expect("body_map entry");
        let rb = backend.world.inner.bodies.get(handle).unwrap();
        assert!(rb.is_fixed(), "voxel body must be fixed/static");
        let ch = rb.colliders()[0];
        assert!(
            matches!(
                backend
                    .world
                    .inner
                    .colliders
                    .get(ch)
                    .unwrap()
                    .shape()
                    .shape_type(),
                rapier3d::parry::shape::ShapeType::Voxels
            ),
            "voxel body collider must carry a parry Voxels shape"
        );

        // Rapier-side ray attribution resolves the chunk entity via body_map.
        assert_eq!(backend.entity_for_collider(ch), ENTITY);

        // DDA registration is intact (cast_ray merges Rapier + DDA hits).
        assert!(backend.voxel_entities.contains_key(&ENTITY));
        let hit = backend
            .cast_ray(
                [
                    ORIGIN[0] as f32 + 5.5,
                    ORIGIN[1] as f32 + 5.5,
                    ORIGIN[2] as f32 + 5.0,
                ],
                [0.0, 0.0, -1.0],
                10.0,
                0,
            )
            .expect("ray must hit the voxel floor");
        assert_eq!(hit.entity, ENTITY);
        assert!(
            (hit.point[2] - (ORIGIN[2] as f32 + 1.0)).abs() < 1e-3,
            "hit at the solid cell top face, got {:?}",
            hit.point
        );
    }

    #[test]
    fn voxel_reupsert_replaces_body_without_leak() {
        let mut backend = RapierPhysicsBackend::new();
        upsert_floor_chunk(&mut backend, ENTITY);
        let bodies_before = backend.world.inner.bodies.len();

        // Block edit → fresh bitset/shape/parts, same entity: the body must be
        // replaced, not duplicated.
        let abi = encode_shape_voxel_volume(ORIGIN, &solid_bitset(&[[5, 5, 0], [6, 5, 0]]));
        let shape = backend.create_shape(&abi);
        let parts = backend.create_parts(&[ColliderPart::identity(shape)]);
        let collider = Collider::static_parts(parts, 1, 0xFFFF);
        backend.upsert_body(
            ENTITY,
            [ORIGIN[0] as f32, ORIGIN[1] as f32, ORIGIN[2] as f32],
            [0.0, 0.0, 0.0, 1.0],
            &collider,
        );

        assert!(backend.world.body_map.contains_key(&ENTITY));
        assert_eq!(
            backend.world.inner.bodies.len(),
            bodies_before,
            "second upsert must replace the body, not leak one"
        );
        // Fresh geometry: two solid cells.
        let &handle = backend.world.body_map.get(&ENTITY).unwrap();
        let rb = backend.world.inner.bodies.get(handle).unwrap();
        let voxels = rb
            .colliders()
            .iter()
            .filter_map(|&ch| backend.world.inner.colliders.get(ch))
            .find_map(|col| match col.shape().shape_type() {
                rapier3d::parry::shape::ShapeType::Voxels => Some(()),
                _ => None,
            });
        assert!(voxels.is_some());
        // Old shape handle deregistered, exactly one DDA registration.
        assert_eq!(backend.voxel_entities[&ENTITY].handles.len(), 1);
    }

    #[test]
    fn remove_body_clears_body_and_dda_registration() {
        let mut backend = RapierPhysicsBackend::new();
        upsert_floor_chunk(&mut backend, ENTITY);

        backend.remove_body(ENTITY);

        assert!(!backend.world.body_map.contains_key(&ENTITY));
        assert!(!backend.voxel_entities.contains_key(&ENTITY));
        assert!(
            backend
                .cast_ray(
                    [
                        ORIGIN[0] as f32 + 5.5,
                        ORIGIN[1] as f32 + 5.5,
                        ORIGIN[2] as f32 + 5.0
                    ],
                    [0.0, 0.0, -1.0],
                    10.0,
                    0,
                )
                .is_none(),
            "no hit after remove_body"
        );
    }

    #[test]
    fn mixed_voxel_and_non_voxel_parts_warn_and_bail() {
        let mut backend = RapierPhysicsBackend::new();
        // Start from a valid voxel-only entity, then flip it to mixed: the
        // stale DDA registration must be cleaned.
        upsert_floor_chunk(&mut backend, ENTITY);
        assert!(backend.voxel_entities.contains_key(&ENTITY));

        let box_abi = encode_shape_box([1.0, 1.0, 1.0]);
        let box_shape = backend.create_shape(&box_abi);
        let voxel_shape = backend.voxel_entities[&ENTITY].handles[0];
        let parts = backend.create_parts(&[
            ColliderPart::identity(box_shape),
            ColliderPart::identity(voxel_shape),
        ]);
        let collider = Collider::static_parts(parts, 1, 0xFFFF);
        backend.upsert_body(
            ENTITY,
            [ORIGIN[0] as f32, ORIGIN[1] as f32, ORIGIN[2] as f32],
            [0.0, 0.0, 0.0, 1.0],
            &collider,
        );

        assert!(!backend.world.body_map.contains_key(&ENTITY));
        assert!(!backend.voxel_entities.contains_key(&ENTITY));
    }

    #[test]
    fn empty_voxel_volume_creates_no_body_and_hits_nothing() {
        let mut backend = RapierPhysicsBackend::new();
        let abi = encode_shape_voxel_volume(ORIGIN, &solid_bitset(&[]));
        let shape = backend.create_shape(&abi);
        let parts = backend.create_parts(&[ColliderPart::identity(shape)]);
        let collider = Collider::static_parts(parts, 1, 0xFFFF);
        backend.upsert_body(
            ENTITY,
            [ORIGIN[0] as f32, ORIGIN[1] as f32, ORIGIN[2] as f32],
            [0.0, 0.0, 0.0, 1.0],
            &collider,
        );

        assert!(!backend.world.body_map.contains_key(&ENTITY));
        // DDA registration stays (mirrors today's empty-chunk skip), but the
        // volume has no solid cells so nothing is hit.
        assert!(backend.voxel_entities.contains_key(&ENTITY));
        assert!(backend
            .cast_ray(
                [
                    ORIGIN[0] as f32 + 5.5,
                    ORIGIN[1] as f32 + 5.5,
                    ORIGIN[2] as f32 + 5.0
                ],
                [0.0, 0.0, -1.0],
                10.0,
                0,
            )
            .is_none());
        // Removing an empty-volume entity must not panic.
        backend.remove_body(ENTITY);
        assert!(!backend.voxel_entities.contains_key(&ENTITY));
    }

    // ── ArenaColliders / RigidBodyMotion / Velocity.angular bridge ──

    use crate::{
        encode_shape_capsule, encode_shape_cylinder, ColliderShapeDesc, SHAPE_DESC_KIND_BOX,
    };

    /// Fresh flecs world + attached backend, ready for prepare-path tests.
    /// Both are boxed: `attach_ecs` stores raw `&self` in the observer contexts
    /// and a raw `&World` (`world_view`) in the backend, so neither may move
    /// afterwards.
    fn attached_backend() -> (Box<RapierPhysicsBackend>, Box<World>) {
        let mut backend = Box::new(RapierPhysicsBackend::new());
        let world = Box::new(World::new());
        backend.attach_ecs(&world);
        (backend, world)
    }

    fn transform_at(p: [f32; 3]) -> TransformView {
        TransformView {
            position: p.into(),
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }

    #[test]
    fn zero_dt_queries_follow_kinematic_rotation() {
        let (mut backend, world) = attached_backend();
        let entity = world.spawn();
        let shape = backend.create_shape(&encode_shape_box([32.0, 2.0, 48.0]));
        let parts = backend.create_parts(&[ColliderPart::identity(shape)]);
        let mut collider = Collider::static_parts(parts, categories::TERRAIN, 0xFFFF);
        collider.body_type = BODY_TYPE_KINEMATIC;
        let mut pose = transform_at([100.0, 100.0, 48.0]);
        world.set(entity, backend.transform_id, pose);
        world.set(
            entity,
            backend.rigid_body_id,
            RigidBody {
                body_type: BODY_TYPE_KINEMATIC,
                ..dynamic_body(0.0)
            },
        );
        world.set(entity, backend.collider_id, collider);

        let face_at = |backend: &mut RapierPhysicsBackend| {
            backend
                .cast_ray([120.0, 90.0, 48.0], [0.0, 1.0, 0.0], 20.0, 0)
                .expect("ray crosses the kinematic face")
                .fraction
        };
        backend.prepare(&world, 0.0);
        backend.step(0.0);
        let closed_face = face_at(&mut backend);
        pose.rotation = Quat::from_rotation_z(0.001);
        world.set(entity, backend.transform_id, pose);
        backend.prepare(&world, 0.0);
        backend.step(0.0);
        assert!(face_at(&mut backend) > closed_face + 0.0005);

        for (angle, closed) in [
            (0.0, true),
            (std::f32::consts::FRAC_PI_2, false),
            (0.0, true),
        ] {
            pose.rotation = Quat::from_rotation_z(angle);
            world.set(entity, backend.transform_id, pose);
            backend.prepare(&world, 0.0);
            backend.step(0.0);
            let mut blocked = |x, y| {
                backend
                    .cast_capsule([x, y, 120.0], 4.0, 2.0, [0.0, 0.0, -1.0], 100.0, 0)
                    .is_some()
            };
            assert_eq!(blocked(120.0, 100.0), closed);
            assert_eq!(blocked(100.0, 120.0), !closed);
        }
    }

    fn dynamic_body(gravity_scale: f32) -> RigidBody {
        RigidBody {
            body_type: BODY_TYPE_DYNAMIC,
            gravity_scale,
            linear_damping: 0.0,
            angular_damping: 0.0,
            ccd_enabled: 0,
            can_sleep: 1,
        }
    }

    /// Single-entry arena (authored prop collider).
    fn arena_single(parts: u32, category_bits: u32) -> ArenaColliders {
        ArenaColliders {
            entries: [
                ArenaCollider {
                    parts,
                    category_bits,
                    mask_bits: 0xFFFF,
                    friction: 0.5,
                    restitution: 0.0,
                    mass: 0.0,
                    contact_skin: 0.0,
                    restitution_combine: restitution_combine::AVERAGE,
                },
                ArenaCollider::default(),
                ArenaCollider::default(),
                ArenaCollider::default(),
            ],
            count: 1,
        }
    }

    #[test]
    fn character_capsule_uses_authored_dimensions_and_follows_stance() {
        for controller_first in [false, true] {
            let (mut backend, world) = attached_backend();
            let player = world.spawn();
            let mut cc = CharacterController::hl_standing();
            cc.set_manual_move(true);
            let feet = [100.0, 200.0, -108.0];
            if controller_first {
                world.set(player, backend.char_id, cc);
            }
            world.set(player, backend.transform_id, transform_at(feet));
            if !controller_first {
                world.set(player, backend.char_id, cc);
            }
            let dt = 1.0 / 60.0;
            backend.advance(&world, dt);
            let body = backend.characters[&player].body;
            let collider = backend.characters[&player].collider;
            for (radius, half_height) in [(16., 20.), (16., 2.), (12., 6.), (16., 20.)] {
                if (cc.radius, cc.half_height) != (radius, half_height) {
                    cc.radius = radius;
                    cc.half_height = half_height;
                    world.set(player, backend.char_id, cc);
                    backend.advance(&world, dt);
                }
                let physics = &backend.world.inner;
                let bounds = physics.colliders[collider].compute_aabb();
                assert_eq!(bounds.mins.z, feet[2]);
                assert_eq!(bounds.maxs.z, feet[2] + 2.0 * (radius + half_height));
                assert_eq!(bounds.maxs.x, feet[0] + radius);
                assert!(physics.bodies[body].is_enabled());
                assert!(physics.quarantine().is_empty());
                cc.velocity[0] += 1.;
                world.set(player, backend.char_id, cc);
                assert_eq!(backend.characters[&player].body, body);
                assert_eq!(backend.characters[&player].collider, collider);
            }
            world.remove(player, backend.char_id);
            assert!(!backend.world.inner.bodies.contains(body));
        }
    }

    #[test]
    fn arena_ccd_cylinder_lands_on_thin_slab() {
        let (mut backend, world) = attached_backend();
        backend.set_units(PhysicsUnits {
            gravity: 800.0,
            length_unit: 64.0,
            solver_iterations: 4,
            prediction_distance: 0.16,
            allowed_linear_error: 0.032,
            ..backend.units
        });
        let slab = backend.create_shape(&encode_shape_box([100.0, 100.0, 1.0]));
        let floor = backend.create_parts(&[ColliderPart::identity(slab)]);
        backend.upsert_body(
            world.spawn(),
            [0.0, 0.0, -1.0],
            Quat::IDENTITY.to_array(),
            &Collider::static_parts(floor, categories::TERRAIN, 0xFFFF),
        );
        let cylinder = backend.create_shape(&encode_shape_cylinder(2.55, 0.89));
        let parts = backend.create_parts(&[ColliderPart::with_pos(cylinder, [0.0, 0.0, 0.96])]);
        let mut arena = arena_single(parts, categories::PROJECTILE);
        arena.entries[0].contact_skin = 0.08;
        let entities = [14.0, 36.0, 60.0].map(|height| {
            let e = world.spawn();
            world.set(e, backend.transform_id, transform_at([height, 0.0, height]));
            world.set(
                e,
                backend.rigid_body_id,
                RigidBody {
                    ccd_enabled: 1,
                    linear_damping: 0.35,
                    ..dynamic_body(1.0)
                },
            );
            world.set(e, backend.arena_colliders_id, arena);
            e
        });
        for _ in 0..90 {
            backend.advance(&world, 1.0 / 30.0);
        }
        for e in entities {
            let pose = world.get::<TransformView>(e, backend.transform_id).unwrap();
            assert!(
                pose.position.z.abs() < 0.2,
                "not resting on slab: {:?}",
                pose.position
            );
        }
    }

    #[test]
    fn arena_restitution_max_preserves_rebound_against_static_floor() {
        const RADIUS: f32 = 4.0;
        const DROP_HEIGHT: f32 = 64.0;
        const DT: f32 = 1.0 / 120.0;

        let (mut backend, world) = attached_backend();
        let units = PhysicsUnits {
            gravity: 800.0,
            ..backend.units
        };
        backend.set_units(units);

        // BSP-style static terrain: the floor's surface is at z = 0 and its
        // restitution is zero.
        let floor_shape = backend.create_shape(&encode_shape_box([64.0, 64.0, 8.0]));
        let floor_parts = backend.create_parts(&[ColliderPart::identity(floor_shape)]);
        backend.upsert_body(
            world.spawn(),
            [0.0, 0.0, -8.0],
            Quat::IDENTITY.to_array(),
            &Collider::static_parts(floor_parts, categories::TERRAIN, 0xFFFF),
        );

        let ball_shape = backend.create_shape(&encode_shape_ball(RADIUS));
        let ball_parts = backend.create_parts(&[ColliderPart::identity(ball_shape)]);
        let handles = [
            (-16.0, restitution_combine::MAX),
            (0.0, restitution_combine::AVERAGE),
            (16.0, u32::MAX),
        ]
        .map(|(x, rule)| {
            let entity = world.spawn();
            let mut arena = arena_single(ball_parts, categories::PROJECTILE);
            arena.entries[0].restitution = 0.92;
            arena.entries[0].restitution_combine = rule;
            world.set(
                entity,
                backend.transform_id,
                transform_at([x, 0.0, RADIUS + DROP_HEIGHT]),
            );
            world.set(entity, backend.rigid_body_id, dynamic_body(1.0));
            world.set(entity, backend.arena_colliders_id, arena);
            backend.prepare_rigid_body(&world, entity);
            backend.world.body_map[&entity]
        });

        let mut peaks = [0.0f32; 3];
        for _ in 0..120 {
            backend.step(DT);
            for (peak, handle) in peaks.iter_mut().zip(handles) {
                let body = backend.world.inner.bodies.get(handle).unwrap();
                // Only upward motion contributes, not the initial drop.
                if body.linvel().z > 0.0 {
                    *peak = peak.max(body.translation().z - RADIUS);
                }
            }
        }

        // Ideal height is e² of the drop height: about 85% for Max and
        // 21% for Average. Leave room for solver and sampling error.
        let [elastic, ordinary, invalid] = peaks.map(|height| height / DROP_HEIGHT);
        assert!((0.55..1.1).contains(&elastic), "Max rebound: {elastic}");
        assert!(
            (0.1..0.35).contains(&ordinary),
            "Average rebound: {ordinary}"
        );
        assert!(
            (invalid - ordinary).abs() < 0.01,
            "unknown rule should use Average: {invalid} vs {ordinary}"
        );
    }

    #[test]
    fn cylinder_abi_roundtrip_and_zup_orientation() {
        let geom = decode_shape(&encode_shape_cylinder(2.0, 1.0)).expect("valid cylinder ABI");
        let ShapeGeom::Cylinder {
            radius,
            half_height,
        } = geom
        else {
            panic!("expected Cylinder, got {geom:?}");
        };
        assert_eq!(radius, 2.0);
        assert_eq!(half_height, 1.0);

        // Authored Z-up: height spans Z, diameter spans X/Y (rapier cylinders
        // are Y-aligned; the builder bakes the quarter-turn).
        let mut physics = RapierPhysicsBackend::new();
        let cylinder = physics.create_shape(&encode_shape_cylinder(2.0, 1.0));
        let box_shape = physics.create_shape(&encode_shape_box([0.25; 3]));
        let parts = physics.create_parts(&[
            ColliderPart::identity(cylinder),
            ColliderPart::with_pos(box_shape, [0.5, 0.0, 0.0]),
        ]);
        let shape = physics
            .build_shared_shape(parts, false)
            .expect("compound builds");
        let aabb = shape.compute_local_aabb();
        assert!(
            (aabb.maxs.z - aabb.mins.z - 2.0).abs() < 1e-3,
            "height along Z, got {aabb:?}"
        );
        assert!(
            (aabb.maxs.x - aabb.mins.x - 4.0).abs() < 1e-3,
            "diameter along X, got {aabb:?}"
        );
        assert!((aabb.maxs.y - aabb.mins.y - 4.0).abs() < 1e-3);

        // Untrusted geometry is rejected at decode, never panics downstream.
        for (r, h) in [
            (0.0, 1.0),
            (-1.0, 1.0),
            (1.0, -0.5),
            (f32::NAN, 1.0),
            (1.0, f32::INFINITY),
        ] {
            assert!(
                decode_shape(&encode_shape_cylinder(r, h)).is_none(),
                "r={r} h={h} must be rejected"
            );
        }
    }

    #[test]
    fn capsule_abi_zup_and_part_rotation() {
        let mut physics = RapierPhysicsBackend::new();
        let capsule = physics.create_shape(&encode_shape_capsule(1.5, 2.5));
        let mut rotated = ColliderPart::with_pos(capsule, [8.0, -2.0, 3.0]);
        rotated.local_rot = Quat::from_rotation_y(core::f32::consts::FRAC_PI_2).to_array();

        // The straight segment contributes 2.5 each way along the axis;
        // the end caps extend it another 1.5 each way.
        for (part, half_extents) in [
            (ColliderPart::identity(capsule), Vec3::new(1.5, 1.5, 4.0)),
            (rotated, Vec3::new(4.0, 1.5, 1.5)),
        ] {
            let parts = physics.create_parts(&[part]);
            let shape = physics
                .build_shared_shape(parts, true)
                .expect("capsule builds");
            let aabb = shape.compute_local_aabb();
            let center = Vec3::from_array(part.local_pos);
            assert!(
                (aabb.mins - (center - half_extents)).abs().max_element() < 1e-5,
                "unexpected minimum: {aabb:?}"
            );
            assert!(
                (aabb.maxs - (center + half_extents)).abs().max_element() < 1e-5,
                "unexpected maximum: {aabb:?}"
            );
        }
    }

    #[test]
    fn arena_colliders_dynamic_body_gets_separate_colliders() {
        let (mut backend, world) = attached_backend();
        let e = world.spawn();

        let s_box = backend.create_shape(&encode_shape_box([1.0, 1.0, 1.0]));
        let s_cyl = backend.create_shape(&encode_shape_cylinder(0.5, 1.0));
        let p_box = backend.create_parts(&[ColliderPart::identity(s_box)]);
        let p_cyl = backend.create_parts(&[ColliderPart::identity(s_cyl)]);

        let arena = ArenaColliders {
            entries: [
                ArenaCollider {
                    parts: p_box,
                    category_bits: categories::PROJECTILE,
                    mask_bits: 0xFFFF,
                    friction: 0.25,
                    restitution: 0.1,
                    mass: 3.0,
                    contact_skin: 0.05,
                    restitution_combine: restitution_combine::AVERAGE,
                },
                ArenaCollider {
                    parts: p_cyl,
                    category_bits: categories::TANK,
                    mask_bits: 0xFFFF,
                    friction: 0.7,
                    restitution: 0.0,
                    mass: 0.0,
                    contact_skin: 0.0,
                    restitution_combine: restitution_combine::AVERAGE,
                },
                ArenaCollider::default(),
                ArenaCollider::default(),
            ],
            count: 2,
        };

        world.set(e, backend.transform_id, transform_at([10.0, 20.0, 30.0]));
        world.set(e, backend.rigid_body_id, dynamic_body(1.0));
        world.set(e, backend.arena_colliders_id, arena);

        backend.prepare_rigid_body(&world, e);

        let &handle = backend.world.body_map.get(&e).expect("body created");
        let rb = backend.world.inner.bodies.get(handle).unwrap();
        assert!(rb.is_dynamic(), "arena body is dynamic");
        assert_eq!(rb.colliders().len(), 2, "one collider per valid entry");
        assert!(
            (rb.gravity_scale() - 1.0).abs() < 1e-6,
            "baseline gravity comes from RigidBody"
        );
        assert!(
            (rb.translation().z - 30.0).abs() < 1e-6,
            "posed from Transform"
        );

        let props: Vec<_> = rb
            .colliders()
            .iter()
            .map(|&ch| backend.world.inner.colliders.get(ch).unwrap())
            .collect();
        let (c_box, c_cyl) = (props[0], props[1]);
        assert!((c_box.mass() - 3.0).abs() < 1e-4, "explicit mass respected");
        assert!((c_box.friction() - 0.25).abs() < 1e-6);
        assert!((c_box.restitution() - 0.1).abs() < 1e-6);
        assert!((c_box.contact_skin() - 0.05).abs() < 1e-6);
        assert_eq!(
            c_box.collision_groups().memberships,
            Group::from(categories::PROJECTILE)
        );
        // Zero mass → density default (box 2×2×2... here cylinder r=.5 h=2: π·r²·h).
        assert!(
            (c_cyl.mass() - std::f32::consts::PI * 0.25 * 2.0).abs() < 1e-3,
            "mass 0 falls back to density, got {}",
            c_cyl.mass()
        );
        assert_eq!(
            c_cyl.collision_groups().memberships,
            Group::from(categories::TANK)
        );
        // Authored cylinder stays Z-up through the arena path.
        let cyl_aabb = c_cyl.shape().compute_local_aabb();
        assert!(
            (cyl_aabb.maxs.z - cyl_aabb.mins.z - 2.0).abs() < 1e-3,
            "cylinder height along Z, got {cyl_aabb:?}"
        );

        let h = world
            .get::<PhysBodyHandle>(e, backend.phys_handle_id)
            .expect("PhysBodyHandle set");
        assert_eq!(PhysBodyHandle::decode(h.0), handle);

        // Destroy entities while the world is alive: the OnRemove RigidBody
        // observer must never run during flecs teardown (ecs_fini).
        world.destroy(e);
    }

    #[test]
    fn rigid_body_motion_override_change_and_revert() {
        let (mut backend, world) = attached_backend();
        let e = world.spawn();
        let s = backend.create_shape(&encode_shape_box([1.0, 1.0, 1.0]));
        let p = backend.create_parts(&[ColliderPart::identity(s)]);
        world.set(e, backend.transform_id, transform_at([0.0; 3]));
        world.set(e, backend.rigid_body_id, dynamic_body(1.0));
        world.set(e, backend.arena_colliders_id, arena_single(p, 1));
        // Override present at creation: gravity + rotation lock.
        world.set(
            e,
            backend.motion_id,
            RigidBodyMotion {
                gravity_scale: 0.25,
                lock_rotations: 1,
            },
        );
        backend.prepare_rigid_body(&world, e);

        let &handle = backend.world.body_map.get(&e).unwrap();
        {
            let rb = backend.world.inner.bodies.get(handle).unwrap();
            assert!((rb.gravity_scale() - 0.25).abs() < 1e-6);
            assert!(rb.locked_axes().contains(LockedAxes::ROTATION_LOCKED));
        }

        // Sleeping body: an override change must wake it.
        backend.world.inner.bodies.get_mut(handle).unwrap().sleep();
        assert!(backend
            .world
            .inner
            .bodies
            .get(handle)
            .unwrap()
            .is_sleeping());
        world.set(
            e,
            backend.motion_id,
            RigidBodyMotion {
                gravity_scale: 2.0,
                lock_rotations: 0,
            },
        );
        backend.prepare_rigid_body(&world, e);
        {
            let rb = backend.world.inner.bodies.get(handle).unwrap();
            assert!(
                (rb.gravity_scale() - 2.0).abs() < 1e-6,
                "override change applied"
            );
            assert!(
                !rb.locked_axes().contains(LockedAxes::ROTATION_LOCKED),
                "override change unlocks rotation"
            );
            assert!(!rb.is_sleeping(), "override change wakes the body");
        }

        // Removal: revert to the RigidBody baseline, stay unlocked, wake.
        backend.world.inner.bodies.get_mut(handle).unwrap().sleep();
        world.remove(e, backend.motion_id);
        backend.prepare_rigid_body(&world, e);
        {
            let rb = backend.world.inner.bodies.get(handle).unwrap();
            assert!(
                (rb.gravity_scale() - 1.0).abs() < 1e-6,
                "baseline gravity restored on override removal"
            );
            assert!(!rb.locked_axes().contains(LockedAxes::ROTATION_LOCKED));
            assert!(!rb.is_sleeping(), "override removal wakes the body");
        }

        // Invalid override gravity degrades to the baseline, never NaN.
        world.set(
            e,
            backend.motion_id,
            RigidBodyMotion {
                gravity_scale: f32::NAN,
                lock_rotations: 0,
            },
        );
        backend.prepare_rigid_body(&world, e);
        assert!(
            (backend
                .world
                .inner
                .bodies
                .get(handle)
                .unwrap()
                .gravity_scale()
                - 1.0)
                .abs()
                < 1e-6,
            "NaN override gravity falls back to baseline"
        );

        // Lock flag is normalized to 0/1 (any nonzero locks).
        world.set(
            e,
            backend.motion_id,
            RigidBodyMotion {
                gravity_scale: 1.0,
                lock_rotations: 5,
            },
        );
        backend.prepare_rigid_body(&world, e);
        assert!(
            backend
                .world
                .inner
                .bodies
                .get(handle)
                .unwrap()
                .locked_axes()
                .contains(LockedAxes::ROTATION_LOCKED),
            "nonzero lock flag locks rotation"
        );

        // Destroy entities while the world is alive: the OnRemove RigidBody
        // observer must never run during flecs teardown (ecs_fini).
        world.destroy(e);
    }

    #[test]
    fn removing_zero_gravity_after_sleep_starts_a_fall() {
        let (mut backend, world) = attached_backend();
        let e = world.spawn();
        let shape = backend.create_shape(&encode_shape_ball(1.0));
        let parts = backend.create_parts(&[ColliderPart::identity(shape)]);
        world.set(e, backend.transform_id, transform_at([0.0, 0.0, 10.0]));
        world.set(e, backend.rigid_body_id, dynamic_body(1.0));
        world.set(e, backend.arena_colliders_id, arena_single(parts, 1));
        world.set(e, backend.velocity_id, Velocity::zero());
        world.set(
            e,
            backend.motion_id,
            RigidBodyMotion {
                gravity_scale: 0.0,
                lock_rotations: 0,
            },
        );
        for _ in 0..120 {
            backend.advance(&world, 1.0 / 60.0);
        }
        let handle = backend.world.body_map[&e];
        assert!(backend.world.inner.bodies[handle].is_sleeping());

        world.remove(e, backend.motion_id);
        backend.advance(&world, 1.0 / 60.0);
        let pose = world.get::<TransformView>(e, backend.transform_id).unwrap();
        assert!(
            pose.position.z < 10.0,
            "gravity must move the sleeping body"
        );
        world.destroy(e);
    }

    #[test]
    fn velocity_angular_drives_engine_and_writeback_mirrors() {
        let (mut backend, world) = attached_backend();
        let e = world.spawn();
        let s = backend.create_shape(&encode_shape_box([1.0, 1.0, 1.0]));
        let p = backend.create_parts(&[ColliderPart::identity(s)]);
        world.set(e, backend.transform_id, transform_at([0.0; 3]));
        world.set(e, backend.rigid_body_id, dynamic_body(1.0));
        world.set(e, backend.arena_colliders_id, arena_single(p, 1));
        world.set(
            e,
            backend.velocity_id,
            Velocity {
                linear: [1.0, 0.0, 0.0],
                angular: [0.0, 0.0, 3.0],
            },
        );
        backend.prepare_rigid_body(&world, e);

        let &handle = backend.world.body_map.get(&e).unwrap();
        let body = backend.world.inner.bodies.get(handle).unwrap();
        assert!(
            (body.linvel().x - 1.0).abs() < 1e-6,
            "initial linear applied"
        );
        assert!(
            (body.angvel().z - 3.0).abs() < 1e-6,
            "initial angular applied"
        );

        // Solver moves on (what a substep's contact response does).
        backend
            .world
            .inner
            .bodies
            .get_mut(handle)
            .unwrap()
            .set_linvel([0.5, 0.0, 0.0].into(), false);
        backend
            .world
            .inner
            .bodies
            .get_mut(handle)
            .unwrap()
            .set_angvel([0.0, 0.0, 1.5].into(), false);

        // Writeback mirrors BOTH channels into the component + cache.
        backend.writeback_rigid_body(&world, e);
        let v = world.get::<Velocity>(e, backend.velocity_id).unwrap();
        assert!((v.linear[0] - 0.5).abs() < 1e-6, "linear mirrored");
        assert!((v.angular[2] - 1.5).abs() < 1e-6, "angular mirrored");

        // Prepare with the mirrored component must NOT resurrect the stale
        // gameplay values into the solver (the cache contract).
        backend.prepare_rigid_body(&world, e);
        let body = backend.world.inner.bodies.get(handle).unwrap();
        assert!(
            (body.linvel().x - 0.5).abs() < 1e-6,
            "linvel untouched by no-op prepare"
        );
        assert!(
            (body.angvel().z - 1.5).abs() < 1e-6,
            "angvel untouched by no-op prepare"
        );

        // Gameplay change on the angular channel drives the engine (and wakes).
        backend.world.inner.bodies.get_mut(handle).unwrap().sleep();
        world.set(
            e,
            backend.velocity_id,
            Velocity {
                linear: [0.5, 0.0, 0.0],
                angular: [0.0, 0.0, 9.0],
            },
        );
        backend.prepare_rigid_body(&world, e);
        let body = backend.world.inner.bodies.get(handle).unwrap();
        assert!(
            (body.angvel().z - 9.0).abs() < 1e-6,
            "angular change applied"
        );
        assert!(
            !body.is_sleeping(),
            "velocity change wakes the resting body"
        );

        // Non-finite gameplay angular is never pushed into the solver.
        world.set(
            e,
            backend.velocity_id,
            Velocity {
                linear: [0.5, 0.0, 0.0],
                angular: [f32::NAN, 0.0, 9.0],
            },
        );
        backend.prepare_rigid_body(&world, e);
        let body = backend.world.inner.bodies.get(handle).unwrap();
        assert!(
            (body.angvel().z - 9.0).abs() < 1e-6,
            "NaN angular ignored, solver state preserved"
        );

        // Destroy entities while the world is alive: the OnRemove RigidBody
        // observer must never run during flecs teardown (ecs_fini).
        world.destroy(e);
    }

    #[test]
    fn arena_colliders_invalid_entries_degrade_safely() {
        let (mut backend, world) = attached_backend();

        // count > ARENA_COLLIDERS_MAX: clamped (no slice panic), all 4 slots resolve.
        let e1 = world.spawn();
        let parts: Vec<u32> = (0..4)
            .map(|_| {
                let s = backend.create_shape(&encode_shape_box([1.0, 1.0, 1.0]));
                backend.create_parts(&[ColliderPart::identity(s)])
            })
            .collect();
        let entries: [ArenaCollider; 4] = std::array::from_fn(|i| ArenaCollider {
            parts: parts[i],
            category_bits: 1,
            mask_bits: 0xFFFF,
            friction: 0.5,
            restitution: 0.0,
            mass: 0.0,
            contact_skin: 0.0,
            restitution_combine: restitution_combine::AVERAGE,
        });
        world.set(e1, backend.transform_id, transform_at([0.0; 3]));
        world.set(e1, backend.rigid_body_id, dynamic_body(1.0));
        world.set(
            e1,
            backend.arena_colliders_id,
            ArenaColliders { entries, count: 7 },
        );
        backend.prepare_rigid_body(&world, e1);
        let &h1 = backend.world.body_map.get(&e1).unwrap();
        assert_eq!(
            backend
                .world
                .inner
                .bodies
                .get(h1)
                .unwrap()
                .colliders()
                .len(),
            4,
            "count clamped to ARENA_COLLIDERS_MAX"
        );

        // Invalid entries are skipped, valid ones keep sane defaults.
        let e2 = world.spawn();
        let s = backend.create_shape(&encode_shape_box([2.0, 2.0, 2.0]));
        let p = backend.create_parts(&[ColliderPart::identity(s)]);
        let bad = [
            ArenaCollider {
                parts: PARTS_HANDLE_INVALID,
                ..Default::default()
            },
            ArenaCollider {
                parts: 0xDEAD,
                ..Default::default()
            },
            ArenaCollider {
                parts: p,
                category_bits: categories::SENSOR,
                mask_bits: 0xFFFF,
                friction: f32::NAN,
                restitution: 0.0,
                mass: -1.0,
                contact_skin: -0.5,
                restitution_combine: restitution_combine::AVERAGE,
            },
            ArenaCollider::default(),
        ];
        world.set(e2, backend.transform_id, transform_at([0.0; 3]));
        world.set(e2, backend.rigid_body_id, dynamic_body(1.0));
        world.set(
            e2,
            backend.arena_colliders_id,
            ArenaColliders {
                entries: bad,
                count: 3,
            },
        );
        backend.prepare_rigid_body(&world, e2);
        let &h2 = backend.world.body_map.get(&e2).unwrap();
        let rb2 = backend.world.inner.bodies.get(h2).unwrap();
        assert_eq!(rb2.colliders().len(), 1, "invalid entries skipped");
        let c = backend
            .world
            .inner
            .colliders
            .get(rb2.colliders()[0])
            .unwrap();
        assert!(
            (c.friction() - 0.5).abs() < 1e-6,
            "NaN friction → engine default"
        );
        assert!(
            (c.mass() - 64.0).abs() < 1e-3,
            "negative mass → density default (4×4×4 box), got {}",
            c.mass()
        );
        assert!(
            (c.contact_skin() - 0.0).abs() < 1e-6,
            "negative skin → default 0"
        );

        // All-invalid arena falls back to the ordinary Collider path.
        let e3 = world.spawn();
        world.set(e3, backend.transform_id, transform_at([0.0; 3]));
        world.set(e3, backend.rigid_body_id, dynamic_body(1.0));
        world.set(
            e3,
            backend.arena_colliders_id,
            ArenaColliders {
                entries: [
                    ArenaCollider {
                        parts: 0,
                        ..Default::default()
                    },
                    ArenaCollider::default(),
                    ArenaCollider::default(),
                    ArenaCollider::default(),
                ],
                count: 1,
            },
        );
        world.set(
            e3,
            backend.pod_collider_id,
            PodCollider {
                shapes: std::array::from_fn(|i| {
                    if i == 0 {
                        ColliderShapeDesc {
                            kind: SHAPE_DESC_KIND_BOX,
                            params: [2.0, 2.0, 2.0, 0.0],
                            local_pos: [0.0; 3],
                        }
                    } else {
                        ColliderShapeDesc {
                            kind: 0,
                            params: [0.0; 4],
                            local_pos: [0.0; 3],
                        }
                    }
                }),
                shape_count: 1,
                category_bits: 1,
                mask_bits: 0xFFFF,
                friction: 0.5,
                restitution: 0.0,
                density: 0.0,
                sensor: 0,
            },
        );
        backend.prepare_rigid_body(&world, e3);
        let &h3 = backend.world.body_map.get(&e3).unwrap();
        let rb3 = backend.world.inner.bodies.get(h3).unwrap();
        assert_eq!(rb3.colliders().len(), 1, "fallback to Collider path");
        assert!(matches!(
            backend
                .world
                .inner
                .colliders
                .get(rb3.colliders()[0])
                .unwrap()
                .shape()
                .shape_type(),
            rapier3d::parry::shape::ShapeType::Cuboid
        ));

        // Destroy entities while the world is alive: the OnRemove RigidBody
        // observer must never run during flecs teardown (ecs_fini).
        world.destroy(e1);
        world.destroy(e2);
        world.destroy(e3);
    }

    #[test]
    fn drop_control_transition_rebuilds_body_and_reapplies_velocity() {
        let (mut backend, world) = attached_backend();
        let e = world.spawn();
        let s = backend.create_shape(&encode_shape_box([1.0, 1.0, 1.0]));
        let p = backend.create_parts(&[ColliderPart::identity(s)]);
        world.set(e, backend.transform_id, transform_at([5.0, 0.0, 40.0]));
        world.set(e, backend.rigid_body_id, dynamic_body(1.0));
        world.set(
            e,
            backend.arena_colliders_id,
            arena_single(p, categories::PROJECTILE),
        );
        backend.prepare_rigid_body(&world, e);
        let handle_a = *backend.world.body_map.get(&e).unwrap();

        // Drop: the carried Velocity (linear + angular) drives the fresh body.
        world.set(
            e,
            backend.velocity_id,
            Velocity {
                linear: [0.0, 0.0, -7.0],
                angular: [0.0, 2.0, 0.0],
            },
        );
        backend.prepare_rigid_body(&world, e);
        let body = backend.world.inner.bodies.get(handle_a).unwrap();
        assert!((body.linvel().z + 7.0).abs() < 1e-6, "drop linear applied");
        assert!((body.angvel().y - 2.0).abs() < 1e-6, "drop angular applied");

        // Pickup: removing RigidBody destroys the body and clears the caches.
        world.remove(e, backend.rigid_body_id);
        assert!(
            !backend.world.body_map.contains_key(&e),
            "body destroyed on pickup"
        );
        assert!(
            world
                .get::<PhysBodyHandle>(e, backend.phys_handle_id)
                .is_none(),
            "PhysBodyHandle cleared with the body"
        );

        // Drop again: a fresh body is built from the same (game-owned) arena
        // entries and the still-present Velocity component.
        world.set(e, backend.rigid_body_id, dynamic_body(1.0));
        backend.prepare_rigid_body(&world, e);
        let &handle_b = backend.world.body_map.get(&e).unwrap();
        assert_ne!(handle_a, handle_b, "fresh body after pickup/drop cycle");
        let body = backend.world.inner.bodies.get(handle_b).unwrap();
        assert_eq!(body.colliders().len(), 1, "arena entries survive the cycle");
        assert!(
            (body.linvel().z + 7.0).abs() < 1e-6,
            "drop velocity reapplied"
        );
        assert!(
            (body.angvel().y - 2.0).abs() < 1e-6,
            "drop angular reapplied"
        );

        // Destroy entities while the world is alive: the OnRemove RigidBody
        // observer must never run during flecs teardown (ecs_fini).
        world.destroy(e);
    }

    #[test]
    fn units_sentinel_and_normalized_conversion() {
        fn units(
            allowed_linear_error: f32,
            max_penetration_correction_speed: f32,
            prediction_distance: f32,
        ) -> PhysicsUnits {
            PhysicsUnits {
                gravity: 800.0,
                length_unit: 64.0,
                solver_iterations: 4,
                sleep_threshold: 3.2,
                stabilization_iterations: 1,
                contact_natural_frequency: 30.0,
                contact_damping_ratio: 10.0,
                static_contact_natural_frequency: 60.0,
                static_contact_damping_ratio: 10.0,
                allowed_linear_error,
                max_penetration_correction_speed,
                prediction_distance,
            }
        }

        // Sentinel 0 keeps Rapier's own normalized defaults at any length_unit.
        let default = units(0.0, 0.0, 0.0);
        assert_eq!(default.normalized_allowed_linear_error(), 0.005);
        assert_eq!(default.normalized_max_corrective_velocity(), 3.0);
        assert_eq!(default.normalized_prediction_distance(), 0.02);

        // Set values convert engine units -> normalized via length_unit.
        let hl = units(0.032, 192.0, 1.28);
        assert!((hl.normalized_allowed_linear_error() - 0.032 / 64.0).abs() < 1e-9);
        assert!((hl.normalized_max_corrective_velocity() - 3.0).abs() < 1e-6);
        assert!((hl.normalized_prediction_distance() - 0.02).abs() < 1e-9);
    }

    #[test]
    fn set_units_applies_contact_tuning() {
        // Fresh backend: new fields must hold Rapier's defaults (world.rs
        // overrides only length_unit/iterations/pgs/ccd), and re-applying the
        // baseline must be a no-op.
        let mut fresh = RapierPhysicsBackend::new();
        let baseline = fresh.units;
        fresh.set_units(baseline);
        let p = &fresh.world.inner.integration_parameters;
        assert_eq!(p.num_internal_stabilization_iterations, 1);
        assert!((p.contact_softness.natural_frequency - 30.0).abs() < 1e-6);
        assert!((p.contact_softness.damping_ratio - 10.0).abs() < 1e-6);
        assert!((p.static_contact_softness.natural_frequency - 60.0).abs() < 1e-6);
        assert!((p.static_contact_softness.damping_ratio - 10.0).abs() < 1e-6);
        assert!((p.normalized_allowed_linear_error - 0.005).abs() < 1e-9);
        assert!((p.normalized_max_corrective_velocity - 3.0).abs() < 1e-9);
        assert!((p.normalized_prediction_distance - 0.02).abs() < 1e-9);

        // Tuned units (autoexec-style HL-scale values) land in the solver.
        let mut backend = RapierPhysicsBackend::new();
        backend.set_units(PhysicsUnits {
            gravity: 800.0,
            length_unit: 64.0,
            solver_iterations: 4,
            sleep_threshold: 3.2,
            stabilization_iterations: 2,
            contact_natural_frequency: 60.0,
            contact_damping_ratio: 1.0,
            static_contact_natural_frequency: 120.0,
            static_contact_damping_ratio: 1.0,
            allowed_linear_error: 0.032,
            max_penetration_correction_speed: 192.0,
            prediction_distance: 1.28,
        });
        let p = &backend.world.inner.integration_parameters;
        assert_eq!(p.num_internal_stabilization_iterations, 2);
        assert!((p.contact_softness.natural_frequency - 60.0).abs() < 1e-6);
        assert!((p.contact_softness.damping_ratio - 1.0).abs() < 1e-6);
        assert!((p.static_contact_softness.natural_frequency - 120.0).abs() < 1e-6);
        assert!((p.static_contact_softness.damping_ratio - 1.0).abs() < 1e-6);
        assert!((p.normalized_allowed_linear_error - 0.032 / 64.0).abs() < 1e-9);
        assert!((p.normalized_max_corrective_velocity - 3.0).abs() < 1e-6);
        assert!((p.normalized_prediction_distance - 0.02).abs() < 1e-9);

        // A length_unit change re-scales engine-unit tolerances that were set.
        backend.set_units(PhysicsUnits {
            length_unit: 32.0,
            ..backend.units
        });
        let p = &backend.world.inner.integration_parameters;
        assert!((p.normalized_allowed_linear_error - 0.032 / 32.0).abs() < 1e-9);
        assert!((p.normalized_prediction_distance - 1.28 / 32.0).abs() < 1e-9);
        assert!((p.normalized_max_corrective_velocity - 192.0 / 32.0).abs() < 1e-6);
    }

    // ── Opt-in contact-force events ──

    /// Static box floor (top face at z=1); returns the spawned ECS entity.
    fn spawn_floor(backend: &mut RapierPhysicsBackend, world: &World) -> u64 {
        let entity = world.spawn();
        let shape = backend.create_shape(&encode_shape_box([10.0, 10.0, 1.0]));
        let parts = backend.create_parts(&[ColliderPart::identity(shape)]);
        let collider = Collider::static_parts(parts, 1, 0xFFFF);
        backend.upsert_body(entity, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], &collider);
        entity
    }

    /// Dynamic ball at `z` bound to the already-spawned `ball` entity.
    fn spawn_ball(backend: &mut RapierPhysicsBackend, ball: u64, z: f32) {
        let shape = backend.create_shape(&encode_shape_ball(1.0));
        let parts = backend.create_parts(&[ColliderPart::identity(shape)]);
        let mut collider = Collider::static_parts(parts, 1, 0xFFFF);
        collider.body_type = BODY_TYPE_DYNAMIC;
        collider.density = 1.0;
        backend.upsert_body(ball, [0.0, 0.0, z], [0.0, 0.0, 0.0, 1.0], &collider);
    }

    /// Floor + dynamic ball, both real ECS entities; returns `(floor, ball)`.
    fn contact_scene(backend: &mut RapierPhysicsBackend, world: &World, ball_z: f32) -> (u64, u64) {
        let floor = spawn_floor(backend, world);
        let ball = world.spawn();
        spawn_ball(backend, ball, ball_z);
        (floor, ball)
    }

    fn sorted(a: u64, b: u64) -> (u64, u64) {
        if a <= b {
            (a, b)
        } else {
            (b, a)
        }
    }

    fn unordered(p: PhysContactPair) -> (u64, u64) {
        sorted(p.entity_a, p.entity_b)
    }

    /// Runs `ticks` server ticks, popping each tick; returns the last pair seen.
    fn run_and_collect(
        backend: &mut RapierPhysicsBackend,
        world: &World,
        ticks: usize,
    ) -> Option<PhysContactPair> {
        let mut last = None;
        for _ in 0..ticks {
            backend.advance(world, 1.0 / 60.0);
            let mut buf = [PhysContactPair::default(); 8];
            if backend.pop_contacts(&mut buf) > 0 {
                last = Some(buf[0]);
            }
        }
        last
    }

    #[test]
    fn opted_in_body_reports_contact_while_no_opt_in_reports_none() {
        let world = World::new();

        let mut opted = RapierPhysicsBackend::new();
        let (floor, ball) = contact_scene(&mut opted, &world, 5.0);
        opted.set_contact_events(ball, true);
        let pair = run_and_collect(&mut opted, &world, 150)
            .expect("opted-in ball must report its landing contact");
        assert_eq!(unordered(pair), sorted(floor, ball));
        // Drained: the buffer is empty once popped.
        let mut buf = [PhysContactPair::default(); 8];
        assert_eq!(opted.pop_contacts(&mut buf), 0);

        let mut plain = RapierPhysicsBackend::new();
        contact_scene(&mut plain, &world, 5.0);
        assert!(
            run_and_collect(&mut plain, &world, 150).is_none(),
            "a body that never opted in must report nothing"
        );
    }

    #[test]
    fn contacts_dedup_across_substeps_into_one_pair() {
        let mut backend = RapierPhysicsBackend::new();
        let world = World::new();
        // Touching at rest, dynamic and awake: every one of the tick's five
        // substeps emits an event for the same pair.
        let (floor, ball) = contact_scene(&mut backend, &world, 2.0);
        backend.set_contact_events(ball, true);

        backend.advance(&world, 6.0 / 60.0);
        let mut buf = [PhysContactPair::default(); 8];
        let n = backend.pop_contacts(&mut buf);
        assert_eq!(n, 1, "substeps must dedup to a single pair, got {n}");
        assert_eq!(unordered(buf[0]), sorted(floor, ball));
    }

    #[test]
    fn contact_opt_in_survives_rebuild_and_remove_flushes() {
        let mut backend = RapierPhysicsBackend::new();
        let world = World::new();
        spawn_floor(&mut backend, &world);
        let ball = world.spawn();
        // Request before the body exists: applied at creation.
        backend.set_contact_events(ball, true);
        spawn_ball(&mut backend, ball, 5.0);
        assert!(
            run_and_collect(&mut backend, &world, 150).is_some(),
            "opt-in requested before body creation must apply"
        );

        // Rebuild (rescue-style remove + re-upsert) keeps reporting.
        backend.remove_body(ball);
        let mut buf = [PhysContactPair::default(); 8];
        assert_eq!(
            backend.pop_contacts(&mut buf),
            0,
            "remove flushes pending pairs"
        );
        spawn_ball(&mut backend, ball, 5.0);
        assert!(
            run_and_collect(&mut backend, &world, 150).is_some(),
            "opt-in must survive a body rebuild"
        );

        // Explicit opt-out stops reporting.
        backend.set_contact_events(ball, false);
        assert!(
            run_and_collect(&mut backend, &world, 60).is_none(),
            "disabling contact events must stop reporting"
        );
    }

    #[test]
    fn sensor_colliders_never_report_contacts() {
        let mut backend = RapierPhysicsBackend::new();
        let world = World::new();
        spawn_floor(&mut backend, &world);

        let ball = world.spawn();
        let shape = backend.create_shape(&encode_shape_ball(1.0));
        let parts = backend.create_parts(&[ColliderPart::identity(shape)]);
        let mut sensor = Collider::static_parts(parts, 1, 0xFFFF);
        sensor.body_type = BODY_TYPE_DYNAMIC;
        sensor.flags = COLLIDER_FLAG_SENSOR;
        backend.upsert_body(ball, [0.0, 0.0, 2.0], [0.0, 0.0, 0.0, 1.0], &sensor);
        backend.set_contact_events(ball, true);

        assert!(
            run_and_collect(&mut backend, &world, 60).is_none(),
            "sensors solve no contacts, so they report none"
        );
    }

    /// Despawn (entity gone) must prune the opt-in, while a temporary body
    /// removal (entity still alive, e.g. a rescue rebuild) must keep it.
    #[test]
    fn opt_in_pruned_on_despawn_but_kept_on_body_rebuild() {
        let mut backend = RapierPhysicsBackend::new();
        let world = World::new();
        let (_floor, ball) = contact_scene(&mut backend, &world, 2.0);
        backend.set_contact_events(ball, true);
        assert!(backend.contact_opt_in.contains(&ball));

        // Temporary body removal: the entity is still alive, so the opt-in and
        // its body rebuild survive.
        backend.remove_body(ball);
        backend.advance(&world, 1.0 / 60.0);
        assert!(
            backend.contact_opt_in.contains(&ball),
            "a live entity keeps its opt-in across a body removal"
        );
        spawn_ball(&mut backend, ball, 2.0);
        backend.advance(&world, 1.0 / 60.0);
        let mut buf = [PhysContactPair::default(); 8];
        assert!(
            backend.pop_contacts(&mut buf) >= 1,
            "the rebuilt body still reports contacts"
        );

        // Final despawn: the entity no longer exists, so the opt-in is pruned
        // without any explicit opt-out from the game.
        world.destroy(ball);
        backend.advance(&world, 1.0 / 60.0);
        assert!(
            !backend.contact_opt_in.contains(&ball),
            "a despawned entity is pruned from the opt-in set"
        );
    }

    /// The pair buffer is per server tick: pairs a caller leaves undrained must
    /// not survive into a later tick.
    #[test]
    fn undrained_pairs_do_not_cross_ticks() {
        let mut backend = RapierPhysicsBackend::new();
        let world = World::new();
        let (_floor, ball) = contact_scene(&mut backend, &world, 2.0);
        backend.set_contact_events(ball, true);

        // Tick 1 accumulates a contact but the caller never pops it.
        backend.advance(&world, 1.0 / 60.0);
        // Move the ball out of contact; tick 2 has no pairs of its own.
        backend.set_body_transform(ball, [0.0, 0.0, 500.0], [0.0, 0.0, 0.0, 1.0]);
        backend.advance(&world, 1.0 / 60.0);

        let mut buf = [PhysContactPair::default(); 8];
        assert_eq!(
            backend.pop_contacts(&mut buf),
            0,
            "an undrained pair from an earlier tick must not survive into this one"
        );
    }

    /// Issue 5: the excluded entity must be filtered before voxel traversal,
    /// not only on the Rapier branch; the next eligible volume wins.
    #[test]
    fn voxel_casts_exclude_volume_owner() {
        let mut backend = RapierPhysicsBackend::new();
        upsert_floor_chunk(&mut backend, ENTITY);
        // A second, deeper chunk under another entity.
        const ENTITY_B: u64 = 0xB0B;
        const ORIGIN_B: [i32; 3] = [ORIGIN[0], ORIGIN[1], ORIGIN[2] - 100];
        let abi = encode_shape_voxel_volume(ORIGIN_B, &solid_bitset(&[[5, 5, 0]]));
        let shape = backend.create_shape(&abi);
        let parts = backend.create_parts(&[ColliderPart::identity(shape)]);
        let collider = Collider::static_parts(parts, 1, 0xFFFF);
        backend.upsert_body(
            ENTITY_B,
            [ORIGIN_B[0] as f32, ORIGIN_B[1] as f32, ORIGIN_B[2] as f32],
            [0.0, 0.0, 0.0, 1.0],
            &collider,
        );

        let ray_origin = [
            ORIGIN[0] as f32 + 5.5,
            ORIGIN[1] as f32 + 5.5,
            ORIGIN[2] as f32 + 5.0,
        ];
        let hit = backend
            .cast_ray(ray_origin, [0.0, 0.0, -1.0], 200.0, 0)
            .unwrap();
        assert_eq!(hit.entity, ENTITY, "nearest volume without exclusion");
        let hit = backend
            .cast_ray(ray_origin, [0.0, 0.0, -1.0], 200.0, ENTITY)
            .unwrap();
        assert_eq!(
            hit.entity, ENTITY_B,
            "excluding the nearest owner falls through to the next volume"
        );
        assert!(
            backend
                .cast_ray(ray_origin, [0.0, 0.0, -1.0], 200.0, ENTITY_B)
                .map(|h| h.entity)
                == Some(ENTITY),
            "excluding the deeper owner still returns the nearer volume"
        );
        assert!(
            backend
                .cast_ray(ray_origin, [0.0, 0.0, -1.0], 200.0, 0)
                .is_some(),
            "sanity: an unexcluded ray hits"
        );

        let center = [ray_origin[0], ray_origin[1], ray_origin[2]];
        assert!(backend
            .cast_capsule_masked(
                center,
                0.5,
                0.5,
                [0.0, 0.0, -1.0],
                200.0,
                0,
                !categories::TERRAIN,
            )
            .is_none());
        let hit = backend
            .cast_capsule(center, 0.5, 0.5, [0.0, 0.0, -1.0], 200.0, ENTITY)
            .unwrap();
        assert_eq!(
            hit.entity, ENTITY_B,
            "capsule voxel sweep honors the exclusion too"
        );
        assert!(
            backend
                .cast_capsule(center, 0.5, 0.5, [0.0, 0.0, -1.0], 200.0, ENTITY_B)
                .map(|h| h.entity)
                == Some(ENTITY),
            "capsule: excluding the deeper owner returns the nearer one"
        );
    }

    /// `*_excluding`: two overlapping voxel leaves in front of a Rapier wall
    /// along -z. Cover rays and capsule sweeps, empty list (fast old path)
    /// and a multi-entry exclusion list skipping both leaves.
    #[test]
    fn excluding_overlapping_leaves_falls_through_to_wall() {
        let mut backend = RapierPhysicsBackend::new();
        upsert_floor_chunk(&mut backend, ENTITY);
        // Leaf B one unit nearer along -z, volumes overlap in space.
        const ENTITY_B: u64 = 0xB0B;
        const ORIGIN_B: [i32; 3] = [ORIGIN[0], ORIGIN[1], ORIGIN[2] + 1];
        let abi_b = encode_shape_voxel_volume(ORIGIN_B, &solid_bitset(&[[5, 5, 0]]));
        let shape_b = backend.create_shape(&abi_b);
        let parts_b = backend.create_parts(&[ColliderPart::identity(shape_b)]);
        backend.upsert_body(
            ENTITY_B,
            [ORIGIN_B[0] as f32, ORIGIN_B[1] as f32, ORIGIN_B[2] as f32],
            [0.0, 0.0, 0.0, 1.0],
            &Collider::static_parts(parts_b, 1, 0xFFFF),
        );
        // Rapier wall behind both leaves.
        let wall = 0x1DEA;
        let wall_shape = backend.create_shape(&encode_shape_box([4.0, 4.0, 4.0]));
        let wall_parts = backend.create_parts(&[ColliderPart::identity(wall_shape)]);
        backend.upsert_body(
            wall,
            [105.5, 205.5, -80.0],
            [0.0, 0.0, 0.0, 1.0],
            &Collider::static_parts(wall_parts, 1, 0xFFFF),
        );
        backend.step(1.0 / 60.0);

        let ray_origin = [105.5, 205.5, -40.0];
        let ray = |backend: &mut RapierPhysicsBackend, excluded: &[u64]| {
            backend
                .cast_ray_excluding(ray_origin, [0.0, 0.0, -1.0], 200.0, excluded)
                .map(|h| h.entity)
        };
        assert_eq!(ray(&mut backend, &[]), Some(ENTITY_B), "nearest leaf wins");
        assert_eq!(ray(&mut backend, &[ENTITY]), Some(ENTITY_B));
        assert_eq!(ray(&mut backend, &[ENTITY_B]), Some(ENTITY));
        assert_eq!(
            ray(&mut backend, &[ENTITY, ENTITY_B]),
            Some(wall),
            "both leaves excluded: wall behind wins"
        );
        assert_eq!(
            backend
                .cast_ray(ray_origin, [0.0, 0.0, -1.0], 200.0, 0)
                .map(|h| h.entity),
            Some(ENTITY_B),
            "old unfiltered path unchanged"
        );
        assert_eq!(
            backend
                .cast_ray(ray_origin, [0.0, 0.0, -1.0], 200.0, ENTITY_B)
                .map(|h| h.entity),
            Some(ENTITY),
            "old single-exclude path unchanged"
        );

        let center = [ray_origin[0], ray_origin[1], ray_origin[2]];
        let capsule = |backend: &mut RapierPhysicsBackend, excluded: &[u64]| {
            backend
                .cast_capsule_excluding(center, 0.5, 0.5, [0.0, 0.0, -1.0], 200.0, excluded)
                .map(|h| h.entity)
        };
        assert_eq!(capsule(&mut backend, &[]), Some(ENTITY_B));
        assert_eq!(
            capsule(&mut backend, &[ENTITY, ENTITY_B]),
            Some(wall),
            "capsule sweep skips both leaves too"
        );
    }

    /// Issue 14: linear velocity gets the same finite gate as angular, at
    /// creation and on updates; valid updates still apply.
    #[test]
    fn velocity_linear_non_finite_never_reaches_solver() {
        let (mut backend, world) = attached_backend();
        let e = world.spawn();
        let s = backend.create_shape(&encode_shape_box([1.0, 1.0, 1.0]));
        let p = backend.create_parts(&[ColliderPart::identity(s)]);
        world.set(e, backend.transform_id, transform_at([0.0; 3]));
        world.set(e, backend.rigid_body_id, dynamic_body(0.0));
        world.set(e, backend.arena_colliders_id, arena_single(p, 1));

        // Creation with NaN linear: body stays at zero, valid angular applies.
        world.set(
            e,
            backend.velocity_id,
            Velocity {
                linear: [f32::NAN, 0.0, 0.0],
                angular: [0.0, 0.0, 1.0],
            },
        );
        backend.prepare_rigid_body(&world, e);
        let &handle = backend.world.body_map.get(&e).unwrap();
        let linvel = backend.world.inner.bodies.get(handle).unwrap().linvel();
        assert!(
            linvel.abs_diff_eq(Vec3::ZERO, 1e-6),
            "NaN linear rejected at creation, got {linvel}"
        );

        // Update with infinity: rejected, solver state preserved.
        world.set(
            e,
            backend.velocity_id,
            Velocity {
                linear: [f32::INFINITY, 2.0, 0.0],
                angular: [0.0, 0.0, 1.0],
            },
        );
        backend.prepare_rigid_body(&world, e);
        let linvel = backend.world.inner.bodies.get(handle).unwrap().linvel();
        assert!(linvel.abs_diff_eq(Vec3::ZERO, 1e-6), "inf linear rejected");

        // A valid update still drives the body.
        world.set(
            e,
            backend.velocity_id,
            Velocity {
                linear: [2.0, 2.0, 0.0],
                angular: [0.0, 0.0, 1.0],
            },
        );
        backend.prepare_rigid_body(&world, e);
        let linvel = backend.world.inner.bodies.get(handle).unwrap().linvel();
        assert!(
            linvel.abs_diff_eq(Vec3::new(2.0, 2.0, 0.0), 1e-6),
            "valid linear applied, got {linvel}"
        );

        world.destroy(e);
    }

    /// Issue 19: collider→entity attribution uses the O(1) reverse map and
    /// stays correct across registration, rebuild and removal; unknown
    /// colliders attribute to 0.
    #[test]
    fn attribution_across_registration_rebuild_and_removal() {
        let mut backend = RapierPhysicsBackend::new();
        upsert_floor_chunk(&mut backend, ENTITY);

        let &handle = backend.world.body_map.get(&ENTITY).unwrap();
        let old_ch = backend.world.inner.bodies.get(handle).unwrap().colliders()[0];
        assert_eq!(
            backend.entity_for_collider(old_ch),
            ENTITY,
            "attribution right after registration"
        );

        // Rebuild (block edit → new body + collider).
        let abi = encode_shape_voxel_volume(ORIGIN, &solid_bitset(&[[5, 5, 0], [6, 5, 0]]));
        let shape = backend.create_shape(&abi);
        let parts = backend.create_parts(&[ColliderPart::identity(shape)]);
        let collider = Collider::static_parts(parts, 1, 0xFFFF);
        backend.upsert_body(
            ENTITY,
            [ORIGIN[0] as f32, ORIGIN[1] as f32, ORIGIN[2] as f32],
            [0.0, 0.0, 0.0, 1.0],
            &collider,
        );
        let &new_handle = backend.world.body_map.get(&ENTITY).unwrap();
        let new_ch = backend
            .world
            .inner
            .bodies
            .get(new_handle)
            .unwrap()
            .colliders()[0];
        assert_eq!(backend.entity_for_collider(new_ch), ENTITY, "after rebuild");
        assert!(
            !backend.body_entity.contains_key(&handle),
            "stale reverse entry for the replaced body is gone"
        );

        // Removal: the reverse map drops the entity; the stale handle
        // attributes to 0 like any unknown collider.
        backend.remove_body(ENTITY);
        assert!(
            !backend.body_entity.values().any(|&e| e == ENTITY),
            "removal clears the reverse map"
        );
        assert_eq!(
            backend.entity_for_collider(old_ch),
            0,
            "unknown (destroyed) collider attributes to 0"
        );
    }
}

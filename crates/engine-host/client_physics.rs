//! Client-side physics backend (query-only prediction support).
//!
//! The client world has no dynamic bodies: the client gamelib creates one
//! static map collider (`PhysCollider` + identity transform) and runs shared
//! pmove capsule casts against it (`v1:physics:cast_capsule`). The backend
//! therefore never integrates:
//!
//! - [`attach_client_physics`] mirrors `ServerEngine::initialize`: a real
//!   [`RapierPhysicsBackend`], `init()` + `attach_ecs(&client.world)`. The
//!   observers do all the work — `PhysCollider` OnSet inserts the static
//!   body immediately, OnRemove destroys it (map-change entity flushes stay
//!   clean, same mechanism the server's `clear_server_world` relies on).
//! - [`flush_client_physics`] runs a **zero-dt** step once per frame. That
//!   is the minimum needed for queries: Rapier registers colliders in its
//!   query BVH only during the broad-phase update, which runs inside
//!   `step`; a `dt = 0` step updates the BVH without integrating anything.
//!   No `prepare`/writeback systems are run — those bridge the
//!   `RigidBody`/`CharacterController` components the client never creates
//!   (see `ecs_sync.rs`; `attach_ecs` still registers them, harmlessly
//!   unmatched).
//!
//! Lifecycle: attached in [`Host::initialize`] (the client engine is created
//! in `Host::new`, but the backend must observe a world whose address is
//! final — the Host has been placed by then), shut down in `Host::shutdown`.
//! Attaching twice would leave the first backend's observer `ctx` dangling,
//! so it is guarded and irreversible for the lifetime of the Host.
//! Mirrors the server setup in `ServerEngine::initialize`.

use deerpunk_engine_common::physics::PhysicsBackend;
#[cfg(any(feature = "client", feature = "full"))]
use deerpunk_engine_common::physics::RapierPhysicsBackend;

use crate::physics_trace::PhysicsTraceResult;
use crate::Host;

/// Create and attach the client physics backend (client builds only; the
/// field stays `NullPhysics` on dedicated servers).
pub(crate) fn attach_client_physics(host: &mut Host) {
    if host.client_physics_attached {
        return;
    }
    #[cfg(any(feature = "client", feature = "full"))]
    {
        let mut backend = Box::new(RapierPhysicsBackend::new());
        if !backend.init() {
            log::error!("[host] client physics backend init failed; physics binds stay inert");
            return;
        }
        if let Some(client) = host.client_engine.as_ref() {
            backend.attach_ecs(&client.world);
        }
        host.client_physics = backend;
        log::info!("[host] client physics backend attached (query-only, no stepping)");
    }
    #[cfg(not(any(feature = "client", feature = "full")))]
    {
        let _ = host;
    }
    // The world observers hold a raw `ctx` into the backend; a re-attach
    // would dangle them. Attach once per Host, never reset.
    host.client_physics_attached = true;
}

/// Tear the client backend down (host shutdown; Null on dedicated servers).
pub(crate) fn shutdown_client_physics(host: &mut Host) {
    host.client_physics.shutdown();
}

/// Per-frame flush: make colliders inserted since the last call visible to
/// scene queries. Called after replication apply (so the gamelib frame's
/// casts see snapshot-applied map colliders) and after the client ECS
/// simulate (so colliders created by the gamelib are ready for the next
/// frame). Zero-dt step — no integration, no dynamic bodies; no-op on Null.
pub(crate) fn flush_client_physics(host: &mut Host) {
    // Same contact-skin cvar the server applies each tick.
    let skin = host.cvar.get_f32_or("ph_capsule_skin", 0.5);
    host.client_physics.set_capsule_skin(skin);
    host.client_physics.step(0.0);
}

/// `v1:physics:trace_line` against the client backend (mirrors the
/// `ServerThreadCtx` implementation).
#[allow(clippy::too_many_arguments)]
pub(crate) fn client_physics_trace_line(
    host: &mut Host,
    ox: f32,
    oy: f32,
    oz: f32,
    ex: f32,
    ey: f32,
    ez: f32,
    exclude_entity: u64,
    out: &mut PhysicsTraceResult,
) -> i32 {
    let origin = [ox, oy, oz];
    let delta = [ex - ox, ey - oy, ez - oz];
    let len = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    if len < 1e-6 {
        *out = PhysicsTraceResult {
            hit: 0,
            entity: 0,
            fraction: 1.0,
            point: origin,
            normal: [0.0, 0.0, 1.0],
        };
        return 0;
    }
    let dir = [delta[0] / len, delta[1] / len, delta[2] / len];
    match host
        .client_physics
        .cast_ray(origin, dir, len, exclude_entity)
    {
        Some(h) => {
            *out = PhysicsTraceResult {
                hit: 1,
                entity: h.entity,
                fraction: h.fraction,
                point: h.point,
                normal: h.normal,
            };
            1
        }
        None => {
            *out = PhysicsTraceResult {
                hit: 0,
                entity: 0,
                fraction: 1.0,
                point: [ex, ey, ez],
                normal: [0.0, 0.0, 1.0],
            };
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_common::components::TransformComponent;
    use deerpunk_engine_common::physics::{abi, categories};
    use deerpunk_engine_common::world::{ComponentDescriptor, World};
    use glam::{Quat, Vec3};

    /// Client prediction pattern, end to end (what the gamelib does through
    /// `v1:physics` + `v1:client_world` binds): attach backend → create
    /// shape + parts → spawn entity with identity transform + `PhysCollider`
    /// → one client-frame cycle (simulate + zero-dt flush) → capsule cast
    /// hits the static collider; entity destroy → cast misses again.
    #[test]
    fn client_query_only_cast_hits_static_map_collider() {
        let mut backend = RapierPhysicsBackend::new();
        assert!(backend.init());
        let world = World::new();
        backend.attach_ecs(&world);

        // Gamelib arena handles (same sequence the map collider uses).
        let abi_box = abi::encode_shape_box([64.0, 64.0, 0.5]);
        let shape = backend.create_shape(&abi_box);
        assert_ne!(shape, abi::SHAPE_HANDLE_INVALID);
        let parts = backend.create_parts(&[abi::ColliderPart::identity(shape)]);
        assert_ne!(parts, abi::PARTS_HANDLE_INVALID);

        let entity = world.spawn();
        // Transform before the collider: the OnSet observer reads the entity
        // transform for the static body pose.
        let transform_id = world.component_init::<TransformComponent>();
        world.set(
            entity,
            transform_id,
            TransformComponent {
                position: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );
        // Register by flecs NAME ("PhysCollider"), like
        // `v1:client_world:component_register` does — must land on the same
        // id the backend registered so its OnSet observer fires.
        let collider_id = world.component_init_raw(&ComponentDescriptor {
            name: "PhysCollider".to_string(),
            size: std::mem::size_of::<abi::Collider>(),
            align: std::mem::align_of::<abi::Collider>(),
            prefab_apply_user: std::ptr::null_mut(),
            prefab_apply: None,
            inspect_schema_cbor: Vec::new(),
            inspect_dump_user: std::ptr::null_mut(),
            inspect_dump_native: None,
            inspect_dump_ffi: None,
            layout_meta: Vec::new(),
        });
        world.set(
            entity,
            collider_id,
            abi::Collider::static_parts(parts, categories::TERRAIN, 0xFFFF),
        );

        // One client-frame cycle: simulate flushes observer events (static
        // body inserted), the zero-dt step registers it in the query BVH.
        world.simulate(0.0);
        backend.step(0.0);

        // Swept capsule from 10 units above the floor: the box top sits at
        // z = 0.5; with the default 0.5 contact skin the hit lands between
        // the geometry toi (8.2) and the skin-early report (7.7).
        let hit = backend
            .cast_capsule([0.0, 0.0, 10.0], 0.9, 0.4, [0.0, 0.0, -1.0], 32.0, 0)
            .expect("capsule cast must hit the static map collider");
        assert_eq!(
            hit.entity, entity,
            "hit must attribute to the collider entity"
        );
        assert!(!hit.start_solid, "cast started clear of the floor");
        assert!(
            (5.0..10.0).contains(&hit.toi),
            "toi {:.3} must land near the box top face",
            hit.toi
        );

        // Map-change path: entity destroy fires OnRemove → body removed →
        // the same cast misses again.
        world.destroy(entity);
        world.simulate(0.0);
        backend.step(0.0);
        assert!(
            backend
                .cast_capsule([0.0, 0.0, 10.0], 0.9, 0.4, [0.0, 0.0, -1.0], 32.0, 0)
                .is_none(),
            "cast must miss after the collider entity is destroyed"
        );
    }
}

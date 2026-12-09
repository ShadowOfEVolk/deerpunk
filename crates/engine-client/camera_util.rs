//! Generic camera helpers (no FPS-specific tags). Games pick cameras via [`CameraComponent::layer_mask`] + hierarchy.

use deerpunk_engine_common::components::render_layer::{render_layer_visible, RENDER_LAYER_WORLD};
use deerpunk_engine_common::components::{
    CameraComponent, TransformComponent, WorldTransformComponent,
};
use deerpunk_engine_common::physics::CHAR_EYE_HEIGHT;
use deerpunk_engine_common::transform_hierarchy::{camera_world_pose, entity_in_subtree};
use deerpunk_engine_common::world::World;
use glam::{Quat, Vec3};

use crate::client_engine::LocalViewStamp;

pub fn camera_entity_in_view(world: &World, view_root: Option<u64>, cam_entity: u64) -> bool {
    let Some(root) = view_root else {
        return true;
    };
    entity_in_subtree(world, root, cam_entity)
}

/// Primary world-layer camera under `parent` (lowest entity id wins).
pub fn find_child_camera_with_layer(
    world: &World,
    parent: u64,
    camera_layer_mask: u32,
) -> Option<u64> {
    let cid = world.component_init::<CameraComponent>();
    let mut keep = None;
    world.for_each_with_component(cid, |entity| {
        if world.get_parent(entity) != Some(parent) {
            return;
        }
        let Some(cam) = world.get::<CameraComponent>(entity, cid) else {
            return;
        };
        if !render_layer_visible(camera_layer_mask, cam.layer_mask) {
            return;
        }
        keep = Some(keep.map_or(entity, |b: u64| b.min(entity)));
    });
    keep
}

pub fn camera_world_at_entity(world: &World, entity: u64) -> Option<(Vec3, Quat)> {
    let tid = world.component_init::<TransformComponent>();
    let cid = world.component_init::<CameraComponent>();
    let local = world.get::<TransformComponent>(entity, tid)?;
    let _cam = world.get::<CameraComponent>(entity, cid)?;
    Some(camera_world_pose(world, entity, &local))
}

/// World eye + rotation of the primary world-layer camera, matching the
/// render extractor's camera selection (`render_extractor.rs`): cameras are
/// gated by [`camera_entity_in_view`] against `view_root` (the replicated
/// view entity), must have a valid [`TransformComponent`], are restricted to
/// the world layer, and the lowest `(order, entity id)` wins. The pose comes
/// from the cached [`WorldTransformComponent`] when present, falling back to
/// [`camera_world_pose`] over the local transform. Unlike
/// [`read_local_view_stamp`] this follows any active camera — a possessed
/// pawn's view camera as well as a freecam fly camera that is not parented
/// to the pawn. Powers overlays that must mirror the active view.
pub fn active_world_camera_pose(world: &World, view_root: Option<u64>) -> Option<(Vec3, Quat)> {
    let tid = world.component_init::<TransformComponent>();
    let cid = world.component_init::<CameraComponent>();
    let wtid = world.component_init::<WorldTransformComponent>();
    let mut best: Option<(u8, u64)> = None;
    world.for_each_with_component(cid, |entity| {
        if !camera_entity_in_view(world, view_root, entity) {
            return;
        }
        if world.get::<TransformComponent>(entity, tid).is_none() {
            return;
        }
        let Some(cam) = world.get::<CameraComponent>(entity, cid) else {
            return;
        };
        if !render_layer_visible(cam.layer_mask, RENDER_LAYER_WORLD) {
            return;
        }
        let key = (cam.order, entity);
        best = Some(match best {
            Some(prev) if prev <= key => prev,
            _ => key,
        });
    });
    let entity = best?.1;
    if let Some(wt) = world.get::<WorldTransformComponent>(entity, wtid) {
        return Some((wt.position, wt.rotation));
    }
    let local = world.get::<TransformComponent>(entity, tid)?;
    Some(camera_world_pose(world, entity, &local))
}

pub fn read_local_view_stamp(world: &World, pawn: u64) -> Option<LocalViewStamp> {
    let cam = find_child_camera_with_layer(world, pawn, RENDER_LAYER_WORLD)?;
    let tid = world.component_init::<TransformComponent>();
    let cid = world.component_init::<CameraComponent>();
    let local = world.get::<TransformComponent>(cam, tid)?;
    let cam_lens = world.get::<CameraComponent>(cam, cid)?;
    let body = world.get::<TransformComponent>(pawn, tid)?;
    // Quaternions end to end: the stamp carries the rotations as the game
    // wrote them; angles are re-derived only at the display/demo edges.
    Some(LocalViewStamp {
        body_rotation: body.rotation,
        local_rotation: local.rotation,
        eye_height: local.position.z,
        fov_y: cam_lens.fov_y,
    })
}

/// Demo / playback: spawn a child camera if none exists (world layer only).
pub fn ensure_child_world_camera(world: &World, parent: u64, eye_height: f32) -> u64 {
    if let Some(c) = find_child_camera_with_layer(world, parent, RENDER_LAYER_WORLD) {
        return c;
    }
    let tid = world.component_init::<TransformComponent>();
    let cid = world.component_init::<CameraComponent>();
    let eye = if eye_height > 0.0 {
        eye_height
    } else {
        CHAR_EYE_HEIGHT
    };
    let child = world.spawn_child(parent);
    world.set(
        child,
        tid,
        TransformComponent {
            position: Vec3::new(0.0, 0.0, eye),
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        },
    );
    world.set(child, cid, CameraComponent::default());
    child
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_common::components::render_layer::RENDER_LAYER_WORLD;
    /// Overlay layer bit (game-defined convention; bit 1).
    const OVERLAY_LAYER: u32 = 1 << 1;

    fn spawn_pawn_with_cameras(world: &World) -> (u64, u64, u64) {
        let tid = world.component_init::<TransformComponent>();
        let cid = world.component_init::<CameraComponent>();

        let pawn = world.spawn();
        world.set(
            pawn,
            tid,
            TransformComponent {
                position: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );

        let world_cam = world.spawn_child(pawn);
        world.set(
            world_cam,
            tid,
            TransformComponent {
                position: Vec3::new(0.0, 0.0, 1.6),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );
        world.set(
            world_cam,
            cid,
            CameraComponent {
                layer_mask: RENDER_LAYER_WORLD,
                order: 0,
                ..CameraComponent::default()
            },
        );

        let vm_cam = world.spawn_child(world_cam);
        world.set(
            vm_cam,
            tid,
            TransformComponent {
                position: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );
        world.set(
            vm_cam,
            cid,
            CameraComponent {
                layer_mask: OVERLAY_LAYER,
                order: 1,
                pass_mask: 0,
                ..CameraComponent::default()
            },
        );

        (pawn, world_cam, vm_cam)
    }

    #[test]
    fn find_child_camera_picks_lowest_entity_with_layer() {
        let world = World::new();
        let (pawn, world_cam, _) = spawn_pawn_with_cameras(&world);
        let found = find_child_camera_with_layer(&world, pawn, RENDER_LAYER_WORLD);
        assert_eq!(found, Some(world_cam));
    }

    /// The view stamp must read the angles back from the same convention the
    /// game writes: body `Rz(-yaw)`, camera local `Rx(pitch)·Ry(roll)`
    /// (glam euler tuples come back in variant order — a wrong slot read
    /// made the stamp report yaw ≈ 0 / pitch ≈ 0 for any real view).
    #[test]
    fn view_stamp_reads_yaw_pitch_roll_in_engine_convention() {
        let world = World::new();
        let (pawn, world_cam, _) = spawn_pawn_with_cameras(&world);
        let tid = world.component_init::<TransformComponent>();
        let yaw = 2.0_f32;
        let pitch = 0.3_f32;
        let roll = 0.1_f32;
        let body = world.get::<TransformComponent>(pawn, tid).unwrap();
        world.set(
            pawn,
            tid,
            TransformComponent {
                rotation: Quat::from_rotation_z(-yaw),
                ..body
            },
        );
        let cam_tf = world.get::<TransformComponent>(world_cam, tid).unwrap();
        world.set(
            world_cam,
            tid,
            TransformComponent {
                rotation: Quat::from_rotation_x(pitch) * Quat::from_rotation_y(roll),
                ..cam_tf
            },
        );
        let stamp = read_local_view_stamp(&world, pawn).unwrap();
        assert!((stamp.yaw() - yaw).abs() < 1e-5, "yaw: {}", stamp.yaw());
        assert!(
            (stamp.pitch() - pitch).abs() < 1e-5,
            "pitch: {}",
            stamp.pitch()
        );
        assert!((stamp.roll() - roll).abs() < 1e-5, "roll: {}", stamp.roll());
    }

    #[test]
    fn camera_entity_in_view_requires_pawn_subtree() {
        let world = World::new();
        let (pawn, world_cam, vm_cam) = spawn_pawn_with_cameras(&world);
        assert!(camera_entity_in_view(&world, Some(pawn), world_cam));
        assert!(camera_entity_in_view(&world, Some(pawn), vm_cam));
        let other = world.spawn();
        assert!(!camera_entity_in_view(&world, Some(pawn), other));
    }

    fn spawn_flycam(world: &World, order: u8) -> u64 {
        let tid = world.component_init::<TransformComponent>();
        let cid = world.component_init::<CameraComponent>();
        let fly = world.spawn();
        world.set(
            fly,
            tid,
            TransformComponent {
                position: Vec3::new(10.0, 0.0, 5.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );
        world.set(
            fly,
            cid,
            CameraComponent {
                layer_mask: RENDER_LAYER_WORLD,
                order,
                ..CameraComponent::default()
            },
        );
        fly
    }

    #[test]
    fn active_world_camera_pose_lower_order_outside_view_root_loses_to_possessed() {
        let world = World::new();
        let (pawn, world_cam, _) = spawn_pawn_with_cameras(&world);
        let cid = world.component_init::<CameraComponent>();
        let mut cam = world.get::<CameraComponent>(world_cam, cid).unwrap();
        cam.order = 5;
        world.set(world_cam, cid, cam);
        // Cached world transform differs from the local transform (1.6 eye):
        // the helper must prefer the cached pose, like the extractor.
        let wtid = world.component_init::<WorldTransformComponent>();
        world.set(
            world_cam,
            wtid,
            WorldTransformComponent {
                position: Vec3::new(1.0, 2.0, 3.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );

        // Lower order (0) but outside the possessed view root: must lose.
        let fly = spawn_flycam(&world, 0);

        let (pos, rot) = active_world_camera_pose(&world, Some(pawn)).unwrap();
        assert_eq!(pos, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(rot, Quat::IDENTITY);
        assert_ne!(fly, 0);
    }

    #[test]
    fn active_world_camera_pose_ungated_flycam_wins() {
        let world = World::new();
        let (_, world_cam, _) = spawn_pawn_with_cameras(&world);
        let cid = world.component_init::<CameraComponent>();
        let mut cam = world.get::<CameraComponent>(world_cam, cid).unwrap();
        cam.order = 5;
        world.set(world_cam, cid, cam);

        // No view root: the ungated flycam with the lowest order wins, via
        // the camera_world_pose fallback (no cached world transform).
        spawn_flycam(&world, 0);

        let (pos, rot) = active_world_camera_pose(&world, None).unwrap();
        assert_eq!(pos, Vec3::new(10.0, 0.0, 5.0));
        assert_eq!(rot, Quat::IDENTITY);
    }

    #[test]
    fn ensure_child_world_camera_is_idempotent() {
        let world = World::new();
        let pawn = world.spawn();
        let a = ensure_child_world_camera(&world, pawn, 1.7);
        let b = ensure_child_world_camera(&world, pawn, 1.7);
        assert_eq!(a, b);
    }
}

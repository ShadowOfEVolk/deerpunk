use glam::{Quat, Vec3};

use deerpunk_engine_common::components::render_layer::RENDER_LAYER_WORLD;
use deerpunk_engine_common::components::{ColorLoad, DepthAttachment, DepthLoad, DepthTargetId};
use deerpunk_engine_common::resource::mesh_handle::MeshHandle;

use crate::aabb::Aabb;
use crate::cull::CullScratch;
use crate::gpu_scene::{GpuScene, SceneRecord, SCENE_FLAG_HIDDEN, SCENE_FLAG_PRE_CULLED};
use crate::snapshot::{cam_features, CameraDefinition, RenderScene, RenderTarget, SkyDraw};

/// Overlay layer bit (game-defined convention; bit 1).
const OVERLAY_LAYER: u32 = 1 << 1;
const OVERLAY_DEPTH: DepthTargetId = DepthTargetId(1);

const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn record(layer_mask: u32, bounds: Aabb, entity_id: u64) -> SceneRecord<'static> {
    SceneRecord {
        mesh: MeshHandle::from_parts(1, 1),
        shader_id: 1,
        material_id: 1,
        uniform_aux: 0,
        layer_mask,
        model: IDENTITY,
        bounds,
        entity_id,
        batchable: false,
        flags: 0,
        bins: &[],
    }
}

/// A world chunk on the world layer and a small overlay object on the overlay
/// layer, plus two cameras (world + overlay) looking at the chunk.
fn test_scene_two_cameras() -> (RenderScene, GpuScene) {
    let chunk = Aabb::from_min_max(Vec3::ZERO, Vec3::splat(16.0));
    let hand = Aabb::from_min_max(Vec3::new(-0.2, -0.2, -0.2), Vec3::splat(0.2));

    let mut scene = GpuScene::new();
    let chunk_slot = scene
        .insert(record(RENDER_LAYER_WORLD, chunk, 1))
        .expect("chunk slot");
    let hand_slot = scene
        .insert(record(OVERLAY_LAYER, hand, 2))
        .expect("hand slot");

    let mut geo = crate::snapshot::SceneGeometry::default();
    geo.sky = Some(SkyDraw {
        scene_sun: [0.0, 0.0, 1.0, 1.0],
        sun_dir: [0.0, 0.0, 1.0],
        camera_pos: [0.0; 3],
        params: [0.0; 32],
        sky_color: [0.5, 0.6, 0.7],
        zenith: [0.2, 0.4, 0.8],
    });
    geo.refresh_cull_serial();

    let eye = Vec3::new(8.0, -20.0, 10.0);
    let mut render_scene = RenderScene::new();
    render_scene.cull.enabled = true;
    render_scene.push_camera(CameraDefinition {
        position: eye.to_array(),
        rotation: Quat::IDENTITY,
        fov_y: 70.0_f32.to_radians(),
        near: 0.1,
        far: 512.0,
        target: RenderTarget::Surface,
        layer_mask: RENDER_LAYER_WORLD,
        order: 0,
        pass_mask: cam_features::WORLD_DEFAULT,
        color_load: ColorLoad::Clear,
        depth: DepthAttachment::owned(DepthTargetId(0)),
        dirty: true,
    });
    render_scene.push_camera(CameraDefinition {
        position: eye.to_array(),
        rotation: Quat::IDENTITY,
        fov_y: 70.0_f32.to_radians(),
        near: 0.02,
        far: 48.0,
        target: RenderTarget::Surface,
        layer_mask: OVERLAY_LAYER,
        order: 1,
        pass_mask: cam_features::DEFAULT_OVERLAY,
        color_load: ColorLoad::Load,
        depth: DepthAttachment::owned(OVERLAY_DEPTH),
        dirty: true,
    });
    render_scene.set_geometry(geo);
    let _ = (chunk_slot, hand_slot);
    (render_scene, scene)
}

#[test]
fn build_snapshots_uses_frustum_for_all_cameras() {
    let (scene, gpu) = test_scene_two_cameras();
    let mut scratch = CullScratch::new();
    let snaps = scene.build_snapshots(16.0 / 9.0, &mut scratch, &gpu);
    assert_eq!(snaps.len(), 2);
    assert!(snaps.iter().all(|s| s.frustum_culled));
}

#[test]
fn layer_mask_splits_world_and_stack_slots() {
    let (scene, gpu) = test_scene_two_cameras();
    let mut scratch = CullScratch::new();
    let snaps = scene.build_snapshots(16.0 / 9.0, &mut scratch, &gpu);
    // The chunk is the only slot on the world layer, the hand object the only
    // one on the overlay layer.
    assert_eq!(snaps[0].visible_slots.len(), 1);
    assert_eq!(
        gpu.entry(snaps[0].visible_slots[0]).meta.layer_mask,
        RENDER_LAYER_WORLD
    );
    assert_eq!(snaps[1].visible_slots.len(), 1);
    assert_eq!(
        gpu.entry(snaps[1].visible_slots[0]).meta.layer_mask,
        OVERLAY_LAYER
    );
}

#[test]
fn camera_definition_carries_order_and_features() {
    let (scene, _gpu) = test_scene_two_cameras();
    assert_eq!(scene.cameras[0].order, 0);
    assert_eq!(scene.cameras[1].order, 1);
    assert_eq!(scene.cameras[0].pass_mask, cam_features::WORLD_DEFAULT);
    assert_eq!(scene.cameras[1].pass_mask, cam_features::DEFAULT_OVERLAY);
}

#[test]
fn behind_camera_world_slot_culled_even_with_matching_layer() {
    let (mut scene, gpu) = test_scene_two_cameras();
    scene.cameras[0].position = [8.0, 20.0, 10.0];
    let mut scratch = CullScratch::new();
    let snaps = scene.build_snapshots(16.0 / 9.0, &mut scratch, &gpu);
    assert!(snaps[0].visible_slots.is_empty());
}

#[test]
fn snapshot_camera_pos_matches_definition_not_remapped() {
    let (scene, gpu) = test_scene_two_cameras();
    let mut scratch = CullScratch::new();
    let snaps = scene.build_snapshots(16.0 / 9.0, &mut scratch, &gpu);
    assert_eq!(snaps[0].camera_pos, scene.cameras[0].position);
    assert_eq!(snaps[1].camera_pos, scene.cameras[1].position);
}

#[test]
fn overlay_camera_has_own_depth_and_loads_color() {
    // Regression for the z-fight root cause: the overlay (viewmodel) camera must
    // (a) keep the world HDR color (Load) so it draws on top, and
    // (b) own a separate depth target so its different near plane never corrupts
    // the world depth buffer. The world camera clears color and owns the world depth.
    let (scene, gpu) = test_scene_two_cameras();
    let mut scratch = CullScratch::new();
    let snaps = scene.build_snapshots(16.0 / 9.0, &mut scratch, &gpu);

    // World camera (order 0).
    assert_eq!(snaps[0].color_load, ColorLoad::Clear);
    assert_eq!(snaps[0].depth.target, DepthTargetId(0));
    assert_eq!(snaps[0].depth.load, DepthLoad::Clear(1.0));
    assert_eq!(snaps[0].pass_mask, cam_features::WORLD_DEFAULT);

    // Overlay camera (order 1): own depth, loads color, mesh-only.
    assert_eq!(snaps[1].color_load, ColorLoad::Load);
    assert_eq!(snaps[1].depth.target, OVERLAY_DEPTH);
    assert_ne!(snaps[1].depth.target, snaps[0].depth.target);
    assert_eq!(snaps[1].depth.load, DepthLoad::Clear(1.0));
    assert_eq!(snaps[1].pass_mask, cam_features::DEFAULT_OVERLAY);
}

#[test]
fn hidden_slots_are_not_visible() {
    let (scene, mut gpu) = test_scene_two_cameras();
    let world_slot = gpu
        .live_slots()
        .find(|&slot| gpu.entry(slot).meta.layer_mask == RENDER_LAYER_WORLD)
        .expect("world slot");
    gpu.set_hidden(world_slot, true);
    let mut scratch = CullScratch::new();
    let snaps = scene.build_snapshots(16.0 / 9.0, &mut scratch, &gpu);
    assert!(
        !snaps[0].visible_slots.contains(&world_slot),
        "a hidden slot must not be listed for a matching-layer camera"
    );
    gpu.set_hidden(world_slot, false);
    let snaps = scene.build_snapshots(16.0 / 9.0, &mut scratch, &gpu);
    assert!(snaps[0].visible_slots.contains(&world_slot));
}

#[test]
fn pre_culled_slots_skip_the_frustum_test() {
    let (mut scene, mut gpu) = test_scene_two_cameras();
    scene.cameras[0].position = [8.0, 20.0, 10.0]; // behind the chunk
    let world_slot = gpu
        .live_slots()
        .find(|&slot| gpu.entry(slot).meta.layer_mask == RENDER_LAYER_WORLD)
        .expect("world slot");
    gpu.entry_mut(world_slot).meta.flags |= SCENE_FLAG_PRE_CULLED;
    let mut scratch = CullScratch::new();
    let snaps = scene.build_snapshots(16.0 / 9.0, &mut scratch, &gpu);
    assert!(
        snaps[0].visible_slots.contains(&world_slot),
        "pre-culled slots are kept untested"
    );

    // ... but the hidden flag still wins over the pre-culled flag.
    gpu.entry_mut(world_slot).meta.flags |= SCENE_FLAG_HIDDEN;
    let snaps = scene.build_snapshots(16.0 / 9.0, &mut scratch, &gpu);
    assert!(!snaps[0].visible_slots.contains(&world_slot));
}

#[test]
fn slot_cull_cache_keys_on_scene_epoch() {
    let (scene, mut gpu) = test_scene_two_cameras();
    let mut scratch = CullScratch::new();
    let layer = scene.cameras[0].layer_mask;
    let view_proj = scene.cameras[0].projection_matrix(16.0 / 9.0) * scene.cameras[0].view_matrix();

    // Two builds of the same camera within one epoch: the second hits the cache.
    let _ = crate::cull::cull_mesh_indices(
        &gpu,
        &crate::cull::CullCamera {
            view_proj,
            layer_mask: layer,
        },
        &mut scratch,
    );
    let hits_before = scratch.slot_cache_hits;
    let _ = crate::cull::cull_mesh_indices(
        &gpu,
        &crate::cull::CullCamera {
            view_proj,
            layer_mask: layer,
        },
        &mut scratch,
    );
    assert_eq!(
        scratch.slot_cache_hits,
        hits_before + 1,
        "same view/layer/epoch must hit"
    );

    // Any scene mutation (epoch) invalidates the cached visibility.
    let slot = gpu.live_slots().next().expect("slot");
    gpu.update_transform(
        slot,
        IDENTITY,
        Aabb::from_min_max(Vec3::ZERO, Vec3::splat(16.0)),
    );
    let _ = crate::cull::cull_mesh_indices(
        &gpu,
        &crate::cull::CullCamera {
            view_proj,
            layer_mask: layer,
        },
        &mut scratch,
    );
    assert_eq!(
        scratch.slot_cache_hits,
        hits_before + 1,
        "epoch change must miss the cache"
    );
}

#[test]
fn transient_slots_are_culled_like_persistent_ones() {
    let (scene, mut gpu) = test_scene_two_cameras();
    // Simulate this frame's prepare-system submit: a transient slot on the
    // world layer, in front of the camera, plus one behind it (the camera at
    // y = -20 looks toward +y).
    let front = gpu
        .push_transient(record(
            RENDER_LAYER_WORLD,
            Aabb::from_min_max(Vec3::splat(-2.0), Vec3::splat(2.0)),
            10,
        ))
        .expect("front slot");
    let behind = gpu
        .push_transient(record(
            RENDER_LAYER_WORLD,
            Aabb::from_min_max(Vec3::new(8.0, -44.0, -2.0), Vec3::new(12.0, -40.0, 2.0)),
            11,
        ))
        .expect("behind slot");

    let mut scratch = CullScratch::new();
    let snaps = scene.build_snapshots(16.0 / 9.0, &mut scratch, &gpu);
    assert!(
        snaps[0].visible_slots.contains(&front),
        "this frame's transient submits are visible from matching-layer cameras"
    );
    assert!(
        !snaps[0].visible_slots.contains(&behind),
        "the behind-camera transient is culled"
    );
}

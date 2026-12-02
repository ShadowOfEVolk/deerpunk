use glam::{Quat, Vec3};

use deerpunk_engine_common::components::render_layer::RENDER_LAYER_WORLD;
use deerpunk_engine_common::components::{ColorLoad, DepthAttachment, DepthLoad, DepthTargetId};

use crate::cull::CullScratch;
use crate::snapshot::{cam_features, CameraDefinition, RenderScene, RenderTarget, SkyDraw};

/// Overlay layer bit (game-defined convention; bit 1).
const OVERLAY_LAYER: u32 = 1 << 1;
const OVERLAY_DEPTH: DepthTargetId = DepthTargetId(1);

/// A world camera and an overlay camera (own layer, near plane and depth).
fn test_scene_two_cameras() -> RenderScene {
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
    render_scene
}

#[test]
fn camera_definition_carries_order_and_features() {
    let scene = test_scene_two_cameras();
    assert_eq!(scene.cameras[0].order, 0);
    assert_eq!(scene.cameras[1].order, 1);
    assert_eq!(scene.cameras[0].pass_mask, cam_features::WORLD_DEFAULT);
    assert_eq!(scene.cameras[1].pass_mask, cam_features::DEFAULT_OVERLAY);
}

#[test]
fn snapshots_carry_per_camera_layers_and_mesh_clip_matrix() {
    // Static slot visibility is the GPU cull's job now; the snapshot carries
    // what the cull dispatch needs (layer mask, camera matrices) per camera.
    let scene = test_scene_two_cameras();
    let mut scratch = CullScratch::new();
    let snaps = scene.build_snapshots(16.0 / 9.0, &mut scratch);
    assert_eq!(snaps.len(), 2);
    assert_eq!(snaps[0].layer_mask, RENDER_LAYER_WORLD);
    assert_eq!(snaps[1].layer_mask, OVERLAY_LAYER);
    let expected = deerpunk_engine_common::coord::view_proj_world_mesh_clip(
        scene.cameras[0].projection_matrix(16.0 / 9.0),
        scene.cameras[0].rotation,
    );
    assert_eq!(snaps[0].view_proj, expected);
    assert_eq!(
        snaps[0].inv_view_proj,
        (scene.cameras[0].projection_matrix(16.0 / 9.0) * scene.cameras[0].view_matrix()).inverse()
    );
}

#[test]
fn snapshot_camera_pos_matches_definition_not_remapped() {
    let scene = test_scene_two_cameras();
    let mut scratch = CullScratch::new();
    let snaps = scene.build_snapshots(16.0 / 9.0, &mut scratch);
    assert_eq!(snaps[0].camera_pos, scene.cameras[0].position);
    assert_eq!(snaps[1].camera_pos, scene.cameras[1].position);
}

#[test]
fn overlay_camera_has_own_depth_and_loads_color() {
    // Regression for the z-fight root cause: the overlay (viewmodel) camera must
    // (a) keep the world HDR color (Load) so it draws on top, and
    // (b) own a separate depth target so its different near plane never corrupts
    // the world depth buffer. The world camera clears color and owns the world depth.
    let scene = test_scene_two_cameras();
    let mut scratch = CullScratch::new();
    let snaps = scene.build_snapshots(16.0 / 9.0, &mut scratch);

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
fn skinned_cull_keeps_matching_layer_and_visible_bounds() {
    // The skinned draw list keeps its small CPU test until the GPU scene
    // covers skinned slots: a world-layer draw in front of the camera is
    // kept, an off-layer or behind-camera draw is dropped.
    let mut scene = test_scene_two_cameras();
    scene.geometry.skinned_mesh_draws = vec![
        // In front (camera at y = -20 looks toward +y), world layer.
        skinned(
            RENDER_LAYER_WORLD,
            crate::aabb::Aabb::from_min_max(Vec3::splat(-2.0), Vec3::splat(2.0)),
        ),
        // Behind the camera, matching layer.
        skinned(
            RENDER_LAYER_WORLD,
            crate::aabb::Aabb::from_min_max(
                Vec3::new(8.0, -44.0, -2.0),
                Vec3::new(12.0, -40.0, 2.0),
            ),
        ),
        // In front, overlay layer only.
        skinned(
            OVERLAY_LAYER,
            crate::aabb::Aabb::from_min_max(Vec3::splat(-1.0), Vec3::splat(1.0)),
        ),
    ];
    scene.geometry.refresh_cull_serial();

    let mut scratch = CullScratch::new();
    let snaps = scene.build_snapshots(16.0 / 9.0, &mut scratch);
    assert_eq!(snaps[0].visible_skinned, vec![0]);
    // The overlay camera sees only the overlay draw (and it is in range).
    assert_eq!(snaps[1].visible_skinned, vec![2]);
}

fn skinned(layer_mask: u32, bounds: crate::aabb::Aabb) -> crate::snapshot::SkinnedMeshDraw {
    crate::snapshot::SkinnedMeshDraw {
        mesh: deerpunk_engine_common::resource::mesh_handle::MeshHandle::from_parts(1, 1),
        model_mat: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        layer_mask,
        material_id: 1,
        shader_id: 1,
        bone_buffer: 0,
        world_bounds: bounds,
        entity_id: 7,
    }
}

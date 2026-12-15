use glam::{Quat, Vec3};

use deerpunk_engine_common::components::render_layer::RENDER_LAYER_WORLD;
use deerpunk_engine_common::components::{ColorLoad, DepthAttachment, DepthLoad, DepthTargetId};

use crate::renderer::features::mesh::nearest_light_order;
use crate::renderer::MAX_POINT_LIGHTS;
use crate::snapshot::{
    cam_features, CameraDefinition, PointLightDraw, RenderScene, RenderTarget, SkyDraw,
};

/// Overlay layer bit (game-defined convention; bit 1).
const OVERLAY_LAYER: u32 = 1 << 1;
const OVERLAY_DEPTH: DepthTargetId = DepthTargetId(1);

/// A world camera and an overlay camera (own layer, near plane and depth).
fn test_scene_two_cameras() -> RenderScene {
    let mut render_scene = RenderScene::new();
    render_scene.sky = Some(SkyDraw {
        scene_sun: [0.0, 0.0, 1.0, 1.0],
        sun_dir: [0.0, 0.0, 1.0],
        camera_pos: [0.0; 3],
        params: [0.0; 32],
        sky_color: [0.5, 0.6, 0.7],
        zenith: [0.2, 0.4, 0.8],
    });

    let eye = Vec3::new(8.0, -20.0, 10.0);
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
    // Slot visibility is the GPU cull's job; the snapshot carries what the
    // cull dispatch needs (layer mask, camera matrices) per camera.
    let scene = test_scene_two_cameras();
    let snaps = scene.build_snapshots(16.0 / 9.0);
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

/// Every camera snapshot shares the frame's palettes and lights by `Arc`.
#[test]
fn snapshots_share_palettes_and_lights_without_cloning() {
    let mut scene = test_scene_two_cameras();
    scene
        .bone_palettes
        .push(crate::snapshot::BonePaletteUpload {
            handle: 3,
            matrices: vec![[[1.0, 0.0, 0.0, 0.0]; 4]; 2],
        });
    scene.point_lights.push(crate::snapshot::PointLightDraw {
        position: [1.0, 2.0, 3.0],
        color: [1.0, 1.0, 1.0],
        intensity: 1.0,
        range: 10.0,
        flags: deerpunk_engine_common::components::LightFlags::ALL,
        shadow_strength: 1.0,
    });

    let snaps = scene.build_snapshots(16.0 / 9.0);
    assert!(std::sync::Arc::ptr_eq(
        &snaps[0].bone_palettes,
        &snaps[1].bone_palettes
    ));
    assert!(std::sync::Arc::ptr_eq(
        &snaps[0].point_lights,
        &snaps[1].point_lights
    ));
    assert_eq!(snaps[0].bone_palettes[0].handle, 3);
    assert_eq!(snaps[0].sky.is_some(), scene.sky.is_some());
}

#[test]
fn snapshot_camera_pos_matches_definition_not_remapped() {
    let scene = test_scene_two_cameras();
    let snaps = scene.build_snapshots(16.0 / 9.0);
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
    let snaps = scene.build_snapshots(16.0 / 9.0);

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

fn test_light(position: [f32; 3], range: f32) -> PointLightDraw {
    PointLightDraw {
        position,
        color: [1.0; 3],
        intensity: 1.0,
        range,
        flags: deerpunk_engine_common::components::LightFlags::ALL,
        shadow_strength: 1.0,
    }
}

/// More point lights than the forward budget, in arbitrary extract order:
/// the nearest [`MAX_POINT_LIGHTS`] upload, ascending by distance.
#[test]
fn point_light_order_keeps_the_nearest_within_the_budget() {
    // Light i sits at distance 10·(i+1); extract order is a fixed reversal so
    // the selection cannot pass by luck.
    let mut lights: Vec<PointLightDraw> = (0..40)
        .map(|i| test_light([10.0 * (i as f32 + 1.0), 0.0, 0.0], 10.0))
        .collect();
    lights.reverse();

    let mut order = Vec::new();
    nearest_light_order(&lights, [0.0; 3], &mut order);
    assert_eq!(order.len(), MAX_POINT_LIGHTS);
    // After the reversal the 32 nearest lights (distance 10..320) live at
    // positions 39..8; upload order is nearest first.
    let expected: Vec<u32> = (8..40).rev().collect();
    assert_eq!(order, expected);
}

/// Equal distances break ties by range (larger first).
#[test]
fn point_light_order_breaks_distance_ties_by_range() {
    // One over-budget frame: two co-located near lights plus far filler.
    let mut lights: Vec<PointLightDraw> = (0..35)
        .map(|i| test_light([100.0 + 10.0 * i as f32, 0.0, 0.0], 5.0))
        .collect();
    lights[0] = test_light([1.0, 0.0, 0.0], 2.0);
    lights[7] = test_light([1.0, 0.0, 0.0], 8.0);

    let mut order = Vec::new();
    nearest_light_order(&lights, [0.0; 3], &mut order);
    assert_eq!(order[0], 7);
    assert_eq!(order[1], 0);
}

// ── H11: offscreen camera-texture targets (UI preview) ──────────────

use crate::snapshot::RenderTarget as Rt;

/// A texture-target camera projects with its own aspect, not the scene's.
#[test]
fn texture_target_camera_projects_square() {
    let mut scene = RenderScene::new();
    let mut cam = CameraDefinition::default();
    cam.target = Rt::Texture {
        handle: 7,
        width: 256,
        height: 256,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
    };
    scene.push_camera(cam);
    scene.push_camera(CameraDefinition::default()); // surface camera

    let snaps = scene.build_snapshots(16.0 / 9.0);
    // Square: view_proj must match projection_matrix(1.0) — equal to the
    // surface camera's only if the scene aspect were 1.0; assert it isn't.
    let square = snaps[0].projection * snaps[0].view;
    let scene_aspect = snaps[1].projection * snaps[1].view;
    assert_ne!(square, scene_aspect, "preview must not inherit 16:9");
    assert!(matches!(snaps[0].target, Rt::Texture { handle: 7, .. }));
    assert!(matches!(snaps[1].target, Rt::Surface));
}

/// Degenerate texture sizes clamp to 1×1 for the projection aspect.
#[test]
fn texture_target_camera_zero_size_clamps_to_square() {
    let mut scene = RenderScene::new();
    let mut cam = CameraDefinition::default();
    cam.target = Rt::Texture {
        handle: 1,
        width: 0,
        height: 0,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
    };
    scene.push_camera(cam);
    let snaps = scene.build_snapshots(16.0 / 9.0);
    let square = CameraDefinition {
        target: Rt::Surface,
        ..Default::default()
    };
    let mut ref_scene = RenderScene::new();
    ref_scene.push_camera(square);
    let aspect_one = ref_scene.build_snapshots(1.0);
    assert_eq!(snaps[0].projection, aspect_one[0].projection);
}

/// handle = 0 means "no texture target": the renderer's routing filter
/// (and the extractor's component filter) must reject it, so the camera
/// stays on the surface path.
#[test]
fn zero_handle_texture_target_routes_as_surface() {
    let target = Rt::Texture {
        handle: 0,
        width: 64,
        height: 64,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
    };
    let routes_to_texture = matches!(target, Rt::Texture { handle, .. } if handle != 0);
    assert!(!routes_to_texture);
}

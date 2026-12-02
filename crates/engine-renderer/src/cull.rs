//! Skinned-draw frustum culling — outputs geometry indices into a reusable
//! scratch buffer.
//!
//! Static scene slots are not culled here: the GPU cull dispatch
//! (`renderer/features/gpu_cull.rs`) turns the persistent scene into indirect
//! draw commands. Skinned draws stay CPU-side until the GPU scene covers them
//! (a later stage), so their small linear test lives here: same view, same
//! draw-list fingerprint → the previous indices are reused without retesting.

use glam::Mat4;

use deerpunk_engine_common::components::render_layer::render_layer_visible;

use crate::aabb::Aabb;
use crate::frustum::Frustum;
use crate::snapshot::SkinnedMeshDraw;

/// Per-frame reuse: visible skinned indices, plus the result cache and the
/// `build_snapshots` timings.
#[derive(Default)]
pub struct CullScratch {
    /// Visible skinned geometry indices of the last cull (moved into the
    /// camera snapshot; the capacity is handed back after packing).
    pub visible_skinned: Vec<u32>,
    /// Skinned-result cache (draw list fingerprint serial + view).
    skinned_cache_valid: bool,
    skinned_last_view_proj: Mat4,
    skinned_cache_serial: u64,
    /// Last [`crate::snapshot::RenderScene::build_snapshots`] frustum pass (ms).
    pub last_frustum_ms: f32,
    /// Matrix / clone work in `build_snapshots` excluding frustum (ms).
    pub last_assemble_ms: f32,
}

impl CullScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset_build_timing(&mut self) {
        self.last_frustum_ms = 0.0;
        self.last_assemble_ms = 0.0;
    }
}

pub fn mesh_local_bounds(mesh: &deerpunk_engine_common::resource::mesh::Mesh) -> Aabb {
    assert!(
        mesh.has_local_bounds(),
        "mesh local AABB is an invariant (set at upload)"
    );
    Aabb::from_min_max(
        glam::Vec3::from_array(mesh.bounds_min),
        glam::Vec3::from_array(mesh.bounds_max),
    )
}

pub fn world_bounds(model: Mat4, mesh: &deerpunk_engine_common::resource::mesh::Mesh) -> Aabb {
    mesh_local_bounds(mesh).transform(model)
}

pub struct CullCamera {
    pub view_proj: Mat4,
    pub layer_mask: u32,
}

/// Visible skinned draws (linear; the list is small). Result cached while the
/// view and the skinned fingerprint serial are unchanged.
pub fn cull_skinned_indices(
    draws: &[SkinnedMeshDraw],
    cam: &CullCamera,
    cull_serial: u64,
    scratch: &mut CullScratch,
) -> (u32, u32) {
    if scratch.skinned_cache_valid
        && scratch.skinned_last_view_proj == cam.view_proj
        && scratch.skinned_cache_serial == cull_serial
        && !scratch.visible_skinned.is_empty()
    {
        return (draws.len() as u32, scratch.visible_skinned.len() as u32);
    }
    scratch.skinned_cache_valid = true;
    scratch.skinned_last_view_proj = cam.view_proj;
    scratch.skinned_cache_serial = cull_serial;

    let frustum = Frustum::from_view_proj(cam.view_proj);
    scratch.visible_skinned.clear();
    for (i, d) in draws.iter().enumerate() {
        if render_layer_visible(d.layer_mask, cam.layer_mask)
            && frustum.intersects_aabb(&d.world_bounds)
        {
            scratch.visible_skinned.push(i as u32);
        }
    }
    (draws.len() as u32, scratch.visible_skinned.len() as u32)
}

/// Fingerprint of the skinned draw list (bounds + stable keys) — the cull
/// serial covers skinned draws only.
pub fn scene_geometry_cull_serial(geometry: &crate::snapshot::SceneGeometry) -> u64 {
    let mut h = geometry.skinned_mesh_draws.len() as u64;
    for (i, d) in geometry.skinned_mesh_draws.iter().enumerate() {
        let key = if d.entity_id != 0 {
            d.entity_id
        } else {
            i as u64 | (1u64 << 63)
        };
        h = h.wrapping_mul(31).wrapping_add(key);
        let b = d.world_bounds;
        if b.is_valid() {
            h ^= b.min.x.to_bits() as u64;
            h ^= b.min.y.to_bits() as u64;
            h ^= b.min.z.to_bits() as u64;
            h ^= b.max.x.to_bits() as u64;
            h ^= b.max.y.to_bits() as u64;
            h ^= b.max.z.to_bits() as u64;
        }
    }
    h
}

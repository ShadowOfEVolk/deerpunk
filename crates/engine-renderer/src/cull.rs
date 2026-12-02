//! Frustum culling — outputs scene slot ids / skinned draw indices into a
//! reusable scratch buffer.
//!
//! Static culling walks the scene slots linearly (thousands of AABB tests per
//! camera) and keeps the last result: same `view_proj`, layer mask, and scene
//! epoch → the previous `visible_slots` are reused without retesting.

use glam::Mat4;

use deerpunk_engine_common::components::render_layer::render_layer_visible;

use crate::aabb::Aabb;
use crate::frustum::Frustum;
use crate::gpu_scene::{GpuScene, SceneSlot, SCENE_FLAG_HIDDEN, SCENE_FLAG_PRE_CULLED};
use crate::snapshot::SkinnedMeshDraw;

/// Default broad-phase cell hint (world units; legacy cvar, kept for compat).
pub const DEFAULT_CELL_SIZE: f32 = 32.0;

#[derive(Clone, Copy, Debug, Default)]
pub struct CullStats {
    /// Live scene slots considered.
    pub mesh_total: u32,
    /// Slots that passed the camera tests.
    pub mesh_visible: u32,
    pub skinned_total: u32,
    pub skinned_visible: u32,
}

/// Per-frame reuse: visible slot ids + skinned indices, plus the result caches.
#[derive(Default)]
pub struct CullScratch {
    /// Visible static scene slots of the last cull (moved into the snapshot).
    pub visible_slots: Vec<SceneSlot>,
    pub visible_skinned: Vec<u32>,
    /// Slot-result cache: valid while view, layer, and scene epoch are unchanged.
    slots_cache_valid: bool,
    last_view_proj: Mat4,
    last_layer_mask: u32,
    last_scene_epoch: u64,
    cached_slot_total: u32,
    cached_slot_visible: u32,
    /// Diagnostics for tests (`r_speeds`): how often the slot cache answered.
    pub(crate) slot_cache_hits: u32,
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

/// World bounds of a slot's meta row.
fn slot_bounds(scene: &GpuScene, slot: SceneSlot) -> Aabb {
    let meta = &scene.entry(slot).meta;
    Aabb::from_min_max(
        glam::Vec3::from_array(meta.bounds_min),
        glam::Vec3::from_array(meta.bounds_max),
    )
}

/// Layer / hidden / pre-culled / frustum test for one persistent slot.
fn slot_visible(scene: &GpuScene, slot: SceneSlot, cam: &CullCamera, frustum: &Frustum) -> bool {
    let meta = &scene.entry(slot).meta;
    if meta.flags & SCENE_FLAG_HIDDEN != 0 {
        return false;
    }
    if !render_layer_visible(meta.layer_mask, cam.layer_mask) {
        return false;
    }
    if meta.flags & SCENE_FLAG_PRE_CULLED != 0 {
        return true;
    }
    frustum.intersects_aabb(&slot_bounds(scene, slot))
}

/// Visible static scene slots for one camera. Result cached while the view,
/// layer mask, and scene epoch are unchanged; the cached ids live in
/// `scratch.visible_slots` (moved out by the caller).
pub fn cull_mesh_indices(
    scene: &GpuScene,
    cam: &CullCamera,
    scratch: &mut CullScratch,
) -> (u32, u32) {
    let epoch = scene.epoch();
    if scratch.slots_cache_valid
        && scratch.last_view_proj == cam.view_proj
        && scratch.last_layer_mask == cam.layer_mask
        && scratch.last_scene_epoch == epoch
        && !scratch.visible_slots.is_empty()
    {
        scratch.slot_cache_hits += 1;
        return (scratch.cached_slot_total, scratch.cached_slot_visible);
    }
    scratch.slots_cache_valid = true;
    scratch.last_view_proj = cam.view_proj;
    scratch.last_layer_mask = cam.layer_mask;
    scratch.last_scene_epoch = epoch;

    let frustum = Frustum::from_view_proj(cam.view_proj);
    let mut total = 0u32;
    let mut visible = 0u32;
    scratch.visible_slots.clear();
    for slot in scene.live_slots().chain(scene.transient_slots()) {
        total += 1;
        if slot_visible(scene, slot, cam, &frustum) {
            visible += 1;
            scratch.visible_slots.push(slot);
        }
    }
    scratch.cached_slot_total = total;
    scratch.cached_slot_visible = visible;
    (total, visible)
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
/// serial now covers skinned draws only; static slots key on [`GpuScene::epoch`].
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

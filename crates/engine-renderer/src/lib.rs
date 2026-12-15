mod aabb;
pub mod asset_inventory;
pub mod bind_log;
pub mod bone_gpu;
mod cvars;
pub mod debug_draw;
pub mod font;
mod frustum;
pub mod gamelib_profile;
pub mod gpu;
pub mod gpu_scene;
pub mod gpu_timing;
pub mod renderer;
pub use renderer::frame;
pub use renderer::{TerrainFamilies, TerrainSplatKey};
pub mod host_ui;
pub mod lightgrid_gpu;
pub mod material_allocator;
pub mod material_store;
pub mod mesh_alloc_debug;
pub mod mesh_allocator;
pub mod mesh_gpu_pool;
mod mesh_vertex_pack;
pub mod postfx;
pub mod profile_capture;
pub mod puffin_lifecycle;
pub mod render_graph;
pub mod render_profile;
mod shader_fallback;
pub mod shader_registry;
pub mod snapshot;
mod tex_compress;
pub mod text_util;
pub mod texture_pool;
pub mod tracy_lifecycle;
pub mod ui_pass;
pub mod upload_log;

pub use profile_capture::{
    profile_capture_available, profile_capture_cancel, profile_capture_len,
    profile_capture_snapshot, profile_capture_start, profile_capture_take, ProfileFrame,
    ProfileNode, ProfileThread,
};
pub use puffin_lifecycle::{puffin_active, puffin_begin_frame, puffin_ensure_started};
pub use tracy_lifecycle::{tracy_active, tracy_ensure_started, tracy_shutdown};

/// Whether host-side instrumentation is active (Tracy or Puffin).
pub fn profile_active() -> bool {
    #[cfg(feature = "tracy")]
    let tracy = tracy_active();
    #[cfg(not(feature = "tracy"))]
    let tracy = false;
    #[cfg(profiler_recorder)]
    let puffin = puffin_active();
    #[cfg(not(profiler_recorder))]
    let puffin = false;
    tracy || puffin
}

pub fn profile_ensure_started() {
    #[cfg(feature = "tracy")]
    tracy_ensure_started();
    // Unconditional: the gate lives inside — release builds without
    // `--features puffin` log their absent recorder here.
    puffin_ensure_started();
}

pub fn profile_begin_frame() {
    #[cfg(feature = "tracy")]
    gamelib_profile::frame_mark();
    #[cfg(profiler_recorder)]
    puffin_begin_frame();
}

pub use aabb::Aabb;
pub use asset_inventory::{AssetEntry, AssetKind};
pub use debug_draw::{DebugColor, DebugDraw, DebugPrimitive};
pub use font::{
    build_font_atlas, push_char, push_text, push_text_centered_shadow, push_text_shadow,
    text_width_f32, ATLAS_H, ATLAS_W, GLYPH_H, GLYPH_W,
};
pub use frustum::Frustum;
pub use gpu::{texture_page_size, Gpu};
pub use gpu_scene::{
    family_key, family_kind, DirtyRanges, GpuScene, SceneBin, SceneEntry, SceneGeo, SceneGeoGpu,
    SceneMetaGpu, SceneRecord, SceneSlot, SlotAllocator, FAMILY_KIND_SHIFT, FAMILY_SKINNED,
    FAMILY_STATIC, FAMILY_TERRAIN, SCENE_FLAG_HIDDEN, SCENE_FLAG_SKINNED, SCENE_FLAG_TRANSPARENT,
    SHADER_TERRAIN_SPLAT,
};
pub use material_allocator::{MaterialAllocator, MaterialGpuEntry, UploadStats, MATERIAL_WHITE_ID};
pub use mesh_alloc_debug::{BufferView, MeshAllocReport, SideView};
pub use mesh_allocator::{
    MeshBufferPool, MeshHandle, SlabMeshAllocator, MESH_INDEX_SIZE, MESH_VERTEX_SIZE,
};
pub use mesh_gpu_pool::MeshGpuPool;
pub use render_profile::{
    FrameDrawAccum, FrameSpeedsHud, GraphNodeTiming, MeshEncodeStats, MeshShaderBin,
    RenderFrameProfile, SceneExtractGpuStats,
};
pub use renderer::{
    FrameError, PendingSurfacePresent, PendingSurfaceTail, Renderer, SceneUploadStats,
    ShaderSources, SurfaceTexture, VramUsage, HOST_UI_ENABLED,
};
pub use snapshot::{
    cam_features, rgba_u8, rgba_u8_4, BonePaletteUpload, CameraDefinition, CameraRenderSnapshot,
    Instance, MeshTexture, PointLightDraw, RenderScene, RenderSnapshot, RenderTarget, Shape,
    SkyDraw, TexSel, VolumeLightDraw,
};
pub use text_util::{
    color_f32, push_rect, push_text_centered, push_text_centered_f32, push_text_centered_parts,
};
pub use texture_pool::{
    is_default_slot, TexturePoolError, COLOR_TEX_FORMAT, DATA_TEX_FORMAT, DEFAULT_ALBEDO,
    DEFAULT_EMISSIVE, DEFAULT_NORMAL, DEFAULT_ORM,
};
pub use ui_pass::ScreenSprite;

#[cfg(test)]
mod camera_pipeline_tests;

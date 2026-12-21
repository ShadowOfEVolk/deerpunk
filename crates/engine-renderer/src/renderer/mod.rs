//! GPU-бэкенд рендерера (wgpu).
//!
//! Принимает `RenderSnapshot` (display list: какие спрайты/примитивы на экране
//! и в каком порядке) и превращает его в инстансированный draw:
//! - резолвит `Arc<Pixmap>` в атлас спрайтов (dedup по указателю, upload при первом
//!   появлении, evict при переполнении атласа),
//! - грузит font-atlas и карту мира отдельными текстурами,
//! - рисует в порядке списка (порядок = z-index), батча по текстуре,
//! - умеет два выхода: surface окна и offscreen + readback RGBA (headless).

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use bytemuck::{Pod, Zeroable};
use deerpunk_engine_common::frame::{frame_height, frame_size, frame_width};
use deerpunk_engine_common::material::ShaderId;

use crate::shader_registry::ShaderRegistry;
use tiny_skia::Pixmap;
use wgpu::util::DeviceExt;

use crate::asset_inventory::{AssetEntry, AssetKind, ASSET_ID_MATERIAL};
use crate::bone_gpu::GPU_BONE_BLOCK_SIZE;
use crate::font::{build_font_atlas, ATLAS_H, ATLAS_W};
use crate::frame::context::{FrameCtx, FrameResources, MaterialCameraColor};
use crate::gpu::texture_page_size;
use crate::gpu_timing::{GpuFrameTimer, GpuTimer};
use crate::render_profile::{FrameDrawAccum, FrameSpeedsHud, RenderFrameProfile};
use crate::renderer::features::gpu_cull::CAMERA_ARENAS;
use crate::snapshot::{Instance, RenderSnapshot, RenderTarget, Shape, TexSel};
use crate::texture_pool::{TextureInfoRow, TexturePool, COLOR_TEX_FORMAT};

pub(crate) mod feature;
pub(crate) mod features;

pub use features::bloom::BloomTuning;
pub use features::terrain_splat::{TerrainFamilies, TerrainSplatKey};

mod capture;
mod frame_ring;

pub(crate) use frame_ring::{per_slot, FRAME_RING_SLOTS};
pub mod frame;
mod hdr;

/// Host Nuklear debug HUD (console, infobox, alloc bars).
/// When `false`, `host_ui_begin_frame` / the swapchain UI pass are skipped.
pub const HOST_UI_ENABLED: bool = true;

/// `vsync=true` → FIFO (ждёт vblank). `false` → без ожидания vblank, если драйвер умеет.
/// Prefer an sRGB swapchain so the display does the gamma encode. Tonemap writes linear LDR.
fn pick_surface_format(caps: &wgpu::SurfaceCapabilities) -> wgpu::TextureFormat {
    const ORDER: [wgpu::TextureFormat; 4] = [
        wgpu::TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Rgba8Unorm,
    ];
    for want in ORDER {
        if caps.formats.contains(&want) {
            return want;
        }
    }
    caps.formats[0]
}

fn select_present_mode(caps: &wgpu::SurfaceCapabilities, vsync: bool) -> wgpu::PresentMode {
    let modes = &caps.present_modes;
    if vsync {
        if modes.contains(&wgpu::PresentMode::Fifo) {
            return wgpu::PresentMode::Fifo;
        }
    } else if modes.contains(&wgpu::PresentMode::Immediate) {
        return wgpu::PresentMode::Immediate;
    } else if modes.contains(&wgpu::PresentMode::Mailbox) {
        // Не совсем «без vsync», но ниже задержка чем FIFO на части драйверов.
        return wgpu::PresentMode::Mailbox;
    }
    modes.first().copied().unwrap_or(wgpu::PresentMode::Fifo)
}

/// Mip count for a 2D texture (always ≥ 1).
#[inline]
pub(crate) fn texture_mip_levels(width: u32, height: u32) -> u32 {
    width.max(height).max(1).ilog2() + 1
}

fn downsample_rgba_half(src: &[u8], width: u32, height: u32) -> (u32, u32, Vec<u8>) {
    let out_w = (width / 2).max(1);
    let out_h = (height / 2).max(1);
    let mut out = vec![0u8; out_w as usize * out_h as usize * 4];
    for y in 0..out_h {
        for x in 0..out_w {
            let mut r = 0u32;
            let mut g = 0u32;
            let mut b = 0u32;
            let mut a = 0u32;
            let mut n = 0u32;
            for oy in 0..2u32 {
                for ox in 0..2u32 {
                    let sx = (x * 2 + ox).min(width - 1);
                    let sy = (y * 2 + oy).min(height - 1);
                    let i = ((sy * width + sx) * 4) as usize;
                    r += src[i] as u32;
                    g += src[i + 1] as u32;
                    b += src[i + 2] as u32;
                    a += src[i + 3] as u32;
                    n += 1;
                }
            }
            let o = ((y * out_w + x) * 4) as usize;
            out[o] = (r / n) as u8;
            out[o + 1] = (g / n) as u8;
            out[o + 2] = (b / n) as u8;
            out[o + 3] = (a / n) as u8;
        }
    }
    (out_w, out_h, out)
}

/// Mip chain of `base`: one `(w, h, bytes)` entry per level, halving down to
/// 1×1 but never more than `max_levels` entries (the upload's payload cap;
/// `u32::MAX` = full chain, always ≥ 1).
pub(crate) fn build_rgba_mipmap_chain(
    base: &[u8],
    width: u32,
    height: u32,
    max_levels: u32,
) -> Vec<(u32, u32, Vec<u8>)> {
    let mut levels = vec![(width, height, base.to_vec())];
    let mut w = width;
    let mut h = height;
    while (w > 1 || h > 1) && levels.len() < max_levels as usize {
        let (nw, nh, data) = downsample_rgba_half(&levels.last().expect("mip").2, w, h);
        levels.push((nw, nh, data));
        w = nw;
        h = nh;
    }
    levels
}

/// Спрайт, уменьшенный до ячейки атласа (nearest — как старый CPU-рендерер).
/// Возвращает (w, h, raw RGBA). Исходник больше ячейки — уменьшаем с сохранением
/// пропорций, чтобы `write_texture` не вылезал за ячейку (и край атласа).
pub(crate) fn fit_sprite(sprite: &Pixmap) -> (u32, u32, Vec<u8>) {
    let w = sprite.width();
    let h = sprite.height();
    if w <= SPRITE_CELL && h <= SPRITE_CELL {
        return (w, h, sprite.data().to_vec());
    }
    let scale = (SPRITE_CELL as f32 / w.max(h) as f32).min(1.0);
    let nw = (w as f32 * scale).max(1.0).round() as u32;
    let nh = (h as f32 * scale).max(1.0).round() as u32;
    let src = sprite.data();
    let mut out = Vec::with_capacity(nw as usize * nh as usize * 4);
    for y in 0..nh {
        let sy = if nh > 1 {
            ((y as f32 * (h - 1) as f32 / (nh - 1) as f32).round() as usize).min(h as usize - 1)
        } else {
            0
        };
        for x in 0..nw {
            let sx = if nw > 1 {
                ((x as f32 * (w - 1) as f32 / (nw - 1) as f32).round() as usize).min(w as usize - 1)
            } else {
                0
            };
            let off = (sy * w as usize + sx) * 4;
            out.extend_from_slice(&src[off..off + 4]);
        }
    }
    (nw, nh, out)
}

/// Start size of the growable sprite atlas (square, pixels): an idle scene
/// sits here (~1 MB). The atlas doubles only when a batch run runs out of
/// cells (see `Renderer::grow_sprite_atlas`).
pub(crate) const SPRITE_ATLAS_MIN_SIZE: u32 = 512;
/// Hard cap of the growable sprite atlas (square, pixels): 25 cell rows at
/// [`SPRITE_CELL`]. At the cap a full atlas falls back to the cache reset.
pub(crate) const SPRITE_ATLAS_MAX_SIZE: u32 = 4096;
/// Cell side of the sprite atlas. Tanks 149×118 fit in 160×160.
pub(crate) const SPRITE_CELL: u32 = 160;

/// Cell grid columns/rows of a sprite atlas of `size` (row-major cells; the
/// tail pixels beyond `cols * SPRITE_CELL` stay unused).
pub(crate) fn sprite_cols(size: u32) -> u32 {
    size / SPRITE_CELL
}

/// Total cells of a sprite atlas of `size`.
pub(crate) fn sprite_cells(size: u32) -> usize {
    (sprite_cols(size) * sprite_cols(size)) as usize
}

/// Максимум инстансов за кадр.
const MAX_INSTANCES: usize = 8192;

/// Формат всех наших текстур и offscreen-таргета (без sRGB — байты как были
/// в CPU-пикспмапе, чтобы картинка совпадала с прежним рендерером).
pub(crate) const TEX_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub(crate) const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Colour targets of the geometry prepass (`r_gbuffer 1`, primary camera):
/// `normal` = xyz normalized world-space normal with the normal map applied,
/// w = roughness; `albedo` = rgb linear base colour, a = metallic. Float
/// targets so the frame's screen-space passes (AO normals, SSIL in phase 2)
/// read them unclamped; `Rgba16Float` filters, so debug views can sample.
pub(crate) const GBUFFER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Sun shadow map: one depth array, one layer per cascade (see
/// `renderer/features/shadow.rs`). Recreated when `r_shadow_size` or the
/// cascade count changes; the lights bind groups are rebuilt for the new
/// sample view then (`shadow_map_version`). The texture itself lives in its
/// views (wgpu keeps it alive while they do).
pub(crate) struct ShadowMap {
    /// Whole-array depth view the receivers sample (binding 1 of group 2).
    sample_view: wgpu::TextureView,
    /// Per-layer render attachment views, one per cascade.
    layer_views: Vec<wgpu::TextureView>,
    pub size: u32,
    pub layers: u32,
}

/// Per-(ring slot, cascade) shadow resources: light view uniforms and their
/// group-0 bind groups.
const SHADOW_VIEW_SLOTS: usize = FRAME_RING_SLOTS * features::shadow::MAX_SHADOW_CASCADES;

/// `camera_texture/capture_near_dof.wgsl`, embedded for the capture-only
/// near-DoF preblur (`cam_pass::CAPTURE_NEAR_DOF`).
const CAPTURE_NEAR_DOF_WGSL: &str = include_str!(
    "../../../engine-resource/assets/internal/shaders/camera_texture/capture_near_dof.wgsl"
);

/// Rust mirror of the WGSL `DofGlobals` (96 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CaptureDofGlobals {
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    screen: [f32; 2],
    _padding: [f32; 2],
}

pub struct ShaderSources {
    pub sprite: String,
    /// Built-in terrain splat pass (`terrain_splat.wgsl`), the pipeline of
    /// terrain splat scene slots.
    pub terrain_splat: String,
    pub sky: String,
    pub cloud: String,
    pub debug: String,
    pub tonemap: String,
    pub luminance: String,
    pub bloom_threshold: String,
    pub bloom_blur: String,
    pub ui: String,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Globals {
    screen: [f32; 2],
    exposure: f32,
    tonemap_mode: f32,
    view_proj: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuInstance {
    x: f32,
    y: f32,
    rot: f32,
    hw: f32,
    hh: f32,
    // WGSL: vec4 выравнивается на 16 байт → после hh (offset 16) идёт
    // неявный паддинг до 32. Поля ниже повторяют layout шейдера 1:1.
    _pad0: [f32; 3],
    uv: [f32; 4],
    color: [f32; 4],
    shape: u32,
    _pad: [u32; 3],
}

const _: () = {
    assert!(
        size_of::<GpuInstance>() == 80,
        "GpuInstance must be 80 bytes"
    );
    assert!(core::mem::offset_of!(GpuInstance, uv) == 32);
    assert!(core::mem::offset_of!(GpuInstance, color) == 48);
    assert!(core::mem::offset_of!(GpuInstance, shape) == 64);
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MeshVertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    /// Albedo atlas rect `[min_u, min_v, size_u, size_v]` (full tex → `[0,0,1,1]`).
    atlas_rect: [f32; 4],
    /// Map lightmap UV (atlas). Unused meshes → [0,0].
    lm_uv: [f32; 2],
    /// Per-vertex lightmap style indices (255 = unused slot). Empty → all unused.
    lm_styles: [f32; 4],
    _pad: [f32; 2],
}

const _: () = assert!(size_of::<MeshVertex>() == crate::mesh_allocator::MESH_VERTEX_SIZE as usize);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MeshViewUniform {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 3],
    _pad_cam: f32,
    /// Scene fog (gamelib `set_scene_fog` / `set_scene_fog_color`): the clear
    /// band start and the e-folding falloff (falloff < 1 = fog off; the
    /// setter clamps to ≥ 1). Color is linear RGB.
    fog_start: f32,
    fog_falloff: f32,
    /// Quantized-lighting steps for meshes (`r_light_bits`: 0 = off, else
    /// `2^bits - 1` intervals per unit of linear intensity, computed CPU-side).
    light_steps: f32,
    /// Quantization mode (`r_light_quantize_rgb`: 0 = brightness, 1 = independent RGB).
    light_rgb: f32,
    fog_color: [f32; 3],
    /// Minimum ambient/baked radiance floor (`r_ambient_min`, linear). The lit
    /// path clamps its ambient/baked diffuse term to at least this before AO
    /// (trailing pad slot after `fog_color`).
    ambient_min: f32,
}

const _: () = {
    assert!(std::mem::offset_of!(MeshViewUniform, fog_color) == 96);
    assert!(std::mem::offset_of!(MeshViewUniform, ambient_min) == 108);
    assert!(std::mem::size_of::<MeshViewUniform>() == 112);
};

pub(crate) const MAX_POINT_LIGHTS: usize = 32;

/// Forward spot-light slots in the fixed `lights_u` array (own array, sized
/// like [`MAX_POINT_LIGHTS`]).
pub(crate) const MAX_SPOT_LIGHTS: usize = 32;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuPointLight {
    position: [f32; 3],
    range: f32,
    color: [f32; 3],
    intensity: f32,
}

/// A point light with the spot cone packed in (`kind = 1`; `kind = 0` leaves
/// the direction/cone fields unread). Layout must match the WGSL `SpotLight`
/// (`internal://shaders/inc/spot_lights.wgsl`) and `ClusterLightGpu`
/// (`internal://shaders/inc/clustered_lights.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GpuLight {
    position: [f32; 3],
    range: f32,
    color: [f32; 3],
    intensity: f32,
    direction: [f32; 3],
    cos_outer: f32,
    cos_inner: f32,
    kind: u32,
    cookie: u32,
    /// Light shadowing strength, sign-encoded: negative marks a *virtual*
    /// light (`-strength`) that only soft screen-space shadows consume —
    /// surface light loops must skip it; positive scales a dynamic light's
    /// shadowing; `0` disables its shadows. Mirrors `_pad` of WGSL
    /// `ClusterLightGpu` / `SpotLight`.
    shadow_strength: f32,
}

const _: () = assert!(std::mem::size_of::<GpuLight>() == 64);

/// Layout must match WGSL `LightsUniform` (uniform address space).
/// Header is four `u32`s — do **not** use `vec3` in WGSL here (align-16 gap → 1056 vs 1040).
/// `_p0` = `scene_time` as `f32` bitcast (`bitcast<f32>(scene_time_bits)` in WGSL).
///
/// `sun_dir` / `ambient` are scene-level lighting (moved out of per-material SSBO).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct LightsUniform {
    count: u32,
    scene_time_bits: u32,
    _pad: [u32; 2],
    /// Hosek zenith (linear), same as sky dome — terrain outdoor_light matches sky.
    zenith: [f32; 4],
    /// xyz = sun direction, w = intensity (0 = sun off).
    sun_dir: [f32; 4],
    /// rgb = horizon haze (linear), w = sun-side glow for fog.
    ambient: [f32; 4],
    lights: [GpuPointLight; MAX_POINT_LIGHTS],
    /// `x` = live spot count in `spots` (rest reserved for alignment; WGSL
    /// reads it through a `vec4<u32>` so the array lands at the same offset
    /// on both sides).
    spot_header: [u32; 4],
    spots: [GpuLight; MAX_SPOT_LIGHTS],
}

const _: () = assert!(std::mem::size_of::<GpuPointLight>() == 32);
const _: () = assert!(
    std::mem::size_of::<LightsUniform>() == 64 + 32 * MAX_POINT_LIGHTS + 16 + 64 * MAX_SPOT_LIGHTS
);

/// GPU mirror of WGSL `ClusterGridUniform`
/// (`internal://shaders/inc/clustered_lights.wgsl`): the cluster grid the
/// CPU assignment filled (see [`features::clustered_lights`]). `enabled` is
/// 0 when the frame has no lights — shaders then read zero light counts
/// without touching the (stale) storage buffers.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct ClusterGridUniform {
    tiles_x: u32,
    tiles_y: u32,
    slices: u32,
    light_count: u32,
    near: f32,
    /// `slices / log2(far / near)` — scales `log2(depth/near)` into slice
    /// units (the WGSL `cluster_of` multiplies by it).
    slice_scale: f32,
    enabled: u32,
    axis_masks: u32,
}

const _: () = assert!(std::mem::size_of::<ClusterGridUniform>() == 32);

#[derive(Clone, Copy)]
pub(crate) struct SpriteSlot {
    /// Cell index in the atlas grid (row-major, [`sprite_cols`] columns at
    /// the *current* atlas size).
    cell: usize,
    /// Fitted sprite size in pixels — the cell-space rect the pixels
    /// occupy (the upload downscales oversized sprites to [`SPRITE_CELL`]).
    w: u32,
    h: u32,
}

/// Normalized UV rect of a sprite slot: derived from the cell index and the
/// current atlas size at draw time. Cell indices survive an atlas growth;
/// derived UVs make stale normalized coordinates impossible.
pub(crate) fn sprite_slot_uv(slot: &SpriteSlot, atlas_size: u32) -> [f32; 4] {
    let cols = sprite_cols(atlas_size);
    let cell_x = (slot.cell as u32 % cols) * SPRITE_CELL;
    let cell_y = (slot.cell as u32 / cols) * SPRITE_CELL;
    let s = atlas_size as f32;
    [
        cell_x as f32 / s,
        cell_y as f32 / s,
        (cell_x + slot.w) as f32 / s,
        (cell_y + slot.h) as f32 / s,
    ]
}

/// Matches `gamedir/shaders/debug.wgsl`: `view_proj` is the camera-relative
/// `mesh_clip_from_world` matrix (rotation-only, eye at the origin), so the
/// shader subtracts `camera_pos` from world positions before the multiply.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct DebugViewUniform {
    inv_view_proj: [[f32; 4]; 4],
    view_proj: [[f32; 4]; 4],
    sun_dir: [f32; 4],
    camera_pos: [f32; 4],
    params: [[f32; 4]; 8],
}

/// Ошибка отрисовки кадра в окно.
#[derive(Debug)]
pub enum FrameError {
    /// Окно свернуто/закрыто или в очереди нет кадра — пропускаем кадр.
    SurfaceTimeout,
    SurfaceOccluded,
    /// Конфигурация поверхности устарела — нужно переconfigure.
    SurfaceOutdated,
    /// Поверхность потеряна — нужно пересоздать/переconfigure.
    SurfaceLost,
    SurfaceValidation,
}

struct Offscreen {
    view: wgpu::TextureView,
    readback: [wgpu::Buffer; 2],
    width: u32,
    height: u32,
}

struct OutputBlit {
    format: wgpu::TextureFormat,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    source: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

/// Minimum spacing between two presented frames while benchmarking.
const BENCHMARK_PRESENT_INTERVAL: Duration = Duration::from_millis(250);

pub struct SharedTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub handle: i64,
    pub width: u32,
    pub height: u32,
}

/// Offscreen RT of one `RenderTarget::Texture` camera (UI preview), keyed by
/// the camera's `CameraTextureTarget::handle` in
/// [`Renderer::camera_textures`]. Sized by the component's width/height
/// (preview cameras run `cam_pass::MESH` only, so no scene-sized HiZ/light
/// consumers touch it); content persists between frames, redrawn only while a
/// camera snapshot carries the handle.
pub struct CameraTextureRt {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
}

/// Rendered surface texture: the offscreen RT of one UI surface (`surface_<id>`)
/// plus its sampling bind group. Keyed by surface id in
/// [`Surfaces::textures`]; lives until the surface is destroyed or
/// resized, and its content persists between frames (redrawn only when a new
/// surface frame arrives).
pub struct SurfaceTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub bind_group: wgpu::BindGroup,
    pub width: u32,
    pub height: u32,
}

pub struct SharedTexturePair {
    pub buffers: [SharedTexture; 2],
    pub read_idx: usize,
}

impl SharedTexturePair {
    pub fn read(&self) -> &SharedTexture {
        &self.buffers[self.read_idx]
    }

    pub fn write(&self) -> &SharedTexture {
        &self.buffers[1 - self.read_idx]
    }

    pub fn flip(&mut self) {
        self.read_idx = 1 - self.read_idx;
    }
}

/// Engine-known GPU memory usage buckets (`r_speeds`).
#[derive(Clone, Copy, Debug, Default)]
pub struct VramUsage {
    /// Mesh buffer pool (vertex + index slabs).
    pub meshes: u64,
    /// Uploaded textures (atlas, sprites, map).
    pub textures: u64,
    /// Material SSBO.
    pub materials: u64,
    /// HDR color, luminance, and depth targets.
    pub targets: u64,
    /// Persistent scene storage: `scene_meta` + `scene_geo` (capacity × row size).
    pub scene: u64,
}

impl VramUsage {
    pub fn total(&self) -> u64 {
        self.meshes + self.textures + self.materials + self.targets + self.scene
    }
}

/// What the last `upload_prep` sync uploaded into the scene buffers. The byte
/// fields are the dirty rows queued for that sync.
#[derive(Clone, Copy, Debug, Default)]
pub struct SceneUploadStats {
    pub slots: u32,
    pub meta_bytes: usize,
    pub geo_bytes: usize,
}

/// Approximate VRAM bytes of one uncompressed texture; unknown formats count
/// as 4 bytes/texel.
fn texture_bytes(tex: &wgpu::Texture) -> u64 {
    let bpp = match tex.format() {
        wgpu::TextureFormat::R8Unorm | wgpu::TextureFormat::R8Snorm => 1,
        wgpu::TextureFormat::Rg8Unorm | wgpu::TextureFormat::Rg8Snorm => 2,
        wgpu::TextureFormat::Rgba16Float => 8,
        _ => 4,
    };
    let s = tex.size();
    (s.width as u64) * (s.height as u64) * (s.depth_or_array_layers as u64) * bpp
}

/// Compact byte count for HUD lines: `512K`, `318M`, `1.2G`.
fn fmt_bytes(bytes: u64) -> String {
    const K: f64 = 1024.0;
    let b = bytes as f64;
    if bytes < 1024 * 1024 {
        format!("{:.0}K", b / K)
    } else if bytes < 1024 * 1024 * 1024 {
        format!("{:.0}M", b / (K * K))
    } else {
        format!("{:.1}G", b / (K * K * K))
    }
}

/// GPU-бэкенд рендерера.
pub struct Renderer {
    pub gpu: crate::gpu::Gpu,
    /// Set by the client before encode. Draws store [`MeshHandle`], CPU bytes live in the registry.
    frame_meshes: *const deerpunk_engine_common::resource::MeshRegistry,

    ui_pass: crate::ui_pass::UiPass,
    pending_ui: Option<deerpunk_engine_common::ui_draw::UiFrame>,
    /// Upload `pending_ui` into GPU buffers on the next UI pass. Draw still runs after that.
    ui_upload: bool,

    /// UI-surface feature (`features/surface.rs`): pending surface frames,
    /// their upload flags and the rendered surface textures.
    surfaces: features::surface::Surfaces,

    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    pipeline_layout: wgpu::PipelineLayout,
    tex_bg_layout: wgpu::BindGroupLayout,

    mesh_globals_bg_layout: wgpu::BindGroupLayout,
    /// Group 0 of static mesh pipelines: binding 0 = `scene.meta_buffer()`,
    /// binding 2 = the view uniform. `None` until the first scene sync; rebuilt
    /// whenever `mesh_globals_bgs_generation` differs from `scene.generation()`.
    mesh_globals_bgs: [Option<wgpu::BindGroup>; CAMERA_ARENAS],
    /// Camera view uniform, one per (camera, ring) flat slot.
    mesh_view_bufs: [wgpu::Buffer; CAMERA_ARENAS],
    /// Scene generation the group 0 bind groups were built at.
    mesh_globals_bgs_generation: u64,
    /// Ring slot of the frame being encoded, read through [`Self::frame_ring`].
    frame_ring_slot: u8,
    skinned_mesh_globals_bg_layout: wgpu::BindGroupLayout,
    skinned_mesh_pipeline_layout: wgpu::PipelineLayout,
    bone_gpu_bufs: HashMap<u32, wgpu::Buffer>,
    /// Bone-palette handles already written this frame. The shadow and the
    /// mesh prepare both push the frame's palettes with identical data; the
    /// second push is skipped (`ensure_skinned_bone_bind_group`). Cleared at
    /// the start of `encode_frame`.
    bone_palette_uploaded: HashSet<u32>,
    skinned_mesh_globals_bgs: HashMap<u32, [wgpu::BindGroup; CAMERA_ARENAS]>,
    /// Group 1 of terrain splat pipelines: five layer textures + splat map + sampler.
    terrain_splat_bg_layout: wgpu::BindGroupLayout,
    /// Pipeline layout of terrain splat pipelines (group 0 = mesh globals,
    /// group 1 = the family's splat textures, group 2 = lights).
    terrain_splat_pipeline_layout: wgpu::PipelineLayout,
    terrain_splat_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    /// Linear repeat sampler the splat textures sample through.
    terrain_splat_sampler: wgpu::Sampler,
    /// Family key → splat textures; `terrain_families` reports new keys.
    terrain_splat_keys: HashMap<u32, TerrainSplatKey>,
    /// `(family key, albedo array generation)` → the family's group 1.
    terrain_splat_bgs: HashMap<(u32, u64), wgpu::BindGroup>,
    /// Splat material → family id interning (`SceneSync` reports slots through it).
    pub terrain_families: crate::renderer::features::terrain_splat::TerrainFamilies,
    mesh_pipeline_layout: wgpu::PipelineLayout,
    /// Group 1 of mesh pipelines: material SSBO and one texture page.
    texture_set_bg_layout: wgpu::BindGroupLayout,
    /// Group-1 bind groups, rebuilt when the texture pages change.
    texture_set: features::texture_set::TextureSet,
    /// The one texture pool: every mesh texture is one of its independent
    /// `texture_2d` entries (see `texture_pool`).
    texture_pool: TexturePool,
    /// Per-shader opaque mesh pipelines (`ShaderId` from registry).
    /// `(shader_id, format, skinned_bind_group_layout, transparent, additive override, cull)` —
    /// static draws use `skinned = false`, skinned draws `true`; `cull` is the
    /// resolved face-culling (`#@shader cull=` or the pass default). A `None`
    /// value caches a build that wgpu rejected (logged once), so the draw
    /// skips instead of using an invalid pipeline.
    shader_mesh_pipelines: HashMap<
        (
            ShaderId,
            wgpu::TextureFormat,
            bool,
            bool,
            bool,
            Option<wgpu::Face>,
        ),
        Option<wgpu::RenderPipeline>,
    >,
    repeat_sampler: wgpu::Sampler,
    /// Trilinear with anisotropy: the materials of shaders declaring
    /// `#@shader filter=linear` (bit 15 of their texture slots).
    linear_sampler: wgpu::Sampler,
    /// `r_fullbright` — mesh lighting forced off in the shader.
    fullbright: bool,
    wireframe: bool,
    /// Point-light uniforms and their group-2 bind groups, one per (camera,
    /// ring) flat slot: `prepare_mesh_frame` writes each camera's lights
    /// before the frame's single submit.
    lights_bufs: [wgpu::Buffer; CAMERA_ARENAS],
    lights_bgs: [wgpu::BindGroup; CAMERA_ARENAS],
    /// Per (camera, ring) flat slot; the caster twin below stays per ring —
    /// the sun-shadow pass is primary-camera only.
    /// Same layout, binding 1 on the dummy view: the caster passes bind
    /// group 2 too (the pipeline layout requires it), and binding the real
    /// shadow array there would conflict with the layer being rendered into
    /// (depth write is exclusive). Caster shaders never sample it.
    lights_caster_bgs: [wgpu::BindGroup; FRAME_RING_SLOTS],
    /// Layout of group 2 (lights + sun shadow receiver bindings); kept for
    /// the bind-group rebuilds when the shadow map moves.
    lights_bg_layout: wgpu::BindGroupLayout,
    /// Mesh group 3: light-grid results plus optional camera decal input.
    decal_bg_layout: wgpu::BindGroupLayout,
    decal_dummy_view: wgpu::TextureView,
    decal_absent: wgpu::Buffer,
    decal_present: wgpu::Buffer,
    /// The neutral bind group is rebuilt only when the light grid grows.
    decal_dummy_bg: Option<(wgpu::Buffer, wgpu::BindGroup)>,

    /// `r_shadows` — sun shadow map on/off (engine default off; gamedirs opt
    /// in, e.g. the showcase's rc).
    shadows: bool,
    /// `r_shadow_size` per cascade, clamped on set.
    shadow_size: u32,
    /// `r_shadow_range` — outermost cascade radius, world units.
    shadow_range: f32,
    /// `r_shadow_cascades`, clamped 1..4.
    shadow_cascades: u32,
    /// `r_shadow_near` — innermost cascade radius, world units.
    shadow_near: f32,
    /// `r_shadow_softness` — sun angular diameter in degrees (PCSS).
    shadow_softness: f32,
    /// `r_shadow_schedule` — per-cascade update scheduling (see
    /// `features/shadow.rs`); `false` = every cascade every frame.
    shadow_schedule: bool,
    /// Per-cascade update state for the sun shadow pass (`r_shadow_schedule`).
    shadow_scheduler: features::shadow::ShadowScheduler,
    /// Depth layers of the sun shadow map (`texture_depth_2d_array`, one per
    /// cascade), recreated when size or layer count changes.
    shadow_map: Option<ShadowMap>,
    /// Bumped whenever the bind-group-visible shadow state changed (enabled
    /// flag or the depth array); the lights bind groups cache it.
    shadow_map_version: u64,
    /// `(shadow map version, ambient occlusion generation, cluster buffer
    /// version, DDGI atlas version, scene color version, depth-snapshot
    /// version)` the lights bind groups were built at.
    lights_bgs_version: (u64, u64, u64, u64, u64, u64),
    /// Comparison sampler (LessEqual, linear, clamp-to-edge) receivers
    /// PCF/PCSS through.
    shadow_sampler: wgpu::Sampler,
    /// 1×1 depth-array view bound while shadows are off (never read: the
    /// receiver uniform's valid flag gates sampling off).
    shadow_dummy_view: wgpu::TextureView,
    /// 1×1 white float view bound as the ambient occlusion texture (group 2 /
    /// binding 4, `internal://shaders/inc/ao.wgsl`) while `r_ao 0`: the
    /// include reads 1 — unoccluded — from it.
    ao_dummy_view: wgpu::TextureView,
    /// 1×1 black `Rgba16Float` view bound as the scene color (group 2 /
    /// binding 13) while the HDR target (and with it the scene-color
    /// snapshot) does not exist yet, and on the shadow caster twins, which
    /// never read it. Refraction shaders are transparent-only, so no live
    /// draw samples it.
    scene_color_dummy_view: wgpu::TextureView,
    /// Per-camera snapshot view bound at group 2 / binding 14 (`None` = the
    /// 1×1 far-plane dummy: no shader samples the binding, the camera has no
    /// dynamic lights, or its depth prepass did not run this frame). The
    /// stored identity doubles as the rebuild state: any change (other
    /// target, resize, bound→dummy flip) bumps `depth_snapshot_version`.
    depth_snapshot_views: [Option<wgpu::TextureView>; CAMERA_ARENAS],
    depth_snapshot_version: u64,
    depth_snapshot_dummy_view: wgpu::TextureView,
    /// Receiver classification from the same camera and ring as binding 14.
    receiver_views: [Option<wgpu::TextureView>; CAMERA_ARENAS],
    receiver_dummy_view: wgpu::TextureView,
    /// Per-(ring, cascade) light view uniforms of the caster pipelines
    /// (group 0 / binding 2).
    shadow_view_bufs: [wgpu::Buffer; SHADOW_VIEW_SLOTS],
    /// Group 0 of static shadow-caster pipelines: scene meta + the cascade's
    /// light view. Same scene-generation lifetime as `mesh_globals_bgs`.
    shadow_globals_bgs: [Option<wgpu::BindGroup>; SHADOW_VIEW_SLOTS],
    /// Same for skinned palettes (palette → per-(ring, cascade) array).
    skinned_shadow_globals_bgs: HashMap<u32, [wgpu::BindGroup; SHADOW_VIEW_SLOTS]>,
    /// Receiver uniform per ring slot (all cascades), group 2 / binding 3.
    shadow_uniform_bufs: [wgpu::Buffer; FRAME_RING_SLOTS],

    /// Clustered forward lights provider (`features/clustered_lights.rs`,
    /// group 2 bindings 5–8): per-ring-slot light/index/range/grid buffers,
    /// the CPU assignment scratch and the per-frame `prepare` that fills
    /// them. The lights bind groups cache `buffers_version`.
    clustered: features::clustered_lights::ClusteredLights,

    sky: features::sky::Sky,

    /// Debug lines feature (`features/debug.rs`).
    debug_lines: features::debug::DebugLines,

    /// Light source markers feature (`features/light_markers.rs`,
    /// `r_show_light_sources`).
    light_markers: features::light_markers::LightMarkers,

    globals_buf: wgpu::Buffer,
    instance_buf: wgpu::Buffer,
    globals_bg: wgpu::BindGroup,

    hud_globals_buf: wgpu::Buffer,
    hud_instance_buf: wgpu::Buffer,
    hud_globals_bg: wgpu::BindGroup,

    font_bg: wgpu::BindGroup,
    sprite_bg: wgpu::BindGroup,
    map_bg: wgpu::BindGroup,
    map_texture: Option<(wgpu::Texture, u32, u32)>,

    /// Native particles feature (`features/particles.rs`): one static quad +
    /// one persistent instance arena + the pass's pipelines/buffers.
    particles: features::particles::Particles,

    /// Client light grid GPU storage + sampling pass (`lightgrid_gpu.rs`).
    /// Consumers submit world positions and bind the result buffer in their
    /// own pipeline layouts; the compute pass fills it before the mesh draw.
    pub(crate) lightgrid: crate::lightgrid_gpu::LightGridGpu,

    /// Growable sprite atlas render source: an RGBA8 texture of
    /// [`SPRITE_ATLAS_MIN_SIZE`]², doubled on demand up to
    /// [`SPRITE_ATLAS_MAX_SIZE`]² (`sprite_atlas_size` tracks the current
    /// size; the bind group is rebuilt on every resize).
    sprite_texture: wgpu::Texture,
    sprite_atlas_size: u32,
    atlas: HashMap<usize, SpriteSlot>,
    free_cells: Vec<usize>,
    /// The nearest sampler [`font_bg`](Self::font_bg) / `sprite_bg` bind;
    /// kept on `self` so an atlas resize can rebuild `sprite_bg`.
    nearest_sampler: wgpu::Sampler,

    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    /// `r_vsync` — when true, swapchain uses FIFO (vsync).
    vsync_enabled: bool,
    low_latency: bool,
    /// Reserved before input sampling. Never keep a drawable across reconfiguration.
    early_drawable: Option<wgpu::SurfaceTexture>,
    /// `r_benchmark` — render every frame offscreen and present the swapchain
    /// at most every [`BENCHMARK_PRESENT_INTERVAL`]: macOS paces
    /// `nextDrawable` at the display refresh even with `r_vsync 0`, so
    /// every-frame presents cap the loop at the monitor rate.
    benchmark: bool,
    /// Inspector frame stepping: every frame renders into the offscreen
    /// target and never acquires or presents the swapchain, whatever
    /// `benchmark` says. The host loop is paused around it and renders only
    /// on request, so frames do not depend on the display.
    manual_stepping: bool,
    /// When the last swapchain frame was presented (`None` = present now).
    benchmark_last_present: Option<std::time::Instant>,
    /// Fraction of native size used for the composed output; 1.0 = native.
    render_scale: f32,
    /// One-shot runtime-flag report still pending (emitted on the first
    /// frame, after the client has synced cvars; the GPU device report is
    /// separate, at device creation).
    flags_reported: bool,
    /// Offscreen final color for scaled, benchmark and manual-step frames.
    output_target: Option<wgpu::TextureView>,
    output_blit: Option<OutputBlit>,
    /// Offscreen camera→UI textures (`RenderTarget::Texture`, i.e.
    /// `CameraTextureTarget`), keyed by the game-chosen handle. Scene-sized
    /// (see [`CameraTextureRt`]), created on first render, dropped on
    /// unlink/map change/device loss (a new Renderer starts empty).
    camera_textures: HashMap<u32, CameraTextureRt>,
    /// Shared attachment for material cameras. Their sampled slots may be
    /// bound by the draw itself, so they cannot also be its attachment.
    material_camera_scratch: Option<wgpu::TextureView>,
    /// Handles whose RT is currently linked into the UI texture map (id =
    /// handle). Reconciled on every [`Self::render_camera_textures`]: a
    /// handle missing from this frame's texture snapshots is unlinked and its
    /// RT dropped — the "camera appeared/disappeared" path, no per-frame API.
    linked_camera_handles: std::collections::HashSet<u32>,
    /// One-shot near-DoF preblur state for texture captures
    /// (`cam_pass::CAPTURE_NEAR_DOF`), created lazily on the first opted-in
    /// capture — no cost on any frame that does not capture.
    capture_dof_bg_layout: Option<wgpu::BindGroupLayout>,
    capture_dof_pipeline: Option<wgpu::RenderPipeline>,
    capture_dof_uniform: Option<wgpu::Buffer>,
    offscreen: Option<Offscreen>,

    frame_buf: Vec<u8>,
    readback_idx: usize,
    readback_rx: Option<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    readback_mapped: [bool; 2],

    /// Depth + G-buffer target provider (`features/depth_targets.rs`): the
    /// per-target depth rings and the geometry-prepass colour targets.
    /// `prepare` publishes the current camera's depth views into
    /// `FrameCtx::res`; the geometry prepass publishes the G-buffer views.
    depth_targets: features::depth_targets::DepthTargets,
    /// Same-frame occluder depth pyramids + the passes that build them
    /// (primary camera only).
    hiz: crate::renderer::features::hiz::Hiz,
    /// Projector-decal DBuffer write pass (`features/decals.rs`): the
    /// per-camera premultiplied decal composite the mesh pass samples.
    decals: features::decals::Decals,

    hdr: hdr::Hdr,
    postfx: crate::postfx::PostFx,
    /// Post-phase feature (`features/post.rs`): the LDR post chain and its
    /// animation clock, the debug-view modes + passes, and the tonemap/UI
    /// composite pass.
    post: features::post::Post,
    /// Progressive bloom chain + auto-exposure probe host (`features/bloom.rs`).
    bloom: features::bloom::Bloom,
    /// Screen-space ambient occlusion (`features/ao.rs`).
    ao: features::ao::AmbientOcclusion,
    /// Screen-space indirect lighting with visibility bitmask
    /// (`features/ssil.rs`, `r_ssil`).
    ssil: features::ssil::Ssilvb,
    volumetric: features::volumetric::VolumetricLighting,

    /// Dynamic diffuse GI feature (`features/ddgi.rs`, `r_ddgi*`): the
    /// probe-grid atlases the lights bind group carries (group 2 bindings
    /// 9-12) and the three trace/blend/border passes.
    ddgi: features::ddgi::Ddgi,

    shaders: ShaderSources,

    host_ui: Option<crate::host_ui::HostUi>,
    host_ui_format: Option<wgpu::TextureFormat>,
    /// Console font size the current [`Self::host_ui`] was baked for
    /// ([`crate::host_ui::console_font_px`] of the frame size); a change
    /// recreates the host UI with a re-baked atlas.
    host_ui_font_px: Option<f32>,
    pending_ui_input: crate::host_ui::UiFrameInput,

    // Mesh slab allocator + cache (Arc ptr → O(1); content hash fallback)
    mesh_pool: crate::mesh_allocator::MeshBufferPool,
    mesh_allocators: Vec<Box<dyn crate::mesh_allocator::MeshAllocator>>,
    mesh_gpu: crate::mesh_gpu_pool::MeshGpuPool,
    /// Pending slab-upload batches (`v1:mesh:create_packed_batch`):
    /// `batch_id → registry mesh handles` uploaded as one vertex+index
    /// allocation each (see `features/mesh.rs::queue_slab_batch` /
    /// `features/prep.rs::process_pending_slab_batches`).
    slab_batches: HashMap<u64, Vec<deerpunk_engine_common::resource::mesh_handle::MeshHandle>>,
    /// Persistent scene storage every mesh draw reads (slots, bounds, geos).
    pub scene: crate::gpu_scene::GpuScene,
    /// What the last `upload_prep` sync uploaded (`r_speeds`).
    scene_upload_stats: SceneUploadStats,
    /// GPU cull: compute pipeline + command arenas per camera ring slot, plus
    /// the per-frame draw plan over the persistent geos (see
    /// [`crate::renderer::features::gpu_cull::CommandGroups`]; rebuilt by the
    /// provider's `prepare` when the scene epoch moved).
    gpu_cull: crate::renderer::features::gpu_cull::GpuCull,
    /// Transparent stream ordering: the `r_transparent_sort` strategy
    /// dispatcher + per-frame item scratch (`renderer/features/transparent.rs`).
    transparent_sort: crate::renderer::features::transparent::TransparentSort,
    /// Mesh-pass feature flags (`features/mesh.rs`): `r_drawtransparent`,
    /// `r_occlusion`, `r_gbuffer`.
    mesh_feature: crate::renderer::features::mesh::MeshFeature,
    /// Depth-only mesh pipelines of the occlusion prepass, keyed by
    /// `(shader, skinned vertex, cull)`; fragment stages survive only where
    /// they `discard` (see `Renderer::build_depth_mesh_pipeline`). A `None`
    /// value caches a build that wgpu rejected (logged once), so the draw
    /// skips instead of using an invalid pipeline.
    depth_mesh_pipelines:
        HashMap<(ShaderId, bool, Option<wgpu::Face>), Option<wgpu::RenderPipeline>>,
    /// Shadow-caster mesh pipelines (`DEERPUNK_SHADOW_CASTER` variants), same
    /// keying; built while `r_shadows` is on, one per (shader, skinned).
    /// `None` caches a rejected build like `depth_mesh_pipelines`.
    shadow_mesh_pipelines: HashMap<(ShaderId, bool), Option<wgpu::RenderPipeline>>,
    /// Geometry-prepass mesh pipelines (`r_gbuffer 1`, primary camera): a
    /// shader's `DEERPUNK_GBUFFER` variant with the two colour targets when
    /// the variant writes them, else the base WGSL with the same targets
    /// write-masked off (depth-only behaviour). Keyed like the depth-only
    /// pipelines. `None` caches a rejected build like `depth_mesh_pipelines`.
    gbuffer_mesh_pipelines:
        HashMap<(ShaderId, bool, Option<wgpu::Face>), Option<wgpu::RenderPipeline>>,
    /// Depth-only terrain splat pipeline (no color target ⇒ no format key).
    terrain_splat_depth_pipeline: Option<wgpu::RenderPipeline>,
    /// Same for the geometry prepass: the splat WGSL never writes the G-buffer
    /// outputs, so the two targets ride along write-masked off.
    terrain_splat_gbuffer_pipeline: Option<wgpu::RenderPipeline>,
    /// `upload_prep` already ran for this frame (multi-camera).
    upload_prepped: bool,
    /// Inspector asset inventory (textures / arrays / meshes). Materials rebuilt on query.
    asset_meta: HashMap<u64, AssetEntry>,
    next_mesh_asset_id: u32,

    pub material_allocator: crate::material_allocator::MaterialAllocator,

    // Scene-level lighting (set via set_scene_lighting, was per-material before).
    scene_sun_dir: [f32; 4],
    scene_ambient: [f32; 4],
    /// Voxel distance fog (gamelib `set_scene_fog` / `set_scene_fog_color` →
    /// `MeshViewUniform.fog_*`).
    scene_fog: [f32; 2],
    /// Fog color, linear RGB (gamelib `set_scene_fog_color`).
    scene_fog_color: [f32; 3],
    /// Quantized lighting (`r_light_bits`): 0 = off, else `2^bits - 1` steps.
    light_steps: f32,
    /// Quantization mode (`r_light_quantize_rgb`): 0 = brightness, 1 = RGB.
    light_rgb: f32,
    /// Minimum ambient/baked radiance floor (`r_ambient_min`, linear 0..0.05).
    ambient_min: f32,

    /// Last frame CPU encode breakdown (`r_speeds`).
    last_profile: RenderFrameProfile,
    /// GPU frame timestamps (`r_speeds` GPU ms). Optional: without the device
    /// timestamp features it records nothing.
    gpu_timer: GpuTimer,
    /// Timestamp session of the frame currently being encoded. Started in
    /// `encode_compose`/`encode_frame`, finished at `encoder.finish` (after the
    /// host UI) so the total covers the frame's whole command stream.
    gpu_timer_frame: Option<GpuFrameTimer>,
    /// Monotonic profile commit counter, published as
    /// [`RenderFrameProfile::frame_seq`] on every `last_profile` assignment.
    frame_seq: u64,
    pending_extract_ms: f32,
    pending_prep_ms: f32,
    pending_prep_ui_ms: f32,
    pending_prep_snapshot_ms: f32,
    pending_prep_cull_ms: f32,
    pending_prep_audio_ms: f32,
    pending_extract_gpu: crate::render_profile::SceneExtractGpuStats,
    pending_game_frame_ui_ms: Option<f32>,
    /// Per-encode counters (reset at start of mesh gpu cache).
    frame_mesh_gpu_uploads: u32,
    frame_mesh_gpu_cached: u32,
    /// `MeshRegistry::mesh_revisions` value last uploaded, by handle index.
    uploaded_mesh_revs: Vec<u64>,
    /// Epoch marks for the `scene_mesh_ids` dedupe (indexed by registry slot).
    visible_seen_marks: Vec<u32>,
    /// Current epoch id for `visible_seen_marks`.
    visible_seen_epoch: u32,
    /// Epoch marks for the multimesh dedupe of the same walk; separate from
    /// `visible_seen_marks` so a mesh shared by a plain and a multimesh slot
    /// uploads through BOTH paths.
    mm_seen_marks: Vec<u32>,
    /// Current epoch id for `mm_seen_marks`.
    mm_seen_epoch: u32,
    /// Reused scratch: deduped multimesh mesh ids (upload_prep).
    multimesh_ids_scratch: Vec<deerpunk_engine_common::resource::mesh_handle::MeshHandle>,
    /// Reused scratch: deduped visible mesh ids (upload_prep).
    visible_ids_scratch: Vec<(
        deerpunk_engine_common::resource::mesh_handle::MeshHandle,
        ShaderId,
    )>,
    /// Reused scratch: meshes that need a GPU upload this frame (upload_prep).
    upload_list_scratch: Vec<(
        deerpunk_engine_common::resource::mesh_handle::MeshHandle,
        ShaderId,
    )>,
    /// Reused scratch: point-light upload order, nearest camera first
    /// (`prepare_mesh_frame`, see [`nearest_light_order`]).
    light_order_scratch: Vec<u32>,
    defer_surface_submit: bool,
    pending_surface_present: Option<PendingSurfacePresent>,
    /// Final-color texture of the frame being composed, stashed only for capture.
    frame_capture_texture: Option<wgpu::Texture>,
    capture: capture::CaptureState,
}

/// Command buffer + swapchain image waiting for async `submit` / `present`.
pub struct PendingSurfacePresent {
    pub cmds: Vec<wgpu::CommandBuffer>,
    /// `None` for a benchmark frame (`r_benchmark`): the frame rendered
    /// offscreen and must not be presented.
    pub surface: Option<wgpu::SurfaceTexture>,
    pub lum_copied: bool,
    pub tail: PendingSurfaceTail,
}

/// CPU-side timings applied after async submit completes.
#[derive(Clone)]
pub struct PendingSurfaceTail {
    pub after_host_ui_ms: f32,
    pub encoder_finish_ms: f32,
    pub game_frame_ui_ms: Option<f32>,
    pub after_encode_ms: f32,
    /// GPU timestamp slot to map once the deferred command buffer is submitted.
    pub gpu_timer_slot: Option<u8>,
}

#[inline]
fn smoothstep_gpu(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge0 >= edge1 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Renderer {
    /// Создаёт устройство и пайплайны. Если surface передан, адаптер выбирается совместимый с ним.
    pub fn new(
        shaders: ShaderSources,
        instance: &wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
    ) -> Self {
        // The static frame order must satisfy every feature's declared
        // `needs` edge (the unit test runs the same check in CI).
        debug_assert_eq!(
            crate::renderer::feature::validate_registry(),
            Ok(()),
            "render feature registry order violates a declared need"
        );
        let gpu = crate::gpu::Gpu::new(instance, compatible_surface);
        let device = &gpu.device;
        let queue = &gpu.queue;

        // Client light grid GPU storage + sampling pass. Built before the mesh
        // and particle pipeline layouts so those can reference its result bind
        // group layout.
        let lightgrid = crate::lightgrid_gpu::LightGridGpu::new(device);

        let globals_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("globals"),
            contents: bytemuck::bytes_of(&Globals {
                screen: [1.0, 1.0],
                exposure: 1.0,
                tonemap_mode: 0.0,
                view_proj: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instances"),
            size: (MAX_INSTANCES * size_of::<GpuInstance>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let globals_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals bg layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let tex_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tex bg layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let mesh_view_layout_entry = wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let mesh_globals_bg_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mesh globals bg layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    mesh_view_layout_entry,
                ],
            });
        // Storage-array stride (16). Camera lives in `mesh_view`, not in each slot.
        // One buffer per (camera, ring): `prepare_mesh_frame` writes each
        // camera's view during encoding, and wgpu orders every write before
        // the single frame submit, so a shared ring buffer would leave only
        // the last camera's matrix visible to all passes.
        let mut mesh_view_bufs = Vec::with_capacity(CAMERA_ARENAS);
        for i in 0..CAMERA_ARENAS {
            let mesh_view_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("mesh view {i}")),
                size: std::mem::size_of::<MeshViewUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            mesh_view_bufs.push(mesh_view_buf);
        }
        let mesh_view_bufs: [wgpu::Buffer; CAMERA_ARENAS] =
            mesh_view_bufs.try_into().expect("mesh view ring");
        // Group 1 of mesh pipelines: each scene bin binds its material page.
        // Binding 1: one binding array of individual textures
        // (bindless-style). Entries may carry different wgpu formats (sRGB
        // colour, linear data, compressed) — all are float-filterable, and
        // the hardware decodes sRGB per view.
        let texture_set_textures_entry = wgpu::BindGroupLayoutEntry {
            binding: 1,
            // `VERTEX | FRAGMENT`: vertex stages `textureLoad` page textures
            // (indexed per material row); samplers stay fragment-only.
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: std::num::NonZeroU32::new(texture_page_size(device)),
        };
        let sampler_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let texture_set_bg_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("texture set bg layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        // `VERTEX | FRAGMENT`: vertex stages may read material
                        // rows too (the sprite billboard's screen-size flag).
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    texture_set_textures_entry,
                    sampler_entry(2),
                    sampler_entry(3),
                ],
            });
        let material_allocator = crate::material_allocator::MaterialAllocator::new(device);
        // Scene-level lighting defaults (no sun, no ambient — gamelib sets via set_scene_lighting).
        let scene_sun_dir: [f32; 4] = [0.0, 0.0, 1.0, 0.0];
        let scene_ambient: [f32; 4] = [0.0, 0.0, 0.0, 0.0];
        let scene_fog: [f32; 2] = [0.0, 0.0];
        let scene_fog_color: [f32; 3] = [0.0, 0.0, 0.0];
        let light_steps: f32 = 0.0;
        let light_rgb: f32 = 0.0;
        let ambient_min: f32 = 0.0;
        // One pool for every material texture. Its fixed default slots: white
        // sRGB (albedo, emissive), flat normal and white ORM in linear data
        // (a material without an emissive map keeps glowing with its
        // `_Emission` color alone; the per-property default mapping lives in
        // the material store).
        let texture_pool = TexturePool::new(device, queue, "texture pool");

        // Group 2 of every mesh pipeline: lights uniform (binding 0) + the sun
        // shadow receiver bindings (1 depth array, 2 comparison sampler,
        // 3 uniform — see `internal://shaders/inc/shadow.wgsl`). Shaders that
        // never declare the shadow entries are fine: a pipeline layout may
        // carry entries the module does not use, so gamedir shaders opt in by
        // including the file and nothing breaks without it.
        let lights_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("point lights bg layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<LightsUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                            features::shadow::SunShadowUniform,
                        >()
                            as u64),
                    },
                    count: None,
                },
                // The ambient occlusion texture (`internal://shaders/inc/ao.wgsl`).
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Clustered forward lights (`internal://shaders/inc/clustered_lights.wgsl`):
                // the frame's light storage, the global index list and the
                // per-cluster (offset, count) ranges, plus the grid uniform.
                // Same opt-in rule as the shadow entries above — pipelines
                // carry them whether or not the module declares them.
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<GpuLight>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(4),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(8),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                            ClusterGridUniform,
                        >()
                            as u64),
                    },
                    count: None,
                },
                // DDGI probe atlas (`internal://shaders/inc/ddgi.wgsl`):
                // irradiance + mean-distance atlases, the grid uniform and a
                // reserved sampler. Same opt-in rule as the entries above.
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                            features::ddgi::DdgiUniform,
                        >()
                            as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 12,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // Camera-depth snapshot (`depth_targets`): the prepass depth
                // copied to a separate texture before the mesh pass opens, so
                // screen-space local-light shaders can march it while the
                // mesh pass writes the depth itself (opt in by declaring
                // group 2 / binding 14). Same opt-in rule as the entries
                // above. No snapshot this frame (no shader samples it, no
                // dynamic lights, no prepass) binds the 1×1 far-plane dummy.
                wgpu::BindGroupLayoutEntry {
                    binding: 14,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Decal receiver bits of the geometry prepass (group 2 /
                // binding 15, R8Uint as rendered). Virtual-light screen-space
                // shadow traces read it to skip static-BSP receivers. Bound
                // on the primary camera while its geometry prepass ran this
                // frame, the 1×1 dummy otherwise (opt in by declaring
                // group 2 / binding 15).
                wgpu::BindGroupLayoutEntry {
                    binding: 15,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Scene-color snapshot of the opaque pass (`scene color` on
                // the Hdr), the transparent mesh stream's refraction source
                // (gamelib shaders opt in by declaring group 2 / binding 13).
                // Same opt-in rule as the entries above — pipelines carry it
                // whether or not the module declares it. Caster twins bind
                // the 1×1 dummy (see the field docs there).
                wgpu::BindGroupLayoutEntry {
                    binding: 13,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        // The shadow map starts absent: bind groups go to the dummy view until
        // the first (re)build (`lights_bgs_version` sentinel).
        let shadow_dummy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sun shadow dummy"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_dummy_view = shadow_dummy.create_view(&wgpu::TextureViewDescriptor {
            label: Some("sun shadow dummy view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        });
        // Ambient occlusion starts disabled: the lights bind groups bind a 1x1
        // white stand-in until `r_ao 1` builds the real texture.
        let ao_dummy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ambient occlusion dummy"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let ao_dummy_view = ao_dummy.create_view(&wgpu::TextureViewDescriptor::default());
        // Scene-color stand-in for the lights bind groups before the first
        // HDR allocate (and on the caster twins, which never read it): the
        // refraction-sampling shaders are transparent-only, so the black 1×1
        // is never actually sampled by a live draw.
        let scene_color_dummy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scene color dummy"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let scene_color_dummy_view =
            scene_color_dummy.create_view(&wgpu::TextureViewDescriptor::default());
        // Camera-depth snapshot stand-in for the lights bind groups (see the
        // layout entry): 1×1 far plane, so a sampling shader sees no occlusion.
        let depth_snapshot_dummy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth snapshot dummy"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_snapshot_dummy_view =
            depth_snapshot_dummy.create_view(&wgpu::TextureViewDescriptor {
                label: Some("depth snapshot dummy view"),
                aspect: wgpu::TextureAspect::DepthOnly,
                ..Default::default()
            });
        // Receiver-bits stand-in for binding 15 (see the layout entry):
        // 1×1 zeroed — "no receiver bits", traces skip nothing.
        let receiver_dummy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gbuffer receiver dummy"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let receiver_dummy_view = receiver_dummy.create_view(&wgpu::TextureViewDescriptor {
            label: Some("gbuffer receiver dummy view"),
            ..Default::default()
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &ao_dummy,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::bytes_of(&1.0f32),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sun shadow compare"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let shadow_view_bufs: [wgpu::Buffer; SHADOW_VIEW_SLOTS] = std::array::from_fn(|slot| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("shadow view {slot}")),
                size: std::mem::size_of::<MeshViewUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let shadow_uniform_bufs: [wgpu::Buffer; FRAME_RING_SLOTS] = std::array::from_fn(|slot| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("sun shadow uniform {slot}")),
                size: std::mem::size_of::<features::shadow::SunShadowUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        // Clustered forward light provider (bindings 5–8): light storage and
        // index list are fixed-capacity; the ranges/grid start as 1-tile
        // placeholders and are recreated for the real scene size on the
        // first light upload (the provider's `prepare`).
        let clustered = features::clustered_lights::ClusteredLights::new(device);
        // DDGI feature: the lights bind groups (below and the mesh-side
        // rebuild) carry its atlas views + uniform + sampler (bindings 9-12),
        // so it exists before them.
        let ddgi = features::ddgi::Ddgi::new(device);
        // One lights buffer + bind group per (camera, ring): the mesh prepare
        // writes each camera's lights during encoding, before the single frame
        // submit — a ring-shared buffer would expose only the last camera's.
        let mut lights_bufs = Vec::with_capacity(CAMERA_ARENAS);
        let mut lights_bgs = Vec::with_capacity(CAMERA_ARENAS);
        for i in 0..CAMERA_ARENAS {
            // Per-ring resources bound alongside: the shadow uniform and the
            // DDGI atlas uniform are produced by primary-camera passes only.
            let ring = i % FRAME_RING_SLOTS;
            let uniform_buf = &shadow_uniform_bufs[ring];
            let lights_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("point lights {i}")),
                size: std::mem::size_of::<LightsUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let lights_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("point lights bg {i}")),
                layout: &lights_bg_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: lights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&shadow_dummy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&ao_dummy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: clustered.lights_bufs()[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: clustered.indices_bufs()[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: clustered.ranges_bufs()[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: clustered.grid_bufs()[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(ddgi.sample_irr_view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(ddgi.sample_dist_view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: ddgi.uniform_buf(ring).as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: wgpu::BindingResource::Sampler(ddgi.linear_sampler()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: wgpu::BindingResource::TextureView(&scene_color_dummy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: wgpu::BindingResource::TextureView(&depth_snapshot_dummy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: wgpu::BindingResource::TextureView(&receiver_dummy_view),
                    },
                ],
            });
            lights_bufs.push(lights_buf);
            lights_bgs.push(lights_bg);
        }
        let lights_caster_bgs: [wgpu::BindGroup; FRAME_RING_SLOTS] = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("point lights caster bg {i}")),
                layout: &lights_bg_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: lights_bufs[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&shadow_dummy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: shadow_uniform_bufs[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&ao_dummy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: clustered.lights_bufs()[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: clustered.indices_bufs()[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: clustered.ranges_bufs()[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: clustered.grid_bufs()[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(ddgi.sample_irr_view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(ddgi.sample_dist_view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: ddgi.uniform_buf(i).as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: wgpu::BindingResource::Sampler(ddgi.linear_sampler()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: wgpu::BindingResource::TextureView(&scene_color_dummy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: wgpu::BindingResource::TextureView(&depth_snapshot_dummy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: wgpu::BindingResource::TextureView(&receiver_dummy_view),
                    },
                ],
            })
        });
        let lights_bufs: [wgpu::Buffer; CAMERA_ARENAS] =
            lights_bufs.try_into().expect("lights ring");
        let lights_bgs: [wgpu::BindGroup; CAMERA_ARENAS] =
            lights_bgs.try_into().expect("lights bg ring");

        // Extend the mesh light-grid group without adding a fifth group.
        let decal_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mesh light grid and decals layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(4),
                    },
                    count: None,
                },
            ],
        });
        let decal_dummy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("decal dbuffer dummy"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            // The decal pass's DBuffer format (`features/decals.rs`).
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let decal_dummy_view = decal_dummy.create_view(&wgpu::TextureViewDescriptor::default());
        let decal_absent = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decal absent"),
            size: 4,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let decal_present = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decal present"),
            size: 4,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&decal_present, 0, &1u32.to_ne_bytes());
        let mesh_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh pipeline layout"),
            bind_group_layouts: &[
                Some(&mesh_globals_bg_layout),
                Some(&texture_set_bg_layout),
                Some(&lights_bg_layout),
                Some(&decal_bg_layout),
            ],
            immediate_size: 0,
        });

        let skinned_mesh_globals_bg_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("skinned mesh globals bg layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(GPU_BONE_BLOCK_SIZE),
                        },
                        count: None,
                    },
                    mesh_view_layout_entry,
                ],
            });
        let skinned_mesh_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("skinned mesh pipeline layout"),
                bind_group_layouts: &[
                    Some(&skinned_mesh_globals_bg_layout),
                    Some(&texture_set_bg_layout),
                    Some(&lights_bg_layout),
                    Some(&decal_bg_layout),
                ],
                immediate_size: 0,
            });

        // Terrain splat family: private group 1 = four layer textures + splat
        // map (plain `texture_2d` views of the albedo arrays) + a linear sampler.
        let terrain_splat_bg_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("terrain splat bg layout"),
                entries: &{
                    let mut entries = Vec::with_capacity(6);
                    for binding in 0..5 {
                        entries.push(wgpu::BindGroupLayoutEntry {
                            binding,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        });
                    }
                    entries.push(wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    });
                    entries
                },
            });
        let terrain_splat_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("terrain splat pipeline layout"),
                bind_group_layouts: &[
                    Some(&mesh_globals_bg_layout),
                    Some(&terrain_splat_bg_layout),
                    Some(&lights_bg_layout),
                ],
                immediate_size: 0,
            });
        let terrain_splat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("terrain splat sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // Nearest texels (pixel atlases / voxels); mip chain still used for LOD (linear between mips).
        let repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("repeat nearest + mip linear"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        // Trilinear with anisotropy for photographic materials (`#@shader filter=linear`).
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("repeat trilinear anisotropic"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        let sky = features::sky::Sky::new(device);

        let debug_lines = features::debug::DebugLines::new(device, sky.globals_layout());

        let hdr = hdr::Hdr::new(device);

        let light_markers = features::light_markers::LightMarkers::new(device);

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pipeline layout"),
            bind_group_layouts: &[Some(&globals_bg_layout), Some(&tex_bg_layout)],
            immediate_size: 0,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nearest"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals bg"),
            layout: &globals_bg_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buf,
                        offset: 0,
                        size: None,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &instance_buf,
                        offset: 0,
                        size: None,
                    }),
                },
            ],
        });

        let hud_globals_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hud_globals"),
            contents: bytemuck::bytes_of(&Globals {
                screen: [1.0, 1.0],
                exposure: 1.0,
                tonemap_mode: 0.0,
                view_proj: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let hud_instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hud_instances"),
            size: (MAX_INSTANCES * size_of::<GpuInstance>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hud_globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hud globals bg"),
            layout: &globals_bg_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &hud_globals_buf,
                        offset: 0,
                        size: None,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &hud_instance_buf,
                        offset: 0,
                        size: None,
                    }),
                },
            ],
        });

        let font_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("font atlas"),
            size: wgpu::Extent3d {
                width: ATLAS_W,
                height: ATLAS_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TEX_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let font_data = build_font_atlas();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &font_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &font_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * ATLAS_W),
                rows_per_image: Some(ATLAS_H),
            },
            wgpu::Extent3d {
                width: ATLAS_W,
                height: ATLAS_H,
                depth_or_array_layers: 1,
            },
        );
        let font_view = font_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let font_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("font bg"),
            layout: &tex_bg_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&font_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let sprite_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sprite atlas"),
            size: wgpu::Extent3d {
                width: SPRITE_ATLAS_MIN_SIZE,
                height: SPRITE_ATLAS_MIN_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TEX_FORMAT,
            // COPY_SRC: an atlas growth copies the old texture's cells into
            // the larger replacement before releasing it.
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let sprite_view = sprite_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sprite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sprite bg"),
            layout: &tex_bg_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&sprite_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        // Заглушка map-текстуры (1×1) до первого upload.
        let map_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("map placeholder"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TEX_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let map_view = map_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let map_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("map bg"),
            layout: &tex_bg_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&map_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let particles = features::particles::Particles::new(device);

        let mesh_pool = crate::mesh_allocator::MeshBufferPool::new();
        let mut mesh_allocators: Vec<Box<dyn crate::mesh_allocator::MeshAllocator>> = Vec::new();
        // Allocator id 0 = default built-in slab allocator.
        mesh_allocators.push(Box::new(crate::mesh_allocator::SlabMeshAllocator::new()));
        let ui_pass = crate::ui_pass::UiPass::new(device, shaders.ui.clone());
        let postfx = crate::postfx::PostFx::new(device, queue, hdr.tonemap_bg_layout.clone());
        let post = features::post::Post::new(device, queue);
        let gpu_cull = crate::renderer::features::gpu_cull::GpuCull::new(device, queue);
        let hiz = crate::renderer::features::hiz::Hiz::new(device);
        let decals = features::decals::Decals::new(device, &texture_set_bg_layout);
        let transparent_sort = crate::renderer::features::transparent::TransparentSort::new(device);
        let bloom = features::bloom::Bloom::new(device);
        let ao = features::ao::AmbientOcclusion::new(device, queue);
        let ssil = features::ssil::Ssilvb::new(device);
        let volumetric = features::volumetric::VolumetricLighting::new(device);
        let texture_set = features::texture_set::TextureSet::new();
        let depth_targets = features::depth_targets::DepthTargets::new();
        let mesh_feature = crate::renderer::features::mesh::MeshFeature::new();
        let gpu_timer = GpuTimer::new(
            device,
            queue,
            gpu.timestamps,
            gpu.timestamps_inside_encoders,
        );
        Self {
            gpu,
            frame_meshes: std::ptr::null(),
            ui_pass,
            pending_ui: None,
            ui_upload: false,
            surfaces: features::surface::Surfaces::new(),
            pipelines: HashMap::new(),
            pipeline_layout,
            tex_bg_layout,

            mesh_globals_bg_layout,
            mesh_globals_bgs: std::array::from_fn(|_| None),
            mesh_view_bufs,
            mesh_globals_bgs_generation: 0,
            frame_ring_slot: 0,
            skinned_mesh_globals_bg_layout,
            skinned_mesh_pipeline_layout,
            bone_gpu_bufs: HashMap::new(),
            bone_palette_uploaded: HashSet::new(),
            skinned_mesh_globals_bgs: HashMap::new(),
            terrain_splat_bg_layout,
            terrain_splat_pipeline_layout,
            terrain_splat_pipelines: HashMap::new(),
            terrain_splat_sampler,
            terrain_splat_keys: HashMap::new(),
            terrain_splat_bgs: HashMap::new(),
            terrain_families: Default::default(),
            mesh_pipeline_layout,
            texture_set_bg_layout,
            texture_set,
            texture_pool,
            shader_mesh_pipelines: HashMap::new(),
            repeat_sampler,
            linear_sampler,
            fullbright: false,
            wireframe: false,
            lights_bufs,
            lights_bgs,
            decal_bg_layout,
            decal_dummy_view,
            decal_absent,
            decal_present,
            decal_dummy_bg: None,
            lights_caster_bgs,
            ddgi,
            clustered,
            lights_bg_layout,
            shadows: false,
            shadow_size: 2048,
            shadow_range: 180.0,
            shadow_cascades: 3,
            shadow_near: 15.0,
            shadow_softness: 0.53,
            shadow_schedule: true,
            shadow_scheduler: features::shadow::ShadowScheduler::new(0),
            shadow_map: None,
            shadow_map_version: 0,
            lights_bgs_version: (u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX),
            depth_snapshot_views: std::array::from_fn(|_| None),
            depth_snapshot_version: 0,
            depth_snapshot_dummy_view,
            receiver_views: std::array::from_fn(|_| None),
            receiver_dummy_view,
            shadow_sampler,
            shadow_dummy_view,
            shadow_view_bufs,
            shadow_globals_bgs: std::array::from_fn(|_| None),
            skinned_shadow_globals_bgs: HashMap::new(),
            shadow_uniform_bufs,

            sky,

            debug_lines,
            light_markers,

            globals_buf,
            instance_buf,
            globals_bg,
            hud_globals_buf,
            hud_instance_buf,
            hud_globals_bg,
            font_bg,
            sprite_bg,
            map_bg,
            map_texture: None,

            particles,
            lightgrid,
            sprite_texture,
            sprite_atlas_size: SPRITE_ATLAS_MIN_SIZE,
            atlas: HashMap::new(),
            free_cells: (0..sprite_cells(SPRITE_ATLAS_MIN_SIZE)).collect(),
            nearest_sampler: sampler,
            surface: None,
            surface_config: None,
            vsync_enabled: true,
            low_latency: true,
            early_drawable: None,
            benchmark: false,
            manual_stepping: false,
            benchmark_last_present: None,
            render_scale: 1.0,
            flags_reported: false,
            output_target: None,
            output_blit: None,
            camera_textures: HashMap::new(),
            material_camera_scratch: None,
            linked_camera_handles: std::collections::HashSet::new(),
            capture_dof_bg_layout: None,
            capture_dof_pipeline: None,
            capture_dof_uniform: None,
            offscreen: None,
            frame_buf: Vec::new(),
            readback_idx: 0,
            readback_rx: None,
            readback_mapped: [false; 2],
            depth_targets,
            hdr,
            postfx,
            post,
            bloom,
            ao,
            ssil,
            volumetric,
            ao_dummy_view,
            scene_color_dummy_view,

            shaders,

            host_ui: None,
            host_ui_format: None,
            host_ui_font_px: None,
            pending_ui_input: crate::host_ui::UiFrameInput::default(),

            mesh_pool,
            mesh_allocators,
            mesh_gpu: crate::mesh_gpu_pool::MeshGpuPool::default(),
            slab_batches: HashMap::new(),
            scene: crate::gpu_scene::GpuScene::new(),
            scene_upload_stats: SceneUploadStats::default(),
            gpu_cull,
            transparent_sort,
            mesh_feature,
            depth_mesh_pipelines: HashMap::new(),
            shadow_mesh_pipelines: HashMap::new(),
            gbuffer_mesh_pipelines: HashMap::new(),
            terrain_splat_depth_pipeline: None,
            terrain_splat_gbuffer_pipeline: None,
            upload_prepped: false,
            hiz,
            decals,
            asset_meta: HashMap::new(),
            next_mesh_asset_id: 1,

            material_allocator,
            scene_sun_dir,
            scene_ambient,
            scene_fog,
            scene_fog_color,
            light_steps,
            light_rgb,
            ambient_min,
            last_profile: RenderFrameProfile::default(),
            gpu_timer,
            gpu_timer_frame: None,
            frame_seq: 0,
            pending_extract_ms: 0.0,
            pending_prep_ms: 0.0,
            pending_prep_ui_ms: 0.0,
            pending_prep_snapshot_ms: 0.0,
            pending_prep_cull_ms: 0.0,
            pending_prep_audio_ms: 0.0,
            pending_extract_gpu: crate::render_profile::SceneExtractGpuStats::default(),
            pending_game_frame_ui_ms: None,
            frame_mesh_gpu_uploads: 0,
            frame_mesh_gpu_cached: 0,
            uploaded_mesh_revs: Vec::new(),
            visible_seen_marks: Vec::new(),
            visible_seen_epoch: 0,
            mm_seen_marks: Vec::new(),
            mm_seen_epoch: 0,
            multimesh_ids_scratch: Vec::new(),
            visible_ids_scratch: Vec::new(),
            upload_list_scratch: Vec::new(),
            light_order_scratch: Vec::new(),
            defer_surface_submit: false,
            pending_surface_present: None,
            frame_capture_texture: None,
            capture: capture::CaptureState::new(),
        }
    }

    pub fn set_defer_surface_submit(&mut self, defer: bool) {
        self.defer_surface_submit = defer;
    }

    /// `r_speeds` HUD level. `>= 2` records GPU frame timestamps, `>= 3` the
    /// per-group breakdown (prepass/Hi-Z/AO/mesh/post); below 2 the renderer
    /// records nothing, so a closed HUD costs no timestamp work.
    pub fn set_gpu_timing_level(&mut self, level: usize) {
        self.gpu_timer.set_level(level as u32);
    }

    /// Finish the pending frame's timestamp session: write the frame-end
    /// timestamp and resolve the queries into the readback buffer. Returns the
    /// slot to [`Self::commit_frame_timer`] after the submit.
    fn finish_frame_timer(&mut self, encoder: &mut wgpu::CommandEncoder) -> Option<usize> {
        let session = self.gpu_timer_frame.take()?;
        let (slot, mask) = session.finish(encoder);
        self.gpu_timer.mark_encoded(slot, mask);
        Some(slot)
    }

    /// Map the readback of a finished session; call only after the command
    /// buffer that holds it was submitted.
    fn commit_frame_timer(&mut self, slot: Option<usize>) {
        if let Some(slot) = slot {
            self.gpu_timer.commit(slot);
        }
    }

    /// Apply `r_render_scale` to the next frame without reconfiguring the surface.
    pub fn set_render_scale(&mut self, scale: f32) {
        self.render_scale = if scale.is_finite() {
            scale.clamp(0.25, 1.0)
        } else {
            1.0
        };
    }

    /// Pixel extent of the composed frame and captures, before the window
    /// presentation blit. UI layout and input still use native coordinates.
    pub fn output_size(&self) -> (u32, u32) {
        let (w, h) = self
            .surface_config
            .as_ref()
            .map_or_else(frame_size, |c| (c.width, c.height));
        let scale = self.render_scale;
        if scale == 1.0 {
            return (w, h);
        }
        (
            (w as f32 * scale).round().max(1.0) as u32,
            (h as f32 * scale).round().max(1.0) as u32,
        )
    }

    /// Pixel extent of the main scene targets, matching the composed frame.
    pub fn scene_size(&self) -> (u32, u32) {
        self.output_size()
    }

    /// Update the HDR and LDR textures before any pass can take their views.
    pub(crate) fn ensure_scene_targets(&mut self) {
        let (w, h) = self.output_size();
        self.ensure_hdr_texture(w, h);
    }

    pub fn defer_surface_submit(&self) -> bool {
        self.defer_surface_submit
    }

    pub fn take_pending_surface_present(&mut self) -> Option<PendingSurfacePresent> {
        self.pending_surface_present.take()
    }

    /// Present on the calling thread. The submit worker must not call this:
    /// it shares the window-server lock with event polling.
    pub fn present_surface(&self, surface: wgpu::SurfaceTexture) -> f32 {
        let start = std::time::Instant::now();
        self.gpu.queue.present(surface);
        start.elapsed().as_secs_f32() * 1000.0
    }

    pub fn finish_deferred_surface_submit(
        &mut self,
        lum_copied: bool,
        tail: PendingSurfaceTail,
        submit_ms: f32,
        present_ms: f32,
    ) {
        self.queue_lum_readback_after_submit(lum_copied);
        self.queue_capture_readback_after_submit();
        // The deferred command buffer is on the queue by now: map its
        // timestamp readback.
        let timer_slot = tail.gpu_timer_slot.map(usize::from);
        self.commit_frame_timer(timer_slot);
        if let Some(ui) = tail.game_frame_ui_ms {
            self.last_profile.game_frame_ui_ms = ui;
        }
        self.last_profile.after_host_ui_ms = tail.after_host_ui_ms;
        self.last_profile.encoder_finish_ms = tail.encoder_finish_ms;
        self.last_profile.queue_submit_ms = submit_ms;
        self.last_profile.after_submit_ms = tail.encoder_finish_ms + submit_ms;
        self.last_profile.after_present_ms = present_ms;
        self.last_profile.after_encode_ms = tail.after_encode_ms;
    }

    /// CPU scene extract time for the upcoming draw (`r_speeds`).
    pub fn note_extract_ms(&mut self, ms: f32) {
        self.pending_extract_ms = ms;
    }

    pub fn note_game_frame_ui_ms(&mut self, ms: f32) {
        self.pending_game_frame_ui_ms = Some(ms);
    }

    pub fn note_prep_ms(&mut self, ms: f32) {
        self.pending_prep_ms = ms;
    }

    pub fn note_prep_breakdown(&mut self, ui_ms: f32, cull_ms: f32, audio_ms: f32) {
        self.pending_prep_ui_ms = ui_ms;
        self.pending_prep_cull_ms = cull_ms;
        self.pending_prep_audio_ms = audio_ms;
        self.pending_prep_snapshot_ms = cull_ms + audio_ms;
        self.pending_prep_ms = ui_ms + cull_ms + audio_ms;
    }

    /// Material GPU resolve stats from [`RenderExtractor`] (`r_loggpu`).
    pub fn note_extract_gpu_stats(&mut self, stats: crate::render_profile::SceneExtractGpuStats) {
        self.pending_extract_gpu = stats;
    }

    /// Last frame render breakdown (updated each `encode_frame`).
    pub fn frame_profile(&self) -> &RenderFrameProfile {
        &self.last_profile
    }

    /// Ring slot of the frame being encoded: every per-frame GPU resource
    /// (`frame_ring.rs`) is indexed by it. Advanced by `encode_compose`.
    pub(crate) fn frame_ring(&self) -> usize {
        usize::from(self.frame_ring_slot)
    }

    /// Apply a client light grid export (and the live `r_lightgrid` gate) to
    /// the GPU grid, once per frame before encoding. Returns whether the GPU
    /// grid is active (enabled and holding data). `export` is `None` on frames
    /// with no client change.
    pub fn lightgrid_sync(
        &mut self,
        export: Option<&deerpunk_engine_common::lightgrid_gpu::LightGridGpuExport>,
        enabled: bool,
    ) -> bool {
        self.lightgrid.sync(&self.gpu.queue, export, enabled)
    }

    /// Read access to the GPU light grid (consumers outside this crate, e.g.
    /// the client particle sim, submit/reserve through it).
    pub fn lightgrid(&self) -> &crate::lightgrid_gpu::LightGridGpu {
        &self.lightgrid
    }

    /// Mutable access to the GPU light grid: submit/reserve requests before the
    /// frame is encoded.
    pub fn lightgrid_mut(&mut self) -> &mut crate::lightgrid_gpu::LightGridGpu {
        &mut self.lightgrid
    }

    /// The persistent scene and the GPU light grid as disjoint borrows, so a
    /// scene sync can hand an entity's world position to
    /// [`crate::gpu_scene::GpuScene::sync_grid`] without a second `&mut self`.
    pub fn scene_and_lightgrid_mut(
        &mut self,
    ) -> (
        &mut crate::gpu_scene::GpuScene,
        &mut crate::lightgrid_gpu::LightGridGpu,
    ) {
        (&mut self.scene, &mut self.lightgrid)
    }

    /// Ensure (and return a clone of) the depth view of the current ring slot

    /// Adapter name + backend for `r_speeds` (e.g. `Apple M2 Pro [metal]`).
    pub fn adapter_label(&self) -> String {
        let info = self.gpu.adapter.get_info();
        let backend = match info.backend {
            wgpu::Backend::Vulkan => "vulkan",
            wgpu::Backend::Metal => "metal",
            wgpu::Backend::Dx12 => "dx12",
            wgpu::Backend::Gl => "gl",
            wgpu::Backend::BrowserWebGpu => "webgpu",
            _ => "noop",
        };
        format!("{} [{}]", info.name, backend)
    }

    /// Engine-known GPU memory usage (`r_speeds`). Approximate: everything the
    /// renderer allocated itself (swapchain is owned by the window system).
    pub fn vram_usage(&self) -> VramUsage {
        let meshes = self.mesh_pool.total_bytes();
        let mut textures: u64 = self.texture_pool.allocated_bytes();
        textures += texture_bytes(&self.sprite_texture);
        if let Some((tex, _, _)) = &self.map_texture {
            textures += texture_bytes(tex);
        }
        let materials = self.material_allocator.buffer_bytes();
        let mut targets = 0u64;
        if let Some(tex) = &self.hdr.texture {
            targets += texture_bytes(tex);
        }
        if let Some(tex) = &self.hdr.lum_texture {
            targets += texture_bytes(tex);
        }
        if let Some(view) = &self.material_camera_scratch {
            targets += texture_bytes(view.texture());
        }
        targets += texture_bytes(&self.hdr.lum_tex_256);
        targets += self.bloom.chain_texture_bytes();
        targets += self.depth_targets.vram_targets_bytes();
        // Scene buffers exist (and only then) after the first `sync_gpu`.
        let scene = if self.scene.generation() > 0 {
            self.scene.meta_buffer().size() + self.scene.geo_buffer().size()
        } else {
            0
        };
        VramUsage {
            meshes,
            textures,
            materials,
            targets,
            scene,
        }
    }

    /// Per-texture rows for `memreport`: every texture-pool entry plus the
    /// renderer-owned sprite atlas and map texture. Render targets (HDR,
    /// bloom, depth) stay in the `targets` bucket and are not listed.
    pub fn texture_info_rows(&self) -> Vec<TextureInfoRow> {
        let mut rows = self.texture_pool.info_rows();
        rows.push(TextureInfoRow {
            slot: None,
            released: false,
            tag: Some("sprite atlas"),
            format: format!("{:?}", self.sprite_texture.format()),
            width: self.sprite_texture.width(),
            height: self.sprite_texture.height(),
            mips: self.sprite_texture.mip_level_count(),
            bytes: texture_bytes(&self.sprite_texture),
        });
        if let Some((tex, _, _)) = &self.map_texture {
            rows.push(TextureInfoRow {
                slot: None,
                released: false,
                tag: Some("map"),
                format: format!("{:?}", tex.format()),
                width: tex.width(),
                height: tex.height(),
                mips: tex.mip_level_count(),
                bytes: texture_bytes(tex),
            });
        }
        rows
    }

    /// One-line VRAM bar for `r_speeds` (e.g. `vram 318M [####...] 31% of 1G`).
    pub fn vram_progress_line(&self, budget_bytes: u64) -> String {
        let used = self.vram_usage().total();
        let budget = budget_bytes.max(1);
        let frac = (used as f64 / budget as f64).clamp(0.0, 1.0);
        const W: usize = 20;
        let filled = (frac * W as f64).round() as usize;
        format!(
            "vram {:>6} [{}{}] {:>3.0}% of {}",
            fmt_bytes(used),
            "#".repeat(filled),
            ".".repeat(W - filled),
            frac * 100.0,
            fmt_bytes(budget)
        )
    }

    /// Bucket breakdown line for `r_speeds` 2+.
    pub fn vram_breakdown_line(&self) -> String {
        let v = self.vram_usage();
        format!(
            "vram mesh {}  tex {}  mat {}  targets {}  scene {}",
            fmt_bytes(v.meshes),
            fmt_bytes(v.textures),
            fmt_bytes(v.materials),
            fmt_bytes(v.targets),
            fmt_bytes(v.scene)
        )
    }

    /// What the last `upload_prep` sync uploaded into the scene buffers
    /// (`r_speeds`: `scene slots / transient / dirty bytes`).
    pub fn scene_upload_stats(&self) -> SceneUploadStats {
        self.scene_upload_stats
    }

    /// Set scene-level directional + ambient lighting.
    ///
    /// `sun_dir` — xyz = normalized direction, w = intensity (0 = sun off).
    /// `ambient` — rgb ambient color (alpha unused).
    pub fn set_scene_lighting(&mut self, sun_dir: [f32; 4], ambient: [f32; 4]) {
        self.scene_sun_dir = sun_dir;
        self.scene_ambient = ambient;
        let z = sun_dir[2].clamp(-1.0, 1.0);
        self.sky.scene_sky_day_k = smoothstep_gpu(-0.18, 0.32, z);
    }

    pub fn set_scene_fog(&mut self, start: f32, falloff: f32) {
        self.scene_fog = [start.max(0.0), falloff.max(1.0)];
    }

    /// Fog color, linear RGB (components are not clamped: gamelib decides).
    pub fn set_scene_fog_color(&mut self, color: [f32; 3]) {
        self.scene_fog_color = color;
    }

    /// Quantized lighting for meshes (`r_light_bits` / `r_light_quantize_rgb`).
    /// `bits = 0` disables quantization; `1..12` yields `2^bits - 1` steps.
    pub fn set_light_quantize(&mut self, bits: u32, independent_rgb: bool) {
        self.light_steps = if bits == 0 {
            0.0
        } else {
            ((1u32 << bits) - 1) as f32
        };
        self.light_rgb = if independent_rgb { 1.0 } else { 0.0 };
    }

    /// Minimum ambient/baked radiance floor (`r_ambient_min`): linear value in
    /// 0..0.05; 0 disables the floor (original behavior).
    pub fn set_ambient_min(&mut self, ambient_min: f32) {
        self.ambient_min = ambient_min.clamp(0.0, 0.05);
    }

    /// Current scene sun (xyz direction, w = intensity).
    pub fn scene_sun_dir(&self) -> [f32; 4] {
        self.scene_sun_dir
    }

    pub fn scene_ambient(&self) -> [f32; 4] {
        self.scene_ambient
    }

    /// Snapshot of uploaded GPU assets for the inspector `assets` collection.
    pub fn asset_inventory(&self) -> Vec<AssetEntry> {
        let mut out: Vec<AssetEntry> = self.asset_meta.values().cloned().collect();
        let mat_size = std::mem::size_of::<crate::material_allocator::MaterialGpuEntry>() as u64;
        for i in 0..self.material_allocator.len() {
            let id = ASSET_ID_MATERIAL | i as u64;
            out.push(AssetEntry {
                id,
                kind: AssetKind::Material,
                name: format!("material#{i}"),
                size: mat_size,
                width: None,
                height: None,
                layers: None,
                verts: None,
                indices: None,
            });
        }
        out.sort_by_key(|e| e.id);
        out
    }

    /// Update both swapchain settings in one reconfiguration.
    pub fn set_presentation(&mut self, vsync: bool, low_latency: bool) {
        if (self.vsync_enabled, self.low_latency) == (vsync, low_latency) {
            return;
        }
        self.vsync_enabled = vsync;
        self.low_latency = low_latency;
        self.reconfigure_surface_present_mode();
    }

    fn requested_frame_latency(&self) -> u32 {
        if self.low_latency {
            1
        } else {
            2
        }
    }

    pub fn low_latency_enabled(&self) -> bool {
        self.low_latency && !self.benchmark && !self.manual_stepping
    }

    pub fn vsync_enabled(&self) -> bool {
        self.vsync_enabled
    }

    /// `r_benchmark` — render every frame offscreen, present at most every
    /// [`BENCHMARK_PRESENT_INTERVAL`] so fps counters show the uncapped rate.
    pub fn set_benchmark(&mut self, on: bool) {
        if self.benchmark == on {
            return;
        }
        self.benchmark = on;
        // The first benchmark frame presents immediately.
        self.benchmark_last_present = None;
    }

    pub fn benchmark_enabled(&self) -> bool {
        self.benchmark
    }

    /// See the `manual_stepping` field.
    pub fn set_manual_stepping(&mut self, on: bool) {
        if on {
            self.discard_early_drawable();
        }
        self.manual_stepping = on;
    }

    /// `true` when the swapchain must be acquired + presented this frame:
    /// always outside benchmark mode, else only when 250 ms passed.
    fn benchmark_present_due(&self) -> bool {
        match self.benchmark_last_present {
            None => true,
            Some(last) => last.elapsed() >= BENCHMARK_PRESENT_INTERVAL,
        }
    }

    fn ensure_output_target(&mut self, format: wgpu::TextureFormat) -> wgpu::TextureView {
        let (width, height) = self.output_size();
        if let Some(view) = &self.output_target {
            let texture = view.texture();
            if (texture.width(), texture.height(), texture.format()) == (width, height, format) {
                return view.clone();
            }
        }
        let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("composed output"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.output_target = Some(view.clone());
        view
    }

    fn blit_output(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        target: &wgpu::TextureView,
    ) {
        let device = &self.gpu.device;
        let format = target.texture().format();
        if self.output_blit.as_ref().map(|blit| blit.format) != Some(format) {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("output blit"),
                source: wgpu::ShaderSource::Wgsl(
                    r#"
                    @group(0) @binding(0) var color: texture_2d<f32>;
                    @group(0) @binding(1) var src_sampler: sampler;

                    struct Vertex {
                        @builtin(position) pos: vec4f,
                        @location(0) uv: vec2f,
                    };

                    @vertex fn vs_main(@builtin(vertex_index) i: u32) -> Vertex {
                        let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
                        return Vertex(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv);
                    }

                    @fragment fn fs_main(v: Vertex) -> @location(0) vec4f {
                        return textureSample(color, src_sampler, v.uv);
                    }
                    "#
                    .into(),
                ),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("output blit"),
                bind_group_layouts: &[Some(&self.tex_bg_layout)],
                immediate_size: 0,
            });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("output blit"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
            let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("output blit"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            });
            self.output_blit = Some(OutputBlit {
                format,
                pipeline,
                sampler,
                source: None,
            });
        }
        let blit = self.output_blit.as_mut().expect("blitter initialized");
        if blit.source.as_ref().is_none_or(|(view, _)| view != output) {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("output blit"),
                layout: &self.tex_bg_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(output),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&blit.sampler),
                    },
                ],
            });
            blit.source = Some((output.clone(), bg));
        }
        let (_, bg) = blit.source.as_ref().expect("blit source bound");
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("output blit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&blit.pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }

    fn reconfigure_surface_present_mode(&mut self) {
        self.discard_early_drawable();
        self.frame_capture_texture = None; // configure() with a live stash is fatal
        let Some(surface) = &self.surface else {
            return;
        };
        let caps = surface.get_capabilities(&self.gpu.adapter);
        let mode = select_present_mode(&caps, self.vsync_enabled);
        let latency = self.requested_frame_latency();
        log::info!(
            "[renderer] r_vsync {} -> present mode {mode:?}, requested latency {latency} (supported {:?})",
            u8::from(self.vsync_enabled),
            caps.present_modes
        );
        if let Some(config) = &mut self.surface_config {
            if config.present_mode == mode && config.desired_maximum_frame_latency == latency {
                return;
            }
            config.present_mode = mode;
            config.desired_maximum_frame_latency = latency;
            surface.configure(&self.gpu.device, config);
        }
    }

    /// Подключает поверхность окна.
    pub fn set_surface(&mut self, surface: wgpu::Surface<'static>, width: u32, height: u32) {
        self.discard_early_drawable();
        self.frame_capture_texture = None;
        let caps = surface.get_capabilities(&self.gpu.adapter);
        let format = pick_surface_format(&caps);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            format,
            width,
            height,
            present_mode: select_present_mode(&caps, self.vsync_enabled),
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            view_formats: vec![],
            desired_maximum_frame_latency: self.requested_frame_latency(),
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        surface.configure(&self.gpu.device, &config);
        log::info!(
            "[renderer] surface {width}x{height} {:?}, present mode {:?}, requested latency {}",
            format,
            config.present_mode,
            config.desired_maximum_frame_latency
        );
        self.surface_config = Some(config);
        self.surface = Some(surface);
        self.output_target = None;
        self.output_blit = None;

        self.ensure_scene_targets();
        self.ensure_tonemap_pipeline(format);
    }

    pub fn set_host_ui_input(&mut self, input: crate::host_ui::UiFrameInput) {
        self.pending_ui_input = input;
    }

    pub fn host_ui_begin_frame(&mut self, width: f32, height: f32) {
        if !HOST_UI_ENABLED {
            return;
        }
        let format = self
            .surface_config
            .as_ref()
            .map(|c| c.format)
            .unwrap_or(TEX_FORMAT);
        let font_px = crate::host_ui::console_font_px(width, height);
        if self.host_ui_format != Some(format) || self.host_ui_font_px != Some(font_px) {
            self.host_ui = Some(crate::host_ui::HostUi::new(
                &self.gpu.device,
                &self.gpu.queue,
                format,
                font_px,
            ));
            self.host_ui_format = Some(format);
            self.host_ui_font_px = Some(font_px);
        }
        if let Some(ui) = self.host_ui.as_mut() {
            let input = std::mem::take(&mut self.pending_ui_input);
            ui.set_input(input);
            ui.begin_frame(width, height);
        }
    }

    /// Link-time image texture for host-UI sub-image widgets (tex id 2).
    /// No-op when the host UI is skipped (headless runs) or already uploaded.
    pub fn host_ui_set_image(&mut self, rgba: &[u8], w: u32, h: u32) {
        if let Some(ui) = self.host_ui.as_mut() {
            ui.set_image_rgba(&self.gpu.device, &self.gpu.queue, rgba, w, h);
        }
    }

    /// Пересобрать swapchain и все ресурсы кадра после resize окна.
    pub fn resize_framebuffer(&mut self, width: u32, height: u32) {
        // wgpu forbids configure()/get_current_texture() while a surface
        // texture is alive. SDL may report a resize after early acquisition.
        self.discard_early_drawable();
        self.frame_capture_texture = None;
        let w = width.max(1);
        let h = height.max(1);
        if let Some(config) = &mut self.surface_config {
            config.width = w;
            config.height = h;
            if let Some(surface) = &self.surface {
                surface.configure(&self.gpu.device, config);
            }
        }
        self.ensure_scene_targets();
        // Drop all per-target depth textures so they recreate at the new size on next use.
        self.depth_targets.clear_depth();
        self.postfx.invalidate_size();
        self.post.chain_mut().invalidate_size();
        self.offscreen = None;
        self.output_target = None;
        if let Some(blit) = self.output_blit.as_mut() {
            blit.source = None;
        }
    }

    /// Alias for [`Self::resize_framebuffer`].
    pub fn resize_surface(&mut self, width: u32, height: u32) {
        self.resize_framebuffer(width, height);
    }

    /// Загрузить свежеиспечённую зону карты в GPU-текстуру.
    pub fn upload_map(&mut self, pixmap: &Pixmap) {
        let w = pixmap.width();
        let h = pixmap.height();
        let recreate = match &self.map_texture {
            Some((_, ow, oh)) => *ow != w || *oh != h,
            None => true,
        };
        if recreate {
            let (tex, view) = self.create_sampled_texture_2d("map", w, h, TEX_FORMAT);
            let bg = self
                .gpu
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("map bg"),
                    layout: &self.tex_bg_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.repeat_sampler),
                        },
                    ],
                });
            self.map_bg = bg;
            self.map_texture = Some((tex, w, h));
        }
        let (tex, _, _) = self.map_texture.as_ref().expect("map texture");
        self.upload_rgba_with_mip_chain(tex, pixmap.data(), w, h);
    }

    /// Readback GPU map-текстуры (отладка: что реально залито на GPU).
    pub fn dump_map_texture(&mut self) -> Option<Vec<u8>> {
        let (tex, w, h) = self.map_texture.as_ref()?;
        let bpr = (4 * w + 255) & !255;
        let buf_size = (bpr as u64) * (*h as u64);
        let buf = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("map readback debug"),
            size: buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("map readback"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(*h),
                },
            },
            wgpu::Extent3d {
                width: *w,
                height: *h,
                depth_or_array_layers: 1,
            },
        );
        self.gpu.queue.submit([encoder.finish()]);
        self.gpu
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll map readback");
        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.gpu
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll map map");
        let map_res = match rx.recv_timeout(Duration::from_secs(5)) {
            Ok(r) => r,
            Err(_) => return None,
        };
        if map_res.is_err() {
            return None;
        }
        let data = slice.get_mapped_range().expect("mapped");
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for row in 0..*h {
            let start = (row as u64 * bpr as u64) as usize;
            out.extend_from_slice(&data[start..start + (w * 4) as usize]);
        }
        drop(data);
        buf.unmap();
        Some(out)
    }

    /// Включает/выключает wireframe (пересоздаёт map mesh pipeline).
    pub fn set_wireframe(&mut self, wireframe: bool) {
        if self.wireframe != wireframe {
            self.wireframe = wireframe;
            self.shader_mesh_pipelines.clear();
            self.depth_mesh_pipelines.clear();
            self.terrain_splat_depth_pipeline = None;
        }
    }

    /// Hot-reload built-in WGSL (sky, postfx, terrain, …) and drop cached pipelines.
    pub fn reload_shader_sources(&mut self, sources: ShaderSources) {
        self.shaders = sources;
        self.pipelines.clear();
        self.shader_mesh_pipelines.clear();
        self.depth_mesh_pipelines.clear();
        self.terrain_splat_pipelines.clear();
        self.terrain_splat_depth_pipeline = None;
        self.sky.clear_pipelines();
        self.debug_lines.clear_pipelines();
        self.hdr.tonemap_pipeline = None;
        self.hdr.tonemap_pipeline_format = None;
        self.hdr.lum_pipeline = None;
        self.bloom.invalidate();
        // Post-fx effects are gamelib-registered at runtime — nothing to
        // reload here.
    }

    pub fn set_godrays(&mut self, enabled: bool, strength: f32, decay: f32, density: f32) {
        self.postfx.godray_strength = if enabled { strength.max(0.0) } else { 0.0 };
        self.postfx.godray_decay = decay.clamp(0.5, 0.99);
        self.postfx.godray_density = density.clamp(0.2, 2.0);
    }

    // ── LDR post-fx compositor (gamelib-registered effects) ─────────────

    /// Register one named vec4 post-fx variable slot (see
    /// [`crate::postfx::PostFxChain::register_var`]).
    pub fn postfx_register_var(&mut self, name: &str) -> Result<(), String> {
        self.post.chain_mut().register_var(name)
    }

    /// Stage one post-fx variable's vec4 value for the next frame.
    pub fn postfx_set_var(&mut self, name: &str, value: [f32; 4]) -> Result<(), String> {
        self.post.chain_mut().set_var(name, value)
    }

    /// Register a post-fx effect module from WGSL (see
    /// [`crate::postfx::PostFxChain::register_effect`]).
    pub fn postfx_register_effect(
        &mut self,
        name: &str,
        wgsl: String,
        gate: Option<&str>,
    ) -> Result<(), String> {
        self.post.chain_mut().register_effect(name, wgsl, gate)
    }

    /// Unregister a post-fx effect by name.
    pub fn postfx_unregister_effect(&mut self, name: &str) -> Result<(), String> {
        self.post.chain_mut().unregister_effect(name)
    }

    /// Enable/disable a registered post-fx effect.
    pub fn postfx_set_effect_enabled(&mut self, name: &str, on: bool) -> Result<(), String> {
        self.post.chain_mut().set_enabled(name, on)
    }

    /// Enable/disable the previous-frame LDR history buffer (`t_history`):
    /// effects that sample `t_history` get the previous frame's tonemapped
    /// image. Off by default — no texture, no copy.
    pub fn postfx_set_history(&mut self, on: bool) {
        self.post.chain_mut().set_history_enabled(on);
    }

    /// `v1:renderer:postfx_history_decay` — fraction of the previous
    /// accumulated history kept each frame. `0` restores the plain
    /// previous-frame copy; the value is clamped to `[0, 1]` (non-finite → 0).
    pub fn postfx_set_history_decay(&mut self, decay: f32) {
        self.post.chain_mut().set_history_decay(decay);
    }

    /// Install or unload the 16³ color-grading LUT (gamelib `postfx_lut`):
    /// `rgba` is `16³·4` bytes in RGB axis order; `None` unloads.
    /// See [`crate::postfx::PostFxChain::set_lut_data`].
    pub fn postfx_set_lut(&mut self, rgba: Option<&[u8]>) -> Result<(), String> {
        self.post
            .chain_mut()
            .set_lut_data(&self.gpu.device, &self.gpu.queue, rgba)
    }

    /// `r_show_light_sources` — light-marker billboards over the tonemapped
    /// output (`features/light_markers.rs`).
    pub fn set_show_light_sources(&mut self, enabled: bool) {
        self.light_markers.set_enabled(enabled);
    }

    /// `r_gbuffer_debug` — 0 off, 1 normals, 2 albedo (the tonemap slot
    /// shows the chosen G-buffer target; `features/post.rs`).
    pub fn set_gbuffer_debug(&mut self, mode: u32) {
        self.post.set_gbuffer_debug(mode);
    }

    /// `r_shadow_debug` — 0 off, else the 1-based sun cascade the tonemap
    /// slot shows raw (`features/post.rs`).
    pub fn set_shadow_debug(&mut self, mode: u32) {
        self.post.set_shadow_debug(mode);
    }

    pub fn set_aa_strength(&mut self, strength: f32) {
        self.postfx.aa_strength = strength.clamp(0.0, 1.0);
    }

    // ── Nuklear ──────────────────────────────────────────────────

    pub fn swapchain_layout(&self) -> Option<(u32, u32, wgpu::TextureFormat)> {
        self.surface_config
            .as_ref()
            .map(|c| (c.width, c.height, c.format))
    }

    /// Swapchain present mode name (`fifo` / `mailbox` / `immediate`), for the
    /// inspector `facts` collection; `"none"` when no surface is configured.
    pub fn present_mode(&self) -> String {
        self.surface_config
            .as_ref()
            .map(|c| format!("{:?}", c.present_mode).to_lowercase())
            .unwrap_or_else(|| "none".into())
    }

    /// Adapter indirect-draw feature support (inspector `facts` collection):
    /// `(multi_draw_indirect, indirect_first_instance)`.
    pub fn indirect_features(&self) -> (bool, bool) {
        (
            self.gpu.multi_draw_indirect,
            self.gpu.indirect_first_instance,
        )
    }

    pub fn host_ui_end_frame(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
    ) {
        if !HOST_UI_ENABLED {
            return;
        }
        if let Some(ui) = self.host_ui.as_mut() {
            ui.end_frame(&self.gpu.device, &self.gpu.queue, encoder, target);
        }
    }

    pub fn render_to_surface(
        &mut self,
        snapshot: &RenderSnapshot,
        shaders: &ShaderRegistry,
    ) -> Result<(), FrameError> {
        self.render_to_surface_compose(std::slice::from_ref(snapshot), snapshot, shaders)
    }

    /// Multi-camera frame: cameras by `order` → HUD/tonemap (Bevy-style stack).
    pub fn render_to_surface_compose(
        &mut self,
        cameras: &[RenderSnapshot],
        post: &RenderSnapshot,
        shaders: &ShaderRegistry,
    ) -> Result<(), FrameError> {
        self.render_to_surface_compose_with_game_frame(
            cameras,
            post,
            None,
            std::ptr::null_mut(),
            None,
            shaders,
        )
    }

    /// Put swapchain backpressure ahead of input and simulation, without a GPU idle wait.
    pub fn reserve_drawable(&mut self) -> Result<(), FrameError> {
        if self.early_drawable.is_some() {
            return Ok(());
        }
        let Some(surface) = &self.surface else {
            return Ok(());
        };
        self.frame_capture_texture = None;
        let start = std::time::Instant::now();
        crate::gamelib_profile::zone_begin("render.acquire");
        let acquired = surface.get_current_texture();
        crate::gamelib_profile::zone_end();
        self.last_profile.surface_acquire_ms = start.elapsed().as_secs_f32() * 1000.0;
        self.early_drawable = Some(match acquired {
            wgpu::CurrentSurfaceTexture::Success(st)
            | wgpu::CurrentSurfaceTexture::Suboptimal(st) => st,
            wgpu::CurrentSurfaceTexture::Timeout => return Err(FrameError::SurfaceTimeout),
            wgpu::CurrentSurfaceTexture::Occluded => return Err(FrameError::SurfaceOccluded),
            wgpu::CurrentSurfaceTexture::Outdated => return Err(FrameError::SurfaceOutdated),
            wgpu::CurrentSurfaceTexture::Lost => return Err(FrameError::SurfaceLost),
            wgpu::CurrentSurfaceTexture::Validation => return Err(FrameError::SurfaceValidation),
        });
        Ok(())
    }

    pub fn discard_early_drawable(&mut self) {
        self.early_drawable = None;
    }

    pub fn render_to_surface_compose_with_game_frame(
        &mut self,
        cameras: &[RenderSnapshot],
        post: &RenderSnapshot,
        game_frame_fn: Option<extern "C" fn(*mut std::ffi::c_void)>,
        game_frame_ctx: *mut std::ffi::c_void,
        gamelib_ui_render: Option<deerpunk_engine_ffi::GamelibUiRenderFn>,
        shaders: &ShaderRegistry,
    ) -> Result<(), FrameError> {
        crate::gamelib_profile::zone_begin("render.readback");
        self.process_lum_readback();
        self.process_capture_readback();
        self.gpu_cull.poll_stats();
        self.gpu_timer.poll();
        crate::gamelib_profile::zone_end();

        if self.surface.is_none() {
            return Ok(());
        }

        // `r_benchmark`: acquire + present only when a present is due. macOS
        // paces `nextDrawable` at the display refresh even with `r_vsync 0`,
        // so presenting every frame caps the loop at the monitor rate. Frames
        // without a due present render into the swapchain-format offscreen
        // target instead and never touch the drawable.
        let present_due =
            !self.manual_stepping && (!self.benchmark || self.benchmark_present_due());
        self.frame_capture_texture = None;
        let current = if present_due {
            if self.benchmark {
                self.benchmark_last_present = Some(std::time::Instant::now());
            }
            // Late acquisition for throughput mode, first frame, or a resize after polling.
            self.reserve_drawable()?;
            self.early_drawable.take()
        } else {
            self.discard_early_drawable();
            self.last_profile.surface_acquire_ms = 0.0;
            None
        };
        let format = self
            .surface_config
            .as_ref()
            .map(|c| c.format)
            .unwrap_or(TEX_FORMAT);

        self.ensure_scene_targets();
        let hdr_view = self.hdr.view.clone().expect("HDR texture not initialized");

        let (sw, sh) = self
            .surface_config
            .as_ref()
            .map(|c| (c.width as f32, c.height as f32))
            .unwrap_or((800.0, 600.0));
        self.host_ui_begin_frame(sw, sh);

        let game_frame_ui_ms = game_frame_fn.map(|f| {
            let start = std::time::Instant::now();
            crate::gamelib_profile::zone_begin("render.game_ui");
            f(game_frame_ctx);
            crate::gamelib_profile::zone_end();
            start.elapsed().as_secs_f32() * 1000.0
        });

        let output_size = self.output_size();
        let output_view = match &current {
            Some(current) if (current.texture.width(), current.texture.height()) == output_size => {
                // Native path: compose directly into the drawable, without a blit.
                if !self.benchmark {
                    self.output_target = None;
                }
                if let Some(blit) = self.output_blit.as_mut() {
                    blit.source = None;
                }
                current
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default())
            }
            _ => self.ensure_output_target(format),
        };
        if self.capture.wants_capture() {
            self.frame_capture_texture = Some(output_view.texture().clone());
        }

        crate::gamelib_profile::zone_begin("render.encode");
        let encoder = self.encode_compose(
            cameras,
            post,
            &hdr_view,
            format,
            Some(&output_view),
            shaders,
        );
        crate::gamelib_profile::zone_end();
        self.finish_surface_encoder(
            encoder,
            current,
            &output_view,
            game_frame_ui_ms,
            gamelib_ui_render,
        );
        Ok(())
    }

    fn encode_compose(
        &mut self,
        cameras: &[RenderSnapshot],
        post: &RenderSnapshot,
        view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        surface_view: Option<&wgpu::TextureView>,
        shaders: &ShaderRegistry,
    ) -> wgpu::CommandEncoder {
        use crate::frame::scope::Phase;

        self.report_runtime_flags_once();
        // `write_buffer` goes through wgpu's staging belt and is ordered before this
        // submit. The uniform ring keeps the previous frame's slot alive. Do not
        // `poll(wait_indefinitely)` here — that stalls the GPU for a full frame.
        self.upload_prepped = false;
        // Bone palettes are pushed by both the shadow and the mesh prepare in
        // one frame; this marks what the frame already uploaded (see
        // `ensure_skinned_bone_bind_group`). Without the clear here the surface
        // path (`encode_compose`) uploads each palette only on its first frame
        // and every skinned mesh freezes in its bind pose.
        self.bone_palette_uploaded.clear();
        // Cross-pass artifacts live in `FrameResources`, created fresh below —
        // nothing carries over from the previous frame.
        self.frame_ring_slot = self.frame_ring_slot.wrapping_add(1) % FRAME_RING_SLOTS as u8;
        let frame_start = std::time::Instant::now();
        let mut lap = frame_start;
        let mut prof = RenderFrameProfile::default();
        let mut draw_acc = FrameDrawAccum::default();
        prof.extract_ms = self.pending_extract_ms;
        prof.prep_ms = self.pending_prep_ms;
        prof.prep_ui_ms = self.pending_prep_ui_ms;
        prof.prep_snapshot_ms = self.pending_prep_snapshot_ms;
        prof.prep_cull_ms = self.pending_prep_cull_ms;
        prof.prep_audio_ms = self.pending_prep_audio_ms;
        prof.extract_gpu = self.pending_extract_gpu;
        self.frame_mesh_gpu_uploads = 0;
        self.frame_mesh_gpu_cached = 0;
        prof.graph_nodes.clear();

        let primary = cameras.first().unwrap_or(post);
        prof.sprite_instances = primary.instances.len() as u32;
        prof.hud_instances = post.hud.len() as u32;
        // Every draw is an arena command in a batch group; the passes count
        // them below (`mesh_stats.indirect_commands`).
        prof.mesh_draws = 0;
        prof.point_lights = primary.point_lights.len() as u32;
        (prof.width, prof.height) = self.output_size();

        let pipeline = match self.pipelines.get(&self.hdr.format) {
            Some(p) => p.clone(),
            None => {
                let p = self.build_pipeline(self.hdr.format);
                self.pipelines.insert(self.hdr.format, p.clone());
                p
            }
        };

        let fw = frame_width() as f32;
        let fh = frame_height() as f32;
        let hud_vp: [[f32; 4]; 4] = [
            [2.0 / fw, 0.0, 0.0, 0.0],
            [0.0, -2.0 / fh, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0, 1.0],
        ];

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame encoder"),
            });
        let mut gpu_timer = self.gpu_timer.begin(&mut encoder);

        let mut res = FrameResources::default();
        for (cam_i, cam) in cameras.iter().enumerate() {
            let mut frame_ctx = FrameCtx {
                snapshot: cam,
                hdr_view: view,
                hdr_format: self.hdr.format,
                surface_format: format,
                surface_view,
                shaders,
                prof: &mut prof,
                draw_acc: &mut draw_acc,
                lap: &mut lap,
                primary: cam_i == 0,
                camera: cam_i,
                sprite_pipeline: pipeline.clone(),
                hud_vp,
                depth_prepass_ran: false,
                gbuffer_prepass_ran: false,
                res: &mut res,
            };
            crate::frame::executor::run_frame_graph(
                self,
                &mut frame_ctx,
                &mut encoder,
                Phase::Camera,
                gpu_timer.as_mut(),
            );
        }
        {
            let mut frame_ctx = FrameCtx {
                snapshot: post,
                hdr_view: view,
                hdr_format: self.hdr.format,
                surface_format: format,
                surface_view,
                shaders,
                prof: &mut prof,
                draw_acc: &mut draw_acc,
                lap: &mut lap,
                primary: false,
                camera: 0,
                sprite_pipeline: pipeline.clone(),
                hud_vp,
                depth_prepass_ran: false,
                gbuffer_prepass_ran: false,
                res: &mut res,
            };
            crate::frame::executor::run_frame_graph(
                self,
                &mut frame_ctx,
                &mut encoder,
                Phase::Post,
                gpu_timer.as_mut(),
            );
        }

        prof.total_encode_ms = frame_start.elapsed().as_secs_f32() * 1000.0;
        // Every mesh draw is an arena command in a batch group.
        prof.mesh_draws = prof.mesh_stats.indirect_commands;
        // GPU cull counters of the last completed readback (one frame of
        // latency, like the occlusion queries this replaces).
        if let Some((candidates, visible, occluded)) = self.gpu_cull.last_stats() {
            prof.scene_candidates = candidates;
            prof.scene_visible = visible;
            prof.scene_occluded = occluded;
        }
        let visible_instances = primary.instances.len() as u32 + prof.mesh_draws;
        prof.speeds_hud = FrameSpeedsHud {
            dip_count: draw_acc.dip_count,
            shader_bind: draw_acc.shader_bind,
            render_passes: draw_acc.render_passes,
            bind_groups: draw_acc.bind_groups,
            texture_pages: draw_acc.texture_pages,
            vertex_binds: draw_acc.vertex_binds,
            index_binds: draw_acc.index_binds,
            indirect_draws: draw_acc.indirect_draws,
            frame_total_tris: (draw_acc.index_count / 3).min(u32::MAX as u64) as u32,
            drawn_batches: self.gpu_cull.last_drawn().map_or(0, |d| d.groups),
            drawn_commands: self.gpu_cull.last_drawn().map_or(0, |d| d.commands),
            drawn_tris: self
                .gpu_cull
                .last_drawn()
                .map_or(0, |d| (d.indices / 3).min(u32::MAX as u64) as u32),
            visible_world_lights: post.visible_world_lights,
            visible_dyn_lights: primary.point_lights.len() as u32,
            visible_sun_lights: if self.scene_sun_dir[3] > 0.001 { 1 } else { 0 },
            visible_instances,
            visible_occluders: post.visible_occluders,
        };
        // Last completed GPU timestamp readback (a frame or two late).
        if let Some(t) = self.gpu_timer.last() {
            prof.gpu_ms = Some(t.total_ms);
            prof.gpu_pass_ms = t.pass_ms;
        }
        let (upload_bytes, upload_calls) = crate::render_profile::take_uploads();
        prof.upload_bytes = upload_bytes;
        prof.upload_calls = upload_calls;
        // The session is finished at `encoder.finish` (after the host UI), not
        // here, so the total covers the frame's whole command stream.
        self.gpu_timer_frame = gpu_timer;
        self.frame_seq = self.frame_seq.wrapping_add(1);
        prof.frame_seq = self.frame_seq;
        self.last_profile = prof;

        encoder
    }

    /// One-shot INFO report of the runtime-renderer flags, emitted on the
    /// first encoded frame of this renderer. The client syncs `r_*` cvars
    /// every frame before encode, so the first frame already carries the
    /// final configuration; the report never repeats (`encode_compose` runs
    /// once per frame, resize included — the guard keeps it one line).
    fn report_runtime_flags_once(&mut self) {
        if self.flags_reported {
            return;
        }
        self.flags_reported = true;
        let aa = self.postfx.aa_strength > 0.0;
        log::info!(
            "[renderer] flags: gbuffer {}, aa {}, cull {}, ao {}, ssil {}, ddgi {}, shadows {} ({} cascades, {}px), volumetric {}, draw_transparent {}, fullbright {}, render scale {:.2}, vsync {}",
            self.mesh_feature.gbuffer,
            aa,
            self.mesh_feature.occlusion,
            self.ao.is_enabled(),
            self.ssil.is_enabled(),
            self.ddgi.is_enabled(),
            self.shadows,
            self.shadow_cascades,
            self.shadow_size,
            self.volumetric.is_enabled(),
            self.mesh_feature.draw_transparent,
            self.fullbright,
            self.render_scale,
            u8::from(self.vsync_enabled),
        );
    }

    pub fn render_to_surface_with_game_frame(
        &mut self,
        snapshot: &RenderSnapshot,
        game_frame_fn: Option<extern "C" fn(*mut std::ffi::c_void)>,
        game_frame_ctx: *mut std::ffi::c_void,
        gamelib_ui_render: Option<deerpunk_engine_ffi::GamelibUiRenderFn>,
        shaders: &ShaderRegistry,
    ) -> Result<(), FrameError> {
        self.render_to_surface_compose_with_game_frame(
            std::slice::from_ref(snapshot),
            snapshot,
            game_frame_fn,
            game_frame_ctx,
            gamelib_ui_render,
            shaders,
        )
    }

    fn finish_surface_encoder(
        &mut self,
        mut encoder: wgpu::CommandEncoder,
        current: Option<wgpu::SurfaceTexture>,
        output_view: &wgpu::TextureView,
        game_frame_ui_ms: Option<f32>,
        gamelib_ui_render: Option<deerpunk_engine_ffi::GamelibUiRenderFn>,
    ) {
        crate::gamelib_profile::zone_begin("render.poll");
        let _ = self.gpu.device.poll(wgpu::PollType::Poll);
        crate::gamelib_profile::zone_end();
        let tail_start = std::time::Instant::now();

        crate::gamelib_profile::zone_begin("render.host_ui");
        if let Some(f) = gamelib_ui_render {
            let output = output_view.texture();
            let args = deerpunk_engine_ffi::GamelibUiRenderArgs {
                version: deerpunk_engine_ffi::GAMELIB_UI_API_VERSION,
                encoder: (&mut encoder as *mut wgpu::CommandEncoder).cast::<std::ffi::c_void>(),
                color_view: output_view as *const wgpu::TextureView as *mut std::ffi::c_void,
                width: output.width() as f32,
                height: output.height() as f32,
            };
            // SAFETY: The callback borrows the live encoder and view for this call.
            unsafe {
                let _ = f(&args);
            }
        }

        self.host_ui_end_frame(&mut encoder, output_view);
        crate::gamelib_profile::zone_end();
        let after_host_ui_ms = tail_start.elapsed().as_secs_f32() * 1000.0;

        let lum_copied = self.append_lum_copy_to_encoder(&mut encoder);
        self.encode_capture_copy_after_ui(&mut encoder);
        if let Some(current) = &current {
            if &current.texture != output_view.texture() {
                let drawable = current
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                self.blit_output(&mut encoder, output_view, &drawable);
            }
        }

        // Include UI, capture and the final presentation blit in GPU time.
        let gpu_timer_slot = self.finish_frame_timer(&mut encoder);

        let finish_start = std::time::Instant::now();
        crate::gamelib_profile::zone_begin("render.finish");
        let cmd_buf = encoder.finish();
        crate::gamelib_profile::zone_end();
        let encoder_finish_ms = finish_start.elapsed().as_secs_f32() * 1000.0;

        let tail = PendingSurfaceTail {
            after_host_ui_ms,
            encoder_finish_ms,
            game_frame_ui_ms,
            after_encode_ms: tail_start.elapsed().as_secs_f32() * 1000.0,
            gpu_timer_slot: gpu_timer_slot.map(|s| s as u8),
        };

        if self.defer_surface_submit {
            // A pending frame the host never kicked is dropped here; free its
            // timestamp slot instead of leaking it.
            if let Some(old) = self.pending_surface_present.take() {
                if let Some(slot) = old.tail.gpu_timer_slot {
                    self.gpu_timer.discard(slot as usize);
                }
            }
            self.pending_surface_present = Some(PendingSurfacePresent {
                cmds: vec![cmd_buf],
                surface: current,
                lum_copied,
                tail,
            });
            return;
        }

        let submit_start = std::time::Instant::now();
        crate::gamelib_profile::zone_begin("render.submit");
        self.gpu.queue.submit([cmd_buf]);
        crate::gamelib_profile::zone_end();
        let queue_submit_ms = submit_start.elapsed().as_secs_f32() * 1000.0;
        self.queue_lum_readback_after_submit(lum_copied);
        self.queue_capture_readback_after_submit();
        self.commit_frame_timer(gpu_timer_slot);
        let after_submit_ms = encoder_finish_ms + queue_submit_ms;

        // `None` = benchmark frame: nothing was acquired, nothing to present.
        let mut after_present_ms = 0.0;
        if let Some(current) = current {
            let present_start = std::time::Instant::now();
            crate::gamelib_profile::zone_begin("render.present");
            self.gpu.queue.present(current);
            crate::gamelib_profile::zone_end();
            after_present_ms = present_start.elapsed().as_secs_f32() * 1000.0;
        }

        if let Some(ui) = game_frame_ui_ms {
            self.last_profile.game_frame_ui_ms = ui;
        }
        self.last_profile.after_host_ui_ms = after_host_ui_ms;
        self.last_profile.encoder_finish_ms = encoder_finish_ms;
        self.last_profile.queue_submit_ms = queue_submit_ms;
        self.last_profile.after_submit_ms = after_submit_ms;
        self.last_profile.after_present_ms = after_present_ms;
        self.last_profile.after_encode_ms = tail.after_encode_ms;
    }

    /// Compose an offscreen frame at [`Self::output_size`] and return the
    /// previous tightly packed RGBA frame, or an empty slice after a resize
    /// until the first new-size readback completes.
    pub fn render_offscreen(
        &mut self,
        snapshot: &RenderSnapshot,
        shaders: &ShaderRegistry,
    ) -> &[u8] {
        let (w, h) = self.output_size();
        let bytes_per_row = capture::padded_bytes_per_row(w);
        let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        self.process_lum_readback();
        self.gpu_timer.poll();

        self.ensure_offscreen(w, h);
        let buf_idx = self.readback_idx;

        // Collect the previous frame, skipping GPU row padding.
        if let Some(rx) = &self.readback_rx {
            match rx.try_recv() {
                Ok(Ok(())) => {
                    if let Some(off) = &self.offscreen {
                        let prev_idx = 1 - buf_idx;
                        let slice = off.readback[prev_idx].slice(..);
                        let data = slice.get_mapped_range().expect("mapped range");
                        self.frame_buf.clear();
                        let row_len = w as usize * 4;
                        if row_len == bytes_per_row as usize {
                            self.frame_buf.extend_from_slice(&data);
                        } else {
                            self.frame_buf.reserve(row_len * h as usize);
                            for row in data.chunks_exact(bytes_per_row as usize) {
                                self.frame_buf.extend_from_slice(&row[..row_len]);
                            }
                        }
                        drop(data);
                        off.readback[prev_idx].unmap();
                    }
                    self.readback_mapped[1 - buf_idx] = false;
                    self.readback_rx = None;
                }
                Ok(Err(e)) => {
                    log::error!("[gpu] readback map error: {e:?}");
                    self.readback_mapped[1 - buf_idx] = false;
                    self.readback_rx = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    // Still pending — return previous frame_buf
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    log::error!("[gpu] readback channel disconnected");
                    self.readback_rx = None;
                }
            }
        }

        // A pending map must not survive reuse of its buffer.
        if self.readback_mapped[buf_idx] {
            if let Some(off) = &self.offscreen {
                off.readback[buf_idx].unmap();
            }
            self.readback_mapped[buf_idx] = false;
        }

        let offscreen = self.offscreen.as_ref().expect("offscreen target ensured");
        let output = offscreen.view.clone();
        let readback_clone = offscreen.readback[buf_idx].clone();
        self.ensure_scene_targets();
        let hdr = self.hdr.view.clone().expect("HDR texture not initialized");
        let mut encoder = self.encode_compose(
            std::slice::from_ref(snapshot),
            snapshot,
            &hdr,
            TEX_FORMAT,
            Some(&output),
            shaders,
        );
        let lum_copied = self.append_lum_copy_to_encoder(&mut encoder);
        encoder.copy_texture_to_buffer(
            output.texture().as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_clone,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let gpu_timer_slot = self.finish_frame_timer(&mut encoder);
        self.gpu.queue.submit([encoder.finish()]);
        self.commit_frame_timer(gpu_timer_slot);
        self.queue_lum_readback_after_submit(lum_copied);

        // The callback fires on the next device poll.
        let slice = readback_clone.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.readback_rx = Some(rx);
        self.readback_mapped[buf_idx] = true;

        self.readback_idx = 1 - buf_idx;

        &self.frame_buf
    }

    fn ensure_offscreen(&mut self, w: u32, h: u32) {
        let needs = match &self.offscreen {
            Some(off) => off.width != w || off.height != h,
            None => true,
        };
        if needs {
            let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("offscreen"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: TEX_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let readback_size = u64::from(capture::padded_bytes_per_row(w)) * u64::from(h);
            let readback = [
                self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("offscreen readback 0"),
                    size: readback_size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("offscreen readback 1"),
                    size: readback_size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
            ];
            self.readback_idx = 0;
            self.readback_rx = None;
            self.readback_mapped = [false; 2];
            self.frame_buf.clear();
            self.offscreen = Some(Offscreen {
                view,
                readback,
                width: w,
                height: h,
            });
        }
    }

    /// Create a D3D12 shared texture that can be imported by another process.
    /// Returns the wgpu Texture, its TextureView, and the raw HANDLE as i64.
    #[cfg(target_os = "windows")]
    pub fn create_shared_texture(&mut self, w: u32, h: u32) -> Option<SharedTexture> {
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;

        let hal_device = unsafe { self.gpu.device.as_hal::<wgpu::hal::api::Dx12>() }?;
        let raw_device = hal_device.raw_device();

        let resource_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: w as u64,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };

        let heap_props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };

        let mut resource: Option<ID3D12Resource> = None;
        unsafe {
            raw_device
                .CreateCommittedResource(
                    &heap_props,
                    D3D12_HEAP_FLAG_SHARED,
                    &resource_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut resource,
                )
                .ok()?;

            let shared_handle = raw_device
                .CreateSharedHandle(resource.as_ref().unwrap(), None, 0, None)
                .ok()?;

            let handle_val = shared_handle.0 as i64;

            let hal_texture = wgpu::hal::dx12::Device::texture_from_raw(
                resource.unwrap(),
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureDimension::D2,
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                1,
                1,
            );

            let texture = self
                .gpu
                .device
                .create_texture_from_hal::<wgpu::hal::api::Dx12>(
                    hal_texture,
                    &wgpu::TextureDescriptor {
                        label: Some("shared_texture"),
                        size: wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: TEX_FORMAT,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                    wgpu::TextureUses::COLOR_TARGET | wgpu::TextureUses::RESOURCE,
                );

            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

            Some(SharedTexture {
                texture,
                view,
                handle: handle_val,
                width: w,
                height: h,
            })
        }
    }

    /// D3D12 HANDLE export — not available on macOS/Linux (Metal/Vulkan).
    #[cfg(not(target_os = "windows"))]
    #[allow(dead_code)]
    pub fn create_shared_texture(&mut self, _w: u32, _h: u32) -> Option<SharedTexture> {
        None
    }

    /// Create a double-buffered pair of shared GPU textures for zero-copy viewport.
    #[cfg(target_os = "windows")]
    pub fn create_shared_texture_pair(&mut self, w: u32, h: u32) -> Option<SharedTexturePair> {
        let a = self.create_shared_texture(w, h)?;
        let b = self.create_shared_texture(w, h)?;
        Some(SharedTexturePair {
            buffers: [a, b],
            read_idx: 0,
        })
    }

    #[cfg(not(target_os = "windows"))]
    #[allow(dead_code)]
    pub fn create_shared_texture_pair(&mut self, _w: u32, _h: u32) -> Option<SharedTexturePair> {
        None
    }

    /// Render the composed frame into a D3D12 shared texture without CPU readback.
    /// Allocate the shared texture at [`Self::output_size`] to avoid resampling.
    #[cfg(target_os = "windows")]
    pub fn render_into_shared(
        &mut self,
        snapshot: &RenderSnapshot,
        shared: &SharedTexture,
        shaders: &ShaderRegistry,
    ) {
        self.process_lum_readback();
        self.gpu_timer.poll();
        self.ensure_scene_targets();
        let hdr = self.hdr.view.clone().expect("HDR texture not initialized");
        let intermediate = ((shared.width, shared.height) != self.output_size())
            .then(|| self.ensure_output_target(TEX_FORMAT));
        let output = intermediate.as_ref().unwrap_or(&shared.view);
        let mut encoder = self.encode_compose(
            std::slice::from_ref(snapshot),
            snapshot,
            &hdr,
            TEX_FORMAT,
            Some(output),
            shaders,
        );
        let lum_copied = self.append_lum_copy_to_encoder(&mut encoder);
        if let Some(output) = intermediate.as_ref() {
            self.blit_output(&mut encoder, output, &shared.view);
        }
        let gpu_timer_slot = self.finish_frame_timer(&mut encoder);
        self.gpu.queue.submit([encoder.finish()]);
        self.queue_lum_readback_after_submit(lum_copied);
        self.commit_frame_timer(gpu_timer_slot);
        self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
    }

    #[cfg(not(target_os = "windows"))]
    #[allow(dead_code)]
    pub fn render_into_shared(
        &mut self,
        _snapshot: &RenderSnapshot,
        _shared: &SharedTexture,
        _shaders: &ShaderRegistry,
    ) {
    }

    fn encode_texture_camera(
        &mut self,
        snapshot: &RenderSnapshot,
        view: &wgpu::TextureView,
        shaders: &ShaderRegistry,
        material_output: Option<wgpu::Texture>,
    ) -> wgpu::CommandEncoder {
        self.upload_prepped = false;
        // Bone palettes are pushed by both the shadow and the mesh prepare in
        // one frame; this marks what the frame already uploaded (see
        // `ensure_skinned_bone_bind_group`).
        self.bone_palette_uploaded.clear();
        let frame_start = std::time::Instant::now();
        let mut lap = frame_start;
        let mut prof = RenderFrameProfile::default();
        let mut draw_acc = FrameDrawAccum::default();
        prof.extract_ms = self.pending_extract_ms;
        prof.prep_ms = self.pending_prep_ms;
        prof.prep_ui_ms = self.pending_prep_ui_ms;
        prof.prep_snapshot_ms = self.pending_prep_snapshot_ms;
        prof.prep_cull_ms = self.pending_prep_cull_ms;
        prof.prep_audio_ms = self.pending_prep_audio_ms;
        prof.extract_gpu = self.pending_extract_gpu;
        self.frame_mesh_gpu_uploads = 0;
        self.frame_mesh_gpu_cached = 0;
        prof.sprite_instances = snapshot.instances.len() as u32;
        prof.hud_instances = snapshot.hud.len() as u32;
        prof.point_lights = snapshot.point_lights.len() as u32;
        prof.width = frame_width();
        prof.height = frame_height();

        let pipeline = match self.pipelines.get(&self.hdr.format) {
            Some(p) => p.clone(),
            None => {
                let p = self.build_pipeline(self.hdr.format);
                self.pipelines.insert(self.hdr.format, p.clone());
                p
            }
        };

        let w = frame_width() as f32;
        let h = frame_height() as f32;
        let hud_vp: [[f32; 4]; 4] = [
            [2.0 / w, 0.0, 0.0, 0.0],
            [0.0, -2.0 / h, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0, 1.0],
        ];

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame encoder"),
            });
        let mut gpu_timer = self.gpu_timer.begin(&mut encoder);

        let mut res = FrameResources {
            material_camera_color: material_output.map(MaterialCameraColor::new),
            ..Default::default()
        };
        let mut frame_ctx = FrameCtx {
            snapshot,
            hdr_view: view,
            hdr_format: self.hdr.format,
            surface_format: self.hdr.format,
            surface_view: None,
            shaders,
            prof: &mut prof,
            draw_acc: &mut draw_acc,
            lap: &mut lap,
            primary: false,
            // A standalone texture camera must not sample the primary view's AO.
            camera: 1,
            sprite_pipeline: pipeline.clone(),
            hud_vp,
            depth_prepass_ran: false,
            gbuffer_prepass_ran: false,
            res: &mut res,
        };

        crate::frame::executor::run_frame_graph(
            self,
            &mut frame_ctx,
            &mut encoder,
            crate::frame::scope::Phase::Camera,
            gpu_timer.as_mut(),
        );

        if let Some(color) = res.material_camera_color {
            color.copy_to_output(&mut encoder, view.texture());
        }

        prof.total_encode_ms = frame_start.elapsed().as_secs_f32() * 1000.0;
        prof.mesh_draws = prof.mesh_stats.indirect_commands;
        if let Some((candidates, visible, occluded)) = self.gpu_cull.last_stats() {
            prof.scene_candidates = candidates;
            prof.scene_visible = visible;
            prof.scene_occluded = occluded;
        }
        let visible_instances = snapshot.instances.len() as u32 + prof.mesh_draws;
        prof.speeds_hud = FrameSpeedsHud {
            dip_count: draw_acc.dip_count,
            shader_bind: draw_acc.shader_bind,
            render_passes: draw_acc.render_passes,
            bind_groups: draw_acc.bind_groups,
            texture_pages: draw_acc.texture_pages,
            vertex_binds: draw_acc.vertex_binds,
            index_binds: draw_acc.index_binds,
            indirect_draws: draw_acc.indirect_draws,
            frame_total_tris: (draw_acc.index_count / 3).min(u32::MAX as u64) as u32,
            drawn_batches: self.gpu_cull.last_drawn().map_or(0, |d| d.groups),
            drawn_commands: self.gpu_cull.last_drawn().map_or(0, |d| d.commands),
            drawn_tris: self
                .gpu_cull
                .last_drawn()
                .map_or(0, |d| (d.indices / 3).min(u32::MAX as u64) as u32),
            visible_world_lights: snapshot.visible_world_lights,
            visible_dyn_lights: snapshot.point_lights.len() as u32,
            visible_sun_lights: if self.scene_sun_dir[3] > 0.001 { 1 } else { 0 },
            visible_instances,
            visible_occluders: snapshot.visible_occluders,
        };
        // Last completed GPU timestamp readback (a frame or two late).
        if let Some(t) = self.gpu_timer.last() {
            prof.gpu_ms = Some(t.total_ms);
            prof.gpu_pass_ms = t.pass_ms;
        }
        let (upload_bytes, upload_calls) = crate::render_profile::take_uploads();
        prof.upload_bytes = upload_bytes;
        prof.upload_calls = upload_calls;
        // The session is finished by the submit path, not here.
        self.gpu_timer_frame = gpu_timer;
        self.frame_seq = self.frame_seq.wrapping_add(1);
        prof.frame_seq = self.frame_seq;
        self.last_profile = prof;

        encoder
    }

    /// Queue a UI frame to be drawn after tonemap on the next `encode_frame`.
    ///
    /// The previous frame's resource entries are retired once the UI pass has
    /// consumed them: `ui_upload == false` here means the pass `take`n the flag
    /// last frame, so its meshes/textures are already in the ui_pass GPU caches
    /// and `next` replaces the pending frame — the next UI pass then uploads
    /// only what actually changed, instead of replaying the whole accumulated
    /// set (font atlas included) on every frame.
    ///
    /// Folding (`UiFrame::absorb`) only happens while `ui_upload` is still set
    /// — i.e. the previous encode never reached the UI pass (surface
    /// acquisition failure, UI hidden). Older deltas are kept then, so a fast
    /// producer can never orphan draws that reference never-uploaded meshes
    /// (the UI pass silently skips those forever).
    pub fn set_ui_frame(&mut self, frame: Option<deerpunk_engine_common::ui_draw::UiFrame>) {
        match frame {
            Some(next) => {
                match self.pending_ui.take() {
                    // `ui_upload == false` means the UI pass consumed the
                    // previous pending frame (`take`n the flag there): its
                    // entries are already in the ui_pass GPU caches, so
                    // `absorb_delta` retires them and the next UI pass uploads
                    // only this frame's actual delta instead of replaying the
                    // whole accumulated set (font atlas included).
                    Some(mut prev) => {
                        prev.absorb_delta(next, !self.ui_upload);
                        self.pending_ui = Some(prev);
                    }
                    None => self.pending_ui = Some(next),
                }
                self.ui_upload = true;
            }
            None => {
                self.pending_ui = None;
                self.ui_upload = false;
            }
        }
    }

    /// Queue a surface frame to be rendered into its offscreen RT
    /// (`surface_<id>`) on the next frame. `None` retires the surface: its
    /// pending frame, RT, and GPU caches are freed.
    ///
    /// Delta folding mirrors [`Self::set_ui_frame`]: while the previous frame
    /// has not been consumed by the surface pass, its resource deltas are
    /// kept, so a fast producer never orphans draws referencing
    /// never-uploaded meshes.
    pub fn set_surface_frame(
        &mut self,
        id: u32,
        frame: Option<deerpunk_engine_common::ui_draw::UiFrame>,
    ) {
        match frame {
            Some(next) => {
                let consumed = !self.surfaces.upload.get(&id).copied().unwrap_or(true);
                match self.surfaces.pending.get_mut(&id) {
                    // `surface_upload[id] == false` means the surface pass
                    // consumed the previous frame: its entries are already in
                    // the per-surface GPU caches, so `absorb_delta` retires
                    // them and the next upload replays only this frame's
                    // actual delta.
                    Some(prev) => prev.absorb_delta(next, consumed),
                    None => {
                        self.surfaces.pending.insert(id, next);
                    }
                }
                self.surfaces.upload.insert(id, true);
            }
            None => self.destroy_surface(id),
        }
    }

    /// Frees the surface's pending frame, RT, and GPU caches.
    pub fn destroy_surface(&mut self, id: u32) {
        self.surfaces.pending.remove(&id);
        self.surfaces.upload.remove(&id);
        self.surfaces.textures.remove(&id);
        self.ui_pass.release_surface(id);
    }

    /// Rendered surface texture by handle (surface id). `None` until the
    /// surface's first frame has been rendered into its RT.
    pub fn surface_texture(&self, id: u32) -> Option<&SurfaceTexture> {
        self.surfaces.textures.get(&id)
    }

    /// Replaces the screen-sprite list drawn topmost after the UI composite.
    /// Coordinates are framebuffer pixels, origin top-left; `texture` is a
    /// handle from [`Renderer::surface_texture`].
    pub fn set_screen_sprites(&mut self, sprites: Vec<crate::ui_pass::ScreenSprite>) {
        self.ui_pass.set_screen_sprites(sprites);
    }

    /// Allocate a one-mip linear HDR output slot for a material camera.
    /// Returns 0 if the dimensions are invalid or allocation fails.
    pub fn alloc_camera_texture(&mut self, width: u32, height: u32) -> u32 {
        self.texture_pool
            .alloc_camera_texture(&self.gpu.device, width, height)
            .map_or(0, |slot| slot.0)
    }

    /// Drop material camera outputs that were never adopted by a material.
    /// Call after the scene's material slots have been released.
    pub fn flush_camera_textures(&mut self) {
        self.texture_pool.flush_camera_textures();
        self.drop_material_camera_scratch();
    }

    fn drop_material_camera_scratch(&mut self) {
        if self.material_camera_scratch.take().is_some() {
            self.depth_targets.clear_material_camera();
        }
    }

    /// Render offscreen cameras before the surface samples their output.
    /// Material outputs update only on revision changes and remain owned by
    /// their materials even if the camera is absent. UI previews and capture
    /// use a separate game-chosen handle namespace and expire when absent.
    pub fn render_camera_textures(
        &mut self,
        snapshots: &[RenderSnapshot],
        shaders: &ShaderRegistry,
    ) {
        let mut rendered: std::collections::HashSet<u32> = Default::default();
        // Expire a texture capture whose handle stopped rendering (or never
        // rendered): without this a typoed handle would block later captures.
        self.capture.tick_texture_capture();
        for snap in snapshots {
            let RenderTarget::Texture {
                handle,
                width,
                height,
                format,
                material,
            } = snap.target
            else {
                continue;
            };
            if let Some(target) = material {
                if handle == target.slot
                    && width == target.width
                    && height == target.height
                    && format == self.hdr.format
                {
                    self.render_material_camera(snap, target, shaders);
                }
                continue;
            }
            if handle == 0 {
                continue;
            }
            let (w, h) = (width.max(1), height.max(1));
            let recreate = match self.camera_textures.get(&handle) {
                Some(rt) => rt.width != w || rt.height != h,
                None => true,
            };
            if recreate {
                let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("camera_texture"),
                    size: wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: self.hdr.format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                self.camera_textures.insert(
                    handle,
                    CameraTextureRt {
                        texture,
                        view,
                        width: w,
                        height: h,
                    },
                );
            }
            let view = self.camera_textures[&handle].view.clone();
            // Not the primary camera: camera_primary passes (sun shadow, HiZ,
            // occlusion cull, post) must not run for a small offscreen view,
            // even when a capture uses its own geometry prepass.
            // The capture's DoF reads the same slot's final depth on this
            // encoder; only surface composition advances the ring.
            let ring = self.frame_ring();
            let mut encoder = self.encode_texture_camera(snap, &view, shaders, None);
            // One-shot texture capture: tonemap the just-rendered HDR RT into
            // a fresh sRGB RGBA8 texture on the same encoder, then stage the
            // copy — the frame taken by `capture_take` is exactly the frame
            // the RT was rendered this tick. No extra camera render.
            if self.capture.wants_texture_capture(handle) {
                let texture = self.camera_textures[&handle].texture.clone();
                self.encode_texture_capture(&mut encoder, &texture, &view, snap, ring);
            }
            self.gpu.queue.submit([encoder.finish()]);
            self.queue_capture_readback_after_submit();
            // UI link under id = handle: the RmlUi document references
            // `preview://<handle>`; a stale id from a previous link is
            // replaced (idempotent per frame).
            let device = self.gpu.device.clone();
            let texture = self.camera_textures[&handle].texture.clone();
            self.ui_pass.link_texture(&device, handle, &texture);
            rendered.insert(handle);
        }
        // Disappearance: linked but not rendered this frame → unlink + drop.
        let gone: Vec<u32> = self
            .linked_camera_handles
            .difference(&rendered)
            .copied()
            .collect();
        for handle in gone {
            self.capture.cancel_texture_capture(handle);
            self.ui_pass.unlink_texture(handle);
            self.camera_textures.remove(&handle);
        }
        self.linked_camera_handles = rendered;
    }

    fn render_material_camera(
        &mut self,
        snapshot: &RenderSnapshot,
        target: deerpunk_engine_common::components::CameraMaterialTarget,
        shaders: &ShaderRegistry,
    ) {
        let Some(output) = self.texture_pool.camera_texture_to_update(
            target.slot,
            target.width,
            target.height,
            target.revision,
        ) else {
            return;
        };
        let size = output.size();
        let output = output.clone();
        if self
            .material_camera_scratch
            .as_ref()
            .is_none_or(|view| view.texture().size() != size)
        {
            let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("material camera scratch"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.hdr.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            self.material_camera_scratch =
                Some(texture.create_view(&wgpu::TextureViewDescriptor::default()));
        }
        let view = self.material_camera_scratch.as_ref().unwrap().clone();
        let encoder = self.encode_texture_camera(snapshot, &view, shaders, Some(output));
        self.gpu.queue.submit([encoder.finish()]);
        self.texture_pool
            .set_camera_revision(target.slot, target.revision);
    }

    /// Tonemap a rendered camera-texture RT into a fresh sRGB RGBA8 texture
    /// and record its staging copy for the pending texture capture. Same
    /// tonemap chain (exposure, mode, sun) as the composed surface frame,
    /// without bloom (the RT never ran the post phase) and without the
    /// UI/HUD overlays.
    fn encode_texture_capture(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        hdr_texture: &wgpu::Texture,
        hdr_view: &wgpu::TextureView,
        snap: &RenderSnapshot,
        ring: usize,
    ) {
        // Opt-in near-only DoF (`cam_pass::CAPTURE_NEAR_DOF`): preblur the
        // HDR RT from the camera's own depth before tonemapping, on this
        // capture frame only. The `invalidate_tonemap_bind()` calls below
        // keep the source swap safe (the tonemap bind cache is size-keyed).
        let dof_view =
            if snap.pass_mask & deerpunk_engine_common::components::cam_pass::CAPTURE_NEAR_DOF != 0
            {
                Some(self.encode_capture_near_dof(encoder, hdr_view, ring, snap))
            } else {
                None
            };
        let tonemap_src: &wgpu::TextureView = dof_view.as_ref().unwrap_or(hdr_view);
        let (w, h) = (hdr_texture.width(), hdr_texture.height());
        let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("camera_texture capture"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TEX_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        // The surface and the camera may have identical dimensions but different HDR views.
        self.postfx.invalidate_tonemap_bind();
        self.ensure_tonemap_pipeline(TEX_FORMAT);
        let pipeline = self
            .hdr
            .tonemap_pipeline
            .as_ref()
            .expect("tonemap pipeline ensured")
            .clone();
        self.postfx.encode_tonemap_chain(
            &self.gpu.device,
            &self.gpu.queue,
            encoder,
            tonemap_src,
            None,
            0.0,
            w,
            h,
            TEX_FORMAT,
            &view,
            &pipeline,
            &self.hdr.tonemap_uniform_buf,
            self.hdr.exposure,
            self.hdr.tonemap_mode,
            self.scene_sun_dir,
            snap.view_proj,
            snap.camera_pos,
            None,
        );
        self.postfx.invalidate_tonemap_bind();
        self.encode_capture_copy_from(encoder, &texture);
    }
    /// Lazily creates the near-DoF capture pipeline: bind group layout,
    /// pipeline (tonemap-style fullscreen triangle, target = the HDR RT
    /// format) and the 96-byte uniform.
    fn ensure_capture_dof_pipeline(&mut self) {
        if self.capture_dof_pipeline.is_some() {
            return;
        }
        let shader = self
            .gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("capture near-dof shader"),
                source: wgpu::ShaderSource::Wgsl(CAPTURE_NEAR_DOF_WGSL.into()),
            });
        let layout = self
            .gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("capture near-dof bg layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let pipeline_layout =
            self.gpu
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("capture near-dof pipeline layout"),
                    bind_group_layouts: &[Some(&layout)],
                    immediate_size: 0,
                });
        let pipeline = self
            .gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("capture near-dof pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: self.hdr.format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
        let uniform = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("capture near-dof uniform"),
            size: size_of::<CaptureDofGlobals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.capture_dof_bg_layout = Some(layout);
        self.capture_dof_pipeline = Some(pipeline);
        self.capture_dof_uniform = Some(uniform);
    }

    /// Records the one-shot near-DoF preblur (`cam_pass::CAPTURE_NEAR_DOF`)
    /// on the capture encoder: the HDR RT blurred into a fresh same-format
    /// texture, sampling this camera's own depth ring slot (the passes just
    /// finished writing it on the same encoder). Returns the blurred view,
    /// or the input view unchanged when the depth slot is not available —
    /// a capture never blocks on the effect.
    fn encode_capture_near_dof(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        hdr_view: &wgpu::TextureView,
        ring: usize,
        snap: &RenderSnapshot,
    ) -> wgpu::TextureView {
        let Some(depth_view) = self
            .depth_targets
            .ring_slot_sample_view(ring, snap.depth.target)
        else {
            log::debug!(
                "[renderer] capture near-dof: no depth slot for target {:?}, capture unblurred",
                snap.depth.target
            );
            return hdr_view.clone();
        };
        self.ensure_capture_dof_pipeline();
        // The depth slot is sized to the RT (`DepthTargets::prepare`); its
        // dimensions are the blur's target size.
        let (w, h) = (depth_view.texture().width(), depth_view.texture().height());
        let globals = CaptureDofGlobals {
            inv_view_proj: snap.inv_view_proj,
            camera_pos: [
                snap.camera_pos[0],
                snap.camera_pos[1],
                snap.camera_pos[2],
                0.0,
            ],
            screen: [w as f32, h as f32],
            _padding: [0.0; 2],
        };
        let uniform = self.capture_dof_uniform.as_ref().unwrap();
        self.gpu
            .queue
            .write_buffer(uniform, 0, bytemuck::bytes_of(&globals));
        let bg_layout = self.capture_dof_bg_layout.as_ref().unwrap();
        let bind = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("capture near-dof bg"),
                layout: bg_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(hdr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.postfx.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: uniform.as_entire_binding(),
                    },
                ],
            });
        let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("camera_texture capture near_dof"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.hdr.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let pipeline = self.capture_dof_pipeline.as_ref().unwrap().clone();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("capture near-dof pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        view
    }

    fn draw_batched(
        pass: &mut wgpu::RenderPass<'_>,
        instances: &[Instance],
        sprite_bg: &wgpu::BindGroup,
        map_bg: &wgpu::BindGroup,
        font_bg: &wgpu::BindGroup,
        draw_acc: &mut FrameDrawAccum,
    ) {
        let mut i = 0usize;
        while i < instances.len() {
            let tex = instances[i].tex;
            let start = i;
            while i < instances.len() && instances[i].tex == tex {
                i += 1;
            }
            let bg = match tex {
                TexSel::Sprite => sprite_bg,
                TexSel::Map => map_bg,
                _ => font_bg,
            };
            pass.set_bind_group(1, bg, &[]);
            let batch = (i - start) as u32;
            pass.draw(0..4, start as u32..i as u32);
            draw_acc.note_draw_verts(4 * batch);
        }
    }
}

impl Default for Renderer {
    fn default() -> Self {
        panic!("Renderer::default() is not supported — use Renderer::new(shaders) instead");
    }
}

// `Shape` кастается в u32; завязка на номера вариантов в шейдере.
const _: () = {
    assert!(Shape::Texture as u32 == 0);
    assert!(Shape::Solid as u32 == 1);
    assert!(Shape::Circle as u32 == 2);
};
#[cfg(test)]
mod capture_near_dof_tests {
    /// Parses and fully validates the capture near-DoF shader — validation
    /// also enforces the WGSL uniformity rules (all `textureSample` calls
    /// outside non-uniform control flow).
    #[test]
    fn capture_near_dof_wgsl_validates() {
        let module = naga::front::wgsl::parse_str(super::CAPTURE_NEAR_DOF_WGSL)
            .expect("parse capture_near_dof.wgsl");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::default(),
        );
        validator
            .validate(&module)
            .expect("validate capture_near_dof.wgsl");
        let globals = module
            .global_variables
            .iter()
            .find_map(|(_, var)| (var.space == naga::AddressSpace::Uniform).then_some(var.ty))
            .unwrap();
        let naga::TypeInner::Struct { span, .. } = module.types[globals].inner else {
            panic!("expected a uniform struct");
        };
        assert_eq!(span as usize, size_of::<super::CaptureDofGlobals>());
    }
}

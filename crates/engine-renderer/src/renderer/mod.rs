//! GPU-бэкенд рендерера (wgpu).
//!
//! Принимает `RenderSnapshot` (display list: какие спрайты/примитивы на экране
//! и в каком порядке) и превращает его в инстансированный draw:
//! - резолвит `Arc<Pixmap>` в атлас спрайтов (dedup по указателю, upload при первом
//!   появлении, evict при переполнении атласа),
//! - грузит font-atlas и карту мира отдельными текстурами,
//! - рисует в порядке списка (порядок = z-index), батча по текстуре,
//! - умеет два выхода: surface окна и offscreen + readback RGBA (headless).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use bytemuck::{Pod, Zeroable};
use deerpunk_engine_common::frame::{frame_height, frame_size, frame_width};
use deerpunk_engine_common::material::ShaderId;

use crate::shader_registry::ShaderRegistry;
use tiny_skia::Pixmap;
use wgpu::util::DeviceExt;

use crate::asset_inventory::{ASSET_ID_MATERIAL, AssetEntry, AssetKind};
use crate::bone_gpu::GPU_BONE_BLOCK_SIZE;
use crate::font::{ATLAS_H, ATLAS_W, build_font_atlas};
use crate::frame::context::FrameCtx;
use crate::render_profile::{FrameDrawAccum, FrameSpeedsHud, RenderFrameProfile};
use crate::snapshot::{Instance, RenderSnapshot, Shape, TexSel};
use crate::texture_array::{MAX_SIZE_CLASSES, TextureArrayPool};

pub(crate) mod features;

pub use features::bloom::BloomTuning;
pub use features::terrain_splat::{TerrainFamilies, TerrainSplatKey};

mod capture;
mod frame_ring;

pub(crate) use frame_ring::{FRAME_RING_SLOTS, per_slot};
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

pub(crate) fn build_rgba_mipmap_chain(
    base: &[u8],
    width: u32,
    height: u32,
) -> Vec<(u32, u32, Vec<u8>)> {
    let mut levels = vec![(width, height, base.to_vec())];
    let mut w = width;
    let mut h = height;
    while w > 1 || h > 1 {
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

/// Размер атласа спрайтов (квадрат) в пикселях.
pub(crate) const SPRITE_ATLAS_SIZE: u32 = 2048;
/// Сторона ячейки атласа. Танки 149×118 умещаются в 160×160.
pub(crate) const SPRITE_CELL: u32 = 160;
pub(crate) const SPRITE_COLS: u32 = SPRITE_ATLAS_SIZE / SPRITE_CELL;
pub(crate) const SPRITE_CELLS: usize = (SPRITE_COLS * SPRITE_COLS) as usize;

/// Максимум инстансов за кадр.
const MAX_INSTANCES: usize = 8192;

/// Формат всех наших текстур и offscreen-таргета (без sRGB — байты как были
/// в CPU-пикспмапе, чтобы картинка совпадала с прежним рендерером).
pub(crate) const TEX_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Block/item/albedo PNG atlases (sRGB storage, linear sample).
pub(crate) const ALBEDO_TEX_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
pub(crate) const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Colour targets of the geometry prepass (`r_gbuffer 1`, primary camera):
/// `normal` = xyz normalized world-space normal with the normal map applied,
/// w = roughness; `albedo` = rgb linear base colour, a = metallic. Float
/// targets so the frame's screen-space passes (AO normals, SSIL in phase 2)
/// read them unclamped; `Rgba16Float` filters, so debug views can sample.
pub(crate) const GBUFFER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// One depth buffer in the per-target depth ring, with the view the mesh
/// passes render into and the depth-only view the HiZ build samples.
pub(crate) struct DepthTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    /// Depth-as-texture (`texture_depth_2d`, aspect DepthOnly) for the HiZ
    /// level-0 pass.
    sample_view: wgpu::TextureView,
}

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

impl DepthTexture {
    fn new(device: &wgpu::Device, w: u32, h: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sample_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("depth_sample"),
            format: Some(DEPTH_FORMAT),
            dimension: Some(wgpu::TextureViewDimension::D2),
            usage: None,
            aspect: wgpu::TextureAspect::DepthOnly,
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: None,
        });
        Self {
            texture,
            view,
            sample_view,
        }
    }
}

/// One depth buffer per frame-ring slot for a target id: the frame's depth
/// prepass writes slot [`Renderer::frame_ring`], the mesh pass and the HiZ
/// build read the same slot; the next frame uses the other one.
pub(crate) struct DepthRing {
    slots: [DepthTexture; FRAME_RING_SLOTS],
}

impl DepthRing {
    fn new(device: &wgpu::Device, w: u32, h: u32) -> Self {
        Self {
            slots: per_slot(|_| DepthTexture::new(device, w, h)),
        }
    }
}

/// The two colour targets of the geometry prepass for one ring slot, sized
/// with the depth they ring next to. The G-buffer normal is the no-G-buffer
/// marker: the pass clears both targets to zero, and `0,0,0` as a normal
/// tells the AO pass (and the phase-2 SSIL) to fall back to the normal
/// reconstructed from depth.
pub(crate) struct GbufferTarget {
    normal_texture: wgpu::Texture,
    normal_view: wgpu::TextureView,
    albedo_texture: wgpu::Texture,
    albedo_view: wgpu::TextureView,
}

impl GbufferTarget {
    fn new(device: &wgpu::Device, w: u32, h: u32) -> Self {
        let make = |label: &str| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w.max(1),
                    height: h.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: GBUFFER_FORMAT,
                // TEXTURE_BINDING: the AO pass and the `r_gbuffer_debug`
                // view sample the same views the pass renders into.
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            (texture, view)
        };
        let (normal_texture, normal_view) = make("gbuffer normal");
        let (albedo_texture, albedo_view) = make("gbuffer albedo");
        Self {
            normal_texture,
            normal_view,
            albedo_texture,
            albedo_view,
        }
    }
}

/// The geometry prepass's colour targets, one set per frame-ring slot for a
/// target id, allocated only for primary cameras (the only ones the AO pass
/// and the debug view read through). Recreated with the depth ring on a
/// scene-size change.
pub(crate) struct GbufferRing {
    slots: [GbufferTarget; FRAME_RING_SLOTS],
}

impl GbufferRing {
    fn new(device: &wgpu::Device, w: u32, h: u32) -> Self {
        Self {
            slots: per_slot(|_| GbufferTarget::new(device, w, h)),
        }
    }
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
    pub grain: String,
    pub ui: String,
    /// Ordered LDR post chain (`gamedir/shaders/post_fx/chain.toml`), loaded
    /// by the client; `None` when no manifest exists (tonemap → surface).
    pub post_fx: Option<crate::postfx::PostChainSources>,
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
}

const _: () = assert!(std::mem::size_of::<MeshViewUniform>() == 80);

pub(crate) const MAX_POINT_LIGHTS: usize = 32;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuPointLight {
    position: [f32; 3],
    range: f32,
    color: [f32; 3],
    intensity: f32,
}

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
}

const _: () = assert!(std::mem::size_of::<LightsUniform>() == 64 + 32 * MAX_POINT_LIGHTS);
const _: () = assert!(std::mem::size_of::<GpuPointLight>() == 32);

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
    _pad: u32,
}

const _: () = assert!(std::mem::size_of::<ClusterGridUniform>() == 32);

#[derive(Clone, Copy)]
pub(crate) struct SpriteSlot {
    uv: [f32; 4],
}

/// Matches `gamedir/shaders/debug.wgsl` (view/proj only — not the sky dome).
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
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    readback: [wgpu::Buffer; 2],
    width: u32,
    height: u32,
}

/// Offscreen final-color target for benchmark frames (`r_benchmark`).
struct BenchmarkTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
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

/// Rendered surface texture: the offscreen RT of one UI surface (`surface_<id>`)
/// plus its sampling bind group. Keyed by surface id in
/// [`Renderer::surface_textures`]; lives until the surface is destroyed or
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

    /// Pending surface frames: surface id → delta-merged `UiFrame`.
    pending_surfaces: HashMap<u32, deerpunk_engine_common::ui_draw::UiFrame>,
    /// Per-surface upload flag consumed by the surface pass (mirrors `ui_upload`).
    surface_upload: HashMap<u32, bool>,
    /// Rendered surface textures keyed by surface id. Populated by the
    /// surface pass; sampled by the screen-sprite pass and handed to the
    /// gamelib as texture handles ([`Renderer::surface_texture`]).
    surface_textures: HashMap<u32, SurfaceTexture>,

    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    pipeline_layout: wgpu::PipelineLayout,
    tex_bg_layout: wgpu::BindGroupLayout,

    mesh_globals_bg_layout: wgpu::BindGroupLayout,
    /// Group 0 of static mesh pipelines: binding 0 = `scene.meta_buffer()`,
    /// binding 2 = the view uniform. `None` until the first scene sync; rebuilt
    /// whenever `mesh_globals_bgs_generation` differs from `scene.generation()`.
    mesh_globals_bgs: [Option<wgpu::BindGroup>; FRAME_RING_SLOTS],
    mesh_view_bufs: [wgpu::Buffer; FRAME_RING_SLOTS],
    /// Scene generation the group 0 bind groups were built at.
    mesh_globals_bgs_generation: u64,
    /// Ring slot of the frame being encoded, read through [`Self::frame_ring`].
    frame_ring_slot: u8,
    skinned_mesh_globals_bg_layout: wgpu::BindGroupLayout,
    skinned_mesh_pipeline_layout: wgpu::PipelineLayout,
    bone_gpu_bufs: HashMap<u32, wgpu::Buffer>,
    skinned_mesh_globals_bgs: HashMap<u32, [wgpu::BindGroup; FRAME_RING_SLOTS]>,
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
    /// Group 1 of every mesh pipeline: material SSBO + one texture array per size class.
    texture_set_bg_layout: wgpu::BindGroupLayout,
    /// Rebuilt when a texture array or the material SSBO is recreated (`texture_set_key`).
    texture_set_bg: Option<wgpu::BindGroup>,
    texture_set_key: Option<(u64, u64, u64, u64, u64)>,
    /// Texture arrays indexed by `TextureRole as usize`.
    textures: [TextureArrayPool; 4],
    /// Stand-in array view for size classes no pool has created yet.
    texture_unused_view: wgpu::TextureView,
    /// Per-shader opaque mesh pipelines (`ShaderId` from registry).
    /// `(shader_id, format, skinned_bind_group_layout, transparent, cull)` —
    /// static draws use `skinned = false`, skinned draws `true`; `cull` is the
    /// resolved face-culling (`#@shader cull=` or the pass default).
    shader_mesh_pipelines: HashMap<
        (
            ShaderId,
            wgpu::TextureFormat,
            bool,
            bool,
            Option<wgpu::Face>,
        ),
        wgpu::RenderPipeline,
    >,
    repeat_sampler: wgpu::Sampler,
    /// Trilinear with anisotropy: the materials of shaders declaring
    /// `#@shader filter=linear` (bit 15 of their texture slots).
    linear_sampler: wgpu::Sampler,
    /// `r_fullbright` — mesh lighting forced off in the shader.
    fullbright: bool,
    wireframe: bool,
    lights_bufs: [wgpu::Buffer; FRAME_RING_SLOTS],
    lights_bgs: [wgpu::BindGroup; FRAME_RING_SLOTS],
    /// Same layout, binding 1 on the dummy view: the caster passes bind
    /// group 2 too (the pipeline layout requires it), and binding the real
    /// shadow array there would conflict with the layer being rendered into
    /// (depth write is exclusive). Caster shaders never sample it.
    lights_caster_bgs: [wgpu::BindGroup; FRAME_RING_SLOTS],
    /// Layout of group 2 (lights + sun shadow receiver bindings); kept for
    /// the bind-group rebuilds when the shadow map moves.
    lights_bg_layout: wgpu::BindGroupLayout,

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
    /// `(shadow_map_version, ambient occlusion generation, cluster buffer
    /// version)` the lights bind groups were built at.
    lights_bgs_version: (u64, u64, u64),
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

    /// Clustered forward lights (group 2, bindings 5–8,
    /// `internal://shaders/inc/clustered_lights.wgsl`), per ring slot: the
    /// frame's light storage, the global index list, the per-cluster ranges
    /// and the small grid uniform. Ranges/grid are recreated with the scene
    /// size (`ensure_cluster_buffers`, `cluster_buffers_version` tells the
    /// bind-group rebuild).
    cluster_lights_bufs: [wgpu::Buffer; FRAME_RING_SLOTS],
    cluster_indices_bufs: [wgpu::Buffer; FRAME_RING_SLOTS],
    cluster_ranges_bufs: [wgpu::Buffer; FRAME_RING_SLOTS],
    cluster_grid_bufs: [wgpu::Buffer; FRAME_RING_SLOTS],
    /// Scene size the current ranges/grid buffers are sized for
    /// (`None` = the 1-tile placeholders from `new`).
    cluster_buffers_size: Option<(u32, u32)>,
    /// Bumped whenever `cluster_ranges_bufs` / `cluster_grid_bufs` move; the
    /// lights bind groups cache it next to the shadow/AO versions.
    cluster_buffers_version: u64,
    /// CPU assignment scratch — cleared and refilled every frame, no
    /// steady-state allocation (`features/clustered_lights.rs`).
    cluster_assign: features::clustered_lights::ClusterAssignment,
    /// Light storage upload scratch (the capped light prefix, `write_buffer`
    /// takes a byte slice of it).
    cluster_light_scratch: Vec<crate::renderer::GpuPointLight>,
    /// Last `truncated` warning time: one per second, not one per frame.
    cluster_last_warn: Option<std::time::Instant>,

    sky: features::sky::Sky,

    debug_globals_buf: wgpu::Buffer,
    debug_globals_bg: wgpu::BindGroup,
    debug_pipeline_layout: wgpu::PipelineLayout,

    // Debug lines: visible (depth ≤) + occluded (depth >, dim fragment).
    debug_pipeline: Option<wgpu::RenderPipeline>,
    debug_pipeline_occluded: Option<wgpu::RenderPipeline>,
    debug_vertex_buf: wgpu::Buffer,

    // Light source markers (`r_show_light_sources`): post-phase billboards
    // over the tonemapped output, one per scene point light.
    show_light_sources: bool,
    light_marker_instances: Vec<crate::debug_draw::LightMarkerGpu>,
    light_marker_vbuf: wgpu::Buffer,
    light_marker_vbuf_capacity: usize,
    light_marker_globals_buf: wgpu::Buffer,
    light_marker_globals_bg: wgpu::BindGroup,
    light_marker_pipeline_layout: wgpu::PipelineLayout,
    light_marker_pipeline: Option<wgpu::RenderPipeline>,
    light_marker_pipeline_format: Option<wgpu::TextureFormat>,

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

    // Native particles: one static quad + one persistent instance arena.
    particle_quad_vbuf: wgpu::Buffer,
    particle_quad_ibuf: wgpu::Buffer,
    particle_arena: features::particle_arena::ParticleArena,
    particle_view_buf: wgpu::Buffer,
    particle_view_bg_layout: wgpu::BindGroupLayout,
    particle_view_bg: wgpu::BindGroup,
    particle_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    /// Particle `tex_uri` → texture slot (`None` = known unresolvable).
    particle_tex_slots: HashMap<Arc<str>, Option<crate::MeshTexture>>,
    /// Per-slot `texture_2d` bind groups for particles; rebuilt when a texture array is.
    particle_texture_bgs: HashMap<crate::MeshTexture, wgpu::BindGroup>,

    sprite_texture: wgpu::Texture,
    atlas: HashMap<usize, SpriteSlot>,
    free_cells: Vec<usize>,

    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    /// `r_vsync` — when true, swapchain uses FIFO (vsync).
    vsync_enabled: bool,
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
    /// `r_render_scale` — fraction of the output size the 3D scene renders
    /// at (clamped on use in [`Renderer::scene_size`]); 1.0 = native.
    render_scale: f32,
    /// Offscreen final-color target for benchmark frames; matches
    /// `surface_config` size + format, recreated lazily.
    benchmark_target: Option<BenchmarkTarget>,
    offscreen: Option<Offscreen>,

    frame_buf: Vec<u8>,
    readback_idx: usize,
    readback_rx: Option<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    readback_mapped: [bool; 2],

    /// Per-target depth ring, keyed by `DepthTargetId`. Cameras sharing a target
    /// id share one depth ring; different ids get separate depth rings (so an
    /// overlay camera with its own near plane never corrupts the world depth).
    depth_pool:
        std::collections::HashMap<deerpunk_engine_common::components::DepthTargetId, DepthRing>,
    /// Geometry-prepass colour targets, keyed by the primary camera's
    /// `DepthTargetId` (only primary cameras allocate: the AO pass and the
    /// debug view are the only readers). Recreated with the depth ring on a
    /// scene-size change.
    gbuffer_pool:
        std::collections::HashMap<deerpunk_engine_common::components::DepthTargetId, GbufferRing>,
    /// `r_gbuffer` — the depth prepass of the primary camera also renders
    /// world normals + albedo (1, engine default) or stays depth-only
    /// (0: today's occluder prepass, the A/B cost baseline).
    gbuffer: bool,
    /// `r_gbuffer_debug` — 0 off, 1 normals, 2 albedo: the tonemap pass
    /// shows the chosen G-buffer target instead of the scene.
    gbuffer_debug: u32,
    /// `r_shadow_debug` — 0 off, else the 1-based sun cascade whose depth
    /// layer the tonemap slot shows (clamped to `MAX_SHADOW_CASCADES`).
    shadow_debug: u32,
    /// The sun shadow pass's per-cascade layer views of this frame for the
    /// debug view (`None` = no shadow pass ran, the tonemap runs unchanged).
    /// Cleared in `encode_compose`, set by `pass_sun_shadow`.
    shadow_debug_views: Option<Vec<wgpu::TextureView>>,
    /// The primary camera's G-buffer views of this frame, for the debug view
    /// in the post phase (`None` = no geometry prepass ran, the tonemap runs
    /// unchanged). Cleared in `encode_compose`, set by the geometry prepass.
    gbuffer_debug_views: Option<(wgpu::TextureView, wgpu::TextureView)>,
    /// The geometry prepass wrote the G-buffer for this camera: the AO pass
    /// may read the current ring slot's normal target. Reset by
    /// `pass_upload_prep` next to `depth_prepass_ran`.
    gbuffer_prepass_ran: bool,
    /// Same-frame occluder depth pyramids + the passes that build them
    /// (primary camera only).
    hiz: crate::renderer::features::hiz::Hiz,

    hdr: hdr::Hdr,
    postfx: crate::postfx::PostFx,
    /// LDR post chain (ping-pong `post_fx/*.wgsl` passes) after tonemap.
    post_chain: crate::postfx::PostFxChain,
    /// Post-chain animation clock (time seconds; frame = floor(time * 30)).
    post_chain_start: std::time::Instant,
    /// Progressive bloom chain + auto-exposure probe host (`features/bloom.rs`).
    bloom: features::bloom::Bloom,
    /// Screen-space ambient occlusion (`features/ao.rs`).
    ao: features::ao::AmbientOcclusion,
    /// G-buffer debug view (`r_gbuffer_debug`, `features/gbuffer.rs`): the
    /// fullscreen pass the tonemap slot swaps in to show a G-buffer target.
    gbuffer_debug_view: features::gbuffer::GbufferDebug,
    /// Sun cascade debug view (`r_shadow_debug`, `features/shadow.rs`): the
    /// fullscreen pass the tonemap slot swaps in to show one cascade's depth
    /// layer.
    shadow_debug_view: features::shadow::ShadowDebugView,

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
    /// Persistent scene storage every mesh draw reads (slots, bounds, geos).
    pub scene: crate::gpu_scene::GpuScene,
    /// What the last `upload_prep` sync uploaded (`r_speeds`).
    scene_upload_stats: SceneUploadStats,
    /// Per-frame draw plan over the persistent geos (see
    /// [`crate::renderer::features::gpu_cull::CommandGroups`]). Rebuilt in
    /// `upload_prep` when the scene epoch moved.
    cull_groups: crate::renderer::features::gpu_cull::CommandGroups,
    /// GPU cull: compute pipeline + command arenas per camera ring slot.
    gpu_cull: crate::renderer::features::gpu_cull::GpuCull,
    /// Transparent stream ordering: the `r_transparent_sort` strategy
    /// dispatcher + per-frame item scratch (`renderer/features/transparent.rs`).
    transparent_sort: crate::renderer::features::transparent::TransparentSort,
    /// Depth-only mesh pipelines of the occlusion prepass, keyed by
    /// `(shader, skinned vertex, cull)`; fragment stages survive only where
    /// they `discard` (see `Renderer::build_depth_mesh_pipeline`).
    depth_mesh_pipelines: HashMap<(ShaderId, bool, Option<wgpu::Face>), wgpu::RenderPipeline>,
    /// Shadow-caster mesh pipelines (`DEERPUNK_SHADOW_CASTER` variants), same
    /// keying; built while `r_shadows` is on, one per (shader, skinned).
    shadow_mesh_pipelines: HashMap<(ShaderId, bool), wgpu::RenderPipeline>,
    /// Geometry-prepass mesh pipelines (`r_gbuffer 1`, primary camera): a
    /// shader's `DEERPUNK_GBUFFER` variant with the two colour targets when
    /// the variant writes them, else the base WGSL with the same targets
    /// write-masked off (depth-only behaviour). Keyed like the depth-only
    /// pipelines.
    gbuffer_mesh_pipelines: HashMap<(ShaderId, bool, Option<wgpu::Face>), wgpu::RenderPipeline>,
    /// Depth-only terrain splat pipeline (no color target ⇒ no format key).
    terrain_splat_depth_pipeline: Option<wgpu::RenderPipeline>,
    /// Same for the geometry prepass: the splat WGSL never writes the G-buffer
    /// outputs, so the two targets ride along write-masked off.
    terrain_splat_gbuffer_pipeline: Option<wgpu::RenderPipeline>,
    /// `depth_prepass` ran for this camera: the view uniform is uploaded and
    /// the depth already holds the opaque stream (the mesh pass loads it).
    /// Reset by `pass_upload_prep`, the first pass of every camera.
    depth_prepass_ran: bool,
    /// `upload_prep` already ran for this frame (multi-camera).
    upload_prepped: bool,
    /// `r_drawtransparent` — alpha-blended mesh stream.
    draw_transparent: bool,
    /// `r_occlusion` — HiZ cull after the depth prepass (off = prepass only).
    occlusion: bool,
    /// Inspector asset inventory (textures / arrays / meshes). Materials rebuilt on query.
    asset_meta: HashMap<u64, AssetEntry>,
    next_mesh_asset_id: u32,

    pub material_allocator: crate::material_allocator::MaterialAllocator,

    // Scene-level lighting (set via set_scene_lighting, was per-material before).
    scene_sun_dir: [f32; 4],
    scene_ambient: [f32; 4],
    /// Voxel distance fog (gamelib `set_scene_fog` → `LightsUniform._pad`).
    scene_fog: [f32; 2],

    /// Last frame CPU encode breakdown (`r_speeds`).
    last_profile: RenderFrameProfile,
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
    /// Swapchain texture of the frame being composed (source for one-shot captures).
    frame_surface_texture: Option<wgpu::Texture>,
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
        let gpu = crate::gpu::Gpu::new(instance, compatible_surface);
        let device = &gpu.device;
        let queue = &gpu.queue;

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
        let mut mesh_view_bufs = Vec::with_capacity(FRAME_RING_SLOTS);
        for i in 0..FRAME_RING_SLOTS {
            let mesh_view_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("mesh view {i}")),
                size: 256,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            mesh_view_bufs.push(mesh_view_buf);
        }
        let mesh_view_bufs: [wgpu::Buffer; FRAME_RING_SLOTS] =
            mesh_view_bufs.try_into().expect("mesh view ring");
        // Group 1 of every mesh pipeline: one texture set bound for the whole pass.
        let texture_array_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: std::num::NonZeroU32::new(MAX_SIZE_CLASSES),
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
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    texture_array_entry(1),
                    texture_array_entry(2),
                    texture_array_entry(3),
                    sampler_entry(4),
                    sampler_entry(5),
                    texture_array_entry(6),
                ],
            });
        let material_allocator = crate::material_allocator::MaterialAllocator::new(device);
        // Scene-level lighting defaults (no sun, no ambient — gamelib sets via set_scene_lighting).
        let scene_sun_dir: [f32; 4] = [0.0, 0.0, 1.0, 0.0];
        let scene_ambient: [f32; 4] = [0.0, 0.0, 0.0, 0.0];
        let scene_fog: [f32; 2] = [0.0, 0.0];
        // Albedo and emissive are sRGB (the sampler decodes them); normal and
        // ORM maps are linear data. Slot 0 of a pool is its default: white
        // albedo, flat normal, white ORM, white emissive (a material without
        // an emissive map keeps glowing with its `_Emission` color alone).
        let albedo =
            TextureArrayPool::new(device, queue, ALBEDO_TEX_FORMAT, "albedo array", [255; 4]);
        let normal = TextureArrayPool::new(
            device,
            queue,
            TEX_FORMAT,
            "normal array",
            [128, 128, 255, 255],
        );
        let orm = TextureArrayPool::new(device, queue, TEX_FORMAT, "orm array", [255; 4]);
        let emissive =
            TextureArrayPool::new(device, queue, ALBEDO_TEX_FORMAT, "emissive array", [255; 4]);
        // `TextureRole` declaration order.
        let textures = [albedo, normal, orm, emissive];
        let texture_unused = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("unused texture class"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: ALBEDO_TEX_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        // One layer: the default view would be `D2`, the binding array takes `D2Array`.
        let texture_unused_view = texture_unused.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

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
                            std::mem::size_of::<GpuPointLight>() as u64,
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
        // Clustered forward light buffers (bindings 5–8): light storage and
        // index list are fixed-capacity; the ranges/grid start as 1-tile
        // placeholders and are recreated for the real scene size on the
        // first light upload (`ensure_cluster_buffers`).
        let cluster_lights_bufs: [wgpu::Buffer; FRAME_RING_SLOTS] = std::array::from_fn(|slot| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("cluster lights {slot}")),
                size: (features::clustered_lights::MAX_CLUSTER_LIGHTS
                    * std::mem::size_of::<GpuPointLight>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let cluster_indices_bufs: [wgpu::Buffer; FRAME_RING_SLOTS] = std::array::from_fn(|slot| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("cluster indices {slot}")),
                size: (features::clustered_lights::MAX_CLUSTER_INDICES * std::mem::size_of::<u32>())
                    as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let cluster_ranges_bufs: [wgpu::Buffer; FRAME_RING_SLOTS] = std::array::from_fn(|slot| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("cluster ranges {slot}")),
                size: (features::clustered_lights::CLUSTER_SLICES as u64)
                    .saturating_mul(std::mem::size_of::<[u32; 2]>() as u64),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let cluster_grid_bufs: [wgpu::Buffer; FRAME_RING_SLOTS] = std::array::from_fn(|slot| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("cluster grid {slot}")),
                size: std::mem::size_of::<ClusterGridUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let mut lights_bufs = Vec::with_capacity(FRAME_RING_SLOTS);
        let mut lights_bgs = Vec::with_capacity(FRAME_RING_SLOTS);
        for (i, uniform_buf) in shadow_uniform_bufs
            .iter()
            .enumerate()
            .take(FRAME_RING_SLOTS)
        {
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
                        resource: cluster_lights_bufs[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: cluster_indices_bufs[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: cluster_ranges_bufs[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: cluster_grid_bufs[i].as_entire_binding(),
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
                        resource: cluster_lights_bufs[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: cluster_indices_bufs[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: cluster_ranges_bufs[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: cluster_grid_bufs[i].as_entire_binding(),
                    },
                ],
            })
        });
        let lights_bufs: [wgpu::Buffer; FRAME_RING_SLOTS] =
            lights_bufs.try_into().expect("lights ring");
        let lights_bgs: [wgpu::BindGroup; FRAME_RING_SLOTS] =
            lights_bgs.try_into().expect("lights bg ring");

        let mesh_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh pipeline layout"),
            bind_group_layouts: &[
                Some(&mesh_globals_bg_layout),
                Some(&texture_set_bg_layout),
                Some(&lights_bg_layout),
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

        let debug_globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("debug view globals"),
            size: size_of::<DebugViewUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let debug_globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("debug view globals bg"),
            layout: sky.globals_layout(),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &debug_globals_buf,
                    offset: 0,
                    size: None,
                }),
            }],
        });
        let debug_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("debug pipeline layout"),
                bind_group_layouts: &[Some(sky.globals_layout())],
                immediate_size: 0,
            });

        let hdr = hdr::Hdr::new(device);

        let debug_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("debug vertices"),
            size: 4 * 1024 * 1024, // 4MB — enough for circles on many wheels
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let light_marker_globals_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("light marker globals layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let light_marker_globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light marker globals"),
            size: std::mem::size_of::<features::light_markers::LightMarkerGlobals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let light_marker_globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("light marker globals bg"),
            layout: &light_marker_globals_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &light_marker_globals_buf,
                    offset: 0,
                    size: None,
                }),
            }],
        });
        let light_marker_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("light marker pipeline layout"),
                bind_group_layouts: &[Some(&light_marker_globals_layout)],
                immediate_size: 0,
            });
        let light_marker_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light marker instances"),
            size: (features::light_markers::LIGHT_MARKER_INSTANCES_INIT
                * std::mem::size_of::<crate::debug_draw::LightMarkerGpu>())
                as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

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
                width: SPRITE_ATLAS_SIZE,
                height: SPRITE_ATLAS_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TEX_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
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

        // Native particles: static quad + instance buffer + view uniform.
        let particle_quad_vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particle quad verts"),
            contents: bytemuck::cast_slice(&features::particles::QUAD_VERTS),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let particle_quad_ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particle quad indices"),
            contents: bytemuck::cast_slice(&features::particles::QUAD_INDICES),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        });
        let particle_arena = features::particle_arena::ParticleArena::new(
            device,
            features::particles::PARTICLE_INSTANCES_INIT,
        );
        let particle_view_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particle view"),
            size: std::mem::size_of::<MeshViewUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let particle_view_bg_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("particle view bg layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let particle_view_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle view bg"),
            layout: &particle_view_bg_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: particle_view_buf.as_entire_binding(),
            }],
        });

        let mesh_pool = crate::mesh_allocator::MeshBufferPool::new();
        let mut mesh_allocators: Vec<Box<dyn crate::mesh_allocator::MeshAllocator>> = Vec::new();
        // Allocator id 0 = default built-in slab allocator.
        mesh_allocators.push(Box::new(crate::mesh_allocator::SlabMeshAllocator::new()));
        let ui_pass = crate::ui_pass::UiPass::new(device, shaders.ui.clone());
        let postfx = crate::postfx::PostFx::new(device, queue, hdr.tonemap_bg_layout.clone());
        let mut post_chain = crate::postfx::PostFxChain::new(device, hdr.tonemap_bg_layout.clone());
        post_chain.set_sources(shaders.post_fx.clone());
        let gpu_cull = crate::renderer::features::gpu_cull::GpuCull::new(device, queue);
        let hiz = crate::renderer::features::hiz::Hiz::new(device);
        let transparent_sort = crate::renderer::features::transparent::TransparentSort::new(device);
        let bloom = features::bloom::Bloom::new(device);
        let ao = features::ao::AmbientOcclusion::new(device, queue);
        let gbuffer_debug_view = features::gbuffer::GbufferDebug::new(device);
        let shadow_debug_view = features::shadow::ShadowDebugView::new(device);
        Self {
            gpu,
            frame_meshes: std::ptr::null(),
            ui_pass,
            pending_ui: None,
            ui_upload: false,
            pending_surfaces: HashMap::new(),
            surface_upload: HashMap::new(),
            surface_textures: HashMap::new(),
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
            texture_set_bg: None,
            texture_set_key: None,
            textures,
            texture_unused_view,
            shader_mesh_pipelines: HashMap::new(),
            repeat_sampler,
            linear_sampler,
            fullbright: false,
            wireframe: false,
            lights_bufs,
            lights_bgs,
            lights_caster_bgs,
            cluster_lights_bufs,
            cluster_indices_bufs,
            cluster_ranges_bufs,
            cluster_grid_bufs,
            cluster_buffers_size: None,
            cluster_buffers_version: 0,
            cluster_assign: features::clustered_lights::ClusterAssignment::default(),
            cluster_light_scratch: Vec::new(),
            cluster_last_warn: None,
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
            lights_bgs_version: (u64::MAX, u64::MAX, u64::MAX),
            shadow_sampler,
            shadow_dummy_view,
            shadow_view_bufs,
            shadow_globals_bgs: std::array::from_fn(|_| None),
            skinned_shadow_globals_bgs: HashMap::new(),
            shadow_uniform_bufs,

            sky,

            debug_globals_buf,
            debug_globals_bg,
            debug_pipeline_layout,

            debug_pipeline: None,
            debug_pipeline_occluded: None,
            debug_vertex_buf: debug_vb,

            show_light_sources: false,
            light_marker_instances: Vec::new(),
            light_marker_vbuf,
            light_marker_vbuf_capacity: features::light_markers::LIGHT_MARKER_INSTANCES_INIT,
            light_marker_globals_buf,
            light_marker_globals_bg,
            light_marker_pipeline_layout,
            light_marker_pipeline: None,
            light_marker_pipeline_format: None,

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

            particle_quad_vbuf,
            particle_quad_ibuf,
            particle_arena,
            particle_view_buf,
            particle_view_bg_layout,
            particle_view_bg,
            particle_pipelines: HashMap::new(),
            particle_tex_slots: HashMap::new(),
            particle_texture_bgs: HashMap::new(),
            sprite_texture,
            atlas: HashMap::new(),
            free_cells: (0..SPRITE_CELLS).collect(),
            surface: None,
            surface_config: None,
            vsync_enabled: true,
            benchmark: false,
            manual_stepping: false,
            benchmark_last_present: None,
            render_scale: 1.0,
            benchmark_target: None,
            offscreen: None,
            frame_buf: Vec::new(),
            readback_idx: 0,
            readback_rx: None,
            readback_mapped: [false; 2],
            depth_pool: std::collections::HashMap::new(),
            hdr,
            postfx,
            post_chain,
            post_chain_start: std::time::Instant::now(),
            bloom,
            ao,
            gbuffer_debug_view,
            shadow_debug_view,
            ao_dummy_view,

            shaders,

            host_ui: None,
            host_ui_format: None,
            host_ui_font_px: None,
            pending_ui_input: crate::host_ui::UiFrameInput::default(),

            mesh_pool,
            mesh_allocators,
            mesh_gpu: crate::mesh_gpu_pool::MeshGpuPool::default(),
            scene: crate::gpu_scene::GpuScene::new(),
            scene_upload_stats: SceneUploadStats::default(),
            cull_groups: crate::renderer::features::gpu_cull::CommandGroups::default(),
            gpu_cull,
            transparent_sort,
            depth_mesh_pipelines: HashMap::new(),
            shadow_mesh_pipelines: HashMap::new(),
            gbuffer_mesh_pipelines: HashMap::new(),
            terrain_splat_depth_pipeline: None,
            terrain_splat_gbuffer_pipeline: None,
            depth_prepass_ran: false,
            gbuffer_pool: std::collections::HashMap::new(),
            gbuffer: true,
            gbuffer_debug: 0,
            shadow_debug: 0,
            shadow_debug_views: None,
            gbuffer_debug_views: None,
            gbuffer_prepass_ran: false,
            hiz,
            upload_prepped: false,
            draw_transparent: true,
            occlusion: true,
            asset_meta: HashMap::new(),
            next_mesh_asset_id: 1,

            material_allocator,
            scene_sun_dir,
            scene_ambient,
            scene_fog,
            last_profile: RenderFrameProfile::default(),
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
            visible_ids_scratch: Vec::new(),
            upload_list_scratch: Vec::new(),
            light_order_scratch: Vec::new(),
            defer_surface_submit: false,
            pending_surface_present: None,
            frame_surface_texture: None,
            capture: capture::CaptureState::new(),
        }
    }

    pub fn set_defer_surface_submit(&mut self, defer: bool) {
        self.defer_surface_submit = defer;
    }

    /// `r_render_scale` — fraction of the output size the 3D scene renders
    /// at. Takes effect on the next frame: the target ensure recreates the
    /// scene-sized targets when the derived size moved.
    pub fn set_render_scale(&mut self, scale: f32) {
        self.render_scale = scale;
    }

    /// Scene render-target size: the output frame size scaled by
    /// `r_render_scale`, clamped to 0.25..=1.0 on use (non-finite values
    /// count as 1.0), at least 1×1. HDR, depth, HiZ and the GPU-cull
    /// viewport are this size; the tonemap up-samples to the output size
    /// and UI/HUD stay native.
    pub fn scene_size(&self) -> (u32, u32) {
        let scale = match self.render_scale {
            s if s.is_finite() => s.clamp(0.25, 1.0),
            _ => 1.0,
        };
        let (w, h) = frame_size();
        let sw = (w as f32 * scale).round().max(1.0) as u32;
        let sh = (h as f32 * scale).round().max(1.0) as u32;
        (sw, sh)
    }

    /// (Re)create the scene-sized HDR and output-sized LDR targets after an
    /// `r_render_scale` or surface-size change. Cheap no-op while both sizes
    /// match; call before cloning `self.hdr.view` for a frame so passes never
    /// see a target from the previous size.
    pub(crate) fn ensure_scene_targets(&mut self) {
        let (sw, sh) = self.scene_size();
        let (ow, oh) = frame_size();
        self.ensure_hdr_texture(sw, sh, ow, oh);
    }

    /// Size the clustered-lights range buffers for `size` scene pixels
    /// (`tiles_x * tiles_y * slices` `(offset, count)` pairs per ring slot).
    /// No-op while they match; a reallocation bumps
    /// [`Renderer::cluster_buffers_version`], which rebuilds the lights bind
    /// groups before the next mesh pass binds them. The fixed-capacity
    /// light/index/grid buffers never move.
    fn ensure_cluster_buffers(&mut self, size: (u32, u32)) {
        if self.cluster_buffers_size == Some(size) {
            return;
        }
        let (tiles_x, tiles_y) =
            features::clustered_lights::ClusterGrid::tile_counts([size.0, size.1]);
        let ranges_size = ((tiles_x * tiles_y * features::clustered_lights::CLUSTER_SLICES) as u64)
            .saturating_mul(std::mem::size_of::<[u32; 2]>() as u64);
        for slot in 0..FRAME_RING_SLOTS {
            // Plain reassignment, no `destroy()`: bind groups built earlier
            // in the frame (the sun-shadow pass binds group 2 before the
            // first light upload) still reference the old buffers, and a
            // destroyed buffer fails their submit. Dropping defers the free
            // until the last bind group is gone.
            self.cluster_ranges_bufs[slot] =
                self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("cluster ranges {slot}")),
                    size: ranges_size.max(std::mem::size_of::<[u32; 2]>() as u64),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
        }
        self.cluster_buffers_size = Some(size);
        self.cluster_buffers_version += 1;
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

    /// Ensure (and return a clone of) the depth view of the current ring slot
    /// for a given target id, sized to the frame. First use of a target id
    /// allocates both ring slots; subsequent cameras with the same id share
    /// the slot. Different ids get separate rings (so an overlay camera with
    /// its own near plane never corrupts the world depth). Returns a cloned
    /// `TextureView` (Arc-cheap) so callers avoid `&self` borrow conflicts.
    pub(crate) fn ensure_depth(
        &mut self,
        target: deerpunk_engine_common::components::DepthTargetId,
        w: u32,
        h: u32,
    ) -> wgpu::TextureView {
        let ring = self.frame_ring();
        let needs = match self.depth_pool.get(&target) {
            Some(d) => d
                .slots
                .iter()
                .any(|s| s.texture.width() != w || s.texture.height() != h),
            None => true,
        };
        if needs {
            let ring = DepthRing::new(&self.gpu.device, w, h);
            self.depth_pool.insert(target, ring);
        }
        self.depth_pool.get(&target).unwrap().slots[ring]
            .view
            .clone()
    }

    /// Ensure (and return clones of) the geometry-prepass colour targets of
    /// the current ring slot for a target id, sized like
    /// [`Self::ensure_depth`] — the two rings recreate on the same scene-size
    /// change. Only primary cameras call this (`r_gbuffer 1`): secondary
    /// cameras run a depth-only prepass, and the G-buffer's only readers
    /// (the AO pass, the debug view) are primary-only too.
    pub(crate) fn ensure_gbuffer(
        &mut self,
        target: deerpunk_engine_common::components::DepthTargetId,
        w: u32,
        h: u32,
    ) -> (wgpu::TextureView, wgpu::TextureView) {
        let ring = self.frame_ring();
        let needs = match self.gbuffer_pool.get(&target) {
            Some(g) => g
                .slots
                .iter()
                .any(|s| s.normal_texture.width() != w || s.normal_texture.height() != h),
            None => true,
        };
        if needs {
            let ring = GbufferRing::new(&self.gpu.device, w, h);
            self.gbuffer_pool.insert(target, ring);
        }
        let slot = &self.gbuffer_pool.get(&target).unwrap().slots[ring];
        (slot.normal_view.clone(), slot.albedo_view.clone())
    }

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
        let mut textures: u64 = self
            .textures
            .iter()
            .map(|pool| pool.allocated_bytes())
            .sum();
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
        targets += texture_bytes(&self.hdr.lum_tex_256);
        targets += self.bloom.chain_texture_bytes();
        for d in self.depth_pool.values() {
            for slot in &d.slots {
                targets += texture_bytes(&slot.texture);
            }
        }
        for g in self.gbuffer_pool.values() {
            for slot in &g.slots {
                targets += texture_bytes(&slot.normal_texture);
                targets += texture_bytes(&slot.albedo_texture);
            }
        }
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

    /// VSync on (`Fifo`) vs uncapped (`Immediate` when supported).
    pub fn set_vsync(&mut self, on: bool) {
        if self.vsync_enabled == on {
            return;
        }
        self.vsync_enabled = on;
        self.reconfigure_surface_present_mode();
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
        // The first benchmark frame presents immediately; leaving the mode
        // drops the offscreen target.
        self.benchmark_last_present = None;
        if !on {
            self.benchmark_target = None;
        }
    }

    pub fn benchmark_enabled(&self) -> bool {
        self.benchmark
    }

    /// See the `manual_stepping` field.
    pub fn set_manual_stepping(&mut self, on: bool) {
        self.manual_stepping = on;
        if !on {
            self.benchmark_target = None;
        }
    }

    /// `true` when the swapchain must be acquired + presented this frame:
    /// always outside benchmark mode, else only when 250 ms passed.
    fn benchmark_present_due(&self) -> bool {
        match self.benchmark_last_present {
            None => true,
            Some(last) => last.elapsed() >= BENCHMARK_PRESENT_INTERVAL,
        }
    }

    /// Final-color target for benchmark frames: same size + format as
    /// `surface_config`, recreated lazily when either moved.
    fn ensure_benchmark_target(
        &mut self,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> wgpu::TextureView {
        let needs = match &self.benchmark_target {
            Some(t) => t.width != width || t.height != height || t.format != format,
            None => true,
        };
        if needs {
            let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("benchmark target"),
                size: wgpu::Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.benchmark_target = Some(BenchmarkTarget {
                texture,
                view,
                width,
                height,
                format,
            });
        }
        self.benchmark_target
            .as_ref()
            .expect("benchmark target ensured above")
            .view
            .clone()
    }

    fn reconfigure_surface_present_mode(&mut self) {
        self.frame_surface_texture = None; // configure() with a live stash is fatal
        let Some(surface) = &self.surface else {
            return;
        };
        let caps = surface.get_capabilities(&self.gpu.adapter);
        let mode = select_present_mode(&caps, self.vsync_enabled);
        log::info!(
            "[renderer] r_vsync {} -> present mode {:?} (supported {:?})",
            u8::from(self.vsync_enabled),
            mode,
            caps.present_modes
        );
        if let Some(config) = &mut self.surface_config {
            if config.present_mode == mode {
                return;
            }
            config.present_mode = mode;
            surface.configure(&self.gpu.device, config);
        }
    }

    /// Подключает поверхность окна.
    pub fn set_surface(&mut self, surface: wgpu::Surface<'static>, width: u32, height: u32) {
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
            desired_maximum_frame_latency: 2,
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        surface.configure(&self.gpu.device, &config);
        log::info!(
            "[renderer] surface {width}x{height} {:?}, present mode {:?}",
            format,
            config.present_mode
        );
        self.surface_config = Some(config);
        self.surface = Some(surface);
        // Size/format may have moved; recreate the benchmark target on demand.
        self.benchmark_target = None;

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

    /// Пересобрать swapchain и все ресурсы кадра после resize окна.
    pub fn resize_framebuffer(&mut self, width: u32, height: u32) {
        // wgpu forbids configure()/get_current_texture() while a surface
        // texture is alive; drop a stale capture stash first.
        self.frame_surface_texture = None;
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
        self.depth_pool.clear();
        self.postfx.invalidate_size();
        self.post_chain.invalidate_size();
        self.offscreen = None;
        self.benchmark_target = None;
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
        self.debug_pipeline = None;
        self.debug_pipeline_occluded = None;
        self.hdr.tonemap_pipeline = None;
        self.hdr.tonemap_pipeline_format = None;
        self.hdr.lum_pipeline = None;
        self.bloom.invalidate();
        self.post_chain.set_sources(self.shaders.post_fx.clone());
    }

    pub fn set_godrays(&mut self, enabled: bool, strength: f32, decay: f32, density: f32) {
        self.postfx.godray_strength = if enabled { strength.max(0.0) } else { 0.0 };
        self.postfx.godray_decay = decay.clamp(0.5, 0.99);
        self.postfx.godray_density = density.clamp(0.2, 2.0);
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
        // 1. Read back previous frame's luminance (if ready)
        self.process_lum_readback();
        self.process_capture_readback();
        self.gpu_cull.poll_stats();

        let Some(surface) = &self.surface else {
            return Ok(());
        };

        let acquire_start = std::time::Instant::now();
        crate::gamelib_profile::zone_begin("render.acquire");
        // Drop any stale capture stash: acquiring while a surface texture is
        // still alive is a validation error (wgpu treats it as fatal).
        self.frame_surface_texture = None;
        let acquired = surface.get_current_texture();
        crate::gamelib_profile::zone_end();
        let current = match acquired {
            wgpu::CurrentSurfaceTexture::Success(st) => st,
            wgpu::CurrentSurfaceTexture::Suboptimal(st) => st,
            wgpu::CurrentSurfaceTexture::Timeout => return Err(FrameError::SurfaceTimeout),
            wgpu::CurrentSurfaceTexture::Occluded => return Err(FrameError::SurfaceOccluded),
            wgpu::CurrentSurfaceTexture::Outdated => return Err(FrameError::SurfaceOutdated),
            wgpu::CurrentSurfaceTexture::Lost => return Err(FrameError::SurfaceLost),
            wgpu::CurrentSurfaceTexture::Validation => return Err(FrameError::SurfaceValidation),
        };
        self.last_profile.surface_acquire_ms = acquire_start.elapsed().as_secs_f32() * 1000.0;
        let surface_view = current
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        if self.capture.wants_capture() {
            self.frame_surface_texture = Some(current.texture.clone());
        }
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

        let encoder = self.encode_compose(
            std::slice::from_ref(snapshot),
            snapshot,
            &hdr_view,
            format,
            Some(&surface_view),
            shaders,
        );

        self.finish_surface_encoder(encoder, Some(current), &surface_view, None, None);
        Ok(())
    }

    /// Multi-camera frame: cameras by `order` → HUD/tonemap (Bevy-style stack).
    pub fn render_to_surface_compose(
        &mut self,
        cameras: &[RenderSnapshot],
        post: &RenderSnapshot,
        shaders: &ShaderRegistry,
    ) -> Result<(), FrameError> {
        self.process_lum_readback();
        self.process_capture_readback();
        self.gpu_cull.poll_stats();

        let Some(surface) = &self.surface else {
            return Ok(());
        };

        let acquire_start = std::time::Instant::now();
        crate::gamelib_profile::zone_begin("render.acquire");
        // Drop any stale capture stash: acquiring while a surface texture is
        // still alive is a validation error (wgpu treats it as fatal).
        self.frame_surface_texture = None;
        let acquired = surface.get_current_texture();
        crate::gamelib_profile::zone_end();
        let current = match acquired {
            wgpu::CurrentSurfaceTexture::Success(st) => st,
            wgpu::CurrentSurfaceTexture::Suboptimal(st) => st,
            wgpu::CurrentSurfaceTexture::Timeout => return Err(FrameError::SurfaceTimeout),
            wgpu::CurrentSurfaceTexture::Occluded => return Err(FrameError::SurfaceOccluded),
            wgpu::CurrentSurfaceTexture::Outdated => return Err(FrameError::SurfaceOutdated),
            wgpu::CurrentSurfaceTexture::Lost => return Err(FrameError::SurfaceLost),
            wgpu::CurrentSurfaceTexture::Validation => return Err(FrameError::SurfaceValidation),
        };
        self.last_profile.surface_acquire_ms = acquire_start.elapsed().as_secs_f32() * 1000.0;
        let surface_view = current
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        if self.capture.wants_capture() {
            self.frame_surface_texture = Some(current.texture.clone());
        }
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
        // Match `render_to_surface_compose_with_game_frame` / `render_to_surface_with_hdr`:
        // `finish_surface_encoder` ends the host Nuklear frame, so begin must run
        // here or the next frame has no open context.
        self.host_ui_begin_frame(sw, sh);

        let encoder = self.encode_compose(
            cameras,
            post,
            &hdr_view,
            format,
            Some(&surface_view),
            shaders,
        );

        self.finish_surface_encoder(encoder, Some(current), &surface_view, None, None);
        Ok(())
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
        crate::gamelib_profile::zone_end();

        let Some(surface) = &self.surface else {
            return Ok(());
        };

        // `r_benchmark`: acquire + present only when a present is due. macOS
        // paces `nextDrawable` at the display refresh even with `r_vsync 0`,
        // so presenting every frame caps the loop at the monitor rate. Frames
        // without a due present render into the swapchain-format offscreen
        // target instead and never touch the drawable.
        let present_due =
            !self.manual_stepping && (!self.benchmark || self.benchmark_present_due());
        let (current, surface_view, capture_stash) = if present_due {
            if self.benchmark {
                self.benchmark_last_present = Some(std::time::Instant::now());
            }
            let acquire_start = std::time::Instant::now();
            crate::gamelib_profile::zone_begin("render.acquire");
            // Drop any stale capture stash: acquiring while a surface texture is
            // still alive is a validation error (wgpu treats it as fatal).
            self.frame_surface_texture = None;
            let acquired = surface.get_current_texture();
            crate::gamelib_profile::zone_end();
            let current = match acquired {
                wgpu::CurrentSurfaceTexture::Success(st) => st,
                wgpu::CurrentSurfaceTexture::Suboptimal(st) => st,
                wgpu::CurrentSurfaceTexture::Timeout => return Err(FrameError::SurfaceTimeout),
                wgpu::CurrentSurfaceTexture::Occluded => return Err(FrameError::SurfaceOccluded),
                wgpu::CurrentSurfaceTexture::Outdated => return Err(FrameError::SurfaceOutdated),
                wgpu::CurrentSurfaceTexture::Lost => return Err(FrameError::SurfaceLost),
                wgpu::CurrentSurfaceTexture::Validation => {
                    return Err(FrameError::SurfaceValidation);
                }
            };
            self.last_profile.surface_acquire_ms = acquire_start.elapsed().as_secs_f32() * 1000.0;
            let view = current
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            let stash = self
                .capture
                .wants_capture()
                .then(|| current.texture.clone());
            (Some(current), view, stash)
        } else {
            let (w, h, format) = match self.surface_config.as_ref() {
                Some(config) => (config.width, config.height, config.format),
                None => (800, 600, TEX_FORMAT),
            };
            let view = self.ensure_benchmark_target(w, h, format);
            let stash = self.capture.wants_capture().then(|| {
                self.benchmark_target
                    .as_ref()
                    .expect("benchmark target ensured above")
                    .texture
                    .clone()
            });
            (None, view, stash)
        };
        if let Some(stash) = capture_stash {
            self.frame_surface_texture = Some(stash);
        }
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

        let game_ui_start = std::time::Instant::now();
        crate::gamelib_profile::zone_begin("render.game_ui");
        if let Some(f) = game_frame_fn {
            f(game_frame_ctx);
        }
        crate::gamelib_profile::zone_end();
        let game_frame_ui_ms = game_ui_start.elapsed().as_secs_f32() * 1000.0;

        crate::gamelib_profile::zone_begin("render.encode");
        let encoder = self.encode_compose(
            cameras,
            post,
            &hdr_view,
            format,
            Some(&surface_view),
            shaders,
        );
        crate::gamelib_profile::zone_end();
        self.finish_surface_encoder(
            encoder,
            current,
            &surface_view,
            Some(game_frame_ui_ms),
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

        // `write_buffer` goes through wgpu's staging belt and is ordered before this
        // submit. The uniform ring keeps the previous frame's slot alive. Do not
        // `poll(wait_indefinitely)` here — that stalls the GPU for a full frame.
        self.upload_prepped = false;
        // The debug views are set by this frame's primary geometry prepass /
        // sun shadow pass; a frame without them must not sample the previous
        // frame's targets.
        self.gbuffer_debug_views = None;
        self.shadow_debug_views = None;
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

        for (cam_i, cam) in cameras.iter().enumerate() {
            let phase = Phase::Camera {
                pass_mask: cam.pass_mask,
            };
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
            };
            crate::frame::executor::run_frame_graph(
                self,
                &mut frame_ctx,
                &mut encoder,
                &pipeline,
                hud_vp,
                phase,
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
            };
            crate::frame::executor::run_frame_graph(
                self,
                &mut frame_ctx,
                &mut encoder,
                &pipeline,
                hud_vp,
                Phase::Post,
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
            vertex_binds: draw_acc.vertex_binds,
            index_binds: draw_acc.index_binds,
            indirect_draws: draw_acc.indirect_draws,
            frame_total_tris: (draw_acc.index_count / 3).min(u32::MAX as u64) as u32,
            visible_world_lights: post.visible_world_lights,
            visible_dyn_lights: primary.point_lights.len() as u32,
            visible_sun_lights: if self.scene_sun_dir[3] > 0.001 { 1 } else { 0 },
            visible_instances,
            visible_occluders: post.visible_occluders,
        };
        self.last_profile = prof;

        encoder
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
        surface_view: &wgpu::TextureView,
        game_frame_ui_ms: Option<f32>,
        gamelib_ui_render: Option<deerpunk_engine_ffi::GamelibUiRenderFn>,
    ) {
        crate::gamelib_profile::zone_begin("render.poll");
        let _ = self.gpu.device.poll(wgpu::PollType::Poll);
        crate::gamelib_profile::zone_end();
        let tail_start = std::time::Instant::now();

        crate::gamelib_profile::zone_begin("render.host_ui");
        if let Some(f) = gamelib_ui_render {
            let (sw, sh) = self
                .surface_config
                .as_ref()
                .map(|c| (c.width as f32, c.height as f32))
                .unwrap_or((800.0, 600.0));
            let args = deerpunk_engine_ffi::GamelibUiRenderArgs {
                version: deerpunk_engine_ffi::GAMELIB_UI_API_VERSION,
                encoder: (&mut encoder as *mut wgpu::CommandEncoder).cast::<std::ffi::c_void>(),
                color_view: surface_view as *const wgpu::TextureView as *mut std::ffi::c_void,
                width: sw,
                height: sh,
            };
            unsafe {
                let _ = f(&args);
            }
        }

        self.host_ui_end_frame(&mut encoder, surface_view);
        crate::gamelib_profile::zone_end();
        let after_host_ui_ms = tail_start.elapsed().as_secs_f32() * 1000.0;

        let lum_copied = self.append_lum_copy_to_encoder(&mut encoder);
        self.encode_capture_copy_after_ui(&mut encoder);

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
        };

        if self.defer_surface_submit {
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

    /// Нарисовать снапшот в offscreen-текстуру и вернуть raw RGBA кадр.
    pub fn render_offscreen(
        &mut self,
        snapshot: &RenderSnapshot,
        shaders: &ShaderRegistry,
    ) -> &[u8] {
        let w = frame_width();
        let h = frame_height();
        let size = (w * h * 4) as usize;
        let buf_idx = self.readback_idx;

        // Step 1: Pump GPU callbacks so map_async completions fire
        let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());

        // Step 2: Try to collect previous frame's readback (non-blocking)
        if let Some(rx) = &self.readback_rx {
            match rx.try_recv() {
                Ok(Ok(())) => {
                    if let Some(off) = &self.offscreen {
                        let prev_idx = 1 - buf_idx;
                        let slice = off.readback[prev_idx].slice(..);
                        let data = slice.get_mapped_range().expect("mapped range");
                        self.frame_buf.clear();
                        self.frame_buf.extend_from_slice(&data[..size]);
                        drop(data);
                        off.readback[prev_idx].unmap();
                    }
                    self.readback_mapped[1 - buf_idx] = false;
                    self.readback_rx = None;
                }
                Ok(Err(e)) => {
                    eprintln!("[gpu] readback map error: {e:?}");
                    if let Some(off) = &self.offscreen {
                        off.readback[buf_idx].unmap();
                    }
                    self.readback_mapped[buf_idx] = false;
                    self.readback_rx = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    // Still pending — return previous frame_buf
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    eprintln!("[gpu] readback channel disconnected");
                    self.readback_rx = None;
                }
            }
        }

        // Step 2: Ensure current buffer is unmapped before reuse
        if self.readback_mapped[buf_idx] {
            if let Some(off) = &self.offscreen {
                off.readback[buf_idx].unmap();
            }
            self.readback_mapped[buf_idx] = false;
        }

        // Step 3: Ensure offscreen resources exist, then submit new frame
        self.ensure_offscreen(w, h);

        // Take what we need from offscreen to avoid borrow conflicts
        let (view_clone, texture_clone, readback_clone) = {
            let off = self.offscreen.as_ref().unwrap();
            (
                off.view.clone(),
                off.texture.clone(),
                off.readback[buf_idx].clone(),
            )
        };

        let mut encoder = self.encode_frame(snapshot, &view_clone, TEX_FORMAT, None, shaders);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture_clone,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_clone,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * w),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.gpu.queue.submit([encoder.finish()]);

        // Step 5: Start async map (callback fires next time poll() is called)
        let slice = readback_clone.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.readback_rx = Some(rx);
        self.readback_mapped[buf_idx] = true;

        // Step 5: Swap to other buffer for next frame
        self.readback_idx = 1 - buf_idx;

        &self.frame_buf
    }

    fn ensure_offscreen(&mut self, w: u32, h: u32) -> &mut Offscreen {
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
            let readback = [
                self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("offscreen readback 0"),
                    size: (w * h * 4) as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("offscreen readback 1"),
                    size: (w * h * 4) as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
            ];
            self.readback_idx = 0;
            self.readback_rx = None;
            self.readback_mapped = [false; 2];
            self.offscreen = Some(Offscreen {
                texture,
                view,
                readback,
                width: w,
                height: h,
            });
        }
        self.offscreen.as_mut().expect("offscreen")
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

    /// Render the scene directly into a shared GPU texture (zero-copy viewport).
    /// The texture was created with D3D12_SHARED so the editor can import it without CPU readback.
    #[cfg(target_os = "windows")]
    pub fn render_into_shared(
        &mut self,
        snapshot: &RenderSnapshot,
        shared: &SharedTexture,
        shaders: &ShaderRegistry,
    ) {
        self.ensure_depth(snapshot.depth.target, shared.width, shared.height);
        let mut encoder = self.encode_frame(snapshot, &shared.view, TEX_FORMAT, None, shaders);
        self.gpu.queue.submit([encoder.finish()]);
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

    fn encode_frame(
        &mut self,
        snapshot: &RenderSnapshot,
        view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        surface_view: Option<&wgpu::TextureView>,
        shaders: &ShaderRegistry,
    ) -> wgpu::CommandEncoder {
        self.upload_prepped = false;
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

        let mut frame_ctx = FrameCtx {
            snapshot,
            hdr_view: view,
            hdr_format: self.hdr.format,
            surface_format: format,
            surface_view,
            shaders,
            prof: &mut prof,
            draw_acc: &mut draw_acc,
            lap: &mut lap,
            primary: true,
            camera: 0,
        };

        crate::frame::executor::run_frame_graph(
            self,
            &mut frame_ctx,
            &mut encoder,
            &pipeline,
            hud_vp,
            crate::frame::scope::Phase::Camera {
                pass_mask: snapshot.pass_mask,
            },
        );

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
            vertex_binds: draw_acc.vertex_binds,
            index_binds: draw_acc.index_binds,
            indirect_draws: draw_acc.indirect_draws,
            frame_total_tris: (draw_acc.index_count / 3).min(u32::MAX as u64) as u32,
            visible_world_lights: snapshot.visible_world_lights,
            visible_dyn_lights: snapshot.point_lights.len() as u32,
            visible_sun_lights: if self.scene_sun_dir[3] > 0.001 { 1 } else { 0 },
            visible_instances,
            visible_occluders: snapshot.visible_occluders,
        };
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
                let consumed = !self.surface_upload.get(&id).copied().unwrap_or(true);
                match self.pending_surfaces.get_mut(&id) {
                    // `surface_upload[id] == false` means the surface pass
                    // consumed the previous frame: its entries are already in
                    // the per-surface GPU caches, so `absorb_delta` retires
                    // them and the next upload replays only this frame's
                    // actual delta.
                    Some(prev) => prev.absorb_delta(next, consumed),
                    None => {
                        self.pending_surfaces.insert(id, next);
                    }
                }
                self.surface_upload.insert(id, true);
            }
            None => self.destroy_surface(id),
        }
    }

    /// Frees the surface's pending frame, RT, and GPU caches.
    pub fn destroy_surface(&mut self, id: u32) {
        self.pending_surfaces.remove(&id);
        self.surface_upload.remove(&id);
        self.surface_textures.remove(&id);
        self.ui_pass.release_surface(id);
    }

    /// Rendered surface texture by handle (surface id). `None` until the
    /// surface's first frame has been rendered into its RT.
    pub fn surface_texture(&self, id: u32) -> Option<&SurfaceTexture> {
        self.surface_textures.get(&id)
    }

    /// Replaces the screen-sprite list drawn topmost after the UI composite.
    /// Coordinates are framebuffer pixels, origin top-left; `texture` is a
    /// handle from [`Renderer::surface_texture`].
    pub fn set_screen_sprites(&mut self, sprites: Vec<crate::ui_pass::ScreenSprite>) {
        self.ui_pass.set_screen_sprites(sprites);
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

    pub fn render_clear(&self, view: &wgpu::TextureView, _format: wgpu::TextureFormat) {
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("clear_encoder"),
            });
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("clear_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.1,
                            g: 0.2,
                            b: 0.3,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        self.gpu.queue.submit([encoder.finish()]);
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
mod gbuffer_ring_tests {
    use super::*;

    /// A headless adapter for GPU tests; `None` on machines without one.
    fn headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            ..Default::default()
        }))
        .ok()?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
    }

    /// The geometry prepass's colour targets: the G-buffer format, the
    /// requested size, and the usages both readers (AO pass, debug view) and
    /// the render pass need. One slot per frame-ring slot. Skipped without a
    /// GPU adapter.
    #[test]
    fn gbuffer_ring_targets_match_scene_size() {
        let Some((device, _queue)) = headless_device() else {
            eprintln!("gbuffer_ring_targets_match_scene_size: no GPU adapter, skipped");
            return;
        };
        let ring = GbufferRing::new(&device, 320, 200);
        assert_eq!(ring.slots.len(), FRAME_RING_SLOTS);
        for slot in &ring.slots {
            for (tex, name) in [
                (&slot.normal_texture, "normal"),
                (&slot.albedo_texture, "albedo"),
            ] {
                assert_eq!(tex.format(), GBUFFER_FORMAT, "{name}");
                assert_eq!(tex.width(), 320, "{name}");
                assert_eq!(tex.height(), 200, "{name}");
                let usage = tex.usage();
                assert!(
                    usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT),
                    "{name}"
                );
                assert!(
                    usage.contains(wgpu::TextureUsages::TEXTURE_BINDING),
                    "{name}"
                );
            }
        }
    }
}

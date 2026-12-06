//! Dynamic diffuse global illumination (DDGI) — Majercik et al. 2021-style
//! irradiance + mean-distance probe grid in WORLD UNITS (`r_ddgi*`).
//!
//! The grid is an axis-aligned box in world units. `r_ddgi_autofit` (the
//! default) derives it from the loaded scene's world AABB on every scene
//! change: origin = aabb min minus half a spacing margin, probe count =
//! ceil(extent / `r_ddgi_spacing`) clamped 1..=32 per axis — a scene
//! larger than the clamp allows widens the effective spacing to
//! extent/(32-1) so the grid still spans the whole scene (density trades
//! for coverage). `r_ddgi_origin` (min corner), `r_ddgi_dims` (probe count
//! per axis) and `r_ddgi_spacing` (world units between neighbouring
//! probes) are the manual mode (`r_ddgi_autofit 0`) and the fallback while
//! no scene geometry is loaded. Probe centers sit at
//! `origin + (i + 0.5) * spacing` per axis (the engine is Z-up) — games at
//! other unit scales retune `r_ddgi_spacing`, nothing is hardwired to
//! meters.
//!
//! Every probe stores two 8x8-octahedral cards plus a 1-texel border
//! (10x10 texels per card) of irradiance and mean ray-hit distance plus
//! its variance (the Chebyshev visibility test reads mean and variance). One
//! v1 simplification: the same thread marches all K rays (`r_ddgi_rays`,
//! 1..8) of its texel and writes both cards — no atomic accumulation.
//!
//! Frame flow (three compute passes, primary camera, in the mesh phase
//! after the SSIL slot; the mesh pass of the SAME frame samples the
//! previous frame's atlas, so GI lags one frame like every temporal
//! technique):
//!
//! 1. `ddgi_trace`: each inner card texel marches K random rays against the
//!    scene depth (camera-relative world math exactly like `ssil_trace`).
//!    A hit sums the frame's clustered point lights at the hit surface plus
//!    the previous atlas sampled there (infinite bounces); a miss emits the
//!    scene ambient. Output: `traced_irr` / `traced_dist`.
//! 2. `ddgi_blend`: lerps the persistent atlas toward the trace with
//!    `r_ddgi_hysteresis`, through the DDGI energy clamp, into a scratch
//!    atlas.
//! 3. `ddgi_border`: copies the scratch into the persistent atlas and fills
//!    the card borders from the neighbour cards (the runtime bilinear
//!    footprint crosses card edges).
//!
//! The mesh path samples the persistent atlas through the lights bind
//! group (group 2, bindings 9-12, `internal://shaders/inc/ddgi.wgsl`):
//! gamedir shaders call `ddgi_sample(world_pos, n)` in place of the
//! sky-dome ambient (its `validity` blends the old ambient back in where
//! the probe tent is occluded). `r_ssil` stays off while DDGI is on (both
//! estimate the same indirect light); the SSIL passes gate on it in
//! `features/ssil.rs`.
//!
//! The two blend-state atlases are multi-frame STATE, not ring slots: their
//! contents persist between frames and are overwritten (not ringed) each
//! frame. Only the uniform buffers are ringed, like every
//! `queue.write_buffer` target. The trace reads the blend output of the
//! previous frame — passes of consecutive frames run in submission order
//! on the one queue, and wgpu inserts the cross-pass barriers.

use crate::aabb::Aabb;
use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::{per_slot, Renderer, FRAME_RING_SLOTS};

/// `gpu_scene/ddgi_trace.wgsl`, embedded for the pipeline and the parse
/// test.
pub(crate) const DDGI_TRACE_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/gpu_scene/ddgi_trace.wgsl");
/// `gpu_scene/ddgi_blend.wgsl`, the hysteresis + energy-clamp pass.
pub(crate) const DDGI_BLEND_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/gpu_scene/ddgi_blend.wgsl");
/// `gpu_scene/ddgi_border.wgsl`, the card border fill.
pub(crate) const DDGI_BORDER_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/gpu_scene/ddgi_border.wgsl");
/// `inc/ddgi.wgsl`, the runtime sampling include gamedir mesh shaders opt
/// into (parsed in the tests; the engine loads it from the embedded
/// internal assets at runtime).
#[cfg(test)]
pub(crate) const DDGI_INCLUDE_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/inc/ddgi.wgsl");

/// Card texels per axis: 8 inner + 1-texel border (the WGSL mirrors it).
pub(crate) const CARD_TEXELS: u32 = 10;
/// Probe count clamp per axis: 32³ probes would already allocate ~32 MB of
/// atlases; nothing practical needs more.
pub(crate) const MAX_DIM: u32 = 32;
/// Ray clamp per card texel (the WGSL mirrors it).
pub(crate) const MAX_RAYS: u32 = 8;

const DEFAULT_SPACING: f32 = 1.0;
const DEFAULT_HYSTERESIS: f32 = 0.85;
const DEFAULT_INTENSITY: f32 = 1.0;
const DEFAULT_RAYS: u32 = 2;
/// Fixed atlas slots: slot 0 is the persistent history the mesh pass
/// samples, slot 1 the blend pass's scratch. Roles never flip — the border
/// pass copies the scratch back into the history slot, so the history is
/// always the complete atlas.
const HISTORY_SLOT: usize = 0;
const SCRATCH_SLOT: usize = 1;

/// Mirrors `DdgiUniform` in `gpu_scene/ddgi_trace.wgsl` (and
/// `inc/ddgi.wgsl`): one shared uniform buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DdgiUniform {
    /// xyz = absolute camera world position (the trace's rays are absolute;
    /// the camera-relative projection math subtracts it).
    pub camera_pos: [f32; 4],
    /// xyz = grid min corner in world units.
    pub origin: [f32; 4],
    /// xyz = probe spacing (world units), w = rays per card texel.
    pub spacing: [f32; 4],
    /// x y z = probes per axis, w = enabled (the runtime gate: set only on
    /// frames the trace actually runs).
    pub dims: [u32; 4],
    /// x = cluster light count (trace only), y = frame index (trace RNG).
    pub counts: [u32; 4],
    /// x = hysteresis, y = intensity (trace/blend only).
    pub settings: [f32; 4],
    /// Scene target size and its reciprocal (trace texel math only).
    pub screen: [f32; 4],
    /// rgb = scene ambient radiance the trace's missed rays emit.
    pub ambient: [f32; 4],
    /// The mesh-clip matrix: `clip = proj * (world_pos - camera_pos)`.
    pub proj: [[f32; 4]; 4],
    /// Its inverse: clip → camera-relative world space (the ray march's
    /// depth reconstruction).
    pub inv_proj: [[f32; 4]; 4],
}
const _: () = assert!(size_of::<DdgiUniform>() == 256);

impl DdgiUniform {
    #[allow(clippy::too_many_arguments)] // one line per uniform field
    fn new(
        camera_pos: [f32; 3],
        view_proj: [[f32; 4]; 4],
        origin: [f32; 3],
        spacing: f32,
        dims: [u32; 3],
        enabled: bool,
        light_count: u32,
        frame_index: u32,
        hysteresis: f32,
        intensity: f32,
        scene_width: u32,
        scene_height: u32,
        ambient: [f32; 4],
        inv_view_proj: [[f32; 4]; 4],
        rays: u32,
    ) -> Self {
        let w = scene_width.max(1) as f32;
        let h = scene_height.max(1) as f32;
        Self {
            camera_pos: [camera_pos[0], camera_pos[1], camera_pos[2], 0.0],
            origin: [origin[0], origin[1], origin[2], 0.0],
            spacing: [spacing, spacing, spacing, rays as f32],
            dims: [dims[0], dims[1], dims[2], u32::from(enabled)],
            counts: [light_count, frame_index, 0, 0],
            settings: [hysteresis, intensity, 0.0, 0.0],
            screen: [w, h, 1.0 / w, 1.0 / h],
            ambient,
            proj: view_proj,
            inv_proj: inv_view_proj,
        }
    }
}

/// Atlas textures of one grid layout: the per-frame trace targets, the
/// persistent history atlas (irradiance + mean distance) and the blend
/// pass's scratch. Recreated when `r_ddgi_dims` moves.
struct DdgiAtlas {
    /// Raw traced irradiance (rgb) + energy-clamp headroom (a unused),
    /// `Rgba16Float`, overwritten every traced frame. Kept (like SSIL's
    /// `_raw`) so the views' textures cannot be collected early.
    _traced_irr: wgpu::Texture,
    traced_irr_write: wgpu::TextureView,
    traced_irr_sample: wgpu::TextureView,
    /// Raw traced mean ray-hit distance (r).
    _traced_dist: wgpu::Texture,
    traced_dist_write: wgpu::TextureView,
    traced_dist_sample: wgpu::TextureView,
    /// Persistent blend state per slot: `[HISTORY_SLOT]` = the atlas the
    /// mesh pass samples (complete, borders filled), `[SCRATCH_SLOT]` =
    /// the blend pass's output the border pass reads and copies back.
    _state_irr: [wgpu::Texture; 2],
    state_irr_sample: [wgpu::TextureView; 2],
    state_irr_write: [wgpu::TextureView; 2],
    _state_dist: [wgpu::Texture; 2],
    state_dist_sample: [wgpu::TextureView; 2],
    state_dist_write: [wgpu::TextureView; 2],
    /// Atlas texel dims: `dims.x * card`, `dims.y * dims.z * card`.
    width: u32,
    height: u32,
}

impl DdgiAtlas {
    /// Atlas texel dims for a grid layout: one card column per probe along
    /// x, `ny × nz` card rows along y.
    fn widths(dims: [u32; 3]) -> (u32, u32) {
        (dims[0] * CARD_TEXELS, dims[1] * dims[2] * CARD_TEXELS)
    }

    fn new(device: &wgpu::Device, dims: [u32; 3]) -> Self {
        let (width, height) = Self::widths(dims);
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let storage_tex = |label: &'static str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let write_view = |tex: &wgpu::Texture, label: &'static str| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some(label),
                usage: Some(wgpu::TextureUsages::STORAGE_BINDING),
                ..Default::default()
            })
        };
        let sample_view = |tex: &wgpu::Texture, label: &'static str| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some(label),
                ..Default::default()
            })
        };

        let traced_irr = storage_tex("ddgi traced irr");
        let traced_irr_write = write_view(&traced_irr, "ddgi traced irr write");
        let traced_irr_sample = sample_view(&traced_irr, "ddgi traced irr sample");
        let traced_dist = storage_tex("ddgi traced dist");
        let traced_dist_write = write_view(&traced_dist, "ddgi traced dist write");
        let traced_dist_sample = sample_view(&traced_dist, "ddgi traced dist sample");

        let state_irr = [
            storage_tex("ddgi atlas irr history"),
            storage_tex("ddgi atlas irr scratch"),
        ];
        let state_irr_sample = [
            sample_view(&state_irr[0], "ddgi atlas irr history sample"),
            sample_view(&state_irr[1], "ddgi atlas irr scratch sample"),
        ];
        let state_irr_write = [
            write_view(&state_irr[0], "ddgi atlas irr history write"),
            write_view(&state_irr[1], "ddgi atlas irr scratch write"),
        ];
        let state_dist = [
            storage_tex("ddgi atlas dist history"),
            storage_tex("ddgi atlas dist scratch"),
        ];
        let state_dist_sample = [
            sample_view(&state_dist[0], "ddgi atlas dist history sample"),
            sample_view(&state_dist[1], "ddgi atlas dist scratch sample"),
        ];
        let state_dist_write = [
            write_view(&state_dist[0], "ddgi atlas dist history write"),
            write_view(&state_dist[1], "ddgi atlas dist scratch write"),
        ];

        Self {
            _traced_irr: traced_irr,
            traced_irr_write,
            traced_irr_sample,
            _traced_dist: traced_dist,
            traced_dist_write,
            traced_dist_sample,
            _state_irr: state_irr,
            state_irr_sample,
            state_irr_write,
            _state_dist: state_dist,
            state_dist_sample,
            state_dist_write,
            width,
            height,
        }
    }
}

/// The three compute pipelines and their bind group layouts.
struct DdgiPipelines {
    trace: wgpu::ComputePipeline,
    layout_trace: wgpu::BindGroupLayout,
    blend: wgpu::ComputePipeline,
    layout_blend: wgpu::BindGroupLayout,
    border: wgpu::ComputePipeline,
    layout_border: wgpu::BindGroupLayout,
}

impl DdgiPipelines {
    fn new(device: &wgpu::Device) -> Self {
        let tex_filterable = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let storage_write_rgba16 = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba16Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let uniform = |size: u64| wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(size),
            },
            count: None,
        };
        let entry = |binding: u32, mut e: wgpu::BindGroupLayoutEntry| {
            e.binding = binding;
            e
        };
        let layout = |label: &'static str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };

        // Trace: scene depth + G-buffer normals, the frame's clustered
        // light storage, the shared uniform, the persistent atlas (the
        // infinite-bounce term) and the two trace targets.
        let layout_trace = layout(
            "ddgi trace layout",
            &[
                entry(
                    0,
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ),
                entry(1, tex_filterable),
                entry(
                    2,
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(32),
                        },
                        count: None,
                    },
                ),
                entry(3, uniform(size_of::<DdgiUniform>() as u64)),
                entry(4, tex_filterable),
                entry(5, tex_filterable),
                entry(6, storage_write_rgba16),
                entry(7, storage_write_rgba16),
                entry(8, tex_filterable),
            ],
        );
        // Blend: trace output + history in, scratch out, uniform.
        let layout_blend = layout(
            "ddgi blend layout",
            &[
                entry(0, tex_filterable),
                entry(1, tex_filterable),
                entry(2, tex_filterable),
                entry(3, tex_filterable),
                entry(4, storage_write_rgba16),
                entry(5, storage_write_rgba16),
                entry(6, uniform(size_of::<DdgiUniform>() as u64)),
            ],
        );
        // Border: scratch in (blend output), history out, uniform.
        let layout_border = layout(
            "ddgi border layout",
            &[
                entry(0, tex_filterable),
                entry(1, tex_filterable),
                entry(2, storage_write_rgba16),
                entry(3, storage_write_rgba16),
                entry(4, uniform(size_of::<DdgiUniform>() as u64)),
            ],
        );

        let pipeline = |label: &'static str,
                        wgsl: &'static str,
                        layouts: &[&wgpu::BindGroupLayout]| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("{label} layout")),
                bind_group_layouts: &[Some(layouts[0])],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let trace = pipeline("ddgi_trace", DDGI_TRACE_WGSL, &[&layout_trace]);
        let blend = pipeline("ddgi_blend", DDGI_BLEND_WGSL, &[&layout_blend]);
        let border = pipeline("ddgi_border", DDGI_BORDER_WGSL, &[&layout_border]);

        Self {
            trace,
            layout_trace,
            blend,
            layout_blend,
            border,
            layout_border,
        }
    }
}

/// DDGI state and resources of one renderer.
pub(crate) struct Ddgi {
    /// `r_ddgi`.
    enabled: bool,
    /// `r_ddgi_spacing`, world units.
    spacing: f32,
    /// `r_ddgi_dims`, probes per axis, clamped 1..=32.
    dims: [u32; 3],
    /// `r_ddgi_origin`, grid min corner in world units.
    origin: [f32; 3],
    /// `r_ddgi_rays`, clamped 1..=8.
    rays: u32,
    /// `r_ddgi_hysteresis`, clamped 0..=0.99 (1.0 would freeze the atlas).
    hysteresis: f32,
    /// `r_ddgi_intensity`.
    intensity: f32,
    /// Monotonic frame counter, the trace RNG's seed stream.
    frame_index: u32,
    /// Bumped whenever the atlas textures moved (`r_ddgi_dims` change or
    /// first enable); the lights bind groups cache it.
    version: u64,
    atlas: Option<DdgiAtlas>,
    /// 1x1 black stand-ins bound while the grid is off (`ddgi_indirect`
    /// gates on the uniform's `enabled` flag, never reads them).
    dummy_irr_view: wgpu::TextureView,
    dummy_dist_view: wgpu::TextureView,
    linear_sampler: wgpu::Sampler,
    /// Per frame-ring slot: the shared grid uniform (written in `prepare`,
    /// read by the trace, the blend, the border and the mesh sampling).
    uniform_bufs: [wgpu::Buffer; FRAME_RING_SLOTS],
    /// `r_ddgi_autofit`: derive origin/dims (and, past the per-axis probe
    /// clamp, the effective spacing) from the loaded scene's world AABB
    /// instead of the cvars.
    autofit: bool,
    /// `r_ddgi_spacing` as set: the autofit's density input and the
    /// effective spacing of the manual mode (`spacing` holds the derived
    /// value while a fit is applied).
    cvar_spacing: f32,
    /// `(scene epoch, cvar spacing bits)` the applied fit was derived
    /// from; `None` = no scene bounds seen yet (the cvars stay live).
    fit_key: Option<(u64, u32)>,
    /// Uniform frames since the last applied fit: a streaming load bumps
    /// the scene epoch per insert, and refitting per insert would rebuild
    /// the atlases tens of times per load for nothing. A derived grid lags
    /// the load stream by at most this many uniform frames.
    fit_cooldown: u32,
    pipelines: DdgiPipelines,
}

impl Ddgi {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let dummy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ddgi dummy"),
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
        let dummy_irr_view = dummy.create_view(&wgpu::TextureViewDescriptor::default());
        let dummy_dist_view = dummy.create_view(&wgpu::TextureViewDescriptor::default());
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ddgi linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform_bufs = per_slot(|slot| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("ddgi uniform {slot}")),
                size: size_of::<DdgiUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        Self {
            enabled: false,
            spacing: DEFAULT_SPACING,
            dims: [8, 8, 8],
            origin: [0.0; 3],
            rays: DEFAULT_RAYS,
            hysteresis: DEFAULT_HYSTERESIS,
            intensity: DEFAULT_INTENSITY,
            frame_index: 0,
            version: 0,
            atlas: None,
            dummy_irr_view,
            dummy_dist_view,
            linear_sampler,
            uniform_bufs,
            autofit: true,
            cvar_spacing: DEFAULT_SPACING,
            fit_key: None,
            fit_cooldown: 0,
            pipelines: DdgiPipelines::new(device),
        }
    }

    /// `r_ddgi` — dynamic diffuse GI on/off. The atlases are created here
    /// (not lazily in the pass) so the lights bind groups rebuild picks up
    /// the real views on the next mesh pass with no stale-frame window.
    fn set_enabled(&mut self, device: &wgpu::Device, on: bool) {
        self.enabled = on;
        if on && self.atlas.is_none() {
            self.atlas = Some(DdgiAtlas::new(device, self.dims));
            self.version += 1;
        }
    }

    /// `r_ddgi_spacing` — probe spacing in world units. Uniform-only in
    /// the manual mode: the next trace's `prepare` write picks it up.
    /// Under autofit it is the density the fit subdivides the scene with
    /// (the fit key carries the spacing bits, so a change re-derives the
    /// grid immediately).
    fn set_spacing(&mut self, spacing: f32) {
        let spacing = if spacing.is_finite() {
            spacing.max(0.05)
        } else {
            DEFAULT_SPACING
        };
        if spacing == self.cvar_spacing {
            return;
        }
        self.cvar_spacing = spacing;
        if self.autofit {
            self.fit_cooldown = 0;
        } else {
            self.spacing = spacing;
        }
    }

    /// `r_ddgi_autofit` — derive the grid from the scene's world AABB.
    /// Turning it on re-derives; turning it off hands the grid back to
    /// the cvars (the host re-applies them every frame, so nothing needs
    /// storing here).
    fn set_autofit(&mut self, on: bool) {
        if self.autofit == on {
            return;
        }
        self.autofit = on;
        if on {
            self.fit_key = None;
            self.fit_cooldown = 0;
        } else {
            self.spacing = self.cvar_spacing;
        }
    }

    /// `r_ddgi_dims` — probes per axis; a change rebuilds the atlases
    /// immediately (the lights bind groups rebuild through
    /// [`Self::version`]).
    fn set_dims(&mut self, device: &wgpu::Device, dims: [u32; 3]) {
        let clamped: [u32; 3] = dims.map(|d| d.clamp(1, MAX_DIM));
        if clamped == self.dims {
            return;
        }
        self.dims = clamped;
        if self.atlas.is_some() {
            self.atlas = Some(DdgiAtlas::new(device, self.dims));
            self.version += 1;
        }
    }

    /// `r_ddgi_origin` — grid min corner in world units. Uniform-only.
    fn set_origin(&mut self, origin: [f32; 3]) {
        self.origin = origin.map(|v| if v.is_finite() { v } else { 0.0 });
    }

    /// `r_ddgi_rays` — rays per card texel, clamped 1..=8.
    fn set_rays(&mut self, rays: u32) {
        self.rays = rays.clamp(1, MAX_RAYS);
    }

    /// `r_ddgi_hysteresis` — temporal blend factor.
    fn set_hysteresis(&mut self, hysteresis: f32) {
        self.hysteresis = if hysteresis.is_finite() {
            hysteresis.clamp(0.0, 0.99)
        } else {
            DEFAULT_HYSTERESIS
        };
    }

    /// `r_ddgi_intensity` — traced irradiance multiplier.
    fn set_intensity(&mut self, intensity: f32) {
        self.intensity = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            DEFAULT_INTENSITY
        };
    }

    /// Whether the DDGI passes run (and the runtime sampling is live).
    /// Named `is_enabled` — the `RenderFeature::enabled` associated fn
    /// shares the type.
    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// The atlas version the lights bind groups cache.
    pub(crate) fn version(&self) -> u64 {
        self.version
    }

    /// Irradiance atlas sample view for the lights bind groups (group 2 /
    /// binding 9): the real history atlas while the grid is on (and while
    /// an atlas exists), the 1x1 black stand-in otherwise — the sampling
    /// include gates on the uniform's `enabled` flag.
    pub(crate) fn sample_irr_view(&self) -> &wgpu::TextureView {
        match &self.atlas {
            Some(atlas) => &atlas.state_irr_sample[HISTORY_SLOT],
            None => &self.dummy_irr_view,
        }
    }

    /// Mean-distance atlas sample view (group 2 / binding 10).
    pub(crate) fn sample_dist_view(&self) -> &wgpu::TextureView {
        match &self.atlas {
            Some(atlas) => &atlas.state_dist_sample[HISTORY_SLOT],
            None => &self.dummy_dist_view,
        }
    }

    /// The shared grid uniform of one ring slot (group 2 / binding 11).
    pub(crate) fn uniform_buf(&self, ring: usize) -> &wgpu::Buffer {
        &self.uniform_bufs[ring]
    }

    /// Filtering sampler (group 2 / binding 12; reserved for filtered
    /// reads — the sampling include fetches texels exactly).
    pub(crate) fn linear_sampler(&self) -> &wgpu::Sampler {
        &self.linear_sampler
    }

    /// The runtime gate written into the uniform (and used by the pass
    /// gating): the grid is live only on frames the trace can actually run
    /// — with the geometry prepass and its G-buffer (the trace needs the
    /// depth + normals), so `r_gbuffer 0` never leaves the mesh shaders
    /// sampling a stale atlas.
    fn pass_gate(r: &Renderer, ctx: &FrameCtx<'_>) -> bool {
        r.ddgi.enabled && ctx.depth_prepass_ran && ctx.res.gbuffer.is_some()
    }

    /// Write the shared uniform for this frame. Runs once per frame (the
    /// guard is `res.ddgi_uniform_ready`, fresh every frame — the feature
    /// holds three registry entries and the executor calls `prepare` at
    /// each). Everything lands before the frame's command buffer, so the
    /// mesh pass reads the same values the trace encodes with.
    fn write_uniform(r: &mut Renderer, ctx: &mut FrameCtx<'_>) {
        if ctx.res.ddgi_uniform_ready {
            return;
        }
        ctx.res.ddgi_uniform_ready = true;
        Self::refresh_autofit(r);
        let gate = Self::pass_gate(r, ctx);
        let (scene_w, scene_h) = r.scene_size();
        let ring = r.frame_ring();
        let uniform = DdgiUniform::new(
            ctx.snapshot.camera_pos,
            ctx.snapshot.view_proj,
            r.ddgi.origin,
            r.ddgi.spacing,
            r.ddgi.dims,
            gate,
            r.clustered.light_count(),
            r.ddgi.frame_index,
            r.ddgi.hysteresis,
            r.ddgi.intensity,
            scene_w,
            scene_h,
            r.scene_ambient(),
            ctx.snapshot.inv_view_proj,
            r.ddgi.rays,
        );
        r.gpu
            .queue
            .write_buffer(&r.ddgi.uniform_bufs[ring], 0, bytemuck::bytes_of(&uniform));
        // One frame index per frame (guarded like the write above).
        r.ddgi.frame_index = r.ddgi.frame_index.wrapping_add(1);
    }

    /// Derive the grid from the loaded scene's world AABB
    /// (`r_ddgi_autofit`). The fit key — the scene epoch plus the spacing
    /// cvar's bits — re-derives on every scene change and spacing tweak,
    /// and the cooldown keeps a streaming load (an epoch bump per insert)
    /// from rebuilding the atlases tens of times per load. A scene with
    /// no live slots (before the first load, after a clear) leaves the
    /// cvar grid live — the documented fallback.
    fn refresh_autofit(r: &mut Renderer) {
        if !r.ddgi.autofit {
            return;
        }
        r.ddgi.fit_cooldown = r.ddgi.fit_cooldown.saturating_sub(1);
        let key = (r.scene.epoch(), r.ddgi.cvar_spacing.to_bits());
        if r.ddgi.fit_key == Some(key) || r.ddgi.fit_cooldown > 0 {
            return;
        }
        let mut bounds = Aabb::EMPTY;
        for slot in r.scene.live_slots() {
            let entry = r.scene.entry(slot);
            bounds = bounds.merge(Aabb::from_min_max(
                glam::Vec3::from(entry.meta.bounds_min),
                glam::Vec3::from(entry.meta.bounds_max),
            ));
        }
        if !bounds.is_valid() {
            return;
        }
        let next = fit_grid(bounds, r.ddgi.cvar_spacing);
        r.ddgi.fit_key = Some(key);
        r.ddgi.fit_cooldown = FIT_COOLDOWN_FRAMES;
        let prev = (r.ddgi.origin, r.ddgi.dims, r.ddgi.spacing);
        if next == prev {
            return;
        }
        let (origin, dims, spacing) = next;
        if dims != r.ddgi.dims {
            if r.ddgi.atlas.is_some() {
                r.ddgi.atlas = Some(DdgiAtlas::new(&r.gpu.device, dims));
                r.ddgi.version += 1;
            }
            r.ddgi.dims = dims;
        }
        r.ddgi.origin = origin;
        r.ddgi.spacing = spacing;
        // Once per derived layout change: the headless capture loops have
        // no other window into what the fit came up with.
        log::info!(
            "[ddgi] autofit: origin {:?} dims {:?} spacing {:.3} (scene {} .. {})",
            origin,
            dims,
            spacing,
            fmt_vec3(bounds.min),
            fmt_vec3(bounds.max)
        );
    }
}

/// Uniform frames between applied autofits (see `refresh_autofit`).
const FIT_COOLDOWN_FRAMES: u32 = 30;

/// The autofit derivation (pure; the tests pin its properties): the
/// scene's world AABB and the `r_ddgi_spacing` cvar → (grid min corner,
/// probes per axis, effective spacing). The margin is half a spacing per
/// axis so the boundary probes sit inside the scene; the probe count is
/// `ceil((extent + spacing) / spacing)` clamped 1..=`MAX_DIM`. The clamp
/// is fed by widening the spacing to `extent / (MAX_DIM - 1)`: a scene
/// larger than `MAX_DIM - 1` cvar spacings per axis cannot fit within 32
/// probes at that density, so the grid keeps its extent and trades probe
/// density for coverage instead of truncating.
fn fit_grid(bounds: Aabb, cvar_spacing: f32) -> ([f32; 3], [u32; 3], f32) {
    let extent = bounds.extent();
    let max_extent = extent.x.max(extent.y).max(extent.z);
    let spacing = cvar_spacing.max(max_extent / (MAX_DIM - 1) as f32);
    let margin = 0.5 * spacing;
    let origin = (bounds.min - glam::Vec3::splat(margin)).to_array();
    let dims = [
        (extent.x + spacing) / spacing,
        (extent.y + spacing) / spacing,
        (extent.z + spacing) / spacing,
    ]
    .map(|d| (d.ceil() as u32).clamp(1, MAX_DIM));
    (origin, dims, spacing)
}

/// `{:?}` of a [`glam::Vec3`] with per-component precision for the fit log.
fn fmt_vec3(v: glam::Vec3) -> String {
    format!("[{:.2}, {:.2}, {:.2}]", v.x, v.y, v.z)
}

impl Renderer {
    /// Frame-graph pass `ddgi_trace` (primary camera only, `r_ddgi 1`): one
    /// compute dispatch over the atlas, each inner card texel marching its
    /// K rays against the scene depth and writing both trace targets.
    fn ddgi_trace_pass(&mut self, ctx: &mut FrameCtx<'_>, enc: &mut PassEncoder<'_>) {
        let ring = self.frame_ring();
        let depth = ctx
            .res
            .depth
            .as_ref()
            .expect("depth provider prepare must run before the DDGI trace")
            .sample_view
            .clone();
        let gbuffer_normal = ctx
            .res
            .gbuffer
            .as_ref()
            .expect("the DDGI trace is gated on the frame's G-buffer slot")
            .normal
            .clone();
        let gbuffer_albedo = ctx
            .res
            .gbuffer
            .as_ref()
            .expect("the DDGI trace is gated on the frame's G-buffer slot")
            .albedo
            .clone();
        let Renderer {
            gpu,
            ddgi,
            clustered,
            ..
        } = self;
        let atlas = ddgi
            .atlas
            .as_ref()
            .expect("the DDGI atlas exists while the grid is enabled");
        // Once a second: whether the trace actually dispatches, and with
        // what — the headless capture loops have no other visibility into
        // the pass's live state.
        if ddgi.frame_index % 60 == 0 {
            log::info!(
                "[ddgi] trace dispatch {}x{} texels, dims {:?}, spacing {:.2}, intensity {:.2}, lights {}, frame {}",
                atlas.width,
                atlas.height,
                ddgi.dims,
                ddgi.spacing,
                ddgi.intensity,
                clustered.light_count(),
                ddgi.frame_index,
            );
        }
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ddgi trace bg"),
            layout: &ddgi.pipelines.layout_trace,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&depth),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&gbuffer_normal),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: clustered.lights_bufs()[ring].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ddgi.uniform_bufs[ring].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(
                        &atlas.state_irr_sample[HISTORY_SLOT],
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(
                        &atlas.state_dist_sample[HISTORY_SLOT],
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&atlas.traced_irr_write),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&atlas.traced_dist_write),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&gbuffer_albedo),
                },
            ],
        });

        let groups = |texels: u32| texels.div_ceil(8);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ddgi_trace"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ddgi.pipelines.trace);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups(atlas.width), groups(atlas.height), 1);
        drop(pass);
    }

    /// Frame-graph pass `ddgi_blend` (primary camera only): hysteresis lerp
    /// of the history atlas toward the trace output, through the DDGI
    /// energy clamp, into the scratch atlas.
    fn ddgi_blend_pass(&mut self, _ctx: &mut FrameCtx<'_>, enc: &mut PassEncoder<'_>) {
        let ring = self.frame_ring();
        let Renderer { gpu, ddgi, .. } = self;
        let atlas = ddgi
            .atlas
            .as_ref()
            .expect("the DDGI atlas exists while the grid is enabled");
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ddgi blend bg"),
            layout: &ddgi.pipelines.layout_blend,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&atlas.traced_irr_sample),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&atlas.traced_dist_sample),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &atlas.state_irr_sample[HISTORY_SLOT],
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(
                        &atlas.state_dist_sample[HISTORY_SLOT],
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(
                        &atlas.state_irr_write[SCRATCH_SLOT],
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(
                        &atlas.state_dist_write[SCRATCH_SLOT],
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: ddgi.uniform_bufs[ring].as_entire_binding(),
                },
            ],
        });

        let groups = |texels: u32| texels.div_ceil(8);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ddgi_blend"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ddgi.pipelines.blend);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups(atlas.width), groups(atlas.height), 1);
        drop(pass);
    }

    /// Frame-graph pass `ddgi_border` (primary camera only): copies the
    /// blend output into the history atlas and fills the card borders from
    /// the neighbour cards, so the atlas the mesh pass samples is complete.
    fn ddgi_border_pass(&mut self, _ctx: &mut FrameCtx<'_>, enc: &mut PassEncoder<'_>) {
        let ring = self.frame_ring();
        let Renderer { gpu, ddgi, .. } = self;
        let atlas = ddgi
            .atlas
            .as_ref()
            .expect("the DDGI atlas exists while the grid is enabled");
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ddgi border bg"),
            layout: &ddgi.pipelines.layout_border,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &atlas.state_irr_sample[SCRATCH_SLOT],
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &atlas.state_dist_sample[SCRATCH_SLOT],
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &atlas.state_irr_write[HISTORY_SLOT],
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(
                        &atlas.state_dist_write[HISTORY_SLOT],
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ddgi.uniform_bufs[ring].as_entire_binding(),
                },
            ],
        });

        let groups = |texels: u32| texels.div_ceil(8);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ddgi_border"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ddgi.pipelines.border);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups(atlas.width), groups(atlas.height), 1);
        drop(pass);
    }

    /// `r_ddgi` — dynamic diffuse global illumination (DDGI probe grid).
    pub fn set_ddgi(&mut self, on: bool) {
        self.ddgi.set_enabled(&self.gpu.device, on);
    }

    /// `r_ddgi_autofit` — derive the DDGI grid from the loaded scene.
    pub fn set_ddgi_autofit(&mut self, on: bool) {
        self.ddgi.set_autofit(on);
    }

    /// `r_ddgi_spacing` — probe spacing in world units.
    pub fn set_ddgi_spacing(&mut self, spacing: f32) {
        self.ddgi.set_spacing(spacing);
    }

    /// `r_ddgi_dims` — probe count per axis (rebuilds the atlases).
    /// Ignored while `r_ddgi_autofit` is on: the host re-applies the cvars
    /// every frame and the fit owns the dims.
    pub fn set_ddgi_dims(&mut self, nx: u32, ny: u32, nz: u32) {
        if self.ddgi.autofit {
            return;
        }
        self.ddgi.set_dims(&self.gpu.device, [nx, ny, nz]);
    }

    /// `r_ddgi_origin` — grid min corner in world units. Ignored while
    /// `r_ddgi_autofit` is on (same reason as the dims).
    pub fn set_ddgi_origin(&mut self, origin: [f32; 3]) {
        if self.ddgi.autofit {
            return;
        }
        self.ddgi.set_origin(origin);
    }

    /// `r_ddgi_rays` — trace rays per card texel.
    pub fn set_ddgi_rays(&mut self, rays: u32) {
        self.ddgi.set_rays(rays);
    }

    /// `r_ddgi_hysteresis` — temporal blend factor.
    pub fn set_ddgi_hysteresis(&mut self, hysteresis: f32) {
        self.ddgi.set_hysteresis(hysteresis);
    }

    /// `r_ddgi_intensity` — traced irradiance multiplier.
    pub fn set_ddgi_intensity(&mut self, intensity: f32) {
        self.ddgi.set_intensity(intensity);
    }
}

impl RenderFeature for Ddgi {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::DDGI;

    fn prepare(r: &mut Renderer, ctx: &mut FrameCtx<'_>) {
        // The uniform feeds the mesh sampling and all three passes; write
        // it on the primary camera's mesh frames, every frame (also while
        // the grid is off: the `enabled` flag must go low the same frame).
        if !ctx.primary
            || ctx.snapshot.pass_mask & deerpunk_engine_common::components::cam_pass::MESH == 0
        {
            return;
        }
        Self::write_uniform(r, ctx);
    }

    fn enabled(pass: ForwardPass, r: &Renderer, ctx: &FrameCtx<'_>) -> bool {
        match pass {
            // All three passes share the trace's gate: blend/border without
            // a fresh trace would drift the atlas toward stale data.
            ForwardPass::DdgiTrace | ForwardPass::DdgiBlend | ForwardPass::DdgiBorder => {
                Self::pass_gate(r, ctx)
            }
            _ => false,
        }
    }

    fn encode(
        pass: ForwardPass,
        r: &mut Renderer,
        ctx: &mut FrameCtx<'_>,
        enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        match pass {
            ForwardPass::DdgiTrace => r.ddgi_trace_pass(ctx, enc),
            ForwardPass::DdgiBlend => r.ddgi_blend_pass(ctx, enc),
            ForwardPass::DdgiBorder => r.ddgi_border_pass(ctx, enc),
            _ => unreachable!("Ddgi encodes only its declared passes"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ddgi_shaders_parse() {
        naga::front::wgsl::parse_str(DDGI_TRACE_WGSL).expect("parse ddgi_trace.wgsl");
        naga::front::wgsl::parse_str(DDGI_BLEND_WGSL).expect("parse ddgi_blend.wgsl");
        naga::front::wgsl::parse_str(DDGI_BORDER_WGSL).expect("parse ddgi_border.wgsl");
        naga::front::wgsl::parse_str(DDGI_INCLUDE_WGSL).expect("parse inc/ddgi.wgsl");
    }

    /// Rust mirror of the WGSL octahedral mapping (`ddgi_oct_encode` /
    /// `ddgi_oct_decode`, poles on ±Z): every direction round-trips.
    #[test]
    fn octahedral_mapping_round_trips() {
        let oct_encode = |dir: [f32; 3]| -> [f32; 2] {
            let sum = dir[0].abs() + dir[1].abs() + dir[2].abs();
            let n = [dir[0] / sum, dir[1] / sum, dir[2] / sum];
            let mut oct = [n[0], n[1]];
            if n[2] <= 0.0 {
                let sx = if n[0] >= 0.0 { 1.0 } else { -1.0 };
                let sy = if n[1] >= 0.0 { 1.0 } else { -1.0 };
                oct = [(1.0 - n[1].abs()) * sx, (1.0 - n[0].abs()) * sy];
            }
            [oct[0] * 0.5 + 0.5, oct[1] * 0.5 + 0.5]
        };
        let oct_decode = |uv: [f32; 2]| -> [f32; 3] {
            let mut n = [uv[0] * 2.0 - 1.0, uv[1] * 2.0 - 1.0, 0.0];
            n[2] = 1.0 - n[0].abs() - n[1].abs();
            if n[2] < 0.0 {
                let sx = if n[0] >= 0.0 { 1.0 } else { -1.0 };
                let sy = if n[1] >= 0.0 { 1.0 } else { -1.0 };
                let x = (1.0 - n[1].abs()) * sx;
                let y = (1.0 - n[0].abs()) * sy;
                n = [x, y, n[2]];
            }
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            [n[0] / len, n[1] / len, n[2] / len]
        };

        // The octahedron's poles, the equator vertices, and a dense sweep
        // of the sphere (including the lower hemisphere the encode folds).
        let mut dirs = vec![
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ];
        for i in 0..64 {
            for j in 0..64 {
                let theta = std::f32::consts::PI * (i as f32 + 0.5) / 64.0;
                let phi = std::f32::consts::TAU * (j as f32 + 0.5) / 64.0;
                let (st, ct) = theta.sin_cos();
                let (sp, cp) = phi.sin_cos();
                dirs.push([st * cp, st * sp, ct]);
            }
        }
        for dir in dirs {
            let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
            let dir = [dir[0] / len, dir[1] / len, dir[2] / len];
            let uv = oct_encode(dir);
            assert!(
                uv[0] >= -1e-6 && uv[0] <= 1.0 + 1e-6 && uv[1] >= -1e-6 && uv[1] <= 1.0 + 1e-6,
                "uv {uv:?} outside [0,1] for dir {dir:?}"
            );
            let back = oct_decode(uv);
            for k in 0..3 {
                assert!(
                    (back[k] - dir[k]).abs() < 1e-5,
                    "dir {dir:?} → uv {uv:?} → {back:?}"
                );
            }
        }
    }

    /// The grid math: probe centers in world units at
    /// `origin + (i + 0.5) * spacing`, probe (i, j, k) → card (i, j + k*ny)
    /// → atlas texel origin, atlas size. Mirrors the WGSL card math.
    #[test]
    fn grid_and_card_layout() {
        let dims = [3u32, 2, 2];
        let origin = [-1.0, 2.0, 0.5];
        let spacing = 0.75;
        let center = |ijk: [u32; 3]| -> [f32; 3] {
            let mut out = [0.0; 3];
            for a in 0..3 {
                out[a] = origin[a] + (ijk[a] as f32 + 0.5) * spacing;
            }
            out
        };
        assert_eq!(center([0, 0, 0]), [-0.625, 2.375, 0.875]);
        assert_eq!(center([2, 1, 1]), [0.875, 3.125, 1.625]);

        let card_origin = |ijk: [u32; 3]| -> [u32; 2] {
            [
                ijk[0] * CARD_TEXELS,
                (ijk[1] + ijk[2] * dims[1]) * CARD_TEXELS,
            ]
        };
        assert_eq!(card_origin([0, 0, 0]), [0, 0]);
        assert_eq!(card_origin([1, 0, 0]), [CARD_TEXELS, 0]);
        assert_eq!(card_origin([0, 1, 0]), [0, CARD_TEXELS]);
        assert_eq!(card_origin([0, 0, 1]), [0, 2 * CARD_TEXELS]);
        assert_eq!(card_origin([2, 1, 1]), [2 * CARD_TEXELS, 3 * CARD_TEXELS]);

        let atlas = DdgiAtlas::widths(dims);
        assert_eq!(atlas, (3 * CARD_TEXELS, 2 * 2 * CARD_TEXELS));
    }

    /// The runtime sampler's weights: a mirror of the WGSL
    /// `ddgi_sample_card_irr` footprint (texel-space base = uv*8 - 0.5,
    /// clamped into the card including the border) — bilinear weights
    /// always sum to 1 and every touched texel lies inside the 10x10 card.
    #[test]
    fn card_sampler_footprint() {
        let sample = |uv: [f32; 2]| -> ([[i32; 2]; 4], [f32; 4]) {
            let p = [uv[0] * 8.0 - 0.5, uv[1] * 8.0 - 0.5];
            let t0 = [p[0].floor() as i32, p[1].floor() as i32];
            let f = [p[0] - t0[0] as f32, p[1] - t0[1] as f32];
            let cl = |v: i32| v.clamp(-1, 8);
            let a = [cl(t0[0]), cl(t0[1])];
            let b = [cl(t0[0] + 1), cl(t0[1] + 1)];
            let tex = |c: [i32; 2]| [c[0] + 1, c[1] + 1];
            (
                [tex(a), tex([b[0], a[1]]), tex([a[0], b[1]]), tex(b)],
                [
                    (1.0 - f[0]) * (1.0 - f[1]),
                    f[0] * (1.0 - f[1]),
                    (1.0 - f[0]) * f[1],
                    f[0] * f[1],
                ],
            )
        };
        for i in 0..32 {
            let uv = [(i as f32 + 0.5) / 32.0, (i as f32 + 0.25) / 32.0];
            let (texels, weights) = sample(uv);
            let sum: f32 = weights.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-6,
                "weights {weights:?} for uv {uv:?}"
            );
            for t in texels {
                assert!(
                    (0..CARD_TEXELS as i32).contains(&t[0])
                        && (0..CARD_TEXELS as i32).contains(&t[1]),
                    "texel {t:?} outside the card for uv {uv:?}"
                );
            }
        }
        // Card-edge directions reach the border texels (0 and 9), exactly
        // what the border pass fills.
        let (texels, _) = sample([0.0, 0.5]);
        assert_eq!(texels[0], [0, 4]);
    }

    /// The autofit: whatever the scene's world AABB and the cvar spacing,
    /// the derived grid covers the AABB, keeps the probe clamp 1..=32,
    /// and only widens the spacing when the clamp would otherwise
    /// truncate the scene (the Bistro case).
    #[test]
    fn autofit_covers_the_scene() {
        let check = |min: [f32; 3], max: [f32; 3], cvar_spacing: f32| {
            let bounds = Aabb::from_min_max(glam::Vec3::from(min), glam::Vec3::from(max));
            let (origin, dims, spacing) = fit_grid(bounds, cvar_spacing);
            for a in 0..3 {
                assert!(
                    (1..=MAX_DIM).contains(&dims[a]),
                    "dims {dims:?} outside 1..=32 for bounds {min:?}..{max:?}"
                );
                let min_a = origin[a];
                let max_a = origin[a] + dims[a] as f32 * spacing;
                assert!(
                    min_a <= min[a] + 1e-3 && max_a >= max[a] - 1e-3,
                    "grid {origin:?}..{:?} does not cover {min:?}..{max:?}",
                    origin.map(|o| o + dims[a] as f32 * spacing)
                );
            }
            (origin, dims, spacing)
        };

        // Cornell-tuned room at the tuned cvars: the spacing cvar applies
        // untouched and the grid hugs the room.
        let (origin, dims, spacing) = check([-2.7, -2.7, 0.3], [2.7, 2.7, 5.4], 0.45);
        assert_eq!(spacing, 0.45);
        for a in 0..3 {
            assert!((dims[a] as f32 * spacing - 5.85).abs() < 0.5);
            assert!((origin[a] - ([-2.925, -2.925, 0.075][a])).abs() < 1e-4);
        }

        // Bistro-scale street: at 0.45 the widest axis needs far more
        // than 32 probes, so the fit widens the spacing just enough for
        // 32 probes to cover it — never truncating the scene.
        let (origin, dims, spacing) = check([-15.0, -9.0, 0.0], [22.0, 14.0, 19.0], 0.45);
        let widest = 37.0f32;
        assert!(
            (spacing - widest / (MAX_DIM - 1) as f32).abs() < 1e-4,
            "spacing {spacing} is not the clamp-widened density"
        );
        assert!(dims[0] == MAX_DIM, "widest axis saturates the clamp");
        for a in 0..3 {
            assert!(
                origin[a] + dims[a] as f32 * spacing >= [22.0, 14.0, 19.0][a] - 1e-3,
                "clamped grid lost coverage on axis {a}"
            );
        }

        // Degenerate inputs: a flat slab and a single point still get a
        // valid, covering grid at the cvar spacing.
        check([-1.0, 0.0, 0.0], [1.0, 0.0, 2.0], 0.45);
        check([3.0, 4.0, 5.0], [3.0, 4.0, 5.0], 0.45);
        let (_, flat_dims, _) = check([-1.0, 0.0, 0.0], [1.0, 0.0, 2.0], 0.45);
        assert_eq!(flat_dims[1], 1, "zero-extent axis gets one probe row");
    }
}

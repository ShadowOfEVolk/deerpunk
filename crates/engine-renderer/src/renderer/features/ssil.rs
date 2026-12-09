//! Screen-space indirect lighting with visibility bitmask (`r_ssil 1`):
//! stochastic one-bounce GI for the primary camera, ported from
//! eugenehp/solis_3d (MIT OR Apache-2.0) after the paper "Screen Space
//! Indirect Lighting with Visibility Bitmask" (Therrien, Levesque, Gilet
//! 2023, https://arxiv.org/abs/2301.11376).
//!
//! Frame flow (three encode calls, primary camera only):
//!
//! 1. `ssil_trace` (compute, after the mesh pass): eight azimuthal slices
//!    around the direction to the camera march eight exponentially-spaced
//!    samples each across the lit HDR frame, rebuilding their camera-relative
//!    world positions from the depth buffer. A 32-bit sector bitmask per
//!    slice marks the hemisphere directions nearer hits already claim, so
//!    every direction's light comes from its closest visible emitter. The
//!    output is the indirect radiance hitting the receiver (rgb) plus the
//!    visible fraction of the swept sectors (a), published through the
//!    frame's `res.ssil` slot.
//! 2. `ssil_apply` (fullscreen, additive into the HDR target right after the
//!    trace): adds `radiance * albedo * intensity` to the HDR, so bloom and
//!    the exposure probe meter the lit frame WITH the indirect light.
//! 3. `ssil_debug` (post phase, `r_ssil_debug`): the tonemap slot draws the
//!    trace's output raw — radiance, sector visibility or ray distance.
//!
//! AO is the engine's separate `r_ao` pass (`features/ao.rs`): SSIL never
//! modulates the direct light and its visibility is only a debug value.
//!
//! The trace runs in camera-relative world space (Z-up): positions rebuild
//! through the mesh-clip matrix (`clip = view_proj * (world_pos -
//! camera_pos)`), and receiver/emitter normals come straight from the
//! G-buffer — no view transform anywhere. `r_gbuffer 1` is required (the
//! passes skip otherwise: without the G-buffer there is no albedo to
//! multiply and no true normals). With `r_ssil 0` every pass skips before
//! encoding: the frame is byte-identical to the feature being absent.
//!
//! The textures are one set for the frame, not ringed: passes of consecutive
//! frames run in submission order on the one queue, and the result is
//! written and read within the same frame. Only the uniforms are ringed,
//! like every `queue.write_buffer` target.

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::{FRAME_RING_SLOTS, Renderer, per_slot};

/// `gpu_scene/ssil_trace.wgsl`, embedded for the pipeline and the parse test.
pub(crate) const SSIL_TRACE_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/gpu_scene/ssil_trace.wgsl");
/// `gpu_scene/ssil_denoise.wgsl`, the edge-aware radiance blur.
pub(crate) const SSIL_DENOISE_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/gpu_scene/ssil_denoise.wgsl");
/// `ssil_apply.wgsl`, the additive composite.
pub(crate) const SSIL_APPLY_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/ssil_apply.wgsl");
/// `ssil_debug.wgsl`, the tonemap-slot inspection view.
pub(crate) const SSIL_DEBUG_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/ssil_debug.wgsl");

/// Sample radius in world units (the shader's `u.settings.z`). Matches the
/// reference's `SAMPLE_RADIUS = 8.0` scale intent: the Cornell box's lit
/// upper walls sit 4-5 m from the box faces it must tint, so a shorter
/// radius never reaches the emitters. Not a cvar: the intensity cvar tunes
/// brightness, this tunes reach.
pub(crate) const DEFAULT_RADIUS: f32 = 6.0;
/// Default intensity. solis_3d's 0.6 assumes Bevy's brighter light units;
/// the engine's scenes render an order of magnitude dimmer, so the default
/// is calibrated on the Cornell-box night read (the acceptance case) and
/// stays sane on the bistro's sunlit scale.
pub(crate) const DEFAULT_INTENSITY: f32 = 6.0;
/// Default occluder thickness: solis_3d's `thickness` default, world units.
pub(crate) const DEFAULT_THICKNESS: f32 = 0.5;
/// Default indirect resolution scale (full res; `r_ssil_scale` tunes it).
pub(crate) const DEFAULT_SCALE: f32 = 1.0;

/// Debug-view modes of `r_ssil_debug` (the WGSL mirrors the values).
pub(crate) const DEBUG_RAY_DIST: u32 = 3;

/// Mirrors `SsilTraceUniform` of `gpu_scene/ssil_trace.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SsilTraceUniform {
    /// Scene target size in texels and its reciprocal (the trace dispatches
    /// at a possibly scaled size; scene texels are addressed through uv).
    pub viewport: [f32; 4],
    /// x = composite-side intensity (unused here), y = occluder thickness,
    /// z = sample radius, w = unused.
    pub settings: [f32; 4],
    /// The mesh-clip matrix: `clip = proj * (world_pos - camera_pos)`.
    pub proj: [[f32; 4]; 4],
    /// Its inverse: clip → camera-relative world space.
    pub inv_proj: [[f32; 4]; 4],
}
const _: () = assert!(size_of::<SsilTraceUniform>() == 160);

impl SsilTraceUniform {
    fn new(
        view_proj: [[f32; 4]; 4],
        inv_view_proj: [[f32; 4]; 4],
        width: u32,
        height: u32,
        thickness: f32,
        radius: f32,
    ) -> Self {
        let w = width.max(1) as f32;
        let h = height.max(1) as f32;
        Self {
            viewport: [w, h, 1.0 / w, 1.0 / h],
            settings: [0.0, thickness, radius, 0.0],
            proj: view_proj,
            inv_proj: inv_view_proj,
        }
    }
}

/// Mirrors `SsilApplyUniform` of `ssil_apply.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SsilApplyUniform {
    /// Destination (scene) size in pixels.
    screen: [f32; 2],
    /// `r_ssil_intensity`.
    intensity: f32,
    _pad: f32,
}
const _: () = assert!(size_of::<SsilApplyUniform>() == 16);

/// Mirrors `SsilDebugUniform` of `ssil_debug.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SsilDebugUniform {
    /// Destination size in pixels (output-sized; the trace target upscales).
    screen: [f32; 2],
    /// 1 = radiance, 2 = visibility, 3 = ray distance.
    mode: u32,
    /// Sample radius the ray distances normalize by.
    radius: f32,
}
const _: () = assert!(size_of::<SsilDebugUniform>() == 16);

/// The frame's trace targets at the scaled size; recreated when that size
/// changes.
struct SsilTargets {
    /// Raw traced radiance (rgb) + sector visibility (a), `Rgba16Float`.
    _raw: wgpu::Texture,
    /// Write-only view for the trace dispatch.
    raw_write_view: wgpu::TextureView,
    /// Sample view for the denoiser.
    raw_sample_view: wgpu::TextureView,
    /// Denoised radiance — what the composite and the debug view read.
    _denoised: wgpu::Texture,
    denoised_write_view: wgpu::TextureView,
    denoised_sample_view: wgpu::TextureView,
    /// Farthest contributing ray distance, `R32Float` (debug view).
    _ray_dist: wgpu::Texture,
    ray_dist_write_view: wgpu::TextureView,
    ray_dist_sample_view: wgpu::TextureView,
    width: u32,
    height: u32,
}

impl SsilTargets {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let raw = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_scene_ssil_raw"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let raw_write_view = raw.create_view(&wgpu::TextureViewDescriptor {
            label: Some("gpu_scene_ssil_raw_write"),
            usage: Some(wgpu::TextureUsages::STORAGE_BINDING),
            ..Default::default()
        });
        let raw_sample_view = raw.create_view(&wgpu::TextureViewDescriptor {
            label: Some("gpu_scene_ssil_raw_sample"),
            ..Default::default()
        });
        let denoised = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_scene_ssil"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let denoised_write_view = denoised.create_view(&wgpu::TextureViewDescriptor {
            label: Some("gpu_scene_ssil_write"),
            usage: Some(wgpu::TextureUsages::STORAGE_BINDING),
            ..Default::default()
        });
        let denoised_sample_view = denoised.create_view(&wgpu::TextureViewDescriptor {
            label: Some("gpu_scene_ssil_sample"),
            ..Default::default()
        });
        let ray_dist = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_scene_ssil_ray_dist"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let ray_dist_write_view = ray_dist.create_view(&wgpu::TextureViewDescriptor {
            label: Some("gpu_scene_ssil_ray_dist_write"),
            usage: Some(wgpu::TextureUsages::STORAGE_BINDING),
            ..Default::default()
        });
        let ray_dist_sample_view = ray_dist.create_view(&wgpu::TextureViewDescriptor {
            label: Some("gpu_scene_ssil_ray_dist_sample"),
            ..Default::default()
        });
        Self {
            _raw: raw,
            raw_write_view,
            raw_sample_view,
            _denoised: denoised,
            denoised_write_view,
            denoised_sample_view,
            _ray_dist: ray_dist,
            ray_dist_write_view,
            ray_dist_sample_view,
            width,
            height,
        }
    }
}

/// The trace + denoise compute pipelines and their bind group layouts; the
/// composite and debug render pipelines build lazily per target format (like
/// the other debug views — the format is only known on the first frame).
struct SsilPipelines {
    trace: wgpu::ComputePipeline,
    layout_trace: wgpu::BindGroupLayout,
    denoise: wgpu::ComputePipeline,
    layout_denoise: wgpu::BindGroupLayout,
    layout_apply: wgpu::BindGroupLayout,
    layout_debug: wgpu::BindGroupLayout,
}

impl SsilPipelines {
    fn new(device: &wgpu::Device) -> Self {
        let layout_trace = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_scene_ssil_trace_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            size_of::<SsilTraceUniform>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let trace_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_scene_ssil_trace"),
            source: wgpu::ShaderSource::Wgsl(SSIL_TRACE_WGSL.into()),
        });
        let trace_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_scene_ssil_trace_pipeline_layout"),
            bind_group_layouts: &[Some(&layout_trace)],
            immediate_size: 0,
        });
        let trace = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu_scene_ssil_trace"),
            layout: Some(&trace_layout),
            module: &trace_module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let layout_denoise = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_scene_ssil_denoise_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                // The trace's uniform buffer, shared (the shader reads only
                // `viewport` and `inv_proj` of it).
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            size_of::<SsilTraceUniform>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });
        let denoise_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_scene_ssil_denoise"),
            source: wgpu::ShaderSource::Wgsl(SSIL_DENOISE_WGSL.into()),
        });
        let denoise_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_scene_ssil_denoise_pipeline_layout"),
            bind_group_layouts: &[Some(&layout_denoise)],
            immediate_size: 0,
        });
        let denoise = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu_scene_ssil_denoise"),
            layout: Some(&denoise_layout),
            module: &denoise_module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let layout_apply = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssil apply bg layout"),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            size_of::<SsilApplyUniform>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });

        let layout_debug = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssil debug bg layout"),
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
                // `R32Float` is not filterable; the debug view reads it with
                // `textureLoad`.
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            size_of::<SsilDebugUniform>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });

        Self {
            trace,
            layout_trace,
            denoise,
            layout_denoise,
            layout_apply,
            layout_debug,
        }
    }
}

/// A fullscreen render pipeline (`ssil_apply.wgsl` / `ssil_debug.wgsl`) for
/// one target format; rebuilt when the format changes.
struct FullscreenPipeline {
    pipeline: Option<wgpu::RenderPipeline>,
    pipeline_format: Option<wgpu::TextureFormat>,
    /// Additive blending (the composite) or replace (the debug view).
    blend: Option<wgpu::BlendState>,
}

impl FullscreenPipeline {
    fn new(blend: Option<wgpu::BlendState>) -> Self {
        Self {
            pipeline: None,
            pipeline_format: None,
            blend,
        }
    }

    fn ensure(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        wgsl: &'static str,
        format: wgpu::TextureFormat,
    ) {
        if self.pipeline.is_some() && self.pipeline_format == Some(format) {
            return;
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ssil fullscreen shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ssil fullscreen pipeline layout"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        self.pipeline = Some(
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("ssil fullscreen pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: self.blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            }),
        );
        self.pipeline_format = Some(format);
    }
}

/// Screen-space indirect lighting state and resources of one renderer.
pub(crate) struct Ssilvb {
    /// `r_ssil`.
    enabled: bool,
    /// `r_ssil_intensity`.
    intensity: f32,
    /// `r_ssil_thickness`, world units.
    thickness: f32,
    /// `r_ssil_scale`, clamped 0.25..=1.0 on use.
    scale: f32,
    /// `r_ssil_debug` (0 off, else the WGSL's mode).
    debug_mode: u32,
    targets: Option<SsilTargets>,
    /// Per frame-ring slot: the trace uniform.
    uniform_bufs: [wgpu::Buffer; FRAME_RING_SLOTS],
    /// Per ring slot: the composite uniform.
    apply_uniform_bufs: [wgpu::Buffer; FRAME_RING_SLOTS],
    /// Per ring slot: the debug-view uniform.
    debug_uniform_bufs: [wgpu::Buffer; FRAME_RING_SLOTS],
    pipelines: SsilPipelines,
    linear_sampler: wgpu::Sampler,
    apply_pipeline: FullscreenPipeline,
    debug_pipeline: FullscreenPipeline,
}

impl Ssilvb {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let make_uniform = |slot: usize, label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{label} {slot}")),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ssil linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            enabled: false,
            intensity: DEFAULT_INTENSITY,
            thickness: DEFAULT_THICKNESS,
            scale: DEFAULT_SCALE,
            debug_mode: 0,
            targets: None,
            uniform_bufs: per_slot(|slot| {
                make_uniform(
                    slot,
                    "gpu_scene_ssil uniform",
                    size_of::<SsilTraceUniform>() as u64,
                )
            }),
            apply_uniform_bufs: per_slot(|slot| {
                make_uniform(
                    slot,
                    "ssil apply uniform",
                    size_of::<SsilApplyUniform>() as u64,
                )
            }),
            debug_uniform_bufs: per_slot(|slot| {
                make_uniform(
                    slot,
                    "ssil debug uniform",
                    size_of::<SsilDebugUniform>() as u64,
                )
            }),
            pipelines: SsilPipelines::new(device),
            linear_sampler,
            apply_pipeline: FullscreenPipeline::new(Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            })),
            debug_pipeline: FullscreenPipeline::new(None),
        }
    }

    /// `r_ssil` — screen-space indirect lighting on/off.
    fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
    }

    /// `r_ssil_intensity` — indirect strength multiplier.
    fn set_intensity(&mut self, intensity: f32) {
        self.intensity = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            DEFAULT_INTENSITY
        };
    }

    /// `r_ssil_thickness` — occluder thickness in world units.
    fn set_thickness(&mut self, thickness: f32) {
        self.thickness = if thickness.is_finite() {
            thickness.max(0.0)
        } else {
            DEFAULT_THICKNESS
        };
    }

    /// `r_ssil_scale` — trace resolution as a fraction of the scene size.
    fn set_scale(&mut self, scale: f32) {
        self.scale = if scale.is_finite() {
            scale.clamp(0.25, 1.0)
        } else {
            DEFAULT_SCALE
        };
    }

    /// `r_ssil_debug` — tonemap-slot inspection view (0 off, clamped to the
    /// WGSL's modes).
    fn set_debug_mode(&mut self, mode: u32) {
        self.debug_mode = mode.min(DEBUG_RAY_DIST);
    }

    /// The trace dispatch size: the scene size scaled by `r_ssil_scale`,
    /// never above the scene itself, at least 1×1.
    fn dispatch_size(&self, scene_width: u32, scene_height: u32) -> (u32, u32) {
        let scaled =
            |scene: u32| ((scene as f32 * self.scale).round() as u32).clamp(1, scene.max(1));
        (scaled(scene_width), scaled(scene_height))
    }

    /// (Re)create the trace targets for a scaled size.
    fn ensure_targets(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if let Some(targets) = &self.targets {
            if targets.width == width && targets.height == height {
                return;
            }
        }
        self.targets = Some(SsilTargets::new(device, width, height));
    }
}

impl Renderer {
    /// Frame-graph pass `ssil_trace` (primary camera only, `r_ssil 1`): one
    /// compute dispatch over the scaled scene building the indirect radiance
    /// from the lit HDR + depth + G-buffer normals; the output views are
    /// published into `res.ssil` for the composite and the debug view.
    fn ssil_trace_pass(&mut self, ctx: &mut FrameCtx<'_>, enc: &mut PassEncoder<'_>) {
        let (scene_w, scene_h) = self.scene_size();
        let ring = self.frame_ring();
        let depth = ctx
            .res
            .depth
            .as_ref()
            .expect("depth provider prepare must run before the SSIL trace")
            .sample_view
            .clone();
        let gbuffer_normal = ctx
            .res
            .gbuffer
            .as_ref()
            .expect("the SSIL trace is gated on the frame's G-buffer slot")
            .normal
            .clone();
        let lit_hdr = self
            .hdr
            .view
            .as_ref()
            .expect("HDR texture not initialized")
            .clone();
        let Renderer { gpu, ssil, .. } = self;
        let (out_w, out_h) = ssil.dispatch_size(scene_w, scene_h);
        ssil.ensure_targets(&gpu.device, out_w, out_h);
        let targets = ssil.targets.as_ref().expect("ensured above");

        let uniform = SsilTraceUniform::new(
            ctx.snapshot.view_proj,
            ctx.snapshot.inv_view_proj,
            scene_w,
            scene_h,
            ssil.thickness,
            DEFAULT_RADIUS,
        );
        gpu.queue
            .write_buffer(&ssil.uniform_bufs[ring], 0, bytemuck::bytes_of(&uniform));
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_scene_ssil_trace_bg"),
            layout: &ssil.pipelines.layout_trace,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&lit_hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&gbuffer_normal),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&targets.raw_write_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&targets.ray_dist_write_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ssil.uniform_bufs[ring].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&ssil.linear_sampler),
                },
            ],
        });

        // Workgroups of 8x8 invocations over the scaled output.
        let groups = |pixels: u32| pixels.div_ceil(8);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gpu_scene_ssil_trace"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ssil.pipelines.trace);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups(out_w), groups(out_h), 1);
        drop(pass);
    }

    /// Frame-graph pass `ssil_denoise` (primary camera only): the edge-aware
    /// 3x3 blur over the raw traced radiance, depth-gated like the AO
    /// denoiser; publishes the denoised views into `res.ssil` for the
    /// composite and the debug view.
    fn ssil_denoise_pass(&mut self, ctx: &mut FrameCtx<'_>, enc: &mut PassEncoder<'_>) {
        let (scene_w, scene_h) = self.scene_size();
        let ring = self.frame_ring();
        let depth = ctx
            .res
            .depth
            .as_ref()
            .expect("depth provider prepare must run before the SSIL denoise")
            .sample_view
            .clone();
        let Renderer { gpu, ssil, .. } = self;
        let targets = ssil
            .targets
            .as_ref()
            .expect("the trace created the targets");
        let (out_w, out_h) = ssil.dispatch_size(scene_w, scene_h);

        // The trace's uniform buffer is shared verbatim (the denoiser reads
        // only `viewport` and `inv_proj`).
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_scene_ssil_denoise_bg"),
            layout: &ssil.pipelines.layout_denoise,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&targets.raw_sample_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&targets.denoised_write_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ssil.uniform_bufs[ring].as_entire_binding(),
                },
            ],
        });

        let groups = |pixels: u32| pixels.div_ceil(8);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gpu_scene_ssil_denoise"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ssil.pipelines.denoise);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups(out_w), groups(out_h), 1);
        drop(pass);

        ctx.res.ssil = Some(crate::frame::context::SsilSlot {
            indirect: targets.denoised_sample_view.clone(),
            ray_dist: targets.ray_dist_sample_view.clone(),
        });
    }

    /// Frame-graph pass `ssil_apply` (primary camera only): additive
    /// composite of `radiance * albedo * intensity` into the HDR target, so
    /// bloom and the exposure probe meter the indirect light.
    fn ssil_apply_pass(&mut self, ctx: &mut FrameCtx<'_>, enc: &mut PassEncoder<'_>) {
        let (scene_w, scene_h) = self.scene_size();
        let slot = ctx
            .res
            .ssil
            .as_ref()
            .expect("the composite is gated on the frame's trace slot");
        let gbuffer_albedo = ctx
            .res
            .gbuffer
            .as_ref()
            .expect("the composite is gated on the frame's G-buffer slot")
            .albedo
            .clone();
        let hdr_view = ctx.hdr_view;
        let ring = self.frame_ring();
        let Renderer { gpu, ssil, .. } = self;
        ssil.apply_pipeline.ensure(
            &gpu.device,
            &ssil.pipelines.layout_apply,
            SSIL_APPLY_WGSL,
            ctx.hdr_format,
        );
        let pipeline = ssil
            .apply_pipeline
            .pipeline
            .as_ref()
            .expect("pipeline ensured above")
            .clone();
        let uniform = SsilApplyUniform {
            screen: [scene_w as f32, scene_h as f32],
            intensity: ssil.intensity,
            _pad: 0.0,
        };
        gpu.queue.write_buffer(
            &ssil.apply_uniform_bufs[ring],
            0,
            bytemuck::bytes_of(&uniform),
        );
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ssil apply bg"),
            layout: &ssil.pipelines.layout_apply,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&slot.indirect),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&gbuffer_albedo),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&ssil.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ssil.apply_uniform_bufs[ring].as_entire_binding(),
                },
            ],
        });

        // Keep the lit HDR: the fragment's additive blend accumulates into it.
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ssil apply"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: hdr_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Frame-graph pass `ssil_debug` (post phase, `r_ssil_debug`): draw the
    /// trace's output into the tonemap's destination instead of the
    /// tonemapped scene (the LDR post chain still runs over it). Skipped
    /// when another debug view took the slot this frame — the tonemap then
    /// runs unchanged.
    fn ssil_debug_pass(
        &mut self,
        ctx: &mut FrameCtx<'_>,
        enc: &mut PassEncoder<'_>,
        dst_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
    ) {
        let slot = ctx
            .res
            .ssil
            .as_ref()
            .expect("the debug view is gated on the frame's trace slot");
        let mode = self.ssil.debug_mode;
        let ring = self.frame_ring();
        let Renderer { gpu, ssil, .. } = self;
        ssil.debug_pipeline.ensure(
            &gpu.device,
            &ssil.pipelines.layout_debug,
            SSIL_DEBUG_WGSL,
            format,
        );
        let pipeline = ssil
            .debug_pipeline
            .pipeline
            .as_ref()
            .expect("pipeline ensured above")
            .clone();
        let uniform = SsilDebugUniform {
            screen: [
                deerpunk_engine_common::frame::frame_width() as f32,
                deerpunk_engine_common::frame::frame_height() as f32,
            ],
            mode,
            radius: DEFAULT_RADIUS,
        };
        gpu.queue.write_buffer(
            &ssil.debug_uniform_bufs[ring],
            0,
            bytemuck::bytes_of(&uniform),
        );
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ssil debug bg"),
            layout: &ssil.pipelines.layout_debug,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&slot.indirect),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&slot.ray_dist),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&ssil.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ssil.debug_uniform_bufs[ring].as_entire_binding(),
                },
            ],
        });

        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ssil debug view"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_view,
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
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        // The tonemap skips: the debug view took its slot.
        ctx.res.tonemap_replaced = true;
        ctx.prof.tonemap_ui.chain_ms = ctx.lap.elapsed().as_secs_f32() * 1000.0;
    }

    /// `r_ssil` — screen-space indirect lighting with visibility bitmask.
    pub fn set_ssil(&mut self, on: bool) {
        self.ssil.set_enabled(on);
    }

    /// `r_ssil_intensity` — indirect strength multiplier.
    pub fn set_ssil_intensity(&mut self, intensity: f32) {
        self.ssil.set_intensity(intensity);
    }

    /// `r_ssil_thickness` — occluder thickness in world units.
    pub fn set_ssil_thickness(&mut self, thickness: f32) {
        self.ssil.set_thickness(thickness);
    }

    /// `r_ssil_scale` — trace resolution as a fraction of the scene size.
    pub fn set_ssil_scale(&mut self, scale: f32) {
        self.ssil.set_scale(scale);
    }

    /// `r_ssil_debug` — tonemap-slot inspection view mode.
    pub fn set_ssil_debug(&mut self, mode: u32) {
        self.ssil.set_debug_mode(mode);
    }
}

impl RenderFeature for Ssilvb {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::SSIL;

    fn enabled(pass: ForwardPass, r: &Renderer, ctx: &FrameCtx<'_>) -> bool {
        match pass {
            // The trace consumes the lit HDR + the depth this frame's prepass
            // wrote and the G-buffer normals+albedo — all primary-camera
            // artifacts of the geometry prepass. The denoise pass shares the
            // trace's preconditions (it runs over the trace's raw output).
            // DDGI (`r_ddgi 1`) estimates the same indirect light from the
            // probe grid, so both features never run together.
            ForwardPass::SsilTrace | ForwardPass::SsilDenoise => {
                r.ssil.enabled
                    && !r.ddgi.is_enabled()
                    && ctx.depth_prepass_ran
                    && ctx.res.gbuffer.is_some()
            }
            // The composite and the debug view only run over a denoised
            // output published this frame.
            ForwardPass::SsilApply => !r.ddgi.is_enabled() && ctx.res.ssil.is_some(),
            ForwardPass::SsilDebug => {
                r.ssil.debug_mode != 0
                    && ctx.res.ssil.is_some()
                    && ctx.surface_view.is_some()
                    && !ctx.res.tonemap_replaced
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
            ForwardPass::SsilTrace => r.ssil_trace_pass(ctx, enc),
            ForwardPass::SsilDenoise => r.ssil_denoise_pass(ctx, enc),
            ForwardPass::SsilApply => r.ssil_apply_pass(ctx, enc),
            ForwardPass::SsilDebug => {
                let Some((dst_view, format)) = r.post_tonemap_dst(ctx) else {
                    return;
                };
                r.ssil_debug_pass(ctx, enc, &dst_view, format);
            }
            _ => unreachable!("Ssilvb encodes only its declared passes"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssil_shaders_parse() {
        naga::front::wgsl::parse_str(SSIL_TRACE_WGSL).expect("parse ssil_trace.wgsl");
        naga::front::wgsl::parse_str(SSIL_DENOISE_WGSL).expect("parse ssil_denoise.wgsl");
        naga::front::wgsl::parse_str(SSIL_APPLY_WGSL).expect("parse ssil_apply.wgsl");
        naga::front::wgsl::parse_str(SSIL_DEBUG_WGSL).expect("parse ssil_debug.wgsl");
    }

    /// The trace shader's screen mapping: `uv → ndc → camera-relative world`
    /// must round-trip a world position through the engine's mesh-clip
    /// matrix, with the engine's texel convention (row 0 = the NDC top row).
    /// Simulates the WGSL math (WGSL `m * v` sums `column[j][i] * v[j]` with
    /// column-major arrays, exactly what the loop below does).
    #[test]
    fn trace_uniform_round_trips_scene_positions() {
        // Perspective camera at the origin, looking down +Y (Z-up), metric
        // near/far like the engine defaults.
        let proj = glam::Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 16.0 / 9.0, 0.05, 100.0);
        let view = glam::Mat4::look_at_rh(
            glam::Vec3::ZERO,
            glam::Vec3::new(0.0, 1.0, 0.0),
            glam::Vec3::Z,
        );
        let view_proj = (proj * view).to_cols_array_2d();
        let inv_view_proj = (proj * view).inverse().to_cols_array_2d();
        let u = SsilTraceUniform::new(view_proj, inv_view_proj, 1920, 1080, 0.5, DEFAULT_RADIUS);

        let mul = |m: &[[f32; 4]; 4], v: [f32; 4]| -> [f32; 4] {
            let mut out = [0.0f32; 4];
            for (i, o) in out.iter_mut().enumerate() {
                *o = m[0][i] * v[0] + m[1][i] * v[1] + m[2][i] * v[2] + m[3][i] * v[3];
            }
            out
        };
        // The shader's two mappings.
        let rel_to_uv = |rel: [f32; 3]| -> [f32; 2] {
            let clip = mul(&u.proj, [rel[0], rel[1], rel[2], 1.0]);
            let ndc = [clip[0] / clip[3], clip[1] / clip[3]];
            [0.5 + 0.5 * ndc[0], 0.5 - 0.5 * ndc[1]]
        };
        let uv_to_rel = |uv: [f32; 2], depth: f32| -> [f32; 3] {
            let ndc = [uv[0] * 2.0 - 1.0, 1.0 - 2.0 * uv[1], depth, 1.0];
            let p = mul(&u.inv_proj, ndc);
            [p[0] / p[3], p[1] / p[3], p[2] / p[3]]
        };

        // A point on the floor in front of the camera, and one at a corner.
        for rel in [[1.5, 4.0, -2.0], [-0.5, 2.0, 0.5], [3.0, 9.0, 1.0]] {
            let clip = mul(&view_proj, [rel[0], rel[1], rel[2], 1.0]);
            let depth = clip[2] / clip[3];
            assert!((0.0..1.0).contains(&depth), "depth {depth} out of 0..1");
            let uv = rel_to_uv(rel);
            let back = uv_to_rel(uv, depth);
            for k in 0..3 {
                assert!(
                    (back[k] - rel[k]).abs() < 1e-4,
                    "rel {rel:?} → uv {uv:?} → {back:?}"
                );
            }
        }
    }
}

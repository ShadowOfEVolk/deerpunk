//! Screen-space ambient occlusion (`r_ao 1`): Bevy's Visibility Bitmask AO,
//! a GTAO variant (paper: "Screen Space Indirect Lighting with Visibility
//! Bitmask", https://arxiv.org/abs/2301.11376), for the primary camera.
//!
//! Frame flow (one encode, primary camera only):
//!
//! 1. `depth_prepass` writes the opaque stream's depth.
//! 2. `ambient_occlusion` (this module) reads that depth: the pre-pass builds
//!    a mip chain of linear view-space distance, the AO pass sweeps a
//!    visibility bitmask per pixel, the denoise pass blurs the result
//!    edge-aware (3x3).
//! 3. `mesh` shades: shaders that include `internal://shaders/inc/ao.wgsl`
//!    read the result through the lights bind group (group 2 / binding 4)
//!    and multiply their ambient term with it.
//!
//! Normals come from the geometry prepass's G-buffer normal target when the
//! frame wrote one (`r_gbuffer 1`, `DEERPUNK_GBUFFER` shader variants);
//! everywhere else — background, or a depth-only prepass — the normal is
//! reconstructed from the depth buffer itself. The textures are one set for
//! the frame, not ringed: passes of consecutive frames run in submission
//! order on the one queue, and the result is written and read within the
//! same frame. Only the uniforms are ringed, like every
//! `queue.write_buffer` target.

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::{FRAME_RING_SLOTS, Renderer, per_slot};

/// `gpu_scene/ao_preprocess_depth.wgsl`, embedded for the pipeline and the
/// parse test.
pub(crate) const AO_PREPROCESS_WGSL: &str = include_str!(
    "../../../../engine-resource/assets/internal/shaders/gpu_scene/ao_preprocess_depth.wgsl"
);
/// `gpu_scene/ao_vbao.wgsl`.
pub(crate) const AO_VBAO_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/gpu_scene/ao_vbao.wgsl");
/// `gpu_scene/ao_denoise.wgsl`.
pub(crate) const AO_DENOISE_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/gpu_scene/ao_denoise.wgsl");

/// Levels of the linear-depth chain the AO pass samples: the default device
/// limit of storage textures per compute stage (Bevy has five).
const DEPTH_MIPS: u32 = 4;
/// Default occlusion radius, world units: Bevy's `ScreenSpaceAmbientOcclusion`
/// default (view-space metres).
pub(crate) const DEFAULT_RADIUS: f32 = 0.5 * 1.457;
/// Object thickness as a fraction of the radius — Bevy's two defaults (0.25
/// of 0.7285), tied together so a scene at another unit scale keeps the look.
const THICKNESS_OF_RADIUS: f32 = 0.25 / (0.5 * 1.457);
/// Distance the cleared depth maps to when the projection has no far plane,
/// and the cap otherwise: finite, and inside half-float range.
const FAR_DISTANCE: f32 = 3.0e4;

/// Mirrors `AoUniform` of the three `gpu_scene/ao_*.wgsl` files.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct AoUniform {
    /// Scene target size in texels and its reciprocal.
    pub viewport: [f32; 4],
    /// x = occlusion radius, y = object thickness, z/w = reciprocal of the
    /// linear distance at depth 0 / 1.
    pub settings: [f32; 4],
    /// x/y scale of the projection, z = the distance the cleared depth maps
    /// to (also the cap).
    pub proj: [f32; 4],
    /// The world→view rotation as the WGSL `mat3x3`'s three columns (each
    /// padded to a vec4): column i holds row i of the rotation, so a shader
    /// `world_to_view * world_normal` maps a world-space normal into the
    /// view space the depth chain addresses (see `new`).
    pub world_to_view: [[f32; 4]; 3],
}

impl AoUniform {
    /// The frame's uniform from the camera's mesh-clip matrix `view_proj`
    /// (`clip = view_proj * (world_pos - camera_pos)`) and its inverse.
    fn new(
        view_proj: [[f32; 4]; 4],
        inv_view_proj: [[f32; 4]; 4],
        width: u32,
        height: u32,
        radius: f32,
    ) -> Self {
        // Row i of the column-major matrix is (m[0][i], m[1][i], m[2][i]).
        // For `view_proj = proj * view_rotation` the first two are the
        // projection's x/y scale (times a unit axis) and the third lies
        // along the view axis.
        let row = |r: usize| glam::Vec3::new(view_proj[0][r], view_proj[1][r], view_proj[2][r]);
        let proj_x = row(0).length();
        let proj_y = row(1).length();
        let axis = row(2).normalize_or_zero();

        // The world→view rotation: rows 0/1 of `view_proj` are the view
        // rotation's rows 0/1 scaled by the (positive) projection x/y scales,
        // so normalizing recovers them exactly; a rotation's third row is
        // the cross of the first two (the raw row 2 carries the projection's
        // negative z scale, which normalization alone cannot fix).
        let rot_r0 = row(0).normalize_or_zero();
        let rot_r1 = row(1).normalize_or_zero();
        let rot_r2 = rot_r0.cross(rot_r1);

        // `1 / distance` is linear in depth, so two probes through the
        // inverse fix it: clip = (0, 0, depth, 1) gives p = col2 * depth +
        // col3, and the view-space distance of p.xyz / p.w is its component
        // along the view axis (either orientation: the probes sit on it).
        let col = |c: usize| glam::Vec4::from_array(inv_view_proj[c]);
        let reciprocal = |p: glam::Vec4| -> f32 {
            let distance = axis.dot(p.truncate()).abs() / p.w.abs();
            // A degenerate probe (zero, or NaN behind an endless projection)
            // maps to infinity.
            if !distance.is_finite() || distance <= 1e-6 {
                return 0.0;
            }
            (1.0 / distance).clamp(0.0, 1.0e6)
        };
        let near_reciprocal = reciprocal(col(3));
        let far_reciprocal = reciprocal(col(2) + col(3));
        let far = if far_reciprocal > 1e-12 {
            (1.0 / far_reciprocal).clamp(1.0, FAR_DISTANCE)
        } else {
            FAR_DISTANCE
        };

        let w = width.max(1) as f32;
        let h = height.max(1) as f32;
        Self {
            viewport: [w, h, 1.0 / w, 1.0 / h],
            settings: [
                radius,
                radius * THICKNESS_OF_RADIUS,
                near_reciprocal,
                far_reciprocal,
            ],
            proj: [proj_x, proj_y, far, 0.0],
            // WGSL matrix columns = the rotation's rows, so `mat * normal`
            // dots each row with the normal (the math `R * n`).
            world_to_view: [
                [rot_r0.x, rot_r0.y, rot_r0.z, 0.0],
                [rot_r1.x, rot_r1.y, rot_r1.z, 0.0],
                [rot_r2.x, rot_r2.y, rot_r2.z, 0.0],
            ],
        }
    }
}

/// The frame's AO targets, scene-sized; recreated when that size changes.
struct AoTargets {
    /// Linear-distance mip chain (`Rgba16Float`, `DEPTH_MIPS` levels; the
    /// smallest filterable float format with storage writes), sampled whole
    /// by the AO pass.
    _depth_mips: wgpu::Texture,
    depth_sample_view: wgpu::TextureView,
    /// One write view per level for the pre-pass.
    depth_level_views: [wgpu::TextureView; DEPTH_MIPS as usize],
    /// Visibility straight out of the AO pass, read by the denoiser.
    _noisy: wgpu::Texture,
    noisy_view: wgpu::TextureView,
    /// Neighbour depth differences of the AO pass, read by the denoiser.
    _edges: wgpu::Texture,
    edges_view: wgpu::TextureView,
    /// Denoised visibility: what the lights bind group reads.
    _result: wgpu::Texture,
    /// Write-only view of the result for the denoiser.
    result_write_view: wgpu::TextureView,
    /// Sample view of the result for the lights bind group.
    result_view: wgpu::TextureView,
    width: u32,
    height: u32,
}

impl AoTargets {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let make = |label: &str, format: wgpu::TextureFormat, mips: u32| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: extent,
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            })
        };
        let depth_mips = make(
            "gpu_scene_ao_depth",
            wgpu::TextureFormat::Rgba16Float,
            DEPTH_MIPS,
        );
        let depth_sample_view = depth_mips.create_view(&wgpu::TextureViewDescriptor {
            label: Some("gpu_scene_ao_depth_sample"),
            ..Default::default()
        });
        let depth_level_views = std::array::from_fn(|level| {
            depth_mips.create_view(&wgpu::TextureViewDescriptor {
                label: Some("gpu_scene_ao_depth_level"),
                format: Some(wgpu::TextureFormat::Rgba16Float),
                dimension: Some(wgpu::TextureViewDimension::D2),
                usage: Some(wgpu::TextureUsages::STORAGE_BINDING),
                aspect: wgpu::TextureAspect::All,
                base_mip_level: level as u32,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: None,
            })
        });
        let noisy = make("gpu_scene_ao_noisy", wgpu::TextureFormat::R32Float, 1);
        let noisy_view = noisy.create_view(&wgpu::TextureViewDescriptor {
            label: Some("gpu_scene_ao_noisy_sample"),
            ..Default::default()
        });
        let edges = make("gpu_scene_ao_edges", wgpu::TextureFormat::R32Uint, 1);
        let edges_view = edges.create_view(&wgpu::TextureViewDescriptor {
            label: Some("gpu_scene_ao_edges_sample"),
            ..Default::default()
        });
        let result = make("gpu_scene_ao", wgpu::TextureFormat::R32Float, 1);
        let result_write_view = result.create_view(&wgpu::TextureViewDescriptor {
            label: Some("gpu_scene_ao_write"),
            usage: Some(wgpu::TextureUsages::STORAGE_BINDING),
            ..Default::default()
        });
        let result_view = result.create_view(&wgpu::TextureViewDescriptor {
            label: Some("gpu_scene_ao_sample"),
            ..Default::default()
        });
        Self {
            _depth_mips: depth_mips,
            depth_sample_view,
            depth_level_views,
            _noisy: noisy,
            noisy_view,
            _edges: edges,
            edges_view,
            _result: result,
            result_write_view,
            result_view,
            width,
            height,
        }
    }
}

/// The three compute pipelines and their bind group layouts.
struct AoPipelines {
    preprocess: wgpu::ComputePipeline,
    layout_preprocess: wgpu::BindGroupLayout,
    vbao: wgpu::ComputePipeline,
    layout_vbao: wgpu::BindGroupLayout,
    denoise: wgpu::ComputePipeline,
    layout_denoise: wgpu::BindGroupLayout,
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<AoUniform>() as u64),
        },
        count: None,
    }
}

fn sampler_entry(binding: u32, ty: wgpu::SamplerBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(ty),
        count: None,
    }
}

impl AoPipelines {
    fn new(device: &wgpu::Device) -> Self {
        let module = |label: &str, source: &'static str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let pipeline = |label: &str,
                        layout: &wgpu::BindGroupLayout,
                        module: &wgpu::ShaderModule| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };

        // Depth → the four levels of the chain, plus the uniform and the
        // gather's point sampler.
        let layout_preprocess = layout(
            "gpu_scene_ao_preprocess_layout",
            &[
                texture_entry(0, wgpu::TextureSampleType::Depth),
                storage_entry(1, wgpu::TextureFormat::Rgba16Float),
                storage_entry(2, wgpu::TextureFormat::Rgba16Float),
                storage_entry(3, wgpu::TextureFormat::Rgba16Float),
                storage_entry(4, wgpu::TextureFormat::Rgba16Float),
                uniform_entry(6),
                sampler_entry(7, wgpu::SamplerBindingType::Filtering),
            ],
        );
        let preprocess_module = module("gpu_scene_ao_preprocess", AO_PREPROCESS_WGSL);
        let preprocess = pipeline(
            "gpu_scene_ao_preprocess",
            &layout_preprocess,
            &preprocess_module,
        );

        // Chain + noise → noisy visibility and the neighbour differences.
        // Binding 7 is the geometry prepass's world-normal target; a zero
        // texel (no G-buffer shader, or no prepass this frame — the 1x1
        // stand-in) keeps the depth-reconstructed normal.
        let layout_vbao = layout(
            "gpu_scene_ao_vbao_layout",
            &[
                texture_entry(0, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(1, wgpu::TextureSampleType::Uint),
                storage_entry(2, wgpu::TextureFormat::R32Float),
                storage_entry(3, wgpu::TextureFormat::R32Uint),
                uniform_entry(4),
                sampler_entry(5, wgpu::SamplerBindingType::Filtering),
                sampler_entry(6, wgpu::SamplerBindingType::Filtering),
                texture_entry(7, wgpu::TextureSampleType::Float { filterable: true }),
            ],
        );
        let vbao_module = module("gpu_scene_ao_vbao", AO_VBAO_WGSL);
        let vbao = pipeline("gpu_scene_ao_vbao", &layout_vbao, &vbao_module);

        // Noisy visibility + differences → denoised visibility. The gathers
        // read a float and an integer texture through the one sampler, so it
        // must not filter.
        let layout_denoise = layout(
            "gpu_scene_ao_denoise_layout",
            &[
                texture_entry(0, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(1, wgpu::TextureSampleType::Uint),
                storage_entry(2, wgpu::TextureFormat::R32Float),
                uniform_entry(3),
                sampler_entry(4, wgpu::SamplerBindingType::NonFiltering),
            ],
        );
        let denoise_module = module("gpu_scene_ao_denoise", AO_DENOISE_WGSL);
        let denoise = pipeline("gpu_scene_ao_denoise", &layout_denoise, &denoise_module);

        Self {
            preprocess,
            layout_preprocess,
            vbao,
            layout_vbao,
            denoise,
            layout_denoise,
        }
    }
}

/// Hilbert index of a texel of a 64x64 square: neighbouring indices sit close
/// together, which spreads the AO pass's per-pixel noise evenly.
/// Ported from Bevy (`crates/bevy_pbr/src/ssao/mod.rs`), after
/// https://www.shadertoy.com/view/3tB3z3.
fn hilbert_index(mut x: u16, mut y: u16) -> u16 {
    const WIDTH: u16 = 64;
    let mut index = 0u16;
    let mut level = WIDTH / 2;
    while level > 0 {
        let region_x = u16::from(x & level > 0);
        let region_y = u16::from(y & level > 0);
        index += level * level * ((3 * region_x) ^ region_y);
        if region_y == 0 {
            if region_x == 1 {
                x = WIDTH - 1 - x;
                y = WIDTH - 1 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        level /= 2;
    }
    index
}

/// Screen-space ambient occlusion state and resources of one renderer.
pub(crate) struct AmbientOcclusion {
    /// `r_ao`.
    enabled: bool,
    /// `r_ao_radius`, world units.
    radius: f32,
    /// Bumped whenever the texture the lights bind groups read changes
    /// identity (the flag flipped or the targets were recreated); the lights
    /// bind groups cache it.
    generation: u64,
    targets: Option<AoTargets>,
    /// Per frame-ring slot: the frame's uniform.
    uniform_bufs: [wgpu::Buffer; FRAME_RING_SLOTS],
    /// Per ring slot, for the current targets: the denoise bind group (the
    /// pre-pass and AO groups bind this frame's depth ring slot / G-buffer
    /// normal target and are built per frame).
    denoise_bgs: [Option<wgpu::BindGroup>; FRAME_RING_SLOTS],
    pipelines: AoPipelines,
    hilbert_lut: wgpu::TextureView,
    point_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,
    /// 1×1 zero `GBUFFER_FORMAT` view bound at the AO pass's normal input
    /// while no geometry prepass ran this frame: its single zero texel keeps
    /// every pixel on the depth-reconstructed normal.
    gbuffer_off_view: wgpu::TextureView,
}

impl AmbientOcclusion {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let make_sampler = |label: &str, filter: wgpu::FilterMode| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: filter,
                min_filter: filter,
                mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                ..Default::default()
            })
        };
        let point_sampler = make_sampler("gpu_scene_ao_point", wgpu::FilterMode::Nearest);
        let linear_sampler = make_sampler("gpu_scene_ao_linear", wgpu::FilterMode::Linear);

        let hilbert_lut = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_scene_ao_hilbert_lut"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let hilbert_lut_view = hilbert_lut.create_view(&wgpu::TextureViewDescriptor::default());
        let lut: Vec<u32> = (0..64)
            .flat_map(|y| (0..64).map(move |x| u32::from(hilbert_index(x, y))))
            .collect();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &hilbert_lut,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&lut),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * 64),
                rows_per_image: Some(64),
            },
            wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
        );

        let uniform_bufs = per_slot(|slot| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("gpu_scene_ao uniform {slot}")),
                size: std::mem::size_of::<AoUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        // 1×1 zero stand-in for the G-buffer normal target (`r_gbuffer 0`,
        // or a frame whose prepass did not run): textureLoad reads 0,0,0 —
        // the "no G-buffer normal here" marker the pass falls back from.
        let gbuffer_off = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_scene_ao_gbuffer_off"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::renderer::GBUFFER_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        Self {
            enabled: false,
            radius: DEFAULT_RADIUS,
            generation: 0,
            targets: None,
            uniform_bufs,
            denoise_bgs: std::array::from_fn(|_| None),
            pipelines: AoPipelines::new(device),
            hilbert_lut: hilbert_lut_view,
            point_sampler,
            linear_sampler,
            gbuffer_off_view: gbuffer_off.create_view(&wgpu::TextureViewDescriptor::default()),
        }
    }

    /// `r_ao` — screen-space ambient occlusion on/off. Engine default is
    /// off: a gamedir opts in by including `internal://shaders/inc/ao.wgsl`
    /// in its lit shaders *and* setting `r_ao 1`.
    fn set_enabled(&mut self, on: bool) {
        if self.enabled != on {
            self.enabled = on;
            self.generation += 1;
        }
    }

    /// `r_ao_radius` — maximum sample distance in world units.
    fn set_radius(&mut self, radius: f32) {
        let radius = if radius.is_finite() {
            radius
        } else {
            DEFAULT_RADIUS
        };
        self.radius = radius.max(0.01);
    }

    /// Identity of the texture the lights bind groups read (see the field).
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    /// The denoised visibility while enabled, for the lights bind groups.
    pub(crate) fn result_view(&self) -> Option<&wgpu::TextureView> {
        if !self.enabled {
            return None;
        }
        self.targets.as_ref().map(|t| &t.result_view)
    }

    /// (Re)create the targets for a scene size; a new size is a new texture
    /// identity, so the lights bind groups and the cached pass bind groups
    /// follow.
    fn ensure_targets(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if let Some(targets) = &self.targets {
            if targets.width == width && targets.height == height {
                return;
            }
        }
        self.targets = Some(AoTargets::new(device, width, height));
        self.denoise_bgs = std::array::from_fn(|_| None);
        self.generation += 1;
    }
}

impl Renderer {
    /// Frame-graph pass `ambient_occlusion` (primary camera only, `r_ao 1`):
    /// linear-depth chain, visibility bitmasks, denoise — three compute
    /// dispatches over the depth the prepass just wrote, before the mesh
    /// pass reads the result.
    /// Frame-graph pass `ambient_occlusion` (primary camera only, `r_ao 1`):
    /// linear-depth chain, visibility bitmasks, denoise — three compute
    /// dispatches over the depth the prepass just wrote, before the mesh
    /// pass reads the result. The depth sample view and the G-buffer normal
    /// come from the frame slots (provider / geometry prepass).
    fn ao_pass(&mut self, ctx: &mut FrameCtx<'_>, encoder: &mut PassEncoder<'_>) {
        let (width, height) = self.scene_size();
        // What this frame's depth prepass wrote (depth-as-texture view).
        let depth = ctx
            .res
            .depth
            .as_ref()
            .expect("depth provider prepare must run before the AO pass")
            .sample_view
            .clone();
        let ring = self.frame_ring();
        // The geometry prepass's normal target of this ring slot; without one
        // (`r_gbuffer 0`, or the prepass skipped) the 1×1 zero stand-in keeps
        // the pass on the depth-reconstructed normals.
        let gbuffer_normal = ctx.res.gbuffer.as_ref().map(|g| g.normal.clone());
        let Renderer { gpu, ao, .. } = self;
        ao.ensure_targets(&gpu.device, width, height);
        let targets = ao.targets.as_ref().expect("ensured above");
        let gbuffer_normal = gbuffer_normal.unwrap_or_else(|| ao.gbuffer_off_view.clone());

        let uniform = AoUniform::new(
            ctx.snapshot.view_proj,
            ctx.snapshot.inv_view_proj,
            width,
            height,
            ao.radius,
        );
        gpu.queue
            .write_buffer(&ao.uniform_bufs[ring], 0, bytemuck::bytes_of(&uniform));
        let uniform_buf = ao.uniform_bufs[ring].as_entire_binding();

        let device = &gpu.device;
        // The pre-pass binds the current depth ring slot's view: per frame.
        let mut entries: Vec<wgpu::BindGroupEntry> = Vec::with_capacity(8);
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&depth),
        });
        for (level, view) in targets.depth_level_views.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: 1 + level as u32,
                resource: wgpu::BindingResource::TextureView(view),
            });
        }
        entries.push(wgpu::BindGroupEntry {
            binding: 6,
            resource: uniform_buf.clone(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 7,
            resource: wgpu::BindingResource::Sampler(&ao.point_sampler),
        });
        let preprocess_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_scene_ao_preprocess_bg"),
            layout: &ao.pipelines.layout_preprocess,
            entries: &entries,
        });

        // The AO group binds this frame's ring slot at two inputs — the depth
        // chain and the G-buffer normal target (or the zero stand-in) — so
        // like the pre-pass group it is built per frame.
        let vbao_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_scene_ao_vbao_bg"),
            layout: &ao.pipelines.layout_vbao,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&targets.depth_sample_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&ao.hilbert_lut),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&targets.noisy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&targets.edges_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: uniform_buf.clone(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&ao.point_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&ao.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&gbuffer_normal),
                },
            ],
        });
        if ao.denoise_bgs[ring].is_none() {
            ao.denoise_bgs[ring] = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gpu_scene_ao_denoise_bg"),
                layout: &ao.pipelines.layout_denoise,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&targets.noisy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&targets.edges_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&targets.result_write_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: uniform_buf,
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&ao.point_sampler),
                    },
                ],
            }));
        }
        let denoise_bg = ao.denoise_bgs[ring].as_ref().expect("built above");

        // Workgroups of 8x8 invocations; the pre-pass copies a 2x2 block per
        // invocation.
        let groups = |pixels: u32, per_group: u32| pixels.div_ceil(per_group);
        let (pre_x, pre_y) = (groups(width, 16), groups(height, 16));
        let (x, y) = (groups(width, 8), groups(height, 8));

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpu_scene_ao_preprocess"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&ao.pipelines.preprocess);
            pass.set_bind_group(0, &preprocess_bg, &[]);
            pass.dispatch_workgroups(pre_x, pre_y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpu_scene_ao_vbao"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&ao.pipelines.vbao);
            pass.set_bind_group(0, &vbao_bg, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpu_scene_ao_denoise"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&ao.pipelines.denoise);
            pass.set_bind_group(0, denoise_bg, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
    }

    /// `r_ao` — screen-space ambient occlusion (see [`AmbientOcclusion`]).
    pub fn set_ao(&mut self, on: bool) {
        self.ao.set_enabled(on);
    }

    /// `r_ao_radius` — occlusion radius in world units.
    pub fn set_ao_radius(&mut self, radius: f32) {
        self.ao.set_radius(radius);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ao_shaders_parse() {
        naga::front::wgsl::parse_str(AO_PREPROCESS_WGSL).expect("parse ao_preprocess_depth.wgsl");
        naga::front::wgsl::parse_str(AO_VBAO_WGSL).expect("parse ao_vbao.wgsl");
        naga::front::wgsl::parse_str(AO_DENOISE_WGSL).expect("parse ao_denoise.wgsl");
    }

    #[test]
    fn hilbert_index_is_a_permutation_from_the_corner() {
        // The curve starts at the origin and visits every texel once.
        assert_eq!(hilbert_index(0, 0), 0);
        let mut seen = [false; 64 * 64];
        for y in 0..64 {
            for x in 0..64 {
                let index = usize::from(hilbert_index(x, y));
                assert!(!seen[index], "duplicate index {index} at ({x}, {y})");
                seen[index] = true;
            }
        }
    }

    #[test]
    fn uniform_recovers_the_projection_from_the_depth_range() {
        // A perspective camera (near 0.05, far 100, depth 0..1) looking
        // down -z from the origin: world space is the camera-relative space
        // the mesh-clip matrix works in.
        let proj = glam::Mat4::perspective_rh(1.0, 16.0 / 9.0, 0.05, 100.0);
        let view_proj = proj
            * glam::Mat4::look_at_rh(
                glam::Vec3::ZERO,
                glam::Vec3::new(0.0, 0.3, -1.0),
                glam::Vec3::Z,
            );
        let cols = view_proj.to_cols_array_2d();
        let u = AoUniform::new(
            cols,
            view_proj.inverse().to_cols_array_2d(),
            1920,
            1080,
            DEFAULT_RADIUS,
        );

        let p00 = proj.col(0).x;
        let p11 = proj.col(1).y;
        assert!((u.proj[0] - p00).abs() < 1e-5, "proj.x {}", u.proj[0]);
        assert!((u.proj[1] - p11).abs() < 1e-5, "proj.y {}", u.proj[1]);
        assert!((u.proj[2] - 100.0).abs() < 1e-2, "far {}", u.proj[2]);

        // `1 / distance = near_reciprocal + depth * (far_reciprocal - near_reciprocal)`
        // reaches the near plane at depth 0 and the far plane at depth 1.
        assert!((1.0 / u.settings[2] - 0.05).abs() < 1e-4);
        assert!((1.0 / u.settings[3] - 100.0).abs() < 0.05);
        assert!(
            (u.settings[1] - 0.25).abs() < 1e-3,
            "Bevy's default thickness"
        );
    }
}

impl RenderFeature for AmbientOcclusion {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::AO;

    fn enabled(_pass: ForwardPass, r: &Renderer, ctx: &FrameCtx<'_>) -> bool {
        // The AO texture is the primary camera's; it needs the depth (and,
        // when available, the G-buffer normals) this frame's prepass wrote.
        r.ao.enabled && ctx.depth_prepass_ran
    }

    fn encode(
        pass: ForwardPass,
        r: &mut Renderer,
        ctx: &mut FrameCtx<'_>,
        enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        debug_assert_eq!(pass, ForwardPass::AmbientOcclusion);
        r.ao_pass(ctx, enc);
    }
}

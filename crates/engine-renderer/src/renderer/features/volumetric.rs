//! Reduced-resolution HDR depth-clipped volumetric lighting (`r_volumetric_lighting 1`).
//!
//! Two passes per world-view camera (the primary frame and offscreen world
//! captures with their own depth; mesh-only overlay views are excluded),
//! after the mesh/SSIL phase, before the post phase — bloom and the exposure
//! probe meter the scattering:
//!
//! 1. `volume_trace` (compute, half scene resolution): for each reduced texel
//!    the camera ray is marched from the eye to the surface the full-resolution
//!    depth buffer holds. Static sources use radial depth, dynamic sources
//!    use staggered screen-space shadow taps. Sources are the
//!    snapshot's volume-only lights plus the dynamic spot/point lights
//!    (flashlight, flames), bounded to the [`MAX_LIGHTS`] nearest on the CPU.
//!    `rgb` is the scattering, `a` the opacity of the medium.
//!    World-space dust motes drift through the lit air (the trace shader's
//!    moving lattice, lit by the same in-scatter sum).
//! 2. `volume_apply` (fullscreen render, premultiplied HDR blend): a
//!    depth-aware bilinear upsample of the trace target — taps whose scene
//!    depth disagrees with the full-resolution depth are rejected, so
//!    foreground silhouettes stay sharp.
//!
//! With the cvar off, no live lights, or no depth prepass, both passes skip
//! before encoding: the frame is byte-identical to the feature being absent.

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::{per_slot, Renderer, FRAME_RING_SLOTS};
use crate::snapshot::RenderTarget;
use deerpunk_engine_common::components::LightFlags;

/// `gpu_scene/volume_trace.wgsl`, embedded for the pipeline and the parse test.
pub(crate) const VOLUME_TRACE_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/gpu_scene/volume_trace.wgsl");
/// `gpu_scene/volume_apply.wgsl`, the depth-aware additive upsample.
pub(crate) const VOLUME_APPLY_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/gpu_scene/volume_apply.wgsl");

/// Light slots uploaded per frame; the CPU keeps the nearest.
pub(crate) const MAX_LIGHTS: usize = 16;

/// Mirrors `Light` of `gpu_scene/volume_trace.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct VolumeLightGpu {
    /// Absolute world position (xyz), range (w).
    pub position_range: [f32; 4],
    /// Linear RGB (xyz), intensity (w).
    pub color_intensity: [f32; 4],
    /// World cone axis (xyz), outer half-angle cosine (w; -1 = point).
    pub direction_outer: [f32; 4],
    /// Inner cosine (x), volume-only flag (y), static depth available (z),
    /// reserved (w).
    pub params: [f32; 4],
}
const _: () = assert!(size_of::<VolumeLightGpu>() == 64);

/// Mirrors `View` of `gpu_scene/volume_trace.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct VolumeUniform {
    /// The mesh-clip matrix: clip = proj * (world_pos - camera_pos).
    pub proj: [[f32; 4]; 4],
    /// Its inverse.
    pub inv_proj: [[f32; 4]; 4],
    /// Camera world position (xyz), game time (w, dust drift).
    pub camera_time: [f32; 4],
    /// x = live light count.
    pub counts: [u32; 4],
    pub lights: [VolumeLightGpu; MAX_LIGHTS],
}
const _: () = assert!(size_of::<VolumeUniform>() == 64 + 64 + 16 + 16 + MAX_LIGHTS * 64);

impl VolumeUniform {
    fn new(view_proj: glam::Mat4, camera_pos: [f32; 3], game_time: f32) -> Self {
        Self {
            proj: view_proj.to_cols_array_2d(),
            inv_proj: view_proj.inverse().to_cols_array_2d(),
            camera_time: [camera_pos[0], camera_pos[1], camera_pos[2], game_time],
            counts: [0, 0, 0, 0],
            lights: [VolumeLightGpu {
                position_range: [0.0; 4],
                color_intensity: [0.0; 4],
                direction_outer: [0.0, 0.0, 0.0, -1.0],
                params: [-1.0, 0.0, 0.0, 0.0],
            }; MAX_LIGHTS],
        }
    }
}

/// One gathered source: the camera distance used to bound the set, plus the
/// GPU row. `volume_only` tags snapshot [`crate::snapshot::RenderSnapshot::
/// volume_lights`] rows (they render scattering only, never direct light).
struct GatheredLight {
    shadow: Option<usize>,
    dist_sq: f32,
    gpu: VolumeLightGpu,
}

/// The half-resolution trace target of one render size; created on first use.
/// One entry per distinct camera size (the scene plus each capture format) —
/// sizes are few, so entries persist instead of reallocating per frame.
struct VolumeTargets {
    _texture: wgpu::Texture,
    /// Write view for the trace dispatch, sample view for the apply pass.
    write_view: wgpu::TextureView,
    sample_view: wgpu::TextureView,
    width: u32,
    height: u32,
}

impl VolumeTargets {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_scene_volume"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let write_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("gpu_scene_volume_write"),
            usage: Some(wgpu::TextureUsages::STORAGE_BINDING),
            ..Default::default()
        });
        let sample_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("gpu_scene_volume_sample"),
            ..Default::default()
        });
        Self {
            _texture: texture,
            write_view,
            sample_view,
            width,
            height,
        }
    }
}

/// The trace compute pipeline + the two bind group layouts (the apply pass
/// shares the trace's uniform layout: one buffer, one depth texture, one
/// texture — the storage/textured view differs per pass).
struct VolumePipelines {
    trace: wgpu::ComputePipeline,
    layout_trace: wgpu::BindGroupLayout,
    layout_apply: wgpu::BindGroupLayout,
}

impl VolumePipelines {
    fn new(device: &wgpu::Device) -> Self {
        let layout_trace = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_scene_volume_trace_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<VolumeUniform>() as u64),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new((MAX_LIGHTS * 1024) as u64),
                    },
                    count: None,
                },
            ],
        });
        let trace_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_scene_volume_trace"),
            source: wgpu::ShaderSource::Wgsl(VOLUME_TRACE_WGSL.into()),
        });
        let trace_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_scene_volume_trace_pipeline_layout"),
            bind_group_layouts: &[Some(&layout_trace)],
            immediate_size: 0,
        });
        let trace = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu_scene_volume_trace"),
            layout: Some(&trace_layout),
            module: &trace_module,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let layout_apply = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_scene_volume_apply_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            // The apply shader declares only the `View` head
                            // of the shared uniform; a larger buffer binds
                            // fine, so the trace's full size is the bound.
                            size_of::<VolumeUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        Self {
            trace,
            layout_trace,
            layout_apply,
        }
    }
}

/// Volumetric lighting state of one renderer.
pub(crate) struct VolumetricLighting {
    /// `r_volumetric_lighting`.
    enabled: bool,
    /// Trace targets keyed by render size (scene + offscreen captures).
    targets: Vec<VolumeTargets>,
    /// Per frame-ring slot: the shared uniform (lights + matrices).
    uniform_bufs: [wgpu::Buffer; FRAME_RING_SLOTS],
    shadow_bufs: [wgpu::Buffer; FRAME_RING_SLOTS],
    uploaded: [[Option<std::sync::Arc<[u32; 256]>>; MAX_LIGHTS]; FRAME_RING_SLOTS],
    pipelines: VolumePipelines,
    /// Fullscreen composite into the HDR target, built per format.
    apply_pipeline: Option<wgpu::RenderPipeline>,
    apply_pipeline_format: Option<wgpu::TextureFormat>,
    /// Scratch for the per-frame light gather (reused, no hot-path alloc).
    gather_scratch: Vec<GatheredLight>,
}

impl VolumetricLighting {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let uniform_bufs: [wgpu::Buffer; FRAME_RING_SLOTS] = per_slot(|slot| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("gpu_scene_volume uniform {slot}")),
                size: size_of::<VolumeUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        Self {
            enabled: true,
            targets: Vec::new(),
            uniform_bufs,
            shadow_bufs: per_slot(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("volume radial depths"),
                    size: (MAX_LIGHTS * 1024) as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            }),
            uploaded: Default::default(),
            pipelines: VolumePipelines::new(device),
            apply_pipeline: None,
            apply_pipeline_format: None,
            gather_scratch: Vec::new(),
        }
    }

    /// `r_volumetric_lighting` — the pass on/off.
    fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
    }

    /// Half the scene size, at least 1×1.
    fn dispatch_size(scene_width: u32, scene_height: u32) -> (u32, u32) {
        ((scene_width / 2).max(1), (scene_height / 2).max(1))
    }

    /// The trace target for this size, creating it on first use.
    fn targets_for(&mut self, device: &wgpu::Device, width: u32, height: u32) -> &VolumeTargets {
        if let Some(pos) = self
            .targets
            .iter()
            .position(|t| t.width == width && t.height == height)
        {
            return &self.targets[pos];
        }
        self.targets.push(VolumeTargets::new(device, width, height));
        self.targets.last().expect("target pushed above")
    }

    /// The frame's nearest light sources: the snapshot's volume-only lights
    /// plus every dynamic spot and point light, bounded to [`MAX_LIGHTS`]
    /// nearest the camera. Cheap: one distance² per source, a small sort.
    fn gather_lights(&mut self, ctx: &FrameCtx<'_>) -> Option<VolumeUniform> {
        let snap = ctx.snapshot;
        let cam = snap.camera_pos;
        self.gather_scratch.clear();

        let view_proj = glam::Mat4::from_cols_array_2d(&snap.view_proj);
        let frustum = crate::Frustum::from_view_proj(view_proj);
        let push = |gather: &mut Vec<GatheredLight>,
                    position: [f32; 3],
                    direction: [f32; 3],
                    color: [f32; 3],
                    intensity: f32,
                    range: f32,
                    inner_angle: f32,
                    outer_angle: f32,
                    volume_only: bool,
                    shadow: Option<usize>| {
            // Cone half-angle 0/0 encodes a point light; also drop dead rows.
            let is_point = inner_angle == 0.0 && outer_angle == 0.0;
            if intensity <= 0.0 || range <= 0.0 {
                return;
            }
            let d = [
                position[0] - cam[0],
                position[1] - cam[1],
                position[2] - cam[2],
            ];
            let dist_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let center = glam::Vec3::from_array(d);
            let extent = glam::Vec3::splat(range);
            if !frustum.intersects_aabb(&crate::Aabb {
                min: center - extent,
                max: center + extent,
            }) {
                return;
            }
            gather.push(GatheredLight {
                shadow,
                dist_sq,
                gpu: VolumeLightGpu {
                    position_range: [position[0], position[1], position[2], range],
                    color_intensity: [color[0], color[1], color[2], intensity],
                    direction_outer: [
                        direction[0],
                        direction[1],
                        direction[2],
                        if is_point { -1.0 } else { outer_angle.cos() },
                    ],
                    params: [
                        if is_point { -1.0 } else { inner_angle.cos() },
                        if volume_only { 1.0 } else { 0.0 },
                        if shadow.is_some() { 1.0 } else { 0.0 },
                        0.0,
                    ],
                },
            });
        };

        for (index, row) in snap.volume_lights.iter().enumerate() {
            let l = &row.light;
            if !l.flags.contains(LightFlags::VOLUMETRICS) {
                continue;
            }
            push(
                &mut self.gather_scratch,
                l.position,
                l.direction,
                l.color,
                l.intensity,
                l.range,
                l.inner_angle,
                l.outer_angle,
                true,
                row.shadow.as_ref().map(|_| index),
            );
        }
        // Volumetric occlusion is independent of surface contact shadows.
        for l in snap.spot_lights.iter() {
            if !l.flags.contains(LightFlags::VOLUMETRICS) {
                continue;
            }
            push(
                &mut self.gather_scratch,
                l.position,
                l.direction,
                l.color,
                l.intensity,
                l.range,
                l.inner_angle,
                l.outer_angle,
                false,
                None,
            );
        }
        for l in snap.point_lights.iter() {
            if !l.flags.contains(LightFlags::VOLUMETRICS) {
                continue;
            }
            push(
                &mut self.gather_scratch,
                l.position,
                [0.0, 0.0, 0.0],
                l.color,
                l.intensity,
                l.range,
                0.0,
                0.0,
                false,
                None,
            );
        }

        if self.gather_scratch.len() > MAX_LIGHTS {
            self.gather_scratch
                .select_nth_unstable_by_key(MAX_LIGHTS - 1, |g| {
                    g.dist_sq.to_bits() // total order, NaN-free (dist_sq ≥ 0)
                });
            self.gather_scratch.truncate(MAX_LIGHTS);
        }

        let count = self.gather_scratch.len() as u32;
        if count == 0 {
            return None;
        }
        let mut uniform = VolumeUniform::new(view_proj, snap.camera_pos, snap.game_time);
        uniform.counts[0] = count;
        for (slot, gathered) in uniform.lights.iter_mut().zip(&self.gather_scratch) {
            *slot = gathered.gpu;
        }
        Some(uniform)
    }
}

impl Renderer {
    /// Frame-graph pass `volume_trace` (world-view cameras,
    /// `r_volumetric_lighting 1`): half-resolution scattering march over the
    /// camera's own depth buffer; publishes the trace view into `res.volume`
    /// for the apply pass.
    fn volume_trace_pass(&mut self, ctx: &mut FrameCtx<'_>, enc: &mut PassEncoder<'_>) {
        // The slot belongs to this camera: clear it first so the apply pass
        // never consumes a previous camera's trace (compose shares `res`
        // across cameras, and a camera with no nearby lights bails below).
        ctx.res.volume = None;
        let Some(uniform) = self.volumetric.gather_lights(ctx) else {
            return;
        };
        // The trace targets the camera's own render size: the scene for the
        // surface frame, the offscreen RT for a capture camera.
        let (scene_w, scene_h) = match ctx.snapshot.target {
            RenderTarget::Texture { width, height, .. } => (width.max(1), height.max(1)),
            _ => self.scene_size(),
        };
        let ring = self.frame_ring();
        let depth = ctx
            .res
            .depth
            .as_ref()
            .expect("depth provider prepare must run before the volume trace")
            .sample_view
            .clone();
        let Renderer {
            gpu, volumetric, ..
        } = self;
        let (out_w, out_h) = VolumetricLighting::dispatch_size(scene_w, scene_h);
        let (write_view, sample_view) = {
            let targets = volumetric.targets_for(&gpu.device, out_w, out_h);
            (targets.write_view.clone(), targets.sample_view.clone())
        };
        for (slot, light) in volumetric.gather_scratch.iter().enumerate() {
            let Some(map) = light
                .shadow
                .and_then(|i| ctx.snapshot.volume_lights[i].shadow.as_ref())
            else {
                continue;
            };
            let existing = &mut volumetric.uploaded[ring][slot];
            if existing
                .as_ref()
                .is_none_or(|old| !std::sync::Arc::ptr_eq(old, map))
            {
                gpu.queue.write_buffer(
                    &volumetric.shadow_bufs[ring],
                    (slot * 1024) as u64,
                    bytemuck::cast_slice(map.as_slice()),
                );
                *existing = Some(map.clone());
            }
        }
        gpu.queue.write_buffer(
            &volumetric.uniform_bufs[ring],
            0,
            bytemuck::bytes_of(&uniform),
        );
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_scene_volume_trace_bg"),
            layout: &volumetric.pipelines.layout_trace,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: volumetric.uniform_bufs[ring].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&write_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: volumetric.shadow_bufs[ring].as_entire_binding(),
                },
            ],
        });

        let groups = |pixels: u32| pixels.div_ceil(8);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gpu_scene_volume_trace"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&volumetric.pipelines.trace);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups(out_w), groups(out_h), 1);
        drop(pass);

        ctx.res.volume = Some(sample_view);
    }

    /// Frame-graph pass `volume_apply` (world-view cameras): depth-aware additive
    /// upsample of the trace target into the HDR, before bloom and exposure.
    fn volume_apply_pass(&mut self, ctx: &mut FrameCtx<'_>, enc: &mut PassEncoder<'_>) {
        let slot = ctx
            .res
            .volume
            .as_ref()
            .expect("the apply pass is gated on the frame's trace slot");
        let depth = ctx
            .res
            .depth
            .as_ref()
            .expect("the apply pass is gated on the frame's depth slot")
            .sample_view
            .clone();
        let hdr_view = ctx.hdr_view;
        let ring = self.frame_ring();
        let Renderer {
            gpu, volumetric, ..
        } = self;
        if volumetric.apply_pipeline_format != Some(ctx.hdr_format) {
            let module = gpu
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("gpu_scene_volume_apply"),
                    source: wgpu::ShaderSource::Wgsl(VOLUME_APPLY_WGSL.into()),
                });
            let layout = gpu
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("gpu_scene_volume_apply_pipeline_layout"),
                    bind_group_layouts: &[Some(&volumetric.pipelines.layout_apply)],
                    immediate_size: 0,
                });
            volumetric.apply_pipeline = Some(gpu.device.create_render_pipeline(
                &wgpu::RenderPipelineDescriptor {
                    label: Some("gpu_scene_volume_apply"),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: ctx.hdr_format,
                            blend: Some(wgpu::BlendState {
                                color: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::One,
                                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                    operation: wgpu::BlendOperation::Add,
                                },
                                alpha: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::Zero,
                                    dst_factor: wgpu::BlendFactor::One,
                                    operation: wgpu::BlendOperation::Add,
                                },
                            }),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            ));
            volumetric.apply_pipeline_format = Some(ctx.hdr_format);
        }
        let pipeline = volumetric
            .apply_pipeline
            .as_ref()
            .expect("pipeline ensured above");

        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_scene_volume_apply_bg"),
            layout: &volumetric.pipelines.layout_apply,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: volumetric.uniform_bufs[ring].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(slot),
                },
            ],
        });

        // L = in-scattering + transmittance * lit surface.
        let color_load = ctx.hdr_color_load(enc, wgpu::LoadOp::Load);
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("gpu_scene_volume_apply"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: hdr_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: color_load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
    }

    /// `r_volumetric_lighting` — HDR volumetric lighting pass on/off.
    pub fn set_volumetric_lighting(&mut self, on: bool) {
        self.volumetric.set_enabled(on);
    }
}

impl VolumetricLighting {
    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }
}

impl RenderFeature for VolumetricLighting {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::VOLUME;

    fn enabled(pass: ForwardPass, r: &Renderer, ctx: &FrameCtx<'_>) -> bool {
        // World views only (primary frame + offscreen world captures): the
        // sky bit excludes the mesh-only overlay views, whose mesh pass must
        // not composite scattering on top of the world HDR. The decl's mesh
        // mask guarantees the prepass depth this gate reads.
        let world_view = r.volumetric.enabled
            && ctx.snapshot.pass_mask & deerpunk_engine_common::components::cam_pass::SKY != 0
            && ctx.depth_prepass_ran
            && ctx.res.depth.is_some()
            && ctx.snapshot.view_proj[3][3] == 0.0;
        match pass {
            // The trace marches the depth the prepass wrote and scatters into
            // the lit HDR the mesh pass just produced.
            ForwardPass::VolumeTrace => world_view,
            ForwardPass::VolumeApply => world_view && ctx.res.volume.is_some(),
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
            ForwardPass::VolumeTrace => r.volume_trace_pass(ctx, enc),
            ForwardPass::VolumeApply => r.volume_apply_pass(ctx, enc),
            _ => unreachable!("VolumetricLighting encodes only its declared passes"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_shaders_parse() {
        naga::front::wgsl::parse_str(VOLUME_TRACE_WGSL).expect("parse volume_trace.wgsl");
        naga::front::wgsl::parse_str(VOLUME_APPLY_WGSL).expect("parse volume_apply.wgsl");
    }
}

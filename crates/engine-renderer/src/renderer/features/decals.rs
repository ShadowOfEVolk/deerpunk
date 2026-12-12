//! Screen-space projector decals: the DBuffer write pass (`render/decals`).
//!
//! The primary camera projects sorted boxes onto the geometry prepass's
//! depth and receiver layers. The forward mesh pass samples the resulting
//! scene-sized, premultiplied linear `RGBA8Unorm` target before lighting.
//!
//! The target is allocated on demand and kept across frames (recreated only
//! when the scene size changes; written and read within the same frame, so
//! no ring). When the camera has no decals the pass is skipped and the slot
//! publishes a 1x1 transparent neutral view, so mesh shaders never sample
//! stale content (`DecalSlot::present` gates the sample).

use deerpunk_engine_common::components::DecalProjector;

use crate::frame::context::{DecalSlot, FrameCtx};
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::features::gpu_cull::{ring_index, CAMERA_ARENAS, MAX_CAMERAS};
use crate::renderer::Renderer;

/// `gpu_scene/decal_project.wgsl`, embedded for the pipeline and the parse
/// test.
pub(crate) const DECAL_WGSL: &str = include_str!(
    "../../../../engine-resource/assets/internal/shaders/gpu_scene/decal_project.wgsl"
);

/// Instance cap per camera. Snapshot decal lists beyond this are truncated
/// with a warn (the extractor's `sort_order` decides which survive).
const MAX_DECAL_INSTANCES: u32 = 1024;

/// Mirrors `DecalUniform` of `decal_project.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecalUniform {
    inv_view_proj: [[f32; 4]; 4],
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    viewport: [f32; 4],
    misc: [f32; 4],
}

/// Mirrors `DecalInstance` of `decal_project.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuDecalInstance {
    world_from_local: [[f32; 4]; 4],
    local_from_world: [[f32; 4]; 4],
    world_axis: [f32; 4],
    params: [f32; 4],
    material_row: u32,
    layer_mask: u32,
    pad: [u32; 6],
}

const _: () = assert!(std::mem::size_of::<GpuDecalInstance>() == 192);

/// The scene-sized DBuffer target of one renderer.
struct DecalTargets {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
}

impl DecalTargets {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_scene_decal_dbuffer"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("gpu_scene_decal_dbuffer_view"),
            ..Default::default()
        });
        Self {
            _texture: texture,
            view,
            width,
            height,
        }
    }
}

struct DecalPipelines {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

impl DecalPipelines {
    fn new(device: &wgpu::Device, texture_set_layout: &wgpu::BindGroupLayout) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_scene_decal_project"),
            source: wgpu::ShaderSource::Wgsl(crate::gpu::specialize_texture_page_wgsl(
                device, DECAL_WGSL,
            )),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_scene_decal_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<DecalUniform>() as u64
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
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<GpuDecalInstance>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_scene_decal_pipe_layout"),
            bind_group_layouts: &[Some(&layout), Some(texture_set_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gpu_scene_decal_project"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Front),
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    // Premultiplied accumulation: each decal composites over
                    // the previous ones (color and alpha the same weights).
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self { layout, pipeline }
    }
}

/// DBuffer write pass state of one renderer.
pub(crate) struct Decals {
    targets: Option<DecalTargets>,
    pipelines: DecalPipelines,
    /// Uniform + instance storage, one per (camera, ring) flat slot:
    /// per-camera `queue.write_buffer`s land before the single frame submit.
    uniform_bufs: [wgpu::Buffer; CAMERA_ARENAS],
    instance_bufs: [wgpu::Buffer; CAMERA_ARENAS],
    instances: Vec<GpuDecalInstance>,
    /// 1x1 transparent `Rgba8Unorm` view published while the camera has no
    /// decals: mesh shaders bind it without ever seeing stale content.
    neutral_view: wgpu::TextureView,
}

impl Decals {
    pub(crate) fn new(device: &wgpu::Device, texture_set_layout: &wgpu::BindGroupLayout) -> Self {
        let neutral = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_scene_decal_neutral"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let uniform_bufs: [wgpu::Buffer; CAMERA_ARENAS] = std::array::from_fn(|slot| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("gpu_scene_decal uniform {slot}")),
                size: std::mem::size_of::<DecalUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let instance_bufs: [wgpu::Buffer; CAMERA_ARENAS] = std::array::from_fn(|slot| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("gpu_scene_decal instances {slot}")),
                size: MAX_DECAL_INSTANCES as u64 * std::mem::size_of::<GpuDecalInstance>() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        Self {
            targets: None,
            pipelines: DecalPipelines::new(device, texture_set_layout),
            uniform_bufs,
            instance_bufs,
            instances: Vec::new(),
            neutral_view: neutral.create_view(&wgpu::TextureViewDescriptor::default()),
        }
    }
}

/// CPU-side per-instance build: the world matrix scaled into unit-cube local
/// space, plus the projector parameters. `projector.material` carries the
/// GPU material row the extractor resolved (see `snapshot::DecalDraw`).
fn gpu_instance(world: &glam::Mat4, projector: &DecalProjector) -> GpuDecalInstance {
    // Unit cube -> world with the size as the scale: local X = depth,
    // Y = width, Z = height.
    let world_from_local = *world * glam::Mat4::from_scale(glam::Vec3::from_array(projector.size));
    GpuDecalInstance {
        world_from_local: world_from_local.to_cols_array_2d(),
        local_from_world: world_from_local.inverse().to_cols_array_2d(),
        // +X points out of the surface (normalize in the shader kills the
        // size.x scale).
        world_axis: [world.x_axis.x, world.x_axis.y, world.x_axis.z, 0.0],
        params: [projector.opacity, projector.angle_fade, 0.0, 0.0],
        material_row: projector.material.0,
        layer_mask: projector.layer_mask,
        pad: [0; 6],
    }
}

impl Renderer {
    /// Frame-graph pass `decals` (camera phase, after the geometry prepass):
    /// box-projected decal composite into the camera's DBuffer.
    fn decals_pass(&mut self, ctx: &mut FrameCtx<'_>, encoder: &mut PassEncoder<'_>) {
        let ring = self.frame_ring();
        let arena_slot = ring_index(ctx.camera.min(MAX_CAMERAS - 1), ring);
        let (width, height) = self.scene_size();
        let Renderer { gpu, decals, .. } = self;
        let device = &gpu.device;

        let needs_new = !decals
            .targets
            .as_ref()
            .is_some_and(|t| t.width == width && t.height == height);
        if needs_new {
            decals.targets = Some(DecalTargets::new(device, width, height));
        }
        let targets = decals.targets.as_ref().expect("ensured above");

        let depth = ctx
            .res
            .depth
            .as_ref()
            .expect("depth provider prepare must run before the decals pass")
            .sample_view
            .clone();
        let gbuffer = ctx.res.gbuffer.as_ref().expect("geometry prepass ran");

        // CPU instance build; the receiver filter is per-pixel in the
        // fragment shader (receiver mask x projector.layer_mask), not a
        // camera-layer test — the projector mask selects receivers.
        let instances = &mut decals.instances;
        instances.clear();
        for decal in &ctx.snapshot.decals {
            if instances.len() == MAX_DECAL_INSTANCES as usize {
                log::warn!(
                    "[decals] more than {MAX_DECAL_INSTANCES} projectors on one camera; truncating"
                );
                break;
            }
            instances.push(gpu_instance(&decal.world, &decal.projector));
        }
        gpu.queue.write_buffer(
            &decals.instance_bufs[arena_slot],
            0,
            bytemuck::cast_slice(instances),
        );
        let uniform = DecalUniform {
            inv_view_proj: ctx.snapshot.inv_view_proj,
            view_proj: ctx.snapshot.view_proj,
            camera_pos: [
                ctx.snapshot.camera_pos[0],
                ctx.snapshot.camera_pos[1],
                ctx.snapshot.camera_pos[2],
                1.0,
            ],
            viewport: [
                width as f32,
                height as f32,
                1.0 / width.max(1) as f32,
                1.0 / height.max(1) as f32,
            ],
            // Non-reversed Z: the depth clear value is 1.0.
            misc: [1.0, 0.0, 0.0, 0.0],
        };
        gpu.queue.write_buffer(
            &decals.uniform_bufs[arena_slot],
            0,
            bytemuck::bytes_of(&uniform),
        );

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_scene_decal_bg"),
            layout: &decals.pipelines.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: decals.uniform_bufs[arena_slot].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&gbuffer.normal),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: decals.instance_bufs[arena_slot].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&gbuffer.receiver),
                },
            ],
        });

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("render/decals"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    // Clear to transparent: the DBuffer content is only this
                    // camera's decal composite.
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&decals.pipelines.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        // Alpha compositing is ordered: batch adjacent projectors only.
        let count = instances.len() as u32;
        let mut first = 0;
        let page = |instance: &GpuDecalInstance| {
            self.material_allocator.page_for(instance.material_row)
        };
        for run in instances.chunk_by(|a, b| page(a) == page(b)) {
            let end = first + run.len() as u32;
            pass.set_bind_group(1, self.texture_set.group(page(&run[0])), &[]);
            // Adjacent runs always have different pages.
            if first != 0 {
                ctx.draw_acc.texture_pages.switches += 1;
            }
            pass.draw(0..36, first..end);
            first = end;
        }

        ctx.res.decals = Some(DecalSlot {
            view: targets.view.clone(),
            present: count > 0,
        });
    }
}

/// Publish the neutral slot before the pass gating: the executor runs
/// `prepare` for every registry entry (declared pass or not), so every
/// camera's mesh pass sees a `Some` slot — never a stale or missing view.
fn publish_neutral(r: &mut Renderer, ctx: &mut FrameCtx<'_>) {
    ctx.res.decals = Some(DecalSlot {
        view: r.decals.neutral_view.clone(),
        present: false,
    });
}

impl RenderFeature for DecalsFeature {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::DECALS;

    fn prepare(r: &mut Renderer, ctx: &mut FrameCtx<'_>) {
        publish_neutral(r, ctx);
    }

    fn enabled(_pass: ForwardPass, _r: &Renderer, ctx: &FrameCtx<'_>) -> bool {
        // The per-pixel receiver mask is available only after a geometry prepass.
        !ctx.snapshot.decals.is_empty() && ctx.gbuffer_prepass_ran
    }

    fn encode(
        pass: ForwardPass,
        r: &mut Renderer,
        ctx: &mut FrameCtx<'_>,
        enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        debug_assert_eq!(pass, ForwardPass::Decals);
        r.decals_pass(ctx, enc);
    }
}

/// The feature type the executor dispatches on (state lives in
/// [`Renderer::decals`]).
pub(crate) struct DecalsFeature;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decal_shader_parses() {
        naga::front::wgsl::parse_str(DECAL_WGSL).expect("parse decal_project.wgsl");
    }
}

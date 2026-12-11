//! Native instanced particle pass: one static quad, one persistent instance
//! arena with dirty-span uploads, one instanced draw per texture range
//! ([`GpuParticle`]).
//!
//! The client sim packs the whole frame into
//! [`RenderSnapshot::particles`](crate::snapshot::RenderSnapshot::particles);
//! this pass uploads it verbatim and draws GPU billboards. No ECS entities,
//! no per-group meshes or materials.

use std::collections::HashMap;
use std::sync::Arc;

use std::sync::LazyLock;
use wgpu::util::DeviceExt;

use deerpunk_engine_common::particle_gpu::GPU_PARTICLE_STRIDE;

use super::super::{Renderer, DEPTH_FORMAT};
use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::snapshot::{MeshTexture, RenderSnapshot};

/// Embedded built-in shader + the dither include it pulls in.
const PARTICLE_SHADER_WGSL: &str = include_str!(
    "../../../../engine-resource/assets/internal/shaders/particles/billboard_instanced.wgsl"
);
const PARTICLE_DITHER_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/inc/dither.wgsl");
const DITHER_INCLUDE_LINE: &str = "#include \"internal://shaders/inc/dither.wgsl\"";

/// Preprocessed built-in particle shader, computed once.
static PARTICLE_SHADER: LazyLock<String> = LazyLock::new(|| {
    let expanded = PARTICLE_SHADER_WGSL.replacen(DITHER_INCLUDE_LINE, PARTICLE_DITHER_WGSL, 1);
    deerpunk_engine_common::material::ShaderPreprocessor::process(&expanded, &[])
        .map(|p| p.wgsl)
        .expect("built-in particle shader must preprocess")
});

/// Static corner quad, vertex step: `corner float2` in [-1, 1] + `uv float2`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct QuadVertex {
    corner: [f32; 2],
    uv: [f32; 2],
}

pub(crate) const QUAD_VERTS: [QuadVertex; 4] = [
    QuadVertex {
        corner: [-1.0, -1.0],
        uv: [0.0, 1.0],
    },
    QuadVertex {
        corner: [1.0, -1.0],
        uv: [1.0, 1.0],
    },
    QuadVertex {
        corner: [-1.0, 1.0],
        uv: [0.0, 0.0],
    },
    QuadVertex {
        corner: [1.0, 1.0],
        uv: [1.0, 0.0],
    },
];

pub(crate) const QUAD_INDICES: [u16; 6] = [0, 1, 2, 2, 1, 3];

/// Instance capacity the renderer starts with; grows ×2 to fit the frame.
pub(crate) const PARTICLE_INSTANCES_INIT: usize = 4096;

/// Group-0 uniform for the particle pass: the camera matrices plus the scene
/// sun/ambient the lit shader path shades with (the same values the mesh
/// pass uploads into `LightsUniform`). Written once per frame for the
/// primary camera (the pass is `primary_only`), so one buffer serves it.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ParticleViewUniform {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 3],
    _pad_cam: f32,
    /// xyz = sun direction, w = intensity (0 = sun off).
    sun_dir: [f32; 4],
    /// rgb = scene ambient (linear), a = unused.
    ambient: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ParticleViewUniform>() == 112);

/// The native-particles feature: the static quad buffers, the persistent
/// instance arena, the view uniform + bind group, the format-keyed pipelines
/// and the texture-slot/`texture_2d`-bind-group caches — moved off the
/// renderer struct.
pub(crate) struct Particles {
    quad_vbuf: wgpu::Buffer,
    quad_ibuf: wgpu::Buffer,
    pub(crate) arena: super::particle_arena::ParticleArena,
    view_buf: wgpu::Buffer,
    view_bg_layout: wgpu::BindGroupLayout,
    view_bg: wgpu::BindGroup,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    /// Particle `tex_uri` → texture slot (`None` = known unresolvable).
    pub(crate) tex_slots: HashMap<Arc<str>, Option<crate::MeshTexture>>,
    /// Per-slot `texture_2d` bind groups; cleared when a pool texture is
    /// rebuilt (the texture-set provider publishes that through
    /// `FrameResources::texture_pool_rebuilt`).
    texture_bgs: HashMap<crate::MeshTexture, wgpu::BindGroup>,
}

impl Particles {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let quad_vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particle quad verts"),
            contents: bytemuck::cast_slice(&QUAD_VERTS),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let quad_ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particle quad indices"),
            contents: bytemuck::cast_slice(&QUAD_INDICES),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        });
        let arena = super::particle_arena::ParticleArena::new(device, PARTICLE_INSTANCES_INIT);
        let view_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particle view"),
            size: std::mem::size_of::<ParticleViewUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let view_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
        let view_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle view bg"),
            layout: &view_bg_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: view_buf.as_entire_binding(),
            }],
        });
        Self {
            quad_vbuf,
            quad_ibuf,
            arena,
            view_buf,
            view_bg_layout,
            view_bg,
            pipelines: HashMap::new(),
            tex_slots: HashMap::new(),
            texture_bgs: HashMap::new(),
        }
    }
}

impl Renderer {
    /// Frame-graph pass `particles` (primary camera only).
    fn particles_pass(&mut self, ctx: &mut FrameCtx<'_>, encoder: &mut PassEncoder<'_>) {
        let frame = &ctx.snapshot.particles;

        ctx.prof.particle_upload_bytes = self.sync_particles(ctx.snapshot);
        let pipeline = self.ensure_particle_pipeline(ctx.hdr_format).clone();
        let depth_view = ctx
            .res
            .depth
            .as_ref()
            .expect("depth provider prepare must run before the particles pass")
            .view
            .clone();

        ctx.draw_acc.note_pass();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("particles pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: ctx.hdr_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            // Depth test on, write off: particles respect the opaque mesh depth.
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        ctx.draw_acc.note_pipeline();
        pass.set_pipeline(&pipeline);
        ctx.draw_acc.note_bind();
        pass.set_bind_group(0, &self.particles.view_bg, &[]);
        pass.set_bind_group(2, self.lightgrid.result_bind_group(), &[]);
        ctx.draw_acc.note_vertex_buffer();
        pass.set_vertex_buffer(0, self.particles.quad_vbuf.slice(..));
        // Instance-step vertex data (slot 1): the pipeline requires it on
        // every draw; binding once here covers all ranges.
        ctx.draw_acc.note_vertex_buffer();
        pass.set_vertex_buffer(1, self.particles.arena.buffer().slice(..));
        ctx.draw_acc.note_index_buffer();
        pass.set_index_buffer(
            self.particles.quad_ibuf.slice(..),
            wgpu::IndexFormat::Uint16,
        );

        let mut bound_uri: Option<Arc<str>> = None;
        for range in &frame.ranges {
            if range.len == 0 {
                continue;
            }
            let Some(bg) = self.particle_texture_bg(&range.tex_uri) else {
                continue;
            };
            // Sync ran above, so every drawn range has its bucket in the
            // arena; draws address the bucket at its stable offset.
            let base = self
                .particles
                .arena
                .base(&range.tex_uri)
                .expect("particle bucket missing after arena sync");
            if bound_uri.as_ref() != Some(&range.tex_uri) {
                ctx.draw_acc.note_bind();
                pass.set_bind_group(1, &bg, &[]);
                bound_uri = Some(Arc::clone(&range.tex_uri));
            }
            ctx.draw_acc.note_vertex_buffer();
            // Instance-stepped vertex attributes use the RELATIVE instance
            // index, so point slot 1 at the bucket start and draw from 0 —
            // an instance range alone would read the wrong slab.
            let byte_lo = base as u64 * GPU_PARTICLE_STRIDE as u64;
            let byte_hi = byte_lo + range.len as u64 * GPU_PARTICLE_STRIDE as u64;
            pass.set_vertex_buffer(1, self.particles.arena.buffer().slice(byte_lo..byte_hi));
            ctx.draw_acc.note_draw_indexed(6 * range.len);
            pass.draw_indexed(0..6, 0, 0..range.len);
        }
    }

    /// Camera uniform for this frame + dirty-span instance upload: the
    /// arena keeps one contiguous bucket per texture at stable offsets, so
    /// a texture whose packed bytes did not change uploads nothing and a
    /// changed one uploads only its coalesced span(s). Returns the instance
    /// bytes uploaded.
    fn sync_particles(&mut self, snapshot: &RenderSnapshot) -> u64 {
        let view = ParticleViewUniform {
            view_proj: snapshot.view_proj,
            camera_pos: snapshot.camera_pos,
            _pad_cam: 0.0,
            sun_dir: self.scene_sun_dir,
            ambient: self.scene_ambient,
        };
        self.gpu
            .queue
            .write_buffer(&self.particles.view_buf, 0, bytemuck::bytes_of(&view));
        self.particles
            .arena
            .sync(&self.gpu.device, &self.gpu.queue, &snapshot.particles)
    }

    /// Bind group for a particle texture URI: the URI resolves to a mesh
    /// texture slot, whose pool texture is bound. Bind groups are cached per
    /// slot in `Particles::texture_bgs` and dropped when a pool texture was
    /// rebuilt (the texture-set provider publishes that through
    /// `FrameResources::texture_pool_rebuilt`, consumed at the top of the
    /// pass). Unresolvable textures are remembered as failed so a bad URI
    /// skips its ranges without repeated warnings.
    fn particle_texture_bg(&mut self, uri: &Arc<str>) -> Option<wgpu::BindGroup> {
        if !self.particles.tex_slots.contains_key(uri) {
            let slot = resolve_particle_slot(uri.as_ref());
            if slot.is_none() {
                log::warn!(
                    "[particles] texture '{uri}' unknown to the renderer; skipping its ranges (call Renderer::register_particle_texture after upload)"
                );
            }
            self.particles.tex_slots.insert(Arc::clone(uri), slot);
        }
        let Some(slot) = self.particles.tex_slots.get(uri).copied().flatten() else {
            return None;
        };
        if let Some(bg) = self.particles.texture_bgs.get(&slot) {
            return Some(bg.clone());
        }
        // Cloned so the pool borrow ends before the bind group enters the cache.
        let Some(view) = self.texture_view(slot).cloned() else {
            return None;
        };
        let bg = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("particle texture bg"),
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
        self.particles.texture_bgs.insert(slot, bg.clone());
        Some(bg)
    }

    fn ensure_particle_pipeline(&mut self, format: wgpu::TextureFormat) -> &wgpu::RenderPipeline {
        if !self.particles.pipelines.contains_key(&format) {
            let pipeline = self.build_particle_pipeline(format);
            self.particles.pipelines.insert(format, pipeline);
        }
        self.particles.pipelines.get(&format).unwrap()
    }

    fn build_particle_pipeline(&self, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
        let shader = self
            .gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("particle billboard shader"),
                source: wgpu::ShaderSource::Wgsl(PARTICLE_SHADER.as_str().into()),
            });
        let layout = self
            .gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("particle pipeline layout"),
                bind_group_layouts: &[
                    Some(&self.particles.view_bg_layout),
                    Some(&self.tex_bg_layout),
                    Some(self.lightgrid.result_bind_group_layout()),
                ],
                immediate_size: 0,
            });
        let quad_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<QuadVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 8,
                    shader_location: 1,
                },
            ],
        };
        // Mirrors `GpuParticle` exactly: center @2 off 0, normal @3 off 12,
        // half @4 off 24, rot @5 off 28, uv_rect @6 off 32, tint unorm8x4 @7 off 48,
        // lit @8 off 52, ambient_index u32 @9 off 56.
        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: GPU_PARTICLE_STRIDE as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 2,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 3,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32,
                    offset: 24,
                    shader_location: 4,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32,
                    offset: 28,
                    shader_location: 5,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 32,
                    shader_location: 6,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Unorm8x4,
                    offset: 48,
                    shader_location: 7,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32,
                    offset: 52,
                    shader_location: 8,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Uint32,
                    offset: 56,
                    shader_location: 9,
                },
            ],
        };
        self.gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("particle pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[Some(quad_layout), Some(instance_layout)],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    // Spinning billboards flip winding; culling would halve them.
                    cull_mode: None,
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                // Depth test on, depth write off (same as transparent meshes).
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        // Cutout: no blending — the Bayer dither in the
                        // shader discards transparent pixels, the rest write
                        // opaquely (leaf-sprite style).
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
    }

    /// Register a particle texture so `tex_uri` ranges can bind it. The client
    /// calls this after uploading the texture via the normal texture pipeline.
    pub fn register_particle_texture(&mut self, uri: &str, tex: MeshTexture) {
        self.particles.tex_slots.insert(Arc::from(uri), Some(tex));
    }
}

/// `slot:N` URIs bind mesh texture slots directly; anything else must be
/// registered via [`Renderer::register_particle_texture`].
fn resolve_particle_slot(uri: &str) -> Option<MeshTexture> {
    uri.strip_prefix("slot:")
        .and_then(|rest| rest.parse::<u32>().ok())
        .map(MeshTexture)
}

impl RenderFeature for Particles {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::PARTICLES;

    fn enabled(
        _pass: ForwardPass,
        _r: &Renderer,
        ctx: &crate::frame::context::FrameCtx<'_>,
    ) -> bool {
        let frame = &ctx.snapshot.particles;
        !frame.ranges.is_empty() && !frame.instances.is_empty()
    }

    fn encode(
        pass: ForwardPass,
        r: &mut Renderer,
        ctx: &mut FrameCtx<'_>,
        enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        debug_assert_eq!(pass, ForwardPass::Particles);
        // A rebuilt pool texture dropped the view the cached bind groups
        // hold: start the cache over (the texture-set provider sets the
        // flag when its rebuild happened).
        if std::mem::take(&mut ctx.res.texture_pool_rebuilt) {
            r.particles.texture_bgs.clear();
        }
        r.particles_pass(ctx, enc);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The built-in particle shader (dither include expanded) must parse and
    /// validate — the pipeline is created from this exact string, and the
    /// instance `lit` attribute / view uniforms live only in WGSL + the
    /// `GpuParticle` layout, so nothing else checks them.
    #[test]
    fn particle_shader_parses_and_validates() {
        let module =
            naga::front::wgsl::parse_str(PARTICLE_SHADER.as_str()).expect("parse particle shader");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate particle shader");
    }
}

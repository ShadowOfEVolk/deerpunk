//! Debug lines: visible (depth ≤) + occluded (depth >, dim fragment).

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::{DebugViewUniform, Renderer, DEPTH_FORMAT};

/// The debug-lines feature: its own globals buffer / bind group / pipeline
/// layout / pipelines / vertex buffer (moved off the renderer struct).
pub(crate) struct DebugLines {
    globals_buf: wgpu::Buffer,
    globals_bg: wgpu::BindGroup,
    pipeline_layout: wgpu::PipelineLayout,
    pipeline: Option<wgpu::RenderPipeline>,
    pipeline_occluded: Option<wgpu::RenderPipeline>,
    vertex_buf: wgpu::Buffer,
    /// Grow-only staging for the frame's line quads (uploaded as-is).
    vertices: Vec<crate::debug_draw::DebugVertex>,
}

impl DebugLines {
    /// `globals_layout` is the sky pass's view-uniform layout — the debug
    /// shader shares it. `view_proj` follows the camera-relative
    /// `mesh_clip_from_world` convention (rotation-only, eye at the origin),
    /// so `debug.wgsl` subtracts `camera_pos` from each world-space vertex.
    pub(crate) fn new(device: &wgpu::Device, globals_layout: &wgpu::BindGroupLayout) -> Self {
        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("debug view globals"),
            size: std::mem::size_of::<DebugViewUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("debug view globals bg"),
            layout: globals_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &globals_buf,
                    offset: 0,
                    size: None,
                }),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("debug pipeline layout"),
            bind_group_layouts: &[Some(globals_layout)],
            immediate_size: 0,
        });
        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("debug vertices"),
            size: 4 * 1024 * 1024, // 4MB — enough for circles on many wheels
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            globals_buf,
            globals_bg,
            pipeline_layout,
            pipeline: None,
            pipeline_occluded: None,
            vertex_buf,
            vertices: Vec::new(),
        }
    }

    /// Drop cached pipelines (shader hot-reload); rebuilt on the next pass.
    pub(crate) fn clear_pipelines(&mut self) {
        self.pipeline = None;
        self.pipeline_occluded = None;
    }
}

impl Renderer {
    /// Frame-graph pass `debug` (camera phase, `cam_pass::DEBUG`): debug
    /// lines over the scene, depth-tested into this camera's depth slot.
    fn debug_lines_pass(&mut self, ctx: &mut FrameCtx<'_>, encoder: &mut PassEncoder<'_>) {
        // No debug primitives: no uniform write, no vertex upload, no pass.
        if ctx.snapshot.debug_draw.is_empty() {
            ctx.prof.debug_verts = 0;
            return;
        }
        let inv_vp = deerpunk_engine_common::coord::mat4_inverse(ctx.snapshot.view_proj);
        let debug_view = DebugViewUniform {
            inv_view_proj: inv_vp,
            view_proj: ctx.snapshot.view_proj,
            sun_dir: [0.0; 4],
            camera_pos: [
                ctx.snapshot.camera_pos[0],
                ctx.snapshot.camera_pos[1],
                ctx.snapshot.camera_pos[2],
                1.0,
            ],
            params: [[0.0; 4]; 8],
        };
        self.gpu.queue.write_buffer(
            &self.debug_lines.globals_buf,
            0,
            bytemuck::bytes_of(&debug_view),
        );

        crate::debug_draw::collect_vertices_into(
            ctx.snapshot,
            1.5,
            120000,
            &mut self.debug_lines.vertices,
        );
        let vcount = self.debug_lines.vertices.len() as u32;
        if vcount == 0 {
            // Every line was degenerate — nothing to draw.
            ctx.prof.debug_verts = 0;
            return;
        }
        self.ensure_debug_pipelines(ctx.hdr_format);

        self.gpu.queue.write_buffer(
            &self.debug_lines.vertex_buf,
            0,
            bytemuck::cast_slice(&self.debug_lines.vertices),
        );
        let depth_view = ctx
            .res
            .depth
            .as_ref()
            .expect("depth provider prepare must run before the debug pass")
            .view
            .clone();

        // 1) Behind geometry — dim (depth test: farther than scene).
        if let Some(pipeline) = &self.debug_lines.pipeline_occluded {
            let color_load = ctx.hdr_color_load(encoder, wgpu::LoadOp::Load);
            ctx.draw_acc.note_pass();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("debug occluded"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: ctx.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: color_load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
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
            pass.set_pipeline(pipeline);
            ctx.draw_acc.note_bind();
            pass.set_bind_group(0, &self.debug_lines.globals_bg, &[]);
            ctx.draw_acc.note_vertex_buffer();
            pass.set_vertex_buffer(0, self.debug_lines.vertex_buf.slice(..));
            pass.draw(0..vcount, 0..1);
            ctx.draw_acc.note_draw_verts(vcount);
        }

        // 2) In front / on surface — full color.
        if let Some(pipeline) = &self.debug_lines.pipeline {
            let color_load = ctx.hdr_color_load(encoder, wgpu::LoadOp::Load);
            ctx.draw_acc.note_pass();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("debug visible"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: ctx.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: color_load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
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
            pass.set_pipeline(pipeline);
            ctx.draw_acc.note_bind();
            pass.set_bind_group(0, &self.debug_lines.globals_bg, &[]);
            ctx.draw_acc.note_vertex_buffer();
            pass.set_vertex_buffer(0, self.debug_lines.vertex_buf.slice(..));
            pass.draw(0..vcount, 0..1);
            ctx.draw_acc.note_draw_verts(vcount);
        }
        ctx.prof.debug_verts = vcount;
    }

    fn ensure_debug_pipelines(&mut self, format: wgpu::TextureFormat) {
        let lines = &mut self.debug_lines;
        if lines.pipeline.is_some() && lines.pipeline_occluded.is_some() {
            return;
        }
        const ATTRS: [wgpu::VertexAttribute; 2] = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 12,
                shader_location: 1,
            },
        ];
        let shader = self
            .gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("debug shader"),
                source: wgpu::ShaderSource::Wgsl(self.shaders.debug.clone().into()),
            });
        let make = |device: &wgpu::Device,
                    layout: &wgpu::PipelineLayout,
                    shader: &wgpu::ShaderModule,
                    label: &str,
                    fs: &str,
                    depth_compare: wgpu::CompareFunction,
                    bias_const: i32|
         -> wgpu::RenderPipeline {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<crate::debug_draw::DebugVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &ATTRS,
                    })],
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
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(depth_compare),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState {
                        constant: bias_const,
                        slope_scale: if bias_const != 0 { -1.0 } else { 0.0 },
                        clamp: 0.0,
                    },
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        if lines.pipeline_occluded.is_none() {
            lines.pipeline_occluded = Some(make(
                &self.gpu.device,
                &lines.pipeline_layout,
                &shader,
                "debug occluded",
                "fs_occluded",
                wgpu::CompareFunction::Greater,
                0,
            ));
        }
        if lines.pipeline.is_none() {
            // Slight negative bias so coplanar floor edges win as "visible".
            lines.pipeline = Some(make(
                &self.gpu.device,
                &lines.pipeline_layout,
                &shader,
                "debug visible",
                "fs_main",
                wgpu::CompareFunction::LessEqual,
                -1,
            ));
        }
    }
}

impl RenderFeature for DebugLines {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::DEBUG;

    fn enabled(
        _pass: ForwardPass,
        _r: &Renderer,
        ctx: &crate::frame::context::FrameCtx<'_>,
    ) -> bool {
        // Nothing to draw this frame: skip the pass and its buffers.
        !ctx.snapshot.debug_draw.is_empty()
    }

    fn encode(
        pass: ForwardPass,
        r: &mut Renderer,
        ctx: &mut FrameCtx<'_>,
        enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        debug_assert_eq!(pass, ForwardPass::Debug);
        r.debug_lines_pass(ctx, enc);
    }
}

//! Light source markers (`r_show_light_sources 1`): one screen-facing
//! billboard per scene point light, drawn in the post phase onto the
//! tonemapped output before the HUD, with no depth attachment so sources
//! behind walls stay visible.
//!
//! CPU build: [`crate::debug_draw::light_marker_instances_into`] packs one
//! instance per `RenderSnapshot::point_lights` entry into a reused Vec; the
//! GPU instance buffer grows ×2 on demand and the draw is a single
//! instanced call (quad corners come from `vertex_index`). With the cvar off
//! the pass returns before any GPU work, so the frame is unchanged.

use deerpunk_engine_common::frame::{frame_height, frame_width};

use crate::debug_draw::LightMarkerGpu;
use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::Renderer;

/// Embedded built-in shader, compiled directly (no includes to preprocess).
const LIGHT_MARKER_SHADER_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/light_markers.wgsl");

/// Marker radius as a fraction of the output height: constant on-screen size
/// across resolutions (~13 px at 720p, ~26 px at 1440p), clamped for tiny and
/// huge windows.
const LIGHT_MARKER_RADIUS_HEIGHT_FRACTION: f32 = 1.0 / 54.0;

/// Instance capacity the renderer starts with; grows ×2 to fit the frame.
pub(in crate::renderer) const LIGHT_MARKER_INSTANCES_INIT: usize = 64;

/// Per-frame globals for the marker shader (`internal://shaders/light_markers.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct LightMarkerGlobals {
    view_proj: [[f32; 4]; 4],
    /// xyz = camera world eye, w = marker radius in output pixels.
    camera_pos: [f32; 4],
    /// xy = output size in pixels, zw unused.
    screen: [f32; 4],
}


/// The light-markers feature: the cvar flag, the reused instance vector, the
/// instance buffer (with ×2 growth), the globals binding and the format-keyed
/// pipeline — moved off the renderer struct.
pub(crate) struct LightMarkers {
    pub(crate) enabled: bool,
    instances: Vec<LightMarkerGpu>,
    vbuf: wgpu::Buffer,
    vbuf_capacity: usize,
    globals_buf: wgpu::Buffer,
    globals_bg: wgpu::BindGroup,
    pipeline_layout: wgpu::PipelineLayout,
    pipeline: Option<wgpu::RenderPipeline>,
    pipeline_format: Option<wgpu::TextureFormat>,
}

impl LightMarkers {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let globals_layout =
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
        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light marker globals"),
            size: std::mem::size_of::<LightMarkerGlobals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("light marker globals bg"),
            layout: &globals_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &globals_buf,
                    offset: 0,
                    size: None,
                }),
            }],
        });
        let pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("light marker pipeline layout"),
                bind_group_layouts: &[Some(&globals_layout)],
                immediate_size: 0,
            });
        let vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light marker instances"),
            size: (LIGHT_MARKER_INSTANCES_INIT * std::mem::size_of::<LightMarkerGpu>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            enabled: false,
            instances: Vec::new(),
            vbuf,
            vbuf_capacity: LIGHT_MARKER_INSTANCES_INIT,
            globals_buf,
            globals_bg,
            pipeline_layout,
            pipeline: None,
            pipeline_format: None,
        }
    }

    /// `r_show_light_sources`: draw one billboard per scene point light on
    /// the tonemapped output (default off — the pass skips entirely).
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }
}

impl Renderer {
    /// Frame-graph pass `light_markers` (post phase, `r_show_light_sources`).
    fn light_markers_pass(&mut self, ctx: &mut FrameCtx<'_>, encoder: &mut PassEncoder<'_>) {
        crate::debug_draw::light_marker_instances_into(
            &ctx.snapshot.point_lights,
            &mut self.light_markers.instances,
        );

        let (w, h) = (frame_width().max(1), frame_height().max(1));
        let radius_px = (h as f32 * LIGHT_MARKER_RADIUS_HEIGHT_FRACTION)
            .round()
            .clamp(6.0, 48.0);
        let globals = LightMarkerGlobals {
            // Post phase: `ctx.snapshot` is the primary camera's snapshot
            // (the compose post camera is `cameras[0]`), so this view_proj is
            // the view the tonemapped frame came from.
            view_proj: ctx.snapshot.view_proj,
            camera_pos: [
                ctx.snapshot.camera_pos[0],
                ctx.snapshot.camera_pos[1],
                ctx.snapshot.camera_pos[2],
                radius_px,
            ],
            screen: [w as f32, h as f32, 0.0, 0.0],
        };
        self.gpu.queue.write_buffer(
            &self.light_markers.globals_buf,
            0,
            bytemuck::bytes_of(&globals),
        );

        self.ensure_light_marker_vbuf(self.light_markers.instances.len());
        self.gpu.queue.write_buffer(
            &self.light_markers.vbuf,
            0,
            bytemuck::cast_slice(&self.light_markers.instances),
        );

        // Same target routing as the HUD: the output-sized LDR intermediate
        // when an active post-fx chain composites it onto the surface, else
        // the surface the tonemap already wrote (offscreen frames keep the
        // HDR target).
        let dst_view = match ctx.surface_view {
            None => ctx.hdr_view.clone(),
            Some(_) if self.post.chain().active() => self
                .hdr
                .ldr_view
                .clone()
                .expect("LDR texture not initialized"),
            Some(_) => ctx.surface_view.unwrap().clone(),
        };
        let pipeline = self
            .ensure_light_marker_pipeline(ctx.surface_format)
            .clone();

        ctx.draw_acc.note_pass();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("light markers pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &dst_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            // No depth attachment: markers show through geometry by design.
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        ctx.draw_acc.note_pipeline();
        pass.set_pipeline(&pipeline);
        ctx.draw_acc.note_bind();
        pass.set_bind_group(0, &self.light_markers.globals_bg, &[]);
        ctx.draw_acc.note_vertex_buffer();
        pass.set_vertex_buffer(0, self.light_markers.vbuf.slice(..));
        let count = self.light_markers.instances.len() as u32;
        ctx.draw_acc.note_draw_verts(count * 4);
        pass.draw(0..4, 0..count);
    }

    /// Instance buffer with ×2 growth; nothing else references the buffer, so
    /// recreating it on growth invalidates nothing (the draw using it is
    /// encoded after this in the same submit).
    fn ensure_light_marker_vbuf(&mut self, instances: usize) {
        if instances <= self.light_markers.vbuf_capacity {
            return;
        }
        let mut cap = self
            .light_markers
            .vbuf_capacity
            .max(LIGHT_MARKER_INSTANCES_INIT);
        while cap < instances {
            cap *= 2;
        }
        self.light_markers.vbuf = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light marker instances"),
            size: (cap * std::mem::size_of::<LightMarkerGpu>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.light_markers.vbuf_capacity = cap;
    }

    /// Pipeline is format-keyed: the LDR intermediate is `Rgba16Float` while
    /// a post chain is loaded, otherwise the surface format.
    fn ensure_light_marker_pipeline(
        &mut self,
        format: wgpu::TextureFormat,
    ) -> &wgpu::RenderPipeline {
        if self.light_markers.pipeline_format == Some(format) {
            return self.light_markers.pipeline.as_ref().expect("pipeline just matched");
        }
        let pipeline = self.build_light_marker_pipeline(format);
        self.light_markers.pipeline_format = Some(format);
        self.light_markers.pipeline = Some(pipeline);
        self.light_markers.pipeline.as_ref().unwrap()
    }

    fn build_light_marker_pipeline(&self, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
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
                label: Some("light marker shader"),
                source: wgpu::ShaderSource::Wgsl(LIGHT_MARKER_SHADER_WGSL.into()),
            });
        self.gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("light marker pipeline"),
                layout: Some(&self.light_markers.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<LightMarkerGpu>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &ATTRS,
                    })],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                // Tonemapped output has no depth; markers draw unconditionally.
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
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
    }
}

impl RenderFeature for LightMarkers {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::LIGHT_MARKERS;

    fn enabled(
        _pass: ForwardPass,
        r: &Renderer,
        ctx: &crate::frame::context::FrameCtx<'_>,
    ) -> bool {
        r.light_markers.enabled && !ctx.snapshot.point_lights.is_empty()
    }

    fn encode(
        pass: ForwardPass,
        r: &mut Renderer,
        ctx: &mut FrameCtx<'_>,
        enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        debug_assert_eq!(pass, ForwardPass::LightMarkers);
        r.light_markers_pass(ctx, enc);
    }
}

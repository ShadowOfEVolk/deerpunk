//! G-buffer debug view (`r_gbuffer_debug 1|2`): the tonemap slot draws one
//! of the geometry prepass's colour targets — normals (remapped to the
//! visible range) or albedo — instead of the tonemapped scene, so the
//! buffers the screen-space passes consume can be inspected. Engine-internal
//! fullscreen pass (embedded WGSL, like the AO compute shaders); off is
//! today's tonemap path with an unchanged pipeline selection.

use crate::renderer::Renderer;

/// `gbuffer_debug.wgsl`, embedded for the pipeline and the parse test.
pub(crate) const GBUFFER_DEBUG_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/gbuffer_debug.wgsl");

/// Debug-view mode of `r_gbuffer_debug` showing the albedo target (1 shows
/// the normal target; the WGSL mirrors both values).
pub(crate) const DEBUG_ALBEDO: u32 = 2;

/// Mirrors `DebugUniform` of `gbuffer_debug.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DebugUniform {
    screen: [f32; 2],
    mode: u32,
    _pad: u32,
}

/// Pipeline + bind resources of the debug view; built lazily (the target
/// format is only known at first frame) and rebuilt on a format change.
pub(crate) struct GbufferDebug {
    bg_layout: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    linear_sampler: wgpu::Sampler,
    pipeline: Option<wgpu::RenderPipeline>,
    pipeline_format: Option<wgpu::TextureFormat>,
}

impl GbufferDebug {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gbuffer debug bg layout"),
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
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<DebugUniform>() as u64),
                    },
                    count: None,
                },
            ],
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gbuffer debug uniform"),
            size: size_of::<DebugUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("gbuffer debug sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            bg_layout,
            uniform_buf,
            linear_sampler,
            pipeline: None,
            pipeline_format: None,
        }
    }

    fn ensure_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.pipeline.is_some() && self.pipeline_format == Some(format) {
            return;
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gbuffer debug shader"),
            source: wgpu::ShaderSource::Wgsl(GBUFFER_DEBUG_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gbuffer debug pipeline layout"),
            bind_group_layouts: &[Some(&self.bg_layout)],
            immediate_size: 0,
        });
        self.pipeline = Some(
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("gbuffer debug pipeline"),
                layout: Some(&layout),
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
                        blend: None,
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

impl Renderer {
    /// Draw the chosen G-buffer target into the tonemap's destination.
    /// `false` when this frame ran no geometry prepass (`r_gbuffer 0`, empty
    /// opaque run): the caller falls back to the tonemap. Runs in the tonemap
    /// slot, so the LDR post chain still processes the image after it.
    pub(crate) fn pass_gbuffer_debug(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        dst_view: &wgpu::TextureView,
        w: u32,
        h: u32,
        format: wgpu::TextureFormat,
    ) -> bool {
        let Some((normal, albedo)) = self.gbuffer_debug_views.as_ref() else {
            return false;
        };
        let mode = self.gbuffer_debug;
        self.gbuffer_debug_view
            .ensure_pipeline(&self.gpu.device, format);
        let debug = &self.gbuffer_debug_view;
        let pipeline = debug
            .pipeline
            .as_ref()
            .expect("pipeline ensured above")
            .clone();
        let src = if mode == DEBUG_ALBEDO { albedo } else { normal };
        let bg = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gbuffer debug bg"),
                layout: &debug.bg_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&debug.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: debug.uniform_buf.as_entire_binding(),
                    },
                ],
            });
        self.gpu.queue.write_buffer(
            &debug.uniform_buf,
            0,
            bytemuck::bytes_of(&DebugUniform {
                screen: [w as f32, h as f32],
                mode,
                _pad: 0,
            }),
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("gbuffer debug"),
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
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_shader_parses() {
        naga::front::wgsl::parse_str(GBUFFER_DEBUG_WGSL).expect("parse gbuffer_debug.wgsl");
    }
}

//! G-buffer debug view (`r_gbuffer_debug 1|2`): the tonemap slot draws one
//! of the geometry prepass's colour targets — normals (remapped to the
//! visible range) or albedo — instead of the tonemapped scene, so the
//! buffers the screen-space passes consume can be inspected. Engine-internal
//! fullscreen pass (embedded WGSL, like the AO compute shaders); off is
//! today's tonemap path with an unchanged pipeline selection.


/// `gbuffer_debug.wgsl`, embedded for the pipeline and the parse test.
pub(crate) const GBUFFER_DEBUG_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/gbuffer_debug.wgsl");

/// Debug-view mode of `r_gbuffer_debug` showing the albedo target (1 shows
/// the normal target; the WGSL mirrors both values).
pub(crate) const DEBUG_ALBEDO: u32 = 2;

/// Mirrors `DebugUniform` of `gbuffer_debug.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DebugUniform {
    pub(crate) screen: [f32; 2],
    pub(crate) mode: u32,
    pub(crate) _pad: u32,
}

/// Pipeline + bind resources of the debug view; built lazily (the target
/// format is only known at first frame) and rebuilt on a format change.
pub(crate) struct GbufferDebug {
    pub(crate) bg_layout: wgpu::BindGroupLayout,
    pub(crate) uniform_buf: wgpu::Buffer,
    pub(crate) linear_sampler: wgpu::Sampler,
    pub(crate) pipeline: Option<wgpu::RenderPipeline>,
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

    pub(crate) fn ensure_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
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


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_shader_parses() {
        naga::front::wgsl::parse_str(GBUFFER_DEBUG_WGSL).expect("parse gbuffer_debug.wgsl");
    }
}

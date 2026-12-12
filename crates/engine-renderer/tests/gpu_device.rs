//! Headless smoke test: the renderer's device request and the mesh fragment
//! stage's complete sampled texture budget must fit on a real adapter.

use deerpunk_engine_renderer::{texture_page_size, Gpu};

/// WGSL mirroring the mesh fragment stage's texture budget: a full page
/// (non-uniformly indexed) plus the other sampled textures in groups 2 and 3.
/// This exercises pipeline layout validation and backend shader compilation.
const MESH_FRAGMENT_BUDGET_WGSL: &str = "
enable wgpu_binding_array;

const PAGE_SIZE: u32 = $PAGE_SIZE;
@group(1) @binding(1) var u_textures: binding_array<texture_2d<f32>, PAGE_SIZE>;
@group(1) @binding(2) var u_sampler: sampler;
@group(2) @binding(1) var shadow_tex: texture_depth_2d_array;
@group(2) @binding(2) var shadow_cmp: sampler_comparison;
@group(2) @binding(4) var ao_tex: texture_2d<f32>;
@group(2) @binding(9) var ddgi_irradiance: texture_2d<f32>;
@group(2) @binding(10) var ddgi_distance: texture_2d<f32>;
@group(2) @binding(13) var scene_color: texture_2d<f32>;
@group(3) @binding(1) var decals: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    // Non-uniform slot: per-draw data, explicit derivatives required.
    let slot = u32(frag.x) % PAGE_SIZE;
    let uv = frag.xy * 0.001;
    let albedo = textureSampleGrad(
        u_textures[slot], u_sampler, uv, dpdx(uv), dpdy(uv));
    let ao = textureLoad(ao_tex, vec2<i32>(0), 0);
    let shadow = textureSampleCompare(
        shadow_tex, shadow_cmp, vec2<f32>(0.5), 0, 0.5);
    let ddgi = textureSampleLevel(ddgi_irradiance, u_sampler, uv, 0.0)
        + textureSampleLevel(ddgi_distance, u_sampler, uv, 0.0);
    return albedo * ao * shadow + ddgi
        + textureSample(scene_color, u_sampler, uv)
        + textureSample(decals, u_sampler, uv);
}
";

#[test]
fn renderer_device_and_mesh_texture_budget_hold_headless() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter_available =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .is_ok();
    if !adapter_available {
        eprintln!("gpu_device: no GPU adapter, skipped");
        return;
    }

    let gpu = Gpu::new(&instance, None);
    let page_size = texture_page_size(&gpu.device);
    let adapter = gpu.adapter.get_info();
    eprintln!(
        "gpu_device: {} [{:?}], texture page size {page_size}",
        adapter.name, adapter.backend,
    );
    gpu.device.on_uncaptured_error(std::sync::Arc::new(|err| {
        panic!("mesh texture budget validation failed: {err}");
    }));

    let texture_set_bgl = gpu
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smoke texture set"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: std::num::NonZeroU32::new(page_size),
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
    let stage_extras_bgl = gpu
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smoke stage extras"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 13,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
    let decal_bgl = gpu
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smoke decals"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
    let module = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smoke mesh fragment budget"),
            source: wgpu::ShaderSource::Wgsl(
                MESH_FRAGMENT_BUDGET_WGSL
                    .replace("$PAGE_SIZE", &format!("{page_size}u"))
                    .into(),
            ),
        });
    let layout = gpu
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smoke mesh pipeline layout"),
            bind_group_layouts: &[
                None,
                Some(&texture_set_bgl),
                Some(&stage_extras_bgl),
                Some(&decal_bgl),
            ],
            immediate_size: 0,
        });
    // Pipeline creation validates the whole per-stage resource budget.
    let _pipeline = gpu
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smoke mesh pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main".into()),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main".into()),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
}

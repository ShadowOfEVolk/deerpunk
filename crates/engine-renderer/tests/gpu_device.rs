//! Headless smoke test: the renderer's device request and the mesh fragment
//! stage's complete sampled texture budget must fit on a real adapter.

use deerpunk_engine_renderer::{
    texture_page_size, Gpu, MaterialAllocator, MaterialGpuEntry, UploadStats,
};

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

#[test]
fn material_allocator_upload_accounting() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    if pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .is_err()
    {
        eprintln!("gpu_device: no GPU adapter, skipped");
        return;
    }
    let gpu = Gpu::new(&instance, None);
    let row_bytes = size_of::<MaterialGpuEntry>() as u64;
    let mut alloc = MaterialAllocator::new(&gpu.device);

    // Unchanged start: nothing uploaded yet, and the pending construction
    // row (the white default) is visible on the first flush, exactly once.
    assert_eq!(alloc.upload_stats, UploadStats::default());
    alloc.flush(&gpu.queue);
    alloc.flush(&gpu.queue);
    assert_eq!(alloc.upload_stats.full_writes, 1);

    let entry = MaterialGpuEntry {
        color: [0.8, 0.2, 0.1, 1.0],
        params: [0.0, 0.5, 0.0, 0.0],
        albedo_idx: 0,
        normal_idx: 0,
        orm_idx: 0,
        emissive_idx: 0,
        emission: [0.0; 4],
        sun_dir: [0.0, 0.0, 1.0, 0.0],
        ambient: [0.0; 4],
        custom0: [0.0; 4],
        custom1: [0.0; 4],
        custom2: [0.0; 4],
        data_maps: [0; 4],
    };

    // Append: single-row write, table stays clean.
    let first = alloc.ensure_uploaded_raw(&gpu.device, &gpu.queue, &entry);
    assert_eq!(first, 1);
    assert_eq!(
        alloc.upload_stats,
        UploadStats {
            row_writes: 1,
            full_writes: 1,
            growths: 0
        }
    );

    // Row reuse after free: also a single-row write, no growth, no full table.
    alloc.free_row(first);
    assert_eq!(
        alloc.ensure_uploaded_raw(&gpu.device, &gpu.queue, &entry),
        1
    );
    assert_eq!(
        alloc.upload_stats,
        UploadStats {
            row_writes: 2,
            full_writes: 1,
            growths: 0
        }
    );

    // Growth past the initial capacity: buffer doubles, one full upload
    // happens inside the call so every row is visible on the next draw, and
    // the generation bump forces a bind-group rebuild.
    let capacity_rows = alloc.buffer_bytes() / row_bytes;
    for _ in 0..capacity_rows {
        alloc.ensure_uploaded_raw(&gpu.device, &gpu.queue, &entry);
    }
    assert_eq!(alloc.upload_stats.growths, 1);
    assert_eq!(alloc.upload_stats.full_writes, 2);
    assert_eq!(alloc.generation, 1);
    assert_eq!(alloc.buffer_bytes(), capacity_rows * 2 * row_bytes);
    assert_eq!(alloc.len() as u64, capacity_rows + 2);
    // Post-growth append is a normal single-row write again; the table is
    // clean so flush is a no-op (unchanged frame uploads nothing).
    alloc.ensure_uploaded_raw(&gpu.device, &gpu.queue, &entry);
    alloc.flush(&gpu.queue);
    // 62 of the 64 loop appends fit the old buffer, the 63rd call grows it,
    // the 64th plus the trailing append are single-row writes: 2 + 62 + 2.
    assert_eq!(
        alloc.upload_stats,
        UploadStats {
            row_writes: 66,
            full_writes: 2,
            growths: 1
        }
    );
}

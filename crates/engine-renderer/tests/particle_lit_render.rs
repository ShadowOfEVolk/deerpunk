//! Real-adapter A/B for the particle `lit` path: render the production
//! billboard shader offscreen with one instance `lit = 1` and one
//! `lit = 0`, then compare the read-back pixels. The lit pixel is the
//! unlit color × (ambient + sun·N); a sun the surface faces away from
//! leaves only the ambient, so the two must differ. Skips when no adapter
//! is available (same contract as `gpu_device.rs`).

use deerpunk_engine_renderer::Gpu;
use wgpu::util::DeviceExt;

/// Particle view uniform (group 0), matching `ParticleViewUniform` and the
/// WGSL `ParticleView`: 112 bytes, no padding.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ParticleView {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir: [f32; 4],
    ambient: [f32; 4],
}

/// Quad vertex: `corner float2` + `uv float2` (mirrors `QuadVertex`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct QuadVertex {
    corner: [f32; 2],
    uv: [f32; 2],
}

/// Instance payload, mirroring `GpuParticle` (72 bytes, `trail` last).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuParticle {
    center: [f32; 3],
    normal: [f32; 3],
    half: f32,
    rot: f32,
    uv_rect: [f32; 4],
    tint: [u8; 4],
    lit: f32,
    ambient_index: u32,
    trail: [f32; 3],
}

const _: () = assert!(std::mem::size_of::<ParticleView>() == 112);
const _: () = assert!(std::mem::size_of::<GpuParticle>() == 72);

/// The production shader (dither include expanded) exactly as the renderer
/// compiles it.
fn particle_shader_wgsl() -> String {
    const SHADER: &str = include_str!(
        "../../engine-resource/assets/internal/shaders/particles/billboard_instanced.wgsl"
    );
    const DITHER: &str =
        include_str!("../../engine-resource/assets/internal/shaders/inc/dither.wgsl");
    const INCLUDE: &str = "#include \"internal://shaders/inc/dither.wgsl\"";
    let expanded = SHADER.replacen(INCLUDE, DITHER, 1);
    deerpunk_engine_common::material::ShaderPreprocessor::process(&expanded, &[])
        .expect("particle shader preprocess")
        .wgsl
}

/// Render one instance offscreen and return the center pixel `[r, g, b, a]`.
fn render_one(gpu: &Gpu, lit: f32, grid: [f32; 4]) -> [u8; 4] {
    let device = &gpu.device;
    let queue = &gpu.queue;
    const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
    const SIZE: u32 = 8;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("particle lit A/B shader"),
        source: wgpu::ShaderSource::Wgsl(particle_shader_wgsl().into()),
    });

    // Group 0: the view uniform. Group 1: the bound sprite texture + sampler.
    // Group 2: the GPU light grid result buffer (one slot here).
    let view_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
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
    let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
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
        ],
    });

    // Ground-aligned quad in the z = 0 plane (normal +Z); identity view_proj
    // maps it to the full screen. Sun points along +X, so `dot(N, L) = 0`:
    // the lit pixel keeps only the ambient.
    let view = ParticleView {
        view_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
        camera_pos: [0.0; 4],
        sun_dir: [1.0, 0.0, 0.0, 1.0],
        ambient: [0.2, 0.2, 0.2, 0.0],
    };
    let view_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&view),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let view_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &view_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: view_buf.as_entire_binding(),
        }],
    });

    let grid_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let grid_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&[grid]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let grid_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &grid_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: grid_buf.as_entire_binding(),
        }],
    });

    let white = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        white.as_image_copy(),
        &[255, 255, 255, 255],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: None,
            rows_per_image: None,
        },
        white.size(),
    );
    let white_view = white.create_view(&Default::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());
    let tex_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &tex_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&white_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&view_bgl), Some(&tex_bgl), Some(&grid_bgl)],
                immediate_size: 0,
            }),
        ),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[
                Some(wgpu::VertexBufferLayout {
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
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuParticle>() as u64,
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
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 60,
                            shader_location: 10,
                        },
                    ],
                }),
            ],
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
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });

    let quad = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&[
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
        ]),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&[0u16, 1, 2, 2, 1, 3]),
        usage: wgpu::BufferUsages::INDEX,
    });
    let instance = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&GpuParticle {
            center: [0.0; 3],
            normal: [0.0, 0.0, 1.0],
            half: 1.0,
            rot: 0.0,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            tint: [128, 128, 128, 255],
            lit,
            ambient_index: 0,
            trail: [0.0; 3],
        }),
        usage: wgpu::BufferUsages::VERTEX,
    });

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&Default::default());

    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        // 256-byte-aligned row stride × rows.
        size: 256 * SIZE as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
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
        pass.set_bind_group(0, &view_bg, &[]);
        pass.set_bind_group(1, &tex_bg, &[]);
        pass.set_bind_group(2, &grid_bg, &[]);
        pass.set_vertex_buffer(0, quad.slice(..));
        pass.set_vertex_buffer(1, instance.slice(..));
        pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..6, 0, 0..1);
    }
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(SIZE),
            },
        },
        target.size(),
    );
    queue.submit([encoder.finish()]);

    let (tx, rx) = std::sync::mpsc::channel();
    readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    rx.recv().expect("map callback").expect("map");

    // Center pixel of an 8×8 target: byte offset (4 * 256) + 4 * 4.
    let data = readback.slice(..).get_mapped_range().expect("mapped range");
    let px: [u8; 4] = data[4 * 256 + 4 * 4..4 * 256 + 4 * 4 + 4]
        .try_into()
        .unwrap();
    drop(data);
    readback.unmap();
    px
}

#[test]
fn lit_shades_by_sun_ambient_and_unlit_is_unchanged() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    if pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .is_err()
    {
        eprintln!("particle_lit_render: no GPU adapter, skipped");
        return;
    }
    let gpu = Gpu::new(&instance, None);

    let unlit = render_one(&gpu, 0.0, [0.0; 4]);
    // Lit, no valid local sample → scene ambient fallback (0.2).
    let lit_fallback = render_one(&gpu, 1.0, [0.0; 4]);
    // Lit, valid local grid sample (0.4) → replaces the scene ambient.
    let lit_local = render_one(&gpu, 1.0, [0.4, 0.4, 0.4, 1.0]);
    // Lit, valid *black* local sample → black, not the ambient fallback.
    let lit_black = render_one(&gpu, 1.0, [0.0, 0.0, 0.0, 1.0]);

    // Unlit: the sprite's own tint (0.5 gray) — the lighting factor is 1.
    assert_eq!(unlit[3], 255);
    assert!(
        (unlit[0] as i32 - 128).abs() <= 2,
        "unlit stays the tint color, got {unlit:?}"
    );
    // Lit fallback: sun faces away (dot = 0), so only the ambient (0.2)
    // multiplies: 0.5 × 0.2 ≈ 0.1 → ~26. Clearly darker than unlit.
    assert!(
        (lit_fallback[0] as i32 - 26).abs() <= 4,
        "lit pixel is tint × ambient, got {lit_fallback:?}"
    );
    assert!(
        lit_fallback[0] < unlit[0] - 50,
        "lit must differ from unlit"
    );
    // Local sample wins over the scene ambient: 0.5 × 0.4 = 0.2 → ~51.
    assert!(
        (lit_local[0] as i32 - 51).abs() <= 4,
        "lit pixel is tint × local grid ambient, got {lit_local:?}"
    );
    assert!(
        lit_local[0] > lit_fallback[0] + 10,
        "valid local sample must override the fallback"
    );
    // A valid black sample stays black — distinct from the ambient fallback.
    assert_eq!(
        lit_black[0], 0,
        "valid black grid must not fall back to the scene ambient"
    );
    assert!(
        lit_fallback[0] > lit_black[0] + 10,
        "black local sample must differ from the fallback"
    );
}

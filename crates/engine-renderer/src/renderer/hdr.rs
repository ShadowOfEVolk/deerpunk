//! HDR color target, tonemap pipeline, and auto-exposure (eye adaptation)
//! probe: the frame's `bloom` pass downsamples the HDR target into a 64x64
//! log-luminance texture, the submit tail copies it into a staging buffer,
//! and a later frame consumes the readback to steer exposure.

use std::mem::size_of;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};

use super::Globals;

/// WGSL `LuminanceParams` (`gamedir/shaders/luminance.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct LuminanceParams {
    source_texel: [f32; 2],
    mode: f32,
    _pad: f32,
}
const _: () = assert!(size_of::<LuminanceParams>() == 16);

/// Probe step 1 renders at 256x256 (`luminance.wgsl` mode 0), step 2 at
/// 64x64 (mode 1); the shader hardcodes both sizes.
const LUM_PROBE_W: u32 = 256;
const LUM_PROBE_H: u32 = 256;
const LUM_OUT: u32 = 64;

/// Auto-exposure average clamp, `ln(0.02)..ln(64)`.
const LN_MIN_LUM: f32 = -3.912;
const LN_MAX_LUM: f32 = 4.159;
/// Target exposure clamp.
const EXPOSURE_MIN: f32 = 1.0 / 32.0;
const EXPOSURE_MAX: f32 = 32.0;
/// Adaptation time constants: the eye darkens (scene got brighter, exposure
/// goes down) faster than it light-adapts.
const TAU_DARKEN: f32 = 0.2;
const TAU_BRIGHTEN: f32 = 0.6;
/// Wall-clock cap on one adaptation step (paused frames, frame stepping).
const MAX_ADAPT_DT: f32 = 0.1;

pub(crate) struct Hdr {
    pub(crate) format: wgpu::TextureFormat,
    pub(crate) texture: Option<wgpu::Texture>,
    pub(crate) view: Option<wgpu::TextureView>,
    /// Snapshot of the opaque-scene result the transparent mesh stream
    /// samples for refraction: the mesh pass copies HDR → scene color right
    /// before encoding the transparent pass (reading the render target it
    /// writes would be a feedback hazard). Same size/format as the HDR
    /// texture; recreated with it.
    pub(crate) scene_color_texture: Option<wgpu::Texture>,
    pub(crate) scene_color_view: Option<wgpu::TextureView>,
    /// Bumped whenever the scene color texture is recreated; the lights bind
    /// groups cache its view and rebuild on the change.
    pub(crate) scene_color_version: u64,
    /// Linear LDR tonemap target (`Rgba16Float`); the post-fx compositor
    /// samples it while its chain is active.
    pub(crate) ldr_texture: Option<wgpu::Texture>,
    pub(crate) ldr_view: Option<wgpu::TextureView>,
    pub(crate) tonemap_bg_layout: wgpu::BindGroupLayout,
    pub(crate) tonemap_pipeline: Option<wgpu::RenderPipeline>,
    pub(crate) tonemap_pipeline_format: Option<wgpu::TextureFormat>,
    pub(crate) tonemap_uniform_buf: wgpu::Buffer,
    pub(crate) exposure_override: Option<f32>,
    /// `r_exposure_compensation` (EV) applied in auto-exposure mode.
    pub(crate) exposure_compensation: f32,
    pub(crate) exposure: f32,
    pub(crate) target_exposure: f32,
    /// 1.0 = Reinhard.
    pub(crate) tonemap_mode: f32,

    /// 64x64 `R32Float` log-luminance probe result (step 2 output), copied
    /// into `lum_staging_buf` at submit.
    pub(crate) lum_texture: Option<wgpu::Texture>,
    pub(crate) lum_view: Option<wgpu::TextureView>,
    /// 256x256 `R32Float` log-luminance intermediate (step 1 output).
    pub(crate) lum_tex_256: wgpu::Texture,
    pub(crate) lum_view_256: wgpu::TextureView,
    pub(crate) lum_bg_layout: wgpu::BindGroupLayout,
    pub(crate) lum_pipeline: Option<wgpu::RenderPipeline>,
    /// Two `LuminanceParams` slots: mode 0 at 0, mode 1 at 16.
    pub(crate) lum_uniform_buf: wgpu::Buffer,
    /// Probe bind groups: HDR → 256² and 256² → 64². Dropped when the HDR
    /// texture is recreated (they hold its view).
    pub(crate) lum_bg_hdr: Option<wgpu::BindGroup>,
    pub(crate) lum_bg_256: Option<wgpu::BindGroup>,
    pub(crate) lum_staging_buf: wgpu::Buffer,
    /// The frame's passes encoded the probe; the submit tail copies it.
    pub(crate) lum_probe_encoded: bool,
    pub(crate) lum_readback_rx:
        Option<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    /// Staging buffer `map_async` in flight (at most one readback at a time).
    pub(crate) lum_readback_pending: bool,
    pub(crate) lum_log_avg: f32,
    /// Normalised centre-weighted Gaussian weights over the 64x64 probe
    /// (sigma = 0.35 of the half-extent), precomputed in [`Hdr::new`].
    pub(crate) lum_weights: Vec<f32>,
    /// Time of the last consumed lum sample; `None` = next sample snaps.
    pub(crate) last_sample_time: Option<Instant>,
}

impl Hdr {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let tonemap_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap bg layout"),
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
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Bloom mip 0 (or the 1x1 black dummy when bloom is off).
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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
        let tonemap_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tonemap uniform"),
            size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lum_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lum probe bg layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let lum_tex_256 = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("luminance 256x256"),
            size: wgpu::Extent3d {
                width: LUM_PROBE_W,
                height: LUM_PROBE_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let lum_view_256 = lum_tex_256.create_view(&wgpu::TextureViewDescriptor::default());
        let lum_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lum probe uniform"),
            // Two slots striding `min_uniform_buffer_offset_alignment`.
            size: 2 * 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lum_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lum_staging"),
            size: (LUM_OUT * LUM_OUT * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Centre-weighted spot-meter weighting: sigma = 0.35 of the 32 px
        // half-extent, normalised to sum 1.
        let sigma = 0.35 * (LUM_OUT as f32 / 2.0);
        let mut lum_weights = Vec::with_capacity((LUM_OUT * LUM_OUT) as usize);
        let mut weight_sum = 0.0f32;
        for y in 0..LUM_OUT {
            for x in 0..LUM_OUT {
                let dx = x as f32 - (LUM_OUT as f32 - 1.0) / 2.0;
                let dy = y as f32 - (LUM_OUT as f32 - 1.0) / 2.0;
                let w = (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
                weight_sum += w;
                lum_weights.push(w);
            }
        }
        for w in &mut lum_weights {
            *w /= weight_sum;
        }
        Self {
            format: wgpu::TextureFormat::Rgba16Float,
            texture: None,
            view: None,
            scene_color_texture: None,
            scene_color_view: None,
            scene_color_version: 0,
            ldr_texture: None,
            ldr_view: None,
            tonemap_bg_layout,
            tonemap_pipeline: None,
            tonemap_pipeline_format: None,
            tonemap_uniform_buf,
            exposure_override: None,
            exposure_compensation: 0.0,
            exposure: 1.0,
            target_exposure: 1.0,
            tonemap_mode: 1.0,
            lum_texture: None,
            lum_view: None,
            lum_tex_256,
            lum_view_256,
            lum_bg_layout,
            lum_pipeline: None,
            lum_uniform_buf,
            lum_bg_hdr: None,
            lum_bg_256: None,
            lum_staging_buf,
            lum_probe_encoded: false,
            lum_readback_rx: None,
            lum_readback_pending: false,
            lum_log_avg: 0.0,
            lum_weights,
            last_sample_time: None,
        }
    }
}

impl super::Renderer {
    /// HDR color target at the scene size (`scene_w × scene_h`, see
    /// [`Renderer::scene_size`]) and the LDR tonemap target at the output
    /// size (`out_w × out_h`): the tonemap samples the HDR by normalized uv
    /// with a linear sampler, so one fullscreen pass up-samples the scaled
    /// scene to the output. Recreates a target only when its size moved and
    /// drops bind groups holding the old views (stale content otherwise).
    pub(in crate::renderer) fn ensure_hdr_texture(
        &mut self,
        scene_w: u32,
        scene_h: u32,
        out_w: u32,
        out_h: u32,
    ) {
        let hdr_recreate = match &self.hdr.texture {
            Some(tex) => tex.width() != scene_w || tex.height() != scene_h,
            None => true,
        };
        let ldr_recreate = match &self.hdr.ldr_texture {
            Some(tex) => tex.width() != out_w || tex.height() != out_h,
            None => true,
        };
        if !hdr_recreate && !ldr_recreate {
            return;
        }
        if hdr_recreate {
            let tex = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("hdr intermediate"),
                size: wgpu::Extent3d {
                    width: scene_w,
                    height: scene_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.hdr.format,
                // COPY_SRC: readbacks must not poison the copy encoder — a
                // texture without it fails the copy and drops every later
                // command in the encoder.
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            self.hdr.view = Some(tex.create_view(&wgpu::TextureViewDescriptor::default()));
            self.hdr.texture = Some(tex);
            // The probe bind group holds the HDR view.
            self.hdr.lum_bg_hdr = None;
            // Scene-color snapshot rides the HDR's lifecycle (same size and
            // format): TEXTURE_BINDING for the transparent stream, COPY_DST
            // for the mesh pass's copy. The lights bind groups hold its view.
            let scene_color = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scene color"),
                size: wgpu::Extent3d {
                    width: scene_w,
                    height: scene_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.hdr.format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            self.hdr.scene_color_view =
                Some(scene_color.create_view(&wgpu::TextureViewDescriptor::default()));
            self.hdr.scene_color_texture = Some(scene_color);
            self.hdr.scene_color_version += 1;
        }
        if ldr_recreate {
            // Linear LDR tonemap target for the post chain (output size: the
            // chain runs at native resolution on top of the up-sampled scene).
            let ldr_tex = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("ldr intermediate"),
                size: wgpu::Extent3d {
                    width: out_w,
                    height: out_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    // The post chain copies it into its previous-frame
                    // history texture when a postfx effect samples t_history.
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            self.hdr.ldr_view = Some(ldr_tex.create_view(&wgpu::TextureViewDescriptor::default()));
            self.hdr.ldr_texture = Some(ldr_tex);
        }
        // The tonemap bind group holds the HDR view, the chain's first bind
        // group the LDR view — both would sample the replaced texture.
        self.postfx.invalidate_tonemap_bind();
        self.post.chain_mut().invalidate_size();

        // Create 64x64 luminance texture (for auto-exposure readback)
        let lum_tex = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("luminance 64x64"),
            size: wgpu::Extent3d {
                width: LUM_OUT,
                height: LUM_OUT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        self.hdr.lum_view = Some(lum_tex.create_view(&wgpu::TextureViewDescriptor::default()));
        self.hdr.lum_texture = Some(lum_tex);
    }

    pub(in crate::renderer) fn ensure_tonemap_pipeline(
        &mut self,
        surface_format: wgpu::TextureFormat,
    ) {
        if self.hdr.tonemap_pipeline.is_some()
            && self.hdr.tonemap_pipeline_format == Some(surface_format)
        {
            return;
        }
        let shader = self
            .gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("tonemap shader"),
                source: wgpu::ShaderSource::Wgsl(self.shaders.tonemap.clone().into()),
            });
        let layout = self
            .gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("tonemap pipeline layout"),
                bind_group_layouts: &[Some(&self.hdr.tonemap_bg_layout)],
                immediate_size: 0,
            });
        let pipeline = self
            .gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("tonemap pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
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
                        format: surface_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
        self.hdr.tonemap_pipeline = Some(pipeline);
        self.hdr.tonemap_pipeline_format = Some(surface_format);
    }

    /// Auto-exposure stats: `(effective exposure, target exposure,
    /// average log luminance)` for `r_speeds`.
    pub fn auto_exposure_stats(&self) -> (f32, f32, f32) {
        (
            self.hdr.exposure,
            self.hdr.target_exposure,
            self.hdr.lum_log_avg,
        )
    }

    /// True while `r_exposure >= 0` pins the exposure (auto-exposure off).
    pub fn exposure_override_active(&self) -> bool {
        self.hdr.exposure_override.is_some()
    }

    pub fn set_exposure_override(&mut self, v: Option<f32>) {
        // Returning to auto: the next consumed sample snaps to the scene
        // brightness instead of adapting from the stale fixed value.
        if v.is_none() && self.hdr.exposure_override.is_some() {
            self.hdr.last_sample_time = None;
        }
        self.hdr.exposure_override = v;
        if let Some(e) = v {
            self.hdr.exposure = e;
        }
    }

    pub fn set_exposure_compensation(&mut self, ev: f32) {
        self.hdr.exposure_compensation = ev;
    }

    pub fn set_tonemap_mode(&mut self, mode: f32) {
        self.hdr.tonemap_mode = mode;
    }

    /// Encode the two-step luminance probe (HDR → 256² → 64² log-lum) when
    /// exposure is automatic and no readback is in flight. The submit tail
    /// (`append_lum_copy_to_encoder`) copies the 64² result to the staging
    /// buffer and starts the `map_async`.
    pub(in crate::renderer) fn encode_lum_probe(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.hdr.exposure_override.is_some() || self.hdr.lum_readback_pending {
            return;
        }
        let Some(hdr_view) = self.hdr.view.clone() else {
            return;
        };
        let Some(lum_view) = self.hdr.lum_view.clone() else {
            return;
        };
        if self.hdr.lum_pipeline.is_none() {
            let shader = self
                .gpu
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("luminance shader"),
                    source: wgpu::ShaderSource::Wgsl(self.shaders.luminance.clone().into()),
                });
            let layout = self
                .gpu
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("lum probe pipeline layout"),
                    bind_group_layouts: &[Some(&self.hdr.lum_bg_layout)],
                    immediate_size: 0,
                });
            let pipeline =
                self.gpu
                    .device
                    .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("lum probe pipeline"),
                        layout: Some(&layout),
                        vertex: wgpu::VertexState {
                            module: &shader,
                            entry_point: Some("vs_fullscreen"),
                            compilation_options: Default::default(),
                            buffers: &[],
                        },
                        primitive: wgpu::PrimitiveState::default(),
                        depth_stencil: None,
                        multisample: wgpu::MultisampleState::default(),
                        fragment: Some(wgpu::FragmentState {
                            module: &shader,
                            entry_point: Some("fs_main"),
                            compilation_options: Default::default(),
                            targets: &[Some(wgpu::ColorTargetState {
                                format: wgpu::TextureFormat::R32Float,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                        }),
                        multiview_mask: None,
                        cache: None,
                    });
            self.hdr.lum_pipeline = Some(pipeline);
        }
        if self.hdr.lum_bg_hdr.is_none() || self.hdr.lum_bg_256.is_none() {
            let layout = &self.hdr.lum_bg_layout;
            let uniform = &self.hdr.lum_uniform_buf;
            let uniform_size =
                std::num::NonZeroU64::new(size_of::<LuminanceParams>() as u64).unwrap();
            let mk_bg = |device: &wgpu::Device, view: &wgpu::TextureView, offset: u64| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("lum probe bg"),
                    layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: uniform,
                                offset,
                                size: Some(uniform_size),
                            }),
                        },
                    ],
                })
            };
            let bg_hdr = mk_bg(&self.gpu.device, &hdr_view, 0);
            // Slot 1 striding `min_uniform_buffer_offset_alignment` (256 B).
            let bg_256 = mk_bg(&self.gpu.device, &self.hdr.lum_view_256, 256);
            self.hdr.lum_bg_hdr = Some(bg_hdr);
            self.hdr.lum_bg_256 = Some(bg_256);
        }

        let (hdr_w, hdr_h) = (hdr_view.texture().width(), hdr_view.texture().height());
        let mode0 = LuminanceParams {
            source_texel: [1.0 / hdr_w as f32, 1.0 / hdr_h as f32],
            mode: 0.0,
            _pad: 0.0,
        };
        let mode1 = LuminanceParams {
            source_texel: [1.0 / LUM_PROBE_W as f32, 1.0 / LUM_PROBE_H as f32],
            mode: 1.0,
            _pad: 0.0,
        };
        self.gpu
            .queue
            .write_buffer(&self.hdr.lum_uniform_buf, 0, bytemuck::bytes_of(&mode0));
        self.gpu
            .queue
            .write_buffer(&self.hdr.lum_uniform_buf, 256, bytemuck::bytes_of(&mode1));

        let pipeline = self.hdr.lum_pipeline.as_ref().unwrap().clone();
        // Step 1: HDR → 256² log-luminance.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("lum probe 256"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.hdr.lum_view_256,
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
            pass.set_bind_group(0, self.hdr.lum_bg_hdr.as_ref().unwrap(), &[]);
            pass.draw(0..3, 0..1);
        }
        // Step 2: 256² → 64².
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("lum probe 64"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &lum_view,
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
        pass.set_bind_group(0, self.hdr.lum_bg_256.as_ref().unwrap(), &[]);
        pass.draw(0..3, 0..1);
        self.hdr.lum_probe_encoded = true;
    }

    /// Copy the encoded probe result into the staging buffer when this
    /// frame's passes produced one; returns whether a copy was recorded.
    pub(in crate::renderer) fn append_lum_copy_to_encoder(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> bool {
        if !self.hdr.lum_probe_encoded {
            return false;
        }
        self.hdr.lum_probe_encoded = false;
        let Some(tex) = self.hdr.lum_texture.clone() else {
            return false;
        };
        encoder.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.hdr.lum_staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(LUM_OUT * 4),
                    rows_per_image: Some(LUM_OUT),
                },
            },
            wgpu::Extent3d {
                width: LUM_OUT,
                height: LUM_OUT,
                depth_or_array_layers: 1,
            },
        );
        true
    }

    /// Call immediately after `queue.submit` when this frame's encoder included a lum copy.
    pub(in crate::renderer) fn queue_lum_readback_after_submit(&mut self, copied: bool) {
        if !copied || self.hdr.lum_readback_pending {
            return;
        }
        let buf = self.hdr.lum_staging_buf.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        self.hdr.lum_readback_rx = Some(rx);
        buf.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.hdr.lum_readback_pending = true;
    }

    pub(in crate::renderer) fn process_lum_readback(&mut self) {
        if !self.hdr.lum_readback_pending {
            return;
        }
        let _ = self.gpu.device.poll(wgpu::PollType::Poll);
        let done = self
            .hdr
            .lum_readback_rx
            .as_ref()
            .map(|rx| rx.try_recv().is_ok())
            .unwrap_or(false);
        if !done {
            return;
        }
        let slice = self.hdr.lum_staging_buf.slice(..);
        let data = slice.get_mapped_range().expect("lum readback mapped");
        let values: &[f32] = bytemuck::cast_slice(&data);
        // Centre-weighted average of the log-luminance probe (the weights are
        // normalised, so this is a weighted geometric mean luminance).
        let mut avg_log = 0.0f32;
        let count = (LUM_OUT * LUM_OUT) as usize;
        for (i, &v) in values.iter().take(count).enumerate() {
            avg_log += v * self.hdr.lum_weights[i];
        }
        drop(data);
        self.hdr.lum_staging_buf.unmap();
        self.hdr.lum_readback_pending = false;
        self.hdr.lum_readback_rx = None;

        // A NaN average (a NaN HDR texel reached the probe) must not become
        // the exposure: keep the current one and wait for the next sample.
        if !avg_log.is_finite() {
            return;
        }
        self.hdr.lum_log_avg = avg_log.clamp(LN_MIN_LUM, LN_MAX_LUM);
        // Middle-grey metering: 18% grey maps to exposure 1 at EV 0.
        let key = 0.18 * (2.0f32).powf(self.hdr.exposure_compensation);
        self.hdr.target_exposure =
            (key / self.hdr.lum_log_avg.exp()).clamp(EXPOSURE_MIN, EXPOSURE_MAX);
        log::trace!(
            "[autoexp] lum_avg={:.4} key={:.4} target={:.3} exposure={:.3}",
            self.hdr.lum_log_avg.exp(),
            key,
            self.hdr.target_exposure,
            self.hdr.exposure
        );
        if self.hdr.exposure_override.is_some() {
            return;
        }
        // Adapt by elapsed time, not frames; the first sample snaps.
        let now = Instant::now();
        let (dt, snap) = match self.hdr.last_sample_time {
            None => (0.0, true),
            Some(t) => ((now - t).as_secs_f32().clamp(0.0, MAX_ADAPT_DT), false),
        };
        self.hdr.last_sample_time = Some(now);
        if snap {
            self.hdr.exposure = self.hdr.target_exposure;
            return;
        }
        let tau = if self.hdr.target_exposure < self.hdr.exposure {
            TAU_DARKEN
        } else {
            TAU_BRIGHTEN
        };
        self.hdr.exposure +=
            (self.hdr.target_exposure - self.hdr.exposure) * (1.0 - (-dt / tau).exp());
    }
}

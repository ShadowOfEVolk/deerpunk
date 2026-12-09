//! Progressive bloom: HDR prefilter → mip chain → additive tent upsample.
//!
//! The chain runs once per frame for the surface target (post phase) after
//! every camera has rendered into the HDR target; the tonemap pass composites
//! mip 0 into the scene (`hdr + bloom * r_bloom_intensity`) and samples the
//! FXAA neighbour taps through the same add. With bloom off the chain is
//! skipped and the tonemap binds a 1x1 black dummy with intensity 0.

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::Renderer;
use crate::renderer::feature::{PassDecl, RenderFeature};

/// Mip chain format; matches the HDR target.
const BLOOM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Mip levels stop shrinking at this size (per axis).
const MIN_MIP_SIZE: u32 = 8;
/// Hard cap on the chain (`r_bloom_mips` clamps 1..MAX_MIPS).
const MAX_MIPS: u32 = 8;

/// WGSL `BloomParams` (`gamedir/shaders/bloom_threshold.wgsl`). The shader's
/// natural layout packs the members at 0/8/12/16/20/24 (32 bytes); the
/// uniform struct rounds up to a 48-byte binding, mirrored here.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct BloomParams {
    /// 1/size of the source the taps space in (the HDR target).
    texel_size: [f32; 2],
    threshold: f32,
    knee: f32,
    clamp_max: f32,
    exposure: f32,
    _pad: [f32; 2],
    /// 32..48: uniform struct size rounding.
    _pad48: [f32; 4],
}
const _: () = assert!(size_of::<BloomParams>() == 48);

/// WGSL `BloomMipParams` (`gamedir/shaders/bloom_blur.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BloomMipParams {
    /// 1/size of the mip the taps space in: the source mip for downsamples,
    /// the destination mip for upsamples.
    texel_size: [f32; 2],
    /// 0 = 13-tap downsample, 1 = 9-tap tent upsample.
    mode: f32,
    _pad: f32,
}
const _: () = assert!(size_of::<BloomMipParams>() == 16);

/// One `Rgba16Float` texture + view per chain level. Mip 0 holds the final
/// bloom; the tonemap bind group samples its view.
struct MipChain {
    /// Mip 0 size (scene size / `downscale`).
    width: u32,
    height: u32,
    mips: u32,
    views: Vec<wgpu::TextureView>,
    /// Source bind groups for the downsample passes: `down_src_bgs[s]` reads
    /// mip `s`, produces mip `s + 1`, uniform slice `s + 1`.
    down_src_bgs: Vec<wgpu::BindGroup>,
    /// Source bind groups for the tent upsample passes: `up_src_bgs[s]` reads
    /// mip `s`, produces mip `s - 1`, uniform slice `MAX_MIPS + s - 1`.
    up_src_bgs: Vec<wgpu::BindGroup>,
    /// HDR → mip 0 bind group.
    prefilter_bg: wgpu::BindGroup,
}

pub(crate) struct Bloom {
    pub(crate) enabled: bool,
    pub(crate) intensity: f32,
    pub(crate) threshold: f32,
    pub(crate) knee: f32,
    pub(crate) mip_count: u32,
    pub(crate) downscale: u32,
    pub(crate) clamp_max: f32,

    sampler: wgpu::Sampler,
    prefilter_bg_layout: wgpu::BindGroupLayout,
    mip_bg_layout: wgpu::BindGroupLayout,
    /// Uniform written every frame (threshold / clamp / exposure move).
    prefilter_uniform: wgpu::Buffer,
    /// One static `BloomMipParams` slot per (mip, direction): slot `i` = the
    /// downsample producing mip `i`, slot `MAX_MIPS + i` = the tent
    /// upsample producing mip `i`. Written once at chain build. Slots stride
    /// `min_uniform_buffer_offset_alignment` (256 B), not the 16 B struct.
    mip_uniform: wgpu::Buffer,
    prefilter_pipeline: Option<wgpu::RenderPipeline>,
    down_pipeline: Option<wgpu::RenderPipeline>,
    up_pipeline: Option<wgpu::RenderPipeline>,
    chain: Option<MipChain>,
    /// The tonemap bind group samples mip 0 (or the dummy); set when the
    /// chain or the enabled state changed so it rebuilds with the new view.
    bind_dirty: bool,
}

impl Bloom {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bloom sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let texture_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sampler_entry = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let uniform_entry = |min_size: u64| wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: Some(std::num::NonZeroU64::new(min_size).unwrap()),
            },
            count: None,
        };
        let prefilter_bg_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("bloom prefilter bg layout"),
                entries: &[
                    texture_entry,
                    sampler_entry,
                    uniform_entry(size_of::<BloomParams>() as u64),
                ],
            });
        let mip_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom mip bg layout"),
            entries: &[
                texture_entry,
                sampler_entry,
                uniform_entry(size_of::<BloomMipParams>() as u64),
            ],
        });
        let prefilter_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bloom prefilter uniform"),
            size: size_of::<BloomParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mip_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bloom mip uniform"),
            // Slots stride `min_uniform_buffer_offset_alignment` (256 B).
            size: 2 * MAX_MIPS as u64 * 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            enabled: true,
            intensity: 0.05,
            threshold: 1.0,
            knee: 0.5,
            mip_count: 6,
            downscale: 2,
            clamp_max: 16.0,
            sampler,
            prefilter_bg_layout,
            mip_bg_layout,
            prefilter_uniform,
            mip_uniform,
            prefilter_pipeline: None,
            down_pipeline: None,
            up_pipeline: None,
            chain: None,
            bind_dirty: true,
        }
    }

    /// Drop pipelines and the chain (shader hot reload, structural settings).
    pub(crate) fn invalidate(&mut self) {
        self.prefilter_pipeline = None;
        self.down_pipeline = None;
        self.up_pipeline = None;
        self.chain = None;
        self.bind_dirty = true;
    }

    /// `(bloom mip 0 view, intensity)` for the tonemap bind group: `None`
    /// (the engine binds a 1x1 black dummy with intensity 0) while bloom is
    /// off or the chain does not exist.
    pub(crate) fn tonemap_input(&self) -> (Option<&wgpu::TextureView>, f32) {
        match &self.chain {
            Some(chain) if self.enabled => (Some(&chain.views[0]), self.intensity),
            _ => (None, 0.0),
        }
    }

    /// Consume the bind-dirty flag (tonemap bind group must rebuild).
    pub(crate) fn take_bind_dirty(&mut self) -> bool {
        std::mem::take(&mut self.bind_dirty)
    }

    /// Texture bytes of the live mip chain (`r_speeds` VRAM report).
    pub(crate) fn chain_texture_bytes(&self) -> u64 {
        match &self.chain {
            Some(chain) => chain
                .views
                .iter()
                .map(|view| {
                    let tex = view.texture();
                    let bpp = 8; // Rgba16Float
                    (tex.width() as u64) * (tex.height() as u64) * bpp
                })
                .sum(),
            None => 0,
        }
    }
}

/// Chain level `level`, each halving clamped at [`MIN_MIP_SIZE`].
fn mip_size(width: u32, height: u32, level: u32) -> (u32, u32) {
    let half = |v: u32| (v >> level).max(MIN_MIP_SIZE);
    (half(width), half(height))
}

/// Byte offset of mip uniform slot `slot` in `mip_uniform`: slots stride
/// `min_uniform_buffer_offset_alignment` (256 B on every backend we ship).
fn slot_offset(slot: u32) -> u64 {
    u64::from(slot) * 256
}

/// Scalar bloom tuning (`r_bloom_*` cvars, applied per frame via uniform).
pub struct BloomTuning {
    pub intensity: f32,
    pub threshold: f32,
    pub knee: f32,
    pub clamp_max: f32,
}

impl Renderer {
    /// Apply the bloom cvars (`render_sync`). Structural settings (mips,
    /// downscale) drop the chain; an enabled flip invalidates the tonemap
    /// bind group that samples mip 0.
    pub fn set_bloom(
        &mut self,
        enabled: bool,
        tuning: BloomTuning,
        mip_count: f32,
        downscale: f32,
    ) {
        if enabled != self.bloom.enabled {
            self.bloom.bind_dirty = true;
        }
        self.bloom.enabled = enabled;
        self.bloom.intensity = tuning.intensity.max(0.0);
        self.bloom.threshold = tuning.threshold.max(0.001);
        self.bloom.knee = tuning.knee.clamp(0.0, 1.0);
        self.bloom.clamp_max = tuning.clamp_max.max(0.0);
        let mip_count = (mip_count.round() as u32).clamp(1, MAX_MIPS);
        let downscale = (downscale.round() as u32).max(1);
        if mip_count != self.bloom.mip_count || downscale != self.bloom.downscale {
            self.bloom.mip_count = mip_count;
            self.bloom.downscale = downscale;
            self.bloom.invalidate();
        }
    }

    /// Frame-graph pass `bloom` (post phase): chain + auto-exposure probe
    /// for the surface target, after all cameras rendered into the HDR
    /// target and before tonemap. The eye adaptation probe runs whenever
    /// exposure is automatic, independent of the bloom cvar — the feature's
    /// `enabled` predicate covers both.
    fn bloom_pass(
        &mut self,
        ctx: &mut crate::frame::context::FrameCtx<'_>,
        encoder: &mut PassEncoder<'_>,
    ) {
        // Eye adaptation probe runs whenever exposure is automatic,
        // independent of the bloom cvar.
        self.encode_lum_probe(encoder);

        if !self.bloom.enabled {
            return;
        }
        if self.bloom.prefilter_pipeline.is_none() {
            self.build_bloom_pipelines();
        }
        let (scene_w, scene_h) = self.scene_size();
        let mip0_w = (scene_w / self.bloom.downscale).max(MIN_MIP_SIZE);
        let mip0_h = (scene_h / self.bloom.downscale).max(MIN_MIP_SIZE);
        let rebuild = match &self.bloom.chain {
            Some(chain) => {
                chain.width != mip0_w
                    || chain.height != mip0_h
                    || chain.mips != self.bloom.mip_count
            }
            None => true,
        };
        if rebuild {
            let Some(hdr_view) = self.hdr.view.clone() else {
                return;
            };
            self.build_bloom_chain(&hdr_view, mip0_w, mip0_h);
            // The tonemap bind group holds the old mip 0 view.
            self.postfx.invalidate_tonemap_bind();
        } else if self.bloom.take_bind_dirty() {
            self.postfx.invalidate_tonemap_bind();
        }
        let Some(chain) = self.bloom.chain.as_ref() else {
            return;
        };

        self.gpu.queue.write_buffer(
            &self.bloom.prefilter_uniform,
            0,
            bytemuck::bytes_of(&BloomParams {
                texel_size: [1.0 / scene_w as f32, 1.0 / scene_h as f32],
                threshold: self.bloom.threshold,
                knee: self.bloom.knee,
                clamp_max: self.bloom.clamp_max,
                exposure: self.hdr.exposure,
                _pad: [0.0; 2],
                _pad48: [0.0; 4],
            }),
        );

        let prefilter_pipeline = self.bloom.prefilter_pipeline.as_ref().unwrap().clone();
        let down_pipeline = self.bloom.down_pipeline.as_ref().unwrap().clone();
        let up_pipeline = self.bloom.up_pipeline.as_ref().unwrap().clone();

        // Prefilter: HDR → mip 0.
        {
            let mut pass = begin_bloom_pass(encoder, "bloom prefilter", &chain.views[0]);
            pass.set_pipeline(&prefilter_pipeline);
            pass.set_bind_group(0, &chain.prefilter_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        // Downsample chain: mip i-1 → mip i (replace).
        for s in 0..chain.mips as usize - 1 {
            let mut pass = begin_bloom_pass(encoder, "bloom down", &chain.views[s + 1]);
            pass.set_pipeline(&down_pipeline);
            pass.set_bind_group(0, &chain.down_src_bgs[s], &[]);
            pass.draw(0..3, 0..1);
        }
        // Upsample chain: mip s → mip s-1, accumulated additively. Mip 0 ends
        // up holding prefilter + every level's contribution.
        for s in (1..chain.mips as usize).rev() {
            let mut pass = begin_bloom_pass(encoder, "bloom up", &chain.views[s - 1]);
            pass.set_pipeline(&up_pipeline);
            pass.set_bind_group(0, &chain.up_src_bgs[s - 1], &[]);
            pass.draw(0..3, 0..1);
        }
    }

    fn build_bloom_pipelines(&mut self) {
        let device = &self.gpu.device;
        let prefilter_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bloom prefilter shader"),
            source: wgpu::ShaderSource::Wgsl(self.shaders.bloom_threshold.clone().into()),
        });
        let mip_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bloom mip shader"),
            source: wgpu::ShaderSource::Wgsl(self.shaders.bloom_blur.clone().into()),
        });
        let pipeline_layout =
            |device: &wgpu::Device, layout: &wgpu::BindGroupLayout, label: &'static str| {
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[Some(layout)],
                    immediate_size: 0,
                })
            };
        let prefilter_layout = pipeline_layout(
            device,
            &self.bloom.prefilter_bg_layout,
            "bloom prefilter layout",
        );
        let mip_layout = pipeline_layout(device, &self.bloom.mip_bg_layout, "bloom mip layout");
        let opaque_target = || {
            Some(wgpu::ColorTargetState {
                format: BLOOM_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let make_pipeline = |device: &wgpu::Device,
                             label: &'static str,
                             layout: &wgpu::PipelineLayout,
                             module: &wgpu::ShaderModule,
                             targets: Option<wgpu::ColorTargetState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[targets],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let additive_target = Some(wgpu::ColorTargetState {
            format: BLOOM_FORMAT,
            // Upsample accumulates into the larger mip: ONE / ONE additive.
            blend: Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
            write_mask: wgpu::ColorWrites::ALL,
        });
        self.bloom.prefilter_pipeline = Some(make_pipeline(
            device,
            "bloom prefilter pipeline",
            &prefilter_layout,
            &prefilter_module,
            opaque_target(),
        ));
        self.bloom.down_pipeline = Some(make_pipeline(
            device,
            "bloom down pipeline",
            &mip_layout,
            &mip_module,
            opaque_target(),
        ));
        self.bloom.up_pipeline = Some(make_pipeline(
            device,
            "bloom up pipeline",
            &mip_layout,
            &mip_module,
            additive_target,
        ));
    }

    /// Allocate the mip textures + static uniform slices + bind groups. The
    /// per-mip uniforms never change afterwards: slice `i` describes the
    /// downsample producing mip `i` (mode 0), slice `MAX_MIPS + i` the tent
    /// upsample producing mip `i` (mode 1) — both tap in the larger mip's
    /// texel units, so the texel sizes are equal and only the mode differs.
    fn build_bloom_chain(&mut self, hdr_view: &wgpu::TextureView, mip0_w: u32, mip0_h: u32) {
        let device = &self.gpu.device;
        let mips = self.bloom.mip_count;
        let n = mips as usize;
        let mut views = Vec::with_capacity(n);
        for i in 0..n {
            let (w, h) = mip_size(mip0_w, mip0_h, i as u32);
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("bloom mip {i}")),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: BLOOM_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            views.push(tex.create_view(&wgpu::TextureViewDescriptor::default()));
        }
        // Static mip uniforms: slot i = the pass producing mip i, both
        // directions tap in the larger mip's texel units.
        for i in 1..n {
            let (w, h) = mip_size(mip0_w, mip0_h, (i - 1) as u32);
            let down = BloomMipParams {
                texel_size: [1.0 / w as f32, 1.0 / h as f32],
                mode: 0.0,
                _pad: 0.0,
            };
            let up = BloomMipParams {
                texel_size: [1.0 / w as f32, 1.0 / h as f32],
                mode: 1.0,
                _pad: 0.0,
            };
            self.gpu.queue.write_buffer(
                &self.bloom.mip_uniform,
                slot_offset(i as u32),
                bytemuck::bytes_of(&down),
            );
            self.gpu.queue.write_buffer(
                &self.bloom.mip_uniform,
                slot_offset(MAX_MIPS + i as u32),
                bytemuck::bytes_of(&up),
            );
        }
        let layout = &self.bloom.mip_bg_layout;
        let sampler = &self.bloom.sampler;
        let uniform = &self.bloom.mip_uniform;
        let uniform_size = std::num::NonZeroU64::new(size_of::<BloomMipParams>() as u64).unwrap();
        let mk_src_bg = |device: &wgpu::Device, view: &wgpu::TextureView, offset: u64| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom mip bg"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: uniform,
                            offset,
                            size: Some(uniform_size),
                        }),
                    },
                ],
            })
        };
        // `down_src_bgs[s]`: read mip s, produce mip s+1, slot s+1 (down).
        let down_src_bgs = (0..n - 1)
            .map(|s| mk_src_bg(device, &views[s], slot_offset((s + 1) as u32)))
            .collect();
        // `up_src_bgs[s]`: read mip s, produce mip s-1, slot MAX_MIPS+s (up).
        let up_src_bgs = (1..n)
            .map(|s| mk_src_bg(device, &views[s], slot_offset(MAX_MIPS + s as u32)))
            .collect();
        let prefilter_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom prefilter bg"),
            layout: &self.bloom.prefilter_bg_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.bloom.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.bloom.prefilter_uniform.as_entire_binding(),
                },
            ],
        });
        self.bloom.chain = Some(MipChain {
            width: mip0_w,
            height: mip0_h,
            mips,
            views,
            down_src_bgs,
            up_src_bgs,
            prefilter_bg,
        });
    }
}

/// One fullscreen-triangle pass into a bloom mip.
fn begin_bloom_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    label: &'static str,
    view: &'a wgpu::TextureView,
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                // Downsample targets and the additive upsample into mip 0
                // (prefilter + contributions) load what their pass needs:
                // downsamples clear, upsamples blend on top of the loaded
                // content.
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

impl RenderFeature for Bloom {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::BLOOM;

    fn enabled(_pass: ForwardPass, r: &Renderer, _ctx: &FrameCtx<'_>) -> bool {
        // The pass runs when the bloom chain has work OR the auto-exposure
        // luminance probe does (manual exposure + bloom off skips entirely).
        r.bloom.enabled || (r.hdr.exposure_override.is_none() && !r.hdr.lum_readback_pending)
    }

    fn encode(
        pass: ForwardPass,
        r: &mut Renderer,
        ctx: &mut FrameCtx<'_>,
        enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        debug_assert_eq!(pass, ForwardPass::Bloom);
        r.bloom_pass(ctx, enc);
        // Publish the chain output for the tonemap slot (the tonemap binds
        // the 1×1 black dummy with intensity 0 while this is `None`).
        ctx.res.bloom = match (&r.bloom.chain, r.bloom.enabled) {
            (Some(chain), true) => crate::frame::context::BloomInput {
                view: Some(chain.views[0].clone()),
                intensity: r.bloom.intensity,
            },
            _ => crate::frame::context::BloomInput::OFF,
        };
    }
}

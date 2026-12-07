//! Tonemap of the HDR color target onto the surface.
//! Film grain is not part of the runtime frame; the bloom mip chain runs in
//! the frame's `bloom` pass and composites here (mip 0 view + intensity).

use std::collections::HashMap;
use std::mem::size_of;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};

use crate::render_profile::{lap_ms, RenderFrameProfile};

fn sun_screen_uv(sun_dir: [f32; 4], camera_pos: [f32; 3], view_proj: [[f32; 4]; 4]) -> [f32; 2] {
    use glam::{Mat4, Vec3};
    if sun_dir[3] <= 0.001 {
        return [-1.0, -1.0];
    }
    let sd = Vec3::new(sun_dir[0], sun_dir[1], sun_dir[2]);
    if sd.length_squared() < 1e-8 {
        return [-1.0, -1.0];
    }
    let sd = sd.normalize();
    let eye = Vec3::from_array(camera_pos);
    let vp = Mat4::from_cols_array_2d(&view_proj);
    let wp = eye + sd * 8000.0;
    let clip = vp * wp.extend(1.0);
    if clip.w <= 0.001 {
        return [-1.0, -1.0];
    }
    let ndc = clip.truncate() / clip.w;
    let u = ndc.x * 0.5 + 0.5;
    let v = 1.0 - (ndc.y * 0.5 + 0.5);
    [u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)]
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TonemapGlobals {
    screen: [f32; 2],
    exposure: f32,
    tonemap_mode: f32,
    sun_screen: [f32; 2],
    sun_intensity: f32,
    godray_strength: f32,
    godray_decay: f32,
    godray_density: f32,
    /// World sun direction Z (up); low |Z| → golden hour boost in tonemap.
    sun_elevation: f32,
    /// Screen-space FXAA in tonemap pass (0..1, from `r_aa`).
    aa_strength: f32,
    /// Bloom mip 0 added into HDR before god rays / tonemap / FXAA (0 when
    /// `r_bloom 0`).
    bloom_intensity: f32,
}

pub struct PostFx {
    pub godray_strength: f32,
    pub godray_decay: f32,
    pub godray_density: f32,
    pub aa_strength: f32,

    full_w: u32,
    full_h: u32,

    linear_sampler: wgpu::Sampler,
    tonemap_bg_layout: wgpu::BindGroupLayout,
    /// HDR → surface only.
    tonemap_bind: Option<wgpu::BindGroup>,
    /// 1x1 black view bound when bloom is off (never contributes: intensity
    /// is 0, the binding only satisfies the layout).
    bloom_off_view: wgpu::TextureView,
}

impl PostFx {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tonemap_bg_layout: wgpu::BindGroupLayout,
    ) -> Self {
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("postfx linear"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // 1x1 black texture for `r_bloom 0`: the shader still samples it, but
        // with intensity 0 it never contributes.
        let bloom_off = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bloom off dummy"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &bloom_off,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8; 8], // one Rgba16Float texel
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );

        Self {
            godray_strength: 0.58,
            godray_decay: 0.96,
            godray_density: 1.05,
            aa_strength: 0.0,
            full_w: 0,
            full_h: 0,
            linear_sampler,
            tonemap_bg_layout,
            tonemap_bind: None,
            bloom_off_view: bloom_off.create_view(&wgpu::TextureViewDescriptor::default()),
        }
    }

    /// Drop the size-dependent tonemap bind group (call on window resize).
    pub fn invalidate_size(&mut self) {
        self.full_w = 0;
        self.full_h = 0;
        self.tonemap_bind = None;
    }

    /// Drop only the tonemap bind group; keeps the size keys. Call when the
    /// HDR texture itself was recreated (same output size, new source view).
    pub(crate) fn invalidate_tonemap_bind(&mut self) {
        self.tonemap_bind = None;
    }

    fn make_tonemap_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        src: &wgpu::TextureView,
        bloom_view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        tonemap_uniform_buf: &wgpu::Buffer,
        label: &str,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tonemap_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(bloom_view),
                },
            ],
        })
    }

    /// Tonemap the HDR target onto the surface (exposure + curve). `bloom_view`
    /// is the bloom mip 0 (or `None`: the engine's 1x1 black dummy is bound
    /// and `bloom_intensity` is forced to 0).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tonemap_chain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        hdr_view: &wgpu::TextureView,
        bloom_view: Option<&wgpu::TextureView>,
        bloom_intensity: f32,
        w: u32,
        h: u32,
        _surface_format: wgpu::TextureFormat,
        surface_view: &wgpu::TextureView,
        tonemap_surface_pipeline: &wgpu::RenderPipeline,
        tonemap_uniform_buf: &wgpu::Buffer,
        exposure: f32,
        tonemap_mode: f32,
        scene_sun_dir: [f32; 4],
        view_proj: [[f32; 4]; 4],
        camera_pos: [f32; 3],
        mut prof: Option<&mut RenderFrameProfile>,
    ) {
        let mut lap = Instant::now();
        if self.tonemap_bind.is_none() || self.full_w != w || self.full_h != h {
            self.full_w = w;
            self.full_h = h;
            self.tonemap_bind = Some(Self::make_tonemap_bg(
                device,
                &self.tonemap_bg_layout,
                hdr_view,
                bloom_view.unwrap_or(&self.bloom_off_view),
                &self.linear_sampler,
                tonemap_uniform_buf,
                "tonemap hdr bg",
            ));
        }

        let globals = TonemapGlobals {
            screen: [w as f32, h as f32],
            exposure,
            tonemap_mode,
            sun_screen: sun_screen_uv(scene_sun_dir, camera_pos, view_proj),
            sun_intensity: scene_sun_dir[3],
            godray_strength: self.godray_strength,
            godray_decay: self.godray_decay,
            godray_density: self.godray_density,
            sun_elevation: scene_sun_dir[2],
            aa_strength: self.aa_strength.clamp(0.0, 1.0),
            bloom_intensity: if bloom_view.is_some() {
                bloom_intensity
            } else {
                0.0
            },
        };
        queue.write_buffer(tonemap_uniform_buf, 0, bytemuck::bytes_of(&globals));

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tonemap pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: surface_view,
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
        pass.set_pipeline(tonemap_surface_pipeline);
        let tonemap_bg = self.tonemap_bind.as_ref().unwrap();
        pass.set_bind_group(0, tonemap_bg, &[]);
        pass.draw(0..3, 0..1);
        if let Some(_p) = prof.as_mut() {
            lap_ms(&mut lap);
        }
    }
}

/// Size cap of the named-variable store (`FxVars`): 256 vec4 slots = 4 KiB of
/// uniform space, comfortably within every uniform buffer limit.
pub(crate) const MAX_VARS: usize = 256;

/// Rust mirror of the generated WGSL `FxEnv` struct: `screen.xy`, `time`,
/// `frame`, `luma_log_avg` — 32 bytes, byte-identical to the shader struct
/// (the uniform block is this header followed by the `FxVars` slots, one
/// `vec4<f32>` each; the vec4 keeps every later slot 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FxEnvC {
    screen: [f32; 2],
    time: f32,
    frame: f32,
    /// Scene average log-luminance in `.x` (natural log, the auto-exposure
    /// probe's measurement before exposure compensation) — the input the
    /// scotopic effect gates on. `.yzw` unused.
    luma_log_avg: [f32; 4],
}

/// Map an arbitrary name to a WGSL identifier: every non-alphanumeric char
/// becomes `_` (so `grain.amount` → `grain_amount`), and a leading digit gets
/// a `_` prefix (WGSL identifiers cannot start with a digit).
fn sanitize_ident(name: &str) -> String {
    let mut s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        s.push('_');
    }
    if s.as_bytes()[0].is_ascii_digit() {
        s.insert(0, '_');
    }
    s
}

/// One named post-fx variable slot. `field` is the sanitized WGSL member name
/// the generated `FxVars` struct exposes (`fx.vars.<field>` in effect code).
#[derive(Debug)]
pub(crate) struct PostFxVar {
    /// Original registered name (the key gamelib writes the var by).
    #[allow(dead_code)]
    name: String,
    field: String,
}

/// One gamelib-registered effect module: WGSL with no entry points of its own
/// (the engine prepends the `FxBlock` header and appends the fullscreen pass).
/// Enabled effects are concatenated into the single generated shader in
/// registration order; `gate_field` is the sanitized var whose `.x` gates the
/// effect call at runtime.
#[derive(Debug)]
pub(crate) struct PostFxEffect {
    name: String,
    wgsl: String,
    gate_field: Option<String>,
    enabled: bool,
}

/// The LDR post-fx compositor: ONE generated shader (engine header + effect
/// modules + fullscreen pass) that reads the tonemapped LDR target and writes
/// the surface — no ping-pong intermediates. Variables and effects are
/// registered at runtime by the game library through the methoddb post-fx
/// API; an empty or gated-off chain is inactive and the tonemap writes
/// straight to the surface. The pipeline is built lazily: the surface format
/// is only known at first frame.
pub(crate) struct PostFxChain {
    linear_sampler: wgpu::Sampler,
    /// Same shape as the tonemap layout: texture, sampler, uniform.
    bg_layout: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    /// Registered variables, in registration order (= `FxVars` member order).
    vars: Vec<PostFxVar>,
    /// Original var name → slot index.
    var_index: HashMap<String, u32>,
    /// Per-slot staging values, uploaded with the env block every frame.
    staging: Vec<[f32; 4]>,
    /// Registered effects, in registration order (= chain order).
    effects: Vec<PostFxEffect>,
    /// A registration changed the generated shader → rebuild on next `ensure`.
    dirty: bool,
    loaded_format: Option<wgpu::TextureFormat>,
    pipeline: Option<wgpu::RenderPipeline>,
    bind: Option<wgpu::BindGroup>,
    w: u32,
    h: u32,
}

impl PostFxChain {
    pub fn new(device: &wgpu::Device) -> Self {
        // The chain binds only what its generated shader declares: source
        // texture, sampler, uniform block. The shared tonemap layout has a
        // fourth (bloom) binding that this pass never uses — a bind group
        // built against it would have to supply a dummy bloom view, so the
        // chain owns a minimal layout instead.
        let bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post fx bg layout"),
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
            ],
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("post fx linear"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post fx uniform"),
            size: size_of::<FxEnvC>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            linear_sampler,
            bg_layout,
            uniform_buf,
            vars: Vec::new(),
            var_index: HashMap::new(),
            staging: Vec::new(),
            effects: Vec::new(),
            dirty: false,
            loaded_format: None,
            pipeline: None,
            bind: None,
            w: 0,
            h: 0,
        }
    }

    /// Register one named vec4 variable slot (kind 0 is the only kind). A
    /// repeat registration of the same name is a no-op; a name that sanitizes
    /// to an already-taken WGSL field is an error.
    pub fn register_var(&mut self, name: &str) -> Result<(), String> {
        if name.is_empty() {
            return Err("postfx: var name must not be empty".to_string());
        }
        if self.var_index.contains_key(name) {
            return Ok(());
        }
        if self.vars.len() >= MAX_VARS {
            return Err(format!(
                "postfx: variable cap of {MAX_VARS} reached, refusing '{name}'"
            ));
        }
        let field = sanitize_ident(name);
        if self.vars.iter().any(|v| v.field == field) {
            return Err(format!(
                "postfx: var '{name}' sanitizes to '{field}', already registered"
            ));
        }
        self.var_index
            .insert(name.to_string(), self.vars.len() as u32);
        self.vars.push(PostFxVar {
            name: name.to_string(),
            field,
        });
        self.staging.push([0.0; 4]);
        self.dirty = true;
        Ok(())
    }

    /// Staging write of one variable slot, picked up by the next frame's
    /// uniform upload (never a pipeline rebuild).
    pub fn set_var(&mut self, name: &str, value: [f32; 4]) -> Result<(), String> {
        let slot = *self
            .var_index
            .get(name)
            .ok_or_else(|| format!("postfx: set '{name}': not a registered variable"))?;
        self.staging[slot as usize] = value;
        Ok(())
    }

    /// Register an effect module (`wgsl`, no entry points of its own). `gate`
    /// must name a registered variable; while its `.x` is ≤ 0 the effect's
    /// call is skipped in the generated shader (runtime check, no rebuild).
    /// Effects run in registration order.
    pub fn register_effect(
        &mut self,
        name: &str,
        wgsl: String,
        gate: Option<&str>,
    ) -> Result<(), String> {
        if name.is_empty() {
            return Err("postfx: effect name must not be empty".to_string());
        }
        if self.effects.iter().any(|e| e.name == name) {
            return Err(format!("postfx: effect '{name}' already registered"));
        }
        let gate_field = match gate {
            Some(g) if !g.is_empty() => {
                if !self.var_index.contains_key(g) {
                    return Err(format!(
                        "postfx: effect '{name}' gate '{g}' is not a registered variable"
                    ));
                }
                Some(sanitize_ident(g))
            }
            _ => None,
        };
        self.effects.push(PostFxEffect {
            name: name.to_string(),
            wgsl,
            gate_field,
            enabled: true,
        });
        self.dirty = true;
        Ok(())
    }

    /// Drop a registered effect (variables stay registered).
    pub fn unregister_effect(&mut self, name: &str) -> Result<(), String> {
        let Some(pos) = self.effects.iter().position(|e| e.name == name) else {
            return Err(format!("postfx: unregister '{name}': not registered"));
        };
        self.effects.remove(pos);
        self.dirty = true;
        Ok(())
    }

    /// Enable/disable an effect. Disabled effects drop out of the generated
    /// shader, so the chain rebuilds on the next [`PostFxChain::ensure`].
    pub fn set_enabled(&mut self, name: &str, on: bool) -> Result<(), String> {
        let Some(effect) = self.effects.iter_mut().find(|e| e.name == name) else {
            return Err(format!("postfx: enable '{name}': not registered"));
        };
        if effect.enabled != on {
            effect.enabled = on;
            self.dirty = true;
        }
        Ok(())
    }

    /// Whether the compositor will run this frame: the pipeline is up and at
    /// least one enabled effect is ungated or gated open (gate var `.x` > 0
    /// in the staging store). Inactive → the tonemap writes straight to the
    /// surface and overlays target it too.
    pub(crate) fn active(&self) -> bool {
        self.pipeline.is_some() && self.effects.iter().any(|e| e.enabled && self.gate_open(e))
    }

    fn gate_open(&self, effect: &PostFxEffect) -> bool {
        match &effect.gate_field {
            None => true,
            Some(field) => self
                .vars
                .iter()
                .position(|v| v.field == *field)
                .map_or(true, |slot| self.staging[slot][0] > 0.0),
        }
    }

    /// Drop the size-dependent bind group (call on window resize).
    pub fn invalidate_size(&mut self) {
        self.w = 0;
        self.h = 0;
        self.bind = None;
    }

    /// Regenerate + recompile the compositor shader when registrations
    /// changed or the surface format moved. A broken effect module logs an
    /// error and leaves the chain inactive (pipeline `None`) — never a panic.
    pub(crate) fn ensure(&mut self, device: &wgpu::Device, surface_format: wgpu::TextureFormat) {
        if self.effects.is_empty() {
            if self.pipeline.is_some() || self.dirty {
                self.dirty = false;
                self.pipeline = None;
                self.bind = None;
                self.loaded_format = None;
            }
            return;
        }
        if !self.dirty && self.loaded_format == Some(surface_format) && self.pipeline.is_some() {
            return;
        }
        self.dirty = false;
        self.loaded_format = Some(surface_format);
        self.pipeline = None;
        self.bind = None;
        let source = self.generate_source();
        // Validate with naga before handing the source to wgpu: a game-provided
        // effect module may be broken, and `create_render_pipeline` panics on
        // invalid WGSL. Failed validation keeps the chain inactive (the
        // tonemap runs straight to the surface).
        let module = match naga::front::wgsl::parse_str(&source) {
            Ok(module) => module,
            Err(err) => {
                log::error!("[postfx] generated chain shader failed to parse: {err}");
                return;
            }
        };
        if let Err(err) = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        {
            log::error!("[postfx] generated chain shader failed validation: {err}");
            return;
        }
        // Resize the uniform buffer when the variable slot count changed.
        let uniform_size = (size_of::<FxEnvC>() + size_of::<[f32; 4]>() * self.vars.len()) as u64;
        if self.uniform_buf.size() != uniform_size {
            self.uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("post fx uniform"),
                size: uniform_size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post fx chain"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post fx chain layout"),
            bind_group_layouts: &[Some(&self.bg_layout)],
            immediate_size: 0,
        });
        self.pipeline = Some(
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("post fx chain pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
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
                    module: &module,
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
            }),
        );
    }

    fn make_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        src: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        uniform_buf: &wgpu::Buffer,
        label: &str,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Encode the single compositor pass: sample the tonemapped LDR target,
    /// run the enabled effect chain in registration order, write the surface.
    /// Skips entirely (the tonemap output already on the surface stands) when
    /// the chain is inactive or the pipeline failed to build. `luma_log_avg`
    /// is the auto-exposure probe's measurement (natural log) — effects gate
    /// on it (see the scotopic effect).
    #[allow(clippy::too_many_arguments)] // mirrors `encode_tonemap_chain`
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ldr_view: &wgpu::TextureView,
        w: u32,
        h: u32,
        surface_view: &wgpu::TextureView,
        time: f32,
        frame: f32,
        luma_log_avg: f32,
    ) {
        if !self.active() {
            return;
        }
        let pipeline = self
            .pipeline
            .as_ref()
            .expect("active() checks the pipeline");
        if self.bind.is_none() || self.w != w || self.h != h {
            self.w = w;
            self.h = h;
            self.bind = Some(Self::make_bind_group(
                device,
                &self.bg_layout,
                ldr_view,
                &self.linear_sampler,
                &self.uniform_buf,
                "post fx bg",
            ));
        }

        // Uniform = env block + the staging variable slots, byte-identical to
        // the generated `FxBlock` (`FxEnvC` followed by N × vec4<f32>).
        let env = FxEnvC {
            screen: [w as f32, h as f32],
            time,
            frame,
            luma_log_avg: [luma_log_avg, 0.0, 0.0, 0.0],
        };
        let mut bytes =
            Vec::with_capacity(size_of::<FxEnvC>() + size_of::<[f32; 4]>() * self.staging.len());
        bytes.extend_from_slice(bytemuck::bytes_of(&env));
        for slot in &self.staging {
            bytes.extend_from_slice(bytemuck::bytes_of(slot));
        }
        queue.write_buffer(&self.uniform_buf, 0, &bytes);

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("post fx pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: surface_view,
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
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, self.bind.as_ref().unwrap(), &[]);
        pass.draw(0..3, 0..1);
    }

    /// Generated single-pass WGSL: engine header (`FxBlock` + bindings), the
    /// enabled effect modules verbatim in registration order, then the
    /// fullscreen-triangle vertex shader and the fragment chain.
    fn generate_source(&self) -> String {
        generate_chain_source(&self.vars, &self.effects)
    }
}

/// Fullscreen-triangle vertex shader generated into every compositor source
/// (`vid` 0/1/2 → (-1,-1), (3,-1), (-1,3)).
const FULLSCREEN_VS: &str = "\
@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FragIn {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: FragIn;
    out.frag = vec4<f32>(pos[vid], 0.0, 1.0);
    return out;
}
";

/// Build the compositor WGSL for the given variables and effects (pure, so
/// the unit test can assert on it without a GPU). Only enabled effects are
/// compiled in, in registration order; an effect's module text appears once
/// and its call is guarded by its gate variable when it has one.
fn generate_chain_source(vars: &[PostFxVar], effects: &[PostFxEffect]) -> String {
    let mut src = String::new();
    src.push_str("struct FxEnv {\n    screen: vec2<f32>,\n    time: f32,\n    frame: f32,\n    luma_log_avg: vec4<f32>,\n}\n");
    if !vars.is_empty() {
        src.push_str("struct FxVars {\n");
        for var in vars {
            src.push_str(&format!("    {}: vec4<f32>,\n", var.field));
        }
        src.push_str("}\n");
        src.push_str("struct FxBlock {\n    env: FxEnv,\n    vars: FxVars,\n}\n");
    } else {
        src.push_str("struct FxBlock {\n    env: FxEnv,\n}\n");
    }
    src.push_str("@group(0) @binding(0) var t_src: texture_2d<f32>;\n");
    src.push_str("@group(0) @binding(1) var s_lin: sampler;\n");
    src.push_str("@group(0) @binding(2) var<uniform> fx: FxBlock;\n");
    for effect in effects.iter().filter(|e| e.enabled) {
        src.push_str(&effect.wgsl);
        if !effect.wgsl.ends_with('\n') {
            src.push('\n');
        }
    }
    src.push_str("struct FragIn {\n    @builtin(position) frag: vec4<f32>,\n}\n");
    src.push_str(FULLSCREEN_VS);
    src.push_str("@fragment\nfn fs_main(in: FragIn) -> @location(0) vec4<f32> {\n");
    src.push_str("    var color = textureSample(t_src, s_lin, in.frag.xy / fx.env.screen);\n");
    for effect in effects.iter().filter(|e| e.enabled) {
        let fn_name = format!("fx_{}", sanitize_ident(&effect.name));
        match &effect.gate_field {
            Some(gate) => src.push_str(&format!(
                "    if (fx.vars.{gate}.x > 0.0) {{ color = {fn_name}(color, in.frag, fx.env); }}\n"
            )),
            None => src.push_str(&format!("    color = {fn_name}(color, in.frag, fx.env);\n")),
        }
    }
    src.push_str("    return color;\n}\n");
    src
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inline_module(fn_name: &str) -> String {
        format!(
            "fn {fn_name}(color: vec4<f32>, frag_coord: vec4<f32>, E: FxEnv) -> vec4<f32> {{\n    return color;\n}}\n"
        )
    }

    /// Two variables (one dotted, one plain) + one inline effect module: the
    /// generated source must expose the sanitized `FxVars` fields, the
    /// `FxBlock` nesting and the gate-guarded effect call.
    #[test]
    fn generated_source_has_vars_and_gate_lines() {
        let vars = vec![
            PostFxVar {
                name: "grain.amount".to_string(),
                field: sanitize_ident("grain.amount"),
            },
            PostFxVar {
                name: "time_scale".to_string(),
                field: sanitize_ident("time_scale"),
            },
        ];
        let effects = vec![PostFxEffect {
            name: "grain".to_string(),
            wgsl: inline_module("fx_grain"),
            gate_field: Some(sanitize_ident("grain.amount")),
            enabled: true,
        }];
        let src = generate_chain_source(&vars, &effects);

        assert!(
            src.contains(
                "struct FxVars {\n    grain_amount: vec4<f32>,\n    time_scale: vec4<f32>,\n}"
            ),
            "FxVars fields missing:\n{src}"
        );
        assert!(
            src.contains("struct FxBlock {\n    env: FxEnv,\n    vars: FxVars,\n}"),
            "FxBlock nesting missing:\n{src}"
        );
        assert!(
            src.contains(
                "fn fx_grain(color: vec4<f32>, frag_coord: vec4<f32>, E: FxEnv) -> vec4<f32>"
            ),
            "effect module missing:\n{src}"
        );
        assert!(
            src.contains(
                "if (fx.vars.grain_amount.x > 0.0) { color = fx_grain(color, in.frag, fx.env); }"
            ),
            "gate line missing:\n{src}"
        );
        assert!(src.contains("var<uniform> fx: FxBlock;"));
    }

    /// Without variables the `FxVars` struct is omitted entirely and an
    /// ungated effect is called unconditionally.
    #[test]
    fn no_vars_omits_fxvars_struct() {
        let effects = vec![PostFxEffect {
            name: "flat".to_string(),
            wgsl: inline_module("fx_flat"),
            gate_field: None,
            enabled: true,
        }];
        let src = generate_chain_source(&[], &effects);
        assert!(!src.contains("FxVars"), "FxVars leaked:\n{src}");
        assert!(src.contains("struct FxBlock {\n    env: FxEnv,\n}"));
        assert!(src.contains("color = fx_flat(color, in.frag, fx.env);"));
    }

    /// A representative generated source must parse and validate with naga —
    /// the same check `ensure` runs before building the pipeline (uniform
    /// layout rules, textureSample control flow, identifier legality).
    #[test]
    fn generated_source_parses_and_validates() {
        let vars = vec![PostFxVar {
            name: "grain.amount".to_string(),
            field: sanitize_ident("grain.amount"),
        }];
        let effects = vec![PostFxEffect {
            name: "grain".to_string(),
            wgsl: "fn fx_grain(color: vec4<f32>, frag_coord: vec4<f32>, E: FxEnv) -> vec4<f32> {\n    let uv = frag_coord.xy / E.screen;\n    return vec4<f32>(color.rgb * fx.vars.grain_amount.x, color.a);\n}\n"
                .to_string(),
            gate_field: Some("grain_amount".to_string()),
            enabled: true,
        }];
        let src = generate_chain_source(&vars, &effects);
        let module = naga::front::wgsl::parse_str(&src).expect("parse generated post fx source");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate generated post fx source");
    }
}

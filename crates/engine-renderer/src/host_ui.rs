//! Host debug UI (console, infobox, alloc bars). Nuklear context stays in this process.
//! Widget calls are only valid between [`HostUi::begin_frame`] and [`HostUi::end_frame`].

use std::cell::Cell;
use std::ffi::CString;

#[repr(C)]
struct HostUiOpaque {
    _priv: [u8; 0],
}

#[repr(C)]
struct HostUiDraw {
    verts: *const u8,
    vert_stride: i32,
    vert_count: i32,
    indices: *const u8,
    index_count: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct HostUiCmd {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    elem_count: i32,
    index_offset: i32,
    /// Link-time texture id from the draw command: 0/1 = baked atlas,
    /// anything else = an image texture uploaded via [`HostUi::set_image_rgba`].
    tex: i32,
}

unsafe extern "C" {
    fn host_ui_create(
        console_font_px: f32,
        console_ttf: *const u8,
        console_ttf_size: usize,
    ) -> *mut HostUiOpaque;
    fn host_ui_atlas_end(ui: *mut HostUiOpaque);
    fn host_ui_atlas_pixels(ui: *mut HostUiOpaque, w: *mut i32, h: *mut i32) -> *const u8;
    fn host_ui_destroy(ui: *mut HostUiOpaque);
    fn host_ui_input_begin(ui: *mut HostUiOpaque);
    fn host_ui_motion(ui: *mut HostUiOpaque, x: f32, y: f32);
    fn host_ui_button(ui: *mut HostUiOpaque, button: i32, x: f32, y: f32, down: i32);
    fn host_ui_scroll(ui: *mut HostUiOpaque, y: f32);
    fn host_ui_key(ui: *mut HostUiOpaque, key: i32, down: i32);
    fn host_ui_unicode(ui: *mut HostUiOpaque, code: u32);
    fn host_ui_input_end(ui: *mut HostUiOpaque);
    fn host_ui_key_pressed(ui: *mut HostUiOpaque, key: i32) -> i32;
    fn host_ui_begin(
        ui: *mut HostUiOpaque,
        title: *const i8,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        flags: i32,
    ) -> i32;
    fn host_ui_end(ui: *mut HostUiOpaque);
    fn host_ui_flags_overlay() -> i32;
    fn host_ui_flags_panel() -> i32;
    fn host_ui_flags_console() -> i32;
    fn host_ui_layout_dynamic(ui: *mut HostUiOpaque, h: f32, cols: i32);
    fn host_ui_label(ui: *mut HostUiOpaque, text: *const i8, r: f32, g: f32, b: f32, a: f32);
    fn host_ui_separator(ui: *mut HostUiOpaque);
    fn host_ui_group_begin(ui: *mut HostUiOpaque, id: *const i8, h: f32) -> i32;
    fn host_ui_group_end(ui: *mut HostUiOpaque, id: *const i8, follow_tail: i32);
    fn host_ui_group_scroll_get(ui: *mut HostUiOpaque, id: *const i8, x: *mut u32, y: *mut u32);
    fn host_ui_group_scroll_set(ui: *mut HostUiOpaque, id: *const i8, x: u32, y: u32);
    fn host_ui_console_font_height(ui: *mut HostUiOpaque) -> f32;
    fn host_ui_alert_label(ui: *mut HostUiOpaque, text: *const i8, r: f32, g: f32, b: f32);
    fn host_ui_console_wrap_lines(ui: *mut HostUiOpaque, text: *const i8, avail: f32) -> i32;
    fn host_ui_label_wrap(ui: *mut HostUiOpaque, text: *const i8, r: f32, g: f32, b: f32, a: f32);
    fn host_ui_console_header(ui: *mut HostUiOpaque, h: f32, pick: i32, count: i32, live: i32);
    fn host_ui_console_line(
        ui: *mut HostUiOpaque,
        text: *const i8,
        len: i32,
        h: f32,
        caret: i32,
        anchor: i32,
        blink: i32,
        metrics: *mut f32,
    );
    fn host_ui_selectable(ui: *mut HostUiOpaque, label: *const i8, selected: i32) -> i32;
    fn host_ui_checkbox(ui: *mut HostUiOpaque, label: *const i8, active: *mut i32) -> i32;
    fn host_ui_button_label(ui: *mut HostUiOpaque, label: *const i8) -> i32;
    fn host_ui_slide_float(ui: *mut HostUiOpaque, min: f32, val: f32, max: f32, step: f32) -> f32;
    fn host_ui_enum_row(ui: *mut HostUiOpaque, value: *const i8, h: f32) -> i32;
    fn host_ui_flags_fastpanel() -> i32;
    fn host_ui_edit(ui: *mut HostUiOpaque, buf: *mut i8, cap: i32) -> i32;
    fn host_ui_edit_committed() -> i32;
    fn host_ui_bar(ui: *mut HostUiOpaque, n: i32, x0: *const f32, x1: *const f32, rgba: *const u8);
    fn host_ui_image(
        ui: *mut HostUiOpaque,
        tex_id: i32,
        img_w: i32,
        img_h: i32,
        rx: i32,
        ry: i32,
        rw: i32,
        rh: i32,
        row_h: f32,
    );
    fn host_ui_convert(
        ui: *mut HostUiOpaque,
        cmds: *mut HostUiCmd,
        max_cmds: i32,
        out: *mut HostUiDraw,
    ) -> i32;
    fn host_ui_finish(ui: *mut HostUiOpaque);
    fn host_ui_index_size() -> i32;
    fn host_ui_key_shift() -> i32;
    fn host_ui_key_ctrl() -> i32;
    fn host_ui_key_enter() -> i32;
    fn host_ui_key_tab() -> i32;
    fn host_ui_key_backspace() -> i32;
    fn host_ui_key_up() -> i32;
    fn host_ui_key_down_key() -> i32;
    fn host_ui_key_left() -> i32;
    fn host_ui_key_right() -> i32;
    fn host_ui_key_del() -> i32;
}

thread_local! {
    static CURRENT: Cell<*mut HostUiOpaque> = const { Cell::new(std::ptr::null_mut()) };
    static SCREEN: Cell<[f32; 2]> = const { Cell::new([1.0, 1.0]) };
}

fn current() -> *mut HostUiOpaque {
    CURRENT.with(|c| c.get())
}

pub struct UiKey;

impl UiKey {
    pub fn shift() -> i32 {
        unsafe { host_ui_key_shift() }
    }
    pub fn ctrl() -> i32 {
        unsafe { host_ui_key_ctrl() }
    }
    pub fn enter() -> i32 {
        unsafe { host_ui_key_enter() }
    }
    pub fn tab() -> i32 {
        unsafe { host_ui_key_tab() }
    }
    pub fn backspace() -> i32 {
        unsafe { host_ui_key_backspace() }
    }
    pub fn up() -> i32 {
        unsafe { host_ui_key_up() }
    }
    pub fn down() -> i32 {
        unsafe { host_ui_key_down_key() }
    }
    pub fn left() -> i32 {
        unsafe { host_ui_key_left() }
    }
    pub fn right() -> i32 {
        unsafe { host_ui_key_right() }
    }
    pub fn del() -> i32 {
        unsafe { host_ui_key_del() }
    }
}

#[derive(Clone)]
pub struct UiFrameInput {
    pub mouse: [f32; 2],
    pub buttons: [bool; 3],
    pub wheel: f32,
    pub text: String,
    pub keys: Vec<(i32, bool)>,
}

impl Default for UiFrameInput {
    fn default() -> Self {
        Self {
            mouse: [-1.0e6, -1.0e6],
            buttons: [false; 3],
            wheel: 0.0,
            text: String::new(),
            keys: Vec::new(),
        }
    }
}

pub struct HostUi {
    ui: *mut HostUiOpaque,
    pipeline: wgpu::RenderPipeline,
    font_bg: wgpu::BindGroup,
    /// Layout and sampler shared by image bind groups. wgpu validates bind
    /// groups against the exact layout object in the pipeline's layout, so
    /// image bind groups must reuse this same object.
    bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Link-time image texture bound as tex id 2 (see [`HostUi::set_image_rgba`]).
    image_bg: Option<wgpu::BindGroup>,
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    vb_cap: u64,
    ib_cap: u64,
    screen_buf: wgpu::Buffer,
    input: UiFrameInput,
    screen: [f32; 2],
    /// Grow-only command staging for [`HostUi::end_frame`] (no per-frame
    /// allocation; only the first frame allocates).
    cmds: Vec<HostUiCmd>,
}

unsafe impl Send for HostUi {}

impl HostUi {
    /// `console_font_px` is the screen-scaled console font size (see
    /// [`console_font_px`]); the rest of the host UI keeps the 13 px base font.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        console_font_px: f32,
    ) -> Self {
        // Google Fonts' Roboto Mono, vendored by RmlUi under SIL OFL 1.1
        // (see LICENSE.txt beside the font).
        static CONSOLE_FONT_TTF: &[u8] =
            include_bytes!("../../../3rdparty/RmlUi/Samples/assets/RobotoMono-Regular.ttf");
        // SAFETY: The byte pointer and length describe a static, valid TTF.
        let ui = unsafe {
            host_ui_create(
                console_font_px,
                CONSOLE_FONT_TTF.as_ptr(),
                CONSOLE_FONT_TTF.len(),
            )
        };
        assert!(!ui.is_null(), "failed to initialize the host UI font atlas");
        let (pixels, w, h) = unsafe {
            let mut w = 0;
            let mut h = 0;
            let ptr = host_ui_atlas_pixels(ui, &mut w, &mut h);
            let n = (w as usize) * (h as usize) * 4;
            let bytes = if ptr.is_null() || n == 0 {
                vec![255u8; 4]
            } else {
                std::slice::from_raw_parts(ptr, n).to_vec()
            };
            (bytes, w.max(1) as u32, h.max(1) as u32)
        };
        unsafe { host_ui_atlas_end(ui) };

        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("host-ui-font"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let font_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("host-ui-bgl"),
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
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("host-ui-samp"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let screen_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("host-ui-screen"),
            size: 8,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let font_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("host-ui-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&font_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: screen_buf.as_entire_binding(),
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("host-ui-shader"),
            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("host-ui-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("host-ui"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 20,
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
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Unorm8x4,
                            offset: 16,
                            shader_location: 2,
                        },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let vb_cap = 256 * 1024;
        let ib_cap = 128 * 1024;
        let vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("host-ui-vb"),
            size: vb_cap,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ib = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("host-ui-ib"),
            size: ib_cap,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            ui,
            pipeline,
            font_bg,
            bgl,
            sampler,
            image_bg: None,
            vb,
            ib,
            vb_cap,
            ib_cap,
            screen_buf,
            input: UiFrameInput::default(),
            screen: [1.0, 1.0],
            cmds: Vec::new(),
        }
    }

    pub fn set_input(&mut self, input: UiFrameInput) {
        self.input = input;
    }

    /// Upload an RGBA8 image and bind it as the link-time image texture
    /// (tex id 2 for [`image`]). Subsequent calls are no-ops; the texture is
    /// recreated whenever this `HostUi` is, so callers should invoke this
    /// every frame they draw an image and let the early-out absorb the cost.
    pub fn set_image_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rgba: &[u8],
        w: u32,
        h: u32,
    ) {
        if self.image_bg.is_some() || rgba.len() < (w as usize) * (h as usize) * 4 {
            return;
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("host-ui-image"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.image_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("host-ui-image-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.screen_buf.as_entire_binding(),
                },
            ],
        }));
    }

    pub fn begin_frame(&mut self, width: f32, height: f32) {
        self.screen = [width.max(1.0), height.max(1.0)];
        let ui = self.ui;
        let input = std::mem::take(&mut self.input);
        unsafe {
            host_ui_input_begin(ui);
            host_ui_motion(ui, input.mouse[0], input.mouse[1]);
            for (i, down) in input.buttons.iter().enumerate() {
                host_ui_button(
                    ui,
                    i as i32,
                    input.mouse[0],
                    input.mouse[1],
                    if *down { 1 } else { 0 },
                );
            }
            if input.wheel != 0.0 {
                host_ui_scroll(ui, input.wheel);
            }
            for (key, down) in &input.keys {
                host_ui_key(ui, *key, if *down { 1 } else { 0 });
            }
            for ch in input.text.chars() {
                host_ui_unicode(ui, ch as u32);
            }
            host_ui_input_end(ui);
        }
        CURRENT.with(|c| c.set(ui));
        SCREEN.with(|s| s.set(self.screen));
    }

    fn ensure_geom(&mut self, device: &wgpu::Device, vbytes: u64, ibytes: u64) {
        if vbytes > self.vb_cap {
            let cap = vbytes.next_power_of_two().max(self.vb_cap);
            self.vb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("host-ui-vb"),
                size: cap,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.vb_cap = cap;
        }
        if ibytes > self.ib_cap {
            let cap = ibytes.next_power_of_two().max(self.ib_cap);
            self.ib = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("host-ui-ib"),
                size: cap,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.ib_cap = cap;
        }
    }

    pub fn end_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
    ) {
        CURRENT.with(|c| c.set(std::ptr::null_mut()));
        // Reused across frames (grow-only): the converter refills it in place.
        let mut cmds = std::mem::take(&mut self.cmds);
        cmds.resize(8192, HostUiCmd::default());
        let mut draw = HostUiDraw {
            verts: std::ptr::null(),
            vert_stride: 20,
            vert_count: 0,
            indices: std::ptr::null(),
            index_count: 0,
        };
        let mut n =
            unsafe { host_ui_convert(self.ui, cmds.as_mut_ptr(), cmds.len() as i32, &mut draw) };
        if n == cmds.len() as i32 {
            cmds.resize(cmds.len() * 2, HostUiCmd::default());
            n = unsafe {
                host_ui_convert(self.ui, cmds.as_mut_ptr(), cmds.len() as i32, &mut draw)
            };
        }
        if n > 0 && !draw.verts.is_null() && draw.vert_count > 0 && draw.index_count > 0 {
            let vbytes = (draw.vert_count as usize) * (draw.vert_stride as usize);
            let ibytes = (draw.index_count as usize) * (unsafe { host_ui_index_size() } as usize);
            self.ensure_geom(device, vbytes as u64, ibytes as u64);
            {
                let verts = unsafe { std::slice::from_raw_parts(draw.verts, vbytes) };
                let indices = unsafe { std::slice::from_raw_parts(draw.indices, ibytes) };
                queue.write_buffer(&self.vb, 0, verts);
                queue.write_buffer(&self.ib, 0, indices);
                let screen = [self.screen[0], self.screen[1]];
                queue.write_buffer(&self.screen_buf, 0, bytemuck::bytes_of(&screen));
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("host-ui"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });
                let _ = device;
                pass.set_pipeline(&self.pipeline);
                let mut pass = pass;
                pass.set_vertex_buffer(0, self.vb.slice(..));
                let index_fmt = if unsafe { host_ui_index_size() } == 4 {
                    wgpu::IndexFormat::Uint32
                } else {
                    wgpu::IndexFormat::Uint16
                };
                pass.set_index_buffer(self.ib.slice(..ibytes as u64), index_fmt);
                let output = (target.texture().width(), target.texture().height());
                let scale = [
                    output.0 as f32 / self.screen[0],
                    output.1 as f32 / self.screen[1],
                ];
                for cmd in cmds.iter().take(n as usize) {
                    if cmd.elem_count <= 0 {
                        continue;
                    }
                    let x = cmd.x.max(0.0).floor();
                    let y = cmd.y.max(0.0).floor();
                    let bounds = [x, y, x + cmd.w.floor(), y + cmd.h.floor()];
                    let Some([x, y, w, h]) = crate::ui_pass::target_scissor(bounds, scale, output)
                    else {
                        continue;
                    };
                    pass.set_scissor_rect(x, y, w, h);
                    let bg = match self.image_bg.as_ref() {
                        Some(image_bg) if cmd.tex >= 2 => image_bg,
                        _ => &self.font_bg,
                    };
                    pass.set_bind_group(0, bg, &[]);
                    let start = cmd.index_offset as u32;
                    let end = start + cmd.elem_count as u32;
                    pass.draw_indexed(start..end, 0, 0..1);
                }
            }
        }
        self.cmds = cmds;
        unsafe { host_ui_finish(self.ui) };
    }
}

impl Drop for HostUi {
    fn drop(&mut self) {
        unsafe { host_ui_destroy(self.ui) };
    }
}

fn cstr(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap_or_else(|_| CString::new("").unwrap())
}

pub fn begin_overlay(title: &str, x: f32, y: f32, w: f32, h: f32) -> bool {
    let ui = current();
    if ui.is_null() {
        return false;
    }
    let t = cstr(title);
    unsafe { host_ui_begin(ui, t.as_ptr().cast(), x, y, w, h, host_ui_flags_overlay()) != 0 }
}

pub fn begin_panel(title: &str, x: f32, y: f32, w: f32, h: f32) -> bool {
    let ui = current();
    if ui.is_null() {
        return false;
    }
    let t = cstr(title);
    unsafe { host_ui_begin(ui, t.as_ptr().cast(), x, y, w, h, host_ui_flags_panel()) != 0 }
}

pub fn begin_console(w: f32, h: f32) -> bool {
    let ui = current();
    if ui.is_null() {
        return false;
    }
    let t = cstr("##console");
    unsafe {
        host_ui_begin(
            ui,
            t.as_ptr().cast(),
            0.0,
            0.0,
            w,
            h,
            host_ui_flags_console(),
        ) != 0
    }
}

/// Titled panel anchored to the given rect every frame (not movable/draggable).
pub fn begin_anchored_panel(title: &str, x: f32, y: f32, w: f32, h: f32) -> bool {
    let ui = current();
    if ui.is_null() {
        return false;
    }
    let t = cstr(title);
    unsafe { host_ui_begin(ui, t.as_ptr().cast(), x, y, w, h, host_ui_flags_fastpanel()) != 0 }
}

pub fn end_window() {
    let ui = current();
    if !ui.is_null() {
        unsafe { host_ui_end(ui) };
    }
}

pub fn label(text: &str) {
    label_colored(text, [0.9, 0.9, 0.9, 1.0]);
}

pub fn label_colored(text: &str, rgba: [f32; 4]) {
    let ui = current();
    if ui.is_null() {
        return;
    }
    let t = cstr(text);
    unsafe {
        host_ui_layout_dynamic(ui, 14.0, 1);
        host_ui_label(ui, t.as_ptr().cast(), rgba[0], rgba[1], rgba[2], rgba[3]);
    }
}

/// One screen-scaled alert row, console font height plus two pixels.
pub fn alert_label(text: &str, rgb: [f32; 3]) {
    let ui = current();
    if !ui.is_null() {
        let text = cstr(text);
        // SAFETY: the current UI and terminated label are live for this call.
        unsafe { host_ui_alert_label(ui, text.as_ptr(), rgb[0], rgb[1], rgb[2]) };
    }
}

pub fn separator() {
    let ui = current();
    if !ui.is_null() {
        unsafe { host_ui_separator(ui) };
    }
}

pub fn group_begin(id: &str, h: f32) -> bool {
    let ui = current();
    if ui.is_null() {
        return false;
    }
    let t = cstr(id);
    unsafe { host_ui_group_begin(ui, t.as_ptr().cast(), h) != 0 }
}

pub fn group_end(id: &str, follow_tail: bool) {
    let ui = current();
    if ui.is_null() {
        return;
    }
    let t = cstr(id);
    unsafe { host_ui_group_end(ui, t.as_ptr().cast(), if follow_tail { 1 } else { 0 }) };
}

/// Current scroll offset of a named group, `(x, y)`. Call while only the
/// outer window is open (not inside the group itself).
pub fn group_scroll(id: &str) -> (u32, u32) {
    let ui = current();
    if ui.is_null() {
        return (0, 0);
    }
    let mut x = 0u32;
    let mut y = 0u32;
    let t = cstr(id);
    unsafe { host_ui_group_scroll_get(ui, t.as_ptr().cast(), &mut x, &mut y) };
    (x, y)
}

/// Set a named group's scroll offset; nuklear clamps it to the content at
/// panel end. Call while only the outer window is open.
pub fn group_scroll_set(id: &str, x: u32, y: u32) {
    let ui = current();
    if ui.is_null() {
        return;
    }
    let t = cstr(id);
    unsafe { host_ui_group_scroll_set(ui, t.as_ptr().cast(), x, y) };
}

/// Height (px) of the screen-scaled console font — the basis for every
/// console row height.
pub fn console_font_height() -> f32 {
    let ui = current();
    if ui.is_null() {
        return 13.0;
    }
    unsafe { host_ui_console_font_height(ui) }
}

/// Lines `text` occupies at wrap width `avail` under nuklear's word wrap —
/// greedy fill, break after a space, an overlong word split per glyph — the
/// same split [`label_wrap_colored`] draws when its row is tall enough; at
/// least one line. Wrap preflight for log row sizing: never relies on a
/// ceil-of-total-advance estimate, so long records cannot lose continuation
/// lines. Call while a window is open so the console font is live.
pub fn console_log_rows(text: &str, avail: f32) -> u32 {
    let ui = current();
    if ui.is_null() {
        return 1;
    }
    let t = cstr(text);
    let n = unsafe { host_ui_console_wrap_lines(ui, t.as_ptr().cast(), avail) };
    n.max(1) as u32
}

/// Reserve one widget row of the given height in the current layout.
pub fn row_height(h: f32) {
    let ui = current();
    if ui.is_null() {
        return;
    }
    unsafe { host_ui_layout_dynamic(ui, h, 1) };
}

/// Wrapped label within a row the caller sized for its line count.
pub fn label_wrap_colored(text: &str, rgba: [f32; 4]) {
    let ui = current();
    if ui.is_null() {
        return;
    }
    let t = cstr(text);
    unsafe { host_ui_label_wrap(ui, t.as_ptr().cast(), rgba[0], rgba[1], rgba[2], rgba[3]) };
}

/// Suggestion row with an explicit row height; true when clicked.
pub fn selectable_h(label_text: &str, selected: bool, h: f32) -> bool {
    row_height(h);
    let ui = current();
    if ui.is_null() {
        return false;
    }
    let t = cstr(label_text);
    unsafe { host_ui_selectable(ui, t.as_ptr().cast(), if selected { 1 } else { 0 }) != 0 }
}

pub fn console_header(h: f32, pick: Option<usize>, count: usize, live: bool) {
    let ui = current();
    if !ui.is_null() {
        // SAFETY: current() is the active host window; all arguments are scalars.
        unsafe {
            host_ui_console_header(
                ui,
                h,
                pick.map_or(0, |i| i as i32 + 1),
                count as i32,
                live as i32,
            )
        };
    }
}

/// Retains horizontal scrolling and the last drawn field for pointer events.
#[derive(Default)]
pub struct ConsoleField([f32; 6]);

impl ConsoleField {
    pub fn contains(&self, x: f32, y: f32) -> bool {
        let [left, top, w, h, cell, _] = self.0;
        x >= left - cell * 4.0 && x < left + w + cell && y >= top && y < top + h
    }

    pub fn byte_at(&self, text: &str, x: f32) -> usize {
        let [left, _, _, _, cell, first] = self.0;
        let col = (first + (x - left) / cell.max(1.0)).round() as usize;
        text.char_indices().nth(col).map_or(text.len(), |(i, _)| i)
    }

    pub fn draw(&mut self, text: &str, h: f32, caret: usize, anchor: usize, blink: bool) {
        let ui = current();
        if ui.is_null()
            || !text.is_char_boundary(caret)
            || !text.is_char_boundary(anchor)
            || text.len() > i32::MAX as usize
        {
            return;
        }
        // SAFETY: C reads at most len bytes, with both indices checked above,
        // and updates the six metrics in place. No pointers escape the call.
        unsafe {
            host_ui_console_line(
                ui,
                text.as_ptr().cast(),
                text.len() as i32,
                h,
                caret as i32,
                anchor as i32,
                blink as i32,
                self.0.as_mut_ptr(),
            );
        }
    }
}

pub fn selectable(label_text: &str, selected: bool) -> bool {
    let ui = current();
    if ui.is_null() {
        return false;
    }
    let t = cstr(label_text);
    unsafe {
        host_ui_layout_dynamic(ui, 18.0, 1);
        host_ui_selectable(ui, t.as_ptr().cast(), if selected { 1 } else { 0 }) != 0
    }
}

/// Checkbox row; returns true when the user toggled it this frame.
pub fn checkbox(label_text: &str, active: &mut bool) -> bool {
    let ui = current();
    if ui.is_null() {
        return false;
    }
    let t = cstr(label_text);
    let mut a = *active as i32;
    let changed = unsafe { host_ui_checkbox(ui, t.as_ptr().cast(), &mut a) != 0 };
    *active = a != 0;
    changed
}

/// Full-width button row; true while the user is clicking it this frame.
pub fn button(label_text: &str) -> bool {
    let ui = current();
    if ui.is_null() {
        return false;
    }
    let t = cstr(label_text);
    unsafe { host_ui_button_label(ui, t.as_ptr().cast()) != 0 }
}

/// Slider row; `Some(new)` only on frames where the user moved it.
pub fn slider_float(value: f32, min: f32, max: f32, step: f32) -> Option<f32> {
    let ui = current();
    if ui.is_null() {
        return None;
    }
    let moved = unsafe { host_ui_slide_float(ui, min, value, max, step) };
    (moved != value).then_some(moved)
}

/// `< value >` selector row; -1 / +1 when a side button was clicked, else 0.
pub fn enum_row(value: &str, h: f32) -> i32 {
    let ui = current();
    if ui.is_null() {
        return 0;
    }
    let t = cstr(value);
    unsafe { host_ui_enum_row(ui, t.as_ptr().cast(), h) }
}

pub fn edit_line(buf: &mut [u8]) -> bool {
    let ui = current();
    if ui.is_null() || buf.is_empty() {
        return false;
    }
    unsafe {
        host_ui_layout_dynamic(ui, 24.0, 1);
        let flags = host_ui_edit(ui, buf.as_mut_ptr() as *mut i8, buf.len() as i32);
        (flags & host_ui_edit_committed()) != 0
    }
}

pub fn key_pressed(key: i32) -> bool {
    let ui = current();
    if ui.is_null() {
        return false;
    }
    unsafe { host_ui_key_pressed(ui, key) != 0 }
}

pub fn bar(spans: &[(f32, f32, [u8; 4])]) {
    let ui = current();
    if ui.is_null() {
        return;
    }
    let mut x0 = Vec::with_capacity(spans.len());
    let mut x1 = Vec::with_capacity(spans.len());
    let mut rgba = Vec::with_capacity(spans.len() * 4);
    for (a, b, c) in spans {
        x0.push(*a);
        x1.push(*b);
        rgba.extend_from_slice(c);
    }
    unsafe {
        host_ui_layout_dynamic(ui, 14.0, 1);
        host_ui_bar(
            ui,
            spans.len() as i32,
            x0.as_ptr(),
            x1.as_ptr(),
            rgba.as_ptr(),
        );
    }
}

const WGSL: &str = r#"
struct VsIn {
  @location(0) pos: vec2<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) col: vec4<f32>,
};
struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) col: vec4<f32>,
};
struct Screen { size: vec2<f32> };
@group(0) @binding(2) var<uniform> screen: Screen;
@group(0) @binding(0) var font_tex: texture_2d<f32>;
@group(0) @binding(1) var font_samp: sampler;

@vertex
fn vs_main(in: VsIn) -> VsOut {
  var o: VsOut;
  let ndc = vec2<f32>(in.pos.x / screen.size.x * 2.0 - 1.0, 1.0 - in.pos.y / screen.size.y * 2.0);
  o.clip = vec4<f32>(ndc, 0.0, 1.0);
  o.uv = in.uv;
  o.col = in.col;
  return o;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let t = textureSample(font_tex, font_samp, in.uv);
  // texture × color: the font atlas stores white glyphs (col is the tint),
  // nk_image widgets pass nk_white — so the sampled rgb reaches the screen.
  return vec4<f32>(t.rgb * in.col.rgb, t.a * in.col.a);
}
"#;

/// Sub-image row: reserves one static-layout widget row of height `row_h`
/// and width following the region aspect (`row_h · rw/rh`), then draws the
/// given texel region of link-time tex id `tex_id` into those bounds — a
/// square region draws square regardless of the window width. Valid only
/// while a window is open.
pub fn image(tex_id: i32, img_w: i32, img_h: i32, region: [i32; 4], row_h: f32) {
    let ui = current();
    if ui.is_null() {
        return;
    }
    unsafe {
        host_ui_image(
            ui, tex_id, img_w, img_h, region[0], region[1], region[2], region[3], row_h,
        );
    }
}

pub fn screen() -> [f32; 2] {
    SCREEN.with(|s| s.get())
}

/// Size the monospace console face in whole pixels. A readable floor on
/// small windows, with no abrupt doubling at 1080p.
pub fn console_font_px(screen_w: f32, screen_h: f32) -> f32 {
    (screen_w.min(screen_h) * (26.0 / 1440.0))
        .round()
        .clamp(16.0, 52.0)
}

#[cfg(test)]
mod tests {
    use super::console_font_px;

    #[test]
    fn console_font_scales_with_screen() {
        assert!(console_font_px(1280.0, 720.0) < console_font_px(1920.0, 1080.0));
        assert_eq!(console_font_px(2560.0, 1440.0), 26.0);
        assert_eq!(console_font_px(3840.0, 2160.0), 39.0);
        // Clamped at both ends; portrait uses the shorter side.
        assert_eq!(
            console_font_px(500.0, 300.0),
            console_font_px(1280.0, 720.0)
        );
        assert_eq!(console_font_px(7680.0, 4320.0), 52.0);
        assert_eq!(
            console_font_px(720.0, 1280.0),
            console_font_px(1280.0, 720.0)
        );
    }
}

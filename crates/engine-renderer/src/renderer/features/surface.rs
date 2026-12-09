//! Surface offscreen passes: pending `UiFrame`s render into per-surface RTs
//! (`surface_<id>`, `Rgba8UnormSrgb`, ensure-pattern like the hud RT), then
//! screen sprites draw topmost above the UI composite. Declared post-phase
//! passes of the [`Surfaces`] feature, ordered after the UI composite.

use std::collections::HashMap;

use deerpunk_engine_common::frame::{frame_height, frame_width};

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::Renderer;
use crate::renderer::SurfaceTexture;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::ui_pass::UI_TEX_FORMAT;

/// The UI-surface feature: pending surface frames, their per-frame upload
/// flags and the rendered surface textures (sampled by the screen-sprite
/// pass and handed to the gamelib).
pub(crate) struct Surfaces {
    /// Pending surface frames: surface id → delta-merged `UiFrame`.
    pub(crate) pending: HashMap<u32, deerpunk_engine_common::ui_draw::UiFrame>,
    /// Per-surface upload flag consumed by the surface pass (mirrors
    /// `Renderer::ui_upload`).
    pub(crate) upload: HashMap<u32, bool>,
    /// Rendered surface textures keyed by surface id. Populated by the
    /// surface pass; sampled by the screen-sprite pass and handed to the
    /// gamelib as texture handles ([`Renderer::surface_texture`]).
    pub(crate) textures: HashMap<u32, SurfaceTexture>,
}

impl Surfaces {
    pub(crate) fn new() -> Self {
        Self {
            pending: HashMap::new(),
            upload: HashMap::new(),
            textures: HashMap::new(),
        }
    }
}

impl Renderer {
    /// Frame-graph pass `surfaces` (post phase): renders each pending
    /// surface frame into its offscreen RT and keeps the RT registered for
    /// the gamelib. Texture content persists between frames — a surface is
    /// redrawn only when a new frame arrives.
    fn surfaces_pass(&mut self, _ctx: &mut FrameCtx<'_>, encoder: &mut PassEncoder<'_>) {
        if self.surfaces.pending.is_empty() {
            return;
        }
        let ids: Vec<u32> = self.surfaces.pending.keys().copied().collect();
        for id in ids {
            let (w, h, upload) = {
                let Some(frame) = self.surfaces.pending.get(&id) else {
                    continue;
                };
                (
                    frame.screen[0].max(1),
                    frame.screen[1].max(1),
                    self.surfaces.upload.get(&id).copied().unwrap_or(true),
                )
            };
            self.ensure_surface_rt(id, w, h);
            let Some(view) = self.surfaces.textures.get(&id).map(|st| st.view.clone()) else {
                continue;
            };
            let frame = self
                .surfaces
                .pending
                .get(&id)
                .expect("pending surface frame");
            self.ui_pass.encode_surface(
                &self.gpu.device,
                &self.gpu.queue,
                encoder,
                id,
                &view,
                frame,
                upload,
            );
            // Frame consumed: the next `set_surface_frame` folds deltas only.
            self.surfaces.upload.insert(id, false);
        }
    }

    /// (Re)creates the surface RT when the surface appears or resizes
    /// (ensure-pattern like the hud RT). Bind group is sampled by the
    /// screen-sprite pass and handed to the gamelib.
    fn ensure_surface_rt(&mut self, id: u32, w: u32, h: u32) {
        if let Some(st) = self.surfaces.textures.get(&id) {
            if st.width == w && st.height == h {
                return;
            }
        }
        self.surfaces.textures.remove(&id);
        let label = format!("surface_{id}");
        let tex = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: UI_TEX_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self
            .ui_pass
            .create_texture_bind_group(&self.gpu.device, &view);
        self.surfaces.textures.insert(
            id,
            SurfaceTexture {
                texture: tex,
                view,
                bind_group,
                width: w,
                height: h,
            },
        );
    }

    /// Frame-graph pass `screen_sprites` (post phase): draws the accumulated
    /// screen sprites topmost onto the LDR surface, above the UI composite.
    /// Standard alpha blending; zero cost when the game pushed nothing this
    /// frame.
    fn screen_sprites_pass(&mut self, ctx: &mut FrameCtx<'_>, encoder: &mut PassEncoder<'_>) {
        let Some(surface_view) = ctx.surface_view else {
            return;
        };
        self.ui_pass.draw_screen_sprites(
            &self.gpu.device,
            &self.gpu.queue,
            encoder,
            surface_view,
            ctx.surface_format,
            (frame_width(), frame_height()),
            &self.surfaces.textures,
        );
    }
}

impl RenderFeature for Surfaces {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::SURFACES;

    fn enabled(pass: ForwardPass, r: &Renderer, ctx: &FrameCtx<'_>) -> bool {
        match pass {
            ForwardPass::Surfaces => !r.surfaces.pending.is_empty(),
            // The draw itself is a no-op when no sprites were pushed this
            // frame (ui_pass early-outs); the surface gates the pass.
            ForwardPass::ScreenSprites => ctx.surface_view.is_some(),
            _ => false,
        }
    }

    fn encode(
        pass: ForwardPass,
        r: &mut Renderer,
        ctx: &mut FrameCtx<'_>,
        enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        match pass {
            ForwardPass::Surfaces => r.surfaces_pass(ctx, enc),
            ForwardPass::ScreenSprites => r.screen_sprites_pass(ctx, enc),
            _ => unreachable!("Surfaces encodes only its declared passes"),
        }
    }
}

//! Post phase: the debug views (declared passes, ordered before the
//! tonemap), the tonemap/UI composite, and the LDR post chain + capture +
//! UI composite pass. One feature — the old nested `pass_gbuffer_debug` /
//! `pass_shadow_debug` calls inside the tonemap are now declared passes, and
//! the surfaces/screen-sprite passes moved to the `Surfaces` feature.

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::Renderer;

/// The post-phase feature: the LDR post chain + its animation clock, the
/// debug-view modes and passes, and the tonemap/UI composite.
pub(crate) struct Post {
    /// LDR post-fx compositor (gamelib-registered effects) after tonemap.
    chain: crate::postfx::PostFxChain,
    /// Post-chain animation clock (time seconds; frame = floor(time * 30)).
    chain_start: std::time::Instant,
    /// `r_gbuffer_debug` — 0 off, 1 normals, 2 albedo: the tonemap slot
    /// shows the chosen G-buffer target instead of the scene.
    gbuffer_debug: u32,
    /// `r_shadow_debug` — 0 off, else the 1-based sun cascade whose depth
    /// layer the tonemap slot shows (clamped to `MAX_SHADOW_CASCADES`).
    shadow_debug: u32,
    /// `r_ao 2` — the tonemap slot shows the AO feature's denoised
    /// visibility as grayscale (white = unoccluded) instead of the scene;
    /// only while `r_gbuffer_debug` is 0 (that view keeps the slot).
    ao_debug: bool,
    /// G-buffer debug view (`r_gbuffer_debug`, `features/gbuffer.rs`): the
    /// fullscreen pass that replaces the tonemap slot.
    gbuffer_debug_view: crate::renderer::features::gbuffer::GbufferDebug,
    /// Sun cascade debug view (`r_shadow_debug`, `features/shadow.rs`): the
    /// fullscreen pass that replaces the tonemap slot with one cascade's
    /// depth layer.
    shadow_debug_view: crate::renderer::features::shadow::ShadowDebugView,
}

impl Post {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self {
            chain: crate::postfx::PostFxChain::new(device, queue),
            chain_start: std::time::Instant::now(),
            gbuffer_debug: 0,
            shadow_debug: 0,
            ao_debug: false,
            gbuffer_debug_view: crate::renderer::features::gbuffer::GbufferDebug::new(device),
            shadow_debug_view: crate::renderer::features::shadow::ShadowDebugView::new(device),
        }
    }

    /// The LDR post chain (read by the HUD/light-marker target routing and
    /// the HDR resize path).
    pub(crate) fn chain(&self) -> &crate::postfx::PostFxChain {
        &self.chain
    }

    pub(crate) fn chain_mut(&mut self) -> &mut crate::postfx::PostFxChain {
        &mut self.chain
    }

    fn raw_ao(&self, ctx: &FrameCtx<'_>) -> bool {
        self.gbuffer_debug == 0 && self.ao_debug && ctx.res.ao_ready
    }

    /// `r_gbuffer_debug` setter (0 off, 1 normals, 2 albedo; clamped).
    pub(crate) fn set_gbuffer_debug(&mut self, mode: u32) {
        self.gbuffer_debug = mode.min(2);
    }

    /// `r_ao 2` setter: show the denoised AO in the tonemap slot.
    pub(crate) fn set_ao_debug(&mut self, on: bool) {
        self.ao_debug = on;
    }

    /// `r_shadow_debug` setter (0 off, else the 1-based cascade; clamped —
    /// values beyond the cascade count show nothing, the tonemap runs).
    pub(crate) fn set_shadow_debug(&mut self, mode: u32) {
        self.shadow_debug = mode.min(crate::renderer::features::shadow::MAX_SHADOW_CASCADES as u32);
    }
}

impl Renderer {
    /// `r_ao 2` — show the AO feature's denoised visibility in the tonemap
    /// slot (see [`Post::set_ao_debug`]).
    pub fn set_ao_debug(&mut self, on: bool) {
        self.post.set_ao_debug(on);
    }

    /// The tonemap slot's destination: the output-sized LDR intermediate
    /// while the post-fx chain is active (the compositor reads it and writes
    /// the surface afterwards), else the surface itself. Shared by the tonemap
    /// and the debug views (this feature's two and `features/ssil.rs`'s one)
    /// so they all target the same slot.
    pub(crate) fn post_tonemap_dst(
        &mut self,
        ctx: &FrameCtx<'_>,
    ) -> Option<(wgpu::TextureView, wgpu::TextureFormat)> {
        ctx.surface_view?;
        // Rebuild the compositor pipeline before deciding the tonemap target:
        // the post pass runs in registry order, so frame 1 must already know.
        self.post.chain.ensure(&self.gpu.device, ctx.surface_format);
        let chain_active = self.post.chain.active() && !self.post.raw_ao(ctx);
        let target_format = if chain_active {
            wgpu::TextureFormat::Rgba16Float
        } else {
            ctx.surface_format
        };
        let dst_view_owned: wgpu::TextureView = if chain_active {
            self.hdr
                .ldr_view
                .as_ref()
                .expect("LDR texture not initialized")
                .clone()
        } else {
            ctx.surface_view.unwrap().clone()
        };
        Some((dst_view_owned, target_format))
    }

    /// Frame-graph pass `gbuffer_debug` (post phase, `r_gbuffer_debug`):
    /// draw the chosen G-buffer target into the tonemap's destination
    /// instead of the tonemapped scene (the LDR post chain still runs over
    /// it). Skipped when this frame ran no geometry prepass — the tonemap
    /// then runs unchanged.
    fn gbuffer_debug_pass(
        &mut self,
        ctx: &mut FrameCtx<'_>,
        encoder: &mut PassEncoder<'_>,
        dst_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
    ) {
        let (w, h) = self.output_size();
        let mode = self.post.gbuffer_debug;
        // `r_ao 2`: the AO feature's denoised visibility takes the slot
        // only when the primary camera produced a result this frame.
        let ao_debug = mode == 0 && self.post.ao_debug;
        let (src, uniform_mode) = if ao_debug {
            (
                self.ao
                    .result_view()
                    .expect("AO debug gated on the AO feature being enabled")
                    .clone(),
                crate::renderer::features::gbuffer::DEBUG_AO,
            )
        } else {
            let gbuffer = ctx
                .res
                .gbuffer
                .as_ref()
                .expect("gbuffer debug gated on the frame's G-buffer slot");
            let src = if mode == crate::renderer::features::gbuffer::DEBUG_ALBEDO {
                gbuffer.albedo.clone()
            } else {
                gbuffer.normal.clone()
            };
            (src, mode)
        };
        self.post
            .gbuffer_debug_view
            .ensure_pipeline(&self.gpu.device, format);
        let debug = &self.post.gbuffer_debug_view;
        let pipeline = debug
            .pipeline
            .as_ref()
            .expect("pipeline ensured above")
            .clone();
        let bg = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gbuffer debug bg"),
                layout: &debug.bg_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src),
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
            bytemuck::bytes_of(&crate::renderer::features::gbuffer::DebugUniform {
                screen: [w as f32, h as f32],
                mode: uniform_mode,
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
        // The tonemap skips: the debug view took its slot.
        ctx.res.tonemap_replaced = true;
        ctx.prof.tonemap_ui.chain_ms = ctx.lap.elapsed().as_secs_f32() * 1000.0;
    }

    /// Frame-graph pass `shadow_debug` (post phase, `r_shadow_debug`): draw
    /// one sun cascade's depth layer into the tonemap's destination the same
    /// way. Skipped when this frame ran no sun shadow pass (or the cascade
    /// index is beyond the map) — the tonemap then runs unchanged.
    fn shadow_debug_pass(
        &mut self,
        ctx: &mut FrameCtx<'_>,
        encoder: &mut PassEncoder<'_>,
        dst_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
    ) {
        let (w, h) = self.output_size();
        let layer_views = ctx
            .res
            .shadow_debug_views
            .as_ref()
            .expect("shadow debug gated on the frame's cascade views");
        let mode = self.post.shadow_debug;
        let src = layer_views
            .get((mode - 1) as usize)
            .expect("shadow debug gated on the cascade index");
        let map_size = self.shadow_map.as_ref().map_or(0, |map| map.size);
        self.post
            .shadow_debug_view
            .ensure_pipeline(&self.gpu.device, format);
        let debug = &self.post.shadow_debug_view;
        let pipeline = debug
            .pipeline
            .as_ref()
            .expect("pipeline ensured above")
            .clone();
        self.gpu.queue.write_buffer(
            &debug.uniform_buf,
            0,
            bytemuck::bytes_of(&crate::renderer::features::shadow::ShadowDebugUniform {
                screen: [w as f32, h as f32],
                map_size: [map_size as f32; 2],
            }),
        );
        let bg = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow debug bg"),
                layout: &debug.bg_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: debug.uniform_buf.as_entire_binding(),
                    },
                ],
            });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shadow debug view"),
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
        // The tonemap skips: the debug view took its slot.
        ctx.res.tonemap_replaced = true;
        ctx.prof.tonemap_ui.chain_ms = ctx.lap.elapsed().as_secs_f32() * 1000.0;
    }

    /// Frame-graph pass `tonemap_ui` (post phase): tonemap HDR onto the
    /// output-sized LDR intermediate while the post-fx chain is active,
    /// otherwise straight onto the surface (no registered effects). Skipped
    /// when a debug view took the slot this frame.
    fn tonemap_pass(&mut self, ctx: &mut FrameCtx<'_>, encoder: &mut PassEncoder<'_>) {
        // Sub-timings for `r_speeds`; multiple cameras overwrite (last run wins).
        ctx.prof.tonemap_ui = Default::default();
        let (dst_view_owned, target_format) = self
            .post_tonemap_dst(ctx)
            .expect("tonemap gated on the surface being present");
        self.ensure_tonemap_pipeline(target_format);
        let (w, h) = self.output_size();
        let dst_view = &dst_view_owned;
        let hdr_view_ref = self.hdr.view.as_ref().expect("HDR texture not initialized");
        let exposure = self.hdr.exposure;
        let tonemap_mode = self.hdr.tonemap_mode;
        let pipeline = self.hdr.tonemap_pipeline.as_ref().unwrap().clone();
        // The bloom chain's output, published by the bloom pass.
        let (bloom_view, bloom_intensity) = match &ctx.res.bloom.view {
            Some(view) => (Some(view), ctx.res.bloom.intensity),
            None => (None, 0.0),
        };
        self.postfx.encode_tonemap_chain(
            &self.gpu.device,
            &self.gpu.queue,
            encoder,
            hdr_view_ref,
            bloom_view,
            bloom_intensity,
            w,
            h,
            ctx.surface_format,
            dst_view,
            &pipeline,
            &self.hdr.tonemap_uniform_buf,
            exposure,
            tonemap_mode,
            self.scene_sun_dir,
            ctx.snapshot.view_proj,
            ctx.snapshot.camera_pos,
            Some(ctx.prof),
        );
        ctx.prof.tonemap_ui.chain_ms = ctx.lap.elapsed().as_secs_f32() * 1000.0;
    }

    /// Frame-graph pass `post_fx` (post phase): the single-pass post-fx
    /// compositor onto the surface, then the one-shot capture copy and the
    /// UI composite. RmlUi draws on top of the effects. The surface RT passes
    /// (`surfaces`, `screen_sprites`) follow this one in the registry.
    fn postfx_pass(&mut self, ctx: &mut FrameCtx<'_>, encoder: &mut PassEncoder<'_>) {
        let Some(surface_view) = ctx.surface_view else {
            return;
        };

        if self.post.chain().active() && !self.post.raw_ao(ctx) {
            let (w, h) = self.output_size();
            let time = self.post.chain_start.elapsed().as_secs_f32();
            // riteg's iFrame advances at the 30 fps authoring rate regardless
            // of render fps, so the tape model plays at real-time speed.
            let frame = (time * 30.0).floor();
            // Temporal postfx (`t_history`, opted in via
            // `v1:renderer:postfx_history`): prime a freshly (re)created
            // history texture with this frame's LDR before the chain reads it,
            // then store this frame for the next. With a non-zero decay
            // (`v1:renderer:postfx_history_decay`) the store accumulates a
            // multi-frame trail (`mix(ldr, prev_accum, decay)`); at decay 0 it
            // stays the plain copy. Disabled → no textures, no copy.
            let copy_history =
                |encoder: &mut wgpu::CommandEncoder, src: &wgpu::Texture, dst: &wgpu::Texture| {
                    encoder.copy_texture_to_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: src,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: dst,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                    );
                };
            {
                let chain = self.post.chain_mut();
                chain.ensure_history(&self.gpu.device, w, h);
                if chain.history_used() && chain.history_prime() {
                    if let (Some(src), Some(dst)) =
                        (self.hdr.ldr_texture.as_ref(), chain.history_texture())
                    {
                        copy_history(encoder, src, dst);
                        chain.mark_history_primed();
                    }
                }
            }
            let ldr_view = self
                .hdr
                .ldr_view
                .as_ref()
                .expect("LDR texture not initialized");
            self.post.chain_mut().encode(
                &self.gpu.device,
                &self.gpu.queue,
                encoder,
                ldr_view,
                w,
                h,
                surface_view,
                time,
                frame,
                // The auto-exposure probe's scene measurement — the scotopic
                // gate reads it (the tonemapped image itself is compensated,
                // so it cannot tell darkness from here).
                self.hdr.lum_log_avg,
            );
            let chain = self.post.chain_mut();
            if chain.history_used() {
                if chain.history_decay() > 0.0 {
                    chain.encode_accumulate(
                        &self.gpu.device,
                        &self.gpu.queue,
                        encoder,
                        ldr_view,
                        w,
                        h,
                    );
                } else if let (Some(src), Some(dst)) =
                    (self.hdr.ldr_texture.as_ref(), chain.history_texture())
                {
                    copy_history(encoder, src, dst);
                }
            }
        }
        ctx.prof.tonemap_ui.post_ms = ctx.lap.elapsed().as_secs_f32() * 1000.0;

        // Capture before the RmlUi, screen-sprite and host UI overlays.
        let capture_at = std::time::Instant::now();
        self.encode_capture_copy(encoder);
        ctx.prof.tonemap_ui.capture_ms = capture_at.elapsed().as_secs_f32() * 1000.0;

        // UI overlay (RmlUi geometry) on LDR surface
        if let Some(ui) = self.pending_ui.as_ref() {
            let upload = std::mem::take(&mut self.ui_upload);
            let device = &self.gpu.device;
            let queue = &self.gpu.queue;
            // Offscreen cameras update their pixels independently of RmlUi.
            let live_texture = !upload
                && !self.linked_camera_handles.is_empty()
                && ui
                    .draws
                    .iter()
                    .any(|draw| self.linked_camera_handles.contains(&draw.texture_id));
            let ui_pass = &mut self.ui_pass;
            ui_pass.encode(
                device,
                queue,
                encoder,
                surface_view,
                ctx.surface_format,
                ui,
                upload,
                live_texture,
                Some(ctx.prof),
            );
        }
    }
}

impl RenderFeature for Post {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::POST;

    fn enabled(pass: ForwardPass, r: &Renderer, ctx: &FrameCtx<'_>) -> bool {
        match pass {
            // The debug views replace the tonemap slot: first come first
            // served in declaration order (G-buffer before shadow, as
            // before), and the tonemap skips when one took the slot. The
            // AO debug view (`r_ao 2`) yields to `r_gbuffer_debug`.
            ForwardPass::GbufferDebug => {
                (r.post.gbuffer_debug != 0 && ctx.res.gbuffer.is_some()) || r.post.raw_ao(ctx)
            }
            ForwardPass::ShadowDebug => {
                r.post.shadow_debug != 0
                    && !ctx.res.tonemap_replaced
                    && ctx
                        .res
                        .shadow_debug_views
                        .as_ref()
                        .is_some_and(|views| views.len() >= r.post.shadow_debug as usize)
            }
            ForwardPass::TonemapUi => ctx.surface_view.is_some() && !ctx.res.tonemap_replaced,
            ForwardPass::PostFx => ctx.surface_view.is_some(),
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
            ForwardPass::GbufferDebug | ForwardPass::ShadowDebug => {
                let Some((dst_view, format)) = r.post_tonemap_dst(ctx) else {
                    return;
                };
                if pass == ForwardPass::GbufferDebug {
                    r.gbuffer_debug_pass(ctx, enc, &dst_view, format);
                } else {
                    r.shadow_debug_pass(ctx, enc, &dst_view, format);
                }
            }
            ForwardPass::TonemapUi => r.tonemap_pass(ctx, enc),
            ForwardPass::PostFx => r.postfx_pass(ctx, enc),
            _ => unreachable!("Post encodes only its declared passes"),
        }
    }
}

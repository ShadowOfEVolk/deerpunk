//! Auto-split from `encode_frame` (frame graph pass).

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::Renderer;

/// The HUD sprite pass. Stateless: the HUD instance buffers, the sprite
/// atlas and the format-keyed sprite pipelines are shared renderer
/// infrastructure.
pub(crate) struct Hud;

impl Renderer {
    /// Frame-graph pass `hud` (post phase): HUD overlay at output
    /// resolution (load, no clear).
    fn hud_pass(
        &mut self,
        ctx: &mut FrameCtx<'_>,
        encoder: &mut PassEncoder<'_>,
        pipeline: &wgpu::RenderPipeline,
        hud_vp: [[f32; 4]; 4],
    ) {
        // HUD instances are authored in output pixels, so they draw at output
        // resolution — never into the scene-sized HDR. The sprite pipeline is
        // format-keyed: LDR shares the HDR pipeline's format, the surface
        // needs its own.
        let (dst_view, hud_pipeline) = match ctx.surface_view {
            // Offscreen frames have no surface — keep the old HDR target.
            None => (ctx.hdr_view.clone(), pipeline.clone()),
            // With an active post-fx chain the output-sized LDR intermediate
            // feeds the compositor, which composites the HUD onto the surface
            // with the scene.
            Some(_) if self.post.chain().active() => {
                let view = self
                    .hdr
                    .ldr_view
                    .clone()
                    .expect("LDR texture not initialized");
                (view, pipeline.clone())
            }
            // Without a chain the tonemap already wrote the surface, so the
            // HUD draws straight onto it.
            Some(surface_view) => {
                let format = ctx.surface_format;
                let hud_pipeline = match self.pipelines.get(&format) {
                    Some(p) => p.clone(),
                    None => {
                        let p = self.build_pipeline(format);
                        self.pipelines.insert(format, p.clone());
                        p
                    }
                };
                (surface_view.clone(), hud_pipeline)
            }
        };
        let gpu_hud = self.build_instances_from(&ctx.snapshot.hud);
        self.write_hud_buffers(&gpu_hud, hud_vp);
        ctx.draw_acc.note_pass();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("hud pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &dst_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        ctx.draw_acc.note_pipeline();
        pass.set_pipeline(&hud_pipeline);
        ctx.draw_acc.note_bind();
        pass.set_bind_group(0, &self.hud_globals_bg, &[]);
        Self::draw_batched(
            &mut pass,
            &ctx.snapshot.hud,
            &self.sprite_bg,
            &self.map_bg,
            &self.font_bg,
            ctx.draw_acc,
        );
    }
}

impl RenderFeature for Hud {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::HUD;

    fn enabled(
        _pass: ForwardPass,
        _r: &Renderer,
        ctx: &crate::frame::context::FrameCtx<'_>,
    ) -> bool {
        !ctx.snapshot.hud.is_empty()
    }

    fn encode(
        pass: ForwardPass,
        r: &mut Renderer,
        ctx: &mut FrameCtx<'_>,
        enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        debug_assert_eq!(pass, ForwardPass::Hud);
        let pipeline = ctx.sprite_pipeline.clone();
        r.hud_pass(ctx, enc, &pipeline, ctx.hud_vp);
    }
}

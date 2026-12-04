//! Auto-split from `encode_frame` (frame graph pass).

use crate::frame::context::FrameCtx;
use crate::render_profile::lap_ms;
use crate::renderer::Renderer;

impl Renderer {
    pub(crate) fn pass_hud(
        &mut self,
        ctx: &mut FrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        hud_vp: [[f32; 4]; 4],
    ) {
        // --- HUD overlay (load, no clear) ---
        if ctx.snapshot.hud.is_empty() {
            let _ = lap_ms(ctx.lap);
            return;
        }
        // HUD instances are authored in output pixels, so they draw at output
        // resolution — never into the scene-sized HDR. The sprite pipeline is
        // format-keyed: LDR shares the HDR pipeline's format, the surface
        // needs its own.
        let (dst_view, hud_pipeline) = match ctx.surface_view {
            // Offscreen frames have no surface — keep the old HDR target.
            None => (ctx.hdr_view.clone(), pipeline.clone()),
            // With a post chain the output-sized LDR intermediate feeds the
            // chain, which composites the HUD onto the surface with the scene.
            Some(_) if self.post_chain.is_loaded() => {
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
        let _ = lap_ms(ctx.lap);
    }
}

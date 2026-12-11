//! Client light grid sampling pass (`lightgrid_gpu.rs`).
//!
//! One primary-camera compute pass, right after `UploadPrep` (which is where
//! the scene sync submits studio requests) and before the mesh draw that reads
//! the results. The pass itself owns no state: it drives
//! [`crate::lightgrid_gpu::LightGridGpu`], which no-ops when the grid is
//! disabled, empty, or has no live requests. Consumers ([`super::mesh`],
//! [`super::particles`]) submit into the same grid and bind its result buffer
//! in their own pipeline layouts.

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::Renderer;

pub(crate) struct LightGrid;

impl RenderFeature for LightGrid {
    const DECLS: &'static [PassDecl] = &[PassDecl::camera(
        ForwardPass::LightGridSample,
        0,
        &[ForwardPass::UploadPrep],
        "render/lightgrid_sample",
    )];

    fn enabled(_pass: ForwardPass, _r: &Renderer, _ctx: &FrameCtx<'_>) -> bool {
        // Always dispatched: the grid's own `encode` skips the compute work
        // (and clears a stale result buffer once) when inactive.
        true
    }

    fn encode(
        pass: ForwardPass,
        r: &mut Renderer,
        _ctx: &mut FrameCtx<'_>,
        enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        if pass == ForwardPass::LightGridSample {
            let ring = r.frame_ring();
            r.lightgrid.encode(&r.gpu.queue, enc, ring);
        }
    }
}

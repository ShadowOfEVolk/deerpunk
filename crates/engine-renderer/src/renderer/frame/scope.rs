//! Which forward-graph passes run for a given frame phase.
//!
//! Replaces the old `FrameGraphScope::{Primary,Stack,Full}` split. A camera now
//! declares its own `pass_mask` (which passes it runs); the graph runs exactly
//! those passes for it. Bloom (probe + chain), HUD + tonemap run once per
//! render target after all cameras (`Phase::Post`).

use crate::render_graph::ForwardPass;
use deerpunk_engine_common::components::cam_pass;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// A single camera's passes. Only passes whose bit is set in `pass_mask` run.
    Camera { pass_mask: u32 },
    /// Once per render target after all cameras: HUD + tonemap + UI.
    Post,
}

pub fn node_enabled(pass: ForwardPass, phase: Phase) -> bool {
    match phase {
        Phase::Camera { pass_mask } => match pass {
            ForwardPass::UploadPrep => true,
            ForwardPass::Sky => pass_mask & cam_pass::SKY != 0,
            // clear_hdr is the no-sky fallback; runs only when this camera clears color
            // and sky did not run. The executor re-checks sky availability.
            ForwardPass::ClearHdr => true,
            ForwardPass::Sprites3d => pass_mask & cam_pass::SPRITES_3D != 0,
            // The transparent sort only reorders the mesh pass's transparent
            // stream (the executor skips it when the run is empty).
            ForwardPass::TransparentSort => pass_mask & cam_pass::MESH != 0,
            // The GPU cull feeds only the mesh passes.
            ForwardPass::CullCompute => pass_mask & cam_pass::MESH != 0,
            // The sun shadow map is the primary camera's (the executor
            // checks `ctx.primary`); it renders before the depth prepass so
            // the frame stays one encoder while the map feeds the mesh pass.
            ForwardPass::SunShadow => pass_mask & cam_pass::MESH != 0,
            // Depth-only occluder prepass: writes the depth the mesh pass
            // loads and hiz_build downsamples.
            ForwardPass::GeometryPrepass => pass_mask & cam_pass::MESH != 0,
            ForwardPass::Mesh => pass_mask & cam_pass::MESH != 0,
            // The HiZ pyramid is built from the depth this camera's depth
            // prepass just wrote (primary only; the executor checks
            // `ctx.primary`).
            ForwardPass::HizBuild => pass_mask & cam_pass::MESH != 0,
            // The occlusion re-check rewrites the mesh pass's opaque commands
            // (primary only; the executor checks `ctx.primary`).
            ForwardPass::CullOcclusion => pass_mask & cam_pass::MESH != 0,
            // Ambient occlusion reads the depth this camera's prepass wrote
            // and feeds its mesh pass (primary only; the executor checks
            // `ctx.primary`).
            ForwardPass::AmbientOcclusion => pass_mask & cam_pass::MESH != 0,
            // Additive GPU billboards over the opaque scene: same world pass as
            // meshes (the old particles were mesh_transparent queue draws).
            ForwardPass::Particles => pass_mask & cam_pass::MESH != 0,
            ForwardPass::Debug => pass_mask & cam_pass::DEBUG != 0,
            ForwardPass::Bloom
            | ForwardPass::Hud
            | ForwardPass::TonemapUi
            | ForwardPass::LightMarkers
            | ForwardPass::PostFx => false,
        },
        Phase::Post => matches!(
            pass,
            ForwardPass::Bloom
                | ForwardPass::Hud
                | ForwardPass::TonemapUi
                | ForwardPass::LightMarkers
                | ForwardPass::PostFx
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_runs_only_masked_passes() {
        let world = Phase::Camera {
            pass_mask: cam_pass::DEFAULT_WORLD,
        };
        assert!(node_enabled(ForwardPass::Sky, world));
        assert!(node_enabled(ForwardPass::Mesh, world));
        assert!(node_enabled(ForwardPass::Debug, world));
        assert!(!node_enabled(ForwardPass::Hud, world));
        assert!(!node_enabled(ForwardPass::TonemapUi, world));
    }

    #[test]
    fn overlay_runs_mesh_only() {
        let overlay = Phase::Camera {
            pass_mask: cam_pass::DEFAULT_OVERLAY,
        };
        assert!(node_enabled(ForwardPass::Mesh, overlay));
        assert!(!node_enabled(ForwardPass::Sky, overlay));
        assert!(!node_enabled(ForwardPass::Debug, overlay));
        assert!(!node_enabled(ForwardPass::Hud, overlay));
    }

    #[test]
    fn post_runs_ui_pipeline() {
        assert!(node_enabled(ForwardPass::Bloom, Phase::Post));
        assert!(node_enabled(ForwardPass::TonemapUi, Phase::Post));
        assert!(node_enabled(ForwardPass::LightMarkers, Phase::Post));
        assert!(node_enabled(ForwardPass::Hud, Phase::Post));
        assert!(!node_enabled(ForwardPass::Mesh, Phase::Post));
        // Markers are a post-phase overlay: no camera phase runs them.
        let world = Phase::Camera {
            pass_mask: cam_pass::DEFAULT_WORLD,
        };
        assert!(!node_enabled(ForwardPass::LightMarkers, world));
    }
}

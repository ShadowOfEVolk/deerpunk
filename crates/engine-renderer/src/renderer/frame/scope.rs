//! Which forward-graph passes run for a given frame phase.
//!
//! A camera now declares its own `pass_mask` (which passes it runs); the
//! graph runs exactly those passes for it. Bloom, HUD + tonemap and the UI
//! composite run once per render target after all cameras (`Phase::Post`).
//!
//! There is no hand-maintained pass→mask table here anymore: the gating lives
//! in the per-feature [`crate::renderer::feature::PassDecl`]s (phase,
//! primary-only, mask bits) — the registry is the single source of truth, and
//! these tests pin the camera-mask semantics through it.

use crate::render_graph::ForwardPass;
use crate::renderer::feature::decls_of;
use crate::renderer::feature::FeatureId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// A single camera's passes. Only passes whose declared mask bits are set
    /// in the camera's `pass_mask` run.
    Camera,
    /// Once per render target after all cameras: tonemap + UI + post chain.
    Post,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::feature::RenderFeature;

    fn enabled(id: FeatureId, pass: ForwardPass, mask: u32) -> bool {
        let decl = decls_of(id)
            .iter()
            .find(|d| d.pass == pass)
            .unwrap_or_else(|| panic!("{} is not a pass of {id:?}", pass.name()));
        if decl.phase != Phase::Camera {
            // Post passes never run in a camera phase, whatever the mask.
            return false;
        }
        decl.mask == 0 || mask & decl.mask != 0
    }

    use deerpunk_engine_common::components::cam_pass;

    #[test]
    fn camera_runs_only_masked_passes() {
        let world = cam_pass::DEFAULT_WORLD;
        assert!(enabled(FeatureId::Sky, ForwardPass::Sky, world));
        assert!(enabled(FeatureId::Mesh, ForwardPass::Mesh, world));
        assert!(enabled(FeatureId::Debug, ForwardPass::Debug, world));
        assert!(!enabled(FeatureId::Hud, ForwardPass::Hud, world));
        assert!(!enabled(FeatureId::Post, ForwardPass::TonemapUi, world));
        assert!(enabled(FeatureId::Prep, ForwardPass::UploadPrep, world));
        assert!(enabled(FeatureId::Sprites, ForwardPass::Sprites3d, world));
    }

    #[test]
    fn mesh_gated_passes_share_the_mesh_bit() {
        let no_mesh = cam_pass::DEBUG;
        for (pass, id) in [
            (ForwardPass::TransparentSort, FeatureId::Transparent),
            (ForwardPass::CullCompute, FeatureId::Mesh),
            (ForwardPass::SunShadow, FeatureId::Mesh),
            (ForwardPass::GeometryPrepass, FeatureId::Mesh),
            (ForwardPass::DepthSnapshot, FeatureId::Mesh),
            (ForwardPass::HizBuild, FeatureId::Hiz),
            (ForwardPass::CullOcclusion, FeatureId::Mesh),
            (ForwardPass::AmbientOcclusion, FeatureId::Ao),
            (ForwardPass::Decals, FeatureId::Decals),
            (ForwardPass::Mesh, FeatureId::Mesh),
            (ForwardPass::Particles, FeatureId::Particles),
        ] {
            assert!(
                !enabled(id, pass, no_mesh),
                "{:?} ran without the mesh bit",
                pass
            );
            assert!(
                enabled(id, pass, cam_pass::MESH),
                "{:?} missing with MESH set",
                pass
            );
        }
    }

    #[test]
    fn post_passes_run_in_the_post_phase() {
        for (pass, id) in [
            (ForwardPass::Bloom, FeatureId::Bloom),
            (ForwardPass::TonemapUi, FeatureId::Post),
            (ForwardPass::LightMarkers, FeatureId::LightMarkers),
            (ForwardPass::Hud, FeatureId::Hud),
            (ForwardPass::PostFx, FeatureId::Post),
            (ForwardPass::Surfaces, FeatureId::Surfaces),
            (ForwardPass::ScreenSprites, FeatureId::Surfaces),
        ] {
            let decl = decls_of(id)
                .iter()
                .find(|d| d.pass == pass)
                .unwrap_or_else(|| panic!("{} is not a pass of {id:?}", pass.name()));
            assert_eq!(
                decl.phase,
                Phase::Post,
                "{} is not a post pass",
                pass.name()
            );
            assert_eq!(decl.mask, 0, "post passes are not camera-masked");
        }
    }
}

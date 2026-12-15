//! The render feature layer: every pass the frame runs is declared, gated and
//! encoded through [`RenderFeature`], and only the executor may invoke
//! encoding (see [`crate::frame::executor::PassToken`]).
//!
//! A feature is a struct owning its subsystem's state (`Bloom`,
//! `AmbientOcclusion`, `Hiz`, …; the field lives on [`Renderer`]). The trait
//! impl for that struct declares its passes; the executor walks
//! [`REGISTRY`] in the frame's static order and — after its own gates — calls
//! [`RenderFeature::encode`] with a pass-scoped encoder. Pass functions are
//! private `impl Renderer` methods inside each feature module, so no other
//! module can reach them: the trait + sealed token make graph bypass
//! impossible rather than merely discouraged.
//!
//! Resource providers ([`TextureSet`], [`ClusteredLights`], [`GpuCull`],
//! [`TerrainSplatFeature`], [`DepthTargets`]) declare no passes. They run
//! [`RenderFeature::prepare`] at their registry position (camera phase, every
//! camera) and publish their per-frame resources into the frame's slots
//! ([`FrameResources`], reached through `FrameCtx::res`). Consumers read the
//! slots instead of calling into the provider's module. Idempotent resource
//! *ensure* (pipelines, arenas, pools) stays reachable as provider methods
//! through `Renderer` — that is resource access, not pass dispatch.

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::frame::scope::Phase;
use crate::render_graph::ForwardPass;

pub(crate) use self::ids::FeatureId;

use crate::renderer::features::{
    ao, bloom, clustered_lights, ddgi, debug, decals, depth_targets, gpu_cull, hiz, hud,
    light_markers, lightgrid, mesh, particles, post, prep, sky, sprites, ssil, surface,
    terrain_splat, texture_set, transparent, volumetric,
};

pub mod ids {
    /// Registry identities. The executor dispatches on these; every variant
    /// must appear exactly once in [`super::REGISTRY`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub(crate) enum FeatureId {
        Prep,
        LightGrid,
        DepthTargets,
        TextureSet,
        TerrainSplat,
        GpuCull,
        ClusteredLights,
        Sky,
        Sprites,
        Transparent,
        Mesh,
        Hiz,
        Ao,
        Decals,
        Ssil,
        Volumetric,
        Ddgi,
        Particles,
        Debug,
        Bloom,
        Post,
        LightMarkers,
        Hud,
        Surfaces,
    }
}

/// Static declaration of one graph pass.
#[derive(Clone, Copy)]
pub struct PassDecl {
    pub pass: ForwardPass,
    /// Frame phase the pass belongs to; the executor skips it in the other.
    pub phase: Phase,
    /// Runs only for the frame's first camera.
    pub primary_only: bool,
    /// `cam_pass` bits the camera snapshot must declare (`0` = unconditional).
    pub mask: u32,
    /// Passes whose frame artifacts this pass reads; the startup validation
    /// asserts each is ordered earlier in [`REGISTRY`].
    pub needs: &'static [ForwardPass],
    /// Profiling zone label (`render/…`).
    pub zone: &'static str,
}

impl PassDecl {
    /// Camera-phase, unconditional pass.
    pub(crate) const fn camera(
        pass: ForwardPass,
        mask: u32,
        needs: &'static [ForwardPass],
        zone: &'static str,
    ) -> Self {
        Self {
            pass,
            phase: Phase::Camera,
            primary_only: false,
            mask,
            needs,
            zone,
        }
    }

    /// Camera-phase pass that runs only for the first camera.
    pub(crate) const fn camera_primary(
        pass: ForwardPass,
        mask: u32,
        needs: &'static [ForwardPass],
        zone: &'static str,
    ) -> Self {
        Self {
            pass,
            phase: Phase::Camera,
            primary_only: true,
            mask,
            needs,
            zone,
        }
    }

    /// Post-phase pass (once per render target, after all cameras).
    pub(crate) const fn post(
        pass: ForwardPass,
        needs: &'static [ForwardPass],
        zone: &'static str,
    ) -> Self {
        Self {
            pass,
            phase: Phase::Post,
            primary_only: false,
            mask: 0,
            needs,
            zone,
        }
    }
}

/// One render feature: pass declarations + per-pass gating + encoding.
///
/// All methods are associated (no `&mut self` receiver on `enabled`/`encode`):
/// the executor holds `&mut Renderer`, and the feature's state is a field of
/// it. Splitting the receiver from the renderer keeps the dispatch borrow-free
/// while the feature structs remain the single owners of their state.
pub trait RenderFeature {
    /// Static pass declarations, in frame order within the feature.
    const DECLS: &'static [PassDecl];

    /// Per-frame resource preparation for providers (no pass, no r_speeds
    /// node). Runs in the camera phase, every camera, at the feature's
    /// registry position. Defaults to nothing.
    fn prepare(_r: &mut crate::renderer::Renderer, _ctx: &mut FrameCtx<'_>) {}

    /// Runtime predicate for one declared pass, evaluated after the
    /// executor's static gates (phase, primary, camera mask). Reads only.
    fn enabled(pass: ForwardPass, r: &crate::renderer::Renderer, ctx: &FrameCtx<'_>) -> bool;

    /// Encode one declared pass. `token` is minted only by the executor —
    /// this is the compile-time seal against graph bypass.
    fn encode(
        pass: ForwardPass,
        r: &mut crate::renderer::Renderer,
        ctx: &mut FrameCtx<'_>,
        enc: &mut PassEncoder<'_>,
        token: PassToken,
    );
}

/// One registry slot: which feature runs which declared pass, in frame order.
/// Providers (`None` decl) occupy a position only for their `prepare` hook.
pub(crate) struct RegistryEntry {
    pub feature: FeatureId,
    pub decl: Option<PassDecl>,
}

const fn entry(feature: FeatureId, decl: Option<PassDecl>) -> RegistryEntry {
    RegistryEntry { feature, decl }
}

const fn pass_entry(feature: FeatureId, decl: PassDecl) -> RegistryEntry {
    RegistryEntry {
        feature,
        decl: Some(decl),
    }
}

// Per-feature pass declarations. The consts are re-used by `REGISTRY` (frame
// order) and grouped per feature where a feature owns several passes.
pub(crate) mod decls {
    use super::PassDecl;
    use crate::frame::scope::Phase;
    use crate::render_graph::ForwardPass as P;
    use deerpunk_engine_common::components::cam_pass;

    /// Depth views for the frame (provider).
    pub(crate) const DEPTH_TARGETS: &[PassDecl] = &[];
    /// Texture-set bind group refresh (provider).
    pub(crate) const TEXTURE_SET: &[PassDecl] = &[];
    /// Terrain splat family absorb (provider).
    pub(crate) const TERRAIN_SPLAT: &[PassDecl] = &[];
    /// Per-frame draw plan build (provider).
    pub(crate) const GPU_CULL: &[PassDecl] = &[];
    /// Clustered-light assignment + upload (provider).
    pub(crate) const CLUSTERED_LIGHTS: &[PassDecl] = &[];

    pub(crate) const PREP: &[PassDecl] = &[PassDecl::camera(
        P::UploadPrep,
        0,
        &[],
        "render/upload_prep",
    )];

    /// Client light grid compute sample (primary camera) — after the scene
    /// sync that submits studio requests, before the mesh draw that reads the
    /// results.
    pub(crate) const LIGHT_GRID: &[PassDecl] = &[PassDecl::camera(
        P::LightGridSample,
        0,
        &[P::UploadPrep],
        "render/lightgrid_sample",
    )];

    pub(crate) const SKY: &[PassDecl] =
        &[PassDecl::camera(P::Sky, cam_pass::SKY, &[], "render/sky")];

    pub(crate) const SPRITES: &[PassDecl] = &[PassDecl::camera(
        P::Sprites3d,
        cam_pass::SPRITES_3D,
        &[],
        "render/sprites_3d",
    )];

    pub(crate) const TRANSPARENT: &[PassDecl] = &[PassDecl::camera(
        P::TransparentSort,
        cam_pass::MESH,
        &[P::UploadPrep],
        "render/transparent_sort",
    )];

    pub(crate) const MESH_CULL: &[PassDecl] = &[PassDecl::camera(
        P::CullCompute,
        cam_pass::MESH,
        &[P::UploadPrep],
        "render/cull_compute",
    )];
    pub(crate) const MESH_SHADOW: &[PassDecl] = &[PassDecl::camera_primary(
        P::SunShadow,
        cam_pass::MESH,
        &[P::UploadPrep],
        "render/sun_shadow",
    )];
    pub(crate) const MESH_PREPASS: &[PassDecl] = &[PassDecl::camera(
        P::GeometryPrepass,
        cam_pass::MESH,
        &[P::UploadPrep, P::CullCompute],
        "render/geometry_prepass",
    )];
    /// Camera-depth snapshot for the mesh lighting bind group (group 2 /
    /// binding 14): copies the prepass depth into a separate texture while
    /// no pass writes it. Skipped when no shader samples the binding or the
    /// camera has no dynamic lights (the bind groups keep the dummy).
    pub(crate) const MESH_SNAPSHOT: &[PassDecl] = &[PassDecl::camera(
        P::DepthSnapshot,
        cam_pass::MESH,
        &[P::GeometryPrepass],
        "render/depth_snapshot",
    )];
    pub(crate) const MESH_OCCLUSION: &[PassDecl] = &[PassDecl::camera_primary(
        P::CullOcclusion,
        cam_pass::MESH,
        &[P::GeometryPrepass, P::HizBuild],
        "render/cull_occlusion",
    )];
    pub(crate) const MESH_DRAW: &[PassDecl] = &[PassDecl::camera(
        P::Mesh,
        cam_pass::MESH,
        &[
            P::UploadPrep,
            P::TransparentSort,
            P::CullCompute,
            P::SunShadow,
            P::GeometryPrepass,
            P::DepthSnapshot,
            P::HizBuild,
            P::CullOcclusion,
            P::AmbientOcclusion,
            P::Decals,
        ],
        "render/mesh",
    )];

    /// The mesh feature's five passes in its own frame order (the registry
    /// interleaves hiz_build + ambient_occlusion between them).
    pub(crate) const MESH_ALL: &[PassDecl] = &[
        MESH_CULL[0],
        MESH_SHADOW[0],
        MESH_PREPASS[0],
        MESH_SNAPSHOT[0],
        MESH_OCCLUSION[0],
        MESH_DRAW[0],
    ];

    pub(crate) const HIZ: &[PassDecl] = &[PassDecl::camera_primary(
        P::HizBuild,
        cam_pass::MESH,
        &[P::GeometryPrepass],
        "render/hiz_build",
    )];

    pub(crate) const AO: &[PassDecl] = &[PassDecl::camera_primary(
        P::AmbientOcclusion,
        cam_pass::MESH,
        &[P::GeometryPrepass],
        "render/ambient_occlusion",
    )];

    /// Projector-decal DBuffer composite (per camera, between AO and the
    /// mesh draw): reads the prepass depth (+ G-buffer normals when the
    /// frame wrote them), the mesh pass reads the result.
    pub(crate) const DECALS: &[PassDecl] = &[PassDecl::camera_primary(
        P::Decals,
        cam_pass::MESH,
        &[P::GeometryPrepass],
        "render/decals",
    )];

    /// SSILVB trace: consumes the lit HDR the mesh pass just wrote plus the
    /// prepass's depth and G-buffer normals.
    pub(crate) const SSIL_TRACE: &[PassDecl] = &[PassDecl::camera_primary(
        P::SsilTrace,
        cam_pass::MESH,
        &[P::GeometryPrepass, P::Mesh],
        "render/ssil_trace",
    )];
    /// Edge-aware 3x3 blur over the raw trace (the march point-samples, so
    /// the raw radiance speckles where emitters are small and far).
    pub(crate) const SSIL_DENOISE: &[PassDecl] = &[PassDecl::camera_primary(
        P::SsilDenoise,
        cam_pass::MESH,
        &[P::SsilTrace],
        "render/ssil_denoise",
    )];
    /// Additive composite of `radiance * albedo * intensity` into the HDR
    /// target, before the post phase's bloom and exposure metering read it.
    pub(crate) const SSIL_APPLY: &[PassDecl] = &[PassDecl::camera_primary(
        P::SsilApply,
        cam_pass::MESH,
        &[P::SsilDenoise],
        "render/ssil_apply",
    )];
    /// Runs for every world-view camera (the mesh mask guarantees the depth
    /// prepass; the feature's `enabled` additionally requires the sky bit, so
    /// mesh-only overlay views — viewmodel, UI previews — never run it).
    /// The primary frame and offscreen world captures (photo cameras) each
    /// trace + apply against their own depth before their next consumer.
    pub(crate) const VOLUME: &[PassDecl] = &[
        PassDecl::camera(
            P::VolumeTrace,
            cam_pass::MESH,
            &[P::Mesh],
            "render/volume_trace",
        ),
        PassDecl::camera(
            P::VolumeApply,
            cam_pass::MESH,
            &[P::VolumeTrace],
            "render/volume_apply",
        ),
    ];
    /// `r_ssil_debug`: the tonemap slot draws the trace's output raw (like
    /// this feature's own debug views; the tonemap skips when it runs).
    pub(crate) const SSIL_DEBUG: &[PassDecl] = &[PassDecl::post(
        P::SsilDebug,
        &[P::SsilDenoise],
        "render/ssil_debug",
    )];

    /// The SSILVB feature's passes in its own frame order: trace + denoise +
    /// composite in the camera phase (between the mesh and particle passes),
    /// the debug view in the post phase (with the other tonemap-slot debug
    /// views).
    pub(crate) const SSIL: &[PassDecl] =
        &[SSIL_TRACE[0], SSIL_DENOISE[0], SSIL_APPLY[0], SSIL_DEBUG[0]];

    /// DDGI trace: marches the probe grid's rays against the scene depth
    /// (needs the prepass depth + normals and the lit frame the cluster
    /// lights the mesh pass's assignment just uploaded).
    pub(crate) const DDGI_TRACE: &[PassDecl] = &[PassDecl::camera_primary(
        P::DdgiTrace,
        cam_pass::MESH,
        &[P::GeometryPrepass, P::HizBuild, P::Mesh],
        "render/ddgi_trace",
    )];
    /// DDGI blend: hysteresis lerp of the persistent atlas toward the trace
    /// output, through the DDGI energy clamp.
    pub(crate) const DDGI_BLEND: &[PassDecl] = &[PassDecl::camera_primary(
        P::DdgiBlend,
        cam_pass::MESH,
        &[P::DdgiTrace],
        "render/ddgi_blend",
    )];
    /// DDGI border: copies the blend output into the persistent atlas and
    /// fills the card borders from the neighbour cards.
    pub(crate) const DDGI_BORDER: &[PassDecl] = &[PassDecl::camera_primary(
        P::DdgiBorder,
        cam_pass::MESH,
        &[P::DdgiBlend],
        "render/ddgi_border",
    )];

    /// The DDGI feature's passes in its own frame order (trace → blend →
    /// border, all in the camera phase after the SSIL slot).
    pub(crate) const DDGI: &[PassDecl] = &[DDGI_TRACE[0], DDGI_BLEND[0], DDGI_BORDER[0]];

    pub(crate) const PARTICLES: &[PassDecl] = &[PassDecl::camera_primary(
        P::Particles,
        cam_pass::MESH,
        &[P::Mesh],
        "render/particles",
    )];

    pub(crate) const DEBUG: &[PassDecl] = &[PassDecl::camera(
        P::Debug,
        cam_pass::DEBUG,
        &[],
        "render/debug",
    )];

    pub(crate) const BLOOM: &[PassDecl] = &[PassDecl::post(P::Bloom, &[], "render/bloom")];

    /// Post phase of the tonemap feature: the debug views replace the tonemap
    /// slot (declared passes, ordered before it — the old nested calls).
    pub(crate) const POST: &[PassDecl] = &[
        PassDecl::post(P::GbufferDebug, &[], "render/gbuffer_debug"),
        PassDecl::post(P::ShadowDebug, &[], "render/shadow_debug"),
        PassDecl::post(P::TonemapUi, &[P::Bloom], "render/tonemap_ui"),
        PassDecl::post(P::PostFx, &[P::TonemapUi, P::Hud], "render/post_fx"),
    ];

    pub(crate) const LIGHT_MARKERS: &[PassDecl] = &[PassDecl::post(
        P::LightMarkers,
        &[P::TonemapUi],
        "render/light_markers",
    )];

    pub(crate) const HUD: &[PassDecl] = &[PassDecl::post(P::Hud, &[P::TonemapUi], "render/hud")];

    /// Surface RT rendering + the screen sprites above the UI composite.
    pub(crate) const SURFACES: &[PassDecl] = &[
        PassDecl::post(P::Surfaces, &[P::PostFx], "render/surfaces"),
        PassDecl::post(
            P::ScreenSprites,
            &[P::PostFx, P::Surfaces],
            "render/screen_sprites",
        ),
    ];
}

/// The frame's feature registry, in the static execution order. Camera passes
/// run per camera, post passes once per render target; a provider entry runs
/// its `prepare` at its position (camera phase only) and declares no passes.
///
/// This is the single source of truth for pass order: `render_graph::
/// FORWARD_PASSES` is derived from it, as are the scope gating and the
/// `r_speeds` tree.
pub(crate) const REGISTRY: &[RegistryEntry] = &[
    pass_entry(FeatureId::Prep, decls::PREP[0]),
    pass_entry(FeatureId::LightGrid, decls::LIGHT_GRID[0]),
    entry(FeatureId::DepthTargets, None),
    entry(FeatureId::TextureSet, None),
    entry(FeatureId::TerrainSplat, None),
    entry(FeatureId::GpuCull, None),
    pass_entry(FeatureId::Sky, decls::SKY[0]),
    pass_entry(FeatureId::Sprites, decls::SPRITES[0]),
    pass_entry(FeatureId::Transparent, decls::TRANSPARENT[0]),
    pass_entry(FeatureId::Mesh, decls::MESH_CULL[0]),
    pass_entry(FeatureId::Mesh, decls::MESH_SHADOW[0]),
    pass_entry(FeatureId::Mesh, decls::MESH_PREPASS[0]),
    pass_entry(FeatureId::Mesh, decls::MESH_SNAPSHOT[0]),
    entry(FeatureId::ClusteredLights, None),
    pass_entry(FeatureId::Hiz, decls::HIZ[0]),
    pass_entry(FeatureId::Mesh, decls::MESH_OCCLUSION[0]),
    pass_entry(FeatureId::Ao, decls::AO[0]),
    pass_entry(FeatureId::Decals, decls::DECALS[0]),
    pass_entry(FeatureId::Mesh, decls::MESH_DRAW[0]),
    pass_entry(FeatureId::Ssil, decls::SSIL_TRACE[0]),
    pass_entry(FeatureId::Ssil, decls::SSIL_DENOISE[0]),
    pass_entry(FeatureId::Ssil, decls::SSIL_APPLY[0]),
    pass_entry(FeatureId::Volumetric, decls::VOLUME[0]),
    pass_entry(FeatureId::Volumetric, decls::VOLUME[1]),
    pass_entry(FeatureId::Ddgi, decls::DDGI_TRACE[0]),
    pass_entry(FeatureId::Ddgi, decls::DDGI_BLEND[0]),
    pass_entry(FeatureId::Ddgi, decls::DDGI_BORDER[0]),
    pass_entry(FeatureId::Particles, decls::PARTICLES[0]),
    pass_entry(FeatureId::Debug, decls::DEBUG[0]),
    pass_entry(FeatureId::Bloom, decls::BLOOM[0]),
    pass_entry(FeatureId::Post, decls::POST[0]),
    pass_entry(FeatureId::Post, decls::POST[1]),
    pass_entry(FeatureId::Ssil, decls::SSIL_DEBUG[0]),
    pass_entry(FeatureId::Post, decls::POST[2]),
    pass_entry(FeatureId::LightMarkers, decls::LIGHT_MARKERS[0]),
    pass_entry(FeatureId::Hud, decls::HUD[0]),
    pass_entry(FeatureId::Post, decls::POST[3]),
    pass_entry(FeatureId::Surfaces, decls::SURFACES[0]),
    pass_entry(FeatureId::Surfaces, decls::SURFACES[1]),
];

/// The pass declarations a feature id carries, in its own frame order. The
/// executor resolves registry entries through this (one match, single place);
/// `FORWARD_PASSES` is flattened from it in const context.
pub(crate) const fn decls_of(id: FeatureId) -> &'static [PassDecl] {
    match id {
        // Each feature's own `DECLS` — the registry order is validated
        // against these (drift test), so the consts stay load-bearing.
        FeatureId::Prep => <prep::Prep as RenderFeature>::DECLS,
        FeatureId::LightGrid => <lightgrid::LightGrid as RenderFeature>::DECLS,
        FeatureId::DepthTargets => <depth_targets::DepthTargets as RenderFeature>::DECLS,
        FeatureId::TextureSet => <texture_set::TextureSet as RenderFeature>::DECLS,
        FeatureId::TerrainSplat => <terrain_splat::TerrainSplatFeature as RenderFeature>::DECLS,
        FeatureId::GpuCull => <gpu_cull::GpuCull as RenderFeature>::DECLS,
        FeatureId::ClusteredLights => <clustered_lights::ClusteredLights as RenderFeature>::DECLS,
        FeatureId::Sky => <sky::Sky as RenderFeature>::DECLS,
        FeatureId::Sprites => <sprites::Sprites as RenderFeature>::DECLS,
        FeatureId::Transparent => <transparent::TransparentSort as RenderFeature>::DECLS,
        FeatureId::Mesh => <mesh::MeshFeature as RenderFeature>::DECLS,
        FeatureId::Hiz => <hiz::Hiz as RenderFeature>::DECLS,
        FeatureId::Ao => <ao::AmbientOcclusion as RenderFeature>::DECLS,
        FeatureId::Decals => <decals::DecalsFeature as RenderFeature>::DECLS,
        FeatureId::Ssil => <ssil::Ssilvb as RenderFeature>::DECLS,
        FeatureId::Volumetric => <volumetric::VolumetricLighting as RenderFeature>::DECLS,
        FeatureId::Ddgi => <ddgi::Ddgi as RenderFeature>::DECLS,
        FeatureId::Particles => <particles::Particles as RenderFeature>::DECLS,
        FeatureId::Debug => <debug::DebugLines as RenderFeature>::DECLS,
        FeatureId::Bloom => <bloom::Bloom as RenderFeature>::DECLS,
        FeatureId::Post => <post::Post as RenderFeature>::DECLS,
        FeatureId::LightMarkers => <light_markers::LightMarkers as RenderFeature>::DECLS,
        FeatureId::Hud => <hud::Hud as RenderFeature>::DECLS,
        FeatureId::Surfaces => <surface::Surfaces as RenderFeature>::DECLS,
    }
}

/// Registry order failure: which declared need is not satisfied.
pub(crate) fn validate_registry() -> Result<(), String> {
    let mut seen: Vec<ForwardPass> = Vec::new();
    for (i, e) in REGISTRY.iter().enumerate() {
        let Some(decl) = e.decl else { continue };
        for need in decl.needs {
            if !seen.contains(need) {
                return Err(format!(
                    "registry[{i}] {} ({}): need {} is not ordered earlier",
                    decl.pass.name(),
                    decl.zone,
                    need.name(),
                ));
            }
        }
        seen.push(decl.pass);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render_graph::{ForwardPass, FORWARD_PASSES};
    use std::collections::BTreeMap;

    /// The static frame order must satisfy every declared `needs` edge —
    /// the startup debug assert runs the same check.
    #[test]
    fn registry_order_satisfies_needs() {
        validate_registry().expect("registry order violates a declared need");
    }

    /// Every pass appears exactly once and the flattened registry equals the
    /// published FORWARD_PASSES order (guards accidental reordering).
    #[test]
    fn registry_covers_every_pass_once_in_published_order() {
        let expected = [
            ForwardPass::UploadPrep,
            ForwardPass::LightGridSample,
            ForwardPass::Sky,
            ForwardPass::Sprites3d,
            ForwardPass::TransparentSort,
            ForwardPass::CullCompute,
            ForwardPass::SunShadow,
            ForwardPass::GeometryPrepass,
            ForwardPass::DepthSnapshot,
            ForwardPass::HizBuild,
            ForwardPass::CullOcclusion,
            ForwardPass::AmbientOcclusion,
            ForwardPass::Decals,
            ForwardPass::Mesh,
            ForwardPass::SsilTrace,
            ForwardPass::SsilDenoise,
            ForwardPass::SsilApply,
            ForwardPass::VolumeTrace,
            ForwardPass::VolumeApply,
            ForwardPass::DdgiTrace,
            ForwardPass::DdgiBlend,
            ForwardPass::DdgiBorder,
            ForwardPass::Particles,
            ForwardPass::Debug,
            ForwardPass::Bloom,
            ForwardPass::GbufferDebug,
            ForwardPass::ShadowDebug,
            ForwardPass::SsilDebug,
            ForwardPass::TonemapUi,
            ForwardPass::LightMarkers,
            ForwardPass::Hud,
            ForwardPass::PostFx,
            ForwardPass::Surfaces,
            ForwardPass::ScreenSprites,
        ];
        assert_eq!(FORWARD_PASSES, expected, "FORWARD_PASSES drifted");
        let mut seen: Vec<ForwardPass> = Vec::new();
        for e in REGISTRY {
            let Some(decl) = e.decl else { continue };
            assert!(
                !seen.contains(&decl.pass),
                "duplicate pass {}",
                decl.pass.name()
            );
            seen.push(decl.pass);
        }
        assert_eq!(
            seen, expected,
            "registry does not cover the frame exactly once"
        );
    }

    /// The registry never drifts from the per-feature declarations: each
    /// feature's grouped `DECLS` must appear in `REGISTRY` in the same order.
    #[test]
    fn registry_matches_feature_decl_groups() {
        // Feature id → the decls the registry carries for it, in order.
        let mut per_feature: BTreeMap<FeatureId, Vec<ForwardPass>> = BTreeMap::new();
        for e in REGISTRY {
            if let Some(decl) = e.decl {
                per_feature.entry(e.feature).or_default().push(decl.pass);
            }
        }
        for (id, passes) in per_feature {
            let declared: Vec<ForwardPass> = decls_of(id).iter().map(|d| d.pass).collect();
            assert_eq!(passes, declared, "feature {id:?} registry order drifted");
        }
    }
}

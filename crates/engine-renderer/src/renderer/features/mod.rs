//! GPU features: one module per render subsystem. A feature owns its
//! subsystem's state (as a field on [`Renderer`]) and declares its passes
//! through [`RenderFeature`]; the frame executor dispatches them — pass
//! functions are private to their module, so the graph cannot be bypassed.
//!
//! Providers ([`texture_set`], [`clustered_lights`], [`gpu_cull`],
//! [`terrain_splat`], [`depth_targets`]) declare no passes: they prepare
//! per-frame resources at their registry position and publish them into the
//! frame's slots ([`FrameResources`]).
//!
//! The registry ([`crate::renderer::feature::REGISTRY`]) is the single source
//! of truth for pass order, gating masks and the `r_speeds` tree.

pub mod ao;
pub mod bloom;
pub mod clustered_lights;
pub mod ddgi;
pub mod debug;
pub mod decals;
pub mod depth_targets;
pub mod gbuffer;
pub mod gpu_cull;
pub mod hiz;
pub mod hud;
pub mod light_markers;
pub mod lightgrid;
pub mod mesh;
pub mod particle_arena;
pub mod particles;
pub mod post;
pub mod prep;
pub mod shadow;
pub mod sky;
pub mod sprites;
pub mod ssil;
pub mod surface;
pub mod terrain_splat;
pub mod texture_set;
pub mod transparent;
pub mod volumetric;

/// The feature types the executor dispatches on (one `use` in the executor).
pub(crate) mod prelude {
    pub(crate) use super::ao::AmbientOcclusion;
    pub(crate) use super::bloom::Bloom;
    pub(crate) use super::clustered_lights::ClusteredLights;
    pub(crate) use super::ddgi::Ddgi;
    pub(crate) use super::debug::DebugLines;
    pub(crate) use super::decals::DecalsFeature;
    pub(crate) use super::depth_targets::DepthTargets;
    pub(crate) use super::gpu_cull::GpuCull;
    pub(crate) use super::hiz::Hiz;
    pub(crate) use super::hud::Hud;
    pub(crate) use super::light_markers::LightMarkers;
    pub(crate) use super::lightgrid::LightGrid;
    pub(crate) use super::mesh::MeshFeature;
    pub(crate) use super::particles::Particles;
    pub(crate) use super::post::Post;
    pub(crate) use super::prep::Prep;
    pub(crate) use super::sky::Sky;
    pub(crate) use super::sprites::Sprites;
    pub(crate) use super::ssil::Ssilvb;
    pub(crate) use super::surface::Surfaces;
    pub(crate) use super::terrain_splat::TerrainSplatFeature;
    pub(crate) use super::texture_set::TextureSet;
    pub(crate) use super::transparent::TransparentSort;
    pub(crate) use super::volumetric::VolumetricLighting;
}

//! Typed forward render graph: the frame's ordered pass list.
//!
//! The graph is a static list of [`ForwardPass`] values executed in declaration
//! order on one frame encoder (see `crate::frame::executor::run_frame_graph`).
//! There is no resource plumbing: depth is owned by the per-camera depth pool
//! (`Renderer::ensure_depth(target_id, w, h)`), and HDR / surface views are read
//! from `FrameCtx` by the passes that need them.

/// One pass in the forward frame. Dispatch is a typed match in
/// `crate::frame::executor`, not a boxed closure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardPass {
    UploadPrep,
    Sky,
    ClearHdr,
    Sprites3d,
    /// Transparent stream ordering: the active `r_transparent_sort` strategy
    /// assigns every transparent persistent geo its command position for this
    /// camera (CPU sort + upload, or the GPU key/bitonic/scatter passes).
    /// Skipped when the plan has no transparent run.
    TransparentSort,
    /// Compute cull: fills this camera's indirect command arena from the
    /// persistent scene (opaque stream, then transparent). Frustum-only; the
    /// primary camera's opaque run is a provisional dispatch whose commands
    /// feed the depth prepass.
    CullCompute,
    /// Sun shadow map (primary camera only, `r_shadows 1`): one caster cull
    /// dispatch + depth-only render pass per cascade into the shadow depth
    /// array, then the receiver uniform. Skipped when shadows are off, the
    /// sun is off or the scene has no casters.
    SunShadow,
    /// Depth-only render of the opaque stream into the camera's depth (the
    /// camera's load semantics move here from the mesh pass). Occluder depth
    /// first, so occlusion is decided before the mesh pass opens.
    DepthPrepass,
    /// HiZ depth pyramid build for the primary camera: fragment downsample
    /// passes over the depth the prepass just wrote (`max` per texel; the
    /// same frame's `cull_occlusion` reads it).
    HizBuild,
    /// Occlusion re-check of the primary camera's opaque run against this
    /// frame's pyramid (`hiz_mips != 0`): rewrites the arena's opaque
    /// commands before the mesh pass opens. Primary only; skipped without a
    /// pyramid or an opaque run.
    CullOcclusion,
    Mesh,
    Particles,
    Debug,
    Hud,
    /// render target in the post phase, before tonemap composites mip 0.
    Bloom,
    TonemapUi,
    /// Light source markers (`r_show_light_sources 1`): one screen-facing
    /// billboard per scene point light onto the tonemapped output, with no
    /// depth test so sources behind walls stay visible. Once per render
    /// target in the post phase, before the HUD; skipped with the cvar off.
    LightMarkers,
    /// LDR post chain (`gamedir/shaders/post_fx/chain.toml`), after tonemap,
    /// before the UI composite so menus stay crisp.
    PostFx,
}

impl ForwardPass {
    pub fn name(self) -> &'static str {
        match self {
            ForwardPass::UploadPrep => "upload_prep",
            ForwardPass::Sky => "sky",
            ForwardPass::ClearHdr => "clear_hdr",
            ForwardPass::Sprites3d => "sprites_3d",
            ForwardPass::TransparentSort => "transparent_sort",
            ForwardPass::CullCompute => "cull_compute",
            ForwardPass::SunShadow => "sun_shadow",
            ForwardPass::DepthPrepass => "depth_prepass",
            ForwardPass::HizBuild => "hiz_build",
            ForwardPass::CullOcclusion => "cull_occlusion",
            ForwardPass::Mesh => "mesh",
            ForwardPass::Particles => "particles",
            ForwardPass::Debug => "debug",
            ForwardPass::Hud => "hud",
            ForwardPass::TonemapUi => "tonemap_ui",
            ForwardPass::LightMarkers => "light_markers",
            ForwardPass::PostFx => "post_fx",
        }
    }
}

/// The forward frame (HDR → … → surface), in execution order. Static: every
/// pass reads frame state through `FrameCtx`, so there is nothing to build or
/// mutate per frame.
    ForwardPass::UploadPrep,
    ForwardPass::Sky,
    ForwardPass::ClearHdr,
    ForwardPass::Sprites3d,
    ForwardPass::TransparentSort,
    ForwardPass::CullCompute,
    ForwardPass::SunShadow,
    ForwardPass::DepthPrepass,
    ForwardPass::HizBuild,
    ForwardPass::CullOcclusion,
    ForwardPass::Mesh,
    ForwardPass::Particles,
    ForwardPass::Debug,
    ForwardPass::Hud,
    ForwardPass::TonemapUi,
    ForwardPass::LightMarkers,
    ForwardPass::PostFx,
];

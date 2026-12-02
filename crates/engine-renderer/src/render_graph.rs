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
    /// persistent scene (opaque stream, then transparent).
    CullCompute,
    Mesh,
    /// HiZ depth pyramid build for the primary camera: fragment downsample
    /// passes over the depth the mesh pass just wrote (primary only; the cull
    /// of the next frame reads it).
    HizBuild,
    Particles,
    Debug,
    Hud,
    TonemapUi,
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
            ForwardPass::Mesh => "mesh",
            ForwardPass::HizBuild => "hiz_build",
            ForwardPass::Particles => "particles",
            ForwardPass::Debug => "debug",
            ForwardPass::Hud => "hud",
            ForwardPass::TonemapUi => "tonemap_ui",
            ForwardPass::PostFx => "post_fx",
        }
    }
}

/// The forward frame (HDR → … → surface), in execution order. Static: every
/// pass reads frame state through `FrameCtx`, so there is nothing to build or
/// mutate per frame.
pub const FORWARD_PASSES: [ForwardPass; 13] = [
    ForwardPass::UploadPrep,
    ForwardPass::Sky,
    ForwardPass::ClearHdr,
    ForwardPass::Sprites3d,
    ForwardPass::TransparentSort,
    ForwardPass::CullCompute,
    ForwardPass::Mesh,
    ForwardPass::HizBuild,
    ForwardPass::Particles,
    ForwardPass::Debug,
    ForwardPass::Hud,
    ForwardPass::TonemapUi,
    ForwardPass::PostFx,
];

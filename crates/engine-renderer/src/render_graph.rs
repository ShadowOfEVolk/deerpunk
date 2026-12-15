//! Typed forward render graph: the frame's ordered pass list.
//!
//! The list is not maintained here by hand: [`FORWARD_PASSES`] is flattened
//! from the feature registry ([`crate::renderer::feature::REGISTRY`]), which
//! is the single source of truth for pass order. The registry order satisfies
//! every declared `needs` edge (asserted at startup and by a unit test), and
//! the executor walks the registry directly. Passes execute in declaration
//! order on one frame encoder (wgpu implicit sync is sufficient at this pass
//! count); there is no resource plumbing: depth is owned by the per-camera
//! depth pool ([`crate::renderer::feature`] providers publish views through
//! `FrameCtx` slots), and HDR / surface views are read from `FrameCtx`.

/// One pass in the forward frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardPass {
    UploadPrep,
    /// Client light grid compute sample: one trilinear lookup per submitted
    /// request (studio slots + reserved emitter slots) into the shared result
    /// buffer the mesh and particle draws bind. Primary camera, right after
    /// `UploadPrep`, before every consumer draw; no work when the grid is
    /// disabled, empty, or has no live requests.
    LightGridSample,
    Sky,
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
    /// Occluder prepass: a render of the opaque stream into the camera's
    /// depth (the camera's load semantics move here from the mesh pass), so
    /// occlusion is decided before the mesh pass opens. For the primary
    /// camera under `r_gbuffer 1` it is a geometry pass — the two G-buffer
    /// colour targets (world normals + albedo) are rendered beside the depth
    /// by the `DEERPUNK_GBUFFER` shader variants; every other camera, and
    /// `r_gbuffer 0`, keeps the pass depth-only.
    GeometryPrepass,
    /// Camera-depth snapshot: one whole-texture copy of the prepass depth
    /// into a separate `Depth32Float` texture, before the mesh pass opens
    /// (the lit mesh shaders sample the snapshot while the mesh pass writes
    /// the depth itself). Skipped when no loaded mesh shader declares
    /// group 2 / binding 14 or the camera has no dynamic lights; the lights
    /// bind groups fall back to a 1×1 far-plane dummy then.
    DepthSnapshot,
    /// HiZ depth pyramid build for the primary camera: fragment downsample
    /// passes over the depth the prepass just wrote (`max` per texel; the
    /// same frame's `cull_occlusion` reads it).
    HizBuild,
    /// Occlusion re-check of the primary camera's opaque run against this
    /// frame's pyramid (`hiz_mips != 0`): rewrites the arena's opaque
    /// commands before the mesh pass opens. Primary only; skipped without a
    /// pyramid or an opaque run.
    CullOcclusion,
    /// Screen-space ambient occlusion (`r_ao 1`, primary camera only): three
    /// compute dispatches over the depth the prepass wrote (linear-depth
    /// chain, visibility bitmasks, denoise) into the texture the mesh pass's
    /// lit shaders read through the lights bind group.
    AmbientOcclusion,
    /// Projector decals: one instanced box per snapshot decal composited
    /// into the camera's premultiplied DBuffer (the lit mesh shaders sample
    /// it before lighting). Camera phase, between the AO pass and the mesh
    /// draw.
    Decals,
    Mesh,
    /// Screen-space indirect lighting with visibility bitmask (`r_ssil 1`,
    /// primary camera only): one compute dispatch over the lit HDR frame +
    /// depth + G-buffer normals building the raw indirect radiance (the
    /// 32-sector bitmask sweep of Therrien et al. 2023, ported from
    /// solis_3d).
    SsilTrace,
    /// SSILVB denoise (primary camera only): the edge-aware 3x3 depth-gated
    /// blur over the raw traced radiance; publishes the denoised views into
    /// `res.ssil`.
    SsilDenoise,
    /// SSILVB composite (primary camera only): a fullscreen additive pass
    /// into the HDR target adding `radiance * albedo * intensity` right
    /// after the trace, so bloom and the exposure probe meter the indirect
    /// light. Skipped without a trace this frame.
    SsilApply,
    /// Integrate local light scattering to a half-resolution texture.
    VolumeTrace,
    /// Depth-aware upsample into the primary HDR camera.
    VolumeApply,
    /// Dynamic diffuse GI (DDGI, `r_ddgi 1`, primary camera only): the
    /// probe-grid trace — each card texel marches its random rays against
    /// the scene depth, summing the clustered lights and the previous
    /// atlas at hits (infinite bounces), the scene ambient on misses.
    DdgiTrace,
    /// DDGI blend: hysteresis lerp of the persistent atlas toward the trace
    /// output through the DDGI energy clamp, into the blend scratch.
    DdgiBlend,
    /// DDGI border: copies the scratch into the persistent atlas and fills
    /// the card borders from the neighbour cards, completing the atlas the
    /// mesh pass samples.
    DdgiBorder,
    Particles,
    Debug,
    /// `r_gbuffer_debug` — the chosen G-buffer target drawn into the
    /// tonemap's destination instead of the tonemapped scene. Post phase,
    /// before the tonemap (which skips when the view took its slot).
    GbufferDebug,
    /// `r_shadow_debug` — one sun cascade's depth layer drawn the same way.
    ShadowDebug,
    /// `r_ssil_debug` — the SSILVB trace's output drawn the same way (1 =
    /// indirect radiance, 2 = sector visibility, 3 = ray distance).
    SsilDebug,
    /// Progressive bloom chain + auto-exposure luminance probe: HDR →
    /// prefilter → mip chain → additive tent upsample, plus the HDR → 256² →
    /// 64² log-luminance probe while `r_exposure` is automatic. Once per
    /// render target in the post phase, before tonemap composites mip 0.
    Bloom,
    TonemapUi,
    /// Light source markers (`r_show_light_sources 1`): one screen-facing
    /// billboard per scene point light onto the tonemapped output, with no
    /// depth test so sources behind walls stay visible. Once per render
    /// target in the post phase, before the HUD; skipped with the cvar off.
    LightMarkers,
    /// Game HUD sprites at output resolution: into the output-sized LDR
    /// intermediate when an active post-fx chain composites it onto the
    /// surface, else straight onto the surface (after the tonemap cleared it).
    Hud,
    /// Single-pass LDR post-fx compositor (gamelib-registered effects) + the
    /// one-shot capture copy + the UI composite, after tonemap.
    PostFx,
    /// Pending RmlUi surface frames rendered into their offscreen RTs
    /// (`surface_<id>`), after the UI composite.
    Surfaces,
    /// Screen sprites drawn topmost onto the surface, above the UI composite.
    ScreenSprites,
}

impl ForwardPass {
    pub fn name(self) -> &'static str {
        match self {
            ForwardPass::UploadPrep => "upload_prep",
            ForwardPass::LightGridSample => "lightgrid_sample",
            ForwardPass::Sky => "sky",
            ForwardPass::Sprites3d => "sprites_3d",
            ForwardPass::TransparentSort => "transparent_sort",
            ForwardPass::CullCompute => "cull_compute",
            ForwardPass::SunShadow => "sun_shadow",
            ForwardPass::GeometryPrepass => "geometry_prepass",
            ForwardPass::DepthSnapshot => "depth_snapshot",
            ForwardPass::HizBuild => "hiz_build",
            ForwardPass::CullOcclusion => "cull_occlusion",
            ForwardPass::AmbientOcclusion => "ambient_occlusion",
            ForwardPass::Decals => "decals",
            ForwardPass::Mesh => "mesh",
            ForwardPass::SsilTrace => "ssil_trace",
            ForwardPass::SsilDenoise => "ssil_denoise",
            ForwardPass::SsilApply => "ssil_apply",
            ForwardPass::VolumeTrace => "volume_trace",
            ForwardPass::VolumeApply => "volume_apply",
            ForwardPass::DdgiTrace => "ddgi_trace",
            ForwardPass::DdgiBlend => "ddgi_blend",
            ForwardPass::DdgiBorder => "ddgi_border",
            ForwardPass::Particles => "particles",
            ForwardPass::Debug => "debug",
            ForwardPass::GbufferDebug => "gbuffer_debug",
            ForwardPass::ShadowDebug => "shadow_debug",
            ForwardPass::SsilDebug => "ssil_debug",
            ForwardPass::Bloom => "bloom",
            ForwardPass::TonemapUi => "tonemap_ui",
            ForwardPass::LightMarkers => "light_markers",
            ForwardPass::Hud => "hud",
            ForwardPass::PostFx => "post_fx",
            ForwardPass::Surfaces => "surfaces",
            ForwardPass::ScreenSprites => "screen_sprites",
        }
    }
}

use crate::renderer::feature::REGISTRY;

/// The forward frame (HDR → … → surface), in execution order — flattened
/// from the feature registry, never maintained by hand here.
pub const FORWARD_PASSES: [ForwardPass; PASS_COUNT] = forward_passes();

const PASS_COUNT: usize = 34;

const fn forward_passes() -> [ForwardPass; PASS_COUNT] {
    let mut out = [ForwardPass::UploadPrep; PASS_COUNT];
    let mut i = 0;
    let mut e = 0;
    while e < REGISTRY.len() {
        if let Some(decl) = REGISTRY[e].decl {
            out[i] = decl.pass;
            i += 1;
        }
        e += 1;
    }
    out
}

//! Per-frame encode context (snapshot + profiling + draw counters) and the
//! named cross-pass resource slots.

use wgpu::TextureFormat;

use crate::render_profile::{FrameDrawAccum, RenderFrameProfile};
use crate::shader_registry::ShaderRegistry;
use crate::snapshot::RenderSnapshot;

/// Borrowed inputs for one `encode_frame` invocation.
pub struct FrameCtx<'a> {
    pub snapshot: &'a RenderSnapshot,
    pub hdr_view: &'a wgpu::TextureView,
    /// HDR intermediate (`Rgba16Float`) — mesh / sky / sprites.
    pub hdr_format: TextureFormat,
    /// Swapchain / tonemap + UI target.
    pub surface_format: TextureFormat,
    pub surface_view: Option<&'a wgpu::TextureView>,
    pub shaders: &'a ShaderRegistry,
    pub prof: &'a mut RenderFrameProfile,
    pub draw_acc: &'a mut FrameDrawAccum,
    pub lap: &'a mut std::time::Instant,
    /// True only for the first camera of the compose frame. World-decoration
    /// passes (particles) render once per frame; per-camera `write_buffer`s
    /// land before the single frame submit, so per-camera view uniforms in
    /// one buffer would alias (last write wins) across stacked cameras.
    pub primary: bool,
    /// Ordinal of this camera in the frame's camera list (`0` = primary).
    /// Selects the camera's GPU-cull arena slot.
    pub camera: usize,
    /// Sprite pipeline the frame was built with (sprites pass).
    pub sprite_pipeline: wgpu::RenderPipeline,
    /// HUD vertex transform, output-pixel space (hud pass).
    pub hud_vp: [[f32; 4]; 4],
    /// The depth prepass ran for this camera: the depth holds the opaque
    /// stream (the mesh pass loads it) and the AO pass may run. Fresh per
    /// camera — written by the geometry prepass, read by AO and the mesh pass.
    pub depth_prepass_ran: bool,
    /// The geometry prepass also wrote the G-buffer colour targets (primary
    /// camera, `r_gbuffer 1`): the AO pass reads the normal target. Fresh per
    /// camera.
    pub gbuffer_prepass_ran: bool,
    /// Named cross-pass slots (fresh every frame — no side channels cleared
    /// at frame start, no mutable booleans on the renderer).
    pub res: &'a mut FrameResources,
}

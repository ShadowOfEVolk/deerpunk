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

impl FrameCtx<'_> {
    /// Resolve the attachment load op for an HDR color pass. A material
    /// camera's first writer initializes the shared scratch; later passes
    /// accumulate into it. Ordinary cameras keep their existing load ops.
    pub(crate) fn hdr_color_load(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        load: wgpu::LoadOp<wgpu::Color>,
    ) -> wgpu::LoadOp<wgpu::Color> {
        let Some(color) = &mut self.res.material_camera_color else {
            return load;
        };
        if std::mem::replace(&mut color.written, true) {
            return wgpu::LoadOp::Load;
        }
        match (self.snapshot.color_load, load) {
            (_, wgpu::LoadOp::Clear(value)) => wgpu::LoadOp::Clear(value),
            (deerpunk_engine_common::components::ColorLoad::Load, _) => {
                // The sampled output is not bound as an attachment. Restore
                // its old content before opening the first color pass.
                let scratch = self.hdr_view.texture();
                encoder.copy_texture_to_texture(
                    color.output.as_image_copy(),
                    scratch.as_image_copy(),
                    scratch.size(),
                );
                wgpu::LoadOp::Load
            }
            (deerpunk_engine_common::components::ColorLoad::Clear, _) => {
                let [r, g, b, a] = self.snapshot.clear.map(f64::from);
                wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a })
            }
        }
    }
}

/// Persistent sampled output of a material camera, and whether this encode
/// wrote any HDR color. No color pass means the old output stays intact.
pub(crate) struct MaterialCameraColor {
    output: wgpu::Texture,
    written: bool,
}

impl MaterialCameraColor {
    pub(crate) fn new(output: wgpu::Texture) -> Self {
        Self {
            output,
            written: false,
        }
    }

    pub(crate) fn copy_to_output(&self, encoder: &mut wgpu::CommandEncoder, scratch: &wgpu::Texture) {
        if self.written {
            encoder.copy_texture_to_texture(
                scratch.as_image_copy(),
                self.output.as_image_copy(),
                scratch.size(),
            );
        }
    }
}

/// Cross-pass artifacts of one frame, published by the pass that produces
/// them and consumed by the passes that read them. Created fresh by the
/// encoder per frame, so nothing leaks between frames.
///
/// Two scopes live here: per-camera slots are overwritten by the next
/// camera's producer (its consumers run before that), frame-scoped slots
/// (debug views, bloom input) bridge the camera phase into the post phase.
#[derive(Default)]
pub struct FrameResources {
    pub(crate) material_camera_color: Option<MaterialCameraColor>,
    /// This camera's depth ring slot (provider-published, per camera).
    pub depth: Option<DepthViews>,
    /// The primary camera's G-buffer colour targets of this frame's geometry
    /// prepass (published by the prepass; AO reads the normal, the debug view
    /// samples either).
    pub gbuffer: Option<GbufferViews>,
    /// The sun shadow pass's per-cascade layer views of this frame (for the
    /// `r_shadow_debug` view; `None` = no shadow pass ran).
    pub shadow_debug_views: Option<Vec<wgpu::TextureView>>,
    /// The HiZ pyramid the build pass produced, as the occlusion re-check
    /// binds it (`None` = no pyramid this frame).
    pub hiz: Option<HizBinding>,
    /// The SSILVB trace's output views of this frame (published by the
    /// trace pass; the composite pass reads the indirect target, the debug
    /// view both). `None` = no trace ran (`r_ssil 0`, or the gated-off
    /// conditions — frame-scoped like `bloom`).
    pub ssil: Option<SsilSlot>,
    /// Scattering and linear eye depth from this frame's volume trace.
    pub volume: Option<wgpu::TextureView>,
    /// Only a completed primary AO dispatch can feed the debug view.
    pub ao_ready: bool,
    /// Bloom chain output for the tonemap (`view: None` = the 1×1 black
    /// dummy with intensity 0).
    pub bloom: BloomInput,
    /// A debug view took the tonemap slot this frame: the tonemap pass skips.
    pub tonemap_replaced: bool,
    /// The DDGI feature's uniform was written this frame (the feature holds
    /// three registry entries and the executor runs `prepare` at each; the
    /// guard keeps one write and one frame-index step per frame).
    pub ddgi_uniform_ready: bool,
    /// This camera's projector-decal DBuffer (published by the decals pass;
    /// the mesh pass binds the view and gates sampling on `present`). Always
    /// `Some`: `present: false` = the 1x1 transparent neutral is bound.
    pub decals: Option<DecalSlot>,
}

/// Depth views of one ring slot: the render-attachment view the mesh passes
/// render into, the depth-as-texture view the HiZ level-0 pass samples, and
/// the snapshot copy the mesh lighting bind group binds (group 2 / binding
/// 14) — the mesh pass writes the depth itself, so shaders that need the
/// prepass depth sample the copy instead.
pub struct DepthViews {
    pub view: wgpu::TextureView,
    pub sample_view: wgpu::TextureView,
    pub snapshot: wgpu::TextureView,
}

/// The geometry-prepass material data and decal receiver bits.
pub struct GbufferViews {
    pub normal: wgpu::TextureView,
    pub albedo: wgpu::TextureView,
    pub receiver: wgpu::TextureView,
}

/// The projector-decal DBuffer of one camera: the premultiplied linear
/// `RGBA8Unorm` composite the decals pass wrote and the lit mesh shaders
/// sample (`present: false` = the 1x1 transparent neutral view).
pub struct DecalSlot {
    pub view: wgpu::TextureView,
    pub present: bool,
}

/// The pyramid binding the occlusion re-check dispatches against.
pub struct HizBinding {
    pub view: wgpu::TextureView,
    pub dims: [u32; 2],
    pub mips: u32,
    pub generation: u64,
}

/// The SSILVB trace's output views of one frame (primary camera,
/// `r_ssil 1`): the indirect radiance + sector visibility target and the
/// farthest contributing ray distance target.
pub struct SsilSlot {
    pub indirect: wgpu::TextureView,
    pub ray_dist: wgpu::TextureView,
}

/// What the tonemap composites over the scene (`None` view = bloom off: the
/// engine binds a 1×1 black dummy with intensity 0).
#[derive(Clone, Default)]
pub struct BloomInput {
    pub view: Option<wgpu::TextureView>,
    pub intensity: f32,
}

impl BloomInput {
    pub const OFF: Self = Self {
        view: None,
        intensity: 0.0,
    };
}

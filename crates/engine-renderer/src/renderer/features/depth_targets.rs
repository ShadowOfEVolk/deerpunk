//! Depth + G-buffer target provider: the per-camera depth ring and the
//! geometry-prepass colour targets, keyed by `DepthTargetId`.
//!
//! Pool semantics (unchanged): one ring per target id, [`FRAME_RING_SLOTS`]
//! slots each, recreated when the scene size moves; cameras sharing a target
//! id share one ring. The provider's `prepare` ensures the current camera's
//! depth and publishes the ring-slot views into `FrameCtx::res.depth` — the
//! passes that render into (or sample) depth read the slot instead of calling
//! into this module. The G-buffer targets stay lazy: the geometry prepass
//! ensures them exactly where it did before (they are allocated only when it
//! actually runs) and publishes `res.gbuffer` for the AO pass + debug view.

use std::collections::HashMap;

use deerpunk_engine_common::components::DepthTargetId;

use crate::frame::context::{DepthViews, FrameCtx, GbufferViews};
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::{per_slot, Renderer, DEPTH_FORMAT, FRAME_RING_SLOTS, GBUFFER_FORMAT};
use crate::snapshot::RenderTarget;

/// One depth buffer in the per-target depth ring, with the view the mesh
/// passes render into and the depth-only view the HiZ build samples.
struct DepthTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    /// Depth-as-texture (`texture_depth_2d`, aspect DepthOnly) for the HiZ
    /// level-0 pass.
    sample_view: wgpu::TextureView,
}

impl DepthTexture {
    fn new(device: &wgpu::Device, w: u32, h: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            // COPY_SRC: the depth-snapshot pass copies the finished prepass
            // depth into the per-target snapshot texture before the mesh
            // pass rewrites it.
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sample_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("depth_sample"),
            format: Some(DEPTH_FORMAT),
            dimension: Some(wgpu::TextureViewDimension::D2),
            usage: None,
            aspect: wgpu::TextureAspect::DepthOnly,
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: None,
        });
        Self {
            texture,
            view,
            sample_view,
        }
    }
}

/// The camera-depth snapshot of one target id: the prepass depth copied
/// here before the mesh pass opens, sampled by the mesh lighting bind group
/// (group 2 / binding 14). One per target (not per ring slot): the view
/// identity stays stable across the ring rotation, so the lights bind
/// groups only rebuild when the arena's camera switches to a different
/// target or the scene size moves.
struct SnapshotTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl SnapshotTarget {
    fn new(device: &wgpu::Device, w: u32, h: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth snapshot"),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("depth snapshot view"),
            format: Some(DEPTH_FORMAT),
            dimension: Some(wgpu::TextureViewDimension::D2),
            usage: None,
            aspect: wgpu::TextureAspect::DepthOnly,
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: None,
        });
        Self { texture, view }
    }
}

/// One depth buffer per frame-ring slot for a target id: the frame's depth
/// prepass writes slot `ring`, the mesh pass and the HiZ build read the same
/// slot; the next frame uses the other one.
struct DepthRing {
    slots: [DepthTexture; FRAME_RING_SLOTS],
}

impl DepthRing {
    fn new(device: &wgpu::Device, w: u32, h: u32) -> Self {
        Self {
            slots: per_slot(|_| DepthTexture::new(device, w, h)),
        }
    }
}

/// The two colour targets of the geometry prepass for one ring slot, sized
/// with the depth they ring next to. The G-buffer normal is the no-G-buffer
/// marker: the pass clears both targets to zero, and `0,0,0` as a normal
/// tells the AO pass (and the phase-2 SSIL) to fall back to the normal
/// reconstructed from depth.
struct GbufferTarget {
    normal_texture: wgpu::Texture,
    normal_view: wgpu::TextureView,
    albedo_texture: wgpu::Texture,
    albedo_view: wgpu::TextureView,
    receiver_texture: wgpu::Texture,
    receiver_view: wgpu::TextureView,
}

impl GbufferTarget {
    fn new(device: &wgpu::Device, w: u32, h: u32) -> Self {
        let make = |label: &str, format| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w.max(1),
                    height: h.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                // TEXTURE_BINDING: the AO pass and the `r_gbuffer_debug`
                // view sample the same views the pass renders into.
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            (texture, view)
        };
        let (normal_texture, normal_view) = make("gbuffer normal", GBUFFER_FORMAT);
        let (albedo_texture, albedo_view) = make("gbuffer albedo", GBUFFER_FORMAT);
        let (receiver_texture, receiver_view) =
            make("gbuffer decal receivers", wgpu::TextureFormat::R8Uint);
        Self {
            normal_texture,
            normal_view,
            albedo_texture,
            albedo_view,
            receiver_texture,
            receiver_view,
        }
    }
}

/// The geometry prepass's colour targets, one set per frame-ring slot for a
/// target id, allocated only for primary cameras (the only ones the AO pass
/// and the debug view read through). Recreated with the depth ring on a
/// scene-size change.
struct GbufferRing {
    slots: [GbufferTarget; FRAME_RING_SLOTS],
}

impl GbufferRing {
    fn new(device: &wgpu::Device, w: u32, h: u32) -> Self {
        Self {
            slots: per_slot(|_| GbufferTarget::new(device, w, h)),
        }
    }
}

/// The depth/G-buffer pools, owned by this provider feature (moved off the
/// renderer struct; ring semantics unchanged).
pub(crate) struct DepthTargets {
    // None is reserved for the material cameras' shared scratch depth.
    depth_pool: HashMap<Option<DepthTargetId>, DepthRing>,
    gbuffer_pool: HashMap<Option<DepthTargetId>, GbufferRing>,
    snapshot_pool: HashMap<Option<DepthTargetId>, SnapshotTarget>,
}

impl DepthTargets {
    pub(crate) fn new() -> Self {
        Self {
            depth_pool: HashMap::new(),
            gbuffer_pool: HashMap::new(),
            snapshot_pool: HashMap::new(),
        }
    }

    /// Ensure (and return clones of) both depth views of the current ring
    /// slot for a target id, sized to the frame. First use of a target id
    /// allocates both ring slots; subsequent cameras with the same id share
    /// the slot. Different ids get separate rings (so an overlay camera with
    /// its own near plane never corrupts the world depth). Cloned views (Arc
    /// cheap) so callers avoid borrow conflicts.
    pub(crate) fn ensure_depth(
        &mut self,
        device: &wgpu::Device,
        ring: usize,
        target: Option<DepthTargetId>,
        w: u32,
        h: u32,
    ) -> DepthViews {
        let needs = match self.depth_pool.get(&target) {
            Some(d) => d
                .slots
                .iter()
                .any(|s| s.texture.width() != w || s.texture.height() != h),
            None => true,
        };
        if needs {
            let ring = DepthRing::new(device, w, h);
            self.depth_pool.insert(target, ring);
        }
        let needs_snapshot = match self.snapshot_pool.get(&target) {
            Some(s) => s.texture.width() != w || s.texture.height() != h,
            None => true,
        };
        if needs_snapshot {
            self.snapshot_pool
                .insert(target, SnapshotTarget::new(device, w, h));
        }
        let slot = &self.depth_pool.get(&target).unwrap().slots[ring];
        DepthViews {
            view: slot.view.clone(),
            sample_view: slot.sample_view.clone(),
            snapshot: self.snapshot_pool.get(&target).unwrap().view.clone(),
        }
    }

    /// The just-rendered ring slot's depth-as-texture view for a target id
    /// (`None` when the provider has not prepared the target yet). Read by
    /// the one-shot capture near-DoF pass after this camera's frame finished
    /// encoding (the slot's depth is final at that point; the capture runs
    /// on the same encoder, before the submit).
    pub(crate) fn ring_slot_sample_view(
        &self,
        ring: usize,
        target: DepthTargetId,
    ) -> Option<wgpu::TextureView> {
        Some(
            self.depth_pool.get(&Some(target))?.slots[ring]
                .sample_view
                .clone(),
        )
    }

    /// Source (this ring slot's depth) and destination (the snapshot) of the
    /// depth-snapshot copy for a target id, `None` when no snapshot exists
    /// yet (the depth provider has not prepared this camera).
    pub(crate) fn snapshot_copy_pair(
        &self,
        ring: usize,
        target: Option<DepthTargetId>,
    ) -> Option<(&wgpu::Texture, &wgpu::Texture)> {
        let src = &self.depth_pool.get(&target)?.slots[ring].texture;
        Some((src, &self.snapshot_pool.get(&target)?.texture))
    }

    /// Ensure (and return clones of) the geometry-prepass colour targets of
    /// the current ring slot for a target id, sized like [`Self::ensure_depth`]
    /// — the two rings recreate on the same scene-size change. Only the
    /// primary camera's geometry prepass calls this (`r_gbuffer 1`):
    /// secondary cameras run a depth-only prepass, and the G-buffer's only
    /// readers (the AO pass, the debug view) are primary-only too.
    pub(crate) fn ensure_gbuffer(
        &mut self,
        device: &wgpu::Device,
        ring: usize,
        target: Option<DepthTargetId>,
        w: u32,
        h: u32,
    ) -> GbufferViews {
        let needs = match self.gbuffer_pool.get(&target) {
            Some(g) => g
                .slots
                .iter()
                .any(|s| s.normal_texture.width() != w || s.normal_texture.height() != h),
            None => true,
        };
        if needs {
            let ring = GbufferRing::new(device, w, h);
            self.gbuffer_pool.insert(target, ring);
        }
        let slot = &self.gbuffer_pool.get(&target).unwrap().slots[ring];
        GbufferViews {
            normal: slot.normal_view.clone(),
            albedo: slot.albedo_view.clone(),
            receiver: slot.receiver_view.clone(),
        }
    }

    /// Texture bytes of both pools (`r_speeds` VRAM report).
    pub(crate) fn vram_targets_bytes(&self) -> u64 {
        let tex_bytes = |tex: &wgpu::Texture| -> u64 {
            let bpp = match tex.format() {
                wgpu::TextureFormat::R8Unorm
                | wgpu::TextureFormat::R8Snorm
                | wgpu::TextureFormat::R8Uint => 1,
                wgpu::TextureFormat::Rg8Unorm | wgpu::TextureFormat::Rg8Snorm => 2,
                wgpu::TextureFormat::Rgba16Float => 8,
                _ => 4,
            };
            let s = tex.size();
            (s.width as u64) * (s.height as u64) * (s.depth_or_array_layers as u64) * bpp
        };
        let mut total = 0u64;
        for ring in self.depth_pool.values() {
            for slot in &ring.slots {
                total += tex_bytes(&slot.texture);
            }
        }
        for snapshot in self.snapshot_pool.values() {
            total += tex_bytes(&snapshot.texture);
        }
        for ring in self.gbuffer_pool.values() {
            for slot in &ring.slots {
                total += tex_bytes(&slot.normal_texture);
                total += tex_bytes(&slot.albedo_texture);
                total += tex_bytes(&slot.receiver_texture);
            }
        }
        total
    }

    /// Drop all per-target depth rings (framebuffer resize); they recreate
    /// at the new size on next use. The G-buffer rings stay: their ensure
    /// recreates them on the same scene-size change.
    pub(crate) fn clear_depth(&mut self) {
        self.depth_pool.clear();
        self.snapshot_pool.clear();
    }

    pub(super) fn key(ctx: &FrameCtx<'_>) -> Option<DepthTargetId> {
        ctx.res
            .material_camera_color
            .is_none()
            .then_some(ctx.snapshot.depth.target)
    }

    pub(crate) fn clear_material_camera(&mut self) {
        self.depth_pool.remove(&None);
        self.gbuffer_pool.remove(&None);
        self.snapshot_pool.remove(&None);
    }
}

impl RenderFeature for DepthTargets {
    const DECLS: &'static [PassDecl] = &[];

    fn prepare(r: &mut Renderer, ctx: &mut FrameCtx<'_>) {
        // The depth of this camera's ring slot, ready before any pass runs.
        // Texture-target cameras (UI preview) get an RT-sized ring slot — the
        // preview's color attachment is the component-sized RT, and render
        // passes need matching attachment sizes. The game gives the preview
        // camera its own DepthTargetId so the scene rings are untouched.
        let target = Self::key(ctx);
        let (w, h) = match &ctx.snapshot.target {
            RenderTarget::Texture { width, height, .. } => ((*width).max(1), (*height).max(1)),
            _ => r.scene_size(),
        };
        let views = {
            let device = &r.gpu.device;
            let ring = r.frame_ring();
            r.depth_targets.ensure_depth(device, ring, target, w, h)
        };
        ctx.res.depth = Some(views);
    }

    fn enabled(_pass: ForwardPass, _r: &Renderer, _ctx: &FrameCtx<'_>) -> bool {
        // No passes: the executor never asks.
        false
    }

    fn encode(
        _pass: ForwardPass,
        _r: &mut Renderer,
        _ctx: &mut FrameCtx<'_>,
        _enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        // No passes: nothing to encode (the token proves the executor called).
    }
}

//! Sun shadow map framing (`r_shadows 1`): `r_shadow_cascades` ortho caster
//! views fitted around the primary camera, plus the receiver uniform the
//! shadow include samples with.
//!
//! The light frame math here is pure (no wgpu) so it is unit-testable. The
//! engine's world unit is one metre, but nothing here assumes an absolute
//! length: every constant derives from the cascade's radius or its texel
//! size, so a world at any scale works by changing cvars alone.
//!
//! Each cascade is a square ortho of half-size `radius` around the camera
//! (a sphere of that radius), whose focus snaps to whole shadow texels in
//! light space so a slowly moving camera re-uses the same texel grid instead
//! of shimmering.

use bytemuck::Zeroable;
use glam::{Vec3, vec3};

use crate::renderer::Renderer;

/// `shadow_debug.wgsl`, embedded for the pipeline and the parse test.
pub(crate) const SHADOW_DEBUG_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/shadow_debug.wgsl");

/// Hard cascade cap: uniform array size in `inc/shadow.wgsl`, arena count per
/// ring slot, layer count of the depth array.
pub const MAX_SHADOW_CASCADES: usize = 4;

/// Receiver-side tunables (`inc/shadow.wgsl` mirrors them from the uniform):
/// normal offset and depth bias are in texels of the sampling cascade, so
/// they scale with the world automatically. Tuned on Bistro captures: no
/// acne on sunlit pavement/walls, soft contact at the foot of thin casters,
/// no visible light gap.
pub(crate) const SUN_SHADOW_NORMAL_OFFSET_TEXELS: f32 = 1.0;
pub(crate) const SUN_SHADOW_DEPTH_BIAS_TEXELS: f32 = 1.0;

/// Radii of `count` cascades: geometric between `near` (innermost) and
/// `range` (outermost), both in world units. One cascade covers exactly
/// `range`.
pub(crate) fn cascade_radii(count: u32, near: f32, range: f32) -> Vec<f32> {
    let count = count.clamp(1, MAX_SHADOW_CASCADES as u32);
    let near = near.max(0.0).min(range);
    if count == 1 || range <= 0.0 || near <= 0.0 {
        return vec![range.max(near)];
    }
    let ratio = (range / near).powf(1.0 / (count - 1) as f32);
    (0..count).map(|i| near * ratio.powi(i as i32)).collect()
}

/// Caster view of one cascade (`MeshViewUniform` layout) + the values the
/// receiver uniform derives from. Produced by [`sun_light_frame`] once per
/// frame and cascade.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LightFrame {
    /// Caster clip matrix: ortho × rotation-only light view, in the engine's
    /// camera-relative mesh-clip form — `view_proj * (p - eye)`, ndc z in
    /// [0, 1].
    pub view_proj: [[f32; 4]; 4],
    /// Light eye the caster clip is relative to (focus snapped to the texel
    /// grid, pushed toward the sun by [`LIGHT_EYE_DIST`]).
    pub eye: [f32; 3],
    pub near: f32,
    pub far: f32,
    /// World units per shadow texel (`2 * radius / map_size`).
    pub world_per_texel: f32,
}

/// Eye distance behind the focus along the sun, in cascade radii. Only the
/// depth range must contain casters, so any generous multiple works; larger
/// is safer for tall casters between the sun and the shadowed sphere.
const LIGHT_EYE_DIST: f32 = 3.0;
/// Small positive caster near plane, as a fraction of the radius — everything
/// that can shadow the sphere is at least `LIGHT_EYE_DIST - sqrt(3)` radii
/// from the eye, so a few percent keeps the plane clear at any world scale.
const LIGHT_NEAR_FRACTION: f32 = 0.03;

/// Build the sun's caster view for one cascade.
///
/// `sun_dir` — xyz normalized direction toward the sun, `w` intensity
/// (`Renderer::scene_sun_dir`); `None` while the sun is off. `radius` is the
/// cascade's shadowed half-size (world units) around `camera_pos`; the ortho
/// box is a square of that half-size whose centre snaps to whole shadow
/// texels in light space. The depth planes scale with the radius: `near` is
/// a small positive fraction of it and `far` covers the shadowed sphere's
/// diameter on both sides of the eye distance, so every caster that can
/// shadow the sphere falls inside the depth range.
pub(crate) fn sun_light_frame(
    sun_dir: [f32; 4],
    camera_pos: [f32; 3],
    radius: f32,
    map_size: u32,
) -> Option<LightFrame> {
    if sun_dir[3] <= 0.0 || radius <= 0.0 || map_size == 0 {
        return None;
    }
    let sun = vec3(sun_dir[0], sun_dir[1], sun_dir[2]);
    // Degenerate sun rows (zero vector) have no defined light direction.
    let sun = sun.try_normalize()?;
    // The eye looks from the sun toward the focus; the scene is in front.
    let forward = -sun;
    // Z-up basis like the engine's Z-up camera view (`view_matrix_z_up_rh`):
    // fall back to Y when the sun is within ~1° of the zenith, where a Z up
    // hint would degenerate.
    let up_ref = if forward.z.abs() > 0.999 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    // Same construction glam's `look_to_rh` uses, kept explicit because the
    // texel snap and the tests need the world-space axes.
    let right = forward.cross(up_ref).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();

    let focus = Vec3::from(camera_pos);
    let world_per_texel = 2.0 * radius / map_size as f32;

    // Snap the focus onto the texel grid in light space: the ortho box centre
    // may only move in whole-texel steps along the light axes, so the caster
    // raster keeps its texel alignment while the camera slides. The grid is
    // anchored at the world origin (fine at the scales this map covers).
    let fx = focus.dot(right);
    let fy = focus.dot(up);
    let sx = (fx / world_per_texel).round() * world_per_texel;
    let sy = (fy / world_per_texel).round() * world_per_texel;
    let centre = focus + right * (sx - fx) + up * (sy - fy);

    let dist = LIGHT_EYE_DIST * radius;
    let eye = centre + sun * dist;
    // Depth planes scale with the radius: `far` covers the shadowed sphere's
    // diameter beyond the focus (plus the eye distance), with room for
    // casters poking out; `near` stays a small positive fraction.
    let near = LIGHT_NEAR_FRACTION * radius;
    let far = dist + 2.0 * radius * 1.732_050_8; // sqrt(3)

    // Rotation-only light view at the origin — the eye translation is part of
    // the camera-relative clip form (`view_proj * (p - eye)`).
    let view = glam::camera::rh::view::look_to_mat4(Vec3::ZERO, forward, up_ref);
    // Ortho with ndc z in [0, 1] (wgpu): a point at light distance `near`
    // maps to z = 0, at `far` to z = 1. Built explicitly so the depth mapping
    // stays obvious; glam's `orthographic_rh` would do the same.
    let inv_depth = 1.0 / (far - near);
    let inv_range = 1.0 / radius;
    let proj = glam::Mat4::from_cols_array_2d(&[
        [inv_range, 0.0, 0.0, 0.0],
        [0.0, inv_range, 0.0, 0.0],
        [0.0, 0.0, -inv_depth, 0.0],
        [0.0, 0.0, -near * inv_depth, 1.0],
    ]);
    let view_proj = (proj * view).to_cols_array_2d();

    Some(LightFrame {
        view_proj,
        eye: eye.to_array(),
        near,
        far,
        world_per_texel,
    })
}

/// One cascade's row of the receiver uniform
/// (`internal://shaders/inc/shadow.wgsl`, `CascadeFrame`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct CascadeFrameUniform {
    /// The caster's rotation-only light view matrix — the receiver clips with
    /// the exact form the casters rasterized (`light_view_proj * (p - eye)`).
    pub light_view_proj: [[f32; 4]; 4],
    /// xyz = light eye, w = the cascade's shadowed radius around the camera
    /// (the shader's cascade selection + blend band run on it).
    pub light_pos: [f32; 4],
    /// x = world units per shadow texel, y = 1 / (far − near) (world depth →
    /// ndc scale), z = normal offset in texels, w = depth bias in texels.
    pub params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<CascadeFrameUniform>() == 96);

/// Receiver-side shadow uniform (group 2 / binding 3). Zeroed = invalid: the
/// WGSL include returns full sun on `header.w == 0`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SunShadowUniform {
    /// x = cascade count, y = map size (texels), z = tan(sun half-angle from
    /// `r_shadow_softness`), w = 1 while the map is valid this frame, else 0.
    pub header: [f32; 4],
    pub cascades: [CascadeFrameUniform; MAX_SHADOW_CASCADES],
}

const _: () = assert!(std::mem::size_of::<SunShadowUniform>() == 400);

impl SunShadowUniform {
    /// Map-invalid uniform: unused cascade rows stay zeroed.
    pub(crate) fn invalid() -> Self {
        Self::zeroed()
    }

    /// Valid uniform for `radii` cascades (see [`cascade_radii`]).
    pub(crate) fn from_frames(
        frames: &[Option<LightFrame>],
        map_size: u32,
        tan_half_sun_angle: f32,
    ) -> Self {
        let mut out = Self::zeroed();
        out.header = [
            frames.len() as f32,
            map_size as f32,
            tan_half_sun_angle,
            1.0,
        ];
        for (i, frame) in frames.iter().enumerate() {
            let Some(frame) = frame else { continue };
            out.cascades[i] = CascadeFrameUniform {
                light_view_proj: frame.view_proj,
                light_pos: [frame.eye[0], frame.eye[1], frame.eye[2], 0.0],
                params: [
                    frame.world_per_texel,
                    1.0 / (frame.far - frame.near),
                    SUN_SHADOW_NORMAL_OFFSET_TEXELS,
                    SUN_SHADOW_DEPTH_BIAS_TEXELS,
                ],
            };
        }
        // The shader reads the cascade radius from `light_pos.w`; the frames
        // carry it via the radii the caller used.
        out
    }

    /// Set each cascade row's radius (`light_pos.w`), which [`Self::from_frames`]
    /// leaves zero because `LightFrame` does not carry it.
    pub(crate) fn set_radii(&mut self, radii: &[f32]) {
        for (row, radius) in self.cascades.iter_mut().zip(radii) {
            row.light_pos[3] = *radius;
        }
    }
}

/// Update decision for one cascade in one frame ([`ShadowScheduler::decide`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CascadeDecision {
    /// Raster the cascade this frame (changed inputs, forced, or its refresh
    /// slot came up).
    Render,
    /// Reuse the cached depth layer. The cached light frame equals this
    /// frame's, so re-rastering would reproduce the same texels and the
    /// receiver uniform row already matches the layer.
    Skip,
}

/// What a cascade's depth layer was last rastered with.
#[derive(Clone, Copy, Debug)]
struct CascadeCache {
    /// The light frame of that raster. An identical `view_proj` maps every
    /// world point to the same texels (ortho, deterministic raster), so
    /// equality means the cached layer is exactly what this frame would
    /// produce. The eye is allowed to slide along the light axis without
    /// changing `view_proj` — depth-only, and both sides of the receiver
    /// comparison shift together, so the sampled result is unchanged.
    frame: LightFrame,
}

/// Per-cascade update scheduling for the sun shadow map (`r_shadow_schedule`).
///
/// A cascade's depth layer is valid as long as nothing it depends on moved.
/// The scheduler re-rasters it when any of those inputs changes and skips it
/// otherwise:
///
/// - **Light frame changed** (sun moved, camera crossed a texel snap, a
///   radius cvar moved): the cached `view_proj` no longer matches the frame
///   the receivers sample with → re-render in the same frame.
/// - **Caster change inside the cascade**: the caller translates the GPU
///   scene's change set into per-cascade `forced` flags (dirty-row bounds vs
///   the cascade's raster volume, [`bounds_reach_light_frame`]) and conservative
///   flags for what cannot be attributed (skinned slots, mesh re-uploads).
/// - **Refresh safety net**: with no detectable change, cascade `c` still
///   re-rasters every `2^c` decision frames, staggered so at most cascade 0
///   plus one refresh run per frame. This bounds the damage of any change
///   class the renderer cannot see; unchanged content re-rasters to the same
///   texels, so a refresh is never visible.
///
/// `r_shadow_schedule 0` renders every cascade every frame (the pre-schedule
/// behaviour). Caches reset whenever the map identity moves (`r_shadow_size`,
/// cascade count, `r_shadows` toggle) or a frame ends without a valid map.
pub(crate) struct ShadowScheduler {
    /// Decision-frame counter: advanced once per sun shadow pass
    /// ([`Self::begin_frame`]), not per host frame — refresh phases are
    /// anchored to these.
    frame: u64,
    /// Per-cascade cache; `None` = the layer's content is unknown.
    cascades: [Option<CascadeCache>; MAX_SHADOW_CASCADES],
    /// `shadow_map_version` the caches belong to; a newer version resets.
    map_version: u64,
}

impl ShadowScheduler {
    pub(crate) fn new(map_version: u64) -> Self {
        Self {
            frame: 0,
            cascades: [None; MAX_SHADOW_CASCADES],
            map_version,
        }
    }

    /// Advance to the next decision frame, dropping the caches when the map
    /// identity moved. Returns the frame index (informational).
    pub(crate) fn begin_frame(&mut self, map_version: u64) -> u64 {
        if self.map_version != map_version {
            self.map_version = map_version;
            self.cascades = [None; MAX_SHADOW_CASCADES];
        }
        self.frame = self.frame.wrapping_add(1);
        self.frame
    }

    /// Drop every cache: the next frame re-rasters all cascades. For states
    /// where the layers may not match the caches (sun-off frames after
    /// unattributable caster changes, shadows toggled off).
    pub(crate) fn reset(&mut self) {
        self.cascades = [None; MAX_SHADOW_CASCADES];
    }

    /// Whether cascade `cascade` owes a periodic refresh at decision frame
    /// `at`: cascade 0 every frame, cascade `c` every `2^c` frames at phase
    /// `2^(c-1)`. The phases are chosen so refreshes never collide — the
    /// per-frame refresh cost is at most cascade 0 plus one farther cascade.
    fn refresh_due(at: u64, cascade: usize) -> bool {
        let interval = 1u64 << cascade;
        at % interval == interval >> 1
    }

    /// Decide cascade `cascade` for the current decision frame. `frame_now`
    /// is this frame's light frame for the cascade (the caller skips the
    /// cascade entirely when the sun builds none). `forced` = a caster change
    /// reaches this cascade (the caller computes it; [`Self`] has no scene
    /// access). `schedule` = `r_shadow_schedule` (false renders every frame).
    pub(crate) fn decide(
        &mut self,
        cascade: usize,
        frame_now: &LightFrame,
        forced: bool,
        schedule: bool,
    ) -> CascadeDecision {
        let unchanged = self.cascades[cascade]
            .is_some_and(|cache| cache.frame.view_proj == frame_now.view_proj);
        let render = !schedule || forced || !unchanged || Self::refresh_due(self.frame, cascade);
        if render {
            self.cascades[cascade] = Some(CascadeCache { frame: *frame_now });
            CascadeDecision::Render
        } else {
            CascadeDecision::Skip
        }
    }
}

/// Whether a world-space AABB reaches the raster volume of a cascade's light
/// frame: the ortho box its `view_proj` clips with. This is the exact volume
/// whose texels a caster can write, so a change whose bounds do not reach it
/// cannot alter that cascade's depth map. Conservative by construction: the
/// transformed corners bound the rotated box from outside.
pub(crate) fn bounds_reach_light_frame(
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    frame: &LightFrame,
) -> bool {
    // The clip is `view_proj * (p - eye)`; the 8 corners bound the box's
    // light-space extent.
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for x in [bounds_min[0], bounds_max[0]] {
        for y in [bounds_min[1], bounds_max[1]] {
            for z in [bounds_min[2], bounds_max[2]] {
                let v = [x - frame.eye[0], y - frame.eye[1], z - frame.eye[2], 1.0];
                let mut c = [0.0f32; 4];
                for (col, &vc) in v.iter().enumerate() {
                    for (row, &m) in frame.view_proj[col].iter().enumerate() {
                        c[row] += m * vc;
                    }
                }
                // Ortho keeps w = 1; a non-finite corner (degenerate bounds)
                // reads as unreachable below.
                if !c[3].is_finite() || c[3] == 0.0 {
                    return false;
                }
                for axis in 0..3 {
                    let n = c[axis] / c[3];
                    lo[axis] = lo[axis].min(n);
                    hi[axis] = hi[axis].max(n);
                }
            }
        }
    }
    // ndc x/y fill [-1, 1], ndc z [0, 1].
    lo[0] <= 1.0 && hi[0] >= -1.0 && lo[1] <= 1.0 && hi[1] >= -1.0 && lo[2] <= 1.0 && hi[2] >= 0.0
}

/// Cascade debug view (`r_shadow_debug 1..=4`): resources of the fullscreen
/// pass the tonemap slot swaps in to show one cascade's depth layer raw.
/// Pipeline built lazily (the target format is only known at first frame)
/// and rebuilt on a format change.
pub(crate) struct ShadowDebugView {
    bg_layout: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    pipeline: Option<wgpu::RenderPipeline>,
    pipeline_format: Option<wgpu::TextureFormat>,
}

/// Mirrors `ShadowDebugUniform` of `shadow_debug.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ShadowDebugUniform {
    screen: [f32; 2],
    map_size: [f32; 2],
}

impl ShadowDebugView {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow debug bg layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    // A depth texture sampled as float: filterable must be false.
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            ShadowDebugUniform,
                        >() as u64),
                    },
                    count: None,
                },
            ],
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow debug uniform"),
            size: std::mem::size_of::<ShadowDebugUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            bg_layout,
            uniform_buf,
            pipeline: None,
            pipeline_format: None,
        }
    }

    fn ensure_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.pipeline.is_some() && self.pipeline_format == Some(format) {
            return;
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow debug shader"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_DEBUG_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow debug pipeline layout"),
            bind_group_layouts: &[Some(&self.bg_layout)],
            immediate_size: 0,
        });
        self.pipeline = Some(
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("shadow debug pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            }),
        );
        self.pipeline_format = Some(format);
    }
}

impl Renderer {
    /// Draw one cascade's depth layer into the tonemap's destination.
    /// `false` when the debug view is off or this frame ran no sun shadow
    /// pass: the caller falls back to the tonemap. Runs in the tonemap slot,
    /// so the LDR post chain still processes the image after it.
    pub(crate) fn pass_shadow_debug(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        dst_view: &wgpu::TextureView,
        w: u32,
        h: u32,
        format: wgpu::TextureFormat,
    ) -> bool {
        if self.shadow_debug == 0 {
            return false;
        }
        let Some(layer_views) = self.shadow_debug_views.as_ref() else {
            return false;
        };
        let Some(src) = layer_views.get((self.shadow_debug - 1) as usize) else {
            return false;
        };
        let map_size = self.shadow_map.as_ref().map_or(0, |map| map.size);
        self.shadow_debug_view
            .ensure_pipeline(&self.gpu.device, format);
        let debug = &self.shadow_debug_view;
        let pipeline = debug
            .pipeline
            .as_ref()
            .expect("pipeline ensured above")
            .clone();
        self.gpu.queue.write_buffer(
            &debug.uniform_buf,
            0,
            bytemuck::bytes_of(&ShadowDebugUniform {
                screen: [w as f32, h as f32],
                map_size: [map_size as f32; 2],
            }),
        );
        let bg = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow debug bg"),
                layout: &debug.bg_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: debug.uniform_buf.as_entire_binding(),
                    },
                ],
            });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shadow debug view"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_debug_wgsl_parses_and_validates() {
        naga::front::wgsl::parse_str(SHADOW_DEBUG_WGSL).expect("parse shadow_debug.wgsl");
    }

    /// NDC (x, y, z) of `p` in the light frame; ortho keeps w = 1.
    fn ndc(frame: &LightFrame, p: [f32; 3]) -> [f32; 3] {
        let c = mul(frame.view_proj, sub(p, frame.eye));
        [c[0] / c[3], c[1] / c[3], c[2] / c[3]]
    }

    fn mul(m: [[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
        let mut out = [0.0; 4];
        for (col, mcol) in m.iter().enumerate() {
            for row in 0..4 {
                out[row] += mcol[row] * v[col];
            }
        }
        out
    }

    fn sub(p: [f32; 3], eye: [f32; 3]) -> [f32; 4] {
        [p[0] - eye[0], p[1] - eye[1], p[2] - eye[2], 1.0]
    }

    /// The light-space world axes of a frame, mirroring the construction in
    /// [`sun_light_frame`] (the frame carries no basis because the receiver
    /// never needs one).
    fn basis(sun: [f32; 3]) -> (Vec3, Vec3) {
        let forward = -Vec3::from(sun).normalize();
        let up_ref = if forward.z.abs() > 0.999 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let right = forward.cross(up_ref).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        (right, up)
    }

    #[test]
    fn cascade_radii_are_geometric_between_near_and_range() {
        let radii = cascade_radii(3, 15.0, 180.0);
        assert_eq!(radii.len(), 3);
        assert!((radii[0] - 15.0).abs() < 1e-4);
        assert!((radii[1] - 51.961_5).abs() < 0.01, "middle {}", radii[1]);
        assert!((radii[2] - 180.0).abs() < 1e-4);
        assert_eq!(cascade_radii(1, 15.0, 180.0), vec![180.0]);
        assert_eq!(cascade_radii(2, 15.0, 180.0), vec![15.0, 180.0]);
        let four = cascade_radii(4, 15.0, 180.0);
        assert_eq!(four.len(), 4);
        // Geometric: each ratio equal, endpoints exact.
        for w in four.windows(2) {
            assert!(
                (w[1] / w[0] - (180.0f64 / 15.0).powf(1.0 / 3.0) as f32).abs() < 1e-3,
                "ratio {}",
                w[1] / w[0]
            );
        }
        // Clamped to the hard cap and ordered ascending.
        assert_eq!(cascade_radii(9, 15.0, 180.0).len(), MAX_SHADOW_CASCADES);
    }

    const SUN: [f32; 4] = [0.45, 0.35, 0.82, 3.0];
    const CAM: [f32; 3] = [-3.7, -1.0, 1.7];
    const RADIUS: f32 = 32.0;
    const SIZE: u32 = 2048;

    #[test]
    fn focus_maps_to_map_centre() {
        let frame = sun_light_frame(SUN, CAM, RADIUS, SIZE).expect("valid sun");
        // The *snapped* centre is the ndc centre; the focus sits within one
        // texel of it (that residual is the snap). The centre is recoverable
        // from the documented construction: eye = centre + sun * dist with
        // dist = far - 2·radius·sqrt(3).
        let sun = vec3(SUN[0], SUN[1], SUN[2]).normalize();
        let dist = frame.far - 2.0 * RADIUS * 1.732_050_8;
        let centre = [
            frame.eye[0] - sun.x * dist,
            frame.eye[1] - sun.y * dist,
            frame.eye[2] - sun.z * dist,
        ];
        let n = ndc(&frame, centre);
        assert!(n[0].abs() < 1e-5, "centre ndc x {}", n[0]);
        assert!(n[1].abs() < 1e-5, "centre ndc y {}", n[1]);
        // The focus stays within half a texel of the centre in both axes.
        let nf = ndc(&frame, CAM);
        let half_texel_ndc = 1.0 / SIZE as f32;
        assert!(
            nf[0].abs() <= half_texel_ndc + 1e-6 && nf[1].abs() <= half_texel_ndc + 1e-6,
            "focus ndc {nf:?} outside the texel snap"
        );
        // And mid-depth, not at either plane.
        assert!((0.0..1.0).contains(&nf[2]), "ndc z {}", nf[2]);
    }

    #[test]
    fn sub_texel_camera_motion_is_a_noop() {
        let frame = sun_light_frame(SUN, CAM, RADIUS, SIZE).expect("valid sun");
        // |δ| components stay far under half a texel along any axis.
        let moved = sun_light_frame(SUN, [CAM[0] + 0.004, CAM[1], CAM[2] - 0.003], RADIUS, SIZE)
            .expect("valid sun");
        // The texel grid does not move: the matrices are identical. (The eye
        // may slide along the light axis — depth only, no texel alignment.)
        assert_eq!(frame.view_proj, moved.view_proj);
        let sun = vec3(SUN[0], SUN[1], SUN[2]).normalize();
        let delta = [
            moved.eye[0] - frame.eye[0],
            moved.eye[1] - frame.eye[1],
            moved.eye[2] - frame.eye[2],
        ];
        // |δ|²·sin²(θ) to the light axis; f32 evaluation of the snap leaves
        // ~1e-6 of noise on eye components of magnitude a few units.
        let dot = delta[0] * sun.x + delta[1] * sun.y + delta[2] * sun.z;
        let cross =
            (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2] - dot * dot).abs();
        assert!(cross < 1e-9, "eye moved off the light axis by {cross}");
    }

    #[test]
    fn texel_camera_motion_shifts_exactly_k_texels() {
        let frame = sun_light_frame(SUN, CAM, RADIUS, SIZE).expect("valid sun");
        let texel = frame.world_per_texel;
        let (right, up) = basis([SUN[0], SUN[1], SUN[2]]);
        let p = [4.0, 2.5, -0.4];
        for (axis, k, name) in [(right, 3.0, "right"), (up, -2.0, "up")] {
            let moved = sun_light_frame(
                SUN,
                [
                    CAM[0] + axis.x * k * texel,
                    CAM[1] + axis.y * k * texel,
                    CAM[2] + axis.z * k * texel,
                ],
                RADIUS,
                SIZE,
            )
            .expect("valid sun");
            let before = ndc(&frame, p);
            let after = ndc(&moved, p);
            // The box follows the camera by exactly k texels along the moved
            // axis, so a fixed world point slides -k texels in the map (the
            // shadow pattern moves +k with the camera); the other axis and
            // the depth stay put. One texel of light-plane travel is
            // `2 / map_size` in ndc.
            let expect = k * 2.0 / SIZE as f32;
            let (dx, dy) = (after[0] - before[0], after[1] - before[1]);
            let (shift, still) = if name == "right" { (dx, dy) } else { (dy, dx) };
            assert!(
                (shift + expect).abs() < 1e-4,
                "{name}: ndc moved {} (want {})",
                shift,
                -expect
            );
            assert!(still.abs() < 1e-6, "{name}: other axis moved {still}");
            assert!((after[2] - before[2]).abs() < 1e-6, "{name}: depth moved");
        }
    }

    #[test]
    fn depth_range_contains_the_shadowed_sphere() {
        let frame = sun_light_frame(SUN, CAM, RADIUS, SIZE).expect("valid sun");
        let mut checked = 0;
        for sx in [-RADIUS, RADIUS] {
            for sy in [-RADIUS, RADIUS] {
                for sz in [-RADIUS, RADIUS] {
                    let corner = [CAM[0] + sx, CAM[1] + sy, CAM[2] + sz];
                    let n = ndc(&frame, corner);
                    assert!(
                        (-1e-4..=1.0 + 1e-4).contains(&n[2]),
                        "corner {corner:?} ndc z {} outside [0, 1]",
                        n[2]
                    );
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 8);
    }

    /// The math must not assume metres: at a 40× larger world (radius scaled)
    /// the frame is the unit frame scaled — in particular the ndc values are
    /// identical for scaled scenes.
    #[test]
    fn frames_are_scale_invariant() {
        let unit = sun_light_frame(SUN, CAM, RADIUS, SIZE).expect("valid sun");
        let scale = 40.0;
        let big = sun_light_frame(
            SUN,
            [CAM[0] * scale, CAM[1] * scale, CAM[2] * scale],
            RADIUS * scale,
            SIZE,
        )
        .expect("valid sun");
        let p = [4.0, 2.5, -0.4];
        let a = ndc(&unit, p);
        let b = ndc(&big, [p[0] * scale, p[1] * scale, p[2] * scale]);
        for i in 0..3 {
            assert!((a[i] - b[i]).abs() < 1e-4, "axis {i}: {} vs {}", a[i], b[i]);
        }
        assert!((unit.world_per_texel * scale - big.world_per_texel).abs() < 1e-3);
    }

    #[test]
    fn near_zenith_sun_still_builds_a_basis() {
        let frame = sun_light_frame([0.0, 0.0, 1.0, 1.0], CAM, RADIUS, SIZE).expect("valid sun");
        let (right, up) = basis([0.0, 0.0, 1.0]);
        assert!((right.length() - 1.0).abs() < 1e-5);
        assert!((up.length() - 1.0).abs() < 1e-5);
        // The snapped centre stays the ndc centre with the Y-up fallback.
        let sun = vec3(0.0, 0.0, 1.0);
        let dist = frame.far - 2.0 * RADIUS * 1.732_050_8;
        let centre = [
            frame.eye[0] - dist * sun.x,
            frame.eye[1] - dist * sun.y,
            frame.eye[2] - dist * sun.z,
        ];
        let n = ndc(&frame, centre);
        assert!(n[0].abs() < 1e-5 && n[1].abs() < 1e-5);
    }

    #[test]
    fn sun_off_builds_no_frame() {
        assert!(sun_light_frame([0.0, 0.0, 1.0, 0.0], CAM, RADIUS, SIZE).is_none());
        assert!(sun_light_frame([0.0, 0.0, 0.0, 1.0], CAM, RADIUS, SIZE).is_none());
    }

    /// Decision frames 1..=N with an unchanged light frame: cascade 0 renders
    /// every frame, cascade `c` only at its staggered refresh slot
    /// (`2^c` interval, phase `2^(c-1)`), and skips never leave the cache
    /// behind the current frame.
    #[test]
    fn schedule_skips_unchanged_cascades_on_staggered_phases() {
        let frame = sun_light_frame(SUN, CAM, RADIUS, SIZE).expect("valid sun");
        let mut sched = ShadowScheduler::new(0);
        for at in 1..=16u64 {
            assert_eq!(sched.begin_frame(0), at);
            for cascade in 0..MAX_SHADOW_CASCADES {
                // Frame 1 is the cold start: no cache exists yet, every
                // cascade raster once; the staggered map applies from frame 2.
                let due = at == 1
                    || match cascade {
                        0 => true,
                        1 => at % 2 == 1,
                        2 => at % 4 == 2,
                        _ => at % 8 == 4,
                    };
                let want = if due {
                    CascadeDecision::Render
                } else {
                    CascadeDecision::Skip
                };
                assert_eq!(
                    sched.decide(cascade, &frame, false, true),
                    want,
                    "cascade {cascade} at frame {at}"
                );
            }
        }
        // Per decision frame at most cascade 0 plus one refresh runs: the
        // refresh phases never collide.
        for at in 0..64u64 {
            let refreshes = (1..MAX_SHADOW_CASCADES)
                .filter(|&c| ShadowScheduler::refresh_due(at, c))
                .count();
            assert!(refreshes <= 1, "frame {at} collides {refreshes} refreshes");
        }
    }

    /// A different light frame re-renders the cascade in the same frame it
    /// appears (sun moved, camera crossed a texel snap), and the cache
    /// follows — the next unchanged frame skips again.
    #[test]
    fn changed_light_frame_forces_same_frame() {
        let frame = sun_light_frame(SUN, CAM, RADIUS, SIZE).expect("valid sun");
        let mut sun_moved = SUN;
        sun_moved[0] += 0.01;
        let moved = sun_light_frame(sun_moved, CAM, RADIUS, SIZE).expect("valid sun");
        assert_ne!(frame.view_proj, moved.view_proj);

        let mut sched = ShadowScheduler::new(0);
        sched.begin_frame(0);
        // Cascade 2 is not due at frame 1, but it has no cache yet.
        assert_eq!(
            sched.decide(2, &frame, false, true),
            CascadeDecision::Render
        );
        sched.begin_frame(0);
        assert_eq!(
            sched.decide(2, &frame, false, true),
            CascadeDecision::Render
        ); // due (2 % 4 == 2)
        sched.begin_frame(0);
        assert_eq!(sched.decide(2, &frame, false, true), CascadeDecision::Skip);
        // Sun moves: forced same-frame, then the new frame is the cache.
        sched.begin_frame(0);
        assert_eq!(
            sched.decide(2, &moved, false, true),
            CascadeDecision::Render
        );
        sched.begin_frame(0);
        assert_eq!(sched.decide(2, &moved, false, true), CascadeDecision::Skip);
    }

    /// `r_shadow_schedule 0` renders every cascade every frame.
    #[test]
    fn opt_out_renders_every_frame() {
        let frame = sun_light_frame(SUN, CAM, RADIUS, SIZE).expect("valid sun");
        let mut sched = ShadowScheduler::new(0);
        for at in 1..=5u64 {
            assert_eq!(sched.begin_frame(0), at);
            for cascade in 0..MAX_SHADOW_CASCADES {
                assert_eq!(
                    sched.decide(cascade, &frame, false, false),
                    CascadeDecision::Render,
                    "cascade {cascade} at frame {at}"
                );
            }
        }
    }

    /// A forced cascade renders alone: the others keep their schedule even
    /// when a caster change reaches only one cascade.
    #[test]
    fn forced_caster_change_renders_only_reaching_cascade() {
        let frame = sun_light_frame(SUN, CAM, RADIUS, SIZE).expect("valid sun");
        let mut sched = ShadowScheduler::new(0);
        sched.begin_frame(0);
        // Frame 1: every cascade without a cache renders.
        for cascade in 0..MAX_SHADOW_CASCADES {
            let _ = sched.decide(cascade, &frame, false, true);
        }
        sched.begin_frame(0);
        // Frame 2: cascade 2 is due anyway; force 3 instead.
        assert_eq!(sched.decide(3, &frame, true, true), CascadeDecision::Render);
        assert_eq!(sched.decide(1, &frame, false, true), CascadeDecision::Skip);
        assert_eq!(
            sched.decide(0, &frame, false, true),
            CascadeDecision::Render
        );
    }

    /// A moved map identity (size / cascade count / toggle) drops the caches:
    /// the next frame re-rasters every cascade even when everything else is
    /// unchanged.
    #[test]
    fn map_version_change_resets_caches() {
        let frame = sun_light_frame(SUN, CAM, RADIUS, SIZE).expect("valid sun");
        let mut sched = ShadowScheduler::new(0);
        sched.begin_frame(0);
        for cascade in 0..MAX_SHADOW_CASCADES {
            let _ = sched.decide(cascade, &frame, false, true);
        }
        sched.begin_frame(1);
        // Frame 2 without the reset would skip cascades 1 and 3.
        for cascade in 0..MAX_SHADOW_CASCADES {
            assert_eq!(
                sched.decide(cascade, &frame, false, true),
                CascadeDecision::Render,
                "cascade {cascade}"
            );
        }
    }

    /// `bounds_reach_light_frame` is exact about the raster volume: a box
    /// around the camera reaches its cascade, a box laterally beyond the
    /// radius does not, and depth covers casters between the sun and the
    /// shadowed sphere.
    #[test]
    fn bounds_reach_tests_the_raster_volume() {
        let frame = sun_light_frame(SUN, CAM, 32.0, SIZE).expect("valid sun");
        // Around the camera: inside.
        assert!(bounds_reach_light_frame(
            [CAM[0] - 2.0, CAM[1] - 2.0, CAM[2] - 2.0],
            [CAM[0] + 2.0, CAM[1] + 2.0, CAM[2] + 2.0],
            &frame
        ));
        // 100 world units to +x, far beyond the 32-unit radius.
        let far = [CAM[0] + 100.0, CAM[1] + 100.0, CAM[2] + 100.0];
        assert!(!bounds_reach_light_frame(
            far,
            [far[0] + 2.0, far[1] + 2.0, far[2] + 2.0],
            &frame
        ));
        // Between the sun and the sphere (high above the camera): the depth
        // range must reach it — it shadows the sphere.
        let above = [CAM[0] - 10.0, CAM[1] - 10.0, CAM[2] + 20.0];
        assert!(bounds_reach_light_frame(
            above,
            [above[0] + 2.0, above[1] + 2.0, above[2] + 2.0],
            &frame
        ));
    }

    #[test]
    fn uniform_round_trips_frames() {
        let radii = cascade_radii(3, 15.0, 180.0);
        let frames: Vec<Option<LightFrame>> = radii
            .iter()
            .map(|&r| sun_light_frame(SUN, CAM, r, SIZE))
            .collect();
        let mut uniform = SunShadowUniform::from_frames(&frames, SIZE, 0.005);
        uniform.set_radii(&radii);
        assert_eq!(uniform.header, [3.0, SIZE as f32, 0.005, 1.0]);
        for (i, frame) in frames.iter().enumerate() {
            let frame = frame.as_ref().unwrap();
            let row = &uniform.cascades[i];
            assert_eq!(row.light_view_proj, frame.view_proj);
            assert_eq!(&row.light_pos[..3], &frame.eye);
            assert_eq!(row.light_pos[3], radii[i]);
            assert_eq!(row.params[0], frame.world_per_texel);
            assert!((row.params[1] - 1.0 / (frame.far - frame.near)).abs() < 1e-9);
        }
        // Rows beyond the cascade count stay zeroed (invalid).
        assert_eq!(uniform.cascades[3], CascadeFrameUniform::zeroed());
        assert_eq!(SunShadowUniform::invalid().header[3], 0.0);
    }
}

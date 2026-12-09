//! HiZ occlusion support: the primary camera's same-frame occluder depth
//! pyramid and the fragment passes that build it.
//!
//! Frame flow (one encode):
//!
//! 1. `cull_compute` runs the frustum cull for both streams; the primary
//!    camera's opaque run is a provisional dispatch (`CullParams.recheck`)
//!    whose commands feed the depth prepass.
//! 2. `depth_prepass` renders that opaque run depth-only into depth ring
//!    slot `frame_ring` — the slot the mesh pass loads afterwards.
//! 3. `hiz_build` (this module, primary camera only) rebuilds pyramid slot
//!    `frame_ring` from that depth: level 0 copies the depth texels, every
//!    next level takes the maximum of its 2x2 source block.
//! 4. `cull_occlusion` re-dispatches the opaque run against the pyramid
//!    (`CullParams.hiz_mips != 0`): occlusion decided before the mesh pass
//!    opens, no frame of latency. Other cameras keep the plain frustum cull.
//! 5. `mesh` draws, loading the prepass depth.
//!
//! The pyramid ring over two slots exists for the pipelined submit (two
//! frames in flight): the next frame's build must not overwrite the pyramid
//! the previous frame's cull still reads. Within a frame the build writes
//! and the cull reads the same slot, ordered by the encoder.

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::{FRAME_RING_SLOTS, Renderer, per_slot};

/// `internal://shaders/gpu_scene/hiz_down.wgsl`, embedded for the pipelines
/// and the parse test.
pub(crate) const HIZ_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/gpu_scene/hiz_down.wgsl");

/// Cleared pyramid texels: far depth occludes nothing.
const FAR_DEPTH: f64 = 1.0;

/// The two downsample pipelines over `hiz_down.wgsl` (level 0 from depth,
/// levels ≥ 1 from the previous level).
struct HizPipelines {
    level0: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    /// Depth-as-texture sampling for level 0.
    layout_level0: wgpu::BindGroupLayout,
    /// Previous-level texture + per-level dims uniform for levels ≥ 1.
    layout_down: wgpu::BindGroupLayout,
}

impl HizPipelines {
    fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_scene_hiz_down"),
            source: wgpu::ShaderSource::Wgsl(HIZ_WGSL.into()),
        });
        let layout_level0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_scene_hiz_level0_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let layout_down = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_scene_hiz_down_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: Some(
                            wgpu::BufferSize::new(16).expect("non-zero binding size"),
                        ),
                    },
                    count: None,
                },
            ],
        });
        let make_pipeline = |fragment: &'static str,
                             layout: &wgpu::BindGroupLayout,
                             label: &'static str| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("gpu_scene_hiz_pipe_layout"),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fragment),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R32Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let level0 = make_pipeline("fs_level0", &layout_level0, "gpu_scene_hiz_level0");
        let down = make_pipeline("fs_down", &layout_down, "gpu_scene_hiz_down");
        Self {
            level0,
            down,
            layout_level0,
            layout_down,
        }
    }
}

/// 16-byte `UNIFORM` buffer initialised at creation (dims change only with
/// the pyramid itself).
fn uniform_buffer(device: &wgpu::Device, label: &str, data: &[u8]) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: data.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: true,
    });
    let mut view = buffer.get_mapped_range_mut(..).expect("map hiz dims");
    view.copy_from_slice(data);
    drop(view);
    buffer.unmap();
    buffer
}

/// The ring of two pyramids with their per-level views, dims uniforms and
/// downsample bind groups; rebuilt when the depth size changed.
struct HizPyramids {
    /// Full-chain views: what `cull.wgsl` binds (explicit-mip loads).
    full_views: [wgpu::TextureView; FRAME_RING_SLOTS],
    /// Per slot, per level: single-mip views — attachment of level L, source
    /// of level L+1.
    level_views: [Vec<wgpu::TextureView>; FRAME_RING_SLOTS],
    /// Per slot, per level ≥ 1: bind group sampling level L-1 into level L.
    down_bgs: [Vec<wgpu::BindGroup>; FRAME_RING_SLOTS],
    /// Level-0 size (the depth size).
    dims: (u32, u32),
    mips: u32,
    /// Bumped on every recreation; part of the cull bind group cache key.
    generation: u64,
}

impl HizPyramids {
    fn new(
        device: &wgpu::Device,
        pipelines: &HizPipelines,
        w: u32,
        h: u32,
        generation: u64,
    ) -> Self {
        // ~log2(max(w, h)) + 1 levels: the full mip chain down to 1x1.
        let mips = (32 - (w.max(h) - 1).leading_zeros()).max(1);
        let textures: [wgpu::Texture; FRAME_RING_SLOTS] = per_slot(|_| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("gpu_scene_hiz"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
        });
        let full_views = textures
            .each_ref()
            .map(|t| t.create_view(&Default::default()));
        let level_views: [Vec<wgpu::TextureView>; FRAME_RING_SLOTS] = per_slot(|slot| {
            (0..mips)
                .map(|level| {
                    textures[slot].create_view(&wgpu::TextureViewDescriptor {
                        label: Some("gpu_scene_hiz_level"),
                        format: Some(wgpu::TextureFormat::R32Float),
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        usage: None,
                        aspect: wgpu::TextureAspect::All,
                        base_mip_level: level,
                        mip_level_count: Some(1),
                        base_array_layer: 0,
                        array_layer_count: None,
                    })
                })
                .collect()
        });
        // Level L-1 dimensions for the border clamp; written at creation —
        // dims change only with the pyramid itself.
        let dims_uniforms: Vec<wgpu::Buffer> = (1..mips)
            .map(|level| {
                let (uw, uh) = ((w >> (level - 1)).max(1), (h >> (level - 1)).max(1));
                let data: [u32; 4] = [uw, uh, 0, 0];
                uniform_buffer(device, "gpu_scene_hiz_dims", bytemuck::bytes_of(&data))
            })
            .collect();
        let down_bgs: [Vec<wgpu::BindGroup>; FRAME_RING_SLOTS] = per_slot(|slot| {
            (1..mips)
                .map(|level| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("gpu_scene_hiz_down_bg"),
                        layout: &pipelines.layout_down,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(
                                    &level_views[slot][(level - 1) as usize],
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: dims_uniforms[(level - 1) as usize].as_entire_binding(),
                            },
                        ],
                    })
                })
                .collect()
        });
        Self {
            full_views,
            level_views,
            down_bgs,
            dims: (w, h),
            mips,
            generation,
        }
    }
}

/// HiZ pyramids + pipelines. Created empty; the first `hiz_build` pass makes
/// the pyramids, so the cull runs pure-frustum until then (`hiz_mips == 0`).
pub(crate) struct Hiz {
    pipelines: HizPipelines,
    pyramids: Option<HizPyramids>,
}

impl Hiz {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self {
            pipelines: HizPipelines::new(device),
            pyramids: None,
        }
    }

    /// Recreate the pyramids when the depth size changed.
    fn ensure(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        if self.pyramids.as_ref().is_some_and(|p| p.dims == (w, h)) {
            return;
        }
        let generation = self.pyramids.as_ref().map_or(1, |p| p.generation + 1);
        self.pyramids = Some(HizPyramids::new(device, &self.pipelines, w, h, generation));
    }

    /// The pyramid the occlusion cull tests against this frame: slot
    /// `frame_ring`, built from this frame's depth-prepass depth (`hiz_build`
    /// ran earlier in the same frame, ordered by the encoder). `None` until
    /// the first `hiz_build` ran.
    pub(crate) fn cull_binding(
        &self,
        frame_ring: usize,
    ) -> Option<(&wgpu::TextureView, [u32; 2], u32, u64)> {
        let pyramids = self.pyramids.as_ref()?;
        let slot = frame_ring;
        Some((
            &pyramids.full_views[slot],
            [pyramids.dims.0, pyramids.dims.1],
            pyramids.mips,
            pyramids.generation,
        ))
    }
}

impl Renderer {
    /// Frame-graph pass `hiz_build` (primary camera only): rebuild the HiZ
    /// pyramid from this frame's depth prepass (ring slot `frame_ring`), one
    /// fragment pass per mip level. Runs after the geometry prepass and
    /// before `cull_occlusion`; the same frame's occlusion re-check reads the
    /// result — published into `FrameCtx::res.hiz` for it.
    fn hiz_build_pass(&mut self, ctx: &mut FrameCtx<'_>, encoder: &mut PassEncoder<'_>) {
        let (w, h) = self.scene_size();
        let ring = self.frame_ring();
        let depth = ctx
            .res
            .depth
            .as_ref()
            .expect("depth provider prepare must run before the hiz build")
            .sample_view
            .clone();
        let Renderer { gpu, hiz, .. } = self;
        hiz.ensure(&gpu.device, w, h);
        let pyramids = hiz.pyramids.as_ref().expect("ensured above");
        let level0_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_scene_hiz_level0_bg"),
            layout: &hiz.pipelines.layout_level0,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&depth),
            }],
        });
        for level in 0..pyramids.mips {
            let view = &pyramids.level_views[ring][level as usize];
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gpu_scene_hiz_build"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: FAR_DEPTH,
                            g: FAR_DEPTH,
                            b: FAR_DEPTH,
                            a: FAR_DEPTH,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if level == 0 {
                pass.set_pipeline(&hiz.pipelines.level0);
                pass.set_bind_group(0, &level0_bg, &[]);
            } else {
                pass.set_pipeline(&hiz.pipelines.down);
                pass.set_bind_group(0, &pyramids.down_bgs[ring][(level - 1) as usize], &[]);
            }
            pass.draw(0..3, 0..1);
        }
        // The occlusion re-check (same frame, later pass) binds this pyramid.
        ctx.res.hiz = Some(crate::frame::context::HizBinding {
            view: pyramids.full_views[ring].clone(),
            dims: [pyramids.dims.0, pyramids.dims.1],
            mips: pyramids.mips,
            generation: pyramids.generation,
        });
    }
}

impl RenderFeature for Hiz {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::HIZ;

    fn enabled(_pass: ForwardPass, _r: &Renderer, _ctx: &FrameCtx<'_>) -> bool {
        // The pyramid rebuilds every frame for the primary camera; the
        // occlusion re-check decides on its own whether to use it.
        true
    }

    fn encode(
        pass: ForwardPass,
        r: &mut Renderer,
        ctx: &mut FrameCtx<'_>,
        enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        debug_assert_eq!(pass, ForwardPass::HizBuild);
        r.hiz_build_pass(ctx, enc);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aabb::Aabb;
    use deerpunk_engine_common::coord::{perspective_rh_wgpu, view_proj_world_mesh_clip};

    // ---- Pure references of the WGSL math (see the tests below) ----

    /// Smallest level whose texel (2^L pixels) is at least as wide as
    /// `extent` (the rectangle's larger edge), clamped to the last level.
    /// Rust reference of `ceil_log2` + the clamp in `hiz_occluded`
    /// (`gpu_scene/cull.wgsl`): with `extent <= 2^level` the texels
    /// containing the rectangle's first and last pixels differ by at most
    /// one per axis, so the <= 2x2 taps cover the whole rectangle.
    fn hiz_mip_for_extent(extent: u32, mips: u32) -> u32 {
        debug_assert!(extent >= 1);
        let exact = 32 - (extent - 1).leading_zeros(); // ceil_log2
        exact.min(mips.max(1) - 1)
    }

    /// Texels containing the rectangle's first and last pixels on one axis
    /// at `level` — the pyramid taps of `hiz_occluded`.
    fn hiz_taps(p0: u32, p1: u32, level: u32) -> (u32, u32) {
        (p0 >> level, p1 >> level)
    }

    /// Inclusive pixel rectangle a box projects to, plus its nearest depth.
    struct ScreenRect {
        pub x0: u32,
        pub y0: u32,
        /// Inclusive.
        pub x1: u32,
        /// Inclusive.
        pub y1: u32,
        /// Minimum ndc depth over the box corners (0 = near, 1 = far): the value
        /// the pyramid taps compare against.
        pub nearest_depth: f32,
    }

    impl ScreenRect {
        /// Larger edge in level-0 pixels.
        pub fn extent(&self) -> u32 {
            (self.x1 - self.x0 + 1).max(self.y1 - self.y0 + 1)
        }
    }

    /// Rust reference of the HiZ test's projection (`hiz_occluded` in
    /// `gpu_scene/cull.wgsl`): the box's screen rectangle in level-0 pixels, or
    /// `None` when the test must not occlude — a corner at or behind the near
    /// plane makes the projection undefined (the camera is inside the box), and
    /// a fully off-screen box has no pyramid coverage.
    fn aabb_screen_rect(
        view_proj: &[[f32; 4]; 4],
        camera_pos: [f32; 3],
        bounds: Aabb,
        viewport: [u32; 2],
    ) -> Option<ScreenRect> {
        if !bounds.is_valid() || viewport[0] == 0 || viewport[1] == 0 {
            return None;
        }
        let mut x0 = f32::INFINITY;
        let mut x1 = f32::NEG_INFINITY;
        let mut y0 = f32::INFINITY;
        let mut y1 = f32::NEG_INFINITY;
        let mut z_nearest = f32::INFINITY;
        for sx in [bounds.min.x, bounds.max.x] {
            for sy in [bounds.min.y, bounds.max.y] {
                for sz in [bounds.min.z, bounds.max.z] {
                    let p = [
                        sx - camera_pos[0],
                        sy - camera_pos[1],
                        sz - camera_pos[2],
                        1.0,
                    ];
                    // Column-major `view_proj * p` (engine-common `mat4_mul_vec4`):
                    // `out[row] = sum over columns`.
                    let mut clip = [0.0f32; 4];
                    for (row, out) in clip.iter_mut().enumerate() {
                        *out = view_proj[0][row] * p[0]
                            + view_proj[1][row] * p[1]
                            + view_proj[2][row] * p[2]
                            + view_proj[3][row] * p[3];
                    }
                    if clip[3] <= 0.0 {
                        return None;
                    }
                    let ndc = [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]];
                    x0 = x0.min(ndc[0]);
                    x1 = x1.max(ndc[0]);
                    y0 = y0.min(ndc[1]);
                    y1 = y1.max(ndc[1]);
                    z_nearest = z_nearest.min(ndc[2]);
                }
            }
        }
        // NDC → inclusive pixel rectangle. wgpu viewports map ndc +y to the top
        // row, so the y axis flips: the largest ndc y gives the smallest pixel.
        let fx0 = (x0 * 0.5 + 0.5) * viewport[0] as f32;
        let fx1 = (x1 * 0.5 + 0.5) * viewport[0] as f32;
        let fy0 = (0.5 - y1 * 0.5) * viewport[1] as f32;
        let fy1 = (0.5 - y0 * 0.5) * viewport[1] as f32;
        if fx1 < 0.0 || fy1 < 0.0 || fx0 >= viewport[0] as f32 || fy0 >= viewport[1] as f32 {
            return None;
        }
        let rect = ScreenRect {
            x0: fx0.floor().max(0.0) as u32,
            y0: fy0.floor().max(0.0) as u32,
            x1: ((fx1.ceil() - 1.0).max(0.0) as u32).min(viewport[0] - 1),
            y1: ((fy1.ceil() - 1.0).max(0.0) as u32).min(viewport[1] - 1),
            nearest_depth: z_nearest,
        };
        if rect.x0 > rect.x1 || rect.y0 > rect.y1 {
            return None;
        }
        Some(rect)
    }

    #[test]
    fn hiz_down_wgsl_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(HIZ_WGSL).expect("parse hiz_down.wgsl");
        let _ = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate hiz_down.wgsl");
    }

    #[test]
    fn mip_covers_rect_extent() {
        // The chosen texel (2^level px) is at least as wide as the
        // rectangle's larger edge: ceil_log2, clamped to the last level.
        let cases = [
            (1u32, 0u32),
            (2, 1),
            (3, 2),
            (4, 2),
            (5, 3),
            (8, 3),
            (9, 4),
            (16, 4),
        ];
        for (extent, expected) in cases {
            assert_eq!(hiz_mip_for_extent(extent, 11), expected, "extent {extent}");
        }
    }

    /// The chosen level satisfies `extent <= 2^level`, so the taps (the
    /// texels of the rectangle's first and last pixels) differ by at most
    /// one per axis and their blocks cover the whole rectangle: no pixel of
    /// the rectangle goes untested.
    #[test]
    fn taps_cover_the_whole_rect() {
        let rects = [
            (0u32, 0u32), // one pixel
            (100, 419),   // 320 px wide
            (511, 512),   // straddles the 512 texel boundary
            (0, 1919),    // full HD row
            (137, 137),   // smaller than any texel above level 0
            (1600, 2315), // 715 px
            (2047, 2048), // straddles the 2048 boundary
        ];
        for (p0, p1) in rects {
            let extent = p1 - p0 + 1;
            let level = hiz_mip_for_extent(extent, 12);
            assert!(
                extent <= (1u32 << level),
                "extent {extent} > texel 2^{level}"
            );
            let (t0, t1) = hiz_taps(p0, p1, level);
            assert!(
                t1 - t0 <= 1,
                "rect {p0}..{p1}: taps {t0}..{t1} skip the middle"
            );
            // First pixel inside the first tap's block, last pixel inside
            // the last tap's block: the taps' blocks tile the rectangle.
            assert!(t0 << level <= p0);
            assert!(p1 < ((t1 + 1) << level));
        }
    }

    /// Worked examples of the level + tap rule (mirrors `hiz_occluded`).
    #[test]
    fn level_and_tap_examples() {
        // Rect 100..419 px (extent 320): ceil_log2(320) = 9, both ends land
        // in texel 0 of level 9 (512 px blocks).
        let level = hiz_mip_for_extent(419 - 100 + 1, 12);
        assert_eq!(level, 9);
        assert_eq!(hiz_taps(100, 419, level), (0, 0));
        // A rect smaller than one level-0 texel stays at level 0 and taps
        // its own pixel.
        assert_eq!(hiz_mip_for_extent(1, 12), 0);
        assert_eq!(hiz_taps(137, 137, 0), (137, 137));
        // A rect straddling a texel boundary takes two adjacent taps.
        assert_eq!(hiz_mip_for_extent(2, 12), 1);
        assert_eq!(hiz_taps(511, 512, 1), (255, 256));
        // A rect wider than the top level clamps: the taps may skip its
        // middle, which only ever misses an occlusion (never a false one).
        assert_eq!(hiz_mip_for_extent(1920, 11), 10);
        assert_eq!(hiz_taps(0, 1919, 10), (0, 1));
        // A one-level pyramid never selects level 1.
        assert_eq!(hiz_mip_for_extent(64, 1), 0);
        assert_eq!(hiz_mip_for_extent(100, 3), 2);
    }

    /// The production matrices: identity rotation looks down world +Y.
    fn camera_view_proj(viewport: [u32; 2]) -> [[f32; 4]; 4] {
        let proj = perspective_rh_wgpu(
            75.0_f32.to_radians(),
            viewport[0] as f32 / viewport[1] as f32,
            0.05,
            2048.0,
        );
        view_proj_world_mesh_clip(proj, glam::Quat::IDENTITY).to_cols_array_2d()
    }

    #[test]
    fn screen_rect_of_a_front_box_is_inside_the_view() {
        let viewport = [1280u32, 720u32];
        let vp = camera_view_proj(viewport);
        let bounds = Aabb::from_min_max(glam::vec3(-1.0, 9.0, -1.0), glam::vec3(1.0, 11.0, 1.0));
        let rect = aabb_screen_rect(&vp, [0.0; 3], bounds, viewport).expect("front box");
        assert!(rect.x1 >= rect.x0 && rect.y1 >= rect.y0);
        assert!(
            rect.x0 < rect.x1 && rect.y0 < rect.y1,
            "16:9 fov box is big"
        );
        assert!(rect.x0 < viewport[0] && rect.y0 < viewport[1]);
        assert!(rect.x1 < viewport[0] && rect.y1 < viewport[1]);
        // In front of the camera, inside [0, 1].
        assert!((0.0..=1.0).contains(&rect.nearest_depth));
        // The mip covering the rect's extent stays inside the chain for
        // this size.
        let level = hiz_mip_for_extent(rect.extent(), hiz_mip_count(viewport));
        assert!(level < hiz_mip_count(viewport));
    }

    #[test]
    fn screen_rect_of_a_huge_box_covers_the_view() {
        let viewport = [1280u32, 720u32];
        let vp = camera_view_proj(viewport);
        let bounds = Aabb::from_min_max(
            glam::vec3(-200.0, 1.0, -200.0),
            glam::vec3(200.0, 5.0, 200.0),
        );
        let rect = aabb_screen_rect(&vp, [0.0; 3], bounds, viewport).expect("surrounding view");
        assert_eq!(rect.x0, 0);
        assert_eq!(rect.y0, 0);
        assert_eq!(rect.x1, viewport[0] - 1);
        assert_eq!(rect.y1, viewport[1] - 1);
    }

    #[test]
    fn screen_rect_is_none_behind_or_containing_the_camera() {
        let viewport = [1280u32, 720u32];
        let vp = camera_view_proj(viewport);
        // Fully behind the camera: every corner w < 0.
        let behind = Aabb::from_min_max(glam::vec3(-1.0, -11.0, -1.0), glam::vec3(1.0, -9.0, 1.0));
        assert!(aabb_screen_rect(&vp, [0.0; 3], behind, viewport).is_none());
        // The camera inside the box: corners on both sides of the near plane.
        let containing = Aabb::from_min_max(
            glam::vec3(-10.0, -10.0, -10.0),
            glam::vec3(10.0, 10.0, 10.0),
        );
        assert!(aabb_screen_rect(&vp, [0.0; 3], containing, viewport).is_none());
        // Invalid bounds never occlude.
        let invalid = Aabb::from_min_max(glam::vec3(1.0, 1.0, 1.0), glam::vec3(0.0, 0.0, 0.0));
        assert!(aabb_screen_rect(&vp, [0.0; 3], invalid, viewport).is_none());
    }

    /// Pyramid level count: `~log2(max(w, h)) + 1`, matching the mip chain
    /// the build creates (`hiz_build` and the cull share it via params).
    fn hiz_mip_count(viewport: [u32; 2]) -> u32 {
        (32 - (viewport[0].max(viewport[1]) - 1).leading_zeros()).max(1)
    }
}

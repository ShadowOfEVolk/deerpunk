//! HiZ occlusion support: the primary camera's depth pyramid of the previous
//! frame and the fragment passes that build it.
//!
//! Frame flow (one encode):
//!
//! 1. `cull_compute` runs the cull with binding 5 = pyramid ring slot
//!    `frame_ring ^ 1` — the pyramid built from the depth of the frame
//!    before it (one-frame latency, like the query occlusion it replaced).
//!    `CullParams.hiz_mips == 0` gates the test off for the other cameras
//!    and until the first pyramid exists.
//! 2. `mesh` renders into depth ring slot `frame_ring`.
//! 3. `hiz_build` (this module, primary camera only) rebuilds pyramid ring
//!    slot `frame_ring` from that depth: level 0 copies the depth texels,
//!    every next level takes the dilated minimum of its 2x2 source block.
//!
//! Both sides ring over two slots, so a frame never samples depth it is
//! writing and never rewrites the pyramid the cull is reading.

use deerpunk_engine_common::frame::{frame_height, frame_width};

use crate::frame::context::FrameCtx;
use crate::renderer::Renderer;

/// `internal://shaders/gpu_scene/hiz_down.wgsl`, embedded for the pipelines
/// and the parse test.
pub(crate) const HIZ_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/gpu_scene/hiz_down.wgsl");

/// Cleared pyramid texels: far depth occludes nothing.
const FAR_DEPTH: f64 = 1.0;

/// Pyramid slot count: the cull reads slot `frame_ring ^ 1` while this
/// frame's build writes slot `frame_ring`.
const HIZ_RING_SLOTS: usize = 2;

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
    full_views: [wgpu::TextureView; HIZ_RING_SLOTS],
    /// Per slot, per level: single-mip views — attachment of level L, source
    /// of level L+1.
    level_views: [Vec<wgpu::TextureView>; HIZ_RING_SLOTS],
    /// Per slot, per level ≥ 1: bind group sampling level L-1 into level L.
    down_bgs: [Vec<wgpu::BindGroup>; HIZ_RING_SLOTS],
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
        let textures: [wgpu::Texture; HIZ_RING_SLOTS] = [0; HIZ_RING_SLOTS].map(|_| {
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
        let level_views: [Vec<wgpu::TextureView>; HIZ_RING_SLOTS] =
            [0; HIZ_RING_SLOTS].map(|slot| {
                (0..mips)
                    .map(|level| {
                        textures[slot as usize].create_view(&wgpu::TextureViewDescriptor {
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
        let down_bgs: [Vec<wgpu::BindGroup>; HIZ_RING_SLOTS] = [0; HIZ_RING_SLOTS].map(|slot| {
            (1..mips)
                .map(|level| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("gpu_scene_hiz_down_bg"),
                        layout: &pipelines.layout_down,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(
                                    &level_views[slot as usize][(level - 1) as usize],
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

    /// The pyramid the cull tests against this frame: slot `frame_ring ^ 1`,
    /// built from the depth of the frame before it. `None` until the first
    /// `hiz_build` ran.
    pub(crate) fn cull_binding(
        &self,
        frame_ring: usize,
    ) -> Option<(&wgpu::TextureView, [u32; 2], u32, u64)> {
        let pyramids = self.pyramids.as_ref()?;
        let slot = frame_ring ^ 1;
        Some((
            &pyramids.full_views[slot],
            [pyramids.dims.0, pyramids.dims.1],
            pyramids.mips,
            pyramids.generation,
        ))
    }
}

impl Renderer {
    /// Rebuild the primary camera's HiZ pyramid from this frame's depth
    /// (ring slot `frame_ring`), one fragment pass per mip level. Runs after
    /// the mesh pass; the cull of the next frame reads the result.
    pub(crate) fn pass_hiz_build(
        &mut self,
        ctx: &mut FrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if !ctx.primary {
            return;
        }
        let w = frame_width().max(1);
        let h = frame_height().max(1);
        let target = ctx.snapshot.depth.target;
        // Current depth slot: what this frame's mesh pass just wrote.
        self.ensure_depth(target, w, h);
        let ring = (self.frame_uniform_ring as usize) & 1;
        let Renderer {
            gpu,
            hiz,
            depth_pool,
            ..
        } = self;
        hiz.ensure(&gpu.device, w, h);
        let pyramids = hiz.pyramids.as_ref().expect("ensured above");
        let depth = &depth_pool.get(&target).expect("ensured above").slots[ring].sample_view;
        let level0_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_scene_hiz_level0_bg"),
            layout: &hiz.pipelines.layout_level0,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(depth),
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aabb::Aabb;
    use deerpunk_engine_common::coord::{perspective_rh_wgpu, view_proj_world_mesh_clip};

    // ---- Pure references of the WGSL math (see the tests below) ----

    /// Largest pyramid level whose texel (2^L pixels) still fits at least
    /// twice into an `extent` of level-0 pixels, clamped to the last level.
    /// Rust reference of `hiz_level` in `gpu_scene/cull.wgsl`: two texels
    /// then fit into the rectangle's smaller edge, so the block-aligned
    /// fully-inside region is never empty and its corner texels bound it.
    fn hiz_mip_for_extent(extent: u32, mips: u32) -> u32 {
        let mut level = 0u32;
        while level + 1 < mips.max(1) && (2u32 << (level + 1)) <= extent {
            level += 1;
        }
        level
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
        /// Largest edge in level-0 pixels.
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

    /// The cull's hysteresis rule: a slot keeps drawing on the first consecutive
    /// "occluded" verdict and drops on the second; any non-occluded frame shows
    /// it again. `prev_occluded` mirrors `hiz_state[slot]` (1 = the previous
    /// frame's test said occluded). The one-frame-latency pyramid makes a single
    /// occluded verdict unreliable at silhouette edges — two in a row are.
    fn hiz_hysteresis_hides(prev_occluded: bool, occluded: bool) -> bool {
        occluded && prev_occluded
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
        // The chosen texel (2^level px) fits at least twice into the extent,
        // so the block-aligned fully-inside region of a rectangle with that
        // smaller edge is never empty and its corner texels bound it.
        let cases = [
            (1u32, 0u32),
            (2, 0),
            (3, 0),
            (4, 1),
            (5, 1),
            (8, 2),
            (9, 2),
            (16, 3),
        ];
        for (extent, expected) in cases {
            assert_eq!(hiz_mip_for_extent(extent, 11), expected, "extent {extent}");
        }
        // A rect wider than the chain clamps to the last level.
        assert_eq!(hiz_mip_for_extent(1920, 11), 9);
        assert_eq!(hiz_mip_for_extent(100, 3), 2);
        // A one-level pyramid never selects level 1.
        assert_eq!(hiz_mip_for_extent(64, 1), 0);
    }

    /// The inside-region corner texels lie fully within the rectangle: the
    /// guard against sampling third-party (nearer) geometry next to it.
    #[test]
    fn inside_taps_stay_within_the_rect() {
        let (x0, x1, level) = (1600u32, 2315u32, 6u32); // plateau case: 715 px wide
        let t = 1u32 << level;
        let k0 = (x0 + t - 1) / t;
        let k1 = (x1 + 1 - t) / t;
        assert!(
            k0 * t >= x0 && k0 * t + t <= x1 + 1,
            "first tap block inside"
        );
        assert!(
            k1 * t >= x0 && k1 * t + t <= x1 + 1,
            "last tap block inside"
        );
        assert!(k1 >= k0, "region never empty when two texels fit");
        // Smallest case: level 0 taps are the rectangle's own corner pixels.
        let k0 = (x0 + 1 - 1) / 1;
        let k1 = (x1 + 1 - 1) / 1;
        assert_eq!((k0, k1), (x0, x1));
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
        // The mip covering the rect's extent keeps a 2x2 window inside the
        // chain for this size.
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

    #[test]
    fn hysteresis_needs_two_consecutive_occluded_frames() {
        let mut prev = false;
        let mut draw = |occluded| {
            let hide = hiz_hysteresis_hides(prev, occluded);
            prev = occluded;
            !hide
        };
        // Visible until the first occluded verdict (still drawn).
        assert!(draw(false));
        assert!(draw(true), "first occluded frame keeps drawing");
        assert!(!draw(true), "second occluded frame hides");
        assert!(!draw(true), "stays hidden while occluded");
        // One non-occluded frame shows it again.
        assert!(draw(false));
        // And the rule restarts.
        assert!(draw(true));
        assert!(!draw(true));
    }

    /// Pyramid level count: `~log2(max(w, h)) + 1`, matching the mip chain
    /// the build creates (`hiz_build` and the cull share it via params).
    fn hiz_mip_count(viewport: [u32; 2]) -> u32 {
        (32 - (viewport[0].max(viewport[1]) - 1).leading_zeros()).max(1)
    }
}

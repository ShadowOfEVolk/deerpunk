//! Scene mesh pass: one render pass per stream (opaque, transparent), one
//! `multi_draw_indexed_indirect` per `CommandGroup`. The family selects the
//! pipeline and the per-slot binds: statics and skinned slots bind their
//! texture page, skinned slots also bind their palette, and terrain splats
//! bind their own material group instead of a texture page.

use std::collections::HashMap;

use bytemuck::Zeroable;
use deerpunk_engine_common::components::draw_fx::{
    BATCH_KEY_ADDITIVE, BATCH_KEY_BLENDED, BATCH_KEY_SHADER_MASK,
};
use deerpunk_engine_common::components::LightFlags;
use deerpunk_engine_common::material::{shader_meta::CullMode, ShaderId, VertexLayoutSpec};

use crate::asset_inventory::{AssetEntry, AssetKind, ASSET_ID_MESH};
use crate::bone_gpu::{GpuBoneBlock, GPU_BONE_BLOCK_SIZE};
use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::gpu_scene::{family_key, family_kind};
use crate::mesh_allocator::MESH_INDEX_SIZE;
use crate::mesh_vertex_pack;
use crate::render_graph::ForwardPass;
use crate::render_profile::lap_ms;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::features::gpu_cull::{
    ring_index, shadow_ring_index, shadow_view_slot_of, CommandGroup, CullHiz, CullParams,
    CAMERA_ARENAS, MAX_CAMERAS, PARAM_SLOT_OPAQUE, PARAM_SLOT_OPAQUE_RECHECK,
    PARAM_SLOT_TRANSPARENT, STREAM_OPAQUE, STREAM_TRANSPARENT,
};
use crate::renderer::features::shadow::{
    bounds_reach_light_frame, cascade_radii, sun_light_frame, CascadeDecision, LightFrame,
    SunShadowUniform, MAX_SHADOW_CASCADES,
};
use crate::renderer::{
    build_rgba_mipmap_chain, texture_mip_levels, GpuLight, GpuPointLight, LightsUniform, Renderer,
    ShadowMap, COLOR_TEX_FORMAT, DEPTH_FORMAT, FRAME_RING_SLOTS, MAX_POINT_LIGHTS, MAX_SPOT_LIGHTS,
    SHADOW_VIEW_SLOTS,
};
use crate::shader_registry::ShaderRegistry;
use crate::snapshot::PointLightDraw;

/// Face culling of a mesh pipeline: the `#@shader cull=` override where set,
/// otherwise the pass default — opaque culls back faces (transparent quads
/// spin and flip winding; culling halves them), transparent culls nothing.
fn resolve_mesh_cull(mode: CullMode, transparent: bool) -> Option<wgpu::Face> {
    match mode {
        CullMode::Auto => (!transparent).then_some(wgpu::Face::Back),
        CullMode::Back => Some(wgpu::Face::Back),
        CullMode::Front => Some(wgpu::Face::Front),
        CullMode::None => None,
    }
}

/// Which flavour of the shared mesh draw loop a pass runs: it selects the
/// pipeline family variant and the static family's group-0 bind group.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::renderer) enum MeshPassFlavour {
    /// Camera mesh pass with color + depth and full lighting binds.
    Color,
    /// Depth-only occluder prepass into the camera's depth (secondary
    /// cameras, or `r_gbuffer 0`).
    DepthPrepass,
    /// Geometry prepass of the primary camera (`r_gbuffer 1`): the same
    /// opaque stream into the camera's depth plus the two G-buffer colour
    /// targets. A shader's `DEERPUNK_GBUFFER` variant writes the targets;
    /// shaders without one keep the depth-only pipelines with the targets
    /// write-masked off.
    GeometryPrepass,
    /// Sun shadow caster pass into one cascade layer: depth-only pipelines of
    /// the `DEERPUNK_SHADOW_CASTER` shader variants, shadow group-0 binds,
    /// `cull: None` (thin two-sided geometry must cast).
    SunShadow,
}

/// Which of the draw plan's groups a mesh pass issues. The shadow caster
/// pass draws both streams (the cull writes every candidate, either stream,
/// into the shadow arena); the camera passes draw one stream run each.
#[derive(Clone, Copy)]
pub(in crate::renderer) enum PassGroups {
    Stream(u32),
    All,
}

/// What the pass binds per family beyond the pass-constant groups (group 2
/// lights; group 1 texture page for every non-terrain family).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FamilyBind {
    /// Shared group 0 (scene meta + view).
    Static,
    /// Palette's skinned group 0 (scene meta + bones + view).
    Skinned(u32),
    /// Shared group 0, the splat material's five textures at group 1.
    Terrain(u32),
}

impl FamilyBind {
    fn of(group: &CommandGroup) -> Self {
        match family_kind(group.family) {
            1 => Self::Skinned(family_key(group.family)),
            2 => Self::Terrain(family_key(group.family)),
            _ => Self::Static,
        }
    }

    /// Group pipeline key, including blend overrides for the same shader.
    /// Terrain uses the fixed splat pipeline.
    fn pipeline_key(
        self,
        shaders: &ShaderRegistry,
        shader_id: ShaderId,
        fx_blended: bool,
        fx_additive: bool,
    ) -> (u32, u32, bool, bool) {
        let transparent = shader_transparent(shaders, shader_id) || fx_blended;
        match self {
            Self::Static => (0, shader_id, transparent, fx_additive),
            Self::Skinned(_) => (1, shader_id, transparent, fx_additive),
            Self::Terrain(_) => (2, 0, false, false),
        }
    }
}

/// Transparent flag of a scene shader, as the pipeline cache keys it.
fn shader_transparent(shaders: &ShaderRegistry, shader_id: u32) -> bool {
    shaders
        .get(shader_id)
        .is_some_and(|def| def.mesh_transparent())
}

macro_rules! render_scope {
    ($label:literal) => {
        #[cfg(any(feature = "tracy", profiler_recorder))]
        let _render_profile =
            crate::profile_active().then(|| crate::gamelib_profile::zone_scope($label));
    };
}

/// `VertexLayoutSpec` → wgpu vertex attributes; shared by the material and
/// depth-only mesh pipelines (and the terrain splat pipeline).
pub(in crate::renderer) fn mesh_vertex_attributes(
    vertex_layout: &VertexLayoutSpec,
) -> Vec<wgpu::VertexAttribute> {
    vertex_layout
        .attrs
        .iter()
        .map(|a| wgpu::VertexAttribute {
            offset: a.offset as u64,
            format: mesh_vertex_pack::wgpu_vertex_format(a.ty),
            shader_location: a.location,
        })
        .collect()
}

fn snapshot_depth_load(ctx: &FrameCtx<'_>) -> wgpu::LoadOp<f32> {
    use deerpunk_engine_common::components::DepthLoad;

    match ctx.snapshot.depth.load {
        DepthLoad::Clear(v) => wgpu::LoadOp::Clear(v),
        DepthLoad::Load if ctx.res.material_camera_color.is_none() => wgpu::LoadOp::Load,
        // The depth scratch never carries state across material cameras.
        DepthLoad::Load | DepthLoad::None => wgpu::LoadOp::Clear(1.0),
    }
}

/// Colour attachments of the shared mesh draw loop.
pub(in crate::renderer) enum PassColor<'a> {
    /// Depth-only: the prepass flavours and the shadow casters.
    None,
    /// The camera's HDR target, loaded (the sky or the clear pass wrote it).
    Hdr(&'a wgpu::TextureView),
    /// The geometry prepass's two G-buffer targets, cleared to zero every
    /// frame — a zero normal marks "no G-buffer shader drew this pixel",
    /// which the screen-space passes fall back from.
    Gbuffer {
        normal: &'a wgpu::TextureView,
        albedo: &'a wgpu::TextureView,
        receiver: &'a wgpu::TextureView,
    },
}

fn begin_geometry_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    label: &'static str,
    color: &'a wgpu::TextureView,
    depth: &'a wgpu::TextureView,
    color_load: wgpu::LoadOp<wgpu::Color>,
    depth_load: wgpu::LoadOp<f32>,
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: color_load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(wgpu::Operations {
                load: depth_load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// Depth-only variant for the occlusion prepass: the camera's depth with the
/// camera's load semantics, no color attachments.
fn begin_depth_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    label: &'static str,
    depth: &'a wgpu::TextureView,
    depth_load: wgpu::LoadOp<f32>,
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(wgpu::Operations {
                load: depth_load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// Geometry-prepass variant: the camera's depth with the camera's load
/// semantics plus the two G-buffer targets, both cleared to zero (the
/// "nothing drew here" marker) and stored — the AO pass and the debug view
/// read them within the same frame.
fn begin_gbuffer_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    label: &'static str,
    normal: &'a wgpu::TextureView,
    albedo: &'a wgpu::TextureView,
    receiver: &'a wgpu::TextureView,
    depth: &'a wgpu::TextureView,
    depth_load: wgpu::LoadOp<f32>,
) -> wgpu::RenderPass<'a> {
    let gbuffer_ops = || wgpu::Operations {
        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
        store: wgpu::StoreOp::Store,
    };
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[
            Some(wgpu::RenderPassColorAttachment {
                view: normal,
                depth_slice: None,
                resolve_target: None,
                ops: gbuffer_ops(),
            }),
            Some(wgpu::RenderPassColorAttachment {
                view: albedo,
                depth_slice: None,
                resolve_target: None,
                ops: gbuffer_ops(),
            }),
            Some(wgpu::RenderPassColorAttachment {
                view: receiver,
                depth_slice: None,
                resolve_target: None,
                ops: gbuffer_ops(),
            }),
        ],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(wgpu::Operations {
                load: depth_load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// Number of colour outputs a `DEERPUNK_GBUFFER` fragment must declare
/// before the geometry prepass trusts it with the targets: the `GbufferOut`
/// struct of `internal://shaders/inc/gbuffer.wgsl` writes both.
const GBUFFER_TARGETS: u32 = 2;

/// Which prepass a camera runs: the primary camera's is the geometry pass
/// under `r_gbuffer 1`; every other camera — and the primary under
/// `r_gbuffer 0`, the A/B baseline — keeps the depth-only pass. Tested by
/// `prepass_flavour_follows_camera_and_cvar`.
pub(in crate::renderer) fn prepass_flavour(
    primary: bool,
    gbuffer_enabled: bool,
) -> MeshPassFlavour {
    if primary && gbuffer_enabled {
        MeshPassFlavour::GeometryPrepass
    } else {
        MeshPassFlavour::DepthPrepass
    }
}

/// Write masks of the geometry-prepass colour targets for a fragment that
/// declares `colour_outputs`: both targets fully writable from a G-buffer
/// variant, both inert otherwise (wgpu requires the attachments, not the
/// writes). Tested by `gbuffer_write_mask_follows_fragment_outputs`.
pub(in crate::renderer) fn gbuffer_write_mask(colour_outputs: u32) -> wgpu::ColorWrites {
    if colour_outputs >= GBUFFER_TARGETS {
        wgpu::ColorWrites::ALL
    } else {
        wgpu::ColorWrites::empty()
    }
}

/// Creates a render pipeline under a validation error scope. A failed build
/// returns `None` and logs once: wgpu still hands back a pipeline object on
/// a validation failure, but that object is invalid — storing it in a cache
/// makes `set_pipeline` error every frame instead of surfacing the cause.
fn create_pipeline_validated(
    device: &wgpu::Device,
    desc: &wgpu::RenderPipelineDescriptor<'_>,
) -> Option<wgpu::RenderPipeline> {
    let label = desc.label.unwrap_or_default();
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = device.create_render_pipeline(desc);
    // Creation-time validation errors are captured synchronously; the future
    // wgpu hands back is ready immediately.
    match pollster::block_on(guard.pop()) {
        Some(e) => {
            log::error!(
                "[renderer] pipeline '{label}' failed to build — draws needing it are skipped. {e}"
            );
            None
        }
        None => Some(pipeline),
    }
}

/// The geometry-prepass mesh pipeline: the same vertex stage, vertex buffer
/// layout and pipeline layout as the depth-only pipeline, the same occluder
/// bias — plus the two `GBUFFER_FORMAT` colour targets every pipeline of the
/// pass must declare. Unlike the depth-only pass, a pipeline here always
/// carries a fragment stage (`fragment_wgsl`, or an empty stub when `None`):
/// wgpu reads a pipeline's colour targets from its fragment state, so a
/// fragment-less pipeline could not join the two-attachment pass at all. A
/// free function so the device tests can build it without a full
/// [`crate::renderer::Renderer`]: the callers pass the renderer's pipeline
/// layout and wireframe flag.
///
/// Returns `None` when wgpu rejects the pipeline (see
/// [`create_pipeline_validated`]).
#[allow(clippy::too_many_arguments)]
pub(in crate::renderer) fn build_gbuffer_mesh_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    wireframe: bool,
    wgsl: &str,
    vertex_layout: &VertexLayoutSpec,
    fragment_wgsl: Option<&str>,
    colour_outputs: u32,
    cull_mode: Option<wgpu::Face>,
) -> Option<wgpu::RenderPipeline> {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("registry gbuffer mesh shader"),
        source: wgpu::ShaderSource::Wgsl(crate::gpu::specialize_texture_page_wgsl(device, wgsl)),
    });
    let vertex_buf_layout = wgpu::VertexBufferLayout {
        array_stride: vertex_layout.stride as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &mesh_vertex_attributes(vertex_layout),
    };
    let write_mask = gbuffer_write_mask(colour_outputs);
    let target = || wgpu::ColorTargetState {
        format: crate::renderer::GBUFFER_FORMAT,
        blend: None,
        write_mask,
    };
    let targets = [
        Some(target()),
        Some(target()),
        Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::R8Uint,
            blend: None,
            write_mask: if colour_outputs > GBUFFER_TARGETS {
                wgpu::ColorWrites::ALL
            } else {
                wgpu::ColorWrites::empty()
            },
        }),
    ];
    // The variant's or the discard fragment's own module; the stub keeps a
    // `discard`-less depth-only shader's zero fragment cost.
    let fragment_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("registry gbuffer mesh fragment"),
        source: wgpu::ShaderSource::Wgsl(crate::gpu::specialize_texture_page_wgsl(
            device,
            fragment_wgsl.unwrap_or(GBUFFER_STUB_FRAGMENT_WGSL),
        )),
    });
    let fragment = wgpu::FragmentState {
        module: &fragment_module,
        entry_point: Some("fs_main"),
        targets: &targets,
        compilation_options: wgpu::PipelineCompilationOptions::default(),
    };
    create_pipeline_validated(
        device,
        &wgpu::RenderPipelineDescriptor {
            label: Some("shader gbuffer mesh pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(vertex_buf_layout)],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(fragment),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode,
                polygon_mode: if wireframe {
                    wgpu::PolygonMode::Line
                } else {
                    wgpu::PolygonMode::Fill
                },
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: crate::renderer::DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                // Test invariant vertex positions without the Metal depth margin.
                bias: wgpu::DepthBiasState {
                    // constant: 8,
                    ..Default::default()
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        },
    )
}

/// Empty fragment stage for a geometry-prepass pipeline whose shader has no
/// G-buffer variant and no `discard` (the plain depth-only behaviour): the
/// pass's colour attachments must be declared, and this writes nothing.
pub(in crate::renderer) const GBUFFER_STUB_FRAGMENT_WGSL: &str = "@fragment fn fs_main() {}\n";

/// Per-pass counters shared by the static draw helpers (`r_speeds`).
pub(in crate::renderer) struct StaticDrawStats<'a> {
    bins: &'a mut HashMap<ShaderId, (u32, u64)>,
}

impl StaticDrawStats<'_> {
    pub(in crate::renderer) fn record(
        &mut self,
        ctx: &mut FrameCtx<'_>,
        shader_id: ShaderId,
        draws: u32,
        tris: u64,
    ) {
        if draws == 0 {
            return;
        }
        ctx.prof.mesh_stats.draws_submitted += draws;
        ctx.prof.mesh_stats.tris_drawn += tris;
        let bin = self.bins.entry(shader_id).or_insert((0, 0));
        bin.0 += draws;
        bin.1 += tris;
    }
}

fn distance_squared(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    dx * dx + dy * dy + dz * dz
}

/// Upload order for the frame's point lights into [`LightsUniform`]: the
/// forward shader has a fixed [`MAX_POINT_LIGHTS`] budget while extract order
/// is entity order (glTF node order for scene lights), so over budget the
/// nearest lights must win — sorted by squared camera distance, stable, with
/// larger range first on ties (a wider light covers more of the frame). Under
/// budget every light fits and extract order is kept. Appends the capped
/// index list to `out` (cleared first; callers reuse the vec across frames).
pub(crate) fn nearest_light_order(
    point_lights: &[PointLightDraw],
    camera_pos: [f32; 3],
    out: &mut Vec<u32>,
) {
    out.clear();
    out.extend(point_lights.iter().enumerate().filter_map(|(i, light)| {
        light
            .flags
            .contains(LightFlags::SURFACES)
            .then_some(i as u32)
    }));
    if out.len() <= MAX_POINT_LIGHTS {
        return;
    }
    out.sort_by(|&a, &b| {
        let (first, second) = (&point_lights[a as usize], &point_lights[b as usize]);
        distance_squared(first.position, camera_pos)
            .total_cmp(&distance_squared(second.position, camera_pos))
            .then_with(|| second.range.total_cmp(&first.range))
    });
    out.truncate(MAX_POINT_LIGHTS);
}

impl Renderer {
    /// GPU cull dispatches for this camera: one per non-empty stream run
    /// (opaque, then transparent), each into the camera's arena ring slot.
    /// Frustum-only — HiZ occlusion is the separate `pass_cull_occlusion`
    /// against this frame's depth-prepass pyramid (primary camera only). The
    /// command arena the mesh passes read is filled here, before any of them
    /// opens — the plan itself is built once per frame in `upload_prep`.
    /// Frame-graph pass `cull_compute` (camera phase, `cam_pass::MESH`):
    /// GPU cull dispatches for this camera, one per non-empty stream run
    /// (opaque, then transparent), each into the camera's arena ring slot.
    /// Frustum-only — HiZ occlusion is the separate `cull_occlusion` pass
    /// against this frame's depth-prepass pyramid (primary camera only). The
    /// command arena the mesh passes read is filled here, before any of them
    /// opens — the plan itself is built once per frame by the GPU-cull
    /// provider's `prepare`.
    fn cull_compute_pass(&mut self, ctx: &mut FrameCtx<'_>, encoder: &mut PassEncoder<'_>) {
        let geo_count = self.scene.persistent_geo_count() as u32;
        let plan = self.gpu_cull.plan();
        if geo_count == 0 || plan.groups().is_empty() {
            return;
        }
        let bases = [
            plan.run_base(STREAM_OPAQUE),
            plan.run_base(STREAM_TRANSPARENT),
        ];
        let arena_slot = ring_index(ctx.camera.min(MAX_CAMERAS - 1), self.frame_ring());
        // Exactly the matrix the mesh shaders clip with: the camera-rotation-only
        // mesh-clip form the snapshot carries (`MeshViewUniform.view_proj`).
        // `geo_count` is the dispatch's walk range and what `encode` sizes the
        // command arena against.
        let camera = CullParams {
            view_proj: ctx.snapshot.view_proj,
            camera_pos: ctx.snapshot.camera_pos,
            layer_mask: ctx.snapshot.layer_mask,
            geo_count,
            ..CullParams::zeroed()
        };
        let scene = &mut self.scene;
        let cull = &mut self.gpu_cull;
        for stream in [STREAM_OPAQUE, STREAM_TRANSPARENT] {
            let mut params = camera;
            params.stream = stream;
            params.group_base = bases[stream as usize];
            // The primary camera's opaque run feeds the depth prepass: write
            // provisional commands (visible ones, no counting — the
            // occlusion re-check does the run's accounting), then
            // `pass_cull_occlusion` rewrites them with the HiZ verdict.
            // The re-check only runs under `r_occlusion`; with occlusion off
            // this dispatch is the opaque run's terminal one, so it must do
            // the run's accounting itself or the opaque numbers vanish from
            // `r_speeds` and the death detector (which would then judge a
            // frame from the transparent run alone).
            let recheck = ctx.camera == 0 && stream == STREAM_OPAQUE && self.mesh_feature.occlusion;
            params.recheck = u32::from(recheck);
            // The re-check dispatch owns `PARAM_SLOT_OPAQUE_RECHECK`; the
            // provisional params must not land there too, or the later
            // write would turn this dispatch into an occlusion test against
            // the previous pyramid.
            let param_slot = match stream {
                STREAM_TRANSPARENT => PARAM_SLOT_TRANSPARENT,
                _ => PARAM_SLOT_OPAQUE,
            };
            let transparent_runs = if stream == STREAM_TRANSPARENT {
                self.transparent_sort.page_runs()
            } else {
                &[]
            };
            cull.encode(
                encoder,
                transparent_runs,
                stream,
                &params,
                scene,
                arena_slot,
                None,
                param_slot,
            );
        }
    }

    /// Occlusion re-check of the primary camera's opaque run against this
    /// frame's depth-prepass pyramid (`hiz_build` ran earlier in the frame,
    /// so the verdict is exact — no frame of latency). Re-dispatches into the
    /// same arena slot: every command is rewritten, the prepass-drawn
    /// provisional set is replaced by the occlusion-tested one before the
    /// mesh pass opens. Skipped without a pyramid (before the first
    /// `hiz_build`) or without an opaque run.
    /// Frame-graph pass `cull_occlusion` (primary camera only): re-check of
    /// the opaque run against this frame's depth-prepass pyramid
    /// (`hiz_build` ran earlier in the frame, so the verdict is exact — no
    /// frame of latency). Re-dispatches into the same arena slot: every
    /// command is rewritten, the prepass-drawn provisional set is replaced by
    /// the occlusion-tested one before the mesh pass opens. Skipped without a
    /// pyramid (before the first `hiz_build`) or without an opaque run.
    fn cull_occlusion_pass(&mut self, ctx: &mut FrameCtx<'_>, encoder: &mut PassEncoder<'_>) {
        if self.gpu_cull.plan().run(STREAM_OPAQUE).is_empty() {
            return;
        }
        let frame_ring = self.frame_ring();
        let binding = ctx
            .res
            .hiz
            .as_ref()
            .expect("hiz binding published by hiz_build");
        let (view, dims, mips, generation) = (
            &binding.view,
            binding.dims,
            binding.mips,
            binding.generation,
        );
        let arena_slot = ring_index(ctx.camera.min(MAX_CAMERAS - 1), frame_ring);
        let hiz = CullHiz { view, generation };
        let params = CullParams {
            view_proj: ctx.snapshot.view_proj,
            camera_pos: ctx.snapshot.camera_pos,
            layer_mask: ctx.snapshot.layer_mask,
            geo_count: self.scene.persistent_geo_count() as u32,
            stream: STREAM_OPAQUE,
            group_base: self.gpu_cull.plan().run_base(STREAM_OPAQUE),
            viewport_w: dims[0] as f32,
            viewport_h: dims[1] as f32,
            hiz_mips: mips,
            recheck: 0,
            shadow: 0,
        };
        let scene = &mut self.scene;
        let cull = &mut self.gpu_cull;
        cull.encode(
            encoder,
            &[],
            STREAM_OPAQUE,
            &params,
            scene,
            arena_slot,
            Some(hiz),
            PARAM_SLOT_OPAQUE_RECHECK,
        );
    }

    /// Sun shadow map (`r_shadows 1`, primary camera only): one texel-snapped
    /// ortho light frame per cascade, one caster cull dispatch + depth-only
    /// render pass per cascade into its layer of the depth array, then the
    /// receiver uniform all lit mesh fragments sample through. Runs between
    /// the camera cull and the depth prepass; everything is skipped (with the
    /// receiver uniform marked invalid so receivers stay sunlit) when
    /// shadows are off, the sun is off, or the scene has no casters.
    ///
    /// With `r_shadow_schedule 1` (default) the schedule (`features/shadow.rs`)
    /// decides per cascade whether to raster this frame: cascades whose light
    /// frame and casters are unchanged reuse their cached layer, with
    /// staggered refresh intervals as a safety net. The receiver uniform is
    /// written every frame either way — a skipped cascade's rows equal the
    /// cached layer's frame, so receivers sample consistent data.
    /// Frame-graph pass `sun_shadow` (primary camera only, `r_shadows 1`):
    /// one texel-snapped ortho light frame per cascade, one caster cull
    /// dispatch + depth-only render pass per cascade into its layer of the
    /// depth array, then the receiver uniform all lit mesh fragments sample
    /// through. Runs between the camera cull and the depth prepass;
    /// everything below the shadows flag is skipped (with the receiver
    /// uniform marked invalid so receivers stay sunlit) when the sun is off
    /// or the scene has no casters — the scene's change set is consumed
    /// every frame regardless, so the cascade caches stay honest.
    fn sun_shadow_pass(&mut self, ctx: &mut FrameCtx<'_>, encoder: &mut PassEncoder<'_>) {
        let ring = self.frame_ring();
        let invalid = |r: &Renderer| {
            // Mark the map invalid for this ring: receivers must not sample a
            // stale or half-written frame.
            r.gpu.queue.write_buffer(
                &r.shadow_uniform_bufs[ring],
                0,
                bytemuck::bytes_of(&SunShadowUniform::invalid()),
            );
        };
        // Consume the scene's change set every frame, before any early-out:
        // a frame without a valid map must still account for caster changes,
        // or the cascade caches would go stale while later frames trust them.
        let changes = self.scene.consume_sync_changes();
        let sun = self.scene_sun_dir;
        let geo_count = self.scene.persistent_geo_count() as u32;
        if sun[3] <= 0.0 || geo_count == 0 || self.gpu_cull.plan().groups().is_empty() {
            // Caster changes this frame cannot be attributed to layers the
            // pass did not touch: drop the caches and start over next frame.
            if changes.epoch_changed {
                self.shadow_scheduler.reset();
            }
            invalid(self);
            return;
        }

        let radii = cascade_radii(self.shadow_cascades, self.shadow_near, self.shadow_range);
        // Snapshot the map state (Arc-cheap view clones) so the loop below can
        // take `&mut self` for the cull dispatches.
        let (size, layer_views) = {
            let map = self.ensure_shadow_map();
            (map.size, map.layer_views.clone())
        };
        // Tan of the half-angle from `r_shadow_softness` (angular diameter in
        // degrees) — the PCSS penumbra scale.
        let tan_half = (self.shadow_softness.to_radians() * 0.5).tan();

        // Light frames first: total failure means no valid map this frame.
        let frames: Vec<Option<LightFrame>> = radii
            .iter()
            .map(|&radius| sun_light_frame(sun, ctx.snapshot.camera_pos, radius, size))
            .collect();
        if frames.iter().all(Option::is_none) {
            invalid(self);
            return;
        }

        // Per-cascade forced flags from the consumed change set: dirty scene
        // rows whose bounds reach a cascade's raster volume force it (the
        // volume is exact — a caster outside it writes no texels there). A
        // change with no attributable rows (mesh re-upload, scene clear) or
        // touching removed slots — no bounds to test — forces every cascade.
        let mut forced = [false; MAX_SHADOW_CASCADES];
        if changes.epoch_changed
            && (changes.meta_ranges.is_empty()
                || self
                    .scene
                    .dirty_ranges_touch_dead_slots(&changes.meta_ranges))
        {
            forced = [true; MAX_SHADOW_CASCADES];
        } else if changes.epoch_changed {
            for meta in self.scene.dirty_slot_metas(&changes.meta_ranges) {
                for (cascade, frame) in frames.iter().enumerate() {
                    let Some(frame) = frame else { continue };
                    forced[cascade] |=
                        bounds_reach_light_frame(meta.bounds_min, meta.bounds_max, frame);
                }
            }
        }
        // Skinned slots deform through bone palettes the scene rows cannot
        // see (no epoch bump on palette content), so their pose extent is
        // unknowable here. Conservative stand-in: a caster anywhere within
        // bounds grown by the bounds' own diagonal — generous for typical
        // rigs, and cheap to invalidate when it proves too tight.
        if self.scene.skinned_slot_count() > 0 {
            for meta in self.scene.skinned_slot_metas() {
                let (min, max) = (meta.bounds_min, meta.bounds_max);
                let d = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
                let grow = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let grown_min = [min[0] - grow, min[1] - grow, min[2] - grow];
                let grown_max = [max[0] + grow, max[1] + grow, max[2] + grow];
                for (cascade, frame) in frames.iter().enumerate() {
                    let Some(frame) = frame else { continue };
                    forced[cascade] |= bounds_reach_light_frame(grown_min, grown_max, frame);
                }
            }
        }

        // Bone palettes of the frame's skinned slots (the mesh passes'
        // prepare runs later, after this pass).
        for palette in ctx.snapshot.bone_palettes.iter() {
            // Shadow passes are primary-only.
            self.ensure_skinned_bone_bind_group(0, palette.handle, &palette.matrices);
        }

        // The shadow dispatch addresses commands by each geo's own stream.
        let opaque_base = self.gpu_cull.plan().run_base(STREAM_OPAQUE);
        let transparent_base = self.gpu_cull.plan().run_base(STREAM_TRANSPARENT);

        let mut uniform = SunShadowUniform::from_frames(&frames, size, tan_half);
        uniform.set_radii(&radii);
        // Advance the schedule's decision frame (drops caches on a map
        // identity change), then let it pick the cascades to raster. Skipped
        // cascades reuse their cached layer: its light frame equals this
        // frame's (`decide` would have forced it otherwise), so the uniform
        // rows written below match the cached texels exactly.
        self.shadow_scheduler.begin_frame(self.shadow_map_version);
        for (cascade, frame) in frames.iter().enumerate() {
            let Some(frame) = frame else { continue };
            match self.shadow_scheduler.decide(
                cascade,
                frame,
                forced[cascade],
                self.shadow_schedule,
            ) {
                CascadeDecision::Skip => continue,
                CascadeDecision::Render => {}
            }
            let slot = shadow_ring_index(ring, cascade);
            self.gpu.queue.write_buffer(
                &self.shadow_view_bufs[shadow_view_slot_of(slot)],
                0,
                bytemuck::bytes_of(&crate::renderer::MeshViewUniform {
                    view_proj: frame.view_proj,
                    camera_pos: frame.eye,
                    ..crate::renderer::MeshViewUniform::zeroed()
                }),
            );
            // Caster cull: one dispatch over every persistent geo under the
            // light view (`camera_pos` = light eye, so the cardinal-face test
            // reads it as the light would), both streams as candidates,
            // commands in arena order. The shadow arenas are separate from
            // the camera's, so the camera passes' commands and stats stay
            // untouched.
            let params = CullParams {
                view_proj: frame.view_proj,
                camera_pos: frame.eye,
                layer_mask: ctx.snapshot.layer_mask,
                geo_count,
                stream: STREAM_OPAQUE,
                group_base: opaque_base,
                viewport_w: 0.0,
                viewport_h: 0.0,
                hiz_mips: 0,
                recheck: 0,
                shadow: 1,
            };
            let scene = &mut self.scene;
            let cull = &mut self.gpu_cull;
            cull.encode_shadow(
                encoder,
                &params,
                scene,
                slot,
                [opaque_base, transparent_base],
            );
            // Caster draw: depth-only into this cascade's layer, cleared to
            // 1.0 (far). The pipelines are the caster variants (`cull: None`
            // — thin two-sided geometry must cast); biasing happens on the
            // receiver side.
            let mut shader_bins: HashMap<ShaderId, (u32, u64)> = HashMap::new();
            self.encode_group_stream_pass(
                ctx,
                encoder,
                MeshPassFlavour::SunShadow,
                PassColor::None,
                false,
                &layer_views[cascade],
                wgpu::LoadOp::Clear(1.0),
                "sun shadow",
                PassGroups::All,
                slot,
                &mut shader_bins,
            );
        }
        self.gpu.queue.write_buffer(
            &self.shadow_uniform_bufs[ring],
            0,
            bytemuck::bytes_of(&uniform),
        );
        // The post-phase cascade debug view samples these (`r_shadow_debug`);
        // nothing else reads the layer views after this frame's passes wrote
        // them. Leaving the slot `None` on the skipped paths above keeps the
        // tonemap running.
        ctx.res.shadow_debug_views = Some(layer_views);
        // Caster command count for `r_speeds` (one frame of readback delay).
        ctx.prof.mesh_stats.caster_commands = self.gpu_cull.last_shadow_visible_total();
    }

    /// Frame-graph pass `depth_snapshot` (camera phase, `cam_pass::MESH`):
    /// copies this camera's finished prepass depth into the per-target
    /// snapshot texture the mesh lighting bind group binds (group 2 /
    /// binding 14) — the mesh pass writes that depth itself, so a sampling
    /// shader would race its own input. Skipped when no loaded shader
    /// samples the binding or the camera has no dynamic lights (contact
    /// shadows need a local light to occlude against); the bind groups keep
    /// the 1×1 far-plane dummy then, and the mesh pass's view comparison
    /// clears the stale per-camera view without a copy.
    fn depth_snapshot_pass(&mut self, ctx: &mut FrameCtx<'_>, enc: &mut PassEncoder<'_>) {
        if !ctx.depth_prepass_ran {
            return;
        }
        let target = super::depth_targets::DepthTargets::key(ctx);
        let ring = self.frame_ring();
        let Some((src, dst)) = self.depth_targets.snapshot_copy_pair(ring, target) else {
            return;
        };
        let size = dst.size();
        enc.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: src,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: dst,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            size,
        );
    }

    /// Frame-graph pass `mesh` (camera phase, `cam_pass::MESH`): the opaque
    /// + transparent streams through the persistent-geo command arena.
    fn mesh_pass(&mut self, ctx: &mut FrameCtx<'_>, encoder: &mut PassEncoder<'_>) {
        // 1. The plan's group counts are a function of the scene, not of the
        //    camera: an empty scene draws nothing for every camera.
        let opaque_groups = self.gpu_cull.plan().run(STREAM_OPAQUE).len();
        let transparent_groups = self.gpu_cull.plan().run(STREAM_TRANSPARENT).len();
        if opaque_groups + transparent_groups == 0 {
            ctx.prof.mesh_stats.draw_encode_ms = lap_ms(ctx.lap);
            return;
        }

        // 2. Upload view and scene lights once for both passes; per-slot rows
        //    live in the scene's persistent buffers (upload_prep keeps them fresh).
        //    Bone palettes of the frame's skinned slots go up here too. The
        //    depth prepass prepared the camera already when it ran (and wrote
        //    the opaque stream's depth — the flag also tells step 4 to load).
        if !ctx.depth_prepass_ran {
            self.prepare_mesh_frame(ctx);
        }

        // 3. Depth target. The depth provider's prepare sized this camera's
        //    ring slot; the first depth-writing pass applied the camera load,
        //    later passes load the result.
        let depth_view = ctx
            .res
            .depth
            .as_ref()
            .expect("depth provider prepare must run before the mesh pass")
            .view
            .clone();
        let depth_load = snapshot_depth_load(ctx);
        let mut shader_bins: HashMap<ShaderId, (u32, u64)> = HashMap::new();

        let ring = self.frame_ring();
        let arena_slot = ring_index(ctx.camera.min(MAX_CAMERAS - 1), ring);

        // 3b. Binding-14 snapshot view for this camera: bound when the shader
        //     actually samples it, dynamic lights exist (a contact shadow
        //     needs a light to occlude) and the prepass ran; the
        //     depth-snapshot pass copied the depth before this pass opened.
        //     The bound view identity is the state: a different target's
        //     snapshot, a resize or the bound→dummy flip must rebuild the
        //     lights bind groups, a steady frame keeps them.
        // Virtual lights count too: their screen-space shadow traces march
        // the same snapshot depth even with no dynamic lights on the camera.
        let has_lit_rows = ctx
            .snapshot
            .point_lights
            .iter()
            .any(|l| l.flags.contains(LightFlags::SURFACES))
            || ctx
                .snapshot
                .spot_lights
                .iter()
                .any(|l| l.flags.contains(LightFlags::SURFACES))
            || !ctx.snapshot.volume_lights.is_empty();
        let snapshot_bound =
            ctx.depth_prepass_ran && ctx.shaders.uses_camera_depth_snapshot() && has_lit_rows;
        let snapshot_view = snapshot_bound.then(|| {
            ctx.res
                .depth
                .as_ref()
                .expect("depth provider prepare must run before the mesh pass")
                .snapshot
                .clone()
        });
        let receiver_view = if snapshot_bound && ctx.gbuffer_prepass_ran {
            ctx.res.gbuffer.as_ref().map(|g| g.receiver.clone())
        } else {
            None
        };
        if self.depth_snapshot_views[arena_slot] != snapshot_view
            || self.receiver_views[arena_slot] != receiver_view
        {
            self.receiver_views[arena_slot] = receiver_view;
            // Store the new view even on rebuild: a resize or a camera change
            // at this arena must bind the fresh texture, not the stale one.
            self.depth_snapshot_views[arena_slot] = snapshot_view;
            self.depth_snapshot_version += 1;
        }

        // 4. Opaque stream (statics, skinned, terrain splat): one render pass,
        //    one indirect call per group. The depth prepass rendered this
        //    stream already and applied the camera's load op there.
        let mut drew = false;
        if opaque_groups > 0 {
            render_scope!("encode_static_mesh_pass");
            let opaque_depth_load = if ctx.depth_prepass_ran {
                wgpu::LoadOp::Load
            } else {
                depth_load
            };
            self.encode_group_stream_pass(
                ctx,
                encoder,
                MeshPassFlavour::Color,
                PassColor::Hdr(ctx.hdr_view),
                true,
                &depth_view,
                opaque_depth_load,
                "static mesh pass",
                PassGroups::Stream(STREAM_OPAQUE),
                arena_slot,
                &mut shader_bins,
            );
            drew = true;
        }

        // 5. Transparent stream: blends over everything opaque.
        if transparent_groups > 0 && self.mesh_feature.draw_transparent {
            render_scope!("encode_transparent_mesh_pass");
            // Refraction source: snapshot the opaque result (sky included)
            // into the scene-color texture before the transparent pass opens
            // — the shaders that sample it are also writing the HDR target.
            // Only the primary camera binds this scene-color snapshot;
            // secondary cameras bind a dummy and must not touch these textures.
            if let (true, Some(src), Some(dst)) = (
                ctx.primary,
                self.hdr.texture.as_ref(),
                self.hdr.scene_color_texture.as_ref(),
            ) {
                encoder.copy_texture_to_texture(
                    src.as_image_copy(),
                    dst.as_image_copy(),
                    wgpu::Extent3d {
                        width: src.width(),
                        height: src.height(),
                        depth_or_array_layers: 1,
                    },
                );
            }
            let transparent_depth_load = if drew { wgpu::LoadOp::Load } else { depth_load };
            self.encode_group_stream_pass(
                ctx,
                encoder,
                MeshPassFlavour::Color,
                PassColor::Hdr(ctx.hdr_view),
                // The opaque stream already wrote (and cleared) the HDR this
                // frame; the transparent stream only owns the clear when it
                // is the first colour writer (no opaque groups drew).
                !drew,
                &depth_view,
                transparent_depth_load,
                "transparent mesh pass",
                PassGroups::Stream(STREAM_TRANSPARENT),
                arena_slot,
                &mut shader_bins,
            );
        }

        ctx.prof.mesh_stats.mesh_for_draw_ms = lap_ms(ctx.lap);
        ctx.prof.mesh_gpu_uploads = self.frame_mesh_gpu_uploads;
        ctx.prof.mesh_gpu_cached = self.frame_mesh_gpu_cached;
        ctx.prof.mesh_stats.shader_bins = shader_bins
            .into_iter()
            .map(
                |(shader_id, (draws, tris))| crate::render_profile::MeshShaderBin {
                    shader_id,
                    draws,
                    tris,
                },
            )
            .collect();
        ctx.prof.mesh_stats.draw_encode_ms = lap_ms(ctx.lap);
    }

    /// Occluder prepass over the opaque stream (Unreal-style: occluder depth
    /// first, so `hiz_build` + `cull_occlusion` decide occlusion before the
    /// mesh pass opens, and the mesh pass draws over the finished depth).
    /// Applies the camera's depth load semantics — the camera's clear moves
    /// here from the mesh pass. Also runs `prepare_mesh_frame` (the
    /// depth-only vertex stages read the view uniform); `pass_mesh` skips
    /// its own prepare via `depth_prepass_ran`. Skipped when the opaque run
    /// is empty (no occluders, nothing to write).
    ///
    /// The primary camera's pass is a *geometry* pass under `r_gbuffer 1`:
    /// the depth is joined by the two G-buffer colour targets (normals +
    /// albedo, cleared to zero, written by the `DEERPUNK_GBUFFER` shader
    /// variants). Secondary cameras keep the depth-only pass — their colour
    /// targets would never be read (the AO pass and the debug view are
    /// primary-only) — and `r_gbuffer 0` turns the primary's pass back into
    /// the plain depth-only prepass as the A/B cost baseline.
    /// Frame-graph pass `geometry_prepass` (camera phase, `cam_pass::MESH`):
    /// occluder prepass over the opaque stream (Unreal-style: occluder depth
    /// first, so `hiz_build` + `cull_occlusion` decide occlusion before the
    /// mesh pass opens, and the mesh pass draws over the finished depth).
    /// Applies the camera's depth load semantics — the camera's clear moves
    /// here from the mesh pass. Also runs `prepare_mesh_frame` (the
    /// depth-only vertex stages read the view uniform); `mesh` skips its own
    /// prepare via the `depth_prepass_ran` slot. Skipped when the opaque run
    /// is empty (no occluders, nothing to write).
    ///
    /// The primary camera's pass is a *geometry* pass under `r_gbuffer 1`:
    /// the depth is joined by the two G-buffer colour targets (normals +
    /// albedo, cleared to zero, written by the `DEERPUNK_GBUFFER` shader
    /// variants). Secondary cameras keep the depth-only pass — their colour
    /// targets would never be read (the AO pass and the debug view are
    /// primary-only) — and `r_gbuffer 0` turns the primary's pass back into
    /// the plain depth-only prepass as the A/B cost baseline.
    fn geometry_prepass_pass(&mut self, ctx: &mut FrameCtx<'_>, encoder: &mut PassEncoder<'_>) {
        if self.gpu_cull.plan().run(STREAM_OPAQUE).is_empty() {
            return;
        }
        self.prepare_mesh_frame(ctx);
        ctx.depth_prepass_ran = true;

        let depth_view = ctx
            .res
            .depth
            .as_ref()
            .expect("depth provider prepare must run before the geometry prepass")
            .view
            .clone();
        let depth_load = snapshot_depth_load(ctx);
        let ring = self.frame_ring();
        let arena_slot = ring_index(ctx.camera.min(MAX_CAMERAS - 1), ring);
        // No draw accounting either way (the mesh pass reports the scene's
        // draws; the prepass is hidden).
        let mut shader_bins: HashMap<ShaderId, (u32, u64)> = HashMap::new();
        // Visible decals force the geometry prepass on the primary camera:
        // the decal pass reads the G-buffer normals beside the depth. Only
        // UI/capture targets opt into the capture path; material cameras
        // still run the regular secondary-camera depth prepass.
        let capture = matches!(
            ctx.snapshot.target,
            crate::snapshot::RenderTarget::Texture { material: None, .. }
        ) && ctx.snapshot.pass_mask & deerpunk_engine_common::components::cam_pass::SKY != 0;
        if prepass_flavour(
            ctx.primary || capture,
            self.mesh_feature.gbuffer || !ctx.snapshot.decals.is_empty(),
        ) == MeshPassFlavour::GeometryPrepass
        {
            let (w, h) = (depth_view.texture().width(), depth_view.texture().height());
            let gbuffer = {
                let device = &self.gpu.device;
                let ring = self.frame_ring();
                let target = super::depth_targets::DepthTargets::key(ctx);
                self.depth_targets.ensure_gbuffer(device, ring, target, w, h)
            };
            let normal = gbuffer.normal.clone();
            let albedo = gbuffer.albedo.clone();
            let receiver = gbuffer.receiver.clone();
            ctx.res.gbuffer = Some(gbuffer);
            ctx.gbuffer_prepass_ran = true;
            self.encode_group_stream_pass(
                ctx,
                encoder,
                MeshPassFlavour::GeometryPrepass,
                PassColor::Gbuffer {
                    normal: &normal,
                    albedo: &albedo,
                    receiver: &receiver,
                },
                false,
                &depth_view,
                depth_load,
                "geometry prepass",
                PassGroups::Stream(STREAM_OPAQUE),
                arena_slot,
                &mut shader_bins,
            );
        } else {
            self.encode_group_stream_pass(
                ctx,
                encoder,
                MeshPassFlavour::DepthPrepass,
                PassColor::None,
                false,
                &depth_view,
                depth_load,
                "depth prepass",
                PassGroups::Stream(STREAM_OPAQUE),
                arena_slot,
                &mut shader_bins,
            );
        }
    }

    /// Camera view and scene lights for the mesh passes. Per-slot `scene_meta`
    /// rows are persistent — only `upload_prep` writes them (dirty rows only).
    pub(in crate::renderer) fn prepare_mesh_frame(&mut self, ctx: &mut FrameCtx<'_>) {
        render_scope!("prepare_mesh_frame");

        for palette in ctx.snapshot.bone_palettes.iter() {
            self.ensure_skinned_bone_bind_group(ctx.camera, palette.handle, &palette.matrices);
        }

        // Per (camera, ring): every camera's write lands before the frame's
        // single submit, so a ring-shared buffer would show the last camera's
        // matrix to every pass (the overlay overwrote the world view).
        let slot = ring_index(ctx.camera.min(MAX_CAMERAS - 1), self.frame_ring());
        self.gpu.queue.write_buffer(
            &self.mesh_view_bufs[slot],
            0,
            bytemuck::bytes_of(&crate::renderer::MeshViewUniform {
                view_proj: ctx.snapshot.view_proj,
                camera_pos: ctx.snapshot.camera_pos,
                _pad_cam: 0.0,
                fog_start: self.scene_fog[0],
                fog_falloff: self.scene_fog[1],
                light_steps: self.light_steps,
                light_rgb: self.light_rgb,
                fog_color: self.scene_fog_color,
                ambient_min: self.ambient_min,
            }),
        );
        ctx.prof.mesh_stats.uniforms_ms = lap_ms(ctx.lap);

        let mut lights = LightsUniform::zeroed();
        nearest_light_order(
            &ctx.snapshot.point_lights,
            ctx.snapshot.camera_pos,
            &mut self.light_order_scratch,
        );
        lights.count = self.light_order_scratch.len() as u32;
        lights.scene_time_bits = ctx.snapshot.game_time.to_bits();
        lights._pad[0] = self.scene_fog[0].to_bits();
        lights._pad[1] = self.scene_fog[1].to_bits();
        lights.zenith = [
            self.sky.scene_sky_zenith[0],
            self.sky.scene_sky_zenith[1],
            self.sky.scene_sky_zenith[2],
            // Frame exposure (auto-exposure adaptation, applied by the
            // tonemap). Shaders that sample the scene-color snapshot — a
            // pre-exposure linear copy — multiply by this to match what the
            // tonemapped frame shows. `.w` of the zenith vec4 is otherwise
            // unread by any shader.
            self.hdr.exposure,
        ];
        lights.sun_dir = self.scene_sun_dir;
        lights.ambient = self.scene_ambient;
        // Fixed arrays carry real surface lights only: virtuals travel in the
        // cluster buffers alone (negative `shadow_strength` marks them), and
        // pure-volumetric rows never enter a surface path at all.
        for (fixed, &light_idx) in self.light_order_scratch.iter().enumerate() {
            let pl = &ctx.snapshot.point_lights[light_idx as usize];
            lights.lights[fixed] = GpuPointLight {
                position: pl.position,
                range: pl.range.max(1.0),
                color: pl.color,
                intensity: pl.intensity,
            };
        }
        // Spots keep their extract order (few per frame; the fixed array is
        // not distance-sorted like the points).
        let mut spot_count = 0usize;
        for s in ctx.snapshot.spot_lights.iter() {
            if !s.flags.contains(LightFlags::SURFACES) || spot_count >= MAX_SPOT_LIGHTS {
                continue;
            }
            lights.spots[spot_count] = GpuLight {
                position: s.position,
                range: s.range.max(1.0),
                color: s.color,
                intensity: s.intensity,
                direction: s.direction,
                cos_outer: s.outer_angle.cos(),
                cos_inner: s.inner_angle.cos(),
                kind: 1,
                cookie: self.texture_set.cookie(s.cookie),
                shadow_strength: s.shadow_strength,
            };
            spot_count += 1;
        }
        lights.spot_header[0] = spot_count as u32;
        self.gpu
            .queue
            .write_buffer(&self.lights_bufs[slot], 0, bytemuck::bytes_of(&lights));
    }

    fn pass_command_groups(&self, groups: PassGroups) -> &[CommandGroup] {
        match groups {
            PassGroups::Stream(STREAM_TRANSPARENT)
                if !self.transparent_sort.page_runs().is_empty() =>
            {
                self.transparent_sort.page_runs()
            }
            PassGroups::Stream(stream) => self.gpu_cull.plan().run(stream),
            PassGroups::All => self.gpu_cull.plan().groups(),
        }
    }

    /// One run of the shared mesh draw loop: one render pass, one
    /// `multi_draw_indexed_indirect` per `CommandGroup` — pipeline per
    /// `(family kind, shader)` (variant per [`MeshPassFlavour`]), vertex +
    /// index buffer per `buffer_id`, the family's group 0/1 binds before the
    /// call. The commands come from the cull dispatch that filled
    /// `arena_slot`; the GPU zeroes culled commands, so every candidate is
    /// issued at the cost of a single indirect call per group.
    ///
    /// [`MeshPassFlavour::Color`] is the lit camera pass. The depth-only
    /// flavours have no `r_speeds` draw accounting — the mesh pass owns the
    /// scene's reported draws; [`DepthPrepass`] reuses the material
    /// pipelines' depth-only variants, [`GeometryPrepass`] the
    /// `DEERPUNK_GBUFFER` ones into the two G-buffer targets, [`SunShadow`]
    /// compiles the caster variants and swaps group 0 to the shadow globals.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::renderer) fn encode_group_stream_pass(
        &mut self,
        ctx: &mut FrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        flavour: MeshPassFlavour,
        color: PassColor<'_>,
        color_clear: bool,
        depth_view: &wgpu::TextureView,
        depth_load: wgpu::LoadOp<f32>,
        label: &'static str,
        groups: PassGroups,
        arena_slot: usize,
        shader_bins: &mut HashMap<ShaderId, (u32, u64)>,
    ) {
        self.ensure_lights_bind_groups();
        let opaque_color = flavour == MeshPassFlavour::Color
            && matches!(groups, PassGroups::Stream(STREAM_OPAQUE));
        let group_count = self.pass_command_groups(groups).len();
        if group_count == 0 {
            return;
        }
        let depth_only = flavour != MeshPassFlavour::Color;

        if !depth_only {
            ctx.draw_acc.note_pass();
        }
        crate::bind_log::begin_pass();
        // The color clear moved here from the removed ClearHdr pass: when
        // the camera declares a color clear and the sky did not already
        // clear (the sky pass clears to the scene clear color itself), the
        // first HDR writer clears to black in place. wgpu 30 has no
        // LoadOp::None for color attachments — Clear(black) is the
        // cheapest valid load. `color_clear` marks the pass as that first
        // writer: the opaque stream runs before the transparent one, so a
        // transparent-only frame clears here, while a normal frame's
        // transparent stream must load over what the opaque stream drew —
        // re-clearing would wipe the frame (the first sprite turned every
        // frame into clear+sprite).
        let color_load = if !depth_only
            && color_clear
            && ctx.snapshot.color_load == deerpunk_engine_common::components::ColorLoad::Clear
            && !(self.sky.draws_sky() && ctx.snapshot.sky.is_some())
        {
            wgpu::LoadOp::Clear(wgpu::Color::BLACK)
        } else {
            wgpu::LoadOp::Load
        };
        let mut pass = match color {
            PassColor::Hdr(color_view) => {
                let color_load = ctx.hdr_color_load(encoder, color_load);
                begin_geometry_pass(encoder, label, color_view, depth_view, color_load, depth_load)
            }
            PassColor::Gbuffer {
                normal,
                albedo,
                receiver,
            } => begin_gbuffer_pass(
                encoder, label, normal, albedo, receiver, depth_view, depth_load,
            ),
            PassColor::None => begin_depth_pass(encoder, label, depth_view, depth_load),
        };
        let ring = self.frame_ring();
        if !depth_only {
            ctx.draw_acc.note_bind();
        }
        // Caster passes bind the dummy-view twin: the real array is being
        // written by this very pass (depth write is exclusive with the
        // RESOURCE usage the receiver binding would force).
        let lights_bg = match flavour {
            MeshPassFlavour::SunShadow | MeshPassFlavour::GeometryPrepass => {
                &self.lights_caster_bgs[ring]
            }
            _ => &self.lights_bgs[arena_slot],
        };
        pass.set_bind_group(2, lights_bg, &[]);
        crate::bind_log::group(2, "lights");
        let lightgrid = self.lightgrid.result_buffer();
        let make_mesh_inputs = |view: &wgpu::TextureView, present: &wgpu::Buffer| {
            self.gpu
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mesh light grid and decals"),
                    layout: &self.decal_bg_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: lightgrid.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: present.as_entire_binding(),
                        },
                    ],
                })
        };
        if let Some(slot) = ctx
            .res
            .decals
            .as_ref()
            .filter(|slot| slot.present && opaque_color)
        {
            let inputs = make_mesh_inputs(&slot.view, &self.decal_present);
            pass.set_bind_group(3, &inputs, &[]);
        } else {
            if self
                .decal_dummy_bg
                .as_ref()
                .is_none_or(|(bound, _)| bound != lightgrid)
            {
                let inputs = make_mesh_inputs(&self.decal_dummy_view, &self.decal_absent);
                self.decal_dummy_bg = Some((lightgrid.clone(), inputs));
            }
            pass.set_bind_group(3, &self.decal_dummy_bg.as_ref().unwrap().1, &[]);
        }
        crate::bind_log::group(3, "light grid and decals");

        let mut last_pipeline = None;
        // 0 is the reserved invalid buffer id, so the first draw always binds.
        let mut bound_buffer = 0u32;
        // `None` until the family's groups were bound (a pipeline switch can
        // invalidate them, so it resets this).
        let mut bound_family: Option<FamilyBind> = None;
        let mut bound_page = None;
        // Pipeline and terrain rebinds invalidate the slot, not the page history.
        let mut last_material_page = None;
        let mut stats = StaticDrawStats { bins: shader_bins };

        {
            render_scope!("work");
            for i in 0..group_count {
                // Take one command descriptor at a time: pipeline creation
                // in the loop needs to borrow the renderer mutably.
                let group = self.pass_command_groups(groups)[i];
                let family = FamilyBind::of(&group);
                // The scene slot carries the material's base shader id; a
                // shader that binds `define=NAME:cvar` draws its cvar-driven
                // variant instead (compiled per active define-set in extract,
                // cached by (path, defines)). The pipeline caches below key
                // on the resolved id, so a cvar toggle rebuilds only the
                // affected pipelines — materials and entities stay put.
                let shader = ctx
                    .shaders
                    .variant_for(group.shader & BATCH_KEY_SHADER_MASK);
                let fx_blended = group.shader & BATCH_KEY_BLENDED != 0;
                let fx_additive = group.shader & BATCH_KEY_ADDITIVE != 0;
                let pipe_key = family.pipeline_key(ctx.shaders, shader, fx_blended, fx_additive);
                if last_pipeline != Some(pipe_key) {
                    let Some(pipeline) = (match family {
                        FamilyBind::Static => match flavour {
                            MeshPassFlavour::Color => self.ensure_shader_mesh_pipeline(
                                ctx.shaders,
                                shader,
                                ctx.hdr_format,
                                false,
                                fx_blended,
                                fx_additive,
                            ),
                            MeshPassFlavour::DepthPrepass => {
                                self.ensure_depth_mesh_pipeline(ctx.shaders, shader, false)
                            }
                            MeshPassFlavour::GeometryPrepass => {
                                self.ensure_gbuffer_mesh_pipeline(ctx.shaders, shader, false)
                            }
                            MeshPassFlavour::SunShadow => {
                                self.ensure_shadow_mesh_pipeline(ctx.shaders, shader, false)
                            }
                        },
                        FamilyBind::Skinned(_) => match flavour {
                            MeshPassFlavour::Color => self.ensure_shader_mesh_pipeline(
                                ctx.shaders,
                                shader,
                                ctx.hdr_format,
                                true,
                                fx_blended,
                                fx_additive,
                            ),
                            MeshPassFlavour::DepthPrepass => {
                                self.ensure_depth_mesh_pipeline(ctx.shaders, shader, true)
                            }
                            MeshPassFlavour::GeometryPrepass => {
                                self.ensure_gbuffer_mesh_pipeline(ctx.shaders, shader, true)
                            }
                            MeshPassFlavour::SunShadow => {
                                self.ensure_shadow_mesh_pipeline(ctx.shaders, shader, true)
                            }
                        },
                        FamilyBind::Terrain(_) => Some(match flavour {
                            MeshPassFlavour::Color => {
                                self.ensure_terrain_splat_pipeline(ctx.hdr_format)
                            }
                            // The splat shader never discards and never
                            // writes the G-buffer outputs, so the depth-only
                            // pipelines (write-masked targets in the geometry
                            // prepass) serve the other flavours.
                            MeshPassFlavour::DepthPrepass | MeshPassFlavour::SunShadow => {
                                self.ensure_terrain_splat_depth_pipeline()
                            }
                            MeshPassFlavour::GeometryPrepass => {
                                self.ensure_terrain_splat_gbuffer_pipeline()
                            }
                        }),
                    }) else {
                        // The failed build was cached as failed and logged once
                        // at build time; skip the group — set_pipeline with the
                        // invalid object would error every frame.
                        continue;
                    };
                    if !depth_only {
                        ctx.draw_acc.note_pipeline();
                    }
                    pass.set_pipeline(pipeline);
                    last_pipeline = Some(pipe_key);
                    bound_family = None;
                    bound_page = None;
                }
                if bound_family != Some(family) {
                    if !depth_only {
                        ctx.draw_acc.note_bind();
                    }
                    match family {
                        FamilyBind::Static => {
                            let globals_bg = match flavour {
                                MeshPassFlavour::SunShadow => self.shadow_globals_bgs
                                    [shadow_view_slot_of(arena_slot)]
                                    .as_ref()
                                    .expect("shadow group 0 bind group missing — upload_prep must run before the shadow pass"),
                                _ => self.mesh_globals_bgs[arena_slot]
                                    .as_ref()
                                    .expect("scene group 0 bind group missing — upload_prep must run before the mesh pass"),
                            };
                            pass.set_bind_group(0, globals_bg, &[]);
                            crate::bind_log::group(
                                0,
                                match flavour {
                                    MeshPassFlavour::SunShadow => "shadow_globals",
                                    _ => "scene_globals",
                                },
                            );
                        }
                        FamilyBind::Skinned(palette) => {
                            let globals = match flavour {
                                MeshPassFlavour::SunShadow => {
                                    &self.skinned_shadow_globals_bgs.get(&palette).expect(
                                        "bone palette missing — upload bone_palettes before draw",
                                    )[shadow_view_slot_of(arena_slot)]
                                }
                                _ => &self.skinned_mesh_globals_bgs.get(&palette).expect(
                                    "bone palette missing — upload bone_palettes before draw",
                                )[arena_slot],
                            };
                            pass.set_bind_group(0, globals, &[]);
                            crate::bind_log::group(
                                0,
                                match flavour {
                                    MeshPassFlavour::SunShadow => "skinned_shadow_globals",
                                    _ => "skinned_globals",
                                },
                            );
                        }
                        FamilyBind::Terrain(_) => {
                            let globals_bg = match flavour {
                                MeshPassFlavour::SunShadow => self.shadow_globals_bgs
                                    [shadow_view_slot_of(arena_slot)]
                                    .as_ref()
                                    .expect("shadow group 0 bind group missing — upload_prep must run before the shadow pass"),
                                _ => self.mesh_globals_bgs[arena_slot]
                                    .as_ref()
                                    .expect("scene group 0 bind group missing — upload_prep must run before the mesh pass"),
                            };
                            pass.set_bind_group(0, globals_bg, &[]);
                            crate::bind_log::group(
                                0,
                                match flavour {
                                    MeshPassFlavour::SunShadow => "shadow_globals",
                                    _ => "scene_globals",
                                },
                            );
                            let splat_bg = self.ensure_terrain_splat_bg(group.family);
                            if !depth_only {
                                ctx.draw_acc.note_bind();
                            }
                            pass.set_bind_group(1, &splat_bg, &[]);
                            crate::bind_log::group(1, "terrain splat");
                            bound_page = None;
                        }
                    }
                    bound_family = Some(family);
                }
                if !matches!(family, FamilyBind::Terrain(_)) && bound_page != Some(group.page) {
                    if !depth_only {
                        ctx.draw_acc.note_bind();
                    }
                    pass.set_bind_group(1, self.texture_set.group(group.page), &[]);
                    crate::bind_log::group(1, "texture page");
                    if last_material_page
                        .replace(group.page)
                        .is_some_and(|page| page != group.page)
                    {
                        ctx.draw_acc.texture_pages.switches += 1;
                    }
                    bound_page = Some(group.page);
                }
                if bound_buffer != group.buffer_id {
                    if !depth_only {
                        ctx.draw_acc.note_vertex_buffer();
                    }
                    pass.set_vertex_buffer(
                        0,
                        self.mesh_pool.vertex_buffer(group.buffer_id).slice(..),
                    );
                    if !depth_only {
                        ctx.draw_acc.note_index_buffer();
                    }
                    pass.set_index_buffer(
                        self.mesh_pool.index_buffer(group.buffer_id).slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    bound_buffer = group.buffer_id;
                }
                if !depth_only {
                    ctx.draw_acc.note_indirect();
                }
                let arena = self.gpu_cull.arena_buffer(arena_slot);
                pass.multi_draw_indexed_indirect(arena, group.byte_offset, group.cmd_count);
                // The group's candidate range: the upper bound of what its
                // commands draw (the GPU cull zeroes the culled ones).
                let indices = group.index_count.min(u64::from(u32::MAX)) as u32;
                if !depth_only {
                    ctx.draw_acc.note_draw_indexed(indices);
                }
                if !depth_only {
                    ctx.prof.mesh_stats.indirect_batches += 1;
                    ctx.prof.mesh_stats.indirect_commands += group.cmd_count;
                    ctx.prof.mesh_index_count += group.index_count;
                    stats.record(ctx, shader, group.cmd_count, group.index_count);
                    if family_kind(group.family) == 2 {
                        ctx.prof.terrain_draws += group.cmd_count;
                    }
                }
            }
        }

        drop(pass);
        crate::bind_log::end_pass();
    }
}

impl Renderer {
    pub(in crate::renderer) fn ensure_skinned_bone_bind_group(
        &mut self,
        camera: usize,
        handle: u32,
        palette: &[[[f32; 4]; 4]],
    ) -> &wgpu::BindGroup {
        if !self.bone_gpu_bufs.contains_key(&handle) {
            let buf = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bone palette"),
                size: GPU_BONE_BLOCK_SIZE,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.bone_gpu_bufs.insert(handle, buf);
        }
        if !self.skinned_mesh_globals_bgs.contains_key(&handle) {
            let bone_buf = self.bone_gpu_bufs.get(&handle).expect("bone palette buf");
            let mut bgs = Vec::with_capacity(CAMERA_ARENAS);
            for slot in 0..CAMERA_ARENAS {
                bgs.push(
                    self.gpu
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("skinned mesh globals bg"),
                            layout: &self.skinned_mesh_globals_bg_layout,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: self.scene.meta_buffer(),
                                        offset: 0,
                                        size: None,
                                    }),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: bone_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: self.mesh_view_bufs[slot].as_entire_binding(),
                                },
                            ],
                        }),
                );
            }
            let bgs: [wgpu::BindGroup; CAMERA_ARENAS] =
                bgs.try_into().expect("skinned globals ring");
            self.skinned_mesh_globals_bgs.insert(handle, bgs);
            // Shadow-caster group 0 for the same palette: scene meta + bones +
            // the (ring, cascade) light view uniform (see
            // `renderer/features/shadow.rs`; slot layout = `shadow_ring_index`).
            if !self.skinned_shadow_globals_bgs.contains_key(&handle) {
                let bone_buf = self.bone_gpu_bufs.get(&handle).expect("bone palette buf");
                let mut bgs = Vec::with_capacity(SHADOW_VIEW_SLOTS);
                for slot in 0..SHADOW_VIEW_SLOTS {
                    bgs.push(
                        self.gpu
                            .device
                            .create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("skinned shadow globals bg"),
                                layout: &self.skinned_mesh_globals_bg_layout,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::Buffer(
                                            wgpu::BufferBinding {
                                                buffer: self.scene.meta_buffer(),
                                                offset: 0,
                                                size: None,
                                            },
                                        ),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: bone_buf.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: self.shadow_view_bufs[slot].as_entire_binding(),
                                    },
                                ],
                            }),
                    );
                }
                let bgs: [wgpu::BindGroup; SHADOW_VIEW_SLOTS] =
                    bgs.try_into().expect("skinned shadow globals ring");
                self.skinned_shadow_globals_bgs.insert(handle, bgs);
            }
        }
        // The shadow and the mesh prepare both push the frame's palettes with
        // the same snapshot data, so the frame's second push (and the block
        // build) is redundant.
        if self.bone_palette_uploaded.insert(handle) {
            let block = GpuBoneBlock::from_palette(palette);
            let buf = self.bone_gpu_bufs.get(&handle).unwrap();
            self.gpu
                .queue
                .write_buffer(buf, 0, bytemuck::bytes_of(&block));
            crate::render_profile::note_upload(std::mem::size_of_val(&block) as u64);
        }
        &self.skinned_mesh_globals_bgs.get(&handle).unwrap()
            [ring_index(camera.min(MAX_CAMERAS - 1), self.frame_ring())]
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::renderer) fn build_shader_mesh_pipeline(
        &self,
        wgsl: &str,
        format: wgpu::TextureFormat,
        vertex_layout: &VertexLayoutSpec,
        skinned_vertex: bool,
        transparent: bool,
        additive_src: Option<wgpu::BlendFactor>,
        depth_test: bool,
        cull_mode: Option<wgpu::Face>,
    ) -> Option<wgpu::RenderPipeline> {
        let shader = self
            .gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("registry mesh shader"),
                source: wgpu::ShaderSource::Wgsl(crate::gpu::specialize_texture_page_wgsl(
                    &self.gpu.device,
                    wgsl,
                )),
            });
        let vertex_buf_layout = wgpu::VertexBufferLayout {
            array_stride: vertex_layout.stride as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &mesh_vertex_attributes(vertex_layout),
        };
        let layout = if skinned_vertex {
            &self.skinned_mesh_pipeline_layout
        } else {
            &self.mesh_pipeline_layout
        };
        create_pipeline_validated(
            &self.gpu.device,
            &wgpu::RenderPipelineDescriptor {
                label: Some("shader mesh pipeline"),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(vertex_buf_layout)],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: if transparent {
                            Some(if let Some(src_factor) = additive_src {
                                wgpu::BlendState {
                                    color: wgpu::BlendComponent {
                                        src_factor,
                                        dst_factor: wgpu::BlendFactor::One,
                                        operation: wgpu::BlendOperation::Add,
                                    },
                                    alpha: wgpu::BlendComponent {
                                        src_factor: wgpu::BlendFactor::One,
                                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                        operation: wgpu::BlendOperation::Add,
                                    },
                                }
                            } else {
                                wgpu::BlendState::ALPHA_BLENDING
                            })
                        } else {
                            None
                        },
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    // Resolved by the caller: the pass default (opaque culls
                    // back faces — transparent quads spin and flip winding,
                    // culling halves them and makes spinning ones pop) or the
                    // shader's `#@shader cull=` override (two-sided geometry).
                    cull_mode,
                    polygon_mode: if self.wireframe {
                        wgpu::PolygonMode::Line
                    } else {
                        wgpu::PolygonMode::Fill
                    },
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    // `depth=none` shaders ignore the depth buffer entirely:
                    // always pass, never write (HUD-like overlays, markers).
                    depth_write_enabled: Some(!transparent && depth_test),
                    // Opaque draws over the depth prepass with `LessEqual`
                    // (coplanar surfaces pass at their own depth); transparent
                    // always tested with it.
                    depth_compare: Some(if depth_test {
                        wgpu::CompareFunction::LessEqual
                    } else {
                        wgpu::CompareFunction::Always
                    }),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        )
    }

    /// Depth-only variant of the material pipeline (occlusion prepass and
    /// sun shadow casters): same vertex stage, vertex buffer layout and
    /// pipeline layout, depth write on with `LessEqual`, **no color
    /// targets**. The fragment stage survives only when the shader
    /// `discard`s (`ShaderDef::fragment_discards`) — cutout texels must not
    /// write depth; wgpu ignores fragment outputs without color targets.
    ///
    /// The prepass renders with back-face culling and no depth bias;
    /// shadow casters pass `cull_mode: None` (thin two-sided
    /// geometry must cast from both sides) and zero bias (biasing happens on
    /// the receiver side).
    pub(in crate::renderer) fn build_depth_mesh_pipeline(
        &self,
        wgsl: &str,
        vertex_layout: &VertexLayoutSpec,
        skinned_vertex: bool,
        fragment_discards: bool,
        depth_test: bool,
        cull_mode: Option<wgpu::Face>,
        bias: wgpu::DepthBiasState,
    ) -> Option<wgpu::RenderPipeline> {
        let shader = self
            .gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("registry depth mesh shader"),
                source: wgpu::ShaderSource::Wgsl(crate::gpu::specialize_texture_page_wgsl(
                    &self.gpu.device,
                    wgsl,
                )),
            });
        let vertex_buf_layout = wgpu::VertexBufferLayout {
            array_stride: vertex_layout.stride as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &mesh_vertex_attributes(vertex_layout),
        };
        let layout = if skinned_vertex {
            &self.skinned_mesh_pipeline_layout
        } else {
            &self.mesh_pipeline_layout
        };
        create_pipeline_validated(
            &self.gpu.device,
            &wgpu::RenderPipelineDescriptor {
                label: Some("shader depth mesh pipeline"),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(vertex_buf_layout)],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                // Kept for `discard`ing (cutout) shaders; their outputs are
                // ignored without color targets.
                fragment: fragment_discards.then(|| wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    polygon_mode: if self.wireframe {
                        wgpu::PolygonMode::Line
                    } else {
                        wgpu::PolygonMode::Fill
                    },
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    // `depth=none` shaders must not occlude: they write no
                    // depth in the prepass either (the draw becomes a no-op).
                    depth_write_enabled: Some(depth_test),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias,
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        )
    }

    /// Ensures the material pipeline of a scene slot exists for this
    /// `(shader, format, skinned, transparent, additive override, cull)` key. Returns `None`
    /// when wgpu rejected the pipeline build (logged once at build time);
    /// the failure itself is cached so the error is not re-raised per frame.
    pub(in crate::renderer) fn ensure_shader_mesh_pipeline(
        &mut self,
        shaders: &ShaderRegistry,
        shader_id: ShaderId,
        format: wgpu::TextureFormat,
        skinned_layout: bool,
        fx_blended: bool,
        fx_additive: bool,
    ) -> Option<&wgpu::RenderPipeline> {
        let def = shaders
            .get(shader_id)
            .expect("scene slot shader_id not in ShaderRegistry");
        let transparent = def.mesh_transparent() || fx_blended;
        let cull = resolve_mesh_cull(def.mesh_cull(), transparent);
        // Group 0 must match the bound family even when the shader does not
        // read the palette. The shader still specifies the vertex attributes.
        let key = (
            shader_id,
            format,
            skinned_layout,
            transparent,
            fx_additive,
            cull,
        );
        if !self.shader_mesh_pipelines.contains_key(&key) {
            // Keep authored additive output unchanged; only the override on
            // a regular material needs premultiplication by the blend unit.
            let additive_src = if def.additive_blend() {
                Some(wgpu::BlendFactor::One)
            } else if fx_additive {
                Some(wgpu::BlendFactor::SrcAlpha)
            } else {
                None
            };
            let p = self.build_shader_mesh_pipeline(
                &def.wgsl,
                format,
                def.mesh_vertex_layout()
                    .expect("mesh pass shaders declare #@vertex"),
                skinned_layout,
                transparent,
                additive_src,
                def.mesh_depth_test(),
                cull,
            );
            self.shader_mesh_pipelines.insert(key, p);
        }
        self.shader_mesh_pipelines.get(&key).unwrap().as_ref()
    }

    /// Depth-only pipeline of a scene shader for the occlusion prepass,
    /// cached by `(shader, skinned layout, cull)` — the same vertex stage as
    /// the material pipeline, no
    /// color targets. Returns `None` when the build failed (cached, logged
    /// once — see [`Self::ensure_shader_mesh_pipeline`]).
    pub(in crate::renderer) fn ensure_depth_mesh_pipeline(
        &mut self,
        shaders: &ShaderRegistry,
        shader_id: ShaderId,
        skinned_layout: bool,
    ) -> Option<&wgpu::RenderPipeline> {
        let def = shaders
            .get(shader_id)
            .expect("scene slot shader_id not in ShaderRegistry");
        let cull = resolve_mesh_cull(def.mesh_cull(), def.mesh_transparent());
        let key = (shader_id, skinned_layout, cull);
        if !self.depth_mesh_pipelines.contains_key(&key) {
            let p = self.build_depth_mesh_pipeline(
                &def.wgsl,
                def.mesh_vertex_layout()
                    .expect("mesh pass shaders declare #@vertex"),
                skinned_layout,
                def.fragment_discards,
                def.mesh_depth_test(),
                cull,
                // Test @invariant alone against Metal's cross-pipeline rounding.
                wgpu::DepthBiasState {
                    // constant: 8,
                    // slope_scale: 8.0,
                    ..Default::default()
                },
            );
            self.depth_mesh_pipelines.insert(key, p);
        }
        self.depth_mesh_pipelines.get(&key).unwrap().as_ref()
    }

    /// Shadow-caster pipeline of a scene shader, cached by
    /// `(shader, skinned vertex)`: the shader's `DEERPUNK_SHADOW_CASTER`
    /// variant (see `ShaderRegistry::shadow_variant`), no color targets,
    /// `cull: None` (thin two-sided geometry must cast), zero bias — the
    /// receiver biases. The fragment stage survives only where the *variant*
    /// `discard`s, so MASK cutouts keep casting holes while plain opaque
    /// shaders drop the stage.
    ///
    /// Falls back to the depth-prepass pipeline when the variant was never
    /// compiled (it is ensured per frame while `r_shadows` is on, so this is
    /// a harness-path safety net): the map stays valid, it just loses that
    /// shader's cutout accuracy. Returns `None` when the build failed
    /// (cached, logged once — see [`Self::ensure_shader_mesh_pipeline`]).
    pub(in crate::renderer) fn ensure_shadow_mesh_pipeline(
        &mut self,
        shaders: &ShaderRegistry,
        shader_id: ShaderId,
        skinned_layout: bool,
    ) -> Option<&wgpu::RenderPipeline> {
        let Some(def) = shaders
            .shadow_variant(shader_id)
            .and_then(|id| shaders.get(id))
        else {
            return self.ensure_depth_mesh_pipeline(shaders, shader_id, skinned_layout);
        };
        let key = (shader_id, skinned_layout);
        if !self.shadow_mesh_pipelines.contains_key(&key) {
            let p = self.build_depth_mesh_pipeline(
                &def.wgsl,
                def.mesh_vertex_layout()
                    .expect("mesh pass shaders declare #@vertex"),
                skinned_layout,
                def.fragment_discards,
                def.mesh_depth_test(),
                None,
                wgpu::DepthBiasState::default(),
            );
            self.shadow_mesh_pipelines.insert(key, p);
        }
        self.shadow_mesh_pipelines.get(&key).unwrap().as_ref()
    }

    /// Geometry-prepass pipeline of a scene shader, cached by
    /// `(shader, skinned vertex, cull)` like the depth-only pipelines. When
    /// the shader has a `DEERPUNK_GBUFFER` variant whose fragment writes the
    /// two colour outputs, the pipeline is the *variant* with both targets
    /// fully writable; otherwise it is the base WGSL with the same two
    /// targets write-masked off — wgpu requires every pipeline of a pass to
    /// declare the pass's colour attachments, and a write-masked-off target
    /// is the depth-only behaviour. The fragment stage survives only where
    /// the shader `discard`s, exactly like the depth-only pipeline. Returns
    /// `None` when the build failed (cached, logged once — see
    /// [`Self::ensure_shader_mesh_pipeline`]).
    pub(in crate::renderer) fn ensure_gbuffer_mesh_pipeline(
        &mut self,
        shaders: &ShaderRegistry,
        shader_id: ShaderId,
        skinned_layout: bool,
    ) -> Option<&wgpu::RenderPipeline> {
        let def = shaders
            .get(shader_id)
            .expect("scene slot shader_id not in ShaderRegistry");
        let cull = resolve_mesh_cull(def.mesh_cull(), def.mesh_transparent());
        let key = (shader_id, skinned_layout, cull);
        if !self.gbuffer_mesh_pipelines.contains_key(&key) {
            // The variant carries the G-buffer fragment; without one (never
            // compiled, or its fragment has no colour outputs) the base WGSL
            // rides along write-masked off. Its fragment stage: the
            // variant's, the base's when it discards (cutout holes), else
            // the empty stub — the pass's attachments must be declared, and
            // a plain depth-only shader must not run its (lit!) fragment
            // here for nothing.
            let (facts_def, colour_outputs) =
                crate::shader_registry::gbuffer_pipeline_facts(shaders, shader_id);
            let fragment_wgsl = if colour_outputs >= GBUFFER_TARGETS || facts_def.fragment_discards
            {
                Some(facts_def.wgsl.as_str())
            } else {
                None
            };
            let p = build_gbuffer_mesh_pipeline(
                &self.gpu.device,
                if skinned_layout {
                    &self.skinned_mesh_pipeline_layout
                } else {
                    &self.mesh_pipeline_layout
                },
                self.wireframe,
                &facts_def.wgsl,
                facts_def
                    .mesh_vertex_layout()
                    .expect("mesh pass shaders declare #@vertex"),
                fragment_wgsl,
                colour_outputs,
                cull,
            );
            self.gbuffer_mesh_pipelines.insert(key, p);
        }
        self.gbuffer_mesh_pipelines.get(&key).unwrap().as_ref()
    }

    pub fn mesh_retain(&mut self, content_id: u64, allocator_id: u32) {
        self.mesh_gpu.retain(content_id, allocator_id);
    }

    /// Tag `mesh` for slab upload under `batch_id` (game side:
    /// `v1:mesh:create_packed_batch`). At the next frame's prep the whole
    /// batch uploads as ONE vertex+index allocation (see
    /// [`Renderer::process_pending_slab_batches`]), and every member's draw
    /// then slices its own sub-range from that shared slab.
    pub fn queue_slab_batch(
        &mut self,
        batch_id: u64,
        mesh: deerpunk_engine_common::resource::mesh_handle::MeshHandle,
    ) {
        if batch_id == 0 {
            return;
        }
        self.slab_batches.entry(batch_id).or_default().push(mesh);
    }

    /// Register a custom mesh allocator. Returns its id (stable for the
    /// renderer's lifetime). Id `0` is reserved for the built-in slab
    /// allocator and is never handed out here. The engine owns the GPU
    /// buffers; the allocator is an offset-only bookkeeper.
    pub fn register_mesh_allocator(
        &mut self,
        allocator: Box<dyn crate::mesh_allocator::MeshAllocator>,
    ) -> u32 {
        let id = self.mesh_allocators.len() as u32;
        self.mesh_allocators.push(allocator);
        id
    }

    /// Renderer-only: drop GPU regions whose CPU [`Mesh::gpu_revision`] moved.
    pub(in crate::renderer) fn free_stale_mesh_uploads(&mut self, content_id: u64, revision: u64) {
        let Some((allocator_id, handles)) = self.mesh_gpu.take_stale_uploads(content_id, revision)
        else {
            return;
        };
        if let Some(alloc) = self.mesh_allocators.get_mut(allocator_id as usize) {
            for handle in handles {
                alloc.free(handle);
            }
        }
    }

    pub fn mesh_release(&mut self, content_id: u64) {
        if let Some((allocator_id, handles)) = self.mesh_gpu.release(content_id) {
            if let Some(alloc) = self.mesh_allocators.get_mut(allocator_id as usize) {
                for handle in handles {
                    alloc.free(handle);
                }
            }
        }
    }

    /// Drop all refcount slots (e.g. client disconnect). Frees GPU regions via
    /// each allocator's `free`.
    pub fn reset_mesh_gpu(&mut self) {
        self.uploaded_mesh_revs.clear();
        let freed = self.mesh_gpu.drain_for_free();
        for (allocator_id, handle) in freed {
            if let Some(alloc) = self.mesh_allocators.get_mut(allocator_id as usize) {
                alloc.free(handle);
            }
        }
    }

    pub fn mesh_gpu_live_count(&self) -> u32 {
        self.mesh_gpu.live_count()
    }

    pub fn mesh_buffer_pool(&self) -> &crate::mesh_allocator::MeshBufferPool {
        &self.mesh_pool
    }

    pub fn mesh_gpu_pool(&self) -> &crate::mesh_gpu_pool::MeshGpuPool {
        &self.mesh_gpu
    }

    /// Resolve GPU handle for draw. Mesh must be [`Self::mesh_retain`]'d by an owner.
    ///
    /// Looks the registry slot up by handle. Vertex bytes are copied only when this
    /// frame actually uploads; a cache hit reads `content_id` and `gpu_revision`.
    pub fn mesh_for_draw(
        &mut self,
        mesh: &deerpunk_engine_common::resource::mesh_handle::MeshHandle,
        vertex_layout: &VertexLayoutSpec,
    ) -> Result<crate::mesh_allocator::MeshHandle, crate::mesh_vertex_pack::VertexStrideMismatch>
    {
        render_scope!("render/mesh_for_draw");

        let (content_id, revision, allocator_id) = self.mesh_upload_key(*mesh);
        assert_ne!(content_id, 0, "Mesh.content_id unset");
        assert!(
            self.mesh_gpu.is_retained(content_id),
            "mesh content_id={content_id} not retained (entity lifecycle)"
        );
        let layout_key = vertex_layout.layout_key();
        self.free_stale_mesh_uploads(content_id, revision);
        let (vertices, indices) = if self.mesh_gpu.needs_upload(content_id, layout_key, revision) {
            self.copy_mesh_upload(*mesh, vertex_layout)?
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(self.upload_mesh_region(
            content_id,
            revision,
            allocator_id,
            layout_key,
            *mesh,
            &vertices,
            &indices,
            vertex_layout.stride,
        ))
    }

    /// Upload `vertices`/`indices` under `layout_key` unless a fresh region
    /// for `(content_id, revision)` already exists, then return that region's
    /// handle — the shared tail of the single-mesh and mixed-multimesh
    /// upload paths (records the upload/cache counters, the revision and the
    /// asset).
    fn upload_mesh_region(
        &mut self,
        content_id: u64,
        revision: u64,
        allocator_id: u32,
        layout_key: u64,
        mesh: deerpunk_engine_common::resource::mesh_handle::MeshHandle,
        vertices: &[u8],
        indices: &[u32],
        stride: u32,
    ) -> crate::mesh_allocator::MeshHandle {
        if self.mesh_gpu.needs_upload(content_id, layout_key, revision) {
            let handle = self.allocate_and_upload(allocator_id, vertices, indices, stride);
            self.record_mesh_asset_upload(handle, content_id);
            self.mesh_gpu
                .set_uploaded(content_id, layout_key, handle, revision);
            self.frame_mesh_gpu_uploads += 1;
        } else {
            self.frame_mesh_gpu_cached += 1;
        }
        let revision_key = self.mesh_revision(mesh);
        self.note_mesh_revision_uploaded(mesh, revision_key);
        self.mesh_gpu
            .handle(content_id, layout_key)
            .expect("mesh upload missing after needs_upload")
    }

    /// Upload a mixed-layout multimesh mesh: the game packed `vertex_bytes`
    /// at the storage quantum (`vertex_size` = LCM of the group strides),
    /// padded to a multiple of it, and every group of every slot using this
    /// content slices its own stream from the ONE GPU region — keyed by
    /// [`crate::mesh_gpu_pool::mixed_layout_key`], never a group's shader
    /// layout.
    pub(in crate::renderer) fn mixed_mesh_for_draw(
        &mut self,
        mesh: deerpunk_engine_common::resource::mesh_handle::MeshHandle,
        quantum: u32,
    ) -> crate::mesh_allocator::MeshHandle {
        render_scope!("render/mixed_mesh_for_draw");
        let (content_id, revision, allocator_id) = self.mesh_upload_key(mesh);
        assert_ne!(content_id, 0, "Mesh.content_id unset");
        assert!(
            self.mesh_gpu.is_retained(content_id),
            "mesh content_id={content_id} not retained (entity lifecycle)"
        );
        let layout_key = crate::mesh_gpu_pool::mixed_layout_key(quantum);
        self.free_stale_mesh_uploads(content_id, revision);
        let (vertices, indices) = if self.mesh_gpu.needs_upload(content_id, layout_key, revision) {
            let m = self.registry_mesh(mesh);
            assert_eq!(
                m.vertex_size, quantum,
                "mixed mesh quantum moved between validation and upload"
            );
            assert_eq!(
                m.vertex_bytes.len() % quantum as usize,
                0,
                "mixed mesh vertex blob {} is not a multiple of the storage quantum {quantum}",
                m.vertex_bytes.len()
            );
            (m.vertex_bytes.clone(), m.indices.clone())
        } else {
            (Vec::new(), Vec::new())
        };
        self.upload_mesh_region(
            content_id,
            revision,
            allocator_id,
            layout_key,
            mesh,
            &vertices,
            &indices,
            quantum,
        )
    }

    /// `mesh_revisions[idx]` differs from the revision last sent to the GPU.
    /// Does not touch the mesh allocation or the GPU-slot map. Called per visible
    /// mesh from `get_meshes_to_upload` — no per-item zone, that loop is spanned
    /// by `render/get_meshes_to_upload`.
    pub(in crate::renderer) fn mesh_needs_gpu_upload(
        &self,
        mesh: deerpunk_engine_common::resource::mesh_handle::MeshHandle,
    ) -> bool {
        let revision = self.mesh_revision(mesh);
        revision != 0 && self.uploaded_mesh_rev(mesh.idx() as usize) != revision
    }

    pub(in crate::renderer) fn mesh_revision(
        &self,
        handle: deerpunk_engine_common::resource::mesh_handle::MeshHandle,
    ) -> u64 {
        assert!(
            !self.frame_meshes.is_null(),
            "bind_mesh_registry before drawing meshes"
        );
        let reg = unsafe { &*self.frame_meshes };
        reg.mesh_revision(handle)
    }

    fn uploaded_mesh_rev(&self, idx: usize) -> u64 {
        self.uploaded_mesh_revs.get(idx).copied().unwrap_or(0)
    }

    pub(in crate::renderer) fn note_mesh_revision_uploaded(
        &mut self,
        handle: deerpunk_engine_common::resource::mesh_handle::MeshHandle,
        revision: u64,
    ) {
        let idx = handle.idx() as usize;
        if self.uploaded_mesh_revs.len() <= idx {
            self.uploaded_mesh_revs.resize(idx + 1, 0);
        }
        self.uploaded_mesh_revs[idx] = revision;
    }

    /// `content_id`, `gpu_revision`, `allocator_id`. Does not keep the registry borrow.
    fn mesh_upload_key(
        &self,
        handle: deerpunk_engine_common::resource::mesh_handle::MeshHandle,
    ) -> (u64, u64, u32) {
        let mesh = self.registry_mesh(handle);
        (mesh.content_id(), mesh.gpu_revision, mesh.allocator_id)
    }

    /// Owned vertex and index bytes for one GPU upload. `Err` when the mesh's
    /// packed stride is not the shader's `#@vertex` stride.
    pub(in crate::renderer) fn copy_mesh_upload(
        &self,
        handle: deerpunk_engine_common::resource::mesh_handle::MeshHandle,
        layout: &VertexLayoutSpec,
    ) -> Result<(Vec<u8>, Vec<u32>), crate::mesh_vertex_pack::VertexStrideMismatch> {
        let mesh = self.registry_mesh(handle);
        let vertices = crate::mesh_vertex_pack::pack_mesh_vertices(mesh, layout)?;
        Ok((vertices, mesh.indices.clone()))
    }

    fn registry_mesh(
        &self,
        handle: deerpunk_engine_common::resource::mesh_handle::MeshHandle,
    ) -> &deerpunk_engine_common::resource::mesh::Mesh {
        assert!(
            !self.frame_meshes.is_null(),
            "bind_mesh_registry before drawing meshes"
        );
        let reg = unsafe { &*self.frame_meshes };
        reg.get(handle)
            .map(|mesh| mesh.as_ref())
            .unwrap_or_else(|| panic!("mesh {handle:?} missing from registry"))
    }

    /// `None` when the handle is stale or the registry slot is empty.
    pub(in crate::renderer) fn registry_mesh_opt(
        &self,
        handle: deerpunk_engine_common::resource::mesh_handle::MeshHandle,
    ) -> Option<&deerpunk_engine_common::resource::mesh::Mesh> {
        if self.frame_meshes.is_null() {
            return None;
        }
        let reg = unsafe { &*self.frame_meshes };
        reg.get(handle).map(|mesh| mesh.as_ref())
    }

    /// CPU mesh registry for this frame. Pointer is only read during encode on this thread.
    pub fn bind_mesh_registry(&mut self, meshes: &deerpunk_engine_common::resource::MeshRegistry) {
        self.frame_meshes = meshes;
    }

    /// Allocate a GPU region for `mesh` via its allocator, growing the pool
    /// and retrying if the allocator is full. Then upload vertex/index bytes.
    pub(in crate::renderer) fn allocate_and_upload(
        &mut self,
        allocator_id: u32,
        vertices: &[u8],
        indices: &[u32],
        stride: u32,
    ) -> crate::mesh_allocator::MeshHandle {
        let stride = stride.max(1);
        assert_eq!(
            vertices.len() % stride as usize,
            0,
            "mesh vertex blob size {} not aligned to stride {}",
            vertices.len(),
            stride
        );
        let vert_count = (vertices.len() as u32) / stride;
        let idx_count = indices.len() as u32;
        let alloc = self
            .mesh_allocators
            .get_mut(allocator_id as usize)
            .expect("mesh allocator id out of range");
        let mut handle = alloc.allocate(vert_count, idx_count, stride);
        let mut grow_attempts = 0u32;
        while !handle.is_valid() || !self.mesh_pool.handle_fits(handle) {
            if handle.is_valid() {
                alloc.free(handle);
            }
            grow_attempts += 1;
            assert!(
                grow_attempts <= 8,
                "mesh pool growth failed (vert_count={vert_count} idx_count={idx_count})"
            );
            let (vert_cap, idx_cap) = self.mesh_pool.slab_grow_caps(vert_count, idx_count, stride);
            let buffer_id = self
                .mesh_pool
                .add(&self.gpu.device, vert_cap, idx_cap, stride);
            alloc.add_buffer(buffer_id, vert_cap, idx_cap, stride);
            handle = alloc.allocate(vert_count, idx_count, stride);
        }
        let vert_bytes = (handle.vert_count as usize) * (handle.stride as usize);
        assert_eq!(
            vert_bytes,
            vertices.len(),
            "mesh upload vert_count/stride mismatch blob={} handle_count={} stride={}",
            vertices.len(),
            handle.vert_count,
            handle.stride
        );
        let ib_bytes =
            (handle.idx_count as usize) * crate::mesh_allocator::MESH_INDEX_SIZE as usize;
        assert_eq!(
            ib_bytes,
            std::mem::size_of_val(indices),
            "mesh upload idx_count mismatch"
        );
        assert!(
            self.mesh_pool.handle_fits(handle),
            "mesh upload handle out of pool bounds (buffer_id={} v={}..{} i={}..{})",
            handle.buffer_id,
            handle.vert_offset,
            handle.vert_count,
            handle.idx_offset,
            handle.idx_count
        );
        let vb = self.mesh_pool.vertex_buffer(handle.buffer_id);
        let ib = self.mesh_pool.index_buffer(handle.buffer_id);
        let v_off = (handle.vert_offset * stride) as u64;
        let i_off = (handle.idx_offset * crate::mesh_allocator::MESH_INDEX_SIZE) as u64;
        assert!(
            v_off + vert_bytes as u64 <= vb.size() && i_off + ib_bytes as u64 <= ib.size(),
            "mesh upload would overrun GPU buffer (buf={} v_off={} v_len={} vb_size={} i_off={} i_len={} ib_size={})",
            handle.buffer_id,
            v_off,
            vert_bytes,
            vb.size(),
            i_off,
            ib_bytes,
            ib.size(),
        );
        self.gpu
            .queue
            .write_buffer(vb, v_off, &vertices[..vert_bytes]);
        crate::render_profile::note_upload(vert_bytes as u64);
        self.gpu.queue.write_buffer(
            ib,
            i_off,
            bytemuck::cast_slice(&indices[..handle.idx_count as usize]),
        );
        crate::render_profile::note_upload(
            handle.idx_count as u64 * crate::mesh_allocator::MESH_INDEX_SIZE as u64,
        );
        handle
    }

    /// Allocate ONE slab region for `layout` sub-meshes (see
    /// [`MeshAllocator::allocate_slab`](deerpunk_engine_resource::mesh_allocator::MeshAllocator::allocate_slab)),
    /// grow the pool and retry when it does not fit, then upload the
    /// concatenated blobs with exactly one `queue.write_buffer` per side.
    /// `vertices` holds sub-mesh `i` at `Σ_{j<i} layout[j].0 * stride` bytes;
    /// `indices` holds it at `Σ_{j<i} layout[j].1`.
    ///
    /// Returns one GPU handle per sub-mesh sharing the block (INVALID entries
    /// only when the whole layout failed after the growth attempts).
    pub(in crate::renderer) fn allocate_and_upload_slab(
        &mut self,
        allocator_id: u32,
        layout: &[(u32, u32)],
        vertices: &[u8],
        indices: &[u32],
        stride: u32,
    ) -> Vec<crate::mesh_allocator::MeshHandle> {
        let stride = stride.max(1);
        let total_verts: u32 = layout.iter().map(|&(v, _)| v).sum();
        let total_idxs: u32 = layout.iter().map(|&(_, i)| i).sum();
        assert_eq!(
            vertices.len() as u64,
            total_verts as u64 * stride as u64,
            "slab vertex blob {} bytes does not match layout totals {total_verts} × {stride}",
            vertices.len()
        );
        assert_eq!(
            indices.len() as u64,
            total_idxs as u64,
            "slab index blob {} does not match layout totals {total_idxs}",
            indices.len()
        );
        if total_verts == 0 && total_idxs == 0 {
            return vec![crate::mesh_allocator::MeshHandle::INVALID; layout.len()];
        }
        let alloc = self
            .mesh_allocators
            .get_mut(allocator_id as usize)
            .expect("mesh allocator id out of range");
        let mut handles = alloc.allocate_slab(layout, stride);
        let mut grow_attempts = 0u32;
        loop {
            let fits = handles
                .iter()
                .all(|h| !h.is_valid() || self.mesh_pool.handle_fits(*h));
            if handles.iter().all(|h| h.is_valid()) && fits {
                break;
            }
            for h in &handles {
                if h.is_valid() {
                    alloc.free(*h);
                }
            }
            grow_attempts += 1;
            assert!(
                grow_attempts <= 8,
                "mesh pool growth failed for slab layout ({total_verts} verts, {total_idxs} indices, {stride}-byte stride)"
            );
            let (vert_cap, idx_cap) =
                self.mesh_pool
                    .slab_grow_caps(total_verts, total_idxs, stride);
            let buffer_id = self
                .mesh_pool
                .add(&self.gpu.device, vert_cap, idx_cap, stride);
            alloc.add_buffer(buffer_id, vert_cap, idx_cap, stride);
            handles = alloc.allocate_slab(layout, stride);
        }
        let block = handles
            .iter()
            .find(|h| h.is_valid())
            .expect("slab layout produced no valid handle after growth");
        // Every sub-mesh lives in the same buffer pair, at the block base.
        let vb = self.mesh_pool.vertex_buffer(block.buffer_id);
        let ib = self.mesh_pool.index_buffer(block.buffer_id);
        let v_off = (block.vert_offset as u64) * stride as u64;
        let i_off = (block.idx_offset as u64) * crate::mesh_allocator::MESH_INDEX_SIZE as u64;
        debug_assert!(v_off as u64 + vertices.len() as u64 <= vb.size());
        debug_assert!(i_off as u64 + indices.len() as u64 * 4 <= ib.size());
        self.gpu.queue.write_buffer(vb, v_off, vertices);
        crate::render_profile::note_upload(vertices.len() as u64);
        self.gpu
            .queue
            .write_buffer(ib, i_off, bytemuck::cast_slice(indices));
        crate::render_profile::note_upload(
            indices.len() as u64 * crate::mesh_allocator::MESH_INDEX_SIZE as u64,
        );
        handles
    }

    pub(in crate::renderer) fn record_mesh_asset_upload(
        &mut self,
        handle: crate::mesh_allocator::MeshHandle,
        content_id: u64,
    ) {
        let verts = handle.vert_count;
        let indices = handle.idx_count;
        let stride = handle.stride;
        let mesh_id = ASSET_ID_MESH | self.next_mesh_asset_id as u64;
        self.next_mesh_asset_id = self.next_mesh_asset_id.wrapping_add(1);
        let size = verts as u64 * stride as u64 + indices as u64 * MESH_INDEX_SIZE as u64;
        self.asset_meta.insert(
            mesh_id,
            AssetEntry {
                id: mesh_id,
                kind: AssetKind::Mesh,
                name: format!("mesh#content_{content_id}"),
                size,
                width: None,
                height: None,
                layers: None,
                verts: Some(verts),
                indices: Some(indices),
            },
        );
    }

    /// `r_fullbright` — mesh shader skips lighting when the uniform flag is set.
    /// Rewrites the scene rows so the change reaches the GPU on the next upload.
    pub fn set_fullbright(&mut self, on: bool) {
        self.fullbright = on;
        self.scene.set_fullbright(on);
    }

    /// `r_merge_bins` — merge touching same-face bins into one indirect draw
    /// (mesh bins at insert, multimesh groups on the visible run each mask).
    pub fn set_merge_bins(&mut self, on: bool) {
        self.scene.set_merge_bins(on);
    }

    /// `r_drawtransparent` — skip the alpha-blended mesh stream when off.
    pub fn set_draw_transparent(&mut self, on: bool) {
        self.mesh_feature.set_draw_transparent(on);
    }

    /// `r_occlusion` — skip the HiZ cull when off (the prepass stays).
    pub fn set_occlusion(&mut self, on: bool) {
        self.mesh_feature.set_occlusion(on);
    }

    /// `r_shadows` — sun shadow map on/off. Engine default is off so
    /// existing gamedirs render unchanged. Disabling also invalidates the
    /// receiver uniforms (the bind groups switch to the dummy view; a stale
    /// valid row would sample it).
    pub fn set_shadows(&mut self, on: bool) {
        if self.shadows == on {
            return;
        }
        self.shadows = on;
        self.shadow_map_version += 1;
        if !on {
            // The caches describe layers the receivers must not sample while
            // the map is disabled; start the schedule fresh on re-enable.
            self.shadow_scheduler.reset();
            for buf in &self.shadow_uniform_bufs {
                self.gpu.queue.write_buffer(
                    buf,
                    0,
                    bytemuck::bytes_of(&SunShadowUniform::invalid()),
                );
            }
        }
    }

    pub fn shadows_enabled(&self) -> bool {
        self.shadows
    }

    /// `r_gbuffer` — the primary camera's prepass renders the G-buffer
    /// (world normals with normal maps + albedo) beside the depth. Engine
    /// default is on; `0` runs today's depth-only prepass unchanged as the
    /// A/B cost baseline (and compiles no G-buffer shader variants).
    pub fn set_gbuffer(&mut self, on: bool) {
        self.mesh_feature.set_gbuffer(on);
    }

    pub fn gbuffer_enabled(&self) -> bool {
        self.mesh_feature.gbuffer
    }

    /// `r_shadow_schedule` — per-cascade update scheduling
    /// (`features/shadow.rs` `ShadowScheduler`): skip cascades whose light
    /// frame and casters are unchanged, refresh the rest on staggered
    /// intervals; changed sun, camera or casters still force a same-frame
    /// update. `false` = every cascade every frame.
    pub fn set_shadow_schedule(&mut self, on: bool) {
        self.shadow_schedule = on;
    }

    /// `r_shadow_size` — shadow map resolution per cascade, clamped.
    pub fn set_shadow_size(&mut self, size: u32) {
        let size = size.clamp(256, 8192);
        if self.shadow_size != size {
            self.shadow_size = size;
            self.shadow_map_version += 1;
        }
    }

    /// `r_shadow_range` — outermost cascade radius (world units).
    pub fn set_shadow_range(&mut self, range: f32) {
        let range = range.max(1.0);
        if self.shadow_range != range {
            self.shadow_range = range;
        }
    }

    /// `r_shadow_cascades` — 1..4 nested maps.
    pub fn set_shadow_cascades(&mut self, count: u32) {
        let count = count.clamp(1, MAX_SHADOW_CASCADES as u32);
        if self.shadow_cascades != count {
            self.shadow_cascades = count;
            self.shadow_map_version += 1;
        }
    }

    /// `r_shadow_near` — innermost cascade radius (world units).
    pub fn set_shadow_near(&mut self, near: f32) {
        self.shadow_near = near.max(1e-3);
    }

    /// `r_shadow_softness` — sun angular diameter in degrees (PCSS); the
    /// uniform consumes it per frame, no rebuild needed.
    pub fn set_shadow_softness(&mut self, degrees: f32) {
        self.shadow_softness = degrees.clamp(0.05, 10.0);
    }

    /// The sun shadow depth array, (re)created when `r_shadow_size` or the
    /// cascade count moved. The version bump makes the next lights-bind-group
    /// rebuild pick up the new sample view.
    fn ensure_shadow_map(&mut self) -> &ShadowMap {
        let size = self.shadow_size;
        let layers = self.shadow_cascades;
        let rebuild = match &self.shadow_map {
            Some(map) => map.size != size || map.layers != layers,
            None => true,
        };
        if rebuild {
            let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("sun shadow map"),
                size: wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: layers,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let sample_view = texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("sun shadow map sample"),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                aspect: wgpu::TextureAspect::DepthOnly,
                ..Default::default()
            });
            let layer_views = (0..layers)
                .map(|layer| {
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        label: Some(&format!("sun shadow layer {layer}")),
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        aspect: wgpu::TextureAspect::DepthOnly,
                        base_array_layer: layer,
                        array_layer_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect();
            self.shadow_map = Some(ShadowMap {
                sample_view,
                layer_views,
                size,
                layers,
            });
            self.shadow_map_version += 1;
        }
        self.shadow_map.as_ref().expect("shadow map just built")
    }

    /// Rebuild the lights bind groups when the shadow map identity moved
    /// (enabled flag, size, layer count), the ambient occlusion texture
    /// did (flag, scene size), the cluster buffers moved (scene size), the
    /// DDGI atlas did (`r_ddgi_dims` change / first enable) or the
    /// camera-depth snapshot did (first copy, resize, dummy swap). Called
    /// where a mesh pass binds group 2; a version compare keeps
    /// steady-state frames free.
    fn ensure_lights_bind_groups(&mut self) {
        let ao_generation = self.ao.generation();
        if self.lights_bgs_version
            == (
                self.shadow_map_version,
                ao_generation,
                self.clustered.buffers_version(),
                self.ddgi.version(),
                self.hdr.scene_color_version,
                self.depth_snapshot_version,
            )
        {
            return;
        }
        let sample_view = self
            .shadow_map
            .as_ref()
            .map(|map| map.sample_view.clone())
            .unwrap_or_else(|| self.shadow_dummy_view.clone());
        let caster_view = self.shadow_dummy_view.clone();
        // The denoised AO texture while `r_ao 1`, else the 1x1 white stand-in
        // (the include reads 1 from it). Bound in both twins: no pass writes
        // the texture while a mesh pass reads it.
        let ao_view = self
            .ao
            .result_view()
            .cloned()
            .unwrap_or_else(|| self.ao_dummy_view.clone());
        for (i, bg) in self.lights_bgs.iter_mut().enumerate() {
            // Per (camera, ring): the per-ring shadow/DDGI uniforms are
            // primary-produced; the lights/cluster buffers are per camera.
            let ring = i % FRAME_RING_SLOTS;
            // Overlay cameras (camera index > 0 in the compose stack) draw
            // with their own projection: the world AO texture, the sun-shadow
            // cascade array and the SSIL scene color were all produced for
            // the primary view, so sampling them with this camera's screen
            // position reads unrelated pixels. The shader-level stand-ins
            // (AO 1, shadow off, no scene color) are the correct values here.
            let primary = i / FRAME_RING_SLOTS == 0;
            let ao_view = if primary {
                ao_view.clone()
            } else {
                self.ao_dummy_view.clone()
            };
            let sample_view = if primary {
                sample_view.clone()
            } else {
                self.shadow_dummy_view.clone()
            };
            let scene_color_view = if primary {
                self.hdr
                    .scene_color_view
                    .clone()
                    .unwrap_or_else(|| self.scene_color_dummy_view.clone())
            } else {
                self.scene_color_dummy_view.clone()
            };
            // The snapshot copy is per camera (each camera's prepass depth);
            // `depth_snapshot_views[arena]` is `None` when no snapshot ran
            // for this camera this frame (no shader samples binding 14, no
            // dynamic lights, no depth prepass) — the far-plane dummy then.
            let depth_snapshot_view = self.depth_snapshot_views[i]
                .clone()
                .unwrap_or_else(|| self.depth_snapshot_dummy_view.clone());
            let receiver_view = self.receiver_views[i]
                .as_ref()
                .unwrap_or(&self.receiver_dummy_view);
            *bg = self
                .gpu
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("point lights bg {i}")),
                    layout: &self.lights_bg_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.lights_bufs[i].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&sample_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.shadow_uniform_bufs[ring].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&ao_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: self.clustered.lights_bufs()[i].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: self.clustered.indices_bufs()[i].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: self.clustered.ranges_bufs()[i].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: self.clustered.grid_bufs()[i].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: wgpu::BindingResource::TextureView(
                                self.ddgi.sample_irr_view(),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: wgpu::BindingResource::TextureView(
                                self.ddgi.sample_dist_view(),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 11,
                            resource: self.ddgi.uniform_buf(ring).as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 12,
                            resource: wgpu::BindingResource::Sampler(self.ddgi.linear_sampler()),
                        },
                        wgpu::BindGroupEntry {
                            binding: 13,
                            resource: wgpu::BindingResource::TextureView(&scene_color_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 14,
                            resource: wgpu::BindingResource::TextureView(&depth_snapshot_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 15,
                            resource: wgpu::BindingResource::TextureView(receiver_view),
                        },
                    ],
                });
        }
        for i in 0..FRAME_RING_SLOTS {
            self.lights_caster_bgs[i] =
                self.gpu
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(&format!("point lights caster bg {i}")),
                        layout: &self.lights_bg_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.lights_bufs[i].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&caster_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: self.shadow_uniform_bufs[i].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(&ao_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: self.clustered.lights_bufs()[i].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: self.clustered.indices_bufs()[i].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: self.clustered.ranges_bufs()[i].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: self.clustered.grid_bufs()[i].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 9,
                                resource: wgpu::BindingResource::TextureView(
                                    self.ddgi.sample_irr_view(),
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 10,
                                resource: wgpu::BindingResource::TextureView(
                                    self.ddgi.sample_dist_view(),
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 11,
                                resource: self.ddgi.uniform_buf(i).as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 12,
                                resource: wgpu::BindingResource::Sampler(
                                    self.ddgi.linear_sampler(),
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 13,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.scene_color_dummy_view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 14,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.depth_snapshot_dummy_view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 15,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.receiver_dummy_view,
                                ),
                            },
                        ],
                    });
        }
        self.lights_bgs_version = (
            self.shadow_map_version,
            ao_generation,
            self.clustered.buffers_version(),
            self.ddgi.version(),
            self.hdr.scene_color_version,
            self.depth_snapshot_version,
        );
    }

    pub(in crate::renderer) fn create_sampled_texture_2d(
        &self,
        label: &'static str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let mips = texture_mip_levels(width, height);
        let tex = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: if format == COLOR_TEX_FORMAT {
                &[COLOR_TEX_FORMAT][..]
            } else {
                &[]
            },
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    pub(in crate::renderer) fn upload_rgba_with_mip_chain(
        &self,
        texture: &wgpu::Texture,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) {
        for (level, (w, h, data)) in
            build_rgba_mipmap_chain(pixels, width, height, texture.mip_level_count())
                .iter()
                .enumerate()
        {
            self.gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * w),
                    rows_per_image: Some(*h),
                },
                wgpu::Extent3d {
                    width: *w,
                    height: *h,
                    depth_or_array_layers: 1,
                },
            );
            crate::render_profile::note_upload(data.len() as u64);
        }
    }
}

#[cfg(test)]
mod gbuffer_pipeline_tests {
    use super::*;

    #[test]
    fn prepass_flavour_follows_camera_and_cvar() {
        // `r_gbuffer 1`, primary camera: the geometry pass.
        assert_eq!(
            prepass_flavour(true, true),
            MeshPassFlavour::GeometryPrepass
        );
        // `r_gbuffer 0`: today's depth-only prepass (its pipeline keys too).
        assert_eq!(prepass_flavour(true, false), MeshPassFlavour::DepthPrepass);
        // Secondary cameras never pay for the colour targets.
        assert_eq!(prepass_flavour(false, true), MeshPassFlavour::DepthPrepass);
    }

    #[test]
    fn gbuffer_write_mask_follows_fragment_outputs() {
        assert_eq!(gbuffer_write_mask(2), wgpu::ColorWrites::ALL);
        assert_eq!(gbuffer_write_mask(3), wgpu::ColorWrites::ALL);
        // Depth-only behaviour: the targets ride along, unwritten.
        assert_eq!(gbuffer_write_mask(0), wgpu::ColorWrites::empty());
        assert_eq!(gbuffer_write_mask(1), wgpu::ColorWrites::empty());
    }

    /// Regression (skinned shader built against the static layout): a shader
    /// needing group 0 binding 1 — the bone palette the static mesh layout
    /// does not carry — must come back as `None` with the validation error
    /// captured, never as a stored invalid pipeline (`set_pipeline` would
    /// error every frame). The matching layout builds. Skipped without a
    /// GPU adapter.
    #[test]
    fn failed_pipeline_build_returns_none_and_captures_the_error() {
        let Some((device, _queue)) = headless_device() else {
            eprintln!(
                "failed_pipeline_build_returns_none_and_captures_the_error: no GPU adapter, skipped"
            );
            return;
        };
        const WGSL: &str = "
            @group(0) @binding(1) var<uniform> bones: array<mat4x4<f32>, 128>;
            @vertex
            fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
                let b = bones[vi & 127u];
                return vec4<f32>(b[0].xz * 0.001, 0.0, 1.0);
            }
            @fragment
            fn fs_main() -> @location(0) vec4<f32> {
                return vec4<f32>(1.0);
            }
        ";
        let make_layout = |with_bones: bool| {
            let mut entries = vec![wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }];
            if with_bones {
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                });
            }
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("test"),
                entries: &entries,
            });
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("test"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            })
        };
        fn make_desc<'a>(
            shader: &'a wgpu::ShaderModule,
            layout: &'a wgpu::PipelineLayout,
        ) -> wgpu::RenderPipelineDescriptor<'a> {
            wgpu::RenderPipelineDescriptor {
                label: Some("test mesh pipeline"),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: crate::renderer::GBUFFER_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            }
        }

        // Nothing escapes to the uncaptured handler: the scope owns the error.
        let uncaptured: std::sync::Arc<std::sync::Mutex<Vec<String>>> = Default::default();
        {
            let uncaptured = uncaptured.clone();
            device.on_uncaptured_error(std::sync::Arc::new(move |e| {
                uncaptured.lock().unwrap().push(e.to_string());
            }));
        }

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("test"),
            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
        });

        let missing = create_pipeline_validated(&device, &make_desc(&shader, &make_layout(false)));
        assert!(
            missing.is_none(),
            "a shader binding the layout lacks must not build a pipeline"
        );
        assert!(
            uncaptured.lock().unwrap().is_empty(),
            "the failure must be captured by the scope, not leak uncaptured: {:?}",
            uncaptured.lock().unwrap()
        );

        let provided = create_pipeline_validated(&device, &make_desc(&shader, &make_layout(true)));
        assert!(
            provided.is_some(),
            "the matching layout must build a pipeline"
        );
    }

    /// A headless adapter for GPU tests; `None` on machines without one.
    fn headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            ..Default::default()
        }))
        .ok()?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
    }

    /// The wgpu constraint the geometry pass leans on: every pipeline set in
    /// the pass must declare its two colour attachments, a G-buffer fragment
    /// with both outputs may write them, and a depth-only fragment rides
    /// along with `write_mask: NONE` — discarded texels keep their holes.
    /// Skipped without a GPU adapter.
    #[test]
    fn gbuffer_pipelines_validate_in_the_pass() {
        let Some((device, queue)) = headless_device() else {
            eprintln!("gbuffer_pipelines_validate_in_the_pass: no GPU adapter, skipped");
            return;
        };
        let errors: std::sync::Arc<std::sync::Mutex<Vec<String>>> =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        {
            let errors = errors.clone();
            device.on_uncaptured_error(std::sync::Arc::new(move |e| {
                errors.lock().unwrap().push(e.to_string());
            }));
        }

        // One attachment set exactly like the renderer's `GbufferRing` + the
        // depth the pass renders beside.
        let make_target = |label: &str, format| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            texture.create_view(&wgpu::TextureViewDescriptor::default())
        };
        let normal_view = make_target("test gbuffer normal", crate::renderer::GBUFFER_FORMAT);
        let albedo_view = make_target("test gbuffer albedo", crate::renderer::GBUFFER_FORMAT);
        let receiver_view = make_target("test decal receivers", wgpu::TextureFormat::R8Uint);
        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test depth"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::renderer::DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // The mesh pipeline layout is the caller's (group 0/1/2 binds); the
        // test shaders declare none, so an empty layout stands in.
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("test gbuffer layout"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let vertex_layout = deerpunk_engine_common::material::VertexLayoutSpec::legacy_basic();
        let mrt_wgsl = r#"
struct GbufferOut {
    @location(0) normal: vec4<f32>,
    @location(1) albedo: vec4<f32>,
    @location(2) receiver: u32,
};
@vertex fn vs_main(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) uv: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 1.0); }
@fragment fn fs_main() -> GbufferOut {
    var out: GbufferOut;
    out.normal = vec4<f32>(0.0, 1.0, 0.0, 0.5);
    out.albedo = vec4<f32>(1.0);
    out.receiver = 1u;
    return out;
}
"#;
        let depth_only_wgsl = r#"
@vertex fn vs_main(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) uv: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 1.0); }
@fragment fn fs_main() { discard; }
"#;
        let full = build_gbuffer_mesh_pipeline(
            &device,
            &layout,
            false,
            mrt_wgsl,
            &vertex_layout,
            Some(mrt_wgsl),
            3,
            Some(wgpu::Face::Back),
        )
        .expect("the valid G-buffer pipeline must build");
        // `fragment_discards` true: a cutout's fragment survives, writes
        // nothing (mask off), and keeps its holes.
        let masked = build_gbuffer_mesh_pipeline(
            &device,
            &layout,
            false,
            depth_only_wgsl,
            &vertex_layout,
            Some(depth_only_wgsl),
            0,
            Some(wgpu::Face::Back),
        )
        .expect("the masked cutout pipeline must build");
        // A shader that neither discards nor writes outputs rides along on
        // the empty stub fragment: the pass's attachments are declared, and
        // nothing is written (a fragment-less pipeline could not join the
        // two-attachment pass at all).
        let stub = build_gbuffer_mesh_pipeline(
            &device,
            &layout,
            false,
            depth_only_wgsl,
            &vertex_layout,
            None,
            0,
            Some(wgpu::Face::Back),
        )
        .expect("the stub-fragment pipeline must build");

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test gbuffer pass"),
        });
        {
            let mut pass = begin_gbuffer_pass(
                &mut encoder,
                "test gbuffer pass",
                &normal_view,
                &albedo_view,
                &receiver_view,
                &depth_view,
                wgpu::LoadOp::Clear(1.0),
            );
            pass.set_pipeline(&full);
            pass.set_pipeline(&masked);
            pass.set_pipeline(&stub);
        }
        queue.submit([encoder.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let errors = errors.lock().unwrap().join("; ");
        assert!(
            errors.is_empty(),
            "wgpu validation rejected a geometry-prepass pipeline shape: {errors}"
        );
    }
}

/// The mesh-pass feature flags (`r_drawtransparent`, `r_occlusion`,
/// `r_gbuffer`); the pass bodies and pipelines live on the renderer because
/// they share the scene storage, pipeline caches and bind-group
/// infrastructure the whole frame reads — the feature owns its gating state
/// and declares its five passes.
pub(crate) struct MeshFeature {
    /// `r_drawtransparent` — alpha-blended mesh stream.
    pub(crate) draw_transparent: bool,
    /// `r_occlusion` — HiZ cull after the depth prepass (off = prepass only).
    pub(crate) occlusion: bool,
    /// `r_gbuffer` — the depth prepass of the primary camera also renders
    /// world normals + albedo (1, engine default) or stays depth-only
    /// (0: today's occluder prepass, the A/B cost baseline).
    pub(crate) gbuffer: bool,
}

impl MeshFeature {
    pub(crate) fn new() -> Self {
        Self {
            draw_transparent: true,
            occlusion: true,
            gbuffer: true,
        }
    }

    pub(crate) fn set_draw_transparent(&mut self, on: bool) {
        self.draw_transparent = on;
    }

    pub(crate) fn set_occlusion(&mut self, on: bool) {
        self.occlusion = on;
    }

    pub(crate) fn set_gbuffer(&mut self, on: bool) {
        self.gbuffer = on;
    }
}

impl RenderFeature for MeshFeature {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::MESH_ALL;

    fn enabled(pass: ForwardPass, r: &Renderer, ctx: &FrameCtx<'_>) -> bool {
        let plan = r.gpu_cull.plan();
        match pass {
            ForwardPass::CullCompute => {
                let geo_count = r.scene.persistent_geo_count() as u32;
                geo_count != 0
                    && !plan.groups().is_empty()
                    && !(plan.run(STREAM_OPAQUE).is_empty()
                        && plan.run(STREAM_TRANSPARENT).is_empty())
            }
            ForwardPass::SunShadow => r.shadows,
            ForwardPass::GeometryPrepass => !plan.run(STREAM_OPAQUE).is_empty(),
            // Virtual lights need the copy too even with no dynamic lights:
            // their screen-space shadow traces march the snapshot depth.
            ForwardPass::DepthSnapshot => {
                !plan.run(STREAM_OPAQUE).is_empty()
                    && ctx.shaders.uses_camera_depth_snapshot()
                    && (ctx
                        .snapshot
                        .point_lights
                        .iter()
                        .any(|l| l.flags.contains(LightFlags::SURFACES))
                        || ctx
                            .snapshot
                            .spot_lights
                            .iter()
                            .any(|l| l.flags.contains(LightFlags::SURFACES))
                        || !ctx.snapshot.volume_lights.is_empty())
            }
            ForwardPass::CullOcclusion => {
                r.mesh_feature.occlusion
                    && ctx.res.hiz.is_some()
                    && !plan.run(STREAM_OPAQUE).is_empty()
            }
            ForwardPass::Mesh => {
                !(plan.run(STREAM_OPAQUE).is_empty() && plan.run(STREAM_TRANSPARENT).is_empty())
            }
            _ => false,
        }
    }

    fn encode(
        pass: ForwardPass,
        r: &mut Renderer,
        ctx: &mut FrameCtx<'_>,
        enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        match pass {
            ForwardPass::CullCompute => r.cull_compute_pass(ctx, enc),
            ForwardPass::SunShadow => r.sun_shadow_pass(ctx, enc),
            ForwardPass::GeometryPrepass => r.geometry_prepass_pass(ctx, enc),
            ForwardPass::DepthSnapshot => r.depth_snapshot_pass(ctx, enc),
            ForwardPass::CullOcclusion => r.cull_occlusion_pass(ctx, enc),
            ForwardPass::Mesh => r.mesh_pass(ctx, enc),
            _ => unreachable!("MeshFeature encodes only its declared passes"),
        }
    }
}
